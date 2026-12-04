package handler

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	crand "crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"math/big"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/privasys/confidential-ai/internal/billing"
	"github.com/privasys/confidential-ai/internal/config"
)

// jwksTestIDP spins up a minimal OIDC issuer: discovery + JWKS for one
// ES256 key, plus a mint helper. Returns the issuer URL and minter.
func jwksTestIDP(t *testing.T) (issuer string, mint func(claims map[string]any) string) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), crand.Reader)
	if err != nil {
		t.Fatalf("gen key: %v", err)
	}
	b32 := func(i *big.Int) string {
		b := i.Bytes()
		if len(b) < 32 {
			pad := make([]byte, 32)
			copy(pad[32-len(b):], b)
			b = pad
		}
		return base64.RawURLEncoding.EncodeToString(b)
	}

	mux := http.NewServeMux()
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	mux.HandleFunc("/.well-known/openid-configuration", func(w http.ResponseWriter, _ *http.Request) {
		json.NewEncoder(w).Encode(map[string]string{"jwks_uri": srv.URL + "/jwks"})
	})
	mux.HandleFunc("/jwks", func(w http.ResponseWriter, _ *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{"keys": []map[string]string{{
			"kty": "EC", "crv": "P-256", "kid": "k1", "alg": "ES256", "use": "sig",
			"x": b32(key.X), "y": b32(key.Y),
		}}})
	})

	mint = func(claims map[string]any) string {
		// An API key as the issuer makes them, unless the test says otherwise
		// (a nil value leaves the claim out).
		full := map[string]any{"typ": accessTokenTyp, "aud": inferenceKeyAudience}
		for k, v := range claims {
			if full[k] = v; v == nil {
				delete(full, k)
			}
		}
		claims = full
		hdr := base64.RawURLEncoding.EncodeToString([]byte(`{"alg":"ES256","kid":"k1","typ":"at+jwt"}`))
		pj, _ := json.Marshal(claims)
		pl := base64.RawURLEncoding.EncodeToString(pj)
		signing := hdr + "." + pl
		sum := sha256.Sum256([]byte(signing))
		r, s, err := ecdsa.Sign(crand.Reader, key, sum[:])
		if err != nil {
			t.Fatalf("sign: %v", err)
		}
		sig := make([]byte, 64)
		r.FillBytes(sig[:32])
		s.FillBytes(sig[32:])
		return signing + "." + base64.RawURLEncoding.EncodeToString(sig)
	}
	return srv.URL, mint
}

// testAppID is the app the handlers under test run as.
const testAppID = "3a545cb7-740e-4d31-839b-7341359631a2"

func TestOIDCVerifier_HasRole(t *testing.T) {
	issuer, mint := jwksTestIDP(t)
	v := NewOIDCVerifier(issuer, "")
	tok := mint(map[string]any{
		"iss":   issuer,
		"sub":   "svc-account",
		"exp":   float64(time.Now().Add(time.Hour).Unix()),
		"roles": []string{"privasys-platform:manager"},
	})
	claims, err := v.Verify(context.Background(), tok)
	if err != nil {
		t.Fatalf("verify: %v", err)
	}
	if claims.Subject != "svc-account" {
		t.Errorf("sub = %q", claims.Subject)
	}
	if !claims.HasRole("privasys-platform:manager") {
		t.Errorf("manager role not extracted: %v", claims.Roles)
	}
}

func TestOIDCVerifier_RejectsWrongIssuerAndExpiry(t *testing.T) {
	issuer, mint := jwksTestIDP(t)
	v := NewOIDCVerifier(issuer, "")

	bad := mint(map[string]any{"iss": "https://evil", "exp": float64(time.Now().Add(time.Hour).Unix())})
	if _, err := v.Verify(context.Background(), bad); err == nil {
		t.Error("expected issuer mismatch rejection")
	}
	expired := mint(map[string]any{"iss": issuer, "exp": float64(time.Now().Add(-time.Hour).Unix())})
	if _, err := v.Verify(context.Background(), expired); err == nil {
		t.Error("expected expiry rejection")
	}
}

func TestRequireLoadAuth_OwnerGated(t *testing.T) {
	issuer, mint := jwksTestIDP(t)
	const appID = "3a545cb7-740e-4d31-839b-7341359631a2"
	const ownerRole = "privasys-platform:app:3a545cb7740e4d31839b7341359631a2:owner"
	h := &Handler{
		cfg:          &config.Config{OIDCIssuer: issuer, OIDCAudience: "privasys-platform", AppID: appID},
		oidcVerifier: NewOIDCVerifier(issuer, ""),
	}
	called := false
	gate := h.requireLoadAuth(func(http.ResponseWriter, *http.Request) { called = true })

	// App owner token → allowed.
	tok := mint(map[string]any{"iss": issuer, "sub": "u", "exp": float64(time.Now().Add(time.Hour).Unix()), "roles": []string{ownerRole}})
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/models/load", nil)
	req.Header.Set("Authorization", "Bearer "+tok)
	gate(rec, req)
	if !called || rec.Code != http.StatusOK {
		t.Fatalf("owner rejected: called=%v code=%d", called, rec.Code)
	}

	// The old manager role no longer grants access → 403.
	called = false
	weak := mint(map[string]any{"iss": issuer, "sub": "svc", "exp": float64(time.Now().Add(time.Hour).Unix()), "roles": []string{"privasys-platform:manager"}})
	rec = httptest.NewRecorder()
	req = httptest.NewRequest("POST", "/v1/models/load", nil)
	req.Header.Set("Authorization", "Bearer "+weak)
	gate(rec, req)
	if called || rec.Code != http.StatusForbidden {
		t.Fatalf("non-owner not forbidden: called=%v code=%d", called, rec.Code)
	}

	// No token → 401.
	rec = httptest.NewRecorder()
	gate(rec, httptest.NewRequest("POST", "/v1/models/load", nil))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("missing token: code=%d", rec.Code)
	}
}

// Replaces TestRequireLoadAuth_LegacyFallbackAndDevMode. Both behaviours it
// asserted are gone: the static break-glass, and "dev mode" serving the
// endpoint when nothing was configured. The latter was the 2026-09-17
// finding, written down as an expectation.
func TestRequireLoadAuth_NoStaticTokenNoDevMode(t *testing.T) {
	h := &Handler{cfg: &config.Config{}}
	called := false
	gate := h.requireLoadAuth(func(http.ResponseWriter, *http.Request) { called = true })

	// A static bearer no longer opens anything.
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/models/load", nil)
	req.Header.Set("Authorization", "Bearer s3cret")
	gate(rec, req)
	if called {
		t.Fatalf("a static token was accepted: code=%d", rec.Code)
	}

	// No credential at all, nothing configured: refuse, do not serve.
	called = false
	rec = httptest.NewRecorder()
	gate(rec, httptest.NewRequest("POST", "/v1/models/load", nil))
	if called {
		t.Fatal("the endpoint was served with no verifier configured; it must fail closed")
	}
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 (cannot check ownership), got %d", rec.Code)
	}
}

func TestResolveCaller(t *testing.T) {
	issuer, mint := jwksTestIDP(t)
	h := &Handler{cfg: &config.Config{OIDCIssuer: issuer, AppID: testAppID}, oidcVerifier: NewOIDCVerifier(issuer, "")}
	tok := mint(map[string]any{"iss": issuer, "sub": "user-1", "exp": float64(time.Now().Add(time.Hour).Unix())})

	// X-App-Auth (proxied path).
	r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	r.Header.Set("X-App-Auth", tok)
	if sub, err := h.resolveCaller(r); err != nil || sub != "user-1" {
		t.Fatalf("X-App-Auth: sub=%q err=%v", sub, err)
	}
	// Authorization bearer (direct OpenAI client).
	r = httptest.NewRequest("POST", "/v1/chat/completions", nil)
	r.Header.Set("Authorization", "Bearer "+tok)
	if sub, err := h.resolveCaller(r); err != nil || sub != "user-1" {
		t.Fatalf("Authorization: sub=%q err=%v", sub, err)
	}
	// Anonymous.
	if sub, err := h.resolveCaller(httptest.NewRequest("POST", "/", nil)); err != nil || sub != "" {
		t.Fatalf("anon: sub=%q err=%v", sub, err)
	}
	// Invalid credential present.
	r = httptest.NewRequest("POST", "/", nil)
	r.Header.Set("Authorization", "Bearer not.a.jwt")
	if sub, err := h.resolveCaller(r); err == nil || sub != "" {
		t.Fatalf("invalid: expected error, sub=%q err=%v", sub, err)
	}
}

// TestResolveCaller_AttestedPeer proves the ingress mutual-RA-TLS path: a
// caller the enclave manager verified (attested client cert → allowed-callers
// policy → X-Privasys-Peer-* headers) is admitted as "app:<app-id>", so an
// attested sibling app needs no bearer token at all. This is what retires the
// shared embeddings_api_key on the Drive→CAI leg.
//
// The forged-header case is the important one: the manager STRIPS this
// namespace from every request that did not pass verification, so a verdict
// header without the manager's own "true" marker must grant nothing.
func TestResolveCaller_AttestedPeer(t *testing.T) {
	issuer, mint := jwksTestIDP(t)
	h := &Handler{cfg: &config.Config{OIDCIssuer: issuer, AppID: testAppID}, oidcVerifier: NewOIDCVerifier(issuer, "")}

	// Verified attested caller, no token: identified as the app.
	r := httptest.NewRequest("POST", "/v1/embeddings", nil)
	r.Header.Set(peerVerifiedHeader, "true")
	r.Header.Set(peerAppIDHeader, "cf7a0d585468416884c341ebe0ce4025")
	if sub, err := h.resolveCaller(r); err != nil || sub != "app:cf7a0d585468416884c341ebe0ce4025" {
		t.Fatalf("attested peer: sub=%q err=%v", sub, err)
	}

	// Not verified (or verdict absent): no identity is granted.
	for _, hdrs := range []map[string]string{
		{peerAppIDHeader: "cf7a0d585468416884c341ebe0ce4025"},                              // id without verdict
		{peerVerifiedHeader: "false", peerAppIDHeader: "cf7a0d585468416884c341ebe0ce4025"}, // explicit false
		{peerVerifiedHeader: "true"},                                                       // verdict without id
	} {
		r = httptest.NewRequest("POST", "/v1/embeddings", nil)
		for k, v := range hdrs {
			r.Header.Set(k, v)
		}
		if sub, err := h.resolveCaller(r); err != nil || sub != "" {
			t.Fatalf("unverified peer %v must stay anonymous: sub=%q err=%v", hdrs, sub, err)
		}
	}

	// An explicit token still wins over the peer identity (a human calling
	// through an attested app is billed as the human).
	tok := mint(map[string]any{"iss": issuer, "sub": "token-user", "exp": float64(time.Now().Add(time.Hour).Unix())})
	r = httptest.NewRequest("POST", "/v1/embeddings", nil)
	r.Header.Set(peerVerifiedHeader, "true")
	r.Header.Set(peerAppIDHeader, "cf7a0d585468416884c341ebe0ce4025")
	r.Header.Set("Authorization", "Bearer "+tok)
	if sub, err := h.resolveCaller(r); err != nil || sub != "token-user" {
		t.Fatalf("token precedence over peer: sub=%q err=%v", sub, err)
	}

	// End-to-end: the attested peer passes mandatory inference auth.
	r = httptest.NewRequest("POST", "/v1/embeddings", nil)
	r.Header.Set(peerVerifiedHeader, "true")
	r.Header.Set(peerAppIDHeader, "cf7a0d585468416884c341ebe0ce4025")
	if _, ok := h.authorizeInference(httptest.NewRecorder(), r); !ok {
		t.Fatal("attested peer must satisfy mandatory inference auth")
	}
}

func TestResolveCaller_SealedRelaySub(t *testing.T) {
	issuer, mint := jwksTestIDP(t)
	h := &Handler{cfg: &config.Config{OIDCIssuer: issuer, AppID: testAppID}, oidcVerifier: NewOIDCVerifier(issuer, "")}

	// Sealed-transport path: no token, relay-asserted subject → the caller.
	// Without this, mandatory inference auth 401s every sealed chat turn
	// (the browser's bearer deliberately never crosses the terminate leg).
	r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	r.Header.Set(relaySubHeader, "wallet-sub-1")
	if sub, err := h.resolveCaller(r); err != nil || sub != "wallet-sub-1" {
		t.Fatalf("relay sub: sub=%q err=%v", sub, err)
	}

	// An explicit token takes precedence over the relay sub — and an
	// INVALID token must reject, never silently downgrade to the relay
	// identity (keeps revocation meaningful).
	tok := mint(map[string]any{"iss": issuer, "sub": "token-user", "exp": float64(time.Now().Add(time.Hour).Unix())})
	r = httptest.NewRequest("POST", "/v1/chat/completions", nil)
	r.Header.Set(relaySubHeader, "wallet-sub-1")
	r.Header.Set("Authorization", "Bearer "+tok)
	if sub, err := h.resolveCaller(r); err != nil || sub != "token-user" {
		t.Fatalf("token precedence: sub=%q err=%v", sub, err)
	}
	r = httptest.NewRequest("POST", "/v1/chat/completions", nil)
	r.Header.Set(relaySubHeader, "wallet-sub-1")
	r.Header.Set("Authorization", "Bearer not.a.jwt")
	if sub, err := h.resolveCaller(r); err == nil || sub != "" {
		t.Fatalf("bad token must not fall back to relay sub: sub=%q err=%v", sub, err)
	}

	// authorizeInference end-to-end: sealed caller is admitted and attributed.
	r = httptest.NewRequest("POST", "/v1/chat/completions", nil)
	r.Header.Set(relaySubHeader, "wallet-sub-1")
	r2, ok := h.authorizeInference(httptest.NewRecorder(), r)
	if !ok || callerFromContext(r2.Context()) != "wallet-sub-1" {
		t.Fatalf("sealed authorize: ok=%v caller=%q", ok, callerFromContext(r2.Context()))
	}
}

func TestResolveCaller_RejectsRevokedSid(t *testing.T) {
	issuer, mint := jwksTestIDP(t)
	h := &Handler{
		cfg:          &config.Config{OIDCIssuer: issuer, AppID: testAppID},
		oidcVerifier: NewOIDCVerifier(issuer, ""),
		revoked:      newRevokedSet("", time.Minute),
	}
	tok := mint(map[string]any{"iss": issuer, "sub": "u", "sid": "sess-1", "exp": float64(time.Now().Add(time.Hour).Unix())})
	r := httptest.NewRequest("POST", "/", nil)
	r.Header.Set("Authorization", "Bearer "+tok)
	if sub, err := h.resolveCaller(r); err != nil || sub != "u" {
		t.Fatalf("pre-revoke: sub=%q err=%v", sub, err)
	}
	// Revoke the session id.
	h.revoked.mu.Lock()
	h.revoked.set["sess-1"] = struct{}{}
	h.revoked.mu.Unlock()
	r = httptest.NewRequest("POST", "/", nil)
	r.Header.Set("Authorization", "Bearer "+tok)
	if _, err := h.resolveCaller(r); err == nil {
		t.Fatal("expected revoked-sid rejection")
	}
}

func TestAuthorizeInference(t *testing.T) {
	issuer, mint := jwksTestIDP(t)
	tok := mint(map[string]any{"iss": issuer, "sub": "user-2", "exp": float64(time.Now().Add(time.Hour).Unix())})
	h := &Handler{cfg: &config.Config{OIDCIssuer: issuer, AppID: testAppID}, oidcVerifier: NewOIDCVerifier(issuer, "")}

	// Authentication is mandatory: anonymous → 401.
	rec := httptest.NewRecorder()
	if _, ok := h.authorizeInference(rec, httptest.NewRequest("POST", "/", nil)); ok || rec.Code != http.StatusUnauthorized {
		t.Fatalf("anon must be rejected: ok=%v code=%d", ok, rec.Code)
	}
	// Valid token on the proxied path (X-App-Auth) → allowed, caller attributed.
	r := httptest.NewRequest("POST", "/", nil)
	r.Header.Set("X-App-Auth", tok)
	r2, ok := h.authorizeInference(httptest.NewRecorder(), r)
	if !ok || callerFromContext(r2.Context()) != "user-2" {
		t.Fatalf("proxied valid: ok=%v caller=%q", ok, callerFromContext(r2.Context()))
	}
	// Valid token on the direct path (Authorization: Bearer) → allowed, attributed.
	r = httptest.NewRequest("POST", "/", nil)
	r.Header.Set("Authorization", "Bearer "+tok)
	r2, ok = h.authorizeInference(httptest.NewRecorder(), r)
	if !ok || callerFromContext(r2.Context()) != "user-2" {
		t.Fatalf("direct valid: ok=%v caller=%q", ok, callerFromContext(r2.Context()))
	}
}

// Replaces TestRequireLoadAuth_OIDCConfiguredLegacyFallback, which asserted
// that a non-JWT static token failed OIDC verification and then matched the
// break-glass. With the break-glass gone, a token that does not verify is
// simply rejected, even when a verifier IS configured.
func TestRequireLoadAuth_OIDCConfiguredRejectsUnverifiableToken(t *testing.T) {
	issuer, _ := jwksTestIDP(t)
	h := &Handler{
		cfg:          &config.Config{OIDCIssuer: issuer, AppID: "3a545cb7-740e-4d31-839b-7341359631a2"},
		oidcVerifier: NewOIDCVerifier(issuer, ""),
	}
	called := false
	gate := h.requireLoadAuth(func(http.ResponseWriter, *http.Request) { called = true })
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/models/load", nil)
	req.Header.Set("Authorization", "Bearer s3cret")
	gate(rec, req)
	if called {
		t.Fatal("an unverifiable token reached the handler")
	}
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401, got %d", rec.Code)
	}
}

// An attested peer that names the user it acts for is metered as that user
// ("the user pays"); without a peer verdict the header is inert.

// POST /configure (billing) is privileged: the app owner/admin roles pass
// as for load/unload, and so does the platform manager role the
// management-service delivers the config with; anything else is refused.
func TestRequireConfigureAuth_OwnerOrPlatformManager(t *testing.T) {
	issuer, mint := jwksTestIDP(t)
	const appID = "3a545cb7-740e-4d31-839b-7341359631a2"
	const ownerRole = "privasys-platform:app:3a545cb7740e4d31839b7341359631a2:owner"
	h := &Handler{
		cfg:          &config.Config{OIDCIssuer: issuer, OIDCAudience: "privasys-platform", AppID: appID},
		oidcVerifier: NewOIDCVerifier(issuer, ""),
	}
	called := false
	gate := h.requireConfigureAuth(func(http.ResponseWriter, *http.Request) { called = true })
	exp := float64(time.Now().Add(time.Hour).Unix())

	for _, tc := range []struct {
		name  string
		roles []string
		code  int
		pass  bool
	}{
		{"owner", []string{ownerRole}, http.StatusOK, true},
		{"platform manager (mgmt service token)", []string{"privasys-platform:manager"}, http.StatusOK, true},
		{"another app's owner", []string{"privasys-platform:app:00000000000000000000000000000000:owner"}, http.StatusForbidden, false},
		{"no roles", nil, http.StatusForbidden, false},
	} {
		called = false
		tok := mint(map[string]any{"iss": issuer, "sub": "u", "exp": exp, "roles": tc.roles})
		rec := httptest.NewRecorder()
		req := httptest.NewRequest("POST", "/configure", nil)
		req.Header.Set("Authorization", "Bearer "+tok)
		gate(rec, req)
		if called != tc.pass || rec.Code != tc.code {
			t.Fatalf("%s: called=%v code=%d (want called=%v code=%d)", tc.name, called, rec.Code, tc.pass, tc.code)
		}
	}

	// No token at all → 401 (the open endpoint found on prod 2026-09-08).
	rec := httptest.NewRecorder()
	gate(rec, httptest.NewRequest("POST", "/configure", nil))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("missing token: code=%d", rec.Code)
	}
}

// A verified caller with no billing account is refused with 402; a billable
// one is served; when the check cannot be made and nothing is cached the
// request fails open.
func TestAuthorizeInference_RejectsCallerWithoutAccount(t *testing.T) {
	issuer, mint := jwksTestIDP(t)
	exp := float64(time.Now().Add(time.Hour).Unix())
	mgmt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("sub") == "billable-user" {
			w.Write([]byte(`{"billable":true}`))
			return
		}
		w.Write([]byte(`{"billable":false}`))
	}))
	defer mgmt.Close()

	h := &Handler{cfg: &config.Config{OIDCIssuer: issuer, AppID: testAppID}, oidcVerifier: NewOIDCVerifier(issuer, "")}
	h.billing.Store(billing.New(billing.Config{AccountID: "acc", ReportURL: mgmt.URL + "/api/v1/enclave/ai-usage", ReportToken: "t"}))

	call := func(sub string) (int, bool) {
		tok := mint(map[string]any{"iss": issuer, "sub": sub, "exp": exp})
		r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
		r.Header.Set("Authorization", "Bearer "+tok)
		rec := httptest.NewRecorder()
		_, ok := h.authorizeInference(rec, r)
		return rec.Code, ok
	}
	if code, ok := call("billable-user"); !ok {
		t.Fatalf("billable caller refused: code=%d", code)
	}
	if code, ok := call("no-account-user"); ok || code != http.StatusPaymentRequired {
		t.Fatalf("caller without account must get 402: ok=%v code=%d", ok, code)
	}

	// Outage, no cache: fail open (the reporter drops the line server-side).
	mgmt.Close()
	h.billing.Store(billing.New(billing.Config{AccountID: "acc", ReportURL: "http://127.0.0.1:1/api/v1/enclave/ai-usage"}))
	if _, ok := call("someone-else"); !ok {
		t.Fatal("unknown billability must fail open")
	}
}

// A spend token verified by the runtime names the PAYING user in the
// X-Privasys-Peer-Payer* headers. It needs no peer verdict (a non-enclave
// caller with a token pays the same way), wins over the relay subject and
// the legacy on-behalf-of header, and carries the spender app + consent
// session into the metering attribution.
func TestResolveCaller_SpendTokenPayer(t *testing.T) {
	issuer, _ := jwksTestIDP(t)
	h := &Handler{cfg: &config.Config{OIDCIssuer: issuer, AppID: testAppID}, oidcVerifier: NewOIDCVerifier(issuer, "")}

	r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	r.Header.Set(payerHeader, " user-pairwise-sub ")
	r.Header.Set(payerAppHeader, "590EBDC31B63401FBBB822D5F3886C5E")
	r.Header.Set(payerSIDHeader, "sid-1")
	r.Header.Set(relaySubHeader, "sealed-user")
	r.Header.Set(peerVerifiedHeader, "true")
	r.Header.Set(peerAppIDHeader, "590ebdc31b63401fbbb822d5f3886c5e")
	r.Header.Set("X-Privasys-On-Behalf-Of", "legacy-user")
	sub, err := h.resolveCaller(r)
	if err != nil || sub != "user-pairwise-sub" {
		t.Fatalf("payer: sub=%q err=%v", sub, err)
	}
	rr := httptest.NewRecorder()
	r2, ok := h.authorizeInference(rr, r)
	if !ok {
		t.Fatalf("authorizeInference refused: %d %s", rr.Code, rr.Body)
	}
	c := callerInfoFromContext(r2.Context())
	if c.Sub != "user-pairwise-sub" || c.App != "590ebdc31b63401fbbb822d5f3886c5e" || c.SID != "sid-1" {
		t.Fatalf("caller attribution: %+v", c)
	}

	// A bearer still wins over the payer header (explicit credential).
	// And without the payer header, no spender app is attributed.
	r3 := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	r3.Header.Set(relaySubHeader, "sealed-user")
	rr3 := httptest.NewRecorder()
	r3b, ok := h.authorizeInference(rr3, r3)
	if !ok {
		t.Fatal("relay caller refused")
	}
	if c := callerInfoFromContext(r3b.Context()); c.Sub != "sealed-user" || c.App != "" || c.SID != "" {
		t.Fatalf("relay attribution: %+v", c)
	}
}

// An app-supplied acting user is never the caller, with or without the
// manager's peer verdict: a verified peer that names a user is metered as
// the app itself. Only the spend-token payer the runtime asserted, a
// bearer, or the relay subject name a person.
func TestResolveCaller_IgnoresAppSuppliedActingUser(t *testing.T) {
	issuer, _ := jwksTestIDP(t)
	h := &Handler{cfg: &config.Config{OIDCIssuer: issuer, AppID: testAppID}, oidcVerifier: NewOIDCVerifier(issuer, "")}

	r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	r.Header.Set(peerVerifiedHeader, "true")
	r.Header.Set(peerAppIDHeader, "590ebdc31b63401fbbb822d5f3886c5e")
	r.Header.Set("X-Privasys-On-Behalf-Of", "user-pairwise-sub")
	if sub, err := h.resolveCaller(r); err != nil || sub != "app:590ebdc31b63401fbbb822d5f3886c5e" {
		t.Fatalf("verified peer naming a user must be metered as the app: sub=%q err=%v", sub, err)
	}
	for _, hdrs := range []map[string]string{
		{"X-Privasys-On-Behalf-Of": "user-pairwise-sub"},
		{peerVerifiedHeader: "false", peerAppIDHeader: "590ebdc31b63401fbbb822d5f3886c5e", "X-Privasys-On-Behalf-Of": "user-pairwise-sub"},
	} {
		r = httptest.NewRequest("POST", "/v1/chat/completions", nil)
		for k, v := range hdrs {
			r.Header.Set(k, v)
		}
		if sub, err := h.resolveCaller(r); err != nil || sub != "" {
			t.Fatalf("unverified app-supplied user %v must stay anonymous: sub=%q err=%v", hdrs, sub, err)
		}
	}
}
