package handler

import (
	"bytes"
	"log"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/privasys/confidential-ai/internal/config"
)

const testAppHex = "3a545cb7740e4d31839b7341359631a2"

// Only a token addressed to this app, or an API key, pays for inference. The
// claims are the ones privasys.id writes for each kind of token.
func TestResolveCaller_OnlyTokensForThisService(t *testing.T) {
	issuer, mint := jwksTestIDP(t)
	exp := float64(time.Now().Add(time.Hour).Unix())
	idToken := map[string]any{"typ": nil, "auth_time": exp, "attestation_level": "x", "nonce": "n", "amr": []string{"webauthn"}}
	with := func(base map[string]any, k string, v any) map[string]any {
		m := map[string]any{k: v}
		for bk, bv := range base {
			m[bk] = bv
		}
		return m
	}
	for _, tc := range []struct {
		name   string
		appID  string
		claims map[string]any
		ok     bool
	}{
		{"API key", testAppID, nil, true},
		{"sign-in for this app", testAppID, map[string]any{"aud": "app:" + testAppHex}, true},
		{"this app among several", testAppID, map[string]any{"aud": []string{"other", "app:" + testAppHex}}, true},
		{"sign-in for another app", testAppID, map[string]any{"aud": "app:00000000000000000000000000000000"}, false},
		{"another site's client", testAppID, map[string]any{"aud": "some-client"}, false},
		{"platform token", testAppID, map[string]any{"aud": "privasys-platform"}, false},
		{"no audience", testAppID, map[string]any{"aud": nil}, false},
		{"audience that only starts the same", testAppID, map[string]any{"aud": "app:" + testAppHex + "0"}, false},
		{"ID token for this app", testAppID, with(idToken, "aud", "app:"+testAppHex), false},
		{"ID token with the API key audience", testAppID, with(idToken, "aud", inferenceKeyAudience), false},
		{"vault approval", testAppID, map[string]any{"vault_op": "abc"}, false},
		{"empty vault approval", testAppID, map[string]any{"vault_op": ""}, false},
		{"API key, app without an id", "", nil, false},
		{"app: with no id, app without an id", "", map[string]any{"aud": "app:"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := &Handler{cfg: &config.Config{OIDCIssuer: issuer, AppID: tc.appID}, oidcVerifier: NewOIDCVerifier(issuer, "")}
			claims := map[string]any{"iss": issuer, "sub": "user-1", "exp": exp}
			for k, v := range tc.claims {
				claims[k] = v
			}
			tok := mint(claims)
			for _, hdr := range []string{"Authorization", "X-App-Auth", "X-Api-Key"} {
				v := tok
				if hdr == "Authorization" {
					v = "Bearer " + tok
				}
				r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
				r.Header.Set(hdr, v)
				// A refused token is never replaced by another identity.
				r.Header.Set(relaySubHeader, "someone-else")
				rec := httptest.NewRecorder()
				r2, ok := h.authorizeInference(rec, r)
				if ok != tc.ok {
					t.Fatalf("%s: ok=%v, want %v (%d %s)", hdr, ok, tc.ok, rec.Code, rec.Body)
				}
				if ok && callerFromContext(r2.Context()) != "user-1" {
					t.Errorf("%s: caller=%q", hdr, callerFromContext(r2.Context()))
				}
				if !ok && (rec.Code != http.StatusUnauthorized || !strings.Contains(rec.Body.String(), "create an API key or sign in again")) {
					t.Errorf("%s: %d %s", hdr, rec.Code, rec.Body)
				}
			}
		})
	}
}

// The log names the audience once, cut and quoted, and nothing else of the token.
func TestRefusedAudiencesLog(t *testing.T) {
	var buf bytes.Buffer
	old := log.Writer()
	log.SetOutput(&buf)
	defer log.SetOutput(old)
	var s refusedAudiences
	long := &OIDCClaims{Subject: "the-person", SID: "the-session", Audiences: []string{"evil\nline " + strings.Repeat("a", 500)}}
	s.note(long)
	s.note(long)
	out := buf.String()
	if strings.Count(out, "\n") != 1 || len(out) > 200 || strings.Contains(out, "the-person") || strings.Contains(out, "the-session") {
		t.Fatalf("log: %q", out)
	}
	for i := 0; i < 3*maxRefusedAudiences; i++ {
		s.note(&OIDCClaims{Audiences: []string{strings.Repeat("b", i%60) + string(rune('A'+i%26))}})
	}
	if len(s.seen) > maxRefusedAudiences {
		t.Fatalf("%d audiences kept", len(s.seen))
	}
}
