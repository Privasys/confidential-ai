package handler

import (
	"bufio"
	"bytes"
	"context"
	crand "crypto/rand"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/privasys/confidential-ai/internal/billing"
	"github.com/privasys/confidential-ai/internal/config"
	"github.com/privasys/confidential-ai/internal/models"
	"github.com/privasys/confidential-ai/internal/reproducibility"
)

// BuildCommit and BuildVersion identify this build. Stamped at image
// build time via -ldflags "-X ..." (see Dockerfile.prod); empty on
// unstamped dev builds. Exposed on /healthz so clients (e.g. the chat
// front-end's build-info footer) can show and link the exact backend
// commit alongside their own.
var (
	BuildCommit  string
	BuildVersion string
)

// Handler is the HTTP handler that proxies to vLLM and injects
// reproducibility metadata into every response.
type Handler struct {
	cfg    *config.Config
	client *http.Client
	// saltKey keys the per-caller session cache_salt HMAC (see
	// cache_salt.go). Per-process: the prefix cache dies with the vLLM
	// engine this proxy supervises, so the key never needs to persist.
	saltKey []byte

	// fleet coordinates the vLLM instances (generate, embed, rerank,
	// transcribe). nil in legacy mode (vLLM started by entrypoint.sh,
	// single model).
	fleet *models.Fleet

	// taskInstance, when non-nil, replaces fleet.Instance for the routes
	// that read one instance (transcribe.go): tests serve a ready instance
	// from a fake upstream without starting vLLM. nil in production.
	taskInstance func(models.Task) servingInstance

	// oidcVerifier is non-nil when OIDCIssuer is configured. It validates
	// platform bearer tokens offline (JWKS) so privileged endpoints
	// (model load/unload) can owner-gate on this app's config role, mirroring
	// the enclave manager's own configure-authz gate.
	oidcVerifier *OIDCVerifier

	// revoked, when non-nil, is the polled set of revoked session ids. An
	// inference token whose sid is revoked is rejected (API-key revocation
	// without a per-request callout).
	revoked *revokedSet

	// credDisagreements records the X-App-Auth-versus-client-header
	// disagreements already reported, so a misconfigured caller cannot
	// flood the log (see noteCredentialDisagreement).
	credDisagreements struct {
		sync.Mutex
		seen map[string]struct{}
	}

	// refusedAudiences logs the audiences of tokens refused for inference.
	refusedAudiences refusedAudiences

	// billing meters completed inference and gates requests at zero
	// balance (the pricing model). Held behind an atomic pointer
	// because POST /configure can swap the live Reporter at runtime
	// (env vars are not deliverable to container apps; billing config
	// arrives via the configure-then-freeze pattern). nil/Load()==nil
	// means metering is not configured. All Reporter methods are
	// nil-safe.
	billing atomic.Pointer[billing.Reporter]
	// billingMu serializes Reconfigure/Start so the stop-old/start-new
	// swap is atomic with respect to itself.
	billingMu sync.Mutex
	// billingBaseCtx is the server lifetime context the reporter loops
	// derive from; set by StartBilling. billingStop cancels the loop of
	// the currently-installed Reporter.
	billingBaseCtx context.Context
	billingStop    context.CancelFunc

	// ready is set to 1 once the vLLM upstream health check succeeds.
	// Used only in legacy mode (when model is loaded at boot via entrypoint.sh).
	ready atomic.Int32

	// Metrics
	requestsTotal  atomic.Int64
	requestsFailed atomic.Int64
}

// New creates a Handler with the given config and model fleet.
// If fleet is nil, falls back to legacy mode (polling vLLM at startup).
//
// This is an inference app and nothing else: it serves the models it loads
// and calls no other enclave. The agent loop that once ran tools from here
// (MCP servers, tool grants, the Drive RAG built-in) moved to the Privasys
// Harness, which dispatches its own tools client-side and reaches this app
// as an attested peer.
func New(cfg *config.Config, fleet *models.Fleet) *Handler {
	h := &Handler{
		cfg:     cfg,
		fleet:   fleet,
		saltKey: newSaltKey(),
		client: &http.Client{
			Timeout: 5 * time.Minute, // LLM inference can be slow
		},
	}
	// Legacy mode: poll vLLM health at startup if the fleet is not used.
	if fleet == nil && cfg.ModelName != "" {
		go h.pollUpstreamReady()
	}
	if cfg.OIDCIssuer != "" {
		h.oidcVerifier = NewOIDCVerifier(cfg.OIDCIssuer, cfg.OIDCAudience)
		log.Printf("[auth] OIDC load/unload gate enabled — owner-gated (issuer=%s, app=%s)", cfg.OIDCIssuer, cfg.AppID)
		revokedURL := cfg.RevokedSidsURL
		if revokedURL == "" {
			revokedURL = strings.TrimRight(cfg.OIDCIssuer, "/") + "/sessions/revoked"
		}
		h.revoked = newRevokedSet(revokedURL, cfg.RevokedSidsInterval)
		log.Printf("[auth] revoked-sid poll enabled (url=%s)", revokedURL)
	}
	modelSlug := cfg.BillingModel
	if modelSlug == "" {
		modelSlug = cfg.ModelName
	}
	relayURL, relayToken := usageRelay()
	if rep := billing.New(billing.Config{
		AccountID:   cfg.BillingAccountID,
		ReportURL:   cfg.UsageReportURL,
		ReportToken: cfg.UsageReportToken,
		Model:       modelSlug,
		RelayURL:    relayURL,
		RelayToken:  relayToken,
	}); rep != nil {
		h.billing.Store(rep)
		log.Printf("[billing] inference metering enabled (relay=%t, account=%s, model=%s)", relayURL != "", cfg.BillingAccountID, modelSlug)
	}
	// Fail-closed pricing (off unless --price-check): every model load,
	// boot restores included, waits for the control plane to confirm a price.
	if cfg.PriceCheck && fleet != nil {
		fleet.SetPriceCheck(h.checkPrices)
		log.Printf("[billing] price check on: a model without a price will not load")
	}
	return h
}

// StartBilling starts the background usage-reporting loop, if metering is
// enabled. It records the server lifetime context so that a later
// ReconfigureBilling (via POST /configure) can start the swapped-in
// Reporter. Safe to call when metering is disabled (no-op loop).
func (h *Handler) StartBilling(ctx context.Context) {
	h.billingMu.Lock()
	defer h.billingMu.Unlock()
	h.billingBaseCtx = ctx
	if rep := h.billing.Load(); rep != nil {
		loopCtx, cancel := context.WithCancel(ctx)
		rep.Start(loopCtx)
		h.billingStop = cancel
	}
	// Start the revoked-sid poller on the same server lifetime (no-op when nil
	// or unconfigured).
	h.revoked.Start(ctx)
}

// ReconfigureBilling atomically swaps the live billing Reporter to one
// built from cfg (or disables metering when cfg is disabled). The
// previous Reporter's loop is cancelled and the new one is started under
// the server lifetime context recorded by StartBilling. Safe for
// concurrent callers; the hot path reads h.billing.Load() lock-free.
func (h *Handler) ReconfigureBilling(cfg billing.Config) {
	h.billingMu.Lock()
	defer h.billingMu.Unlock()
	if h.billingStop != nil {
		h.billingStop()
		h.billingStop = nil
	}
	rep := billing.New(cfg)
	if rep != nil && h.billingBaseCtx != nil {
		loopCtx, cancel := context.WithCancel(h.billingBaseCtx)
		rep.Start(loopCtx)
		h.billingStop = cancel
	}
	h.billing.Store(rep)
	if rep != nil {
		log.Printf("[billing] inference metering (re)configured (account=%s, model=%s)", cfg.AccountID, cfg.Model)
	} else {
		log.Printf("[billing] inference metering disabled by configure")
	}
}

// billingReporter returns the currently-installed Reporter (possibly nil).
// All Reporter methods are nil-safe, so callers can chain directly.
func (h *Handler) billingReporter() *billing.Reporter { return h.billing.Load() }

// generateModelSlug returns the chat model's canonical slug for usage
// attribution. Every metered request now stamps its serving model
// explicitly (per-line `model` on the usage wire), so the platform's
// billing configure no longer needs a billing_model at all — deploys
// with a fresh volume get correct pricing without anyone knowing which
// model the owner will load.
func (h *Handler) generateModelSlug() string {
	if h.fleet != nil {
		if n := h.fleet.Generate().ModelName(); n != "" {
			return n
		}
	}
	if h.cfg.BillingModel != "" {
		return h.cfg.BillingModel
	}
	return h.cfg.ModelName
}

// pollUpstreamReady polls vLLM's /health endpoint until it returns 200,
// then sets h.ready to 1. This runs in the background so the proxy can
// serve user-friendly "loading" responses while the model warms up.
func (h *Handler) pollUpstreamReady() {
	client := &http.Client{Timeout: 5 * time.Second}
	for {
		resp, err := client.Get(h.cfg.VLLMUpstream + "/health")
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				h.ready.Store(1)
				return
			}
		}
		time.Sleep(5 * time.Second)
	}
}

// IsReady returns whether inference is available. In fleet mode this is
// the AGGREGATE readiness: every configured model (generate + embed +
// rerank + transcribe as desired) must be serving — the configure-then-freeze gate
// covers all of them.
func (h *Handler) IsReady() bool {
	if h.fleet != nil {
		return h.fleet.IsReady()
	}
	return h.ready.Load() == 1
}

// generateReady reports whether the generate instance is serving. The
// generation routes need only that model: the fleet loads the pooling
// instances after it (about 1 min 45 s more at Imperial), and their own
// routes check their own instance, so chat need not wait for them.
// IsReady stays the aggregate for /readiness and the status document.
func (h *Handler) generateReady() bool {
	if h.fleet != nil {
		return h.fleet.TaskReady(models.TaskGenerate)
	}
	return h.ready.Load() == 1
}

// NotReadyMessage describes WHY inference is unavailable. The historic
// catch-all "Model is loading" was actively misleading when the
// manager was idle (no load ever requested) or a load had failed. In
// fleet mode the aggregate message names WHICH model is still loading.
func (h *Handler) NotReadyMessage() string {
	if h.fleet == nil {
		return "Model is loading, please wait..."
	}
	switch s := h.fleet.Status(); s.State {
	case models.StateLoading:
		if s.Message != "" {
			return "Loading: " + s.Message
		}
		return "Model is loading, please wait..."
	case models.StateFailed:
		return "Model load failed: " + s.Error + ". Retry via POST /v1/models/load."
	default:
		return "No model loaded. Load one via POST /v1/models/load."
	}
}

// RegisterRoutes adds all endpoints to the given mux.
func (h *Handler) RegisterRoutes(mux *http.ServeMux) {
	mux.HandleFunc("POST /v1/chat/completions", h.chatCompletions)
	// The same model over the Anthropic Messages wire (messages.go): vLLM
	// serves it, and this proxy adds the same attestation, metering and
	// reproducibility it adds to chat completions.
	mux.HandleFunc("POST /v1/messages", h.messages)
	mux.HandleFunc("POST /v1/messages/count_tokens", h.countTokens)
	mux.HandleFunc("POST /v1/watermark/detect", h.watermarkDetect)
	mux.HandleFunc("POST /v1/completions", h.completions)
	mux.HandleFunc("POST /v1/embeddings", h.embeddings)
	mux.HandleFunc("POST /v1/rerank", h.rerank)
	mux.HandleFunc("POST /v1/audio/transcriptions", h.transcriptions)
	mux.HandleFunc("GET /v1/models", h.models)
	mux.HandleFunc("POST /v1/models", h.models)
	mux.HandleFunc("POST /v1/models/load", h.requireLoadAuth(h.modelsLoad))
	mux.HandleFunc("GET /v1/models/status", h.modelsStatus)
	// POST too: the platform call path (privasys apps call) always POSTs.
	mux.HandleFunc("POST /v1/models/status", h.modelsStatus)
	mux.HandleFunc("POST /v1/models/unload", h.requireLoadAuth(h.modelsUnload))
	mux.HandleFunc("GET /readiness", h.readiness)
	mux.HandleFunc("GET /health", h.health)
	mux.HandleFunc("POST /health", h.health)
	mux.HandleFunc("GET /healthz", h.health)
	mux.HandleFunc("POST /healthz", h.health)
	mux.HandleFunc("GET /.well-known/attestation-extensions", h.attestationExtensions)
	mux.HandleFunc("GET /.well-known/served-models", h.servedModels)
	mux.HandleFunc("GET /metrics", h.metrics)
	// POST too, like /health: the platform's call path (privasys apps call)
	// always POSTs, and GET routes outside .well-known are only reachable
	// over the sealed transport, which left no way to read them from the CLI.
	mux.HandleFunc("POST /metrics", h.metrics)
	// Billing configure is a privileged surface: it names where usage
	// reports go and the bearer they carry, so an open endpoint lets anyone
	// reachable over the RA-TLS-direct leg disable metering or steal the
	// usage-report token (found open on prod 2026-09-08). The platform
	// delivers it with its manager service token; the owner may too.
	mux.HandleFunc("POST /configure", h.requireConfigureAuth(h.configure))
}

// platformManagerRole is the role the management-service's own service
// account carries (the enclave manager gates its mutating API on it). It
// authorises the platform-driven configure surfaces of this app.
func (h *Handler) platformManagerRole() string {
	aud := h.cfg.OIDCAudience
	if aud == "" {
		aud = "privasys-platform"
	}
	return aud + ":manager"
}

// requireConfigureAuth gates the billing configure endpoint: the app's
// owner/admin config roles (like load/unload) OR the platform manager role
// the management-service delivers the config with on every deploy.
func (h *Handler) requireConfigureAuth(next http.HandlerFunc) http.HandlerFunc {
	return h.requireRoleAuth(next, func() []string {
		return append(h.loadRoles(), h.platformManagerRole())
	})
}

// requireLoadAuth gates model load/unload. The caller must present a platform
// bearer carrying this app's owner or admin config role (loadRoles) — model
// load/unload is this app's configure surface and is owner-gated like every
// other app's configure (the configure-authz standard). The owner drives it
// from the CLI/portal on their own bearer. There is no static-token
// break-glass and no unauthenticated mode; see requireRoleAuth.
//
// loadRoles is the set of roles that authorise model load/unload: this app's
// per-app owner and admin config roles, so load/unload is owner-gated exactly
// like every other app's configure (the configure-authz standard — the owner
// drives it from the CLI/portal on their own platform bearer). The roles are
// keyed on the canonical hex app id — the same encoding the IdP pins
// ([0-9a-f]{32}) and OID 3.6 uses — built from AppID (PRIVASYS_APP_ID, a
// hyphenated UUID). Returns nil when no app id is injected, which fails closed.
func (h *Handler) loadRoles() []string {
	hexID := strings.ReplaceAll(h.cfg.AppID, "-", "")
	if hexID == "" {
		return nil
	}
	// The app-role prefix is the platform audience — an IdP-wide constant, not
	// this app's token-aud check. Mirror the management-service's platformAudience
	// exactly (first OIDC_AUDIENCE, else "privasys-platform") so the role we build
	// is byte-identical to the one the IdP grants.
	aud := h.cfg.OIDCAudience
	if aud == "" {
		aud = "privasys-platform"
	}
	return []string{
		aud + ":app:" + hexID + ":owner",
		aud + ":app:" + hexID + ":admin",
	}
}

func (h *Handler) requireLoadAuth(next http.HandlerFunc) http.HandlerFunc {
	return h.requireRoleAuth(next, h.loadRoles)
}

// requireRoleAuth is the shared gate behind requireLoadAuth and
// requireConfigureAuth: the runtime's statement that it verified this app's
// owner or admin (configuregrant.go), or, where the runtime states nothing, a
// verified platform bearer carrying one of roles(). There is no other way in.
//
// It used to have two more. A non-empty static LoadToken was accepted as a
// break-glass, and — the part that mattered — when NEITHER a verifier nor a
// token was configured the endpoint was served with no authentication at all,
// as "dev mode". That made unauthenticated the state a deployment reached by
// omission rather than by choice, which is how it was reported on 2026-09-17.
//
// Both are gone. The per-app owner/admin role already took precedence over the
// break-glass on every configured deployment, so nothing that was working
// through the supported path changes. A deployment with no verifier now
// refuses these endpoints instead of opening them: an operator who cannot
// prove they own the app cannot load a model into it.
func (h *Handler) requireRoleAuth(next http.HandlerFunc, roles func() []string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if granted, stated := configureGranted(r); stated {
			if !granted {
				writeError(w, http.StatusUnauthorized, "malformed "+configureGrantHeader)
				return
			}
			next(w, r)
			return
		}
		if h.oidcVerifier == nil {
			// Fail closed. Previously this served the request.
			writeError(w, http.StatusServiceUnavailable,
				"no OIDC verifier is configured, so ownership of this app cannot be checked")
			return
		}
		authz := r.Header.Get("Authorization")
		if !strings.HasPrefix(authz, "Bearer ") {
			writeError(w, http.StatusUnauthorized, "missing bearer token")
			return
		}
		token := strings.TrimPrefix(authz, "Bearer ")

		claims, err := h.oidcVerifier.Verify(r.Context(), token)
		if err != nil {
			writeError(w, http.StatusUnauthorized, "invalid token")
			return
		}
		// Model load/unload IS this app's configure surface, so it is
		// owner-gated like every other app (the configure-authz standard):
		// the caller's platform bearer carries
		// <audience>:app:<hex>:owner|admin for THIS app.
		//
		// roles() returns nil when no app id is injected, which fails closed
		// here because no role can match an empty set.
		for _, role := range roles() {
			if claims.HasRole(role) {
				next(w, r)
				return
			}
		}
		writeError(w, http.StatusForbidden, "requires the app owner/admin role for this app")
	}
}

// chatCompletions proxies to vLLM /v1/chat/completions.
func (h *Handler) chatCompletions(w http.ResponseWriter, r *http.Request) {
	h.generate(w, r, "/v1/chat/completions", wireChat)
}

// generate serves one generate request on the given upstream route in the
// given wire shape (messages.go). Every request, with or without client
// tools, streamed or not, takes the same path: the caller is authorised and
// metered, the prefix cache is salted to the caller, and the seed, sampling
// and clock are pinned. Only the reproducibility record is optional: without
// X-Privasys-Reproducibility the response is the stock OpenAI or Anthropic
// one, so strict clients (Zed rejects any `data:` frame that is not a chat
// chunk) see nothing they do not expect. Tools are always the client's: this
// app dispatches nothing.
//
// An earlier version sent tool-carrying requests without the header down a
// raw pass-through, which skipped the cache salt and, when streamed, the
// metering.
func (h *Handler) generate(w http.ResponseWriter, r *http.Request, path string, wr wire) {
	r, ok := h.authorizeInference(w, r)
	if !ok {
		return
	}
	h.proxyWithReproducibility(w, r, path, wr)
}

// completions proxies to vLLM /v1/completions with reproducibility.
func (h *Handler) completions(w http.ResponseWriter, r *http.Request) {
	r, ok := h.authorizeInference(w, r)
	if !ok {
		return
	}
	// The legacy completions wire shares the chat shapes.
	h.proxyWithReproducibility(w, r, "/v1/completions", wireChat)
}

// embeddings proxies to the fleet's embed instance (/v1/embeddings,
// OpenAI-compatible). Same mandatory inference auth and freeze gate as
// chat: the caller is the authenticated principal (e.g. forwarded by the
// Drive enclave) and usage debits THAT principal's account, metered
// under the embedding model's own slug.
func (h *Handler) embeddings(w http.ResponseWriter, r *http.Request) {
	r, ok := h.authorizeInference(w, r)
	if !ok {
		return
	}
	h.proxyPooling(w, r, models.TaskEmbed, "/v1/embeddings")
}

// rerank proxies to the fleet's rerank instance (/v1/rerank, served as
// sequence classification; score = the yes-logit). Input-token metering
// only — the score output is negligible.
func (h *Handler) rerank(w http.ResponseWriter, r *http.Request) {
	r, ok := h.authorizeInference(w, r)
	if !ok {
		return
	}
	h.proxyPooling(w, r, models.TaskRerank, "/v1/rerank")
}

// proxyPooling forwards a request to a pooling instance (embed/rerank)
// and returns the response. Non-streaming by nature (both APIs return a
// single JSON document). Meters input tokens under the instance's model
// slug; with the X-Privasys-Reproducibility opt-in the response gains a
// compact reproducibility block (model digest + serving config).
func (h *Handler) proxyPooling(w http.ResponseWriter, r *http.Request, task models.Task, path string) {
	if h.fleet == nil {
		writeError(w, http.StatusNotImplemented, string(task)+" is not available (legacy mode)")
		return
	}
	inst := h.fleet.Instance(task)
	if !inst.IsReady() {
		msg := string(task) + " model is not loaded"
		if s := inst.Status(); s.State == models.StateLoading {
			msg = string(task) + " model is loading: " + s.Message
		}
		writeError(w, http.StatusServiceUnavailable, msg+". Configure one via POST /v1/models/load.")
		return
	}
	// Balance gate: same pricing model as chat inference.
	if h.billingReporter().Frozen() {
		writeError(w, http.StatusPaymentRequired, "Account is out of credit. Add credit to continue.")
		return
	}
	h.requestsTotal.Add(1)

	body, err := io.ReadAll(io.LimitReader(r.Body, 10<<20))
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadRequest, "failed to read request body")
		return
	}

	upstream := inst.Upstream() + path
	proxyReq, err := http.NewRequestWithContext(r.Context(), "POST", upstream, bytes.NewReader(body))
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadGateway, "failed to create upstream request")
		return
	}
	proxyReq.Header.Set("Content-Type", "application/json")

	resp, err := h.client.Do(proxyReq)
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadGateway, fmt.Sprintf("vLLM upstream error: %v", err))
		return
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(io.LimitReader(resp.Body, 50<<20))
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadGateway, "failed to read upstream response")
		return
	}

	if resp.StatusCode != http.StatusOK {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(resp.StatusCode)
		w.Write(respBody)
		return
	}

	// Meter input tokens under this instance's slug. Embeddings report
	// usage.prompt_tokens; the rerank API may only carry total_tokens —
	// for a scorer they are the same thing (no completion tokens).
	if rep := h.billingReporter(); rep != nil {
		if id, in, ok := extractPoolingUsage(respBody); ok {
			rep.RecordFor(id, callerInfoFromContext(r.Context()), inst.ModelName(), in, 0)
		}
	}

	if wantsReproducibility(r) {
		var doc map[string]any
		if json.Unmarshal(respBody, &doc) == nil {
			doc["reproducibility"] = reproducibility.NewPoolingMetadata(
				string(task),
				inst.ModelName(),
				inst.ModelDigest(),
				h.cfg.VLLMVersion,
				h.cfg.CUDAVersion,
				h.cfg.GPUType,
				h.cfg.ImageDigest,
				h.cfg.TeeType,
			)
			if out, err := json.Marshal(doc); err == nil {
				respBody = out
			}
		}
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	w.Write(respBody)
}

// extractPoolingUsage parses the billable input-token count from an
// embeddings/rerank response. ok is false when no usage block is present.
func extractPoolingUsage(body []byte) (id string, in int64, ok bool) {
	var e struct {
		ID    string `json:"id"`
		Usage *struct {
			PromptTokens int64 `json:"prompt_tokens"`
			TotalTokens  int64 `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(body, &e); err != nil || e.Usage == nil {
		return "", 0, false
	}
	in = e.Usage.PromptTokens
	if in == 0 {
		in = e.Usage.TotalTokens
	}
	return e.ID, in, in > 0
}

// models proxies the /v1/models endpoint directly.
func (h *Handler) models(w http.ResponseWriter, r *http.Request) {
	if !h.generateReady() {
		writeError(w, http.StatusServiceUnavailable, h.NotReadyMessage())
		return
	}
	h.proxyDirect(w, r, "/v1/models")
}

// proxyWithReproducibility reads the request, proxies to vLLM, then
// wraps the response with reproducibility metadata.
// Supports both streaming (SSE) and non-streaming responses.
func (h *Handler) proxyWithReproducibility(w http.ResponseWriter, r *http.Request, path string, wr wire) {
	if !h.generateReady() {
		writeError(w, http.StatusServiceUnavailable, h.NotReadyMessage())
		return
	}

	// Balance gate (the pricing model): refuse inference once the
	// account is out of credit. The freeze state is maintained by the
	// billing reporter from the management-service's usage responses.
	if h.billingReporter().Frozen() {
		writeError(w, http.StatusPaymentRequired, "Account is out of credit. Add credit to continue.")
		return
	}

	h.requestsTotal.Add(1)

	// Read the incoming request body
	body, err := io.ReadAll(io.LimitReader(r.Body, 10<<20)) // 10 MiB limit
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadRequest, "failed to read request body")
		return
	}

	// Parse request to extract sampling parameters for metadata
	var reqParams requestParams
	if err := json.Unmarshal(body, &reqParams); err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadRequest, "invalid JSON request body")
		return
	}

	// Default to a random seed (echoed in the reproducibility block) so
	// chat output varies naturally yet every response stays replayable.
	if reqParams.Seed == nil {
		defaultSeed := newSeed()
		reqParams.Seed = &defaultSeed
	}
	// Ensure seed is always sent to vLLM for reproducibility
	reqWithSeed, err := injectSeed(body, *reqParams.Seed)
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusInternalServerError, "failed to inject seed")
		return
	}

	// Make the effective sampling explicit. A request that omits
	// temperature / top_p / top_k is sampled by vLLM with the model's
	// generation_config.json (Qwen3.6: 1.0 / 0.95 / 20), so those values
	// go into the forwarded body when absent and into the block below —
	// a replay that pins "what the block said" then samples exactly as the
	// original did. This handler used to report 1 / 1 / none for such a
	// request, and every pinned replay of a client that omitted them
	// diverged from its original on a provably deterministic engine
	// (2026-09-10).
	defaults := models.GenerationDefaults{Temperature: 1.0, TopP: 1.0, TopK: -1}
	if h.fleet != nil {
		if gen := h.fleet.Generate(); gen != nil {
			defaults = gen.GenerationDefaults()
		}
	}
	var eff models.GenerationDefaults
	reqWithSeed, eff, err = injectSamplingDefaults(reqWithSeed, defaults)
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusInternalServerError, "failed to inject sampling defaults")
		return
	}
	reqParams.Temperature = eff.Temperature
	reqParams.TopP = eff.TopP
	reqParams.TopK = eff.TopK

	// The instance watermark is opt-in per request (models/watermark.go).
	var wantMark bool
	reqWithSeed, wantMark, err = optInWatermarking(reqWithSeed)
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusInternalServerError, "failed to set watermarking")
		return
	}
	markID := ""
	if wantMark && reqParams.Temperature > 0 && h.fleet != nil && h.fleet.Generate() != nil {
		markID = h.fleet.Generate().WatermarkKeyID()
	}

	// Inject the per-request dynamic context (wall clock) at the tail of the
	// last user message (see injectDynamicContext), and record it for
	// reproducible replay. Tail placement keeps the system prompt and the
	// conversation history a stable, cacheable prefix.
	dynCtx := dynamicContext(r)
	reqWithSeed, err = injectDynamicContext(reqWithSeed, dynCtx)
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusInternalServerError, "failed to inject context")
		return
	}

	// Scope the vLLM prefix cache for this request (see cache_salt.go):
	// caller-partitioned reuse by default, zero reuse in strict mode.
	kvMode := kvCacheModeSession
	if wantsStrictReproducibility(r) {
		kvMode = kvCacheModeStrict
	}
	reqWithSeed, err = injectCacheSalt(reqWithSeed, h.cacheSalt(r, kvMode))
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusInternalServerError, "failed to inject cache salt")
		return
	}

	// Billing (the pricing model): when metering is enabled, streaming
	// responses carry no token usage unless we ask vLLM for it. Inject
	// stream_options.include_usage so the upstream emits a final usage
	// chunk; we record it and (unless the client opted in itself) strip it
	// from the forwarded stream so the response shape is unchanged.
	if wr.isMessages() {
		if reqWithSeed, err = budgetlessThinkingToAdaptive(reqWithSeed); err != nil {
			h.requestsFailed.Add(1)
			writeError(w, http.StatusInternalServerError, "failed to read thinking")
			return
		}
	}

	var meter *meterCtx
	if rep := h.billingReporter(); rep != nil {
		meter = &meterCtx{reporter: rep, caller: callerInfoFromContext(r.Context()), model: h.generateModelSlug()}
		// The chat wire reports no usage on a stream unless asked, and the
		// synthetic chunk is stripped again unless the client asked itself.
		// The Messages wire needs neither: vLLM's own converter asks the
		// engine for usage, and the events that carry it (message_start,
		// message_delta) are part of that protocol, so they stay.
		if reqParams.Stream && !wr.isMessages() {
			clientHadUsage := false
			reqWithSeed, clientHadUsage = injectStreamUsage(reqWithSeed)
			meter.suppressUsage = !clientHadUsage
		}
	}

	// The `model` field is forwarded verbatim. The proxy never silently
	// rewrites it: callers are expected to send the canonical name that
	// vLLM is serving (which is exactly what `GET /v1/models` and the
	// management-service instance discovery endpoint publish). If the
	// name does not match what vLLM has loaded, vLLM returns its own
	// 404 - that is the correct behaviour, since silently switching the
	// model would invalidate the reproducibility metadata that this
	// endpoint promises.

	// Forward to vLLM
	upstream := h.cfg.VLLMUpstream + path
	proxyReq, err := http.NewRequestWithContext(r.Context(), "POST", upstream, bytes.NewReader(reqWithSeed))
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadGateway, "failed to create upstream request")
		return
	}
	proxyReq.Header.Set("Content-Type", "application/json")

	resp, err := h.client.Do(proxyReq)
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadGateway, fmt.Sprintf("vLLM upstream error: %v", err))
		return
	}
	defer resp.Body.Close()

	// Build reproducibility metadata.
	// Use dynamic model info from the fleet's generate instance if
	// available, else fall back to config.
	modelName := h.cfg.ModelName
	quantization := h.cfg.Quantization
	if h.fleet != nil {
		gen := h.fleet.Generate()
		if n := gen.ModelName(); n != "" {
			modelName = n
		}
		if q := gen.Quantization(); q != "" {
			quantization = q
		}
	}
	meta := reproducibility.NewMetadata(
		*reqParams.Seed,
		reqParams.Temperature,
		reqParams.TopP,
		reqParams.TopK,
		reqParams.MaxTokens,
		modelName,
		quantization,
		h.cfg.VLLMVersion,
		h.cfg.CUDAVersion,
		h.cfg.GPUType,
		h.cfg.ImageDigest,
		h.cfg.TeeType,
		h.cfg.BatchInvariance,
	)
	meta.DynamicContext = dynCtx
	meta.KVCacheMode = kvMode
	meta.Watermark = markID

	wantRepro := wantsReproducibility(r)
	if reqParams.Stream {
		h.proxyStream(w, resp, meta, wantRepro, meter, wr)
	} else {
		h.proxyNonStream(w, resp, meta, wantRepro, meter, wr)
	}
}

// meterCtx carries per-request billing state into the proxy response path.
// nil when inference metering is disabled.
type meterCtx struct {
	reporter *billing.Reporter
	// caller is the verified end-user subject usage is attributed to (empty =
	// deployment-owner account), plus the spender app behind a spend token.
	caller billing.Caller
	// model is the serving instance's slug (empty = the reporter's default
	// model, i.e. the chat LLM; the embed/rerank paths set their own slug so
	// each model meters under its own ledger resource).
	model string
	// suppressUsage strips the synthetic stream usage chunk we injected via
	// stream_options.include_usage so a client that did not opt in still sees
	// an unchanged stream.
	suppressUsage bool
}

// record forwards extracted token counts to the reporter. Safe on nil.
func (m *meterCtx) record(requestID string, in, out int64) {
	if m == nil {
		return
	}
	m.reporter.RecordFor(requestID, m.caller, m.model, in, out)
}

// wantsReproducibility reports whether the caller opted in to the
// privasys-specific reproducibility extension. Without the opt-in we
// emit a stock OpenAI response so strict clients (e.g. Zed) don't
// reject the trailing `data: {"reproducibility":...}` SSE frame.
// Our chat front-end and SDK set this header; OpenAI-compatible
// integrations don't.
func wantsReproducibility(r *http.Request) bool {
	v := r.Header.Get("X-Privasys-Reproducibility")
	return v != "" && v != "0" && !strings.EqualFold(v, "false")
}

// proxyNonStream handles non-streaming responses: read full body, inject metadata.
func (h *Handler) proxyNonStream(w http.ResponseWriter, resp *http.Response, meta *reproducibility.Metadata, wantRepro bool, meter *meterCtx, wr wire) {
	respBody, err := io.ReadAll(io.LimitReader(resp.Body, 50<<20)) // 50 MiB limit
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadGateway, "failed to read upstream response")
		return
	}

	// If vLLM returned an error, pass it through
	if resp.StatusCode != http.StatusOK {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(resp.StatusCode)
		w.Write(respBody)
		return
	}

	// Meter token usage from the upstream body (present in every successful
	// vLLM completion, regardless of the reproducibility opt-in).
	if id, in, out, ok := wr.usage(respBody); ok {
		meter.record(id, in, out)
	}
	meta.CachedTokens = wr.cachedTokens(respBody)

	if !wantRepro {
		// Pass the upstream body through verbatim.
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write(respBody)
		return
	}

	// Parse vLLM response and inject metadata
	var vllmResp map[string]any
	if err := json.Unmarshal(respBody, &vllmResp); err != nil {
		// If we can't parse, still return the original + metadata as wrapper
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		json.NewEncoder(w).Encode(map[string]any{
			"response":        json.RawMessage(respBody),
			"reproducibility": meta,
		})
		return
	}

	vllmResp["reproducibility"] = meta

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	json.NewEncoder(w).Encode(vllmResp)
}

// proxyStream handles streaming SSE responses from vLLM.
//
// Forwarding strategy: read **whole SSE events** (`data: …\n\n` /
// `event: …\ndata: …\n\n`) and forward each one as a single Write +
// Flush. Two reasons:
//
//   - Each downstream sealed frame (sessionrelay) becomes one complete
//     SSE event. The browser SSE parser fires per frame, so the chat
//     UI sees one delta per pacing tick instead of "data line then
//     blank line" arriving as two AEAD frames (which doubled per-token
//     overhead and added nothing usable).
//   - The previous implementation used a `bufio.Scanner` line loop and
//     an `fmt.Fprintf("%s\n", line)` per line, which split each event
//     across two Write+Flush calls. Switching to event-aligned
//     forwarding removes that latency artefact and the redundant
//     formatting cost on the hot path.
//
// We also short-circuit `data: [DONE]` so the metadata event is
// emitted *before* the sentinel even when vLLM packs both lines into
// one TCP read.
func (h *Handler) proxyStream(w http.ResponseWriter, resp *http.Response, meta *reproducibility.Metadata, wantRepro bool, meter *meterCtx, wr wire) {
	if resp.StatusCode != http.StatusOK {
		// Error responses are not streamed; read and pass through.
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(resp.StatusCode)
		w.Write(body)
		return
	}

	flusher, ok := w.(http.Flusher)
	if !ok {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusInternalServerError, "streaming not supported")
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	br := bufio.NewReaderSize(resp.Body, 64*1024)

	emitMeta := func() {
		if !wantRepro {
			return
		}
		frame, err := wr.reproFrame(meta)
		if err != nil {
			return
		}
		_, _ = w.Write(frame)
		flusher.Flush()
	}

	// Token totals of a Messages stream, folded as its events pass.
	var msgUsage messagesStreamUsage

	// Buffer for accumulating one SSE event (terminated by "\n\n").
	var event []byte
	for {
		line, err := br.ReadBytes('\n')
		if len(line) > 0 {
			event = append(event, line...)
			// Event terminator: a blank line, i.e. the buffer ends in
			// "\n\n". We compare on raw bytes so CRLF separators (rare
			// in practice; vLLM emits LF) still work.
			if bytes.HasSuffix(event, []byte("\n\n")) || bytes.Equal(event, []byte("\n")) {
				// Billing: vLLM's final include_usage chunk carries the
				// token totals with an empty choices array. Record it and,
				// unless the client opted in to include_usage itself, drop
				// it from the forwarded stream so the response is unchanged.
				if wr.isMessages() {
					// The Messages wire spreads its totals over two events
					// (message_start, message_delta), so they are folded as
					// they pass and recorded once at message_stop. Nothing
					// is stripped: both events are part of that protocol.
					msgUsage.observe(event)
				} else if meter != nil {
					if id, in, out, ok := extractStreamUsage(event); ok {
						meter.record(id, in, out)
						// The usage chunk precedes [DONE], and the repro
						// frame is emitted at [DONE], so the cache-hit
						// count lands in the metadata in time.
						meta.CachedTokens = extractStreamCachedTokens(event)
						if meter.suppressUsage {
							event = event[:0]
							continue
						}
					}
				}
				if wr.isTerminalEvent(event) {
					if wr.isMessages() {
						if id, in, out, ok := msgUsage.total(); ok {
							meter.record(id, in, out)
							meta.CachedTokens = msgUsage.cached
						}
					}
					emitMeta()
					_, _ = w.Write(event)
					flusher.Flush()
					event = event[:0]
					continue
				}
				if _, werr := w.Write(event); werr != nil {
					return
				}
				flusher.Flush()
				event = event[:0]
			}
		}
		if err != nil {
			// Best-effort tail flush of an unterminated trailing event.
			if len(event) > 0 {
				_, _ = w.Write(event)
				flusher.Flush()
			}
			if err != io.EOF {
				h.requestsFailed.Add(1)
			}
			return
		}
	}
}

// isDoneEvent reports whether the SSE event block ends with the
// `data: [DONE]` sentinel (ignoring trailing whitespace and any
// preceding event:/id: lines).
func isDoneEvent(event []byte) bool {
	for _, line := range bytes.Split(bytes.TrimRight(event, "\n"), []byte("\n")) {
		if bytes.Equal(bytes.TrimSpace(line), []byte("data: [DONE]")) {
			return true
		}
	}
	return false
}

// proxyDirect forwards the request to vLLM without modification.
func (h *Handler) proxyDirect(w http.ResponseWriter, r *http.Request, path string) {
	upstream := h.cfg.VLLMUpstream + path
	proxyReq, err := http.NewRequestWithContext(r.Context(), r.Method, upstream, r.Body)
	if err != nil {
		writeError(w, http.StatusBadGateway, "failed to create upstream request")
		return
	}
	for k, vv := range r.Header {
		for _, v := range vv {
			proxyReq.Header.Add(k, v)
		}
	}

	resp, err := h.client.Do(proxyReq)
	if err != nil {
		writeError(w, http.StatusBadGateway, fmt.Sprintf("vLLM upstream error: %v", err))
		return
	}
	defer resp.Body.Close()

	for k, vv := range resp.Header {
		for _, v := range vv {
			w.Header().Add(k, v)
		}
	}
	w.WriteHeader(resp.StatusCode)
	io.Copy(w, resp.Body)
}

// health returns server health status. Always returns 200 to indicate the
// container is alive. Use /readiness to check if a model is serving.
func (h *Handler) health(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	modelName := h.cfg.ModelName
	modelDigest := h.cfg.ModelDigest
	quantization := h.cfg.Quantization
	modelState := "unknown"
	var perModel map[models.Task]models.Status

	if h.fleet != nil {
		status := h.fleet.Status()
		modelState = string(status.State)
		if status.Model != "" {
			modelName = status.Model
		}
		if status.ModelDigest != "" {
			modelDigest = status.ModelDigest
		}
		if q := h.fleet.Generate().Quantization(); q != "" {
			quantization = q
		}
		perModel = status.Models
	} else if h.IsReady() {
		modelState = "ready"
	} else {
		modelState = "loading"
	}

	body := map[string]any{
		"status":       "ok",
		"model_state":  modelState,
		"model":        modelName,
		"model_digest": modelDigest,
		"quantization": quantization,
		"gpu":          h.cfg.GPUType,
		"tee":          h.cfg.TeeType,
		"vllm_version": h.cfg.VLLMVersion,
		"image_digest": h.cfg.ImageDigest,
	}
	if len(perModel) > 0 {
		body["models"] = perModel
	}
	// Build provenance (stamped via -ldflags at image build; absent on
	// unstamped dev builds). Lets clients display + link the backend commit.
	if BuildCommit != "" {
		body["commit"] = BuildCommit
	}
	if BuildVersion != "" {
		body["version"] = BuildVersion
	}
	json.NewEncoder(w).Encode(body)
}

// readiness returns 200 when a model is loaded and serving, 503 otherwise.
// Use this for load balancing or readiness probes.
func (h *Handler) readiness(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if !h.IsReady() {
		w.WriteHeader(http.StatusServiceUnavailable)
		json.NewEncoder(w).Encode(map[string]string{
			"status":  "not_ready",
			"message": "No model loaded or model is still loading",
		})
		return
	}
	json.NewEncoder(w).Encode(map[string]string{"status": "ready"})
}

// loadPayload is the body of POST /v1/models/load: the flat generate-model
// LoadRequest (unchanged wire shape, so existing orchestrators keep
// working), extended with the fleet's pooling and speech-to-text models.
// The payload is DECLARATIVE: embedding_model / rerank_model /
// transcribe_model absent (or empty) means that instance is not part of the
// desired state and gets unloaded. Setting `task` to embed/rerank/transcribe
// instead addresses a single instance ad-hoc without touching the others
// (dev/testing path).
type loadPayload struct {
	models.LoadRequest
	// EmbeddingModel is the canonical slug served behind /v1/embeddings
	// (loaded with `--task embed` on its own port; ~0.05 GPU util).
	EmbeddingModel string `json:"embedding_model,omitempty"`
	// RerankModel is the canonical slug served behind /v1/rerank
	// (loaded as sequence classification with `--task score`).
	RerankModel string `json:"rerank_model,omitempty"`
	// TranscribeModel is the canonical id served behind
	// /v1/audio/transcriptions (vLLM's default runner on its own port,
	// models.TranscribeGPUMemoryUtilization by default, no batch
	// invariance).
	TranscribeModel string `json:"transcribe_model,omitempty"`
	// EmbeddingRevision, RerankRevision and TranscribeRevision pin the
	// sidecars to one Hugging Face commit each, as the embedded
	// LoadRequest's `revision` pins the chat model (models.LoadRequest.
	// Revision). Flat siblings of the *_model fields, so the payload keeps
	// its one-level shape; each needs its model.
	EmbeddingRevision  string `json:"embedding_revision,omitempty"`
	RerankRevision     string `json:"rerank_revision,omitempty"`
	TranscribeRevision string `json:"transcribe_revision,omitempty"`
	// PruneUnusedWeights deletes, before the loads, the stored weights of
	// every model outside this request, so a volume too small for two
	// large models can swap one for the other. One-shot: it is not part
	// of the persisted load. Only with a generate (declarative) load.
	PruneUnusedWeights bool `json:"prune_unused_weights,omitempty"`
}

// modelsLoad handles POST /v1/models/load - reconciles the fleet towards
// the requested model set. Loads are sequenced main-model-first; progress
// is reported per model via GET /v1/models/status.
func (h *Handler) modelsLoad(w http.ResponseWriter, r *http.Request) {
	if h.fleet == nil {
		writeError(w, http.StatusNotImplemented, "dynamic model loading not available (legacy mode)")
		return
	}

	var p loadPayload
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&p); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body: "+err.Error())
		return
	}
	task, err := models.NormalizeTask(p.Task)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if p.Model == "" {
		writeError(w, http.StatusBadRequest, "model field is required")
		return
	}

	if p.PruneUnusedWeights && task != models.TaskGenerate {
		writeError(w, http.StatusBadRequest, "prune_unused_weights needs the full model set: a generate load")
		return
	}

	if task != models.TaskGenerate && (p.EmbeddingRevision != "" || p.RerankRevision != "" || p.TranscribeRevision != "") {
		writeError(w, http.StatusBadRequest, "a single-task load is pinned with revision, not the sidecar revision fields")
		return
	}
	// Pins: full commit ids only, and a sidecar's pin needs its model.
	for _, pin := range []struct{ field, rev, model string }{
		{"revision", p.Revision, p.Model},
		{"embedding_revision", p.EmbeddingRevision, p.EmbeddingModel},
		{"rerank_revision", p.RerankRevision, p.RerankModel},
		{"transcribe_revision", p.TranscribeRevision, p.TranscribeModel},
	} {
		if pin.rev == "" {
			continue
		}
		if !models.IsCommitRevision(pin.rev) {
			writeError(w, http.StatusBadRequest, pin.field+" must be a full commit id (40 lowercase hex characters)")
			return
		}
		if pin.model == "" {
			writeError(w, http.StatusBadRequest, pin.field+" is set without its model")
			return
		}
	}

	if task != models.TaskGenerate {
		// Ad-hoc single-instance load: touch only this task.
		req := p.LoadRequest
		req.Task = task
		if err := h.fleet.Apply(map[models.Task]models.LoadRequest{task: req}, false); err != nil {
			writeError(w, http.StatusConflict, err.Error())
			return
		}
	} else {
		// Fleet-aware GPU budget. The per-task defaults (generate 0.90,
		// embed/rerank 0.08 each) sum to 1.06 — vLLM 0.22 tolerated the
		// overcommit, but 0.27 enforces the budget strictly at engine init
		// (the last instance found 1.84 GiB free against a 6.3 GiB request
		// and refused to start; m4, 2026-08-26). When the caller asks for
		// sidecars without an explicit generate utilisation, size generate
		// to what models.DefaultGPUBudget (0.94) leaves after the sidecars'
		// default slices: 0.74 next to embed + rerank + transcribe
		// (0.74+0.08+0.08+0.04), 0.78 next to embed + rerank, 0.90 (the
		// solo default) next to transcribe alone. The rest of the GPU is
		// headroom for the CUDA contexts. Whatever the values, the fleet
		// refuses a set that adds up to more than 1.0 (Fleet.apply).
		reqs := map[models.Task]models.LoadRequest{}
		var sidecars []models.Task
		for _, s := range []struct {
			task       models.Task
			model, rev string
		}{
			{models.TaskEmbed, p.EmbeddingModel, p.EmbeddingRevision},
			{models.TaskRerank, p.RerankModel, p.RerankRevision},
			{models.TaskTranscribe, p.TranscribeModel, p.TranscribeRevision},
		} {
			if s.model != "" {
				reqs[s.task] = models.LoadRequest{Task: s.task, Model: s.model, Revision: s.rev}
				sidecars = append(sidecars, s.task)
			}
		}
		if p.GPUMemoryUtilization == 0 && len(sidecars) > 0 {
			p.GPUMemoryUtilization = models.GenerateUtilizationBeside(sidecars)
		}
		reqs[models.TaskGenerate] = p.LoadRequest
		apply := func() error { return h.fleet.Apply(reqs, true) }
		if p.PruneUnusedWeights {
			apply = func() error { return h.fleet.ApplyAndPrune(reqs) }
		}
		if err := apply(); err != nil {
			writeError(w, http.StatusConflict, err.Error())
			return
		}
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusAccepted)
	json.NewEncoder(w).Encode(h.fleet.Status())
}

// modelsStatus handles GET /v1/models/status - returns model loading state
// plus the slugs of models available on disk (so an orchestrator/portal can
// offer a pick-list without a separate round-trip). `available` is omitted
// on read errors rather than failing the status call.
func (h *Handler) modelsStatus(w http.ResponseWriter, _ *http.Request) {
	if h.fleet == nil {
		writeError(w, http.StatusNotImplemented, "dynamic model loading not available (legacy mode)")
		return
	}

	avail, _ := h.fleet.ListAvailable()
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(struct {
		models.FleetStatus
		Available []string `json:"available,omitempty"`
	}{h.fleet.Status(), avail})
}

// modelsUnload handles POST /v1/models/unload - stops vLLM and frees
// resources. An optional {"task": "embed"} body unloads one instance;
// no/empty body unloads the whole fleet.
func (h *Handler) modelsUnload(w http.ResponseWriter, r *http.Request) {
	if h.fleet == nil {
		writeError(w, http.StatusNotImplemented, "dynamic model loading not available (legacy mode)")
		return
	}

	var p struct {
		Task models.Task `json:"task"`
	}
	// Body is optional; decode errors on an empty body are expected.
	_ = json.NewDecoder(io.LimitReader(r.Body, 1<<16)).Decode(&p)

	var err error
	if p.Task == "" {
		err = h.fleet.UnloadAll()
	} else {
		err = h.fleet.Unload(p.Task)
	}
	if err != nil {
		writeError(w, http.StatusInternalServerError, "unload failed: "+err.Error())
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{"status": "idle"})
}

// attestationExtensions serves custom OID extensions for RA-TLS certificates.
// This is the Virtual equivalent of enclave-os-mini's custom_oids() trait
// method: the container declares its own attestation OIDs, and Caddy's RA-TLS
// module pulls them at certificate issuance time.
//
// Serves OID 1.3.6.1.4.1.65230.5.4.5 (MODEL_DIGEST) when a model digest is
// available. The digest is sourced, in order of preference:
//
//  1. The dm-verity root hash of the mounted model disk
//     (<RoothashDir>/<model>.roothash, written by disk-mounter).
//  2. The dynamic digest computed by the model manager from the
//     safetensors index (legacy fallback).
//  3. The static --model-digest config value.
//
// The digest is ALSO emitted at the legacy literal 3.5 during the migration:
// deployed chat clients still pin the model digest there. Literal 3.5 is the
// Mini runtime's configuration-hash slot, so an app-declared value does not
// belong on it — drop the legacy emission once no live verifier checks 3.5
// (then enclave images can reserve literal 3.5 entirely).
func (h *Handler) attestationExtensions(w http.ResponseWriter, _ *http.Request) {
	type entry struct {
		OID   string `json:"oid"`
		Value string `json:"value"`
	}
	var exts []entry

	// Inside an enclave the digest is PUSHED to the manager (stamp.go), which
	// writes it into the hostname's extension file. The RA-TLS module merges
	// that file with this endpoint's answer at every mint without removing
	// duplicates, and a certificate carrying one OID twice cannot be minted:
	// every handshake for the app then fails (prod outage 2026-11-19 15:43).
	// So when the push path is configured this endpoint declares nothing.
	if digestStamperConfigured() {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte("[]\n"))
		return
	}

	// Use the generate instance's dynamic model digest if available, else
	// fall back to config. OID 3.5 stays the CHAT model's digest — the
	// historic single-model semantics verifiers rely on; the pooling
	// models' digests are published per-model via /.well-known/served-models.
	digest := h.cfg.ModelDigest
	if h.fleet != nil {
		if d := h.fleet.Generate().ModelDigest(); d != "" {
			digest = d
		}
	}

	if digest != "" {
		digestBytes, err := hex.DecodeString(digest)
		if err == nil && len(digestBytes) > 0 {
			exts = append(exts, entry{
				OID:   "1.3.6.1.4.1.65230.5.4.5",
				Value: base64.StdEncoding.EncodeToString(digestBytes),
			})
			// Legacy slot — see the function doc; remove once no live
			// verifier pins the model digest at literal 3.5.
			exts = append(exts, entry{
				OID:   "1.3.6.1.4.1.65230.3.5",
				Value: base64.StdEncoding.EncodeToString(digestBytes),
			})
		}
	}
	// OID 1.3.6.1.4.1.65230.5.4.7 (TOOLS_DIGEST) is no longer emitted: this
	// app exposes no tool set of its own since the agent loop moved to the
	// Privasys Harness. A verifier that still expects it reads its absence
	// as "no tools", which is the truth.
	if exts == nil {
		exts = []entry{}
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(exts)
}

// servedModels handles GET /.well-known/served-models: the attested
// serving manifest for dependant enclaves (ai-plan §7.5). Drive fetches
// this over RA-TLS (the transport already proves the fleet's measurement
// and image), pins the build + model set in its manager-enforced
// AttestedDependencySet (OID 1.3.6.1.4.1.65230.7.1), discloses it in its
// own attestation, and fails closed on mismatch. Each model entry
// carries the dm-verity root hash of the disk it was loaded from — an
// embedding-model change is a Drive reindex event, so the pin must be
// updated deliberately on fleet upgrades.
func (h *Handler) servedModels(w http.ResponseWriter, _ *http.Request) {
	type servedModel struct {
		Task   string `json:"task"`
		Model  string `json:"model"`
		Digest string `json:"digest,omitempty"`
		State  string `json:"state"`
		// Files is the manifest the digest is the SHA-256 of, in sha256sum
		// order: a client checks each file against the publisher's hash and
		// recomputes the digest without trusting this enclave.
		Files []models.ManifestEntry `json:"files,omitempty"`
		// Revision is the Hugging Face commit whose full file set the digest
		// covers (empty for a model that is not a hub snapshot).
		Revision string `json:"revision,omitempty"`
		// Watermark is the id of the instance watermark key the model
		// serves with, when it has one (never the key itself).
		Watermark string `json:"watermark,omitempty"`
	}
	doc := map[string]any{
		"image_digest": h.cfg.ImageDigest,
		"tee":          h.cfg.TeeType,
		"gpu":          h.cfg.GPUType,
		"vllm_version": h.cfg.VLLMVersion,
		"cuda_version": h.cfg.CUDAVersion,
	}
	if BuildCommit != "" {
		doc["commit"] = BuildCommit
	}
	if BuildVersion != "" {
		doc["version"] = BuildVersion
	}
	served := []servedModel{}
	if h.fleet != nil {
		status := h.fleet.Status()
		for _, task := range models.Tasks() {
			s, ok := status.Models[task]
			if !ok || s.Model == "" {
				continue
			}
			served = append(served, servedModel{
				Task:      string(task),
				Model:     s.Model,
				Digest:    s.ModelDigest,
				State:     string(s.State),
				Files:     h.fleet.Instance(task).ModelFiles(),
				Revision:  h.fleet.Instance(task).ModelRevision(),
				Watermark: h.fleet.Instance(task).WatermarkKeyID(),
			})
		}
	} else if h.cfg.ModelName != "" {
		state := "loading"
		if h.IsReady() {
			state = "ready"
		}
		served = append(served, servedModel{
			Task:   string(models.TaskGenerate),
			Model:  h.cfg.ModelName,
			Digest: h.cfg.ModelDigest,
			State:  state,
		})
	}
	doc["models"] = served
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(doc)
}

// metrics returns Prometheus-compatible metrics.
func (h *Handler) metrics(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	fmt.Fprintf(w, "# HELP confidential_ai_requests_total Total inference requests.\n")
	fmt.Fprintf(w, "# TYPE confidential_ai_requests_total counter\n")
	fmt.Fprintf(w, "confidential_ai_requests_total %d\n", h.requestsTotal.Load())
	fmt.Fprintf(w, "# HELP confidential_ai_requests_failed_total Failed inference requests.\n")
	fmt.Fprintf(w, "# TYPE confidential_ai_requests_failed_total counter\n")
	fmt.Fprintf(w, "confidential_ai_requests_failed_total %d\n", h.requestsFailed.Load())
	billing.WritePrometheus(w)
	h.writeEngineMetrics(w)
}

// writeEngineMetrics appends the chat engine's own Prometheus families
// (every "vllm:" line: KV-cache usage, prefix-cache queries and hits,
// preemptions, queue and prefill times, token counts). They are aggregate
// counters and histograms with model and engine labels only, nothing per
// request. Best effort: a model that is not up yet adds nothing.
func (h *Handler) writeEngineMetrics(w io.Writer) {
	if h.fleet == nil || h.fleet.Generate() == nil {
		return
	}
	client := &http.Client{Timeout: 3 * time.Second}
	resp, err := client.Get(h.fleet.Generate().Upstream() + "/metrics")
	if err != nil {
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return
	}
	writeEngineLines(w, io.LimitReader(resp.Body, 4<<20))
}

// writeEngineLines copies the "vllm:" families, with their HELP and TYPE
// lines, and drops everything else (Python process and GC metrics).
func writeEngineLines(w io.Writer, r io.Reader) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64<<10), 1<<20)
	for sc.Scan() {
		line := sc.Text()
		name := line
		if strings.HasPrefix(line, "# HELP ") || strings.HasPrefix(line, "# TYPE ") {
			name = line[len("# HELP "):]
		}
		if strings.HasPrefix(name, "vllm:") {
			fmt.Fprintln(w, line)
		}
	}
}

// requestParams captures the sampling parameters from an OpenAI-compatible request.
type requestParams struct {
	Seed        *int64  `json:"seed"`
	Temperature float64 `json:"temperature"`
	TopP        float64 `json:"top_p"`
	TopK        int     `json:"top_k"`
	MaxTokens   int     `json:"max_tokens"`
	Model       string  `json:"model"`
	Stream      bool    `json:"stream"`
}

// newSeed returns a fresh random seed in numpy's valid range [0, 2^32).
// vLLM feeds the seed to numpy/torch RNG, and numpy rejects seeds outside
// that range. We default unseeded requests to a random seed (rather than a
// fixed 0) so chat output varies naturally; the seed is echoed in the
// reproducibility block, so any response remains replayable token-for-token.
func newSeed() int64 {
	var b [4]byte
	if _, err := crand.Read(b[:]); err != nil {
		// crypto/rand failure is effectively unreachable; fall back to a
		// non-zero constant rather than silently pinning every request to 0.
		return 1
	}
	return int64(binary.BigEndian.Uint32(b[:]))
}

// injectSeed ensures the "seed" field is present in the request JSON.
// injectSamplingDefaults writes temperature, top_p and top_k into the body
// when the request omitted them, and returns the effective values (what the
// request carries afterwards). A top_k the client set to 0 is left alone:
// vLLM reads 0 as "disabled" like -1. A client-supplied value is never
// overridden.
func injectSamplingDefaults(body []byte, d models.GenerationDefaults) ([]byte, models.GenerationDefaults, error) {
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return nil, d, err
	}
	eff := d
	if v, ok := m["temperature"]; ok {
		if f, ok := v.(float64); ok {
			eff.Temperature = f
		}
	} else {
		m["temperature"] = d.Temperature
	}
	if v, ok := m["top_p"]; ok {
		if f, ok := v.(float64); ok {
			eff.TopP = f
		}
	} else {
		m["top_p"] = d.TopP
	}
	if v, ok := m["top_k"]; ok {
		if f, ok := v.(float64); ok {
			eff.TopK = int(f)
		}
	} else {
		m["top_k"] = d.TopK
	}
	out, err := json.Marshal(m)
	return out, eff, err
}

// optInWatermarking makes the instance watermark opt-in: vLLM marks a
// request that does not set `watermarking` whenever the engine has a key,
// so the field is filled with false when the caller left it out. A caller
// that sends true keeps it. Returns whether the caller asked for the mark.
func optInWatermarking(body []byte) ([]byte, bool, error) {
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return nil, false, err
	}
	v, ok := m["watermarking"]
	if !ok || v == nil {
		m["watermarking"] = false
		out, err := json.Marshal(m)
		return out, false, err
	}
	want, _ := v.(bool)
	return body, want, nil
}

func injectSeed(body []byte, seed int64) ([]byte, error) {
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return nil, err
	}
	if _, ok := m["seed"]; !ok {
		m["seed"] = seed
	}
	return json.Marshal(m)
}

// dynamicContext returns the per-request context block injected at the tail of
// the last user message — currently the wall-clock time, so the model can
// answer "what time is it?" while the system prompt and conversation history
// stay byte-stable (cacheable) across requests. A replay passes the recorded
// value back via the X-Privasys-Dynamic-Context header so the prompt is
// reconstructed byte-for-byte and the response stays reproducible; otherwise it
// is built from the current UTC time. Returns "" only if the override header is
// explicitly blank-after-trim AND there is no clock (unreachable), in practice
// non-empty.
func dynamicContext(r *http.Request) string {
	if v := strings.TrimSpace(r.Header.Get("X-Privasys-Dynamic-Context")); v != "" {
		return v
	}
	return "The current date and time is " + time.Now().UTC().Format(time.RFC3339) +
		" (UTC). Treat this as the present moment when answering."
}

// injectDynamicContext appends the per-request context (the wall clock) as a
// delimited block at the END of the LAST user message.
//
// Tail placement is deliberate: the system prompt and the whole conversation
// history stay byte-stable across requests and turns, so when vLLM prefix
// caching is enabled the longest possible prefix is reusable — only the final
// user turn (never a cache hit anyway) carries the volatile timestamp. An
// earlier iteration appended to the leading system message on the belief that
// reasoning models disregard user-turn context; a controlled A/B on
// Qwen3.6-35B (2026-07-23, sys vs tail vs trailing-user, thinking and
// non-thinking) refuted that — tail-injected context is answered correctly in
// both modes. The exact string is recorded in the reproducibility metadata
// (DynamicContext) for deterministic replay: the replay re-injects it through
// this same code path, byte-for-byte.
//
// When the conversation has no user message, fall back to merging into the
// leading system message (or prepending one): vLLM/Qwen reject a system
// message anywhere but first, and there must be exactly one.
//
// Returns the body unchanged when ctx is empty or there are no messages.
func injectDynamicContext(body []byte, ctx string) ([]byte, error) {
	if ctx == "" {
		return body, nil
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return nil, err
	}
	msgs, ok := m["messages"].([]any)
	if !ok || len(msgs) == 0 {
		return body, nil
	}
	block := "\n\n---\n(Context: " + ctx + ")"
	// Find the last user message and append the context block to it.
	for i := len(msgs) - 1; i >= 0; i-- {
		msg, ok := msgs[i].(map[string]any)
		if !ok || msg["role"] != "user" {
			continue
		}
		switch c := msg["content"].(type) {
		case string:
			msg["content"] = c + block
		case []any:
			// Multimodal content (array of parts): append a text part.
			msg["content"] = append(c, map[string]any{"type": "text", "text": block})
		case nil:
			msg["content"] = "(Context: " + ctx + ")"
		default:
			return body, nil // unknown content shape; leave untouched
		}
		m["messages"] = msgs
		return json.Marshal(m)
	}
	// No user message. Merge into the leading system message when present.
	if first, ok := msgs[0].(map[string]any); ok && first["role"] == "system" {
		switch c := first["content"].(type) {
		case string:
			first["content"] = c + "\n\n" + ctx
		case []any:
			first["content"] = append(c, map[string]any{"type": "text", "text": "\n\n" + ctx})
		case nil:
			first["content"] = ctx
		default:
			return body, nil
		}
		m["messages"] = msgs
		return json.Marshal(m)
	}
	// No user and no leading system message: prepend a system message.
	m["messages"] = append([]any{map[string]any{"role": "system", "content": ctx}}, msgs...)
	return json.Marshal(m)
}

// usageEnvelope is the minimal shape parsed off a vLLM completion (streaming
// or non-streaming) to extract billable token counts for metering.
type usageEnvelope struct {
	ID    string `json:"id"`
	Usage *struct {
		PromptTokens     int64 `json:"prompt_tokens"`
		CompletionTokens int64 `json:"completion_tokens"`
		// PromptTokensDetails carries vLLM's prefix-cache hit count
		// (cached_tokens) when automatic prefix caching served part of
		// the prompt. Surfaced in the reproducibility block.
		PromptTokensDetails *struct {
			CachedTokens *int64 `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
}

// cachedTokens returns the prefix-cache hit count, or nil when the
// upstream did not report the detail.
func (e *usageEnvelope) cachedTokens() *int64 {
	if e.Usage == nil || e.Usage.PromptTokensDetails == nil {
		return nil
	}
	return e.Usage.PromptTokensDetails.CachedTokens
}

// extractCachedTokens parses usage.prompt_tokens_details.cached_tokens from
// a non-streaming completion body (nil when absent).
func extractCachedTokens(body []byte) *int64 {
	var e usageEnvelope
	if err := json.Unmarshal(body, &e); err != nil {
		return nil
	}
	return e.cachedTokens()
}

// extractStreamCachedTokens is extractCachedTokens for the final
// include_usage SSE chunk. Call it only on the event extractStreamUsage
// already identified as the usage chunk.
func extractStreamCachedTokens(event []byte) *int64 {
	for _, line := range bytes.Split(event, []byte("\n")) {
		line = bytes.TrimSpace(line)
		if !bytes.HasPrefix(line, []byte("data:")) {
			continue
		}
		data := bytes.TrimSpace(line[len("data:"):])
		if len(data) == 0 || bytes.Equal(data, []byte("[DONE]")) {
			continue
		}
		var e usageEnvelope
		if err := json.Unmarshal(data, &e); err != nil {
			continue
		}
		if c := e.cachedTokens(); c != nil {
			return c
		}
	}
	return nil
}

// extractUsage parses the token counts from a non-streaming vLLM completion
// body. ok is false when the body has no usage block (e.g. an error response).
func extractUsage(body []byte) (id string, in, out int64, ok bool) {
	var e usageEnvelope
	if err := json.Unmarshal(body, &e); err != nil || e.Usage == nil {
		return "", 0, 0, false
	}
	return e.ID, e.Usage.PromptTokens, e.Usage.CompletionTokens, true
}

// extractStreamUsage parses the token counts from a single SSE event. vLLM
// emits the usage totals (with an empty choices array) as the final chunk when
// stream_options.include_usage is set. Returns ok=false for ordinary delta
// chunks, the [DONE] sentinel, and the injected reproducibility frame.
func extractStreamUsage(event []byte) (id string, in, out int64, ok bool) {
	for _, line := range bytes.Split(event, []byte("\n")) {
		line = bytes.TrimSpace(line)
		if !bytes.HasPrefix(line, []byte("data:")) {
			continue
		}
		data := bytes.TrimSpace(line[len("data:"):])
		if len(data) == 0 || bytes.Equal(data, []byte("[DONE]")) {
			continue
		}
		var e usageEnvelope
		if err := json.Unmarshal(data, &e); err != nil || e.Usage == nil {
			continue
		}
		// A usage-bearing chunk: prompt_tokens is only populated on the
		// final include_usage frame, not on per-token deltas.
		if e.Usage.PromptTokens > 0 || e.Usage.CompletionTokens > 0 {
			return e.ID, e.Usage.PromptTokens, e.Usage.CompletionTokens, true
		}
	}
	return "", 0, 0, false
}

// injectStreamUsage sets stream_options.include_usage=true so vLLM appends a
// final usage chunk we can meter. It returns the modified body and whether the
// client had already requested include_usage (in which case the usage chunk
// must NOT be stripped from the forwarded stream). On parse failure the body is
// returned unchanged.
func injectStreamUsage(body []byte) ([]byte, bool) {
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return body, false
	}
	clientHadUsage := false
	opts, _ := m["stream_options"].(map[string]any)
	if opts == nil {
		opts = map[string]any{}
	} else if v, ok := opts["include_usage"].(bool); ok && v {
		clientHadUsage = true
	}
	opts["include_usage"] = true
	m["stream_options"] = opts
	out, err := json.Marshal(m)
	if err != nil {
		return body, clientHadUsage
	}
	return out, clientHadUsage
}

func writeError(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]string{"error": msg})
}
