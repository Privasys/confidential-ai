package config

import (
	"flag"
	"fmt"
	"os"
	"strings"
	"time"
)

// Config holds all server configuration.
type Config struct {
	Listen       string // HTTP listen address
	VLLMUpstream string // vLLM backend URL
	ModelsDir    string // directory containing model subdirectories (e.g. /models)
	VLLMPort     int    // port for vLLM subprocess (default 8000)
	ModelName    string // model identifier for metadata (legacy, dynamic in new mode)
	ModelDigest  string // SHA-256 of model weights index (legacy, dynamic in new mode)
	Quantization string // quantization method (awq, gptq, fp8, etc.)
	GPUType      string // GPU hardware identifier
	ImageDigest  string // CVM image SHA256 digest
	CUDAVersion  string // CUDA version string
	VLLMVersion  string // vLLM version string
	// BatchInvariance mirrors VLLM_BATCH_INVARIANT, the variable every
	// vLLM engine this process starts inherits (Dockerfile.prod sets it):
	// the reproducibility block reports what the engine actually runs. The
	// transcribe engine is the exception: its environment sets it to 0
	// (models.vllmEnv) and its responses always report false.
	BatchInvariance bool
	// PriceCheck turns on fail-closed pricing: before the fleet loads a model
	// it asks the control plane, in a usage push carrying probe_models,
	// whether the model has a price, and refuses to load it otherwise. Off
	// by default: only a control plane that knows probe_models can answer.
	PriceCheck bool
	TeeType    string // TEE type: tdx, sev-snp

	// RoothashDir is the directory written by disk-mounter on the host
	// containing per-model dm-verity root hashes (one file per model,
	// named <model>.roothash). When a load request resolves to a model
	// whose roothash file is present, the proxy publishes that root
	// hash as the OID 3.5 (MODEL_DIGEST) attestation extension instead
	// of hashing the safetensors index.
	RoothashDir string

	// StateFile is the path on the per-container encrypted volume where
	// the most recently successful /v1/models/load request is
	// persisted. On container start the proxy reads this file and
	// auto-issues the same Load so a restart (typically after a Spot-VM
	// reboot) recovers the previously-served model without manual
	// orchestration. Empty disables the feature.
	StateFile string

	// OIDCIssuer is the platform OIDC issuer whose JWKS validates bearer
	// tokens on privileged endpoints. When non-empty, /v1/models/{load,
	// unload} require a token from this issuer carrying this app's owner or
	// admin config role (the app owner, driving configure from the CLI/portal).
	// This mirrors the enclave manager's own configure-authz gate.
	// env: OIDC_ISSUER.
	OIDCIssuer string

	// OIDCAudience, when non-empty, is the required `aud` on a verified
	// token. Empty skips the audience check. env: OIDC_AUDIENCE.
	OIDCAudience string

	// AppID is this app's platform id (apps.id, a UUID), injected by the
	// enclave launcher as PRIVASYS_APP_ID. It builds this app's per-app config
	// roles so model load/unload is OWNER-gated like every other app's
	// configure (the configure-authz standard). Empty fails closed on the OIDC
	// path: no role can match an empty set. env: PRIVASYS_APP_ID.
	AppID string

	// RevokedSidsURL is the IdP feed of revoked session ids that the proxy
	// polls so a revoked API key (a token whose sid was revoked) is rejected
	// without a per-request callout. Empty derives it from OIDCIssuer
	// (<issuer>/sessions/revoked). env: REVOKED_SIDS_URL.
	RevokedSidsURL string

	// RevokedSidsInterval is the revoked-sid poll cadence. Default 60s.
	// env: REVOKED_SIDS_INTERVAL.
	RevokedSidsInterval time.Duration

	// CORSOrigins is a comma-separated allowlist of HTTP Origins that
	// receive Access-Control-Allow-* response headers. Defaults to the
	// Privasys chat front-ends. Empty disables CORS entirely (browser
	// requests from any origin will be blocked by the SOP).
	CORSOrigins string

	// --- Billing (the pricing model) ---
	//
	// The proxy meters every completed inference by the vLLM-reported
	// prompt/completion token counts and pushes them, per request, to
	// the management-service AI-usage endpoint (UsageReportURL). That
	// service — not this enclave — holds the credit-ledger credential
	// and performs the priced debit, then returns the account's freeze
	// state so the proxy can refuse inference at zero balance. The
	// enclave is deliberately given a usage-only machine credential
	// (UsageReportToken), never the ledger's grant-capable token.
	//
	// All four fields may be supplied by env/flags, but container apps
	// receive them at runtime via POST /configure (the configure-then-
	// freeze pattern — the container load envelope carries no env vars).
	// The delivered config is persisted to BillingConfigFile and reloaded
	// on restart. When UsageReportURL or BillingAccountID is empty,
	// metering and the balance gate are disabled and the proxy serves
	// unmetered.

	// BillingAccountID is the deployment-owner account charged for
	// inference (per-caller attribution is a later phase). env:
	// BILLING_ACCOUNT_ID.
	BillingAccountID string

	// UsageReportURL is the management-service endpoint the proxy POSTs
	// token usage to (e.g. https://manager.internal/api/v1/enclave/ai-usage).
	// env: USAGE_REPORT_URL.
	UsageReportURL string

	// UsageReportToken is the EnclaveToken bearer presented to
	// UsageReportURL. env: USAGE_REPORT_TOKEN.
	UsageReportToken string

	// BillingModel overrides the model slug reported to the usage
	// endpoint for price-book lookup. Defaults to ModelName / the
	// dynamically loaded model name when empty. env: BILLING_MODEL.
	BillingModel string

	// BillingConfigFile is the path on the per-container encrypted volume
	// where billing configuration delivered via POST /configure is
	// persisted. On container start the proxy reloads this file so
	// metering survives a restart (the manager re-freezes after every
	// restart and the orchestrator re-delivers via /configure, but the
	// persisted copy lets the proxy restore billing without waiting).
	// Empty disables persistence. env: BILLING_CONFIG_FILE.
	BillingConfigFile string
}

// Parse reads configuration from flags and environment, returning it.
func Parse(args []string) (*Config, error) {
	fs := flag.NewFlagSet("confidential-ai", flag.ContinueOnError)

	cfg := &Config{}

	fs.StringVar(&cfg.Listen, "listen", envOr("LISTEN_ADDR", defaultListenAddr()),
		"HTTP listen address (env: LISTEN_ADDR; defaults to :$PORT when the platform allocates one)")
	// 127.0.0.1, NOT localhost: containers on the enclave-os per-container
	// network stack have no localhost entry in /etc/hosts, so Go's resolver
	// forwards "localhost" to the upstream DNS (NXDOMAIN) and every dial
	// fails — while the vLLM it targets is up and serving.
	fs.StringVar(&cfg.VLLMUpstream, "vllm-upstream", envOr("VLLM_UPSTREAM", "http://127.0.0.1:8000"),
		"vLLM backend URL (env: VLLM_UPSTREAM)")
	fs.StringVar(&cfg.ModelsDir, "models-dir", envOr("MODELS_DIR", "/models"),
		"Directory containing model subdirectories (env: MODELS_DIR)")
	fs.IntVar(&cfg.VLLMPort, "vllm-port", 8000,
		"Port for vLLM subprocess to listen on")
	fs.StringVar(&cfg.ModelName, "model", envOr("MODEL_NAME", ""),
		"Model name for reproducibility metadata (env: MODEL_NAME)")
	fs.StringVar(&cfg.ModelDigest, "model-digest", envOr("MODEL_DIGEST", ""),
		"SHA-256 of model weights index for attestation (env: MODEL_DIGEST)")
	fs.StringVar(&cfg.Quantization, "quantization", envOr("QUANTIZATION", ""),
		"Quantization method (env: QUANTIZATION)")
	fs.StringVar(&cfg.GPUType, "gpu-type", envOr("GPU_TYPE", "H100-80GB"),
		"GPU hardware type (env: GPU_TYPE)")
	fs.StringVar(&cfg.ImageDigest, "image-digest", envOr("IMAGE_DIGEST", ""),
		"CVM image SHA256 digest (env: IMAGE_DIGEST)")
	fs.StringVar(&cfg.CUDAVersion, "cuda-version", envOr("CUDA_VERSION", "13.0.3"),
		"CUDA version (env: CUDA_VERSION)")
	fs.StringVar(&cfg.VLLMVersion, "vllm-version", envOr("VLLM_VERSION", "0.35.0rc1.dev840+g962c5de10"),
		"vLLM version (env: VLLM_VERSION)")
	fs.BoolVar(&cfg.BatchInvariance, "batch-invariance", envOr("VLLM_BATCH_INVARIANT", "0") == "1",
		"Whether the vLLM engines run batch-invariant kernels; reported in the reproducibility block (env: VLLM_BATCH_INVARIANT, inherited by vLLM)")
	fs.BoolVar(&cfg.PriceCheck, "price-check", envOr("CAI_PRICE_CHECK", "0") == "1",
		"Refuse to load a model the control plane has no price for (env: CAI_PRICE_CHECK=1)")
	fs.StringVar(&cfg.TeeType, "tee-type", envOr("TEE_TYPE", "tdx"),
		"TEE type: tdx or sev-snp (env: TEE_TYPE)")
	fs.StringVar(&cfg.RoothashDir, "roothash-dir", envOr("ROOTHASH_DIR", "/var/lib/enclave-os/model-roothashes"),
		"Directory of per-model dm-verity root hashes (env: ROOTHASH_DIR)")
	fs.StringVar(&cfg.StateFile, "state-file", envOr("STATE_FILE", "/data/last-load.json"),
		"Path where the last successful Load request is persisted for auto-restore on restart (env: STATE_FILE; empty disables)")
	fs.StringVar(&cfg.OIDCIssuer, "oidc-issuer", envOr("OIDC_ISSUER", "https://privasys.id"),
		"Platform OIDC issuer whose JWKS validates end-user (inference) and owner (load/unload) bearer tokens. Inference authentication is mandatory, so an empty issuer leaves no way to authenticate callers and rejects all inference with 401 (env: OIDC_ISSUER)")
	fs.StringVar(&cfg.OIDCAudience, "oidc-audience", envOr("OIDC_AUDIENCE", ""),
		"Required aud on a verified token; empty skips the audience check (env: OIDC_AUDIENCE)")
	fs.StringVar(&cfg.AppID, "app-id", envOr("PRIVASYS_APP_ID", ""),
		"This app's platform id (apps.id); required to owner-gate model load/unload (env: PRIVASYS_APP_ID)")
	fs.StringVar(&cfg.RevokedSidsURL, "revoked-sids-url", envOr("REVOKED_SIDS_URL", ""),
		"IdP revoked-session feed to poll; empty derives <OIDC_ISSUER>/sessions/revoked (env: REVOKED_SIDS_URL)")
	fs.DurationVar(&cfg.RevokedSidsInterval, "revoked-sids-interval", envDuration("REVOKED_SIDS_INTERVAL", 60*time.Second),
		"Revoked-sid poll cadence (env: REVOKED_SIDS_INTERVAL)")
	fs.StringVar(&cfg.CORSOrigins, "cors-origins", envOr("CORS_ORIGINS", "https://chat.privasys.org,https://chat.test.privasys.org,http://localhost:4210,http://localhost:3000"),
		"Comma-separated CORS Origin allowlist (env: CORS_ORIGINS)")

	fs.StringVar(&cfg.BillingAccountID, "billing-account-id", envOr("BILLING_ACCOUNT_ID", ""),
		"Deployment-owner account charged for inference; empty disables metering (env: BILLING_ACCOUNT_ID)")
	fs.StringVar(&cfg.UsageReportURL, "usage-report-url", envOr("USAGE_REPORT_URL", ""),
		"management-service AI-usage endpoint the proxy reports token usage to; empty disables metering (env: USAGE_REPORT_URL)")
	fs.StringVar(&cfg.UsageReportToken, "usage-report-token", envOr("USAGE_REPORT_TOKEN", ""),
		"EnclaveToken bearer presented to usage-report-url (env: USAGE_REPORT_TOKEN)")
	fs.StringVar(&cfg.BillingModel, "billing-model", envOr("BILLING_MODEL", ""),
		"Model slug reported for price-book lookup; defaults to the served model name (env: BILLING_MODEL)")
	fs.StringVar(&cfg.BillingConfigFile, "billing-config-file", envOr("BILLING_CONFIG_FILE", "/data/billing-config.json"),
		"Path where billing config from POST /configure is persisted and reloaded on restart; empty disables (env: BILLING_CONFIG_FILE)")

	if err := fs.Parse(args); err != nil {
		return nil, err
	}
	if cfg.Listen == "" {
		return nil, fmt.Errorf("listen address is required: set --listen, LISTEN_ADDR, or the platform-injected PORT")
	}
	return cfg, nil
}

// defaultListenAddr honours the platform-allocated $PORT (host networking
// makes a container's listen port its host port, so the management-service
// assigns it and injects PORT). Returns "" when neither PORT nor an explicit
// --listen/LISTEN_ADDR is set — there is no hard-coded fallback port; the
// caller rejects an empty listen address.
func defaultListenAddr() string {
	if p := os.Getenv("PORT"); p != "" {
		return ":" + p
	}
	return ""
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func envBool(key string, fallback bool) bool {
	v := os.Getenv(key)
	if v == "" {
		return fallback
	}
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "true", "yes", "on":
		return true
	case "0", "false", "no", "off":
		return false
	default:
		return fallback
	}
}

func envDuration(key string, fallback time.Duration) time.Duration {
	v := os.Getenv(key)
	if v == "" {
		return fallback
	}
	d, err := time.ParseDuration(v)
	if err != nil {
		return fallback
	}
	return d
}
