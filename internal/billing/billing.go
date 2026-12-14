// Package billing meters completed inference requests and reports the
// vLLM-observed token counts to the management-service AI-usage endpoint,
// which performs the priced credit-ledger debit (the pricing model).
//
// Design constraints:
//
//   - The GPU enclave never holds a ledger credential. It authenticates to
//     the management-service with a usage-only EnclaveToken; that service
//     owns the grant-capable ledger token and the account mapping.
//   - Metering must never block or fail user-facing inference. Reporting is
//     asynchronous and best-effort; a full queue or a down endpoint drops
//     usage rather than stalling the hot path.
//   - The proxy refuses inference once the account is frozen (zero balance).
//     The freeze state is learned from the usage endpoint's response and from
//     a periodic balance probe (an empty report), so a long-idle enclave still
//     learns it has gone negative.
package billing

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"sync"
	"sync/atomic"
	"time"
)

// Config configures a Reporter. Disabled() reports whether metering should run.
type Config struct {
	AccountID   string // deployment-owner account charged for inference
	ReportURL   string // management-service AI-usage endpoint
	ReportToken string // EnclaveToken bearer
	Model       string // model slug for price-book lookup

	// RelayURL is the enclave manager's per-container base
	// ($PRIVASYS_MANAGER_URL/api/v1/containers/$PRIVASYS_CONTAINER_NAME). When
	// set, usage and billable-caller checks go through it with RelayToken (the
	// container token): the manager forwards them with the enclave's own
	// attested credential and stamps the app id, so no account or usage token
	// is needed here. The legacy fields above remain the fallback while a host
	// still runs a runtime without the relay.
	RelayURL   string
	RelayToken string
}

// relay reports whether the manager relay is configured.
func (c Config) relay() bool { return c.RelayURL != "" && c.RelayToken != "" }

// legacy reports whether the direct AI-usage endpoint is configured.
func (c Config) legacy() bool { return c.AccountID != "" && c.ReportURL != "" }

// Disabled reports whether the reporter should be a no-op (missing config).
func (c Config) Disabled() bool {
	return !c.relay() && !c.legacy()
}

// usage is one completed inference request's token counts, plus the caller it
// is attributed to (empty = charge the deployment-owner account) and the
// model slug it was served by (empty = the reporter's default model — the
// chat LLM; the embed/rerank instances pass their own slug so each model
// meters under its own ledger resource).
type usage struct {
	RequestID    string
	Caller       Caller
	Model        string
	InputTokens  int64
	OutputTokens int64
}

// Caller is who a request is attributed to: the verified end-user subject
// (empty = the deployment-owner account) and, when the user reached us
// through an app they allowed to spend for them (a spend token), that app
// and the consent session, so the ledger records the spend under the app
// and the user's per-app cap sees it.
type Caller struct {
	Sub string
	App string // undashed hex app id (spend-token azp), or ""
	SID string // consent session, or ""
	// Ledger is the spend token's ledger handle: how the platform bills the
	// caller without a subject, or "".
	Ledger string
}

// reportRequest is the JSON body posted to the AI-usage endpoint. It mirrors
// management-service's aiUsageRequest.
type reportRequest struct {
	// AccountID is omitted on the relay: the control plane charges the
	// app's owner account.
	AccountID string            `json:"account_id,omitempty"`
	Model     string            `json:"model"`
	Requests  []reportRequestLn `json:"requests"`
	// ProbeModels asks whether each model id has a price (ProbePrices); the
	// answer's "models" object carries one verdict per id. At most
	// MaxProbeModels.
	ProbeModels []string `json:"probe_models,omitempty"`
}

type reportRequestLn struct {
	RequestID string `json:"request_id"`
	CallerSub string `json:"caller_sub,omitempty"`
	// CallerLedger is the spend token's ledger handle; the platform debits
	// by it and ignores caller_sub when it is present.
	CallerLedger string `json:"caller_ledger,omitempty"`
	// PayerApp / SID: the spender app and consent session behind a
	// spend-token caller (see Caller).
	PayerApp string `json:"payer_app,omitempty"`
	SID      string `json:"sid,omitempty"`
	// Model overrides the batch-level model slug for this request
	// (embed/rerank usage in a multi-model fleet). Empty means the
	// batch-level model.
	Model        string `json:"model,omitempty"`
	InputTokens  int64  `json:"input_tokens"`
	OutputTokens int64  `json:"output_tokens"`
}

// reportResponse is the AI-usage endpoint's reply, decoded on 200 and on
// 422 alike.
type reportResponse struct {
	Frozen  bool `json:"frozen"`
	Metered int  `json:"metered"`
	// Models is an object of price verdicts keyed by model id when the push
	// carried probe_models, and on a 422 push the list of unpriced models
	// whose lines were refused. Absent from a control plane that predates
	// fail-closed pricing.
	Models json.RawMessage `json:"models,omitempty"`
	// Error is the endpoint's reason: "unpriced models" on a 422 push, or
	// why the price catalog could not be read (every probed model is then
	// unpriced).
	Error string `json:"error,omitempty"`
}

// PriceVerdict is the control plane's answer for one probed model.
type PriceVerdict struct {
	Priced           bool  `json:"priced"`
	PriceBookVersion int64 `json:"price_book_version"`
}

// Reporter batches inference token usage and pushes it to the management
// service. The zero value is not usable; construct with New.
type Reporter struct {
	cfg    Config
	client *http.Client
	queue  chan usage

	// Per-caller billability cache (see callercheck.go). Lazily built.
	billableMu sync.Mutex
	billable   map[string]billableEntry
	frozen     atomic.Bool

	// relayDownUntil (unix nanoseconds) is set when the manager answered
	// that it cannot relay (404: a runtime without the route; 503: relay not
	// configured on the enclave). Until then the legacy endpoint is used,
	// then the relay is tried again.
	relayDownUntil atomic.Int64

	// probeEvery is how often an idle reporter posts an empty batch to refresh
	// the freeze state. Kept short enough that a newly-exhausted account is
	// gated within roughly one interval even without traffic.
	probeEvery time.Duration
	// flushEvery bounds reporting latency when usage is trickling in.
	flushEvery time.Duration
	// maxBatch caps how many requests are coalesced into a single POST.
	maxBatch int
	// retryDelays are the waits before each resend of a batch that failed
	// on the transport or with a 5xx; retryBudget caps the time a batch
	// may spend in retries. See send.
	retryDelays []time.Duration
	retryBudget time.Duration
}

// defaultRetryDelays: five resends over about 31 s of waiting, inside the
// one-minute retryBudget once the request timeouts are counted.
var defaultRetryDelays = []time.Duration{1 * time.Second, 2 * time.Second, 4 * time.Second, 8 * time.Second, 16 * time.Second}

// New returns a Reporter, or nil when metering is disabled by config. Call
// Start to begin the background reporting loop.
func New(cfg Config) *Reporter {
	if cfg.Disabled() {
		return nil
	}
	return &Reporter{
		cfg:        cfg,
		client:     &http.Client{Timeout: 10 * time.Second},
		queue:      make(chan usage, 4096),
		probeEvery: 30 * time.Second,
		flushEvery: 2 * time.Second,
		maxBatch:   256,

		retryDelays: defaultRetryDelays,
		retryBudget: time.Minute,
	}
}

// Frozen reports whether the account is currently out of credit. Inference
// should be refused while true. A nil Reporter is never frozen (metering off).
func (r *Reporter) Frozen() bool {
	if r == nil {
		return false
	}
	return r.frozen.Load()
}

// Record enqueues a completed request's token usage, attributed to caller (the
// verified end-user subject; empty charges the deployment-owner account) and
// to model (the serving instance's slug; empty means the reporter's default
// model). It never blocks: if the queue is full the sample is dropped
// (best-effort metering). A nil Reporter and zero-token samples are ignored.
func (r *Reporter) Record(requestID, caller, model string, inputTokens, outputTokens int64) {
	r.RecordFor(requestID, Caller{Sub: caller}, model, inputTokens, outputTokens)
}

// RecordFor is Record with the full caller attribution (spender app and
// consent session for a spend-token caller).
func (r *Reporter) RecordFor(requestID string, caller Caller, model string, inputTokens, outputTokens int64) {
	if r == nil || (inputTokens <= 0 && outputTokens <= 0) {
		return
	}
	if model == r.cfg.Model {
		model = "" // batch-level default; keeps the wire body compact
	}
	select {
	case r.queue <- usage{RequestID: requestID, Caller: caller, Model: model, InputTokens: inputTokens, OutputTokens: outputTokens}:
	default:
		log.Printf("[billing] usage queue full; dropping sample (req=%s)", requestID)
	}
}

// Start runs the background batch-and-report loop until ctx is cancelled.
func (r *Reporter) Start(ctx context.Context) {
	if r == nil {
		return
	}
	go r.loop(ctx)
}

func (r *Reporter) loop(ctx context.Context) {
	flush := time.NewTicker(r.flushEvery)
	probe := time.NewTicker(r.probeEvery)
	defer flush.Stop()
	defer probe.Stop()

	var batch []usage
	drain := func() {
		// Pull everything currently queued, up to maxBatch.
		for len(batch) < r.maxBatch {
			select {
			case u := <-r.queue:
				batch = append(batch, u)
			default:
				return
			}
		}
	}

	for {
		select {
		case <-ctx.Done():
			drain()
			if len(batch) > 0 {
				r.send(context.Background(), batch)
			}
			return
		case u := <-r.queue:
			batch = append(batch, u)
			drain()
			if len(batch) >= r.maxBatch {
				r.send(ctx, batch)
				batch = batch[:0]
			}
		case <-flush.C:
			drain()
			if len(batch) > 0 {
				r.send(ctx, batch)
				batch = batch[:0]
			}
		case <-probe.C:
			// Refresh the freeze state even when idle.
			if len(batch) == 0 {
				r.send(ctx, nil)
			}
		}
	}
}

// send posts a batch to the AI-usage endpoint and updates the freeze state
// from the response. A nil/empty batch is a pure balance probe.
//
// Outcomes:
//   - 200: done; the freeze state is taken from the answer.
//   - 422 (unpriced models): final. The control plane metered the priced
//     lines of the batch and refused the rest, so nothing is resent; the
//     refused lines are logged at ERROR and counted per model.
//   - a transport error or a 5xx (502, 503, 504 included): the SAME batch is
//     resent after each of retryDelays, within retryBudget. Request ids are
//     idempotent on the control plane, so a resend after a lost answer never
//     double-charges. After the last attempt the lines are logged at ERROR
//     and counted as dropped.
//   - any other status: final, logged and counted as dropped.
//
// The relay's "cannot relay" answers (404, 403, 503) still fall back to the
// direct endpoint within one attempt (push). Retries run on the reporting
// loop's goroutine: Record never blocks (it drops on a full queue, as
// before), and lines keep their order because one batch is in flight at a
// time. A balance probe (empty batch) is not retried: the next tick asks
// again.
func (r *Reporter) send(ctx context.Context, batch []usage) {
	body := r.reportBody(batch)
	start := time.Now()
	for attempt := 0; ; attempt++ {
		status, out, err := r.push(ctx, body)
		if !errors.Is(err, errNoEndpoint) {
			pushMetrics.lastStatus.Store(int64(status)) // 0: transport error
			pushMetrics.lastStatusSet.Store(true)
		}
		var reason string
		switch {
		case errors.Is(err, errNoEndpoint):
			log.Printf("[billing] usage not reported: no relay and no direct endpoint")
			r.drop(batch, "no relay and no direct endpoint")
			return
		case err == nil && status == http.StatusOK:
			r.frozen.Store(out.Frozen)
			return
		case err == nil && status == http.StatusUnprocessableEntity:
			r.unpriced(batch, out)
			return
		case err == nil && status < 500:
			log.Printf("[billing] usage report status %d (final)", status)
			r.drop(batch, fmt.Sprintf("status %d", status))
			return
		case err != nil:
			reason = err.Error()
		default:
			reason = fmt.Sprintf("status %d", status)
		}
		if len(batch) == 0 {
			log.Printf("[billing] balance probe failed: %s", reason)
			return
		}
		if attempt >= len(r.retryDelays) || time.Since(start)+r.retryDelays[attempt] > r.retryBudget {
			r.drop(batch, fmt.Sprintf("%s after %d attempts", reason, attempt+1))
			return
		}
		wait := r.retryDelays[attempt]
		log.Printf("[billing] usage report failed (%s); resending %d lines in %v", reason, len(batch), wait)
		select {
		case <-ctx.Done():
			r.drop(batch, reason+"; shutting down")
			return
		case <-time.After(wait):
		}
	}
}

// reportBody builds the wire body for a batch.
func (r *Reporter) reportBody(batch []usage) reportRequest {
	body := reportRequest{
		AccountID: r.cfg.AccountID,
		Model:     r.cfg.Model,
		Requests:  make([]reportRequestLn, 0, len(batch)),
	}
	for _, u := range batch {
		body.Requests = append(body.Requests, reportRequestLn{
			RequestID:    u.RequestID,
			CallerSub:    u.Caller.Sub,
			CallerLedger: u.Caller.Ledger,
			PayerApp:     u.Caller.App,
			SID:          u.Caller.SID,
			Model:        u.Model,
			InputTokens:  u.InputTokens,
			OutputTokens: u.OutputTokens,
		})
	}
	return body
}

// errNoEndpoint: neither the relay nor the direct endpoint can be used.
var errNoEndpoint = errors.New("no relay and no direct endpoint")

// push makes one attempt: through the manager relay when it is available,
// and to the direct endpoint when the relay is not configured or answers
// that it cannot relay (relayUnavailable). Any other relay answer, a 502
// included, is the attempt's outcome.
func (r *Reporter) push(ctx context.Context, body reportRequest) (int, reportResponse, error) {
	if r.useRelay() {
		relayed := body
		relayed.AccountID = ""
		status, out, err := r.post(ctx, r.cfg.RelayURL+"/usage", r.cfg.RelayToken, relayed)
		if err != nil || !r.relayUnavailable(status) {
			return status, out, err
		}
		// The manager cannot relay: report directly, as before.
	}
	if !r.cfg.legacy() {
		return 0, reportResponse{}, errNoEndpoint
	}
	return r.post(ctx, r.cfg.ReportURL, r.cfg.ReportToken, body)
}

// lineModel is the model a line is metered under: its own slug, or the
// batch-level default it was elided for.
func (r *Reporter) lineModel(u usage) string {
	if u.Model != "" {
		return u.Model
	}
	return r.cfg.Model
}

// unpriced handles a 422: the control plane metered the batch's priced
// lines and refused those of the models it lists.
func (r *Reporter) unpriced(batch []usage, out reportResponse) {
	var models []string
	_ = json.Unmarshal(out.Models, &models)
	refused := map[string]bool{}
	for _, m := range models {
		refused[m] = true
	}
	var ids []string
	for _, u := range batch {
		if m := r.lineModel(u); refused[m] {
			pushMetrics.addUnpriced(m, 1)
			ids = append(ids, u.RequestID)
		}
	}
	log.Printf("[billing] ERROR: usage refused for unpriced models %v (%s): %d of %d lines not metered %v; %d metered",
		models, out.Error, len(ids), len(batch), ids, out.Metered)
}

// drop gives a batch up: logged at ERROR with its request ids and counted.
func (r *Reporter) drop(batch []usage, reason string) {
	if len(batch) == 0 {
		return
	}
	ids := make([]string, len(batch))
	for i, u := range batch {
		ids[i] = u.RequestID
	}
	pushMetrics.dropped.Add(int64(len(batch)))
	log.Printf("[billing] ERROR: %d usage lines dropped (%s): %v", len(batch), reason, ids)
}

// MaxProbeModels is the most model ids one price probe may carry.
const MaxProbeModels = 32

// ErrNoPriceVerdicts means the control plane answered without a "models"
// object, which is what a control plane that predates probe_models does.
var ErrNoPriceVerdicts = errors.New("the control plane's answer carries no price verdicts")

// ProbePrices asks the control plane, in one usage push carrying
// probe_models and no lines, whether each model id has a price. The answer
// is read on 200 and 422 alike. Any failure is an error: a transport error,
// another status, an answer without the "models" object, or one carrying
// "error" (the price catalog could not be read). A model missing from the
// returned map has no verdict; callers treat it as unpriced.
//
// Retries like a usage push (send): a transport error or a 5xx is asked
// again after each of retryDelays within retryBudget, so a control-plane
// restart overlapping a boot does not leave the models refused. Any other
// answer is definitive at once: 200/422 (with or without verdicts, with or
// without "error") and any other 4xx. When the retries run out, or ctx ends,
// the last failure is returned, so the caller still refuses.
func (r *Reporter) ProbePrices(ctx context.Context, ids []string) (map[string]PriceVerdict, error) {
	if r == nil {
		return nil, errors.New("metering is not configured")
	}
	if len(ids) == 0 {
		return map[string]PriceVerdict{}, nil
	}
	if len(ids) > MaxProbeModels {
		return nil, fmt.Errorf("%d models to probe, at most %d", len(ids), MaxProbeModels)
	}
	body := r.reportBody(nil)
	body.ProbeModels = ids
	start := time.Now()
	var status int
	var out reportResponse
	for attempt := 0; ; attempt++ {
		var err error
		status, out, err = r.push(ctx, body)
		if errors.Is(err, errNoEndpoint) {
			return nil, err
		}
		if err == nil && status < 500 {
			break // a definitive answer
		}
		if err == nil {
			err = fmt.Errorf("status %d", status)
		}
		if ctx.Err() != nil {
			return nil, err
		}
		if attempt >= len(r.retryDelays) || time.Since(start)+r.retryDelays[attempt] > r.retryBudget {
			return nil, fmt.Errorf("%w (after %d attempts)", err, attempt+1)
		}
		wait := r.retryDelays[attempt]
		log.Printf("[billing] price probe failed (%v); asking again in %v", err, wait)
		select {
		case <-ctx.Done():
			return nil, err
		case <-time.After(wait):
		}
	}
	if status != http.StatusOK && status != http.StatusUnprocessableEntity {
		return nil, fmt.Errorf("status %d", status)
	}
	if status == http.StatusOK {
		r.frozen.Store(out.Frozen)
	}
	var verdicts map[string]PriceVerdict
	if len(out.Models) == 0 || json.Unmarshal(out.Models, &verdicts) != nil || verdicts == nil {
		return nil, ErrNoPriceVerdicts
	}
	if out.Error != "" {
		return verdicts, fmt.Errorf("the control plane could not read its prices: %s", out.Error)
	}
	return verdicts, nil
}

// useRelay reports whether the next call should go through the manager.
func (r *Reporter) useRelay() bool {
	return r.cfg.relay() && time.Now().UnixNano() >= r.relayDownUntil.Load()
}

// relayRetry is how long the legacy endpoint is used after the manager said
// it cannot relay, before the relay is tried again.
const relayRetry = 10 * time.Minute

// relayUnavailable records a manager answer that means "this enclave cannot
// relay" and reports whether status was one: 404 (a runtime without the
// relay route) or 503 (relay not configured on the enclave), and 403 (the
// container was loaded without an app id), which is a deployment fault
// logged loudly. The caller then falls back to the direct endpoint.
func (r *Reporter) relayUnavailable(status int) bool {
	switch status {
	case http.StatusNotFound, http.StatusServiceUnavailable:
	case http.StatusForbidden:
		log.Printf("[billing] ERROR: the manager refused to relay usage (403): this container was loaded without an app id")
	default:
		return false
	}
	now := time.Now()
	if prev := r.relayDownUntil.Swap(now.Add(relayRetry).UnixNano()); prev <= now.UnixNano() {
		log.Printf("[billing] usage relay unavailable (status %d); reporting directly for %v", status, relayRetry)
	}
	return true
}

// post sends one JSON report and decodes the reply on a 200 or a 422.
func (r *Reporter) post(ctx context.Context, url, token string, body reportRequest) (int, reportResponse, error) {
	var out reportResponse
	buf, err := json.Marshal(body)
	if err != nil {
		return 0, out, err
	}
	reqCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(buf))
	if err != nil {
		return 0, out, err
	}
	req.Header.Set("Content-Type", "application/json")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := r.client.Do(req)
	if err != nil {
		return 0, out, err
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusOK:
		err = json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&out)
	case http.StatusUnprocessableEntity:
		// Final whatever its body says: a body that does not decode only
		// loses the detail of which models were refused.
		_ = json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&out)
	}
	return resp.StatusCode, out, err
}
