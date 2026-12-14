// Copyright (c) Privasys. All rights reserved.
// Licensed under the GNU Affero General Public License v3.0.

package billing

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// scripted answers each POST with the next reply in its script (the last
// one repeats) and records every body it got. A reply with status 0 drops
// the connection (a transport error).
type scripted struct {
	mu      sync.Mutex
	replies []reply
	bodies  []reportRequest
	srv     *httptest.Server
}

type reply struct {
	status int
	body   string
	delay  time.Duration
}

func newScripted(t *testing.T, replies ...reply) *scripted {
	t.Helper()
	s := &scripted{replies: replies}
	s.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body reportRequest
		_ = json.NewDecoder(r.Body).Decode(&body)
		s.mu.Lock()
		n := len(s.bodies)
		s.bodies = append(s.bodies, body)
		rep := s.replies[min(n, len(s.replies)-1)]
		s.mu.Unlock()
		if rep.delay > 0 {
			time.Sleep(rep.delay)
		}
		if rep.status == 0 {
			conn, _, err := w.(http.Hijacker).Hijack()
			if err == nil {
				conn.Close()
			}
			return
		}
		w.WriteHeader(rep.status)
		w.Write([]byte(rep.body))
	}))
	t.Cleanup(s.srv.Close)
	return s
}

func (s *scripted) got() []reportRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]reportRequest(nil), s.bodies...)
}

// directReporter reports straight to s (no relay), retrying fast.
func directReporter(s *scripted) *Reporter {
	r := New(Config{AccountID: "acct", ReportURL: s.srv.URL + "/enclave/ai-usage", ReportToken: "t", Model: "chat"})
	r.retryDelays = []time.Duration{time.Millisecond, 2 * time.Millisecond, 4 * time.Millisecond}
	return r
}

func batchOf(ids ...string) []usage {
	var b []usage
	for _, id := range ids {
		b = append(b, usage{RequestID: id, InputTokens: 1})
	}
	return b
}

func requestIDs(body reportRequest) []string {
	var ids []string
	for _, l := range body.Requests {
		ids = append(ids, l.RequestID)
	}
	return ids
}

func TestProbePrices(t *testing.T) {
	ctx := context.Background()
	ids := []string{"chat", "asr"}

	// Priced and unpriced verdicts, read from the answer; the push carries
	// probe_models and no lines.
	s := newScripted(t, reply{status: 200, body: `{"frozen":true,"models":{"chat":{"priced":true,"price_book_version":7},"asr":{"priced":false,"price_book_version":7}}}`})
	r := directReporter(s)
	v, err := r.ProbePrices(ctx, ids)
	if err != nil || !v["chat"].Priced || v["chat"].PriceBookVersion != 7 || v["asr"].Priced {
		t.Fatalf("verdicts %+v, %v", v, err)
	}
	got := s.got()
	if len(got) != 1 || !slices.Equal(got[0].ProbeModels, ids) || len(got[0].Requests) != 0 {
		t.Fatalf("probe body %+v", got)
	}
	if !r.Frozen() {
		t.Fatal("a 200 probe answer must update the freeze state")
	}

	// The same verdicts on a 422.
	s = newScripted(t, reply{status: 422, body: `{"models":{"chat":{"priced":false}}}`})
	if v, err := directReporter(s).ProbePrices(ctx, ids); err != nil || v["chat"].Priced {
		t.Fatalf("422 verdicts %+v, %v", v, err)
	}

	for name, rep := range map[string]reply{
		"catalog error": {status: 200, body: `{"models":{"chat":{"priced":false}},"error":"price book unreadable"}`},
		"no models key": {status: 200, body: `{"frozen":false,"metered":0}`},
		"server error":  {status: 500, body: `{}`},
		"forbidden":     {status: 403, body: `{}`},
		"transport":     {status: 0},
	} {
		s := newScripted(t, rep)
		if _, err := directReporter(s).ProbePrices(ctx, ids); err == nil {
			t.Errorf("%s: the probe must fail", name)
		}
	}
	s = newScripted(t, reply{status: 200, body: `{}`})
	if _, err := directReporter(s).ProbePrices(ctx, ids); !errors.Is(err, ErrNoPriceVerdicts) {
		t.Errorf("no models key: %v, want ErrNoPriceVerdicts", err)
	}

	// Timeout.
	s = newScripted(t, reply{status: 200, body: `{"models":{}}`, delay: 500 * time.Millisecond})
	tctx, cancel := context.WithTimeout(ctx, 50*time.Millisecond)
	defer cancel()
	if _, err := directReporter(s).ProbePrices(tctx, ids); err == nil {
		t.Error("a probe past its deadline must fail")
	}

	// Limits.
	many := make([]string, MaxProbeModels+1)
	if _, err := directReporter(s).ProbePrices(ctx, many); err == nil {
		t.Error("more than MaxProbeModels ids must be refused")
	}
	var none *Reporter
	if _, err := none.ProbePrices(ctx, ids); err == nil {
		t.Error("no reporter: the probe must fail")
	}
}

func TestUnpricedPushIsFinalAndCounted(t *testing.T) {
	s := newScripted(t, reply{status: 422, body: `{"error":"unpriced models","models":["asr"],"metered":1}`})
	r := directReporter(s)
	before, dropped := pushMetrics.unpriced("asr"), pushMetrics.dropped.Load()
	batch := []usage{
		{RequestID: "a", InputTokens: 1},                // default model: priced
		{RequestID: "b", Model: "asr", InputTokens: 3},  // refused
		{RequestID: "c", Model: "asr", InputTokens: 60}, // refused
	}
	r.send(context.Background(), batch)

	if n := len(s.got()); n != 1 {
		t.Fatalf("a 422 is final: %d pushes, want 1", n)
	}
	if got := pushMetrics.unpriced("asr") - before; got != 2 {
		t.Fatalf("unpriced lines counted %d, want 2", got)
	}
	if pushMetrics.dropped.Load() != dropped {
		t.Fatal("a 422 is not a drop: the control plane metered the priced lines")
	}
	if pushMetrics.lastStatus.Load() != 422 {
		t.Fatalf("last push status %d", pushMetrics.lastStatus.Load())
	}
	var out bytes.Buffer
	WritePrometheus(&out)
	if !strings.Contains(out.String(), `cai_billing_unpriced_lines_total{model="asr"}`) ||
		!strings.Contains(out.String(), "cai_billing_last_push_status 422") ||
		!strings.Contains(out.String(), "cai_billing_dropped_lines_total") {
		t.Fatalf("metrics:\n%s", out.String())
	}
}

// 5xx answers are retried with the same batch, in order and without
// duplicates, until one succeeds; the success sets the freeze state.
func TestServerErrorsAreRetriedWithTheSameBatch(t *testing.T) {
	s := newScripted(t,
		reply{status: 503, body: `{}`},
		reply{status: 502, body: `{}`},
		reply{status: 504, body: `{}`},
		reply{status: 200, body: `{"frozen":true,"metered":3}`},
	)
	r := directReporter(s)
	dropped := pushMetrics.dropped.Load()
	r.send(context.Background(), batchOf("r1", "r2", "r3"))

	got := s.got()
	if len(got) != 4 {
		t.Fatalf("%d pushes, want 4 (three failures, one success)", len(got))
	}
	for i, b := range got {
		if ids := requestIDs(b); !slices.Equal(ids, []string{"r1", "r2", "r3"}) {
			t.Fatalf("push %d carried %v, want the same batch in order", i, ids)
		}
	}
	if !r.Frozen() || pushMetrics.dropped.Load() != dropped {
		t.Fatal("the successful retry must set the freeze state and drop nothing")
	}
}

func TestTransportErrorsAreRetried(t *testing.T) {
	s := newScripted(t, reply{status: 0}, reply{status: 200, body: `{"frozen":false}`})
	r := directReporter(s)
	dropped := pushMetrics.dropped.Load()
	r.send(context.Background(), batchOf("x1"))
	if got := s.got(); len(got) != 2 || !slices.Equal(requestIDs(got[1]), []string{"x1"}) {
		t.Fatalf("pushes %+v, want the batch resent once", got)
	}
	if pushMetrics.dropped.Load() != dropped {
		t.Fatal("nothing may be dropped after a successful retry")
	}
}

func TestClientErrorsAreFinalAndRetriesAreBounded(t *testing.T) {
	for _, status := range []int{400, 401, 409} {
		s := newScripted(t, reply{status: status, body: `{}`})
		dropped := pushMetrics.dropped.Load()
		directReporter(s).send(context.Background(), batchOf("f1", "f2"))
		if n := len(s.got()); n != 1 {
			t.Errorf("status %d: %d pushes, want 1 (final)", status, n)
		}
		if got := pushMetrics.dropped.Load() - dropped; got != 2 {
			t.Errorf("status %d: dropped %d lines, want 2", status, got)
		}
	}

	// Always failing: one attempt plus one per retry delay, then dropped.
	s := newScripted(t, reply{status: 500, body: `{}`})
	r := directReporter(s)
	dropped := pushMetrics.dropped.Load()
	r.send(context.Background(), batchOf("g1"))
	if n := len(s.got()); n != 1+len(r.retryDelays) {
		t.Fatalf("%d pushes, want %d", n, 1+len(r.retryDelays))
	}
	if pushMetrics.dropped.Load()-dropped != 1 || pushMetrics.lastStatus.Load() != 500 {
		t.Fatal("the exhausted batch must be counted as dropped")
	}

	// The retry budget cuts the schedule short.
	s = newScripted(t, reply{status: 500, body: `{}`})
	r = directReporter(s)
	r.retryDelays = []time.Duration{time.Millisecond, time.Hour}
	r.retryBudget = time.Second
	r.send(context.Background(), batchOf("h1"))
	if n := len(s.got()); n != 2 {
		t.Fatalf("budget: %d pushes, want 2", n)
	}

	// A balance probe (no lines) is not retried.
	s = newScripted(t, reply{status: 500, body: `{}`})
	directReporter(s).send(context.Background(), nil)
	if n := len(s.got()); n != 1 {
		t.Fatalf("balance probe: %d pushes, want 1", n)
	}
}

// The relay's "cannot relay" 503 still falls back to the direct endpoint,
// and a 5xx from the direct endpoint is then retried there.
func TestRelayFallbackThenRetry(t *testing.T) {
	relay := newFake(t, http.StatusServiceUnavailable)
	direct := newScripted(t, reply{status: 503, body: `{}`}, reply{status: 200, body: `{"frozen":true}`})
	r := New(Config{
		Model:    "chat",
		RelayURL: relay.srv.URL + "/api/v1/containers/c", RelayToken: "ct",
		AccountID: "acct", ReportURL: direct.srv.URL + "/enclave/ai-usage", ReportToken: "t",
	})
	r.retryDelays = []time.Duration{time.Millisecond, time.Millisecond}
	r.send(context.Background(), batchOf("z1"))
	if relay.calls.Load() != 1 {
		t.Fatalf("relay asked %d times, want once (then direct until relayRetry)", relay.calls.Load())
	}
	if got := direct.got(); len(got) != 2 || got[1].AccountID != "acct" || !slices.Equal(requestIDs(got[1]), []string{"z1"}) {
		t.Fatalf("direct pushes %+v", got)
	}
	if !r.Frozen() {
		t.Fatal("freeze state from the direct answer")
	}
}

// Retrying never blocks Record: the loop is busy resending while Record
// keeps enqueueing.
func TestRecordDoesNotBlockDuringRetries(t *testing.T) {
	s := newScripted(t, reply{status: 500, body: `{}`})
	r := directReporter(s)
	r.retryDelays = []time.Duration{300 * time.Millisecond, 300 * time.Millisecond}
	r.flushEvery = time.Millisecond
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	r.Start(ctx)
	r.Record("first", "", "", 1, 0)
	deadline := time.Now().Add(2 * time.Second)
	for len(s.got()) == 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	start := time.Now()
	for i := 0; i < 1000; i++ {
		r.Record("more", "", "", 1, 0)
	}
	if took := time.Since(start); took > 100*time.Millisecond {
		t.Fatalf("Record blocked during retries: %v for 1000 calls", took)
	}
}

// The probe retries transport errors and 5xx like a usage push, asking the
// same question each time, and takes the first definitive answer.
func TestProbeRetriesThenAnswers(t *testing.T) {
	s := newScripted(t,
		reply{status: 0},
		reply{status: 503, body: `{}`},
		reply{status: 502, body: `{}`},
		reply{status: 200, body: `{"models":{"chat":{"priced":true,"price_book_version":4}}}`},
	)
	v, err := directReporter(s).ProbePrices(context.Background(), []string{"chat"})
	if err != nil || !v["chat"].Priced {
		t.Fatalf("after retries: %+v, %v", v, err)
	}
	got := s.got()
	if len(got) != 4 {
		t.Fatalf("%d attempts, want 4", len(got))
	}
	for i, b := range got {
		if !slices.Equal(b.ProbeModels, []string{"chat"}) || len(b.Requests) != 0 {
			t.Fatalf("attempt %d asked %+v", i, b)
		}
	}
}

// Definitive answers are final at once; only transport errors and 5xx retry,
// and the probe still refuses once the retries run out.
func TestProbeDefinitiveAnswersAreFinal(t *testing.T) {
	ctx := context.Background()
	for name, rep := range map[string]reply{
		"unpriced":      {status: 200, body: `{"models":{"chat":{"priced":false}}}`},
		"422 verdicts":  {status: 422, body: `{"models":{"chat":{"priced":false}}}`},
		"catalog error": {status: 200, body: `{"models":{},"error":"catalog unreadable"}`},
		"missing entry": {status: 200, body: `{"models":{"other":{"priced":true}}}`},
		"no models key": {status: 200, body: `{"frozen":false}`},
		"forbidden":     {status: 403, body: `{}`},
	} {
		s := newScripted(t, rep, reply{status: 200, body: `{"models":{"chat":{"priced":true}}}`})
		v, _ := directReporter(s).ProbePrices(ctx, []string{"chat"})
		if n := len(s.got()); n != 1 {
			t.Errorf("%s: %d attempts, want 1", name, n)
		}
		if v["chat"].Priced {
			t.Errorf("%s: the later priced answer must never be asked for", name)
		}
	}

	// 5xx throughout: one attempt per retry delay, then a refusal.
	s := newScripted(t, reply{status: 500, body: `{}`})
	r := directReporter(s)
	if _, err := r.ProbePrices(ctx, []string{"chat"}); err == nil {
		t.Fatal("exhausted retries must still refuse")
	}
	if n := len(s.got()); n != 1+len(r.retryDelays) {
		t.Fatalf("%d attempts, want %d", n, 1+len(r.retryDelays))
	}

	// The caller's deadline stops the retries.
	s = newScripted(t, reply{status: 503, body: `{}`})
	r = directReporter(s)
	r.retryDelays = []time.Duration{time.Hour}
	r.retryBudget = 2 * time.Hour
	tctx, cancel := context.WithTimeout(ctx, 100*time.Millisecond)
	defer cancel()
	start := time.Now()
	if _, err := r.ProbePrices(tctx, []string{"chat"}); err == nil {
		t.Fatal("a probe cut off by its deadline must refuse")
	}
	if took := time.Since(start); took > 2*time.Second {
		t.Fatalf("the deadline did not stop the retries: %v", took)
	}
}
