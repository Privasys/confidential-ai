package handler

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/privasys/confidential-ai/internal/billing"
	"github.com/privasys/confidential-ai/internal/config"
	"github.com/privasys/confidential-ai/internal/models"
)

// fakePriceBook is a management service answering usage pushes: a probe
// gets the configured answer; it records the probed ids.
type fakePriceBook struct {
	mu     sync.Mutex
	probes [][]string
	status int
	body   string
	delay  time.Duration
	srv    *httptest.Server
}

func newPriceBook(t *testing.T, status int, body string) *fakePriceBook {
	t.Helper()
	p := &fakePriceBook{status: status, body: body}
	p.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/billable-caller") {
			w.Write([]byte(`{"billable":true}`))
			return
		}
		var req struct {
			ProbeModels []string `json:"probe_models"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		p.mu.Lock()
		if len(req.ProbeModels) > 0 {
			p.probes = append(p.probes, req.ProbeModels)
		}
		status, body, delay := p.status, p.body, p.delay
		p.mu.Unlock()
		if len(req.ProbeModels) == 0 {
			w.Write([]byte(`{"frozen":false}`))
			return
		}
		time.Sleep(delay)
		w.WriteHeader(status)
		w.Write([]byte(body))
	}))
	t.Cleanup(p.srv.Close)
	return p
}

func (p *fakePriceBook) reporter() *billing.Reporter {
	return billing.New(billing.Config{AccountID: "acct", ReportURL: p.srv.URL + "/api/v1/enclave/ai-usage", ReportToken: "t"})
}

func (p *fakePriceBook) probeCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.probes)
}

func TestCheckPricesFailsClosed(t *testing.T) {
	ids := []string{"chat", "asr"}
	for name, c := range map[string]struct {
		status    int
		body      string
		delay     time.Duration
		chat, asr string // "" = allowed, else the prefix of the refusal
	}{
		"priced and unpriced": {200, `{"models":{"chat":{"priced":true,"price_book_version":3},"asr":{"priced":false,"price_book_version":3}}}`, 0, "", "no price configured for asr"},
		"422 verdicts":        {422, `{"models":{"chat":{"priced":true},"asr":{"priced":true}}}`, 0, "", ""},
		"catalog error":       {200, `{"models":{"chat":{"priced":false},"asr":{"priced":false}},"error":"catalog unreadable"}`, 0, "price check failed", "price check failed"},
		"missing models key":  {200, `{"frozen":false}`, 0, "price check failed", "price check failed"},
		"missing entry":       {200, `{"models":{"chat":{"priced":true}}}`, 0, "", "price check failed"},
		"server error":        {500, `{}`, 0, "price check failed", "price check failed"},
		"timeout":             {200, `{"models":{"chat":{"priced":true},"asr":{"priced":true}}}`, time.Second, "price check failed", "price check failed"},
	} {
		p := newPriceBook(t, c.status, c.body)
		p.delay = c.delay
		h := &Handler{cfg: &config.Config{}}
		h.billing.Store(p.reporter())
		ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
		got := h.checkPrices(ctx, ids)
		cancel()
		for id, want := range map[string]string{"chat": c.chat, "asr": c.asr} {
			err, ok := got[id]
			switch {
			case !ok:
				t.Errorf("%s: no verdict for %s", name, id)
			case want == "" && err != nil:
				t.Errorf("%s: %s refused: %v", name, id, err)
			case want != "" && (err == nil || !strings.HasPrefix(err.Error(), want)):
				t.Errorf("%s: %s: %v, want %q", name, id, err, want)
			}
		}
	}

	// No reporter: nothing can be confirmed.
	h := &Handler{cfg: &config.Config{}}
	if err := h.checkPrices(context.Background(), ids)["chat"]; err == nil || !strings.HasPrefix(err.Error(), "price check failed") {
		t.Fatalf("no reporter: %v", err)
	}
}

// --price-check wires the check into the fleet: an unpriced model's load
// ends failed with the reason, after one probe. Off, nothing is probed.
func TestPriceCheckFlag(t *testing.T) {
	for _, on := range []bool{true, false} {
		p := newPriceBook(t, 200, `{"models":{"asr-local":{"priced":false,"price_book_version":1}}}`)
		t.Setenv("PATH", t.TempDir()) // no vLLM may start
		issuer, mint := jwksTestIDP(t)
		fleet := models.NewFleet(t.TempDir(), 18600, "", "")
		t.Cleanup(func() { _ = fleet.UnloadAll() })
		h := New(&config.Config{
			OIDCIssuer: issuer, OIDCAudience: "privasys-platform", AppID: testAppID,
			BillingAccountID: "acct", UsageReportURL: p.srv.URL + "/api/v1/enclave/ai-usage", UsageReportToken: "t",
			PriceCheck: on,
		}, fleet)
		h.oidcVerifier = NewOIDCVerifier(issuer, "")
		owner := mint(map[string]any{"iss": issuer, "sub": "owner", "exp": float64(time.Now().Add(time.Hour).Unix()), "roles": []string{h.loadRoles()[0]}})
		mux := http.NewServeMux()
		h.RegisterRoutes(mux)

		if rec := postLoad(t, mux, owner, `{"task":"transcribe","model":"asr-local"}`); rec.Code != http.StatusAccepted {
			t.Fatalf("on=%v: load %d %s", on, rec.Code, rec.Body.String())
		}
		inst := fleet.Instance(models.TaskTranscribe)
		deadline := time.Now().Add(10 * time.Second)
		for inst.Status().State != models.StateFailed && time.Now().Before(deadline) {
			time.Sleep(20 * time.Millisecond)
		}
		s := inst.Status()
		if on {
			if s.Error != "no price configured for asr-local" || p.probeCount() != 1 {
				t.Fatalf("flag on: status %+v, probes %d", s, p.probeCount())
			}
		} else {
			// Off: the load went ahead (and failed only because no vLLM is
			// installed here), with no probe.
			if strings.Contains(s.Error, "price") || p.probeCount() != 0 {
				t.Fatalf("flag off: status %+v, probes %d", s, p.probeCount())
			}
		}
	}
}

func TestMetricsCarryBillingCounters(t *testing.T) {
	h := New(&config.Config{}, nil)
	mux := http.NewServeMux()
	h.RegisterRoutes(mux)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest("GET", "/metrics", nil))
	if !strings.Contains(rec.Body.String(), "cai_billing_dropped_lines_total") ||
		!strings.Contains(rec.Body.String(), "# TYPE cai_billing_unpriced_lines_total counter") {
		t.Fatalf("metrics:\n%s", rec.Body.String())
	}
}
