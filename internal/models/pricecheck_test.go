package models

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// probeRecorder is a PriceCheck answering from a fixed table and recording
// every probe it got.
type probeRecorder struct {
	mu     sync.Mutex
	probes [][]string
	answer func(id string) (error, bool) // (verdict, answered)
}

func (p *probeRecorder) check(_ context.Context, ids []string) map[string]error {
	p.mu.Lock()
	p.probes = append(p.probes, append([]string(nil), ids...))
	p.mu.Unlock()
	out := map[string]error{}
	for _, id := range ids {
		if err, ok := p.answer(id); ok {
			out[id] = err
		}
	}
	return out
}

func (p *probeRecorder) calls() [][]string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([][]string(nil), p.probes...)
}

func pricedExcept(unpriced ...string) *probeRecorder {
	return &probeRecorder{answer: func(id string) (error, bool) {
		if slices.Contains(unpriced, id) {
			return fmt.Errorf("no price configured for %s", id), true
		}
		return nil, true
	}}
}

// One probe per apply, carrying every requested model; a priced model
// loads, an unpriced one ends failed with the reason and never starts.
func TestPriceCheckGatesEachModel(t *testing.T) {
	fakeVLLM(t)
	f := NewFleet(t.TempDir(), 18500, "", "")
	t.Cleanup(func() { _ = f.UnloadAll() })
	pc := pricedExcept("asr")
	f.SetPriceCheck(pc.check)

	if err := f.Apply(map[Task]LoadRequest{
		TaskGenerate:   {Model: "chat", GPUMemoryUtilization: 0.74},
		TaskTranscribe: {Task: TaskTranscribe, Model: "asr"},
	}, true); err != nil {
		t.Fatal(err)
	}
	tr := f.Instance(TaskTranscribe)
	waitState(t, tr, StateFailed, 5*time.Second)
	if s := tr.Status(); s.Model != "asr" || s.Error != "no price configured for asr" {
		t.Fatalf("transcribe status %+v", s)
	}
	waitState(t, f.Instance(TaskGenerate), StateLoading, 5*time.Second)
	if calls := pc.calls(); len(calls) != 1 || !slices.Equal(calls[0], []string{"chat", "asr"}) {
		t.Fatalf("probes %v, want one probe of [chat asr]", calls)
	}
	st := f.Status()
	if st.State != StateFailed || !strings.Contains(st.Error, "asr: no price configured for asr") {
		t.Fatalf("aggregate status %+v", st.Status)
	}

	// Re-delivering the same set does not probe the model already loading
	// (no load happens for it), only the one that failed.
	if err := f.Apply(map[Task]LoadRequest{
		TaskGenerate:   {Model: "chat", GPUMemoryUtilization: 0.74},
		TaskTranscribe: {Task: TaskTranscribe, Model: "asr"},
	}, true); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for len(pc.calls()) < 2 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if calls := pc.calls(); len(calls) != 2 || !slices.Equal(calls[1], []string{"asr"}) {
		t.Fatalf("probes %v, want the second to carry only asr", calls)
	}
}

// A failed probe, or an answer without this model's verdict, refuses.
func TestPriceCheckFailsClosed(t *testing.T) {
	t.Setenv("PATH", t.TempDir()) // nothing may start
	for name, pc := range map[string]*probeRecorder{
		"probe error": {answer: func(id string) (error, bool) {
			return errors.New("price check failed: status 502"), true
		}},
		"no verdict": {answer: func(string) (error, bool) { return nil, false }},
	} {
		f := NewFleet(t.TempDir(), 18510, "", "")
		f.SetPriceCheck(pc.check)
		if err := f.Apply(map[Task]LoadRequest{TaskEmbed: {Task: TaskEmbed, Model: "emb"}}, true); err != nil {
			t.Fatal(err)
		}
		inst := f.Instance(TaskEmbed)
		waitState(t, inst, StateFailed, 5*time.Second)
		if s := inst.Status(); !strings.HasPrefix(s.Error, "price check failed") {
			t.Errorf("%s: %q, want a price-check failure", name, s.Error)
		}
	}
}

// With no price check set (the flag off), loads go as before: nothing is
// probed and the load starts.
func TestNoPriceCheckLoadsAsBefore(t *testing.T) {
	fakeVLLM(t)
	f := NewFleet(t.TempDir(), 18520, "", "")
	t.Cleanup(func() { _ = f.UnloadAll() })
	pc := pricedExcept("emb")
	f.SetPriceCheck(pc.check)
	f.SetPriceCheck(nil) // off
	if err := f.Apply(map[Task]LoadRequest{TaskEmbed: {Task: TaskEmbed, Model: "emb"}}, true); err != nil {
		t.Fatal(err)
	}
	waitState(t, f.Instance(TaskEmbed), StateLoading, 5*time.Second)
	if len(pc.calls()) != 0 {
		t.Fatalf("the check is off but probed %v", pc.calls())
	}
}

// A boot restore goes through the same check.
func TestRestoreIsPriceChecked(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	dir := t.TempDir()
	saved, _ := json.Marshal(LoadRequest{Task: TaskRerank, Model: "rr"})
	if err := os.WriteFile(filepath.Join(dir, "last-load-rerank.json"), saved, 0o600); err != nil {
		t.Fatal(err)
	}
	f := NewFleet(t.TempDir(), 18530, "", filepath.Join(dir, "last-load.json"))
	pc := pricedExcept("rr")
	f.SetPriceCheck(pc.check)
	if _, err := f.RestoreFromDisk(); err != nil {
		t.Fatal(err)
	}
	inst := f.Instance(TaskRerank)
	waitState(t, inst, StateFailed, 5*time.Second)
	if s := inst.Status(); s.Error != "no price configured for rr" {
		t.Fatalf("restored load: %+v", s)
	}
	if calls := pc.calls(); len(calls) != 1 || !slices.Equal(calls[0], []string{"rr"}) {
		t.Fatalf("probes %v", calls)
	}
}
