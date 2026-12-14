package models

import (
	"bytes"
	"context"
	"errors"
	"log"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

const (
	pinRepo  = "Org/model-x"
	pinRev   = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
	otherRev = "afd6933fb4202af436a027b70aa3f8cab490769c"
)

// fakeHub points the hub cache at a temp dir and replaces the hub client.
// fetch decides what one fetch does; every call is recorded.
type fakeHub struct {
	dir   string
	mu    sync.Mutex
	calls []string // "repo@revision"
}

func newFakeHub(t *testing.T, fetch func(h *fakeHub, repo, rev string) (string, error)) *fakeHub {
	t.Helper()
	h := &fakeHub{dir: t.TempDir()}
	t.Setenv("HF_HUB_CACHE", h.dir)
	prev := fetchSnapshot
	fetchSnapshot = func(_ context.Context, repo, rev string) (string, error) {
		h.mu.Lock()
		h.calls = append(h.calls, repo+"@"+rev)
		h.mu.Unlock()
		return fetch(h, repo, rev)
	}
	t.Cleanup(func() { fetchSnapshot = prev })
	return h
}

// snapshot creates the snapshot directory of repo at rev and returns it.
func (h *fakeHub) snapshot(t *testing.T, repo, rev string) string {
	t.Helper()
	dir := filepath.Join(h.dir, hubRepoDir(repo), "snapshots", rev)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func (h *fakeHub) callList() []string {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]string(nil), h.calls...)
}

// captureLog collects the standard logger's output for the test.
func captureLog(t *testing.T) *bytes.Buffer {
	t.Helper()
	var buf bytes.Buffer
	log.SetOutput(&buf)
	t.Cleanup(func() { log.SetOutput(os.Stderr) })
	return &buf
}

// A pinned model is fetched at its commit and served from that commit's
// snapshot directory, so vLLM reads exactly those files.
func TestPinnedFetchServesTheCommitSnapshot(t *testing.T) {
	var want string
	hub := newFakeHub(t, func(h *fakeHub, repo, rev string) (string, error) {
		return want, nil
	})
	want = hub.snapshot(t, pinRepo, pinRev)
	logs := captureLog(t)

	m := NewManager(TaskGenerate, t.TempDir(), 18400, "", "")
	got, err := m.prepareModelPath(context.Background(), LoadRequest{Model: pinRepo, Revision: pinRev}, pinRepo, 0)
	if err != nil {
		t.Fatalf("pinned fetch: %v", err)
	}
	if got != want {
		t.Fatalf("served path %q, want the commit snapshot %q", got, want)
	}
	if calls := hub.callList(); !slices.Equal(calls, []string{pinRepo + "@" + pinRev}) {
		t.Fatalf("hub calls %v, want one fetch at the pinned commit", calls)
	}
	if snapshotRevision(resolveModelDir(got)) != pinRev {
		t.Fatalf("the served directory does not report the pinned commit")
	}
	args := buildVLLMArgs(LoadRequest{Model: pinRepo, Dtype: "auto", MaxModelLen: 8192, GPUMemoryUtilization: 0.74}, got, 8000)
	if args[1] != want || flagValue(args, "--served-model-name") != pinRepo {
		t.Fatalf("vLLM must serve the snapshot directory under the canonical name: %v", args)
	}
	if strings.Contains(logs.String(), "unpinned") {
		t.Fatalf("a pinned model must not be logged as unpinned: %s", logs)
	}
}

// The hub handing back another commit is refused, and the load fails with a
// clear reason before any engine starts.
func TestPinnedMismatchIsRefused(t *testing.T) {
	newFakeHub(t, func(h *fakeHub, repo, rev string) (string, error) {
		return h.snapshot(t, repo, otherRev), nil
	})
	m := NewManager(TaskGenerate, t.TempDir(), 18401, "", "")
	_, err := m.prepareModelPath(context.Background(), LoadRequest{Model: pinRepo, Revision: pinRev}, pinRepo, 0)
	if err == nil || !strings.Contains(err.Error(), "refusing to serve") || !strings.Contains(err.Error(), otherRev) {
		t.Fatalf("mismatch must be refused naming both commits, got %v", err)
	}

	// Through Load: the instance ends failed with the reason, no vLLM.
	t.Setenv("PATH", t.TempDir())
	if err := m.Load(LoadRequest{Model: pinRepo, Revision: pinRev}); err != nil {
		t.Fatal(err)
	}
	waitState(t, m, StateFailed, 5*time.Second)
	if s := m.Status(); !strings.Contains(s.Error, "pinned revision") || !strings.Contains(s.Error, "refusing to serve") {
		t.Fatalf("failure state must say why: %+v", s)
	}
}

func TestPinnedFetchFailureUsesTheVolumeOrRefuses(t *testing.T) {
	hub := newFakeHub(t, func(h *fakeHub, repo, rev string) (string, error) {
		return "", errors.New("network unreachable")
	})
	m := NewManager(TaskGenerate, t.TempDir(), 18402, "", "")
	ctx := context.Background()

	// Not on the volume: refused.
	if _, err := m.prepareModelPath(ctx, LoadRequest{Revision: pinRev}, pinRepo, 0); err == nil || !strings.Contains(err.Error(), "not on the volume") {
		t.Fatalf("missing commit must be refused, got %v", err)
	}
	// Already on the volume (a restore without network): served.
	want := hub.snapshot(t, pinRepo, pinRev)
	if got, err := m.prepareModelPath(ctx, LoadRequest{Revision: pinRev}, pinRepo, 0); err != nil || got != want {
		t.Fatalf("commit on the volume: got %q, %v; want %q", got, err, want)
	}
	// Another commit on the volume does not stand in for the pin.
	if _, err := m.prepareModelPath(ctx, LoadRequest{Revision: otherRev}, pinRepo, 0); err == nil {
		t.Fatal("a different cached commit must not satisfy the pin")
	}
}

func TestPinRefusesNonCommitsAndLocalModels(t *testing.T) {
	newFakeHub(t, func(h *fakeHub, repo, rev string) (string, error) {
		t.Fatalf("no fetch expected, got %s@%s", repo, rev)
		return "", nil
	})
	m := NewManager(TaskGenerate, t.TempDir(), 18403, "", "")
	ctx := context.Background()
	for _, rev := range []string{"main", "v1.0", strings.ToUpper(pinRev), pinRev[:12]} {
		if _, err := m.prepareModelPath(ctx, LoadRequest{Revision: rev}, pinRepo, 0); err == nil {
			t.Errorf("revision %q must be refused", rev)
		}
	}
	if _, err := m.prepareModelPath(ctx, LoadRequest{Revision: pinRev}, "/models/qwen4", 0); err == nil || !strings.Contains(err.Error(), "not a Hugging Face repository") {
		t.Fatalf("a pin on a local model must be refused, got %v", err)
	}
	if !IsCommitRevision(pinRev) || IsCommitRevision("main") {
		t.Fatal("IsCommitRevision")
	}
	// The fleet refuses a malformed pin before touching anything.
	f := NewFleet(t.TempDir(), 18404, "", "")
	if err := f.Apply(map[Task]LoadRequest{TaskGenerate: {Model: pinRepo, Revision: "main"}}, true); err == nil {
		t.Fatal("Apply must refuse a non-commit revision")
	}
}

// Unpinned: today's fetch at main, plus a warning naming the model. Local
// models are not hub models and are not warned about.
func TestUnpinnedModelIsFetchedAtMainWithAWarning(t *testing.T) {
	hub := newFakeHub(t, func(h *fakeHub, repo, rev string) (string, error) { return "", nil })
	logs := captureLog(t)
	m := NewManager(TaskEmbed, t.TempDir(), 18405, "", "")

	got, err := m.prepareModelPath(context.Background(), LoadRequest{Model: pinRepo}, pinRepo, 0)
	if err != nil || got != pinRepo {
		t.Fatalf("unpinned: got %q, %v; want the repository id", got, err)
	}
	if calls := hub.callList(); !slices.Equal(calls, []string{pinRepo + "@"}) {
		t.Fatalf("hub calls %v, want one fetch at main", calls)
	}
	if out := logs.String(); !strings.Contains(out, "WARNING") || !strings.Contains(out, pinRepo+" is unpinned") {
		t.Fatalf("missing unpinned warning: %q", out)
	}

	logs.Reset()
	if got, err := m.prepareModelPath(context.Background(), LoadRequest{Model: "local"}, "/models/local", 0); err != nil || got != "/models/local" {
		t.Fatalf("local: %q %v", got, err)
	}
	if logs.Len() != 0 || len(hub.callList()) != 1 {
		t.Fatalf("a local model is neither fetched nor warned about: %q", logs.String())
	}
}

// The pin is saved with the load and a boot restore fetches the same commit.
func TestRestoreKeepsThePin(t *testing.T) {
	fakeVLLM(t)
	hub := newFakeHub(t, func(h *fakeHub, repo, rev string) (string, error) {
		return h.snapshot(t, repo, rev), nil
	})
	dir := t.TempDir()
	state := filepath.Join(dir, "last-load.json")

	// What a successful pinned load persists.
	saver := NewManager(TaskTranscribe, t.TempDir(), 18410, "", filepath.Join(dir, "last-load-transcribe.json"))
	saver.persistRequest(saver.normalizeRequest(LoadRequest{Model: pinRepo, Revision: pinRev}))
	saved, err := saver.readPersistedRequest()
	if err != nil || saved.Revision != pinRev {
		t.Fatalf("persisted request lost the pin: %+v %v", saved, err)
	}

	f := NewFleet(t.TempDir(), 18410, "", state)
	t.Cleanup(func() { _ = f.UnloadAll() })
	if _, err := f.RestoreFromDisk(); err != nil {
		t.Fatalf("restore: %v", err)
	}
	inst := f.Instance(TaskTranscribe)
	waitState(t, inst, StateLoading, 5*time.Second)
	deadline := time.Now().Add(5 * time.Second)
	for len(hub.callList()) == 0 && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if calls := hub.callList(); !slices.Equal(calls, []string{pinRepo + "@" + pinRev}) {
		t.Fatalf("restore fetched %v, want the pinned commit", calls)
	}
	if s := inst.Status(); s.Request == nil || s.Request.Revision != pinRev {
		t.Fatalf("restored load lost the pin: %+v", s)
	}
}

func TestGenerateUtilizationBeside(t *testing.T) {
	for _, c := range []struct {
		sidecars []Task
		want     float64
	}{
		{nil, 0.90},
		{[]Task{TaskTranscribe}, 0.90},
		{[]Task{TaskEmbed}, 0.86},
		{[]Task{TaskEmbed, TaskRerank}, 0.78},
		{[]Task{TaskEmbed, TaskRerank, TaskTranscribe}, 0.74},
	} {
		if got := GenerateUtilizationBeside(c.sidecars); got != c.want {
			t.Errorf("beside %v: %v, want %v", c.sidecars, got, c.want)
		}
	}
}

// The fleet refuses a set whose slices add up to more than the whole GPU.
func TestFleetRefusesAnOverBudgetSet(t *testing.T) {
	f := NewFleet(t.TempDir(), 18420, "", "")
	all := func(gen float64) map[Task]LoadRequest {
		return map[Task]LoadRequest{
			TaskGenerate:   {Model: "g", GPUMemoryUtilization: gen},
			TaskEmbed:      {Task: TaskEmbed, Model: "e"},
			TaskRerank:     {Task: TaskRerank, Model: "r"},
			TaskTranscribe: {Task: TaskTranscribe, Model: "t"},
		}
	}
	if err := f.checkGPUBudget(all(0.74)); err != nil {
		t.Fatalf("0.74 + 0.08 + 0.08 + 0.04 must fit: %v", err)
	}
	if err := f.checkGPUBudget(all(0.80)); err != nil {
		t.Fatalf("exactly 1.0 is allowed: %v", err)
	}
	err := f.checkGPUBudget(all(0.82))
	if err == nil || !strings.Contains(err.Error(), "over budget") || !strings.Contains(err.Error(), "1.02") {
		t.Fatalf("0.82 + 0.20 must be refused with the sum, got %v", err)
	}
	// The default generate slice (0.90) next to both pooling sidecars.
	if err := f.checkGPUBudget(map[Task]LoadRequest{TaskGenerate: {Model: "g"}, TaskEmbed: {Model: "e"}, TaskRerank: {Model: "r"}}); err == nil {
		t.Fatal("0.90 + 0.08 + 0.08 must be refused")
	}

	// Through Apply: refused before anything changes, and an ad-hoc load is
	// checked against what is already desired.
	if err := f.Apply(all(0.82), true); err == nil {
		t.Fatal("Apply must refuse an over-budget set")
	}
	if st := f.Status(); st.Models[TaskGenerate].Model != "" {
		t.Fatalf("a refused Apply changed the fleet: %+v", st.Models[TaskGenerate])
	}
	t.Setenv("PATH", t.TempDir()) // the accepted loads below must not start a real vLLM
	t.Cleanup(func() { _ = f.UnloadAll() })
	if err := f.Apply(map[Task]LoadRequest{TaskGenerate: {Model: "g", GPUMemoryUtilization: 0.95}}, true); err != nil {
		t.Fatal(err)
	}
	if err := f.Apply(map[Task]LoadRequest{TaskTranscribe: {Task: TaskTranscribe, Model: "t", GPUMemoryUtilization: 0.06}}, false); err == nil {
		t.Fatal("an ad-hoc load must count the instances already desired (0.95 + 0.06)")
	}
}
