package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

const testTranscribeModel = "CohereLabs/cohere-transcribe-2.0-nano-vllm"

// testTranscribeLocal is a slash-free id for tests that start a load: a Hugging
// Face id would make the manager try to fetch the snapshot first.
const testTranscribeLocal = "cohere-transcribe-2-nano"

// envValue returns the value os/exec will give key in the child process
// (Cmd.Environ applies the same last-wins de-duplication as Start).
func envValue(t *testing.T, env []string, key string) (string, bool) {
	t.Helper()
	cmd := exec.Command("vllm")
	cmd.Env = env
	for _, kv := range cmd.Environ() {
		if k, v, ok := strings.Cut(kv, "="); ok && k == key {
			return v, true
		}
	}
	return "", false
}

// The image sets VLLM_BATCH_INVARIANT=1 for every engine; the transcribe
// engine's final environment must carry 0 (the appended entry wins), and
// every other task must keep the inherited 1.
func TestVLLMEnv_TranscribeRunsWithoutBatchInvariance(t *testing.T) {
	t.Setenv("VLLM_BATCH_INVARIANT", "1")
	for _, task := range Tasks() {
		got, ok := envValue(t, vllmEnv(task, LoadRequest{Task: task}), "VLLM_BATCH_INVARIANT")
		want := "1"
		if task == TaskTranscribe {
			want = "0"
		}
		if !ok || got != want {
			t.Errorf("%s: VLLM_BATCH_INVARIANT = %q (set %v), want %q", task, got, ok, want)
		}
	}
	// The override is the last entry, so it wins over the inherited value.
	env := vllmEnv(TaskTranscribe, LoadRequest{Task: TaskTranscribe})
	last := -1
	for i, kv := range env {
		if strings.HasPrefix(kv, "VLLM_BATCH_INVARIANT=") {
			last = i
		}
	}
	if last < 0 || env[last] != "VLLM_BATCH_INVARIANT=0" {
		t.Fatalf("last VLLM_BATCH_INVARIANT entry must be =0: %v", env)
	}
}

// The duration cap the proxy meters as its fallback is the one the engine
// enforces; the other engines keep vLLM's default.
func TestVLLMEnv_TranscribeDecodeCap(t *testing.T) {
	got, ok := envValue(t, vllmEnv(TaskTranscribe, LoadRequest{}), "VLLM_MAX_AUDIO_DECODE_DURATION_S")
	if !ok || got != "600" || TranscribeMaxAudioSeconds != 600 {
		t.Fatalf("transcribe decode cap = %q (set %v), want 600", got, ok)
	}
	t.Setenv("VLLM_MAX_AUDIO_DECODE_DURATION_S", "") // restored after the test
	os.Unsetenv("VLLM_MAX_AUDIO_DECODE_DURATION_S")
	if _, ok := envValue(t, vllmEnv(TaskGenerate, LoadRequest{}), "VLLM_MAX_AUDIO_DECODE_DURATION_S"); ok {
		t.Fatal("generate must not carry the audio decode cap")
	}
}

func TestNormalizeTranscribeDefaults(t *testing.T) {
	m := NewManager(TaskTranscribe, t.TempDir(), 18003, "", "")
	r := m.normalizeRequest(LoadRequest{
		Model:                testTranscribeModel,
		EnableChunkedPrefill: true,
		MaxNumBatchedTokens:  32768,
		EnablePrefixCaching:  true,
		KVOffloadingSizeGB:   48,
		ReasoningParser:      "qwen3",
		ToolCallParser:       "qwen3_coder",
		EnableAutoToolChoice: true,
		ChatTemplate:         "gemma4",
		EnableThinking:       true,
		ReasoningEffortMap:   Qwen4ReasoningEffortMap,
		Watermark:            true,
	})
	if r.Task != TaskTranscribe || r.Dtype != "auto" {
		t.Fatalf("task/dtype: %+v", r)
	}
	if r.GPUMemoryUtilization != 0.04 || r.MaxNumSeqs != 4 || r.MaxModelLen != 0 {
		t.Fatalf("defaults: util %v, seqs %d, max_model_len %d; want 0.04, 4, 0", r.GPUMemoryUtilization, r.MaxNumSeqs, r.MaxModelLen)
	}
	if r.EnableChunkedPrefill || r.MaxNumBatchedTokens != 0 || r.EnablePrefixCaching || r.KVOffloadingSizeGB != 0 ||
		r.ReasoningParser != "" || r.ToolCallParser != "" || r.EnableAutoToolChoice || r.ChatTemplate != "" ||
		r.EnableThinking || r.ReasoningEffortMap != "" || r.Watermark {
		t.Fatalf("chat-only settings must be cleared: %+v", r)
	}
	// An explicit utilisation wins.
	if r := m.normalizeRequest(LoadRequest{Model: testTranscribeModel, GPUMemoryUtilization: 0.06}); r.GPUMemoryUtilization != 0.06 {
		t.Fatalf("explicit util overridden: %v", r.GPUMemoryUtilization)
	}
}

func TestBuildVLLMArgs_TranscribeTask(t *testing.T) {
	m := NewManager(TaskTranscribe, t.TempDir(), 8003, "", "")
	req := m.normalizeRequest(LoadRequest{Model: testTranscribeModel, EnablePrefixCaching: true, KVOffloadingSizeGB: 8, ReasoningParser: "qwen3"})
	args := buildVLLMArgs(req, testTranscribeModel, 8003)

	if got := flagValue(args, "--served-model-name"); got != testTranscribeModel {
		t.Fatalf("--served-model-name: got %q", got)
	}
	if got := flagValue(args, "--port"); got != "8003" {
		t.Fatalf("--port: got %q, want 8003", got)
	}
	if got := flagValue(args, "--host"); got != "127.0.0.1" {
		t.Fatalf("--host: got %q, want 127.0.0.1", got)
	}
	if got := flagValue(args, "--gpu-memory-utilization"); got != "0.04" {
		t.Fatalf("--gpu-memory-utilization: got %q, want 0.04", got)
	}
	if got := flagValue(args, "--max-num-seqs"); got != "4" {
		t.Fatalf("--max-num-seqs: got %q, want 4", got)
	}
	for _, flag := range []string{
		"--runner", "--convert", "--task",
		"--enable-chunked-prefill", "--no-enable-chunked-prefill", "--max-num-batched-tokens",
		"--enable-prefix-caching", "--kv-offloading-size",
		"--reasoning-parser", "--tool-call-parser", "--enable-auto-tool-choice", "--chat-template",
		"--default-chat-template-kwargs", "--reasoning-effort-map",
		"--language-model-only", "--enable-prompt-tokens-details", "--hf-overrides",
		"--max-model-len", "--watermark-config",
	} {
		if slices.Contains(args, flag) {
			t.Errorf("transcribe must not emit %s: %v", flag, args)
		}
	}
	// An explicit max_model_len is honoured.
	req.MaxModelLen = 1024
	if got := flagValue(buildVLLMArgs(req, testTranscribeModel, 8003), "--max-model-len"); got != "1024" {
		t.Fatalf("explicit --max-model-len: got %q", got)
	}
}

// The other tasks keep their prefill policy and --max-model-len.
func TestBuildVLLMArgs_OtherTasksKeepPrefillPolicy(t *testing.T) {
	for _, task := range []Task{TaskGenerate, TaskEmbed, TaskRerank} {
		req := LoadRequest{Task: task, Model: "m", Dtype: "auto", MaxModelLen: 32768, GPUMemoryUtilization: 0.08}
		args := buildVLLMArgs(req, "/models/m", 8000)
		if !slices.Contains(args, "--no-enable-chunked-prefill") || flagValue(args, "--max-num-batched-tokens") != "32768" || flagValue(args, "--max-model-len") != "32768" {
			t.Errorf("%s lost its prefill flags: %v", task, args)
		}
	}
}

func TestFleetTranscribeSlot(t *testing.T) {
	if got := Tasks(); !slices.Equal(got, []Task{TaskGenerate, TaskEmbed, TaskRerank, TaskTranscribe}) {
		t.Fatalf("Tasks() = %v", got)
	}
	dir := t.TempDir()
	state := filepath.Join(dir, "last-load.json")
	f := NewFleet(t.TempDir(), 18000, "", state)
	for i, task := range Tasks() {
		inst := f.Instance(task)
		if inst == nil {
			t.Fatalf("%s: no instance", task)
		}
		if want := fmt.Sprintf("http://127.0.0.1:%d", 18000+i); inst.Upstream() != want {
			t.Errorf("%s: upstream %s, want %s", task, inst.Upstream(), want)
		}
	}
	if got := f.Instance(TaskTranscribe).stateFile; got != filepath.Join(dir, "last-load-transcribe.json") {
		t.Fatalf("transcribe state file: %s", got)
	}

	var sum float64
	for _, task := range Tasks() {
		w, ok := loadWeight[task]
		if !ok {
			t.Errorf("%s has no load weight", task)
		}
		sum += w
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Fatalf("load weights sum to %v, want 1", sum)
	}

	// The status document lists the transcribe instance.
	st := f.Status()
	if s, ok := st.Models[TaskTranscribe]; !ok || s.Task != TaskTranscribe || s.State != StateIdle {
		t.Fatalf("models.transcribe: %+v (present %v)", s, ok)
	}
	raw, _ := json.Marshal(st)
	if !strings.Contains(string(raw), `"transcribe":{`) {
		t.Fatalf("status JSON lacks models.transcribe: %s", raw)
	}
}

// A transcribe load persisted on the volume is restored at boot, and a
// declarative Apply without it unloads it.
func TestFleetRestoresAndDropsTranscribe(t *testing.T) {
	fakeVLLM(t)
	dir := t.TempDir()
	state := filepath.Join(dir, "last-load.json")
	persisted, _ := json.Marshal(LoadRequest{Task: TaskTranscribe, Model: testTranscribeLocal})
	if err := os.WriteFile(filepath.Join(dir, "last-load-transcribe.json"), persisted, 0o600); err != nil {
		t.Fatal(err)
	}
	f := NewFleet(t.TempDir(), 18210, "", state)
	t.Cleanup(func() { _ = f.UnloadAll() })

	restored, err := f.RestoreFromDisk()
	if err != nil {
		t.Fatalf("restore: %v", err)
	}
	if restored[TaskTranscribe] != testTranscribeLocal || len(restored) != 1 {
		t.Fatalf("restored = %v", restored)
	}
	inst := f.Instance(TaskTranscribe)
	waitState(t, inst, StateLoading, 5*time.Second)
	if s := inst.Status(); s.Model != testTranscribeLocal || s.Request == nil || s.Request.GPUMemoryUtilization != 0.04 {
		t.Fatalf("restored load: %+v", s)
	}

	// Declarative: a set without the transcribe model unloads it.
	if err := f.Apply(map[Task]LoadRequest{TaskEmbed: {Task: TaskEmbed, Model: "e"}}, true); err != nil {
		t.Fatal(err)
	}
	waitState(t, inst, StateIdle, 20*time.Second)
}
