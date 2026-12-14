package models

import (
	"slices"
	"strings"
	"testing"
)

// flagValue returns the argument following flag, or "" if absent.
func flagValue(args []string, flag string) string {
	for i, a := range args {
		if a == flag && i+1 < len(args) {
			return args[i+1]
		}
	}
	return ""
}

func TestBuildVLLMArgs_SingleBlockPrefillDefault(t *testing.T) {
	req := LoadRequest{Model: "qwen36-35b-a3b-fp8", Dtype: "auto", MaxModelLen: 8192, GPUMemoryUtilization: 0.90}
	args := buildVLLMArgs(req, "/models/qwen36-35b-a3b-fp8", 8000)

	if !slices.Contains(args, "--no-enable-chunked-prefill") {
		t.Fatalf("default policy must disable chunked prefill: %v", args)
	}
	if got := flagValue(args, "--max-num-batched-tokens"); got != "16384" {
		t.Fatalf("MNBT floor: got %s, want 16384", got)
	}
}

func TestBuildVLLMArgs_SingleBlockClampsMNBTToModelLen(t *testing.T) {
	// vLLM rejects MNBT < max_model_len when chunked prefill is off;
	// the builder must clamp up even if the caller passed less.
	req := LoadRequest{Model: "m", Dtype: "auto", MaxModelLen: 200000, GPUMemoryUtilization: 0.93, MaxNumBatchedTokens: 32768}
	args := buildVLLMArgs(req, "/models/m", 8000)

	if got := flagValue(args, "--max-num-batched-tokens"); got != "200000" {
		t.Fatalf("MNBT must clamp to max_model_len in single-block mode: got %s", got)
	}
}

func TestBuildVLLMArgs_ChunkedPrefill(t *testing.T) {
	req := LoadRequest{Model: "m", Dtype: "auto", MaxModelLen: 262144, GPUMemoryUtilization: 0.92, EnableChunkedPrefill: true}
	args := buildVLLMArgs(req, "/models/m", 8000)

	if !slices.Contains(args, "--enable-chunked-prefill") {
		t.Fatalf("expected --enable-chunked-prefill: %v", args)
	}
	if slices.Contains(args, "--no-enable-chunked-prefill") {
		t.Fatalf("both prefill flags present: %v", args)
	}
	// Bounded default decoupled from max_model_len.
	if got := flagValue(args, "--max-num-batched-tokens"); got != "32768" {
		t.Fatalf("chunked MNBT default: got %s, want 32768", got)
	}

	req.MaxNumBatchedTokens = 16384
	args = buildVLLMArgs(req, "/models/m", 8000)
	if got := flagValue(args, "--max-num-batched-tokens"); got != "16384" {
		t.Fatalf("explicit MNBT must win under chunked prefill: got %s", got)
	}
}

func TestBuildVLLMArgs_MemoryTuningFlags(t *testing.T) {
	req := LoadRequest{
		Model: "m", Dtype: "auto", MaxModelLen: 262144, GPUMemoryUtilization: 0.92,
		EnableChunkedPrefill:    true,
		MaxNumSeqs:              64,
		KVCacheDtype:            "fp8",
		MambaSSMCacheDtype:      "bfloat16",
		MaxCudagraphCaptureSize: 64,
	}
	args := buildVLLMArgs(req, "/models/m", 8000)

	for flag, want := range map[string]string{
		"--max-num-seqs":               "64",
		"--kv-cache-dtype":             "fp8",
		"--mamba-ssm-cache-dtype":      "bfloat16",
		"--max-cudagraph-capture-size": "64",
	} {
		if got := flagValue(args, flag); got != want {
			t.Errorf("%s: got %q, want %q", flag, got, want)
		}
	}
}

func TestBuildVLLMArgs_CudagraphMode(t *testing.T) {
	req := LoadRequest{
		Model: "m", Dtype: "auto", MaxModelLen: 8192, GPUMemoryUtilization: 0.90,
		CudagraphMode: "PIECEWISE",
	}
	args := buildVLLMArgs(req, "/models/m", 8000)

	if got := flagValue(args, "--compilation-config"); got != `{"cudagraph_mode": "PIECEWISE"}` {
		t.Errorf("--compilation-config: got %q", got)
	}
}

func TestBuildVLLMArgs_LoadThreads(t *testing.T) {
	base := LoadRequest{Model: "m", Dtype: "auto", MaxModelLen: 8192, GPUMemoryUtilization: 0.90}

	if got := flagValue(buildVLLMArgs(base, "/models/m", 8000), "--model-loader-extra-config"); got != `{"enable_multithread_load": true, "num_threads": 8}` {
		t.Errorf("default: got %q, want 8 threads", got)
	}
	base.LoadThreads = 16
	if got := flagValue(buildVLLMArgs(base, "/models/m", 8000), "--model-loader-extra-config"); got != `{"enable_multithread_load": true, "num_threads": 16}` {
		t.Errorf("explicit: got %q, want 16 threads", got)
	}
	base.LoadThreads = -1
	if args := buildVLLMArgs(base, "/models/m", 8000); slices.Contains(args, "--model-loader-extra-config") {
		t.Errorf("negative must keep the single-threaded reader: %v", args)
	}
}

func TestBuildVLLMArgs_OmitsTuningFlagsByDefault(t *testing.T) {
	req := LoadRequest{Model: "m", Dtype: "auto", MaxModelLen: 8192, GPUMemoryUtilization: 0.90}
	args := buildVLLMArgs(req, "/models/m", 8000)

	for _, flag := range []string{"--kv-cache-dtype", "--mamba-ssm-cache-dtype", "--max-cudagraph-capture-size", "--max-num-seqs", "--compilation-config"} {
		if slices.Contains(args, flag) {
			t.Errorf("unset field must not emit %s: %v", flag, args)
		}
	}
}

func TestBuildVLLMArgs_EmbedTask(t *testing.T) {
	req := LoadRequest{Task: TaskEmbed, Model: "qwen3-embedding-06b", Dtype: "auto", MaxModelLen: 32768, GPUMemoryUtilization: 0.05, MaxNumSeqs: 4}
	args := buildVLLMArgs(req, "/models/qwen3-embedding-06b", 8001)

	if got := flagValue(args, "--runner"); got != "pooling" {
		t.Fatalf("--runner: got %q, want pooling: %v", got, args)
	}
	if got := flagValue(args, "--convert"); got != "embed" {
		t.Fatalf("--convert: got %q, want embed: %v", got, args)
	}
	if got := flagValue(args, "--port"); got != "8001" {
		t.Fatalf("--port: got %q, want 8001", got)
	}
	if got := flagValue(args, "--host"); got != "127.0.0.1" {
		t.Fatalf("--host: got %q, want 127.0.0.1 (vLLM must not listen on the bridge address)", got)
	}
	for _, flag := range []string{"--task", "--reasoning-parser", "--tool-call-parser", "--chat-template", "--default-chat-template-kwargs", "--hf-overrides"} {
		if slices.Contains(args, flag) {
			t.Errorf("embed task must not emit %s: %v", flag, args)
		}
	}
}

func TestBuildVLLMArgs_RerankTask(t *testing.T) {
	overrides := `{"architectures": ["Qwen3ForSequenceClassification"], "classifier_from_token": ["no", "yes"], "is_original_qwen3_reranker": true}`
	req := LoadRequest{Task: TaskRerank, Model: "qwen3-reranker-06b", Dtype: "auto", MaxModelLen: 32768, GPUMemoryUtilization: 0.05, MaxNumSeqs: 4, HFOverrides: overrides}
	args := buildVLLMArgs(req, "/models/qwen3-reranker-06b", 8002)

	if got := flagValue(args, "--runner"); got != "pooling" {
		t.Fatalf("--runner: got %q, want pooling: %v", got, args)
	}
	if got := flagValue(args, "--convert"); got != "classify" {
		t.Fatalf("--convert: got %q, want classify: %v", got, args)
	}
	if got := flagValue(args, "--hf-overrides"); got != overrides {
		t.Fatalf("--hf-overrides must pass through verbatim: got %q", got)
	}
}

func TestBuildVLLMArgs_GenerateHasNoTaskFlag(t *testing.T) {
	req := LoadRequest{Model: "qwen36-35b-a3b-fp8", Dtype: "auto", MaxModelLen: 8192, GPUMemoryUtilization: 0.90}
	args := buildVLLMArgs(req, "/models/qwen36-35b-a3b-fp8", 8000)
	for _, flag := range []string{"--task", "--runner", "--convert"} {
		if slices.Contains(args, flag) {
			t.Fatalf("generate task must not emit %s (vLLM default runner): %v", flag, args)
		}
	}
}

func TestNormalizeTask(t *testing.T) {
	for in, want := range map[Task]Task{"": TaskGenerate, TaskGenerate: TaskGenerate, TaskEmbed: TaskEmbed, TaskRerank: TaskRerank, TaskTranscribe: TaskTranscribe} {
		got, err := NormalizeTask(in)
		if err != nil || got != want {
			t.Errorf("NormalizeTask(%q) = %q, %v; want %q", in, got, err, want)
		}
	}
	if _, err := NormalizeTask("classify"); err == nil {
		t.Error("unknown task must be rejected")
	} else if !strings.Contains(err.Error(), "transcribe") {
		t.Errorf("the error must list every task: %v", err)
	}
}

func TestBuildVLLMArgs_ServedNameBasename(t *testing.T) {
	req := LoadRequest{Model: "/models/qwen36-35b-a3b-fp8", Dtype: "auto", MaxModelLen: 8192, GPUMemoryUtilization: 0.90}
	args := buildVLLMArgs(req, "/models/qwen36-35b-a3b-fp8", 8000)

	if got := flagValue(args, "--served-model-name"); got != "qwen36-35b-a3b-fp8" {
		t.Fatalf("served name must strip path: got %q", got)
	}
}

func TestStderrTailSuffix(t *testing.T) {
	m := NewManager(TaskGenerate, "/models", 8000, "", "")

	if got := m.stderrTailSuffix(); got != "" {
		t.Fatalf("empty ring must yield empty suffix, got %q", got)
	}

	m.stderrTail = []string{
		"(EngineCore pid=1093)   File \"engine.py\", line 12",
		"(EngineCore pid=1093)     raise ValueError(",
		"(EngineCore pid=1093) ValueError: To serve at least one request with the model's max seq len (32768), 3.5 GiB KV cache is needed",
		"(APIServer pid=976) RuntimeError: Engine core initialization failed. See root cause above.",
		"",
	}
	got := m.stderrTailSuffix()
	if got == "" || !strings.Contains(got, "Engine core initialization failed") {
		t.Fatalf("expected the most recent error line, got %q", got)
	}

	// No error-looking lines: fall back to the last non-noise line.
	m.stderrTail = []string{"INFO: loading weights", "INFO: waiting for engine"}
	if got := m.stderrTailSuffix(); got != ": INFO: waiting for engine" {
		t.Fatalf("fallback should be last non-noise line, got %q", got)
	}
}

// Text-only serving is the default: the generate task must pass
// --language-model-only (vLLM >= 0.27 zeroes every modality limit and skips
// the vision encoder-cache profiling that memcg-killed the EngineCore on
// m4, 2026-08-24). Opting back in via enable_multimodal removes it; non-
// generate tasks never carry it.
func TestBuildVLLMArgs_LanguageModelOnly(t *testing.T) {
	req := LoadRequest{Task: TaskGenerate, Model: "m", Dtype: "auto", MaxModelLen: 4096, GPUMemoryUtilization: 0.9}
	if args := buildVLLMArgs(req, "/models/m", 8000); !slices.Contains(args, "--language-model-only") {
		t.Fatalf("generate must default to --language-model-only: %v", args)
	}
	req.EnableMultimodal = true
	if args := buildVLLMArgs(req, "/models/m", 8000); slices.Contains(args, "--language-model-only") {
		t.Fatalf("enable_multimodal must drop the flag: %v", args)
	}
	embed := LoadRequest{Task: TaskEmbed, Model: "e", Dtype: "auto", MaxModelLen: 4096, GPUMemoryUtilization: 0.05}
	if args := buildVLLMArgs(req, "/models/m", 8000); !slices.Contains(args, "--enable-prompt-tokens-details") {
		t.Errorf("generate must enable prompt tokens details (cached_tokens disclosure): %v", args)
	}
	if args := buildVLLMArgs(embed, "/models/e", 8001); slices.Contains(args, "--enable-prompt-tokens-details") {
		t.Errorf("embed must not carry --enable-prompt-tokens-details: %v", args)
	}
	if args := buildVLLMArgs(embed, "/models/e", 8001); slices.Contains(args, "--language-model-only") {
		t.Fatalf("non-generate tasks must not carry the flag: %v", args)
	}
}

func TestBuildVLLMArgs_KVOffloadingNeedsPrefixCaching(t *testing.T) {
	base := LoadRequest{Model: "m", Dtype: "auto", MaxModelLen: 8192, GPUMemoryUtilization: 0.9, KVOffloadingSizeGB: 48}

	off := buildVLLMArgs(base, "/models/m", 8000)
	if slices.Contains(off, "--kv-offloading-size") {
		t.Fatalf("a CPU tier without prefix caching must not be requested: %v", off)
	}

	on := base
	on.EnablePrefixCaching = true
	if got := flagValue(buildVLLMArgs(on, "/models/m", 8000), "--kv-offloading-size"); got != "48" {
		t.Fatalf("--kv-offloading-size: got %q, want 48", got)
	}

	on.KVOffloadingSizeGB = 0
	if slices.Contains(buildVLLMArgs(on, "/models/m", 8000), "--kv-offloading-size") {
		t.Fatal("0 GiB must leave offloading off")
	}
}
