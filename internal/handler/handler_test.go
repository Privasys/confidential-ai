package handler

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/privasys/confidential-ai/internal/config"
)

// authInference wires a test OIDC verifier onto h and returns a valid end-user
// token to present as X-App-Auth. Inference authentication is mandatory, so
// every inference test must authenticate its caller. Safe to call after
// RegisterRoutes (route handlers read h.oidcVerifier live).
func authInference(t *testing.T, h *Handler) string {
	t.Helper()
	issuer, mint := jwksTestIDP(t)
	h.oidcVerifier = NewOIDCVerifier(issuer, "")
	h.cfg.AppID = testAppID
	return mint(map[string]any{"iss": issuer, "sub": "test-user", "exp": float64(time.Now().Add(time.Hour).Unix())})
}

func TestHealthEndpoint(t *testing.T) {
	h := New(&config.Config{
		ModelName:    "test-model",
		Quantization: "awq",
		GPUType:      "H100-80GB",
		TeeType:      "tdx",
		VLLMVersion:  "0.19.1",
		CUDAVersion:  "12.6",
	}, nil)
	h.ready.Store(1)

	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	req := httptest.NewRequest("GET", "/health", nil)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	if rec.Code != 200 {
		t.Fatalf("expected 200, got %d", rec.Code)
	}

	var resp map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if resp["status"] != "ok" {
		t.Fatalf("expected status ok, got %v", resp["status"])
	}
	if resp["model"] != "test-model" {
		t.Fatalf("expected model test-model, got %v", resp["model"])
	}
	if resp["tee"] != "tdx" {
		t.Fatalf("expected tee tdx, got %v", resp["tee"])
	}
}

func TestChatCompletionsInjectsReproducibility(t *testing.T) {
	// Mock vLLM backend
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(http.StatusOK)
			return
		}
		// Verify seed was injected
		var req map[string]any
		json.NewDecoder(r.Body).Decode(&req)
		if req["seed"] == nil {
			t.Error("seed was not injected into upstream request")
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{
			"id":      "chatcmpl-test",
			"object":  "chat.completion",
			"choices": []map[string]any{{"message": map[string]string{"content": "hello"}}},
		})
	}))
	defer vllm.Close()

	h := New(&config.Config{
		VLLMUpstream: vllm.URL,
		ModelName:    "gpt-oss-120b",
		Quantization: "awq",
		GPUType:      "H100-80GB",
		TeeType:      "tdx",
		VLLMVersion:  "0.19.1",
		CUDAVersion:  "12.6",
		ImageDigest:  "sha256:abc123",
	}, nil)
	h.ready.Store(1)

	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	body := `{"messages":[{"role":"user","content":"hi"}],"temperature":0.7}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Privasys-Reproducibility", "1")
	req.Header.Set("X-App-Auth", authInference(t, h))
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	if rec.Code != 200 {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var resp map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}

	repro, ok := resp["reproducibility"].(map[string]any)
	if !ok {
		t.Fatal("missing reproducibility metadata in response")
	}

	checks := map[string]any{
		"model":        "gpt-oss-120b",
		"quantization": "awq",
		"gpu":          "H100-80GB",
		"tee_type":     "tdx",
		"vllm_version": "0.19.1",
		"cuda_version": "12.6",
		"image_digest": "sha256:abc123",
	}
	for k, want := range checks {
		if got := repro[k]; got != want {
			t.Errorf("reproducibility[%q] = %v, want %v", k, got, want)
		}
	}

	// Unseeded requests get a random default seed (echoed for replay),
	// which must be present and within numpy's valid range [0, 2^32).
	if seed, ok := repro["seed"].(float64); !ok || seed < 0 || seed >= (1<<32) {
		t.Errorf("expected a random default seed in [0, 2^32), got %v", repro["seed"])
	}

	// batch_invariance is reported honestly: stock vLLM kernels are NOT
	// batch-invariant (the contract is serialized replay determinism, not
	// bitwise equality under concurrent batching).
	if bi, ok := repro["batch_invariance"].(bool); !ok || bi {
		t.Errorf("expected batch_invariance false, got %v", repro["batch_invariance"])
	}

	// The KV-cache scope must be disclosed; without the strict header the
	// request runs in the caller-partitioned session mode.
	if km := repro["kv_cache_mode"]; km != "session" {
		t.Errorf("expected kv_cache_mode \"session\", got %v", km)
	}

	// tensor_parallel_size should be 1
	if tp, ok := repro["tensor_parallel_size"].(float64); !ok || tp != 1 {
		t.Errorf("expected tensor_parallel_size 1, got %v", repro["tensor_parallel_size"])
	}
}

func TestMetricsEndpoint(t *testing.T) {
	h := New(&config.Config{}, nil)
	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	req := httptest.NewRequest("GET", "/metrics", nil)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	if rec.Code != 200 {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if !strings.Contains(rec.Body.String(), "confidential_ai_requests_total") {
		t.Fatal("metrics response missing expected metric")
	}
}

func TestCompletionsEndpoint(t *testing.T) {
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{
			"id":      "cmpl-test",
			"object":  "text_completion",
			"choices": []map[string]any{{"text": "world"}},
		})
	}))
	defer vllm.Close()

	h := New(&config.Config{
		VLLMUpstream: vllm.URL,
		ModelName:    "gpt-oss-120b",
		Quantization: "awq",
		GPUType:      "H100-80GB",
		TeeType:      "tdx",
	}, nil)
	h.ready.Store(1)

	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	body := `{"prompt":"hello","temperature":0.5,"seed":42}`
	req := httptest.NewRequest("POST", "/v1/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Privasys-Reproducibility", "1")
	req.Header.Set("X-App-Auth", authInference(t, h))
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	if rec.Code != 200 {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var resp map[string]any
	json.Unmarshal(rec.Body.Bytes(), &resp)
	repro := resp["reproducibility"].(map[string]any)

	// Should preserve the user-provided seed=42
	if seed := repro["seed"].(float64); seed != 42 {
		t.Errorf("expected seed 42, got %v", seed)
	}
	if temp := repro["temperature"].(float64); temp != 0.5 {
		t.Errorf("expected temperature 0.5, got %v", temp)
	}
}

func TestVLLMUpstreamError(t *testing.T) {
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		w.Write([]byte(`{"error":"model not loaded"}`))
	}))
	defer vllm.Close()

	h := New(&config.Config{
		VLLMUpstream: vllm.URL,
		ModelName:    "test-model",
	}, nil)
	h.ready.Store(1)

	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	body := `{"messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-App-Auth", authInference(t, h))
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	// Should pass through the 500 from vLLM
	if rec.Code != 500 {
		t.Fatalf("expected 500, got %d", rec.Code)
	}
}

func TestStreamingChatCompletions(t *testing.T) {
	// Mock vLLM streaming backend (SSE)
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(http.StatusOK)
			return
		}
		var req map[string]any
		json.NewDecoder(r.Body).Decode(&req)
		if req["seed"] == nil {
			t.Error("seed was not injected into streaming request")
		}
		if req["stream"] != true {
			t.Error("stream field should be true")
		}

		flusher, ok := w.(http.Flusher)
		if !ok {
			t.Fatal("test server does not support flushing")
		}

		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)

		// Simulate vLLM SSE: two content chunks + [DONE]
		chunks := []string{
			`{"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"delta":{"content":"Hel"},"index":0}]}`,
			`{"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"delta":{"content":"lo"},"index":0}]}`,
		}
		for _, c := range chunks {
			fmt.Fprintf(w, "data: %s\n\n", c)
			flusher.Flush()
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer vllm.Close()

	h := New(&config.Config{
		VLLMUpstream: vllm.URL,
		ModelName:    "test-model",
		Quantization: "none",
		GPUType:      "H100-80GB",
		TeeType:      "tdx",
		VLLMVersion:  "0.19.1",
		CUDAVersion:  "13.0",
	}, nil)
	h.ready.Store(1)

	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	body := `{"messages":[{"role":"user","content":"hi"}],"temperature":0.7,"stream":true}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Privasys-Reproducibility", "1")
	req.Header.Set("X-App-Auth", authInference(t, h))
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	if rec.Code != 200 {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}

	if ct := rec.Header().Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("expected text/event-stream, got %s", ct)
	}

	// Parse SSE events
	scanner := bufio.NewScanner(rec.Body)
	var dataLines []string
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "data: ") {
			dataLines = append(dataLines, strings.TrimPrefix(line, "data: "))
		}
	}

	// Should have: chunk1, chunk2, reproducibility, [DONE]
	if len(dataLines) < 4 {
		t.Fatalf("expected at least 4 data lines, got %d: %v", len(dataLines), dataLines)
	}

	// Second-to-last should be reproducibility metadata
	reproLine := dataLines[len(dataLines)-2]
	var reproEvent map[string]any
	if err := json.Unmarshal([]byte(reproLine), &reproEvent); err != nil {
		t.Fatalf("failed to parse reproducibility event: %v (line: %s)", err, reproLine)
	}

	repro, ok := reproEvent["reproducibility"].(map[string]any)
	if !ok {
		t.Fatal("missing reproducibility key in metadata event")
	}

	if repro["model"] != "test-model" {
		t.Errorf("expected model test-model, got %v", repro["model"])
	}
	if repro["tee_type"] != "tdx" {
		t.Errorf("expected tee_type tdx, got %v", repro["tee_type"])
	}
	if seed, ok := repro["seed"].(float64); !ok || seed < 0 || seed >= (1<<32) {
		t.Errorf("expected a random default seed in [0, 2^32), got %v", repro["seed"])
	}

	// Last should be [DONE]
	lastLine := dataLines[len(dataLines)-1]
	if lastLine != "[DONE]" {
		t.Errorf("expected last data line to be [DONE], got %s", lastLine)
	}
}

func TestStreamingErrorPassthrough(t *testing.T) {
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		w.Write([]byte(`{"error":"model not loaded"}`))
	}))
	defer vllm.Close()

	h := New(&config.Config{
		VLLMUpstream: vllm.URL,
		ModelName:    "test-model",
	}, nil)
	h.ready.Store(1)

	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	body := `{"messages":[{"role":"user","content":"hi"}],"stream":true}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-App-Auth", authInference(t, h))
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	if rec.Code != 500 {
		t.Fatalf("expected 500, got %d", rec.Code)
	}
}

// The static break-glass is gone: a bearer that is not a verified platform
// token carrying this app's owner/admin role does not open model load/unload,
// whatever its value.
func TestModelsLoadRejectsStaticToken(t *testing.T) {
	h := New(&config.Config{}, nil)
	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	for _, authz := range []string{"", "Basic abc", "Bearer nope", "Bearer s3cret"} {
		req := httptest.NewRequest("POST", "/v1/models/load",
			strings.NewReader(`{"model":"gemma4"}`))
		if authz != "" {
			req.Header.Set("Authorization", authz)
		}
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, req)
		if rec.Code == http.StatusNotImplemented {
			t.Fatalf("authz %q reached the handler; no static token should open this endpoint", authz)
		}
	}
}

// This replaces TestModelsLoadOpenWhenNoLoadToken, which asserted the
// endpoint was SERVED when nothing was configured -- a test that encoded the
// 2026-09-17 finding as intended behaviour. With no verifier there is no way
// to establish who owns the app, so the endpoint must refuse rather than open.
func TestModelsLoadClosedWhenNoVerifier(t *testing.T) {
	h := New(&config.Config{}, nil)
	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	req := httptest.NewRequest("POST", "/v1/models/load",
		strings.NewReader(`{"model":"gemma4"}`))
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	if rec.Code == http.StatusNotImplemented {
		t.Fatal("model load was served with no verifier configured; it must fail closed")
	}
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 (cannot check ownership), got %d: %s", rec.Code, rec.Body.String())
	}
}

// A streamed request with client tools and no reproducibility header (any
// stock OpenAI agent: Zed, an SDK tool loop) was once sent down a raw
// pass-through that never metered it and never salted its prefix cache.
// It must be metered and salted like every other request, and still reach
// the client as the stock stream: no usage chunk it did not ask for, no
// reproducibility frame.
func TestStreamedClientToolsAreMeteredAndSalted(t *testing.T) {
	var (
		mu       sync.Mutex
		upstream []byte
		reports  []string
	)
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		upstream = b
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, `data: {"id":"chatcmpl-t","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"local_bash","arguments":"{}"}}]}}]}`+"\n\n")
		fmt.Fprint(w, `data: {"id":"chatcmpl-t","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}`+"\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer vllm.Close()
	ledger := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/billable-caller") {
			fmt.Fprint(w, `{"billable":true}`)
			return
		}
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		reports = append(reports, string(b))
		mu.Unlock()
		fmt.Fprint(w, `{}`)
	}))
	defer ledger.Close()

	h, _, ownerToken := newConfigureHandlerUpstream(t, vllm.URL)
	h.ready.Store(1)
	mux := http.NewServeMux()
	h.RegisterRoutes(mux)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, configureRequest(ownerToken,
		`{"billing_account_id":"acct-1","usage_report_url":"`+ledger.URL+`/ai-usage","usage_report_token":"tok"}`))
	if rec.Code != http.StatusOK {
		t.Fatalf("configure: %d %s", rec.Code, rec.Body.String())
	}

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(
		`{"model":"m","stream":true,"messages":[{"role":"user","content":"ls"}],`+
			`"tools":[{"type":"function","function":{"name":"local_bash","parameters":{"type":"object"}}}]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+ownerToken())
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d body %s", rec.Code, rec.Body.String())
	}

	got := rec.Body.String()
	if !strings.Contains(got, `"tool_calls"`) || !strings.Contains(got, "data: [DONE]") {
		t.Fatalf("tool-call stream not forwarded:\n%s", got)
	}
	if strings.Contains(got, `"usage"`) || strings.Contains(got, "reproducibility") {
		t.Fatalf("client must see the stock stream (no usage chunk, no repro frame):\n%s", got)
	}
	mu.Lock()
	sent := string(upstream)
	mu.Unlock()
	if !strings.Contains(sent, `"cache_salt"`) {
		t.Fatalf("upstream request carries no cache_salt: %s", sent)
	}

	deadline := time.Now().Add(6 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		joined := strings.Join(reports, "\n")
		mu.Unlock()
		if strings.Contains(joined, `"input_tokens":7`) && strings.Contains(joined, `"output_tokens":3`) {
			return
		}
		time.Sleep(100 * time.Millisecond)
	}
	t.Fatalf("usage 7/3 was never reported; reports: %v", reports)
}

func TestChatCompletionsOmitsReproducibilityWithoutHeader(t *testing.T) {
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{
			"id":      "chatcmpl-test",
			"object":  "chat.completion",
			"choices": []map[string]any{{"message": map[string]any{"role": "assistant", "content": "hi"}}},
		})
	}))
	defer vllm.Close()

	h := New(&config.Config{VLLMUpstream: vllm.URL, ModelName: "m", TeeType: "tdx"}, nil)
	h.ready.Store(1)
	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	req := httptest.NewRequest("POST", "/v1/chat/completions",
		strings.NewReader(`{"messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-App-Auth", authInference(t, h))
	// no X-Privasys-Reproducibility header => OpenAI-shape pass-through
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	if rec.Code != 200 {
		t.Fatalf("status %d body %s", rec.Code, rec.Body.String())
	}
	var resp map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if _, ok := resp["reproducibility"]; ok {
		t.Fatalf("reproducibility must be absent without opt-in header, got: %v", resp)
	}
}

func TestStreamingChatCompletionsOmitsReproducibilityWithoutHeader(t *testing.T) {
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		flusher := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fmt.Fprint(w, "data: {\"id\":\"x\",\"choices\":[{\"delta\":{\"content\":\"hi\"},\"index\":0}]}\n\n")
		flusher.Flush()
		fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer vllm.Close()

	h := New(&config.Config{VLLMUpstream: vllm.URL, ModelName: "m", TeeType: "tdx"}, nil)
	h.ready.Store(1)
	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	req := httptest.NewRequest("POST", "/v1/chat/completions",
		strings.NewReader(`{"messages":[{"role":"user","content":"hi"}],"stream":true}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-App-Auth", authInference(t, h))
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	body := rec.Body.String()
	if strings.Contains(body, "reproducibility") {
		t.Fatalf("reproducibility frame must be absent without opt-in header:\n%s", body)
	}
	if !strings.Contains(body, "data: [DONE]") {
		t.Fatalf("missing [DONE] terminator:\n%s", body)
	}
}

// A caller that supplies CLIENT-side tools gets the reproducibility frame
// only when it opts in with X-Privasys-Reproducibility; without the header
// the stream stays stock, since generic OpenAI clients reject the frame.
// Found live 2026-08-27: the attested harness (client-side tools + opt-in)
// silently lost its repro block.
func TestChatCompletionsClientToolsReproOptIn(t *testing.T) {
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(http.StatusOK)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Write([]byte(`data: {"id":"x","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}` + "\n\n"))
		w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer vllm.Close()

	h := New(&config.Config{
		ModelName:    "m",
		VLLMUpstream: vllm.URL,
		TeeType:      "tdx",
	}, nil)
	h.ready.Store(1)
	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	body := `{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}],` +
		`"tools":[{"type":"function","function":{"name":"local_bash","parameters":{"type":"object"}}}]}`

	run := func(optIn bool) string {
		req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-App-Auth", authInference(t, h))
		if optIn {
			req.Header.Set("X-Privasys-Reproducibility", "1")
		}
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, req)
		if rec.Code != 200 {
			t.Fatalf("optIn=%v: status %d body %s", optIn, rec.Code, rec.Body.String())
		}
		return rec.Body.String()
	}

	if got := run(true); !strings.Contains(got, `"reproducibility"`) {
		t.Errorf("opt-in + client tools must carry the repro frame, got: %s", got)
	}
	if got := run(false); strings.Contains(got, `"reproducibility"`) {
		t.Errorf("no opt-in must stay the stock stream, got: %s", got)
	}
}
