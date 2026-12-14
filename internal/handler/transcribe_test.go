package handler

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/privasys/confidential-ai/internal/billing"
	"github.com/privasys/confidential-ai/internal/config"
	"github.com/privasys/confidential-ai/internal/models"
)

// transcribeID is the canonical id the fake transcribe instance serves.
const transcribeID = "CohereLabs/cohere-transcribe-2.0-nano-vllm"

// fakeInstance is a serving instance backed by a fake vLLM upstream.
type fakeInstance struct {
	ready    bool
	upstream string
}

func (f *fakeInstance) IsReady() bool { return f.ready }
func (f *fakeInstance) Status() models.Status {
	if f.ready {
		return models.Status{State: models.StateReady, Task: models.TaskTranscribe, Model: transcribeID}
	}
	return models.Status{State: models.StateIdle, Task: models.TaskTranscribe}
}
func (f *fakeInstance) Upstream() string    { return f.upstream }
func (f *fakeInstance) ModelName() string   { return transcribeID }
func (f *fakeInstance) ModelDigest() string { return "abc123" }

// buildTranscriptionForm builds a multipart body: an audio file part plus the
// given fields, in order.
func buildTranscriptionForm(t *testing.T, audio []byte, fields ...string) (body []byte, contentType string) {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	for i := 0; i+1 < len(fields); i += 2 {
		if err := mw.WriteField(fields[i], fields[i+1]); err != nil {
			t.Fatal(err)
		}
	}
	if audio != nil {
		fw, err := mw.CreateFormFile("file", "clip.wav")
		if err != nil {
			t.Fatal(err)
		}
		fw.Write(audio)
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes(), mw.FormDataContentType()
}

func transcriptionRequest(token string, body []byte, contentType string) *http.Request {
	req := httptest.NewRequest("POST", "/v1/audio/transcriptions", bytes.NewReader(body))
	req.Header.Set("Content-Type", contentType)
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	return req
}

// transcribeHandler wires a handler whose transcribe instance is inst.
func transcribeHandler(t *testing.T, inst *fakeInstance) (*http.ServeMux, *Handler, string) {
	t.Helper()
	h := New(&config.Config{VLLMVersion: "0.35.0rc1", GPUType: "H100", TeeType: "tdx"}, nil)
	h.taskInstance = func(task models.Task) servingInstance {
		if task != models.TaskTranscribe {
			t.Fatalf("unexpected task %s", task)
		}
		return inst
	}
	tok := authInference(t, h)
	mux := http.NewServeMux()
	h.RegisterRoutes(mux)
	return mux, h, tok
}

// Not loaded: 503 with the task's own message, as on the pooling routes,
// from a real fleet whose transcribe instance is idle.
func TestTranscriptionsNotReady(t *testing.T) {
	h := New(&config.Config{}, models.NewFleet(t.TempDir(), 18300, "", ""))
	tok := authInference(t, h)
	mux := http.NewServeMux()
	h.RegisterRoutes(mux)

	body, ct := buildTranscriptionForm(t, []byte("RIFF"), "model", transcribeID)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, transcriptionRequest(tok, body, ct))
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503, got %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "transcribe model is not loaded") {
		t.Fatalf("503 must name the transcribe model: %s", rec.Body.String())
	}

	// Authentication comes first, as on every inference route.
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, transcriptionRequest("", body, ct))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated: expected 401, got %d", rec.Code)
	}
}

func TestTranscriptionsUploadLimit(t *testing.T) {
	var calls atomic.Int32
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Write([]byte(`{"text":"x","usage":{"type":"duration","seconds":1}}`))
	}))
	defer vllm.Close()
	mux, _, tok := transcribeHandler(t, &fakeInstance{ready: true, upstream: vllm.URL})

	big, ct := buildTranscriptionForm(t, bytes.Repeat([]byte{0}, maxTranscriptionUpload), "model", transcribeID)
	for _, knownLength := range []bool{true, false} {
		req := transcriptionRequest(tok, big, ct)
		if !knownLength {
			req.ContentLength = -1 // chunked: only the read limit can catch it
		}
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, req)
		if rec.Code != http.StatusRequestEntityTooLarge {
			t.Fatalf("known length %v: expected 413, got %d: %s", knownLength, rec.Code, rec.Body.String())
		}
		var e struct {
			Error string `json:"error"`
		}
		if ct := rec.Header().Get("Content-Type"); ct != "application/json" || json.Unmarshal(rec.Body.Bytes(), &e) != nil || !strings.Contains(e.Error, "25 MiB") {
			t.Fatalf("known length %v: 413 must carry a JSON error body, got %q %s", knownLength, ct, rec.Body.String())
		}
	}

	// Just under the limit goes through.
	small, ct := buildTranscriptionForm(t, bytes.Repeat([]byte{0}, maxTranscriptionUpload-4096), "model", transcribeID)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, transcriptionRequest(tok, small, ct))
	if rec.Code != http.StatusOK {
		t.Fatalf("under the limit: expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if calls.Load() != 1 {
		t.Fatalf("upstream calls = %d, want 1 (oversized uploads must not reach vLLM)", calls.Load())
	}
}

func TestTranscriptionsRefusesBadForms(t *testing.T) {
	var calls atomic.Int32
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { calls.Add(1) }))
	defer vllm.Close()
	mux, _, tok := transcribeHandler(t, &fakeInstance{ready: true, upstream: vllm.URL})

	streamed, ct := buildTranscriptionForm(t, []byte("RIFF"), "model", transcribeID, "stream", "true")
	noFile, ct2 := buildTranscriptionForm(t, nil, "model", transcribeID)
	for name, req := range map[string]*http.Request{
		"stream":    transcriptionRequest(tok, streamed, ct),
		"no file":   transcriptionRequest(tok, noFile, ct2),
		"json body": transcriptionRequest(tok, []byte(`{"model":"x"}`), "application/json"),
	} {
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Errorf("%s: expected 400, got %d: %s", name, rec.Code, rec.Body.String())
		}
	}
	if calls.Load() != 0 {
		t.Fatalf("refused requests reached vLLM %d times", calls.Load())
	}
}

// The body reaches vLLM byte for byte (model field included, which vLLM
// checks against its served name), each response is metered in audio
// seconds under the transcribe model's slug for the authenticated caller,
// and the reproducibility block says batch_invariance false.
func TestTranscriptionsPassThroughAndMetering(t *testing.T) {
	// Fake management service: every caller is billable; usage lines are
	// collected.
	var mu sync.Mutex
	var lines []map[string]any
	mgmt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/billable-caller") {
			w.Write([]byte(`{"billable":true}`))
			return
		}
		var rep struct {
			Requests []map[string]any `json:"requests"`
		}
		json.NewDecoder(r.Body).Decode(&rep)
		mu.Lock()
		lines = append(lines, rep.Requests...)
		mu.Unlock()
		w.Write([]byte(`{"frozen":false}`))
	}))
	defer mgmt.Close()

	// Fake vLLM: checks the forwarded request, answers per response_format.
	var sentBody []byte
	var sentType string
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/audio/transcriptions" {
			http.Error(w, "wrong path "+r.URL.Path, http.StatusNotFound)
			return
		}
		got, _ := io.ReadAll(r.Body)
		if r.Header.Get("Content-Type") != sentType || !bytes.Equal(got, sentBody) {
			http.Error(w, "body or content type changed in transit", http.StatusTeapot)
			return
		}
		r.Body = io.NopCloser(bytes.NewReader(got))
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if m := r.FormValue("model"); m != "" && m != transcribeID {
			// vLLM's own check against --served-model-name.
			w.WriteHeader(http.StatusNotFound)
			w.Write([]byte(`{"error":{"message":"The model does not exist.","code":404}}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		switch r.FormValue("response_format") {
		case "verbose_json":
			w.Write([]byte(`{"text":"hello","language":"en","duration":3.2,"segments":[]}`))
		case "nousage":
			w.Write([]byte(`{"text":"hello"}`))
		default:
			w.Write([]byte(`{"text":"hello","usage":{"type":"duration","seconds":7}}`))
		}
	}))
	defer vllm.Close()

	mux, h, tok := transcribeHandler(t, &fakeInstance{ready: true, upstream: vllm.URL})
	rep := billing.New(billing.Config{AccountID: "acc", ReportURL: mgmt.URL + "/api/v1/enclave/ai-usage", ReportToken: "t", Model: "qwen4"})
	h.billing.Store(rep)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	rep.Start(ctx)

	call := func(repro bool, fields ...string) *httptest.ResponseRecorder {
		t.Helper()
		sentBody, sentType = buildTranscriptionForm(t, []byte("RIFF....WAVEfmt "), fields...)
		req := transcriptionRequest(tok, sentBody, sentType)
		if repro {
			req.Header.Set("X-Privasys-Reproducibility", "1")
		}
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, req)
		return rec
	}

	// json: passed through untouched without the opt-in header.
	rec := call(false, "model", transcribeID, "language", "en", "temperature", "0", "prompt", "names: Privasys")
	if rec.Code != http.StatusOK {
		t.Fatalf("json: %d %s", rec.Code, rec.Body.String())
	}
	if got := rec.Body.String(); got != `{"text":"hello","usage":{"type":"duration","seconds":7}}` {
		t.Fatalf("response changed without the reproducibility opt-in: %s", got)
	}
	// verbose_json carries no usage: metered on duration, rounded up.
	if rec := call(false, "model", transcribeID, "response_format", "verbose_json"); rec.Code != http.StatusOK {
		t.Fatalf("verbose_json: %d %s", rec.Code, rec.Body.String())
	}
	// Neither field: metered at the engine's cap, never skipped.
	if rec := call(false, "response_format", "nousage"); rec.Code != http.StatusOK {
		t.Fatalf("no usage: %d %s", rec.Code, rec.Body.String())
	}
	// A model the engine does not serve: vLLM's 404 reaches the caller, not metered.
	if rec := call(false, "model", "whisper-large"); rec.Code != http.StatusNotFound {
		t.Fatalf("unknown model: expected vLLM's 404, got %d %s", rec.Code, rec.Body.String())
	}

	// Reproducibility opt-in: batch_invariance false, task transcribe.
	rec = call(true, "model", transcribeID)
	var doc struct {
		Text            string `json:"text"`
		Reproducibility map[string]any
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &doc); err != nil || doc.Text != "hello" {
		t.Fatalf("repro response: %v %s", err, rec.Body.String())
	}
	if bi, ok := doc.Reproducibility["batch_invariance"].(bool); !ok || bi {
		t.Fatalf("batch_invariance must be present and false: %v", doc.Reproducibility)
	}
	if doc.Reproducibility["task"] != "transcribe" || doc.Reproducibility["model"] != transcribeID || doc.Reproducibility["model_digest"] != "abc123" {
		t.Fatalf("reproducibility block: %v", doc.Reproducibility)
	}

	// Four metered responses: 7 s, ceil(3.2) = 4 s, the 600 s cap, 7 s.
	want := []float64{7, 4, models.TranscribeMaxAudioSeconds, 7}
	deadline := time.Now().Add(10 * time.Second)
	for {
		mu.Lock()
		n := len(lines)
		mu.Unlock()
		if n >= len(want) || time.Now().After(deadline) {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(lines) != len(want) {
		t.Fatalf("metered %d lines, want %d: %v", len(lines), len(want), lines)
	}
	for i, l := range lines {
		if l["input_tokens"] != want[i] || l["output_tokens"] != float64(0) {
			t.Errorf("line %d: input %v output %v, want %v seconds", i, l["input_tokens"], l["output_tokens"], want[i])
		}
		if l["model"] != transcribeID {
			t.Errorf("line %d: model %v, want %s", i, l["model"], transcribeID)
		}
		if l["caller_sub"] != "test-user" {
			t.Errorf("line %d: caller %v, want test-user", i, l["caller_sub"])
		}
		if id, _ := l["request_id"].(string); !strings.HasPrefix(id, "trsc-") {
			t.Errorf("line %d: request id %q", i, id)
		}
	}
}

func TestTranscriptionSeconds(t *testing.T) {
	for body, want := range map[string]struct {
		seconds int64
		source  string
	}{
		`{"text":"a","usage":{"type":"duration","seconds":12}}`:                                                 {12, "usage.seconds"},
		`{"text":"a","usage":{"type":"duration","seconds":0}}`:                                                  {1, "usage.seconds"},
		`{"text":"a","duration":59.01}`:                                                                         {60, "duration"},
		`{"task":"transcribe","duration":2.5,"text":"a","segments":[],"usage":{"type":"duration","seconds":3}}`: {3, "usage.seconds"},
		`{"text":"a"}`: {0, ""},
		`not json`:     {0, ""},
		`{"usage":{}}`: {0, ""},
	} {
		s, src := transcriptionSeconds([]byte(body))
		if s != want.seconds || src != want.source {
			t.Errorf("%s: got (%d, %q), want (%d, %q)", body, s, src, want.seconds, want.source)
		}
	}
	for v, want := range map[string]bool{"true": true, "True": true, "1": true, "on": true, "false": false, "0": false, "": false} {
		if formTrue(v) != want {
			t.Errorf("formTrue(%q) != %v", v, want)
		}
	}
}

// ownerLoadHandler wires a handler on a real fleet with one IdP that mints
// both the app owner's token (load/unload) and plain caller tokens.
func ownerLoadHandler(t *testing.T, basePort int) (*http.ServeMux, *Handler, string) {
	t.Helper()
	// No vLLM may start, whatever this machine has installed.
	t.Setenv("PATH", t.TempDir())
	issuer, mint := jwksTestIDP(t)
	fleet := models.NewFleet(t.TempDir(), basePort, "", "")
	t.Cleanup(func() { _ = fleet.UnloadAll() })
	h := New(&config.Config{OIDCIssuer: issuer, OIDCAudience: "privasys-platform", AppID: testAppID}, fleet)
	h.oidcVerifier = NewOIDCVerifier(issuer, "")
	owner := mint(map[string]any{
		"iss":   issuer,
		"sub":   "owner-sub",
		"exp":   float64(time.Now().Add(time.Hour).Unix()),
		"roles": []string{h.loadRoles()[0]},
	})
	mux := http.NewServeMux()
	h.RegisterRoutes(mux)
	return mux, h, owner
}

func postLoad(t *testing.T, mux *http.ServeMux, owner, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest("POST", "/v1/models/load", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+owner)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)
	return rec
}

// transcribe_model is declarative like embedding_model/rerank_model: present
// puts the transcribe instance in the desired set (status models.transcribe,
// the served-models manifest), absent drops it. Slash-free ids so no load
// ever tries to fetch a Hugging Face snapshot; no vLLM binary is on PATH, so
// the loads fail fast, which is enough to observe the desired set.
func TestModelsLoadTranscribeModelIsDeclarative(t *testing.T) {
	mux, h, owner := ownerLoadHandler(t, 18310)

	rec := postLoad(t, mux, owner, `{"model":"chat-local","transcribe_model":"cohere-transcribe-2-nano"}`)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("load: %d %s", rec.Code, rec.Body.String())
	}
	var st models.FleetStatus
	if err := json.Unmarshal(rec.Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	if s := st.Models[models.TaskTranscribe]; s.Model != "cohere-transcribe-2-nano" {
		t.Fatalf("status models.transcribe: %+v", s)
	}
	if !strings.Contains(rec.Body.String(), `"transcribe":{`) {
		t.Fatalf("status JSON lacks models.transcribe: %s", rec.Body.String())
	}

	// The served-models manifest lists the transcribe model.
	srec := httptest.NewRecorder()
	mux.ServeHTTP(srec, httptest.NewRequest("GET", "/.well-known/served-models", nil))
	var manifest struct {
		Models []struct {
			Task, Model, State string
		} `json:"models"`
	}
	if err := json.Unmarshal(srec.Body.Bytes(), &manifest); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, m := range manifest.Models {
		if m.Task == "transcribe" && m.Model == "cohere-transcribe-2-nano" && m.State != "" {
			found = true
		}
	}
	if !found {
		t.Fatalf("served-models lacks the transcribe model: %s", srec.Body.String())
	}

	// Re-declared without transcribe_model: the instance leaves the set.
	if rec := postLoad(t, mux, owner, `{"model":"chat-local"}`); rec.Code != http.StatusAccepted {
		t.Fatalf("reload: %d %s", rec.Code, rec.Body.String())
	}
	deadline := time.Now().Add(30 * time.Second)
	for {
		s := h.fleet.Status().Models[models.TaskTranscribe]
		if s.Model == "" && s.State == models.StateIdle {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("transcribe instance still in the set: %+v", s)
		}
		time.Sleep(100 * time.Millisecond)
	}

	// The ad-hoc single-task path accepts the new task name too.
	if rec := postLoad(t, mux, owner, `{"task":"transcribe","model":"cohere-transcribe-2-nano"}`); rec.Code != http.StatusAccepted {
		t.Fatalf("task=transcribe: %d %s", rec.Code, rec.Body.String())
	}
	if rec := postLoad(t, mux, owner, `{"task":"speech","model":"x"}`); rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "transcribe") {
		t.Fatalf("unknown task: %d %s", rec.Code, rec.Body.String())
	}
}

// The container manifest declares the transcribe tool next to rerank, and
// transcribe_model in the configure schema, sourced like rerank_model.
func TestPrivasysManifestDeclaresTranscribe(t *testing.T) {
	raw, err := os.ReadFile("../../privasys.json")
	if err != nil {
		t.Fatal(err)
	}
	var m struct {
		Tools     []manifestTool `json:"tools"`
		Configure struct {
			InputSchema struct {
				Properties map[string]struct {
					Type      string `json:"type"`
					Default   any    `json:"default"`
					XPrivasys struct {
						Source struct {
							Tool   string `json:"tool"`
							Select string `json:"select"`
						} `json:"source"`
					} `json:"x-privasys"`
				} `json:"properties"`
			} `json:"inputSchema"`
		} `json:"configure"`
	}
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("privasys.json: %v", err)
	}
	var tool map[string]any
	for _, tl := range m.Tools {
		if tl.Name == "transcribe" {
			tool = tl.Raw
		}
	}
	checkTranscribeTool(t, tool)
	props := m.Configure.InputSchema.Properties
	tm, ok := props["transcribe_model"]
	if !ok || tm.Type != "string" {
		t.Fatalf("configure schema lacks transcribe_model: %+v", tm)
	}
	if rm := props["rerank_model"]; tm.XPrivasys.Source != rm.XPrivasys.Source || tm.XPrivasys.Source.Tool != "model_status" {
		t.Fatalf("transcribe_model must be sourced like rerank_model: %+v vs %+v", tm.XPrivasys.Source, rm.XPrivasys.Source)
	}
	for _, f := range []string{"revision", "embedding_revision", "rerank_revision", "transcribe_revision"} {
		if p, ok := props[f]; !ok || p.Type != "string" {
			t.Errorf("configure schema lacks %s", f)
		}
	}
	// The production memory split: 0.74 + 0.08 + 0.08 + 0.04 = 0.94.
	if d := props["gpu_memory_utilization"].Default; d != 0.74 {
		t.Errorf("gpu_memory_utilization default %v, want 0.74", d)
	}
	if d := props["max_num_seqs"].Default; d != float64(128) {
		t.Errorf("max_num_seqs default %v, want 128", d)
	}
}

// manifestTool keeps a tool's name and its whole JSON object.
type manifestTool struct {
	Name string
	Raw  map[string]any
}

func (m *manifestTool) UnmarshalJSON(b []byte) error {
	if err := json.Unmarshal(b, &m.Raw); err != nil {
		return err
	}
	m.Name, _ = m.Raw["name"].(string)
	return nil
}

// checkTranscribeTool pins the multipart tool shape the CLI reads: the
// content type in x-privasys, one binary property (the file part, audio),
// every other property a plain form field, and no stream (the route
// refuses it).
func checkTranscribeTool(t *testing.T, tool map[string]any) {
	t.Helper()
	if tool == nil {
		t.Fatal("privasys.json lacks the transcribe tool")
	}
	if tool["endpoint"] != "/v1/audio/transcriptions" {
		t.Fatalf("transcribe endpoint: %v", tool["endpoint"])
	}
	xp, _ := tool["x-privasys"].(map[string]any)
	if xp["content_type"] != "multipart/form-data" {
		t.Fatalf("x-privasys.content_type: %v", tool["x-privasys"])
	}
	schema, _ := tool["inputSchema"].(map[string]any)
	if schema["type"] != "object" {
		t.Fatalf("inputSchema.type: %v", schema["type"])
	}
	props, _ := schema["properties"].(map[string]any)
	wantTypes := map[string]string{
		"file": "string", "model": "string", "language": "string",
		"response_format": "string", "temperature": "number", "prompt": "string",
	}
	if len(props) != len(wantTypes) {
		t.Fatalf("transcribe properties %v, want exactly %v", props, wantTypes)
	}
	for name, typ := range wantTypes {
		p, ok := props[name].(map[string]any)
		if !ok || p["type"] != typ {
			t.Errorf("property %s: %v, want type %s", name, props[name], typ)
			continue
		}
		binary := p["format"] == "binary"
		if binary != (name == "file") {
			t.Errorf("property %s: only file is a binary (file part) property: %v", name, p)
		}
	}
	if f, _ := props["file"].(map[string]any); f["contentMediaType"] != "audio/*" {
		t.Errorf("file.contentMediaType: %v", f["contentMediaType"])
	}
	if _, listed := props["stream"]; listed {
		t.Error("stream must not be listed: the route refuses it")
	}
	req, _ := schema["required"].([]any)
	if len(req) != 2 || req[0] != "file" || req[1] != "model" {
		t.Errorf("required: %v, want [file model]", req)
	}
}
