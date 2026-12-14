// Copyright (c) Privasys. All rights reserved.
// Licensed under the GNU Affero General Public License v3.0.

package handler

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"mime"
	"mime/multipart"
	"net/http"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/privasys/confidential-ai/internal/models"
	"github.com/privasys/confidential-ai/internal/reproducibility"
)

// maxTranscriptionUpload caps the whole multipart request body of
// POST /v1/audio/transcriptions (the audio file plus its form fields):
// OpenAI's own limit for the route, and at most what the engine accepts
// (VLLM_MAX_AUDIO_CLIP_FILESIZE_MB, 25 by default).
const maxTranscriptionUpload = 25 << 20

// transcriptionReadWindow is how long a transcription upload may take to
// arrive. The server's ReadTimeout (30 s) is sized for JSON bodies; a
// 25 MiB upload needs longer on a slow link.
const transcriptionReadWindow = 2 * time.Minute

// servingInstance is what the single-instance routes read from a fleet
// member (*models.Manager implements it).
type servingInstance interface {
	IsReady() bool
	Status() models.Status
	Upstream() string
	ModelName() string
	ModelDigest() string
}

// instanceFor returns the serving instance of task, or nil in legacy mode.
func (h *Handler) instanceFor(task models.Task) servingInstance {
	if h.taskInstance != nil {
		return h.taskInstance(task)
	}
	if h.fleet == nil {
		return nil
	}
	return h.fleet.Instance(task)
}

// transcriptions proxies OpenAI-compatible POST /v1/audio/transcriptions to
// the fleet's transcribe instance. Same mandatory inference auth, billable
// caller check and freeze gate as every other inference route; usage debits
// the authenticated caller, metered under the transcribe model's own slug.
func (h *Handler) transcriptions(w http.ResponseWriter, r *http.Request) {
	r, ok := h.authorizeInference(w, r)
	if !ok {
		return
	}
	h.proxyTranscription(w, r)
}

// proxyTranscription forwards the caller's multipart body to the engine
// byte for byte: the file is never decoded or re-encoded, and the form's
// fields (model, language, response_format, temperature, prompt) reach vLLM
// as sent. The `model` field is handled as on the pooling routes: passed
// through, and vLLM refuses any name other than the served canonical id
// (`--served-model-name`); an absent model means the served one.
//
// The body is read whole (it is capped at maxTranscriptionUpload) because
// the form's parts can come in any order and the proxy must see `stream`
// before forwarding; the engine reads the whole upload before decoding it
// anyway.
//
// Metering is in audio seconds, the unit the engine reports
// (usage.seconds, the duration rounded up), recorded as input units under
// the transcribe model's slug. A streamed transcription carries no seconds
// (only token counts, and only when asked), so stream=true is refused here
// rather than served unmetered.
func (h *Handler) proxyTranscription(w http.ResponseWriter, r *http.Request) {
	const task = models.TaskTranscribe
	inst := h.instanceFor(task)
	if inst == nil {
		writeError(w, http.StatusNotImplemented, string(task)+" is not available (legacy mode)")
		return
	}
	if !inst.IsReady() {
		msg := string(task) + " model is not loaded"
		if s := inst.Status(); s.State == models.StateLoading {
			msg = string(task) + " model is loading: " + s.Message
		}
		writeError(w, http.StatusServiceUnavailable, msg+". Configure one via POST /v1/models/load.")
		return
	}
	// Balance gate: same pricing model as chat inference.
	if h.billingReporter().Frozen() {
		writeError(w, http.StatusPaymentRequired, "Account is out of credit. Add credit to continue.")
		return
	}
	h.requestsTotal.Add(1)

	contentType := r.Header.Get("Content-Type")
	mediaType, params, err := mime.ParseMediaType(contentType)
	if err != nil || mediaType != "multipart/form-data" || params["boundary"] == "" {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadRequest, "expected a multipart/form-data body with the audio in the file field")
		return
	}
	tooLarge := fmt.Sprintf("the upload is larger than %d MiB", maxTranscriptionUpload>>20)
	if r.ContentLength > maxTranscriptionUpload {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusRequestEntityTooLarge, tooLarge)
		return
	}
	// Best effort: a writer without deadline support keeps the server's.
	_ = http.NewResponseController(w).SetReadDeadline(time.Now().Add(transcriptionReadWindow))
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxTranscriptionUpload))
	if err != nil {
		h.requestsFailed.Add(1)
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeError(w, http.StatusRequestEntityTooLarge, tooLarge)
			return
		}
		writeError(w, http.StatusBadRequest, "failed to read request body")
		return
	}
	form, err := readTranscriptionForm(body, params["boundary"])
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadRequest, "malformed multipart body: "+err.Error())
		return
	}
	if !form.hasFile {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadRequest, "the file field (the audio to transcribe) is required")
		return
	}
	if form.stream {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadRequest, "stream=true is not supported: a streamed transcription reports no audio duration to meter; send the request without stream")
		return
	}

	upstream := inst.Upstream() + "/v1/audio/transcriptions"
	proxyReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, upstream, bytes.NewReader(body))
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadGateway, "failed to create upstream request")
		return
	}
	// The caller's own Content-Type: it carries the boundary the body uses.
	proxyReq.Header.Set("Content-Type", contentType)

	resp, err := h.client.Do(proxyReq)
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadGateway, fmt.Sprintf("vLLM upstream error: %v", err))
		return
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(io.LimitReader(resp.Body, 50<<20))
	if err != nil {
		h.requestsFailed.Add(1)
		writeError(w, http.StatusBadGateway, "failed to read upstream response")
		return
	}
	respType := resp.Header.Get("Content-Type")
	if respType == "" {
		respType = "application/json"
	}

	if resp.StatusCode != http.StatusOK {
		w.Header().Set("Content-Type", respType)
		w.WriteHeader(resp.StatusCode)
		w.Write(respBody)
		return
	}

	// Meter audio seconds under this instance's slug. Never skipped: a
	// successful response that reports no duration (not something vLLM
	// 962c5de108 returns) is metered at the engine's duration cap.
	if rep := h.billingReporter(); rep != nil {
		seconds, source := transcriptionSeconds(respBody)
		if source == "" {
			seconds = models.TranscribeMaxAudioSeconds
			log.Printf("[billing] transcription response reports no audio duration; metering the %d s engine cap", seconds)
		}
		rep.RecordFor("trsc-"+uuid.NewString(), callerInfoFromContext(r.Context()), inst.ModelName(), seconds, 0)
	}

	if wantsReproducibility(r) {
		var doc map[string]any
		if json.Unmarshal(respBody, &doc) == nil {
			doc["reproducibility"] = reproducibility.NewTranscriptionMetadata(
				inst.ModelName(),
				inst.ModelDigest(),
				h.cfg.VLLMVersion,
				h.cfg.CUDAVersion,
				h.cfg.GPUType,
				h.cfg.ImageDigest,
				h.cfg.TeeType,
			)
			if out, err := json.Marshal(doc); err == nil {
				respBody = out
				respType = "application/json"
			}
		}
	}

	w.Header().Set("Content-Type", respType)
	w.WriteHeader(http.StatusOK)
	w.Write(respBody)
}

// transcriptionForm is what the proxy reads from the caller's form. It
// changes nothing: the body is forwarded as it came.
type transcriptionForm struct {
	hasFile bool
	stream  bool
}

// readTranscriptionForm walks the multipart body for the file part and the
// stream field.
func readTranscriptionForm(body []byte, boundary string) (transcriptionForm, error) {
	var f transcriptionForm
	mr := multipart.NewReader(bytes.NewReader(body), boundary)
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			return f, nil
		}
		if err != nil {
			return f, err
		}
		switch part.FormName() {
		case "file":
			f.hasFile = true
		case "stream":
			v, err := io.ReadAll(io.LimitReader(part, 64))
			if err != nil {
				return f, err
			}
			f.stream = formTrue(string(v))
		}
		if _, err := io.Copy(io.Discard, part); err != nil {
			return f, err
		}
	}
}

// formTrue reports whether a form value is one the engine (pydantic) reads
// as boolean true.
func formTrue(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "true", "t", "yes", "y", "on":
		return true
	}
	return false
}

// transcriptionSeconds returns the billable audio seconds of a transcription
// response and the field they came from: usage.seconds (json, text, srt, vtt
// and diarized_json responses; vLLM already rounds it up) or, failing that,
// duration (verbose_json, which carries no usage block), rounded up. A
// successful transcription is never metered below one second, so a
// zero-length clip still records a line. source is "" when the body has
// neither field.
func transcriptionSeconds(body []byte) (seconds int64, source string) {
	var doc struct {
		Usage *struct {
			Seconds *float64 `json:"seconds"`
		} `json:"usage"`
		Duration *float64 `json:"duration"`
	}
	if json.Unmarshal(body, &doc) != nil {
		return 0, ""
	}
	if doc.Usage != nil && doc.Usage.Seconds != nil && *doc.Usage.Seconds >= 0 {
		return ceilSeconds(*doc.Usage.Seconds), "usage.seconds"
	}
	if doc.Duration != nil && *doc.Duration >= 0 {
		return ceilSeconds(*doc.Duration), "duration"
	}
	return 0, ""
}

func ceilSeconds(s float64) int64 {
	if s > math.MaxInt32 {
		return math.MaxInt32
	}
	n := int64(math.Ceil(s))
	if n < 1 {
		n = 1
	}
	return n
}
