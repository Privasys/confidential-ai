package handler

import (
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/privasys/confidential-ai/internal/models"
)

const testPin = "96ea0a8503cae69ab63ba4710bce595e50d2998e"

func TestModelsLoadRefusesBadPins(t *testing.T) {
	mux, _, owner := ownerLoadHandler(t, 18320)
	for body, want := range map[string]string{
		`{"model":"m","revision":"main"}`:                                           "revision must be a full commit id",
		`{"model":"m","embedding_revision":"` + strings.ToUpper(testPin) + `"}`:     "embedding_revision must be a full commit id",
		`{"model":"m","transcribe_revision":"` + testPin + `"}`:                     "transcribe_revision is set without its model",
		`{"task":"embed","model":"e","rerank_revision":"` + testPin + `"}`:          "pinned with revision",
		`{"model":"m","rerank_model":"r","rerank_revision":"` + testPin[:20] + `"}`: "rerank_revision must be a full commit id",
	} {
		rec := postLoad(t, mux, owner, body)
		if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), want) {
			t.Errorf("%s: got %d %s, want 400 %q", body, rec.Code, rec.Body.String(), want)
		}
	}
}

// Each pin reaches its own instance: here both models are local ids, so the
// pinned loads fail with the pin named, which shows where each revision went.
func TestModelsLoadPinsReachTheirInstances(t *testing.T) {
	mux, h, owner := ownerLoadHandler(t, 18330)
	rec := postLoad(t, mux, owner, `{"model":"chat-local","revision":"`+testPin+`","transcribe_model":"asr-local","transcribe_revision":"`+testPin+`"}`)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("load: %d %s", rec.Code, rec.Body.String())
	}
	deadline := time.Now().Add(30 * time.Second)
	for {
		st := h.fleet.Status().Models
		g, tr := st[models.TaskGenerate], st[models.TaskTranscribe]
		if g.State == models.StateFailed && tr.State == models.StateFailed {
			for _, s := range []models.Status{g, tr} {
				if !strings.Contains(s.Error, "pinned revision") || !strings.Contains(s.Error, testPin) {
					t.Errorf("%s: failure must name the pin: %q", s.Task, s.Error)
				}
			}
			if st[models.TaskEmbed].Model != "" {
				t.Errorf("embed was not requested: %+v", st[models.TaskEmbed])
			}
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("pinned loads never settled: generate %+v, transcribe %+v", g, tr)
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// With every sidecar and no chat utilisation, the chat model gets 0.74
// (0.74 + 0.08 + 0.08 + 0.04 = 0.94); a set over the whole GPU is refused.
func TestModelsLoadSizesTheChatModelToTheBudget(t *testing.T) {
	mux, h, owner := ownerLoadHandler(t, 18340)
	// A vLLM that never becomes ready, so the chat load stays in flight and
	// its effective request is visible in the status.
	bin := t.TempDir()
	if err := os.WriteFile(filepath.Join(bin, "vllm"), []byte("#!/bin/sh\nsleep 600\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin)

	rec := postLoad(t, mux, owner, `{"model":"chat-local","embedding_model":"e","rerank_model":"r","transcribe_model":"t"}`)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("load: %d %s", rec.Code, rec.Body.String())
	}
	deadline := time.Now().Add(10 * time.Second)
	for {
		s := h.fleet.Status().Models[models.TaskGenerate]
		if s.Request != nil {
			if s.Request.GPUMemoryUtilization != 0.74 {
				t.Fatalf("chat utilisation beside three sidecars: %v, want 0.74", s.Request.GPUMemoryUtilization)
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("chat load never started: %+v", s)
		}
		time.Sleep(20 * time.Millisecond)
	}

	rec = postLoad(t, mux, owner, `{"model":"chat-local","gpu_memory_utilization":0.82,"embedding_model":"e","rerank_model":"r","transcribe_model":"t"}`)
	if rec.Code != http.StatusConflict || !strings.Contains(rec.Body.String(), "over budget") {
		t.Fatalf("0.82 + 0.20 must be refused: %d %s", rec.Code, rec.Body.String())
	}
}
