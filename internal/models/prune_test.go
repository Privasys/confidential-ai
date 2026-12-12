// Copyright (c) Privasys. All rights reserved.
// Licensed under the GNU Affero General Public License v3.0.

package models

import (
	"os"
	"path/filepath"
	"testing"
)

func TestPruneHubCacheKeepsOnlyTheRequestedModels(t *testing.T) {
	hub := filepath.Join(t.TempDir(), "hub")
	t.Setenv("HF_HUB_CACHE", hub)
	fakeHFRepo(t, hub, "Org/Old", "old-weights")
	fakeHFRepo(t, hub, "Org/New", "new-weights")
	fakeHFRepo(t, hub, "Org/Embed", "embed-weights")
	// A partial download of a kept model, and a directory that is not a repo.
	os.MkdirAll(filepath.Join(hub, ".locks", "models--Org--Old"), 0o755)

	// Every model's weights were verified once, leaving a marker each.
	for _, repo := range []string{"Org/Old", "Org/New", "Org/Embed"} {
		if _, err := fileDigest(filepath.Join(resolveModelDir(repo), "model.safetensors")); err != nil {
			t.Fatal(err)
		}
	}

	removed, err := PruneHubCache([]string{"new-served-name", "Org/New", "Org/Embed", "/abs/local/dir"})
	if err != nil {
		t.Fatal(err)
	}
	if len(removed) != 1 || removed[0] != "models--Org--Old" {
		t.Fatalf("removed %v, want only models--Org--Old", removed)
	}
	if resolveModelDir("Org/Old") != "" {
		t.Fatal("Org/Old weights still on disk")
	}
	for _, kept := range []string{"Org/New", "Org/Embed"} {
		if resolveModelDir(kept) == "" {
			t.Fatalf("%s weights were removed", kept)
		}
	}
	if _, err := os.Stat(filepath.Join(hub, ".locks")); err != nil {
		t.Fatal("non-repo directory was removed")
	}
	// The deleted blob's marker is gone, so a later download of it is hashed again.
	if _, err := os.Stat(filepath.Join(verifiedDir(), sha("old-weights"))); !os.IsNotExist(err) {
		t.Fatalf("marker of a deleted blob survived: %v", err)
	}
	for _, w := range []string{"new-weights", "embed-weights"} {
		if _, err := os.Stat(filepath.Join(verifiedDir(), sha(w))); err != nil {
			t.Fatalf("marker of a kept blob was removed: %v", err)
		}
	}
}

func TestPruneHubCacheWithoutACache(t *testing.T) {
	t.Setenv("HF_HUB_CACHE", filepath.Join(t.TempDir(), "absent"))
	removed, err := PruneHubCache([]string{"Org/New"})
	if err != nil || len(removed) != 0 {
		t.Fatalf("got %v, %v", removed, err)
	}
}
