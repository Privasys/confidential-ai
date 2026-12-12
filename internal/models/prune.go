// Copyright (c) Privasys. All rights reserved.
// Licensed under the GNU Affero General Public License v3.0.

package models

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// hubRepoDir is the hub cache directory of a Hugging Face repository id,
// or "" for a loader id that is not one (a local path or a bare name).
func hubRepoDir(repoID string) string {
	if !strings.Contains(repoID, "/") || filepath.IsAbs(repoID) {
		return ""
	}
	return "models--" + strings.ReplaceAll(repoID, "/", "--")
}

// PruneHubCache removes from the Hugging Face hub cache every model
// repository whose id is not in keep, so a volume that cannot hold two
// large models can swap one for the other. It also removes the
// verified-blob markers of the blobs it deleted: a marker lets a blob skip
// its hash check, so one left behind would vouch for a later download it
// never saw. Returns the repository directories it removed.
func PruneHubCache(keep []string) ([]string, error) {
	hub := hfHubDir()
	keepDirs := map[string]bool{}
	for _, id := range keep {
		if d := hubRepoDir(id); d != "" {
			keepDirs[d] = true
		}
	}
	entries, err := os.ReadDir(hub)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var removed []string
	for _, e := range entries {
		name := e.Name()
		if !e.IsDir() || !strings.HasPrefix(name, "models--") || keepDirs[name] {
			continue
		}
		if err := os.RemoveAll(filepath.Join(hub, name)); err != nil {
			return removed, fmt.Errorf("removing %s: %w", name, err)
		}
		removed = append(removed, name)
	}
	if len(removed) > 0 {
		if err := pruneVerifiedMarkers(hub); err != nil {
			return removed, err
		}
	}
	return removed, nil
}

// pruneVerifiedMarkers removes every verified-blob marker whose blob no
// longer exists in any repository left in the hub cache.
func pruneVerifiedMarkers(hub string) error {
	markers, err := os.ReadDir(verifiedDir())
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	present := map[string]bool{}
	blobDirs, _ := filepath.Glob(filepath.Join(hub, "models--*", "blobs"))
	for _, d := range blobDirs {
		blobs, err := os.ReadDir(d)
		if err != nil {
			return err
		}
		for _, b := range blobs {
			present[b.Name()] = true
		}
	}
	for _, m := range markers {
		if !present[m.Name()] {
			if err := os.Remove(filepath.Join(verifiedDir(), m.Name())); err != nil && !os.IsNotExist(err) {
				return err
			}
		}
	}
	return nil
}
