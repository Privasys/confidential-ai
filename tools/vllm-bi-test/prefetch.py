"""Fetches the Qwen4 weights for the batch-invariance suite before the GPU is
free: the revision production serves, weights and configs only (no pickles,
no code: the image's vendored tokenizer is registered instead). Writes the
snapshot path for the suite, which loads it offline.

argv: repo revision path-file
"""

import sys

from huggingface_hub import snapshot_download

repo, rev, out = sys.argv[1:4]
path = snapshot_download(
    repo,
    revision=rev,
    allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"],
)
with open(out, "w") as f:
    f.write(path)
print("snapshot", path)
