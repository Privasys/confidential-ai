"""Cohere Transcribe 2 nano on the CAI image, beside Confidential AI.

Fetches the model at its pinned commit, starts vLLM with batch invariance
off at a 0.04 GPU share, transcribes the 28 sample clips the model ships
(2 per language) one by one and then 8 at a time, compares each with the
model's own reference transcripts, and reports the engine's GPU memory.
argv: log directory."""

import concurrent.futures as cf
import difflib
import json
import os
import subprocess
import sys
import time

import requests
from huggingface_hub import snapshot_download

REPO = "CohereLabs/cohere-transcribe-2.0-nano-vllm"
REV = "afd6933fb4202af436a027b70aa3f8cab490769c"
PORT = 8200
logs = sys.argv[1]


def gpu_used_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return int(out.split()[0])


path = snapshot_download(REPO, revision=REV)
print("snapshot", path, flush=True)
before = gpu_used_mib()
print("GPU memory used before start (MiB):", before, flush=True)

env = dict(os.environ, VLLM_BATCH_INVARIANT="0", HF_HUB_OFFLINE="1")
server_log = open(os.path.join(logs, "server-transcribe.log"), "w")  # noqa: SIM115 (open for the server's lifetime)
server = subprocess.Popen(
    [
        "vllm",
        "serve",
        path,
        "--served-model-name",
        "nano",
        "--port",
        str(PORT),
        "--host",
        "127.0.0.1",
        "--gpu-memory-utilization",
        "0.04",
        "--max-num-seqs",
        "4",
        "--no-enable-log-requests",
    ],
    env=env,
    stdout=server_log,
    stderr=subprocess.STDOUT,
)
try:
    for _ in range(180):
        if server.poll() is not None:
            sys.exit(
                f"server exited with {server.returncode}; see server-transcribe.log"
            )
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(5)
    else:
        sys.exit("server not ready in 15 min")
    after = gpu_used_mib()
    print(
        "GPU memory used with the engine up (MiB):",
        after,
        "delta:",
        after - before,
        flush=True,
    )

    with open(os.path.join(path, "tests", "samples.json")) as f:
        samples = json.load(f)["samples"]

    def transcribe(s):
        with open(os.path.join(path, "tests", s["audio"]), "rb") as f:
            r = requests.post(
                f"http://127.0.0.1:{PORT}/v1/audio/transcriptions",
                files={"file": (os.path.basename(s["audio"]), f, "audio/wav")},
                data={
                    "model": "nano",
                    "language": s["language"],
                    "response_format": "json",
                },
                timeout=300,
            )
        r.raise_for_status()
        return r.json()

    def score(s, got):
        best = max(
            (
                difflib.SequenceMatcher(
                    None, got, s["outputs"][m]["transcript"]
                ).ratio(),
                m,
            )
            for m in ("verbatim", "clean")
        )
        return best

    total, low = 0.0, []
    t0 = time.time()
    for s in samples:
        out = transcribe(s)
        ratio, mode = score(s, out.get("text", ""))
        total += ratio
        print(
            f"{s['sample_id']} {s['language']} {s['duration_s']:.1f}s similarity {ratio:.3f} ({mode}) usage={out.get('usage')}",
            flush=True,
        )
        if ratio < 0.9:
            low.append(s["sample_id"])
    seq = time.time() - t0
    audio = sum(s["duration_s"] for s in samples)
    print(
        f"sequential: {len(samples)} clips, {audio:.0f} s of audio in {seq:.1f} s; mean similarity {total / len(samples):.3f}; below 0.9: {low}",
        flush=True,
    )

    t0 = time.time()
    with cf.ThreadPoolExecutor(8) as pool:
        outs = list(pool.map(transcribe, samples))
    par = time.time() - t0
    same = sum(1 for s, o in zip(samples, outs) if o.get("text") is not None)
    print(f"8 concurrent: {same}/{len(samples)} answered in {par:.1f} s", flush=True)
    print("GPU memory used at the end (MiB):", gpu_used_mib(), flush=True)
finally:
    server.terminate()
    try:
        server.wait(60)
    except subprocess.TimeoutExpired:
        server.kill()
