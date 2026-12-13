"""Takes the two VLLM_BATCH_INVARIANT branches out of the installed QSA files
(argv: ops/qsa.py, ops/qsa_indexer.py) for the no-fix control run."""

import sys

for path, marker in zip(
    sys.argv[1:3], ("# The tables key the split count", "# The kernels' atomics decide")
):
    s = open(path).read()
    old = "    if envs.VLLM_BATCH_INVARIANT:\n        " + marker
    assert old in s, path
    open(path, "w").write(s.replace(old, "    if False:\n        " + marker, 1))
    print("fix removed from", path)
