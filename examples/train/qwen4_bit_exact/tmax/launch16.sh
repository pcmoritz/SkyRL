#!/usr/bin/env bash
set -euo pipefail
umask 077
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
unset PYTHONOPTIMIZE TMAX_INITIAL_WEIGHTS TMAX_FINAL_BENCH
if [[ -z "${TMAX_ONLY_VALIDATE:-}" ]]; then
    test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1<2048{n++}END{print n}')" = 8
fi
test -r "$W/restore/crane"
test -x "$W/restore/jail"
test -s "$B/verifier.tar"
test -s "$B/verifier-tblite.tar"
test -s "$B/verifier-terminal.tar"
test -s "$R/train_tasks.json"
test -s "$HERE/tmax_live_fd.py"
test -s "$HERE/tmax_before_update.py"
grep -q "def _tmax_bounded_experts" "$P/kernels/qwen4_ops.py"
grep -q 'def _tmax_rank_rows(' "$P/kernels/qwen4_ops.py"
grep -q '_tmax_no_signal' skyrl/train/trainer.py
test -z "${TMAX_RESUME:-}" || test -e "$TMAX_RESUME/trainer_state.pt"
uv run --isolated --offline --no-project --python 3.12 - <<'PY'
import os
from urllib.parse import urlparse
import json
import storage16 as store
import storage_guard16 as guard

info = guard.stats()
for kind in guard.BUDGET:
    if not guard.medium(kind, info):
        raise RuntimeError(f"Insufficient storage for {kind}")
if not (os.getenv("TMAX_RESUME") or os.getenv("TMAX_FINAL_ONLY")):
    frozen = os.getenv("TMAX_FIRST_FROZEN") == "1"
    for name in ("recovery.json", "allow_update_fullwide01c", "gradient_fullwide01c.json"):
        if (store.R / name).exists():
            raise FileExistsError("Choose a fresh experiment or restore a verified checkpoint")
    uri = urlparse(store.S)
    listing = store.aws(
        "s3api", "list-objects-v2", "--bucket", uri.netloc, "--prefix", uri.path[1:] + "/",
        "--max-keys", 2, "--output", "json",
    )
    objects = json.loads(listing)
    if frozen:
        assert objects["KeyCount"] == 1 and objects["Contents"][0]["Key"].endswith("/BEST.json")
        assert store.read(store.best)["step"] == 0
        assert json.loads(store.aws("s3", "cp", store.S + "/BEST.json", "-", "--only-show-errors")) == store.read(store.best)
        progress = (store.R / "progress.jsonl").read_text().splitlines()
        assert not any(json.loads(line)["event"] == "optimizer" for line in progress)
    elif objects["KeyCount"] or store.best.exists() or (store.R / "progress.jsonl").exists():
        raise FileExistsError("The experiment or its S3 prefix is already in use")
PY
if [[ -z "${TMAX_RESUME:-}${TMAX_FINAL_ONLY:-}" ]]; then
    if [[ "${TMAX_FIRST_FROZEN:-0}" == 1 ]]; then
        test ! -e "$R/allow_update_fullwide01c"
        uv run --isolated --offline --no-project --python 3.12 "$HERE/verify_frozen.py"
    fi
    mkdir -p "$R/quarantine" "$R/verified" "$R/rejected" "$R/checkpoints10"
    echo wide01c > "$R/current_job"
    echo fullwide01c > "$R/gradient_tag"
fi
uv run --isolated --offline --no-project --python 3.12 "$HERE/storage_guard16.py" $$ >> "$R/storage16_monitor.log" 2>&1 &
if [[ -z "${TMAX_FINAL_ONLY:-}" ]]; then
    bash "$HERE/train16.sh"
    [[ -z "${TMAX_ONLY_VALIDATE:-}" ]] || exit 0
fi
test -s "$R/eval/tblite/00500/summary.json"
grep -q '"event": "training_complete"' "$R/progress.jsonl"
sleep 15
TMAX_FINAL_BENCH=$(uv run --isolated --frozen --project "$P" --extra dev --python 3.12 "$HERE/durable16.py" best)
export TMAX_FINAL_BENCH
[[ $TMAX_FINAL_BENCH =~ ^[0-9]+$ ]]
if [[ "$TMAX_FINAL_BENCH" != 0 ]]; then
    export TMAX_INITIAL_WEIGHTS=$(cat "$R/final_export.path")
    test -r "$TMAX_INITIAL_WEIGHTS/model.safetensors.index.json"
fi
echo "Starting final Terminal-Bench subset on selected step $TMAX_FINAL_BENCH"
bash "$HERE/train16.sh"
test -s "$R/eval/tb2/$(printf '%05d' "$TMAX_FINAL_BENCH")/summary.json"
date -u
