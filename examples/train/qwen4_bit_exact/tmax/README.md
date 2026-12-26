# Tmax on Qwen4-35B-A3B

This is the source used by the `wide-01` full fine-tune on one 8 × B200 node.
It builds on [SkyRL PR #2933](https://github.com/skyrl-project/SkyRL/pull/2933)
at `ae981530cfdf7d4e5e22e95fc2fd0136b856671c`. The parent example's
[uv project](../pyproject.toml) pins the [vLLM 0.36.0rc0 fork](https://github.com/xinyuangui2/vllm/tree/0a15d569a9480d74657c3902e3522b367e32a6de).
[stable_qsa.py](stable_qsa.py) validates that revision and the original QSA source,
then patches the isolated install for both inference and training.

## Training and checks

- [train16.sh](train16.sh) contains the exact training overrides apart from the run label.
  The eight GPUs alternate between eight single-GPU vLLM engines and Megatron with
  expert parallelism 8. Each batch has 8 tasks × 32 attempts. The context limit is
  67,584 tokens, with up to 65,536 tokens beyond the initial prompt.
- [rollouts_wide.py](rollouts_wide.py) balances draws across original and newly verified
  tasks. It handles command deadlines, truncated responses and invalid grades.
  The 600-second episode deadline includes model generation and commands.
- [wide_train.py](wide_train.py) compares FP32 logprobs bit for bit on all generated
  action tokens, including groups filtered out of the loss. A mismatch stops the run.
  Batches with zero advantage are resampled without an optimizer update.
  The loss is [capped DPPO](../tmax_dppo.py) with learning rate 1e-6 and no LoRA.
- Full checkpoints are staged on cluster storage at steps 1 and 4, then every
  8 steps and at the final step. [storage16.py](storage16.py) retains the last two
  verified recovery snapshots in S3. Weight exports use local disk.
  [durable16.py](durable16.py) selects the best mean score on 95 TB-Lite tasks
  at step 0 and every 25 steps. At step 500 the selected policy runs on 78
  Terminal-Bench 2 tasks.

## Prepared worker

This snapshot contains the training and evaluation code. It assumes a Linux
worker with CUDA 13, uv, Python 3.12, the AWS CLI, bsdtar, user namespaces,
and the prepared assets below. Supply storage access through the workspace.
Keep these assets and the training outputs outside Git.

Set `TMAX_EXPERIMENT` to a new short name. [env.sh](env.sh) derives the paths.

| Location | Required inputs |
| --- | --- |
| `/mnt/cluster_storage/models/Qwen4-35B-A3B` | Original base weights and tokenizer |
| `/mnt/cluster_storage/tmax/data` | Held-out task trees under `tblite` and `tb2` |
| `$RUN_DIR` = `/mnt/cluster_storage/tmax/$TMAX_EXPERIMENT/wide-01` | `train_tasks.json` keyed by task with index and tokenized prompt, `ids.json` mapping indices to keys, `original.json`, `tblite.json`, `tb2.json`, `verified/` records and `images/` manifests with `sha256/` blobs |
| `$W` = `/mnt/local_storage/$TMAX_EXPERIMENT` | CUDA toolkit under `cuda-13/` and benchmark `bench10/` cache with metadata, layers and verifier archives |
| `$W/restore` | `crane`, Linux sandbox helper built from [jail.c](jail.c), original unpacked images, `data/tasks/`, guest SDK and preflight records under `work/`, and the Tmax Open-Instruct environment sources under `upstream/training/open-instruct/` |
| `$ANYSCALE_ARTIFACT_STORAGE/$TMAX_EXPERIMENT/wide-01` | Dedicated S3 prefix for recovery, best and final weights |

## Running

From the repository root on a prepared worker, use the same experiment name in both shells.
The launcher checks storage before starting. The first command validates configuration and imports.
The second starts local Ray and training.

```bash
export TMAX_EXPERIMENT=tmax-example-01
T=examples/train/qwen4_bit_exact/tmax
TMAX_ONLY_VALIDATE=1 uv run --isolated --no-project --python 3.12 bash "$T/launch16.sh" > /tmp/tmax-validate.log 2>&1
uv run --isolated --no-project --python 3.12 bash "$T/launch16.sh" > /tmp/tmax-train.log 2>&1
```

Before the first optimizer step, the worker checks gradients on all eight ranks
and finite differences on a sample of the LM-head inputs and weights. It waits
up to 720 seconds for review after writing `gradient_fullwide01c.json`.
Run this read-only check in the second shell and inspect the report.

```bash
export TMAX_EXPERIMENT=tmax-example-01
T=examples/train/qwen4_bit_exact/tmax
source "$T/env.sh"
uv run --isolated --no-project --python 3.12 "$T/review_step1.py" > /tmp/tmax-review.log 2>&1
cat /tmp/tmax-review.log
```

Only after a successful review, approve that run with
`printf '%s\n' fullwide01c > "$RUN_DIR/allow_update_fullwide01c"`.
The launcher enables the Megatron hook with `TMAX_GRADIENT_CHECK=1`.

For recovery, [continue16.py](continue16.py) reconciles local and remote state
and archives work after the last committed step. Run it only with the trainer
stopped and after sourcing `env.sh`. It takes a unique `restore10_YYYYMMDD_HHMMSS`
archive name and prints the verified checkpoint path for `TMAX_RESUME`.
Both disks must retain their safety reserves during a restore. The launcher
checks the staged copy against the cloud inventory before counting its space
toward the next checkpoint. Each save checks actual free space again.

## Snapshot scope

The workspace paths, run label and host-specific launch checks were generalized.
The live job used `TMAX_FIRST_FROZEN=1` to replay the original first batch before
any optimizer update. This requires the prior episodes, `history/wide01b` evidence,
step-zero evaluation and base selection marker. Fresh runs sample step 1.
The checkout excludes credentials, model files, images, prompts, logs, replay
data and one-off recovery scripts from earlier runs.

For the CPU checks from the repository root, run the following without a Ray cluster.

```bash
for check in verify_rollouts verify_length verify_pool verify_storage verify_retries verify_diagnostic_failure; do
    uv run --isolated --no-project --python 3.12 "examples/train/qwen4_bit_exact/tmax/$check.py" > "/tmp/$check.log" 2>&1 || exit 1
done
```

## Private task sessions with public web access

The optional `public-v1` profile gives each training episode a persistent PID and
network namespace with its own loopback interface. [session.h](session.h) runs
commands in the existing chroot with dropped capabilities. Each training
sandbox can use local HTTP, Unix sockets and gRPC across commands. The two
benchmark splits retain their original one-command environment.

[public_web.py](public_web.py) handles HTTP GET and HEAD on port 80 and HTTPS
CONNECT on port 443. Clients must honor the proxy environment. The guest has
no default route, host directory mounts or access to the host resolver. The
proxy resolves public names over HTTPS and connects to the validated numeric
IPv4 address. It rejects private, loopback, link-local, metadata and reserved
destinations. TLS tunnels can exchange data with public sites. Keep private
inputs and credentials out of task images and prompts.

To prepare a worker, first run [sandbox_audit.py](sandbox_audit.py) with the
Tmax data root, the run directory and a new JSON output path. The audit reads
instructions, setup scripts, task metadata and graders. It flags tasks needing
unavailable process information, a Linux user switch, or host services.
The rootless guest only maps one user and group. A grader that switches to a
different user can fail after the solver has produced correct output. Use the
run's quarantine directory to hold those tasks before sampling. Keep
pre-existing exclusions.

Prepare a dedicated `TMAX_TRAIN_BUNDLE` directory on the worker. Compile
`jail.c` alongside `session.h` to `session-jail` and provide trusted tar files
with these paths where required by the audit.

| Archive | Guest paths |
| --- | --- |
| jq.tar | `opt/offline/jq-linux64` from jq 1.6 |
| asr.tar | `usr/local/bin/whisper-cli` from whisper.cpp v1.7.6 and `opt/offline/ggml-tiny.en.bin` |
| pandas.tar | CPython 3.10 Linux wheels under `opt/offline/wheels/` for pandas 2.2.3, NumPy 1.26.4, python-dateutil, six, pytz and tzdata |

Run [prepare_sandbox.py](prepare_sandbox.py) with the audit JSON path and
bundle directory to inventory and pin the files in `policy.json`. Export the
absolute bundle path and `TMAX_TRAIN_SANDBOX=public-v1` before launching.
[sandbox_smoke.py](sandbox_smoke.py) includes the prepared-image probes. Use
a sufficiently high open-file limit for 192 concurrent sessions.

Keep `wide_train.py`, the rollout code and the sandbox modules in the same
directory. Ray can search the driver's directory before `PYTHONPATH`. The
trainer checks the worker's imports and environment before creating the model.
Run the launcher with `TMAX_ONLY_VALIDATE=ray` to exercise the same check in
a local Ray worker without starting training. The launch script sets
`RAY_ADDRESS=local`. Unset `TMAX_ONLY_VALIDATE` before the training run.

For paired retries, set `TMAX_RETRY_PLAN` to a JSON file with `after` set to the
resume step and `groups` containing objects with `task` and original `step`.
Each batch selects up to two eligible groups. Each receives 32 freshly seeded
training attempts and 32 diagnostic attempts using the original seeds on
current weights. Diagnostics go into `diagnostics/` and never enter the loss.
The training batch stays at 8 × 32. The sampler recovers retry progress from
`progress.jsonl`. Each retry result counts `valid_diagnostics` and
`invalid_diagnostics` separately. Divide `diagnostic_passes` by
`valid_diagnostics` for the diagnostic pass rate. If that count is zero,
report the rate as unavailable.

A failed grader setup produces a missing grade. On a training attempt, the
sampler masks the entire group and holds the task for review. On a diagnostic
attempt, the sampler records the invalid result and continues training.
Diagnostic exceptions produce a `diagnostic_error` event without guest output.
Cancellation and training exceptions propagate to the driver.
