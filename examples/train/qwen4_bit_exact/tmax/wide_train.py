"""Synchronous Tmax with the Qwen4 bit-exact Megatron trainer and the same patched vLLM."""

import json
import math
import os
import sys
import time
from pathlib import Path

import ray
import torch
import examples.train.qwen4_bit_exact.logprobs  # noqa: F401
from examples.train.qwen4_bit_exact.config import apply_bit_exact_cfg
from examples.train.qwen4_bit_exact.tmax_dppo import register_dppo_capped
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.dataset.dataset import PromptDataset
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils import initialize_ray, validate_cfg


def event(kind, **info):
    line = json.dumps(dict(event=kind, utc=time.time(), **info), allow_nan=False)
    with open(
        Path(os.environ["RUN_DIR"])
        / ("terminal-progress.jsonl" if os.environ.get("TMAX_FINAL_BENCH") else "progress.jsonl"),
        "a",
    ) as f:
        f.write(line + "\n")
    print("TMAX", line, flush=True)


class TrainingTasks(PromptDataset):
    def __init__(self):
        self.rows = list(json.loads(Path(os.environ["TASK_FILE"]).read_text()).items())

    def __getitem__(self, i):
        task, row = self.rows[i]
        return [], "tmax", dict(task=task, **row), task

    def __len__(self):
        return len(self.rows)


class ExactTrainer(RayPPOTrainer):
    def postprocess_generator_output(self, generator_output, uids, **kwargs):
        # SkyRL filters out groups with identical rewards. Test their generated tokens too.
        self.raw_masks = generator_output["loss_masks"]
        result, ids = super().postprocess_generator_output(generator_output, uids, **kwargs)
        self.expected = sum(map(sum, self.raw_masks))
        event("batch", step=self.global_step, generated=self.expected, unmasked=sum(map(sum, result["loss_masks"])))
        return result, ids

    def fwd_logprobs_values_reward(self, training_input):
        self.checked = None
        kept = training_input["loss_mask"]
        raw = torch.zeros_like(kept)
        for i, m in enumerate(self.raw_masks):
            raw[i, -len(m) :] = torch.as_tensor(m, dtype=kept.dtype)
        if not torch.all(raw >= kept) or int(raw.sum()) != self.expected or not self.expected:
            raise RuntimeError("Mismatch between generated and collated action tokens")
        training_input["loss_mask"] = raw
        out = super().fwd_logprobs_values_reward(training_input)
        a = out["rollout_logprobs"][raw.bool()].float().contiguous()
        b = out["action_log_probs"][raw.bool()].float().contiguous()
        n = int(self.all_metrics["policy/rollout_train_logprobs_num_tokens"])
        bad = int(self.all_metrics["policy/rollout_train_logprobs_bit_mismatches"])
        diff = int((a.view(torch.int32) != b.view(torch.int32)).sum())
        event(
            "parity",
            step=self.global_step,
            tokens=n,
            mismatches=bad,
            independent=diff,
            max_abs=float((a - b).abs().max()),
        )
        if self.global_step == 1 or bad or diff:
            evidence = Path(os.environ["RUN_DIR"]) / f"scores_{self.global_step:05}"
            evidence.mkdir(exist_ok=True)
            counts = [sum(m) for m in self.raw_masks]
            (evidence / "counts.json").write_text(json.dumps(counts))
            a.detach().cpu().numpy().astype("<f4", copy=False).tofile(evidence / "vllm.f32")
            b.detach().cpu().numpy().astype("<f4", copy=False).tofile(evidence / "megatron.f32")
        if self.global_step == 1 and os.environ.get("TMAX_FIRST_FROZEN") == "1":
            origin = evidence.parent / "history/wide01b" / evidence.name
            for key in ("counts.json", "vllm.f32", "megatron.f32"):
                if (origin / key).read_bytes() != (evidence / key).read_bytes():
                    raise RuntimeError("Replay scores differ from the original pre-update batch")
            event("replay_matched", step=1, tokens=n)
        if bad or diff or n != self.expected or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise RuntimeError("FP32 mismatch, aborting before optimizer update")
        if not kept.any():
            self._tmax_no_signal = True
            root = Path(os.environ["RUN_DIR"])
            target = root / "history" / f"uniform_{self.global_step:05d}_{time.time_ns()}"
            target.parent.mkdir(parents=True, exist_ok=True)
            (root / "episodes" / f"{self.global_step:05d}").rename(target)
            event("zero_advantage_batch", step=self.global_step, checked=n, archive=target.name)
            out["loss_mask"] = kept
            return out
        out["loss_mask"] = kept
        self.checked = self.global_step
        return out

    def train_critic_and_policy(self, data):
        if self.checked != self.global_step:
            raise RuntimeError("Missing bitwise check on this step")
        self.checked = None
        # All rows were scored. Under token_mean DPPO, groups with an all-zero
        # loss mask have no gradient or denominator contribution.
        if (
            self.cfg.trainer.algorithm.loss_reduction == "token_mean"
            and not self.cfg.trainer.algorithm.advantage_batch_normalize
            and not self.has_critic
            and len(data.metadata["policy_mini_batch_boundaries"]) == 1
        ):
            groups = data.metadata["policy_prompt_boundaries"]
            active = [data[i:j] for i, j in groups if data["loss_mask"][i:j].any()]
            if active and len(active) < len(groups):
                reduced = data.cat(active)
                ends, num = [], 0
                for group in active:
                    ends.append((num, num + group.batch_size))
                    num += group.batch_size
                if num % 8 or int(reduced["loss_mask"].sum()) != int(data["loss_mask"].sum()):
                    raise RuntimeError("DPPO loss tokens changed while dropping fully masked groups")
                reduced.metadata = dict(
                    data.metadata, policy_mini_batch_boundaries=[(0, num)], policy_prompt_boundaries=ends
                )
                event("backward", step=self.global_step, attempts=num, tokens=int(reduced["loss_mask"].sum()))
                data = reduced
        status = super().train_critic_and_policy(data)
        numeric = {
            k: float(v)
            for k, v in status.items()
            if isinstance(v, (int, float)) and any(z in k for z in ("loss", "grad_norm", "lr", "mismatch"))
        }
        event("optimizer", step=self.global_step, metrics=numeric)
        if any(not math.isfinite(v) for v in numeric.values()):
            raise RuntimeError("Invalid post-update metric")
        if self.global_step in (1, 4, self.total_training_steps):
            self._training_control.should_save = True
        if self.global_step % 25 == 0 or self.global_step == self.total_training_steps:
            # Avoid overlapping a native checkpoint with the export on coincident steps.
            if self.global_step % self.cfg.trainer.ckpt_interval == 0 or self.global_step == self.total_training_steps:
                self._export_after_checkpoint = True
            else:
                self._export_once()
        return status

    def _export_once(self):
        from durable16 import prepare_export

        self.cfg.trainer.export_path = str(prepare_export(self.global_step))
        event("saving_hf", step=self.global_step, stage=self.cfg.trainer.export_path)
        self.save_models()
        event("export", step=self.global_step)

    async def eval(self, vllm_metrics_scraper=None):
        from bench_eval16 import evaluate

        return await evaluate(self.generator, self.global_step, "tblite")

    def load_checkpoints(self):
        from storage_guard16 import release
        from storage_guard16 import mounts, root
        import storage16 as storage

        mounts()
        if Path(self.cfg.trainer.ckpt_path) != storage.C or storage.C.parent != root("checkpoints10"):
            raise RuntimeError("Wrong checkpoint root")
        event("checkpoint_storage", stage=str(storage.C), exports=str(storage.E))
        result = super().load_checkpoints()
        n, source = result
        if n and source:
            release(Path(source), n)
            event("resume_cache_released", step=n)
        return result

    def save_checkpoints(self):
        from durable16 import before_save, queue_save

        self.cfg.trainer.ckpt_path = str(before_save(self.global_step))
        event("saving_checkpoint", step=self.global_step, stage=self.cfg.trainer.ckpt_path)
        saved = super().save_checkpoints()
        self._commit_pending_checkpoint()
        queue_save(Path(saved), self.global_step, event)
        if getattr(self, "_export_after_checkpoint", False):
            self._export_after_checkpoint = False
            self._export_once()
        return saved

    async def train(self):
        if os.environ.get("TMAX_FINAL_BENCH"):
            from bench_eval16 import evaluate

            self.init_weight_sync_state()
            await self.dispatch.save_weights_for_sampler()
            await evaluate(self.generator, int(os.environ["TMAX_FINAL_BENCH"]), "tb2")
            return
        try:
            await super().train()
        finally:
            if "durable16" in sys.modules:
                sys.modules["durable16"].wait()
        event("training_complete", updates=self.total_training_steps)


class Experiment(BasePPOExp):
    def get_eval_dataset(self):
        return None

    def get_train_dataset(self):
        return TrainingTasks()

    def get_generator(self, cfg, tokenizer, inference_engine_client):
        from rollouts_wide import Generator

        return Generator(tokenizer, inference_engine_client, event)

    def get_trainer(self, **kw):
        return ExactTrainer(**kw)


def sandbox_options():
    return {name: os.environ.get(name) for name in ("TMAX_TRAIN_SANDBOX", "TMAX_TRAIN_BUNDLE", "TMAX_RETRY_PLAN")}


def verify_sandbox(source_dir, expected):
    """Ray can put the driver directory ahead of PYTHONPATH in a worker."""
    if sandbox_options() != expected:
        raise RuntimeError("Sandbox options differ between the driver and worker")
    profile = expected["TMAX_TRAIN_SANDBOX"]
    plan = expected["TMAX_RETRY_PLAN"]
    if not (profile or plan):
        return None

    import importlib

    names = ["rollouts_wide", "tmax_box", "task_retries"]
    if profile:
        if profile != "public-v1":
            raise ValueError("Unknown Tmax training sandbox")
        names.extend(["sandbox_policy", "private_session", "public_web"])
    for name in names:
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != source_dir / f"{name}.py":
            raise RuntimeError(f"Unexpected Tmax module {module.__file__}, expected it under {source_dir}")
    if profile:
        import sandbox_policy

        sandbox_policy.checked("session-jail")
    groups = len(json.loads(Path(plan).read_text())["groups"]) if plan else 0
    return dict(profile=profile, retry_groups=groups, source=str(source_dir))


@ray.remote(num_cpus=1)
def run(cfg, source_dir, options, validate_only):
    sandbox = verify_sandbox(source_dir, options)
    if validate_only:
        return sandbox
    if sandbox is not None:
        event("sandbox_ready", **sandbox)
    from skyrl.backends.skyrl_train.utils.ppo_utils import PolicyLossRegistry

    if "dppo_capped" not in PolicyLossRegistry.list_available():
        register_dppo_capped(10.0)
    event(
        "init",
        catalog=len(TrainingTasks()),
        prefix_caching=cfg.generator.inference_engine.enable_prefix_caching,
        lr=cfg.trainer.policy.optimizer_config.lr,
        samples=cfg.generator.n_samples_per_prompt,
        prompts=cfg.trainer.train_batch_size,
    )
    Experiment(cfg).run()


if __name__ == "__main__":
    register_dppo_capped(10.0)
    cfg = SkyRLTrainConfig.from_cli_overrides(sys.argv[1:])
    apply_bit_exact_cfg(cfg)
    validate_cfg(cfg)
    assert cfg.trainer.algorithm.check_logprobs_mismatch is True
    assert not cfg.trainer.fully_async.enabled and cfg.trainer.policy.model.lora.rank == 0
    assert os.environ["TMAX_GRADIENT_CHECK"] == "1"
    import tmax_before_update, tmax_live_fd  # noqa: F401

    assert tmax_before_update.root == Path(os.environ["RUN_DIR"])
    assert cfg.generator.inference_engine.enable_prefix_caching
    assert cfg.generator.n_samples_per_prompt == 32 and cfg.trainer.train_batch_size == 8
    validate = os.environ.get("TMAX_ONLY_VALIDATE")
    source_dir = Path(__file__).resolve().parent
    options = sandbox_options()
    if validate == "ray" and os.environ.get("RAY_ADDRESS") != "local":
        raise RuntimeError("Ray preflight requires RAY_ADDRESS=local")
    if validate and validate != "ray":
        verify_sandbox(source_dir, options)
        import rollouts_wide, tmax_box, wideimages, bench_eval16  # noqa: F401

        print("PASS configs, 8x32, prefix cache, imports and trainer batch", len(TrainingTasks()))
    else:
        initialize_ray(cfg)
        try:
            result = ray.get(run.remote(cfg, source_dir, options, validate == "ray"))
            if validate == "ray":
                print("PASS Ray worker sandbox", result)
        finally:
            ray.shutdown()
