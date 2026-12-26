"""Tmax Vanillux2 using raw Qwen4 token histories and isolated cached Docker filesystems."""

import asyncio
import errno
import gzip
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from collections import Counter, defaultdict

from tmax_box import Box, tasks

CALL = re.compile(
    r"<tool_call>\s*<function=bash>\s*<parameter=command>\s*(.*?)\s*</parameter>\s*</function>\s*</tool_call>", re.S
)
SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


class Generator:
    def __init__(self, tokenizer, client, event):
        self.tok, self.client, self.event = tokenizer, client, event
        self.work = Path(os.environ["RUN_DIR"])
        self.tokens = tokenizer.tokenize_segment
        self.tool_prefix = self.tokens("\n<|im_start|>tool\n", allow_special=True)
        self.tool_suffix = self.tokens("\n<|im_end|>\n<|im_start|>assistant\n<think>", allow_special=True)
        self.end_id = tokenizer.eos_token_id

    async def attempt(self, row, tid, step):
        task, index, initial = row["task"], row["index"], row["prompt"]
        split = row.get("split")
        if not split:
            assert tasks[index]["task_id"] == task
        attempt = tid.repetition_id
        seed = (42 + 4_000_000 * step + 4096 * index + 71 * attempt) % 2147483647
        path = self.work / "episodes" / f"{step:05}" / f"{task}_{attempt}.json.gz"
        if split:
            seed = 830000000 + 100 * index
            path = self.work / "eval" / split / f"{step:05}" / (task + ".json.gz")
        path.parent.mkdir(exist_ok=True, parents=True)
        inputs, lp, masks, events = list(initial), [], [], []
        budget = min(67584, len(initial) + 65536)
        reward, stop = 0, "turn_limit"
        timeout_cause = None
        timeouts = recovered_lengths = notices = clipped_obs = 0
        grade_missing = False
        started = time.monotonic()
        grade = {}
        if split:
            from bench_box import BenchBox

            box = await asyncio.to_thread(BenchBox, split, task)
        else:
            box = await asyncio.to_thread(Box, index)
        start = time.monotonic()
        try:
            for turn in range(64):
                if time.monotonic() - start > 600:
                    stop = "timeout"
                    break
                limit = min(16384, budget - len(inputs))
                if limit <= 0:
                    stop = "length"
                    break
                # A single reply may run past the agent deadline. Keep completed
                # packets and their native logprobs, and cancel work at 600 s.
                ids, reason = [], "length"
                while len(ids) < limit:
                    remaining = start + 600 - time.monotonic()
                    if remaining <= 0:
                        reason = "timeout"
                        break
                    size = min(limit - len(ids), 4096, max(1, int(remaining * 15)))
                    settings = dict(
                        max_tokens=size,
                        min_tokens=0,
                        temperature=1.0,
                        top_p=1.0,
                        top_k=-1,
                        logprobs=1,
                        seed=(seed + turn + len(ids) * 65537) % 2147483647,
                    )
                    batch = dict(
                        prompt_token_ids=[list(inputs)],
                        sampling_params=settings,
                        session_ids=[f"{step}-{tid.to_string()}"],
                    )
                    for retry in range(3):
                        remaining = start + 600 - time.monotonic()
                        try:
                            result = await asyncio.wait_for(self.client.generate(batch), timeout=remaining)
                        except asyncio.TimeoutError:
                            if time.monotonic() < start + 599.9:
                                raise
                            reason = "timeout"
                            break
                        packet = result["response_ids"][0]
                        scores = result["response_logprobs"][0]
                        if not 0 < len(packet) == len(scores) <= size:
                            raise RuntimeError("Missing or misaligned sampled log probabilities")
                        if all(math.isfinite(x) and x != -9999.0 for x in scores):
                            break
                        # Reject invalid responses before executing any tool or observing a reward.
                        # Retry exactly the same token history and seed.
                        self.event("invalid_scores", step=step, task=task, attempt=attempt, turn=turn, retry=retry)
                    else:
                        raise RuntimeError("vLLM repeatedly returned unusable FP32 log probabilities")
                    if reason == "timeout":
                        break
                    inputs.extend(packet)
                    ids.extend(packet)
                    lp.extend(scores)
                    masks.extend([1] * len(packet))
                    reason = result["stop_reasons"][0]
                    if reason != "length" or packet[-1] == self.end_id:
                        break
                if reason == "timeout" or time.monotonic() >= start + 600:
                    stop = "timeout"
                    if not any(masks):
                        raise RuntimeError("Timeout before the first completed packet")
                    while not masks[-1]:
                        masks.pop()
                        lp.pop()
                        inputs.pop()
                    self.total += len(ids)
                    break
                self.turns += 1
                self.total += len(ids)
                if self.turns == 1 or self.turns % 100 == 0:
                    self.event(
                        "eval_sampling" if split else "sampling",
                        step=step,
                        turns=self.turns,
                        generated=self.total,
                        finished=self.finished,
                    )
                clipped = reason == "length" and ids[-1] != self.end_id
                if len(inputs) >= budget or (
                    clipped and (recovered_lengths or budget - len(inputs) < 4096 or time.monotonic() - start >= 540)
                ):
                    stop = "length"
                    break
                txt = "" if clipped else self.tok.decode(ids, skip_special_tokens=False).split("</think>")[-1]
                calls = CALL.findall(txt)
                if clipped:
                    recovered_lengths += 1
                    obs = "Your reply hit the per-turn token cap. No command ran. Send a smaller, complete tool call."
                    events.append(None)
                elif len(calls) != 1 or "\x00" in calls[0] or txt.count("<tool_call>") != 1:
                    obs = "Format error: Return exactly one bash tool call with a command parameter."
                    events.append(None)
                else:
                    cmd = calls[0].strip()
                    try:
                        remaining = 600 - (time.monotonic() - start)
                        if remaining <= 0:
                            stop = "timeout"
                            break
                        code, out = await asyncio.to_thread(
                            box.execute, cmd, timeout=min(120, remaining), propagate_timeout=True
                        )
                    except subprocess.TimeoutExpired:
                        events.append(124)
                        timeouts += 1
                        if timeouts > 1 or 600 - (time.monotonic() - start) < 75 or turn >= 62:
                            timeout_cause = "command" if remaining > 120 else "episode"
                            stop = "timeout"
                            break
                        obs = "Sandbox stopped the command at 120 seconds. Partial files may remain. Inspect progress and try a smaller operation. (exit_code=124)"
                    except OSError as e:
                        if e.errno != errno.E2BIG:
                            raise
                        obs = "Format error: The argument was too long. Retry with a shorter command."
                        events.append(None)
                    else:
                        events.append(code)
                        obs = (out or "(no output)") + "\n\n(exit_code=" + str(code) + ")"
                        if time.monotonic() - start >= 600:
                            stop = "timeout"
                            break
                        if SUBMIT in cmd or SUBMIT in obs:
                            reward, grade = await asyncio.to_thread(box.grade)
                            if grade.get("missing") and not split:
                                grade_missing = True
                            stop = "verifier_error" if grade.get("missing") else "submit"
                            break
                if turn == 63:
                    break
                extra = ([] if ids[-1] == self.end_id else [self.end_id]) + self.tool_prefix
                remaining = max(0, int(600 - (time.monotonic() - start)))
                left = budget - len(inputs)
                steps = 63 - turn
                level = (
                    2
                    if left <= 8192 or remaining <= 75 or steps <= 5
                    else int(left <= 16384 or remaining <= 180 or steps <= 12)
                )
                body = self.tokens(obs, allow_special=False)
                allowance = 1024 if left <= 16384 else 2048 if left <= 32768 else 4096
                if len(body) > allowance:
                    clipped_obs += 1
                    side = allowance // 2 - 24
                    body = (
                        body[:side]
                        + self.tokens("\n[Output shortened. Request just the relevant lines.]\n", allow_special=False)
                        + body[-side:]
                    )
                if not split and turn == 0 and os.environ.get("TMAX_TRAIN_SANDBOX") == "public-v1":
                    from sandbox_policy import config as sandbox_config

                    installed = sandbox_config["assets"].get(task, [])
                    if "asr" in installed:
                        body += self.tokens(
                            "\nOffline speech recognition is available via whisper-cli -t 1 -m /opt/offline/ggml-tiny.en.bin -f audio.wav (16kHz mono).",
                            allow_special=False,
                        )
                    if "jq" in installed:
                        body += self.tokens(
                            "\nOfficial jq 1.6 linux64 download cached at /opt/offline/jq-linux64.", allow_special=False
                        )
                if level > notices:
                    notices = level
                    room = max(0, left - len(body) - len(extra) - len(self.tool_suffix) - 64)
                    msg = f"\nRemaining budget about {remaining}s, {room} context tokens, {steps} calls. Finish essential work, run a focused check, and submit promptly. Keep output small."
                    body += self.tokens(msg, allow_special=False)
                extra += body + self.tool_suffix
                if len(inputs) + len(extra) >= budget:
                    stop = "length"
                    break
                inputs.extend(extra)
                lp.extend([0.0] * len(extra))
                masks.extend([0] * len(extra))
        finally:
            await asyncio.to_thread(box.close)
        assert len(lp) == len(masks) == len(inputs) - len(initial) > 0 and sum(masks)
        data = dict(
            prompt=initial,
            ids=inputs[len(initial) :],
            mask=masks,
            lp=lp,
            task=task,
            stop=stop,
            reward=reward,
            seed=seed,
            events=events,
            seconds=round(time.monotonic() - start, 2),
        )
        data.update(
            command_timeouts=timeouts,
            length_retries=recovered_lengths,
            notices=notices,
            shortened_outputs=clipped_obs,
            invalid_grade=grade_missing,
            setup_s=round(start - started, 2),
        )
        if stop == "timeout":
            data["timeout_cause"] = timeout_cause or "episode"
        if split:
            data.update(split=split, grader=grade, digest=box.image_digest)
        tmp = path.with_suffix(".part")
        with gzip.open(tmp, "wt", compresslevel=1) as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
        tmp.replace(path)
        return data

    async def generate(self, input_batch):
        step = input_batch["batch_metadata"].global_step
        rows, tids = input_batch["env_extras"], input_batch["trajectory_ids"]
        import random
        from dataclasses import replace
        from wideimages import stage

        existing = self.work / "episodes" / f"{step:05}"
        if step == 1 and os.environ.get("TMAX_FIRST_FROZEN") == "1":
            old = [json.loads(l) for l in (self.work / "history/wide01b/progress.jsonl").read_text().splitlines()]
            assert not any(e["event"] == "optimizer" for e in old)
            chosen = next(e["tasks"] for e in old if e["event"] == "sampling_start" and e["step"] == 1)
            groups = list(dict.fromkeys(x["task"] for x in rows))
            assert len(chosen) == len(groups) == 8 and len(rows) == len(tids) == 256
            mapping = dict(zip(groups, chosen, strict=True))
            catalog = json.loads(Path(os.environ["TASK_FILE"]).read_text())
            tids = [replace(t, instance_id=mapping[r["task"]]) for r, t in zip(rows, tids, strict=True)]
            assert len({t.to_string() for t in tids}) == 256
            output = []
            for t in tids:
                k = t.instance_id
                with gzip.open(existing / (k + "_" + str(t.repetition_id) + ".json.gz")) as f:
                    z = json.load(f)
                assert z["task"] == k and z["prompt"] == catalog[k]["prompt"]
                assert z["seed"] == (42 + 4000000 + 4096 * catalog[k]["index"] + 71 * t.repetition_id) % 2147483647
                assert len(z["mask"]) == len(z["ids"]) == len(z["lp"]) and not z["invalid_grade"]
                output.append(z)
            assert sum(sum(z["mask"]) for z in output) == 1372106
            assert sum(z["reward"] for z in output) == 204
            self.event("replay", step=1, count=len(output), source="wide01b")
        else:
            if existing.exists():
                raise RuntimeError(f"Existing rollout directory needs archival before retrying step {step}")
            if not hasattr(self, "wide_pool"):
                self.wide_pool = json.loads(Path(os.environ["TASK_FILE"]).read_text())
                self.original = set(json.loads((self.work / "original.json").read_text()))
                self.draws = Counter()
                self.batches = 0
                for l in (self.work / "progress.jsonl").read_text().splitlines():
                    e = json.loads(l)
                    if e["event"] == "sampling_start":
                        self.draws.update(e["tasks"])
                        self.batches += 1
            available = self.original | {p.stem for p in (self.work / "verified").glob("task_*.json")}
            available -= {p.stem for p in (self.work / "quarantine").glob("task_*.json")}
            groups = list(dict.fromkeys(row["task"] for row in rows))
            assert len(available) >= 8 and len(groups) == 8 and len(rows) == len(tids) == 256
            choices = sorted(available)
            random.Random(42 + self.batches).shuffle(choices)
            choices.sort(key=self.draws.__getitem__)
            from task_retries import paired_batch, prioritize

            chosen, paired = prioritize(self.work, choices, step)
            mapping = dict(zip(groups, chosen, strict=True))
            rows = [dict(task=mapping[r["task"]], **self.wide_pool[mapping[r["task"]]]) for r in rows]
            tids = [replace(t, instance_id=r["task"]) for r, t in zip(rows, tids, strict=True)]
            assert len(set(t.to_string() for t in tids)) == 256
            assert all(sum(x["task"] == k for x in rows) == 32 for k in chosen)
            self.event(
                "training_pool",
                step=step,
                verified=len(available),
                from_new=sum(k not in self.original for k in chosen),
                tasks=chosen,
            )
            local = await asyncio.to_thread(stage, chosen)
            self.draws.update(chosen)
            self.batches += 1
            self.event("sampling_start", step=step, count=len(rows), tasks=list(dict.fromkeys(r["task"] for r in rows)))
            self.turns = self.total = self.finished = 0
            slots = asyncio.Semaphore(192)

            async def episode(row, tid):
                async with slots:
                    sample = await self.attempt(row, tid, step)
                    self.finished += 1
                    if self.finished % 16 == 0:
                        self.event("episodes", step=step, complete=self.finished, total=len(rows))
                    return sample

            # Round-robin across tasks so long trials on one task cannot block all other tasks.
            order = sorted(range(len(rows)), key=lambda i: tids[i].repetition_id)
            try:
                shuffled = await paired_batch(self, step, paired, rows, tids, order, episode, slots)
            finally:
                await asyncio.to_thread(local.cleanup)
            output = [None] * len(rows)
            for i, sample in zip(order, shuffled, strict=True):
                output[i] = sample
        invalid = {s["task"] for s in output if s["invalid_grade"]}
        if invalid:
            if len(invalid) > 4:
                raise RuntimeError("Many missing grades, check verifier health")
            for k in sorted(invalid):
                (self.work / "quarantine" / (k + ".json")).write_text(json.dumps(dict(task=k, step=step)))
            self.event("invalid_groups", step=step, tasks=sorted(invalid))
        # Keep every action in the parity comparison. Missing grades cannot
        # create spurious advantages. Uniform groups have zero training mask.
        rewards = [s["reward"] if s["task"] not in invalid else 0 for s in output]
        self.event(
            "budgets",
            step=step,
            hard_commands=sum(x["command_timeouts"] for x in output),
            length_retries=sum(x["length_retries"] for x in output),
            notices=sum(x["notices"] > 0 for x in output),
            shortened_outputs=sum(x["shortened_outputs"] for x in output),
            invalid_attempts=sum(x["invalid_grade"] for x in output),
        )
        stops = Counter(s["stop"] for s in output)
        groups = defaultdict(list)
        for s, reward in zip(output, rewards, strict=True):
            groups[s["task"]].append(reward)
        self.event(
            "rewards",
            step=step,
            stops=dict(stops),
            successes=sum(rewards),
            by_task={k: sum(v) for k, v in groups.items()},
            total=len(rewards),
            mixed_groups=sum(len(set(v)) > 1 for v in groups.values()),
            longest=max(len(s["ids"]) + len(s["prompt"]) for s in output),
            tokens=sum(sum(s["mask"]) for s in output),
        )
        return dict(
            prompt_token_ids=[s["prompt"] for s in output],
            response_ids=[s["ids"] for s in output],
            loss_masks=[s["mask"] for s in output],
            rollout_logprobs=[s["lp"] for s in output],
            rewards=rewards,
            stop_reasons=["stop" if s["stop"] == "submit" else "length" for s in output],
            trajectory_ids=tids,
            rollout_metrics={"tmax/submitted": stops["submit"] / len(rows)},
        )
