"""Paired post-fix rollouts. Never return diagnostic trajectories to SkyRL."""

import asyncio
from collections import Counter
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace


def prioritize(work, choices, step):
    source = os.environ.get("TMAX_RETRY_PLAN")
    if not source:
        return choices[:8], {}
    plan = json.loads(Path(source).read_text())
    if step <= plan["after"]:
        return choices[:8], {}
    # Recover from the same committed progress history as the pool sampler.
    completed = set()
    for line in (work / "progress.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event["event"] == "retry_result" and event["step"] > plan["after"]:
            completed.update(event["tasks"])
    available = set(choices)
    paired = {}
    for item in plan["groups"]:
        key = item["task"]
        if key not in completed and key in available and item["step"] != step:
            paired[key] = item["step"]
            if len(paired) == 2:
                break
    selected = list(paired) + [k for k in choices if k not in paired][: 8 - len(paired)]
    if len(set(selected)) != 8:
        raise RuntimeError("Expected eight distinct training prompts")
    return selected, paired


async def paired_batch(generator, step, paired, rows, tids, order, episode, slots):
    if not paired:
        return await asyncio.gather(*(episode(rows[i], tids[i]) for i in order))
    # Same weights, prompts and sandbox. Separate counters, session IDs, paths
    # and RNG seeds. Only the original 256 training attempts go to the loss.
    run = copy.copy(generator)
    run.work = generator.work / "diagnostics" / f"at_{step:05}"
    run.turns = run.total = run.finished = 0
    run.event = lambda *a, **kw: None
    generator.event("retry_start", step=step, tasks=paired, diagnostics=32 * len(paired))

    async def diagnostic(row, tid):
        key = row["task"]
        tag = SimpleNamespace(repetition_id=tid.repetition_id, to_string=lambda: f"diagnostic-{step}-{tid.to_string()}")
        async with slots:
            try:
                result = await run.attempt(row, tag, paired[key])
            except Exception as exc:
                # These calls have no role in the policy loss. Never convert an
                # exception into a failed task or catch cancellation of the run.
                generator.event(
                    "diagnostic_error", step=step, task=key, attempt=tid.repetition_id, kind_of_error=type(exc).__name__
                )
                return key, tid.repetition_id, None, "diagnostic_error", None, 0, True
        return (
            key,
            tid.repetition_id,
            result["seed"],
            result["stop"],
            result["reward"] if not result["invalid_grade"] else None,
            sum(result["mask"]),
            result["invalid_grade"],
        )

    jobs = []
    train_indices = []
    control_indices = []
    for i in order:
        train_indices.append(len(jobs))
        jobs.append(episode(rows[i], tids[i]))
        if rows[i]["task"] in paired:
            control_indices.append(len(jobs))
            jobs.append(diagnostic(rows[i], tids[i]))
    result = await asyncio.gather(*jobs)
    train = [result[i] for i in train_indices]
    control = [result[i] for i in control_indices]
    if len(train) != 256 or len(control) != 32 * len(paired):
        raise RuntimeError("Wrong training/diagnostic sample counts")
    metrics = {}
    for key, original in paired.items():
        records = [r for r in control if r[0] == key]
        updates = [s for s in train if s["task"] == key]
        if (
            len(updates) != 32
            or sorted(r[1] for r in records) != list(range(32))
            or {s["seed"] for s in updates}.intersection(r[2] for r in records)
        ):
            raise RuntimeError("Mismatched retry groups or seeds")
        metrics[key] = dict(
            original_step=original,
            diagnostics=len(records),
            valid_diagnostics=sum(not r[6] for r in records),
            diagnostic_passes=sum(r[4] for r in records if not r[6]),
            trained_passes=sum(s["reward"] for s in updates),
            invalid_diagnostics=sum(r[6] for r in records),
            invalid_train=sum(s["invalid_grade"] for s in updates),
            diagnostic_stops=dict(Counter(r[3] for r in records)),
            diagnostic_tokens=sum(r[5] for r in records),
        )
    generator.event("retry_result", step=step, tasks=metrics)
    return train
