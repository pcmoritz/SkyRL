"""CPU-only failure injection for the isolated Tmax diagnostics."""

import ast
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest import TestCase
from unittest.mock import Mock, patch

from task_retries import paired_batch
from verify_retries import ID


def check_grader():
    source = Path(__file__).with_name("tmax_box.py")
    box = next(t for t in ast.parse(source.read_text()).body if isinstance(t, ast.ClassDef) and t.name == "Box")
    grade = next(t for t in box.body if isinstance(t, ast.FunctionDef) and t.name == "grade")
    stub = SimpleNamespace(name="fixture", call=Mock(return_value=(126, "")))
    scope = dict(ROOT=Path("/unused"), subprocess=SimpleNamespace(check_output=lambda _: b"archive"))
    exec(compile(ast.Module([grade], type_ignores=[]), str(source), "exec"), scope)
    result, meta = scope["grade"](stub)
    assert result == 0 and meta["missing"] and meta["rc"] == 126 and meta["stage"] == "grader_setup"
    assert stub.call.call_count == 1 and not stub.call.call_args.kwargs["check"]


async def check_batch(work):
    rows = [{"task": f"k{i}"} for i in range(8) for j in range(32)]
    ids = [ID(f"k{i}", j) for i in range(8) for j in range(32)]
    events = []

    async def diagnostic(row, tid, step):
        if tid.repetition_id == 3:
            raise RuntimeError((126, "guest output"))
        return dict(
            seed=500 + tid.repetition_id, stop="submit", reward=1, mask=[1], invalid_grade=tid.repetition_id == 5
        )

    async def train(row, tid):
        return dict(task=row["task"], seed=tid.repetition_id, reward=0, invalid_grade=False)

    def record(kind, **kw):
        events.append((kind, kw))

    obj = SimpleNamespace(work=work, event=record, attempt=diagnostic)
    args = (obj, 30, {"k0": 10, "k1": 20}, rows, ids, list(range(256)))
    result = await paired_batch(*args, train, asyncio.Semaphore(10))
    assert len(result) == 256 and all(x["reward"] == 0 and x["seed"] < 32 for x in result)
    assert sum(label == "diagnostic_error" for label, _ in events) == 2
    assert "guest output" not in json.dumps(events)
    for val in events[-1][1]["tasks"].values():
        assert val["diagnostics"] == 32 and val["valid_diagnostics"] == val["diagnostic_passes"] == 30
        assert val["invalid_diagnostics"] == 2 and val["invalid_train"] == 0

    async def fail(*args):
        raise RuntimeError("training failure")

    with TestCase().assertRaisesRegex(RuntimeError, "training failure"):
        await paired_batch(*args, fail, asyncio.Semaphore(10))

    async def cancel(*args):
        raise asyncio.CancelledError

    with patch.object(obj, "attempt", cancel), TestCase().assertRaises(asyncio.CancelledError):
        await paired_batch(*args, train, asyncio.Semaphore(10))


if __name__ == "__main__":
    check_grader()
    with tempfile.TemporaryDirectory() as td:
        asyncio.run(check_batch(Path(td)))
    print("PASS 126 isolation, invalid-grade accounting, 256 training records, cancellation and training errors")
