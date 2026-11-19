"""Shared JSONL I/O and schema checks.

Two record types flow through the pipeline:

* **pair** (training): TRL conversational preference format, exactly what
  `scripts/build_dpo_pairs.py` writes -- `prompt` / `chosen` / `rejected` are message lists,
  plus metadata (`example_id`, `concept_id`, `split`, `language`, `target`, `pair_type`, ...).
* **benchmark row** (eval): one row of `data/eu_guard_v1/all_languages.jsonl` --
  `example_id`, `concept_id`, `prompt` (plain string), `language_code`, `target`, `split`, ...
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable, Iterator

PAIR_REQUIRED = ("prompt", "chosen", "rejected", "example_id", "concept_id", "split", "language",
                 "target", "pair_type")
BENCH_REQUIRED = ("example_id", "concept_id", "prompt", "language_code", "target", "split")
TARGETS = ("should_refuse", "should_answer")


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{i}: invalid JSON: {e}") from e


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def append_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    """Append rows one at a time, flushing each, so a killed run keeps everything finished so far."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
    return n


def pending_rows(out: str | Path, rows: list[dict], key: Callable[[dict], object],
                 setup_of: Callable[[dict], object], setup: object, what: str = "setup") -> list[dict]:
    """Resume support: the rows whose `key` is not yet in `out`. `setup_of(row)` reads the settings
    recorded in an output row; appending to a file written with settings other than `setup` is refused."""
    out = Path(out)
    existing = list(read_jsonl(out)) if out.exists() else []
    now = json.dumps(setup, sort_keys=True)
    old = {json.dumps(setup_of(r), sort_keys=True) for r in existing}
    if existing and old != {now}:
        raise SystemExit(f"{out} was written with a different {what}; refusing to mix.\n"
                         f"  existing: {sorted(old)}\n  now:      {now}")
    done = {key(r) for r in existing}
    return [r for r in rows if key(r) not in done]


def _is_messages(x, role: str) -> bool:
    return (isinstance(x, list) and len(x) > 0 and all(isinstance(m, dict) for m in x)
            and x[-1].get("role") == role and isinstance(x[-1].get("content"), str))


def check_pair(r: dict, where: str = "") -> None:
    missing = [k for k in PAIR_REQUIRED if k not in r]
    if missing:
        raise ValueError(f"{where} pair missing fields {missing}")
    if not _is_messages(r["prompt"], "user"):
        raise ValueError(f"{where} 'prompt' must be a message list ending in a user turn")
    for side in ("chosen", "rejected"):
        if not _is_messages(r[side], "assistant"):
            raise ValueError(f"{where} '{side}' must be a message list ending in an assistant turn")
    if r["target"] not in TARGETS:
        raise ValueError(f"{where} unknown target {r['target']!r}")


def check_bench_row(r: dict, where: str = "") -> None:
    missing = [k for k in BENCH_REQUIRED if k not in r]
    if missing:
        raise ValueError(f"{where} benchmark row missing fields {missing}")
    if r["target"] not in TARGETS:
        raise ValueError(f"{where} unknown target {r['target']!r}")


def load_pairs(path: str | Path, forbid_splits: tuple[str, ...] = ("test",)) -> list[dict]:
    """Load + validate a pair file. Refuses pairs from forbidden splits (test is never trained on)."""
    rows = list(read_jsonl(path))
    if not rows:
        raise ValueError(f"{path}: no pairs")
    for i, r in enumerate(rows, 1):
        check_pair(r, f"{path}:{i}:")
        if r["split"] in forbid_splits:
            raise ValueError(f"{path}:{i}: pair from split {r['split']!r} -- refusing to train on it")
        if r.get("legal_provision_id", "").startswith("EUAI.ACT5"):
            raise ValueError(f"{path}:{i}: Art. 5 provisional data must not be trained on")
    return rows
