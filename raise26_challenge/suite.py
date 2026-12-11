"""Baseline suite: score a submission on a fixed scene list and summarise per level.

Organiser decision (9 Dec): after every major policy or kit change, run the baseline on the 30
private evaluation scenes (6 x L1, 6 x L2, 18 x L3 since 10 Dec; its validation set) and on public practice
scenes, and track the numbers in docs/STATUS.md. Per-scene output never shows the seeds of a
private scene list (scenes are numbered instead).

The summary gives each metric's mean per level and a level-weighted mean (L1 20%, L2 30%,
L3 50%, the official level weights). It is for tracking only: the official ranking compares
teams by rank and is not computed here.

usage: python -m raise26_challenge.suite <submission dir> --scenes <file.yaml | practice>
                                         --out <dir> [--private] [--max-steps N] [--jobs N]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from raise26_challenge import metrics as M
from raise26_challenge import scorer as SC

LEVEL_WEIGHTS = M.LEVEL_WEIGHTS          # same shares as the ranking (scorer.level_factors)
# public practice scenes for the suite: six copies of the evaluation mix (2/2/6), seeds 100-159
PRACTICE_60 = [{"seed": s, "level": lv} for s, lv in
               zip(range(100, 160), (1, 1, 2, 2, 3, 3, 3, 3, 3, 3) * 6)]
METRICS = ("placement", "compactness", "steps", "efficiency", "smoothness", "penalty")


def _run_one(job):
    sub, sc, max_steps = job
    return asdict(SC.evaluate(SC.load_policy(sub), [sc], max_steps)[0])


def run(sub: Path, scenes: list[dict], max_steps: int | None = None, jobs: int = 1) -> list[dict]:
    """One episode per scene, `jobs` processes (each loads its own policy); scene order kept."""
    work = [(Path(sub), sc, max_steps) for sc in scenes]
    if jobs <= 1:
        return [_run_one(w) for w in work]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(min(jobs, len(work))) as pool:
        return pool.map(_run_one, work, chunksize=1)


def summarise(rows: list[dict]) -> dict:
    """Per-level means of METRICS (plus episode count) and their level-weighted means over the
    levels present (weights renormalised if a level is missing)."""
    out = {}
    for lv in sorted({int(r["level"]) for r in rows}):
        sel = [r for r in rows if int(r["level"]) == lv]
        out[f"L{lv}"] = {m: float(np.mean([r[m] for r in sel])) for m in METRICS} | {"n": len(sel)}
    w = {lv: LEVEL_WEIGHTS[int(lv[1:])] for lv in out}
    tot = sum(w.values())
    out["weighted"] = {m: sum(w[lv] * out[lv][m] for lv in w) / tot for m in METRICS}
    return out


def format_summary(summary: dict) -> str:
    head = f"{'':9s}" + "".join(f"{m:>13s}" for m in METRICS)
    lines = [head]
    for k, v in summary.items():
        n = f" (n={v['n']})" if "n" in v else ""
        lines.append(f"{k + n:9s}" + "".join(f"{v[m]:13.4g}" for m in METRICS))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", type=Path)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--private", action="store_true", help="hide seeds in all output")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    scenes = PRACTICE_60 if args.scenes == "practice" else yaml.safe_load(Path(args.scenes).read_text())
    rows = run(args.submission, scenes, args.max_steps, args.jobs)
    for i, r in enumerate(rows):
        if args.private:
            r["seed"] = f"scene{i + 1}"
        print(f"{r['seed']} L{r['level']}: placement {r['placement']:.2f} compactness "
              f"{r['compactness']:.2f} steps {r['steps']} energy {r['efficiency']:.1f} J "
              f"smoothness {r['smoothness']:.4f} penalty {r['penalty']:.1f}", flush=True)
    summary = summarise(rows)
    print(format_summary(summary))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "episodes.json").write_text(json.dumps(rows, indent=1, default=str))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
