"""Scorer (local and official: same code path). Runs a submission on a list of scenes and ranks
teams (organiser, 5 Dec): per scene, teams are ranked on each metric; rank points are weighted
(metrics.WEIGHTS) and summed over the scenes; safety penalty points are subtracted.

Rank points per scene and metric: best team 1, worst 0, linear in rank, ties share the average.
Details (organiser, 5 Dec):
  * time and efficiency are taken per correctly placed slot (otherwise doing nothing would win);
  * a team that places nothing in a scene gets the worst rank in every metric of that scene;
  * safety: penalty points (runner.SAFETY_POINTS) x SAFETY_SCALE subtracted per scene
    (SAFETY_SCALE 0.1, organiser 10 Dec: raw counts at 50 Hz outweighed the 100 rank points);
  * level weights (metrics.LEVEL_WEIGHTS, organiser 10 Dec): each scene's score (rank points minus
    penalty) is multiplied by level_weight x n_scenes / n_scenes_of_its_level, so each level
    counts its share whatever the scene mix (levels absent from the list: shares renormalised).

usage: python -m raise26_challenge.scorer <submission dir> [--scenes practice.yaml] [--out results.json]
  scenes file: list of {seed, level}; default: PRACTICE_SCENES.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from raise26_challenge import episode_scene as ES
from raise26_challenge import metrics as M
from raise26_challenge import runner as R

SAFETY_SCALE = 0.1        # organiser 10 Dec (was 1.0)
assert SAFETY_SCALE > 0, "penalties must cost points"
# metric -> (value from an EpisodeResult, higher is better)
RANK_METRICS = {
    "placement": (lambda r: r.placement, True),
    "compactness": (lambda r: r.compactness, True),
    "time": (lambda r: r.steps / max(1, r.n_placed), False),
    "efficiency": (lambda r: r.efficiency / max(1, r.n_placed), False),
    "smoothness": (lambda r: r.smoothness, False),
}
# public practice set: same generator and level mix as the private evaluation set (2/2/6)
PRACTICE_SCENES = [{"seed": s, "level": lv} for s, lv in
                   zip(range(100, 110), (1, 1, 2, 2, 3, 3, 3, 3, 3, 3))]


def load_policy(sub_dir: Path):
    sub_dir = Path(sub_dir)
    meta = yaml.safe_load((sub_dir / "policy.yaml").read_text())
    path = sub_dir / "policy.onnx"
    if meta.get("kit", False):
        return R.KitPipeline(path, give_up=bool(meta.get("give_up", True)),
                             approach=bool(meta.get("approach", True)),
                             canonical_frame=bool(meta.get("canonical_frame", False)),
                             use_done=bool(meta.get("use_done", True)),
                             mirror=bool(meta.get("mirror", False)),
                             release_gate=bool(meta.get("release_gate", False)),
                             wrist_align=bool(meta.get("wrist_align", True)),
                             kit_lift=bool(meta.get("kit_lift", True)),
                             max_row=int(meta.get("max_row", 2)),
                             stuck_retries=int(meta.get("stuck_retries", 0)),
                             row_spread=float(meta.get("row_spread", 0.0)),
                             placement_check=bool(meta.get("placement_check", True)))
    return R.OnnxPolicy(path)


def evaluate(policy, scenes: list[dict], max_steps: int | None = None) -> list[R.EpisodeResult]:
    out = []
    for sc in scenes:
        scene = ES.sample(int(sc["seed"]), int(sc["level"]))
        kw = {} if max_steps is None else {"max_steps": max_steps}
        out.append(R.run_episode(scene, policy, **kw))
    return out


def _rank_points(values: list[float], higher: bool, eligible: list[bool]) -> list[float]:
    """1 for the best, 0 for the worst, ties averaged; ineligible teams share the worst ranks."""
    n = len(values)
    if n == 1:
        return [1.0 if eligible[0] else 0.0]
    # a non-finite value (NaN / inf, e.g. from a simulation blow-up) ranks worst among the eligible
    key = [(0 if e else 1, 1 if not np.isfinite(v) else 0, (-v if higher else v) if np.isfinite(v) else 0.0)
           for v, e in zip(values, eligible)]
    order = sorted(range(n), key=lambda i: key[i])
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and key[order[j + 1]] == key[order[i]]:
            j += 1
        ranks[[order[k] for k in range(i, j + 1)]] = (i + j) / 2
        i = j + 1
    return list(1.0 - ranks / (n - 1))


def level_factors(levels: list[int]) -> list[float]:
    """Per-scene multipliers so that each level's scenes together carry its LEVEL_WEIGHTS share
    (renormalised over the levels present); equal mix with equal weights gives 1 everywhere."""
    n = len(levels)
    present = sorted(set(levels))
    wsum = sum(M.LEVEL_WEIGHTS[lv] for lv in present)
    count = {lv: levels.count(lv) for lv in present}
    out = [M.LEVEL_WEIGHTS[lv] / wsum * n / count[lv] for lv in levels]
    assert all(f > 0 for f in out)
    return out


def rank_teams(results: dict[str, list[R.EpisodeResult]]) -> dict[str, dict]:
    """results: team -> episode results on the same scene list (same order)."""
    teams = list(results)
    n_scenes = {len(v) for v in results.values()}
    assert len(n_scenes) == 1, "every team must run the same scenes"
    total = {t: {"score": 0.0, "per_metric": {m: 0.0 for m in RANK_METRICS}, "penalty": 0.0} for t in teams}
    n = n_scenes.pop()
    levels = [results[teams[0]][k].level for k in range(n)]
    factor = level_factors(levels)
    for k in range(n):
        eps = [results[t][k] for t in teams]
        f_k = factor[k]
        eligible = [e.n_placed > 0 for e in eps]
        for m, (f, higher) in RANK_METRICS.items():
            pts = _rank_points([float(f(e)) for e in eps], higher, eligible)
            for t, p in zip(teams, pts):
                w = M.WEIGHTS[m] * p * f_k
                total[t]["per_metric"][m] += w
                total[t]["score"] += w
        for t, e in zip(teams, eps):
            pen = SAFETY_SCALE * max(0.0, float(e.penalty)) * f_k if np.isfinite(e.penalty) else 0.0
            assert pen >= 0.0
            total[t]["penalty"] += pen
            total[t]["score"] -= pen
    return dict(sorted(total.items(), key=lambda kv: -kv[1]["score"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", type=Path)
    ap.add_argument("--scenes", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-steps", type=int)
    args = ap.parse_args()
    from raise26_challenge import validate
    report = validate.validate(args.submission)
    if not report.ok:
        raise SystemExit("submission invalid:\n  " + "\n  ".join(report.errors))
    scenes = yaml.safe_load(args.scenes.read_text()) if args.scenes else PRACTICE_SCENES
    res = evaluate(load_policy(args.submission), scenes, args.max_steps)
    rows = [asdict(r) for r in res]
    for r in rows:
        print(f"seed {r['seed']} L{r['level']}: placement {r['placement']:.2f} compactness "
              f"{r['compactness']:.2f} steps {r['steps']} energy {r['efficiency']:.1f} J "
              f"smoothness {r['smoothness']:.4f} penalty {r['penalty']:.1f}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
