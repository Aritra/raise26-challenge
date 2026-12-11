"""Evaluate bird's-eye perception against simulator ground truth.

For each seed: random cube layout, arm in the perceive pose, optionally the first k cubes already
in their slots (a partly built wall), optionally perturbed lighting. Reports position / yaw errors,
missed and false detections, and the stacking-area pose error.

    uv run python scripts/eval_perception.py --n 200 [--out runs/<date>_perception]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from raise26_challenge import layouts as L  # noqa: E402
from raise26_challenge import metrics as M  # noqa: E402
from raise26_challenge import perception as P  # noqa: E402
from raise26_challenge import scene as S  # noqa: E402

BUILD_ORDER = [(f"slot_r{r}_c{c}", f"cube_{col}_{c}") for r, col in enumerate(S.COLOURS) for c in range(3)]


def perturb_lights(m, base_diffuse, base_ambient, rng, scale=(0.8, 1.2), ambient=(0.03, 0.08)):
    """Lighting variation used for robustness testing (PROPOSAL range, not yet published)."""
    for i in range(m.nlight):
        m.light_diffuse[i] = base_diffuse[i] * rng.uniform(*scale)
        m.light_ambient[i] = np.full(3, rng.uniform(*ambient))


def evaluate(n: int, seed0: int = 0, partial: bool = True, lights: bool = True, save_dir: Path | None = None):
    m = S.load_model()
    d = mujoco.MjData(m)
    cam = P.Camera.load()
    r = mujoco.Renderer(m, cam.height, cam.width)
    base_diffuse, base_ambient = m.light_diffuse.copy(), m.light_ambient.copy()
    wall_err, pos_err, yaw_err, missed, false_pos, stack_err, stack_yaw_err, cases = [], [], [], 0, 0, [], [], []
    for k in range(n):
        seed = seed0 + k
        rng = np.random.default_rng(10_000 + seed)
        S.reset_home(m, d, "perceive")
        L.apply(m, d, L.sample_cubes(seed))
        n_built = int(rng.integers(0, 10)) if partial and k % 2 else 0
        slot_yaw = S.slot_yaw(d)
        for slot, cube in BUILD_ORDER[:n_built]:
            p = d.site(slot).xpos.copy() + np.r_[rng.normal(0, 0.0007, 2), 0.0]
            S.set_cube_pose(m, d, cube, p, slot_yaw + rng.normal(0, np.deg2rad(1)))
        if lights and k % 3 == 2:
            perturb_lights(m, base_diffuse, base_ambient, rng)
        else:
            m.light_diffuse[:] = base_diffuse
            m.light_ambient[:] = base_ambient
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera="birdseye")
        img = r.render()
        out = P.perceive(img, cam)
        # ground truth: visible cubes (in the wall only the top cube of each column is seen)
        truth = []
        top_of_col = {}
        for slot, cube in BUILD_ORDER[:n_built]:
            top_of_col[slot[-2:]] = cube
        built = {c for _, c in BUILD_ORDER[:n_built]}
        for cube in S.CUBE_NAMES:
            if cube in built and cube not in top_of_col.values():
                continue
            truth.append((cube.split("_")[1], S.cube_pos(m, d, cube), M.yaw_of(S.cube_quat(m, d, cube))))
        used = set()
        case_missed = 0
        for colour, p, yaw in truth:
            best, bd = None, 0.02
            for i, det in enumerate(out.cubes):
                if i in used or det.colour != colour:
                    continue
                dd = np.linalg.norm(det.pos[:2] - p[:2])
                if dd < bd:
                    best, bd = i, dd
            if best is None:
                case_missed += 1
                continue
            used.add(best)
            e = float(np.linalg.norm(out.cubes[best].pos - p))
            if out.cubes[best].on_platform:
                wall_err.append(e)
                continue
            pos_err.append(e)
            yaw_err.append(M.yaw_err_mod90(out.cubes[best].yaw, yaw))
        missed += case_missed
        false_pos += len(out.cubes) - len(used)
        if out.stack is None:
            stack_err.append(np.inf)
        else:
            stack_err.append(float(np.linalg.norm(out.stack.pos - d.site("stack_area").xpos)))
            stack_yaw_err.append(abs(out.stack.yaw - slot_yaw))
        cases.append({"seed": seed, "built": n_built, "missed": case_missed,
                      "false": len(out.cubes) - len(used)})
        if save_dir is not None and (case_missed or len(out.cubes) - len(used)) and len(list(save_dir.glob("fail_*.png"))) < 6:
            import mediapy
            mediapy.write_image(str(save_dir / f"fail_seed{seed}.png"), img)
    pe, ye = np.array(pos_err) * 1000, np.rad2deg(yaw_err)
    return {
        "images": n, "table_cubes_matched": len(pos_err), "wall_cubes_matched": len(wall_err),
        "wall_pos_err_mm": {"mean": float(np.mean(wall_err) * 1000), "max": float(np.max(wall_err) * 1000)}, "missed": missed, "false_positives": false_pos,
        "pos_err_mm": {"mean": float(pe.mean()), "p95": float(np.percentile(pe, 95)), "max": float(pe.max())},
        "yaw_err_deg": {"mean": float(ye.mean()), "p95": float(np.percentile(ye, 95)), "max": float(ye.max())},
        "stack_pos_err_mm": {"mean": float(np.mean(stack_err) * 1000), "max": float(np.max(stack_err) * 1000)},
        "stack_yaw_err_deg": float(np.rad2deg(np.max(stack_yaw_err))) if stack_yaw_err else None,
        "bad_cases": [c for c in cases if c["missed"] or c["false"]][:20],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or ROOT / "runs" / f"{dt.date.today().isoformat()}_perception"
    out.mkdir(parents=True, exist_ok=True)
    res = evaluate(a.n, a.seed0, save_dir=out)
    (out / "report.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "bad_cases"}))
    print("bad cases:", res["bad_cases"][:8])


if __name__ == "__main__":
    main()
