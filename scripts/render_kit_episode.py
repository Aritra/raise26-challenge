"""Six-tile video of one kit-pipeline episode (corner cameras, bird's-eye, 3D planning view).

usage: render_kit_episode.py <skill.onnx | submission dir> <out.mp4> [--seed 300] [--level 3] [--max-steps 4000]
"""
import argparse
from pathlib import Path

import mujoco  # noqa: F401  (MUJOCO_GL=egl for headless rendering)

from raise26_challenge import episode_scene as ES
from raise26_challenge import runner as R
from raise26_challenge import scorer as SC
from raise26_challenge import spec
from raise26_challenge.recording import SixTileRecorder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("skill", help="policy.onnx, or a submission dir (its policy.yaml options apply)")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=4000)
    args = ap.parse_args()
    sc = ES.sample(args.seed, args.level)
    if Path(args.skill).is_dir():
        pol = SC.load_policy(Path(args.skill))
    else:
        pol = R.KitPipeline(args.skill, give_up=False)  # as the L1 baseline runs
    m, _ = ES.build(sc)          # same compiled model as run_episode builds
    m.opt.timestep = spec.SIM_DT
    rec = SixTileRecorder(m, source=pol, title=f"kit baseline  L{args.level}  seed {args.seed}")
    res = R.run_episode(sc, pol, max_steps=args.max_steps, recorder=rec)
    rec.save(args.out)
    print(f"wrote {args.out}: {len(rec.frames)} frames, placement {res.placement:.2f}, steps {res.steps}")
    for e in pol.log:
        if e[0] in ("task", "path", "skill_end", "skip_cube", "finished"):
            print("  ", e)


if __name__ == "__main__":
    main()
