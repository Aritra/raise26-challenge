"""Video of a skill checkpoint: the policy alone from the perceive pose (as in the runner), and
the IK demo handing over to the policy at chosen demo waypoints. Rolls out N episodes per part
in MJX, then replays some of them through the corner-camera split view, labelled with the
outcome and the part's placement rate.

usage: render_policy.py <checkpoint dir> <out.mp4> [--parts 0,1,13] [--n 64] [--show 4]
  part 0: policy from the perceive pose; part K > 0: demo until waypoint K, then the policy
  (arm held until still, skill clock reset at the hand-off, as in handoff tests).
"""
import argparse
from pathlib import Path

import baseline.jax_compat  # noqa: F401
import cv2
import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks as ppo_networks

from baseline.demo_skill import DemoSkill
from baseline.train_skill import make_networks
from raise26_challenge import env_train as E
from raise26_challenge.recording import SplitRecorder

TAIL = 20          # steps shown after the episode ends


def rollout(env, demo, pol, K, n, seed):
    reset, step = jax.jit(jax.vmap(env.reset)), jax.jit(jax.vmap(env.step))
    s = reset(jax.random.split(jax.random.PRNGKey(seed), n))
    plan = demo.plan(s) if K > 0 else None
    rl = np.full(n, K == 0)
    alive, placed = np.ones(n, bool), np.zeros(n, bool)
    end, t_hand = np.full(n, env._config.episode_length - 1), np.full(n, 0 if K == 0 else -1)
    qpos = [np.asarray(s.data.qpos)]
    for t in range(env._config.episode_length):
        a = np.asarray(pol(s.obs, jax.random.PRNGKey(0))[0])
        if K > 0:
            a_d = demo.act(plan, s)
            still = np.abs(np.asarray(s.data.qvel[:, :7])).max(1) < 0.05
            new = (plan.seg >= K) & ~rl & alive & still
            if new.any():
                info, nj = dict(s.info), jp.asarray(new)
                act = np.asarray(s.info["active"])
                cube = np.asarray(s.data.xpos)[np.arange(n), env._cube_body[act]]
                info["steps"] = jp.where(nj, 0, info["steps"]).astype(info["steps"].dtype)
                info["cube_est"] = jp.where(nj[:, None], jp.asarray(cube) + info["cube_bias"][:, :3],
                                            info["cube_est"])
                s = s.replace(info=info)
                # the policy saw its obs before the clock reset: recompute its action
                a = np.asarray(pol(jax.vmap(env._get_obs)(s.data, s.info), jax.random.PRNGKey(0))[0])
                t_hand[new] = t
            rl |= new
            wait = (plan.seg >= K) & ~rl
            a_d[wait, :7] = 0.0
            plan.seg = np.where(wait, K, plan.seg)
            plan.t_seg = np.where(wait, 0, plan.t_seg)
            a = np.where(rl[:, None], a, a_d)
        s = step(s, jp.asarray(a))
        d = np.asarray(s.done) > 0
        placed |= alive & (np.asarray(s.metrics["placed"]) > 0)
        end = np.where(alive & d, t, end)
        alive &= ~d
        qpos.append(np.asarray(s.data.qpos))
        if not alive.any():
            break
    return np.stack(qpos, 1), placed, end, t_hand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--parts", default="0,1,13")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--show", type=int, default=4, help="episodes shown per part")
    ap.add_argument("--seed", type=int, default=4)
    args = ap.parse_args()

    cfg = E.default_config()
    cfg.bank_size = 256
    cfg.start_probs = (1.0, 0.0, 0.0, 0.0, 0.0)
    env = E.SingleCubeSkill(cfg)
    demo = DemoSkill(env)
    nets = make_networks(env.observation_size, env.action_size,
                         preprocess_observations_fn=running_statistics.normalize)
    p = checkpoint.load(str(Path(args.ckpt).resolve()))
    pol = jax.jit(ppo_networks.make_inference_fn(nets)(p[:2], deterministic=True))
    name = f"{Path(args.ckpt).parts[-4]} @ {int(Path(args.ckpt).name) / 1e6:.1f}M"

    m = env.mj_model
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rec = SplitRecorder(m, tile_w=480, tile_h=360)
    frames = []
    for K in [int(k) for k in args.parts.split(",")]:
        qpos, placed, end, t_hand = rollout(env, demo, pol, K, args.n, args.seed)
        label = "policy from the perceive pose" if K == 0 else f"demo to waypoint {K}, then policy"
        rate = f"placed {placed.mean():.0%} of {args.n}"
        print(f"part {K}: {label}: {rate}", flush=True)
        # show placed and failed episodes in proportion, at least one of each when there is one
        ok, bad = list(np.flatnonzero(placed)), list(np.flatnonzero(~placed))
        k_ok = min(len(ok), max(1 if ok else 0, round(args.show * placed.mean())))
        k_ok = min(k_ok, args.show - min(1, len(bad)))
        chosen = ok[:k_ok] + bad[:args.show - k_ok]
        title_card = np.zeros_like(rec.render(d))
        for i, line in enumerate([name, label, rate]):
            cv2.putText(title_card, line, (40, 300 + 60 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (255, 255, 255), 2, cv2.LINE_AA)
        frames += [title_card] * 30
        for e in sorted(chosen):
            last = min(end[e] + 1 + TAIL, qpos.shape[1] - 1)
            for t in range(0, last + 1):
                d.qpos[:] = qpos[e, t]
                d.time = t * env._config.ctrl_dt
                mujoco.mj_forward(m, d)
                f = rec.render(d)
                who = "demo" if (t_hand[e] < 0 or t < t_hand[e]) else "POLICY"
                res = ("PLACED" if placed[e] else "FAILED") if t > end[e] else ""
                text = f"{label} | ep {e} | step {t:3d} | {who} {res}"
                cv2.rectangle(f, (190, 0), (f.shape[1], 36), (0, 0, 0), -1)
                cv2.putText(f, text, (195, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 255, 0) if res == "PLACED" else (0, 200, 255) if who == "POLICY"
                            else (200, 200, 200), 2, cv2.LINE_AA)
                frames.append(f)
    import mediapy
    mediapy.write_video(args.out, frames, fps=20)
    print("wrote", args.out, len(frames), "frames")


if __name__ == "__main__":
    main()
