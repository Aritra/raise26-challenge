"""Imitation pre-training of the skill policy from the IK demo skill, then PPO fine-tuning.

RL alone learned to place a held cube (80-99% from the held/released starts) but not to pick it
from the table. This script fine-tunes an existing PPO checkpoint by supervised learning on:

* states visited by ``baseline/demo_skill.py`` from the perceive pose (with action noise so the
  data covers recoveries, DART-style);
* labels: the demo's action (optionally ``--handoff``: the RL policy's own action after the
  pre-place point; try 16 placed only 11% from the demo's pre-place states, so off by default);
* done flag: +1 exactly when the skill is complete (cube in the slot, gripper open, hand clear),
  else -1.

The checkpoint's observation normaliser and value network are kept, so PPO can continue from the
saved checkpoint with ``train_skill.py --init-from``.

  uv run python baseline/bc_pretrain.py --teacher runs/<rl run>/checkpoints/0/<step> \\
      --out runs/<date>_bc/checkpoints_bc
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import baseline.jax_compat  # noqa: F401  (before brax)
import jax
import jax.numpy as jp
import numpy as np
import optax
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint
from brax.training.agents.ppo import networks as ppo_networks

from baseline.demo_skill import DemoSkill
from baseline.train_skill import make_networks
from raise26_challenge import env_train as E
from raise26_challenge import skill_spec as spec


def collect(env, demo, policy, n_envs, steps, noise, seed, handoff=False, learner=None, beta=1.0):
    """Roll out the demo with action noise; return obs dict arrays and labels [T*N, 10].

    DAgger (``learner`` given): each step executes the demo action (+ noise) with probability
    ``beta``, else the learner's deterministic action; the demo labels every visited state with
    the action towards its current waypoint (``DemoSkill.act_feedback``: waypoints reached in
    Cartesian space, joint goals re-solved from the current arm configuration). An env stops contributing once the cube is no longer
    in the hand after the grasp (the demo's plan would carry on with an empty hand)."""
    reset, step = jax.jit(jax.vmap(env.reset)), jax.jit(jax.vmap(env.step))
    s = reset(jax.random.split(jax.random.PRNGKey(seed), n_envs))
    plan = demo.plan(s)
    close_idx = int(np.flatnonzero(plan.grip[0] < 0)[0])        # first closed-gripper segment
    rng = np.random.default_rng(seed)
    obs_s, obs_p, labels = [], [], []
    alive = np.ones(n_envs, bool)
    key = jax.random.PRNGKey(seed + 1)
    for t in range(steps):
        a_demo = demo.act(plan, s) if learner is None else demo.act_feedback(plan, s)
        placing = plan.seg > demo.pre_idx                       # past the pre-place point
        if handoff:     # RL policy labels the placing phase (only if it generalises to the demo's
            a_rl = np.asarray(policy(s.obs, key)[0])            # pre-place states: try 16 did not)
            label = np.where(placing[:, None], a_rl, a_demo)
        else:
            label = a_demo.copy()
        # done flag label: complete now (privileged check, labels only)
        info, d = s.info, s.data
        ee = np.asarray(d.site_xpos[:, env._gripper_site])
        cube = np.asarray(d.xpos)[np.arange(n_envs), env._cube_body[np.asarray(info["active"])]]
        tgt = np.asarray(info["target"])
        in_slot = np.linalg.norm(cube - tgt, axis=1) < env._config.success_pos
        clear = in_slot & (np.asarray(d.qpos[:, 7]) > 0.03) & (ee[:, 2] > tgt[:, 2] + E.CLEAR_Z)
        label[:, spec.ACT_SIZE] = np.where(clear, 1.0, -1.0)
        label[:, spec.ACT_SIZE + 1] = -1.0
        if learner is not None:      # grasp lost after lifting: the demo's labels are wrong now
            lifted = plan.seg > close_idx + 1
            near = np.linalg.norm(cube - ee, axis=1) < 0.03
            alive &= ~(lifted & ~near & ~in_slot)
        keep = alive
        obs_s.append(np.asarray(s.obs["state"])[keep])
        obs_p.append(np.asarray(s.obs["privileged_state"])[keep])
        labels.append(label[keep])
        # execute: demo action + noise on the arm joints during pick/carry, label otherwise
        exe = label.copy()
        exe[:, :7] += rng.normal(0, noise, (n_envs, 7))
        if learner is not None:
            own = rng.random(n_envs) >= beta
            a_l = np.asarray(learner(s.obs, key)[0])
            exe = np.where(own[:, None], a_l, exe)
        exe[:, spec.ACT_SIZE] = -1.0              # never end early while collecting
        s = step(s, jp.asarray(np.clip(exe, -1, 1)))
        alive &= np.asarray(s.done) == 0
        if not alive.any():
            break
    placed = float(np.mean(np.asarray(s.metrics["placed"]) > 0))
    return (np.concatenate(obs_s), np.concatenate(obs_p), np.concatenate(labels).astype(np.float32),
            placed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="PPO checkpoint (normaliser, policy, value)")
    ap.add_argument("--out", required=True, help="directory for the new checkpoint")
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--handoff", action="store_true", help="RL teacher labels the placing phase")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data", nargs="*", default=[],
                    help="previously collected data (.npz); with --rounds 0 only these are used")
    ap.add_argument("--learner", help="DAgger: checkpoint whose policy drives data collection")
    ap.add_argument("--beta", type=float, default=0.5, help="DAgger: P(executing the demo action)")
    ap.add_argument("--init-policy", help="start supervised training from this checkpoint's policy")
    ap.add_argument("--weight-eps", type=float, default=0.05, help="loss weight 1/(|y|+eps)")
    args = ap.parse_args()

    teacher = str(Path(args.teacher).resolve())
    params = checkpoint.load(teacher)
    normalizer, pol_params, val_params = params[0], params[1], params[2]
    cfg = E.default_config()
    cfg.start_probs = (1.0, 0.0, 0.0, 0.0, 0.0)              # the runner's start: perceive pose
    env = E.SingleCubeSkill(cfg)
    demo = DemoSkill(env, tol=8e-3)     # > the action noise per step (0.1 * 0.04 rad)
    nets = make_networks(env.observation_size, env.action_size,
                         preprocess_observations_fn=running_statistics.normalize)
    teacher_policy = jax.jit(ppo_networks.make_inference_fn(nets)((normalizer, pol_params),
                                                                 deterministic=True))

    learner = None
    if args.learner:
        lp = checkpoint.load(str(Path(args.learner).resolve()))
        learner = jax.jit(ppo_networks.make_inference_fn(nets)((lp[0], lp[1]), deterministic=True))
    if args.init_policy:
        pol_params = checkpoint.load(str(Path(args.init_policy).resolve()))[1]

    t0 = time.time()
    out = Path(args.out).resolve()
    data = []
    for f in args.data:
        z = np.load(f)
        data.append((z["obs_s"], z["obs_p"], z["y"]))
    new = [collect(env, demo, teacher_policy, args.envs, args.steps, args.noise,
                   100 + r + (1000 if learner else 0), args.handoff, learner, args.beta)
           for r in range(args.rounds)]
    for r, d in enumerate(new):
        print(f"round {r}: {len(d[2])} samples, placed {d[3]:.2f}", flush=True)
    if new:
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out.parent / "bc_data.npz", obs_s=np.concatenate([d[0] for d in new]),
                 obs_p=np.concatenate([d[1] for d in new]), y=np.concatenate([d[2] for d in new]))
    data += [d[:3] for d in new]
    obs_s = np.concatenate([d[0] for d in data])
    obs_p = np.concatenate([d[1] for d in data])
    y = np.concatenate([d[2] for d in data])
    print(f"{len(y)} samples ({time.time() - t0:.0f}s)", flush=True)

    apply = nets.policy_network.apply

    def loss_fn(p, s, pr, yy):
        out = apply(normalizer, p, {"state": s, "privileged_state": pr})
        mean = jp.tanh(out[:, :spec.ACT_SIZE + 2])
        # small, precise actions (final approach, descent) matter as much as large transit moves
        w = 1.0 / (jp.abs(yy) + args.weight_eps)
        w = w.at[:, spec.ACT_SIZE].multiply(3.0)                      # weight the done flag
        return jp.sum(((mean - yy) ** 2) * w) / jp.sum(w)

    n_steps = args.epochs * (len(y) // 4096)
    opt = optax.adam(optax.cosine_decay_schedule(args.lr, n_steps, alpha=0.01))
    state = opt.init(pol_params)

    @jax.jit
    def update(p, st, s, pr, yy):
        loss, g = jax.value_and_grad(loss_fn)(p, s, pr, yy)
        upd, st = opt.update(g, st, p)
        return optax.apply_updates(p, upd), st, loss

    rng = np.random.default_rng(0)
    bs = 4096
    p = pol_params
    for ep in range(args.epochs):
        perm = rng.permutation(len(y))
        losses = []
        for i in range(0, len(y) - bs + 1, bs):
            j = perm[i:i + bs]
            p, state, loss = update(p, state, obs_s[j], obs_p[j], y[j])
            losses.append(float(loss))
        print(f"epoch {ep} loss {np.mean(losses):.4f}", flush=True)

    ckpt_cfg = checkpoint.load_config(Path(teacher))
    checkpoint.save(out, 0, (normalizer, p, val_params), ckpt_cfg)
    (out.parent / "bc_meta.json").write_text(json.dumps({**vars(args), "samples": int(len(y))}, indent=1))
    print(f"saved {out}/{0:012d}")


if __name__ == "__main__":
    main()
