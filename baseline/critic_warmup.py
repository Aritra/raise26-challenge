"""Fit the value network to an imitation policy's returns before PPO fine-tuning.

Try 19 (PPO from the BC policy) drifted away from the imitation behaviour within a few updates.
The value network still belonged to the RL teacher, which never picked a cube from the table, so
its advantages on the BC policy's states were noise. This script:

1. sets the policy's exploration std to ``--std`` (scale half of the last bias);
2. rolls the (stochastic) policy out in the training env with the PPO start mix;
3. regresses the value network on discounted returns of the scaled reward (gamma and
   reward_scaling as in train_skill.py);
4. saves (normaliser, policy, value) as a checkpoint for ``train_skill.py --init-from``.

  uv run python baseline/critic_warmup.py --policy runs/<bc>/checkpoints/0/000000000000 \\
      --out runs/<date>_warm/checkpoints/0 --start-probs 0.6,0.1,0.1,0.1,0.1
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

from baseline.train_skill import arch_of, dense_layers, make_networks
from raise26_challenge import env_train as E

GAMMA, REWARD_SCALING = 0.97, 0.1          # keep in sync with train_skill.py


def set_std(pol_params, act_size, std):
    raw = float(jp.log(jp.expm1(std - 0.001)))
    inner = pol_params["params"]
    last = dense_layers(pol_params)[-1]
    bias = jp.asarray(inner[last]["bias"])
    inner = {**inner, last: {**inner[last], "bias": bias.at[act_size:].set(raw)}}
    return {**pol_params, "params": inner}


def rollout(env, policy, n_envs, seed):
    """Run one episode per env (no auto-reset); return privileged/state obs [T,N,...], rewards,
    alive mask [T,N] and terminal flags."""
    reset, step = env.batched(n_envs, seed)          # each env on its own wall pose
    s = reset(jax.random.split(jax.random.PRNGKey(seed), n_envs))
    key = jax.random.PRNGKey(seed + 7)
    obs_s, obs_p, rew, alive_l, term = [], [], [], [], []
    alive = np.ones(n_envs, bool)
    for _ in range(env._config.episode_length):
        key, k = jax.random.split(key)
        a = policy(s.obs, k)[0]
        obs_s.append(np.asarray(s.obs["state"])); obs_p.append(np.asarray(s.obs["privileged_state"]))
        alive_l.append(alive.copy())
        s = step(s, a)
        rew.append(np.asarray(s.reward) * REWARD_SCALING * alive)
        d = np.asarray(s.done) > 0
        term.append(d & alive)
        alive &= ~d
        if not alive.any():
            break
    m = s.metrics
    stats = {k: float(np.mean(np.asarray(m[k]) > 0)) for k in ("placed", "success") if k in m}
    return (np.stack(obs_s), np.stack(obs_p), np.stack(rew), np.stack(alive_l), stats)


def returns(rew, alive):
    """Discounted returns; rewards after termination are already zero. Truncated episodes are
    not bootstrapped (error only in the last ~1/(1-gamma) steps of 400)."""
    g = np.zeros_like(rew)
    acc = np.zeros(rew.shape[1], np.float32)
    for t in range(len(rew) - 1, -1, -1):
        acc = rew[t] + GAMMA * acc
        g[t] = acc
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="checkpoint (normaliser, policy, value)")
    ap.add_argument("--out", required=True, help="directory for the new checkpoint")
    ap.add_argument("--std", type=float, default=0.25)
    ap.add_argument("--start-probs", default="0.6,0.1,0.1,0.1,0.1")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wall-poses", type=int, default=1)
    ap.add_argument("--wall-default-frac", type=float, default=0.0)
    ap.add_argument("--canonical-frame", action="store_true")
    ap.add_argument("--reward", help="reward weight overrides as in train_skill.py")
    args = ap.parse_args()

    src = str(Path(args.policy).resolve())
    normalizer, pol_params, val_params = checkpoint.load(src)[:3]
    cfg = E.default_config()
    cfg.start_probs = tuple(float(x) for x in args.start_probs.split(","))
    cfg.wall_poses, cfg.wall_default_frac = args.wall_poses, args.wall_default_frac
    cfg.canonical_frame = args.canonical_frame
    for kv in (args.reward.split(",") if args.reward else []):
        k, v = kv.split("=")
        assert k in cfg.reward, k
        cfg.reward[k] = float(v)
    env = E.SingleCubeSkill(cfg)
    nets = make_networks(env.observation_size, env.action_size, arch=arch_of(pol_params),
                         preprocess_observations_fn=running_statistics.normalize)
    pol_params = set_std(pol_params, env.action_size, args.std)
    policy = jax.jit(ppo_networks.make_inference_fn(nets)((normalizer, pol_params),
                                                          deterministic=False))
    t0 = time.time()
    data = []
    for r in range(args.rounds):
        o_s, o_p, rew, alive, stats = rollout(env, policy, args.envs, 300 + r)
        g = returns(rew, alive)
        data.append((o_s[alive], o_p[alive], g[alive]))
        print(f"round {r}: T={len(rew)} samples {alive.sum()} return@0 mean {g[0].mean():.1f} "
              f"{stats} ({time.time() - t0:.0f}s)", flush=True)
    obs_s = np.concatenate([d[0] for d in data])
    obs_p = np.concatenate([d[1] for d in data])
    y = np.concatenate([d[2] for d in data]).astype(np.float32)
    print(f"targets: mean {y.mean():.1f} std {y.std():.1f} p1/50/99 "
          f"{np.percentile(y, [1, 50, 99]).round(1)}", flush=True)

    vapply = nets.value_network.apply

    def predict(p, s, pr):
        return vapply(normalizer, p, {"state": s, "privileged_state": pr})

    def loss_fn(p, s, pr, yy):
        return jp.mean((predict(p, s, pr) - yy) ** 2)

    bs = 4096
    n_steps = args.epochs * (len(y) // bs)
    opt = optax.adam(optax.cosine_decay_schedule(args.lr, n_steps, alpha=0.01))
    st = opt.init(val_params)

    @jax.jit
    def update(p, st, s, pr, yy):
        loss, g = jax.value_and_grad(loss_fn)(p, s, pr, yy)
        upd, st = opt.update(g, st, p)
        return optax.apply_updates(p, upd), st, loss

    pv = jax.jit(predict)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    hold, train = idx[:20000], idx[20000:]
    base = float(np.mean((np.asarray(pv(val_params, obs_s[hold], obs_p[hold])) - y[hold]) ** 2))
    print(f"teacher value: held-out mse {base:.1f} (target var {y[hold].var():.1f})", flush=True)
    p = val_params
    for ep in range(args.epochs):
        perm = rng.permutation(train)
        losses = []
        for i in range(0, len(perm) - bs + 1, bs):
            j = perm[i:i + bs]
            p, st, loss = update(p, st, obs_s[j], obs_p[j], y[j])
            losses.append(float(loss))
        if ep % 10 == 9 or ep == 0:
            ho = float(np.mean((np.asarray(pv(p, obs_s[hold], obs_p[hold])) - y[hold]) ** 2))
            print(f"epoch {ep} train mse {np.mean(losses):.1f} held-out {ho:.1f}", flush=True)

    out = Path(args.out).resolve()
    checkpoint.save(out, 0, (normalizer, pol_params, p), checkpoint.load_config(Path(src)))
    (out.parent / "warmup_meta.json").write_text(json.dumps(
        {**vars(args), "samples": int(len(y)), "teacher_mse": base}, indent=1))
    print(f"saved {out}/{0:012d}")


if __name__ == "__main__":
    main()
