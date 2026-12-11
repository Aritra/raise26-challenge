"""Re-fit the observation normaliser of a checkpoint to a changed training distribution.

Fine-tuning a policy whose normaliser saw a constant input (e.g. the wall yaw with one wall
pose) on data where that input varies divides the new values by a near-zero std (inputs ~1e5)
and wrecks the policy before the running statistics catch up (try 26). This script samples
observations from the new env config (resets over all start modes, wall poses via
wall_randomization), widens the std of every dimension whose stored std is more than `ratio`
times too small, and lowers the count so the statistics keep adapting during training.

The stored mean is kept and the new std is the RMS deviation from it (refit()): inputs that
were constant before still normalise to exactly 0 at their old value, so the policy acts as
before on the old distribution. Replacing the mean as well (first version) moved those inputs
to about -0.5..1 at the default wall and wiped out the policy there (m1 0.41 -> 0, m3 0.88 -> 0).

usage: rescale_normalizer.py <ckpt dir> <out dir> [--wall-poses 32] [--count 1000000] [--ratio 3]
       then train with --init-from <out dir>/000000000000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import baseline.jax_compat  # noqa: F401  (before brax)
import jax
import jax.numpy as jp
import numpy as np
from brax.training import types as btypes
from brax.training.agents.ppo import checkpoint

from raise26_challenge import env_train as E


def sample_obs(cfg, n: int, seed: int = 0) -> dict[str, np.ndarray]:
    env = E.SingleCubeSkill(cfg)
    sys_v, axes = env.wall_randomization(env.mjx_model, jax.random.split(jax.random.PRNGKey(seed), n))

    def reset(model, key):
        old = env._mjx_model
        env._mjx_model = model
        try:
            return env.reset(key)
        finally:
            env._mjx_model = old
    s = jax.jit(jax.vmap(reset, in_axes=(axes, 0)))(sys_v, jax.random.split(jax.random.PRNGKey(seed + 1), n))
    return {k: np.asarray(v) for k, v in s.obs.items()}


def refit(old_m, old_s, x, ratio: float = 3.0):
    """(mean, std, fixed mask) for one observation key. x: [n, ...] samples of the new
    distribution. Dimensions whose spread about the old mean exceeds ratio x old std get that
    spread as their std; the mean is never changed."""
    old_m, old_s = np.asarray(old_m, np.float64), np.asarray(old_s, np.float64)
    rms = np.maximum(np.sqrt(((np.asarray(x, np.float64) - old_m) ** 2).mean(0)), 1e-6)
    fix = rms > ratio * old_s
    return old_m, np.where(fix, rms, old_s), fix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--wall-poses", type=int, default=32)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--count", type=int, default=1_000_000)
    ap.add_argument("--ratio", type=float, default=3.0)
    ap.add_argument("--canonical-frame", action="store_true")
    args = ap.parse_args()

    params = checkpoint.load(str(args.ckpt.resolve()))
    config = checkpoint.load_config(args.ckpt.resolve())
    ns = params[0]
    cfg = E.default_config()
    cfg.wall_poses = args.wall_poses
    cfg.canonical_frame = bool(args.canonical_frame)
    cfg.start_probs = (1 / 7,) * 7
    obs = sample_obs(cfg, args.n)
    mean, std, var = {}, {}, {}
    for k in ns.mean:
        m_k, s_k, fix = refit(ns.mean[k], ns.std[k], obs[k], args.ratio)
        print(f"{k}: {int(fix.sum())} of {fix.size} dims widened: {np.flatnonzero(fix).tolist()}")
        mean[k] = jp.asarray(m_k, jp.float32)
        std[k] = jp.asarray(s_k, jp.float32)
        var[k] = std[k] ** 2 * args.count
    ns = ns.replace(mean=mean, std=std, summed_variance=var,
                    count=btypes.UInt64(hi=0, lo=args.count))
    out = checkpoint.save(str(args.out.resolve()), 0, (ns, *params[1:]), config)
    print("saved", out if out else args.out / "000000000000")


if __name__ == "__main__":
    main()
