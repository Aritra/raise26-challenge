"""Warm start across an observation change that appends fields to the skill's state (skill_spec
0.1 -> 0.2: path_ahead, path_progress): the first layer of the policy and of the value network
gets zero weights for the new inputs (so the policy acts exactly as before), and the observation
normaliser gets the new inputs' statistics sampled from the new env (the old ones are kept; the
count is lowered so the statistics keep adapting).

The privileged critic input is state + privileged extras, so its new rows go in at the old state
size, not at the end.

usage: extend_obs.py <ckpt dir> <out dir> [--n 4096] [--count 1000000]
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


def insert_rows(x, at: int, rows) -> jp.ndarray:
    x = np.asarray(x)
    return jp.asarray(np.concatenate([x[:at], np.asarray(rows, x.dtype), x[at:]], 0))


def first_layer(params) -> str:
    inner = params["params"]
    return min(inner, key=lambda k: int(k.split("_")[-1]))


def widen(params, at: int, n_new: int):
    """Zero weights for n_new inputs inserted at row `at` of the first dense layer."""
    inner = dict(params["params"])
    k = first_layer(params)
    kern = inner[k]["kernel"]
    inner[k] = {**inner[k], "kernel": insert_rows(kern, at, np.zeros((n_new, kern.shape[1])))}
    return {**params, "params": inner}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--count", type=int, default=1_000_000)
    ap.add_argument("--bank-size", type=int, default=1024)
    args = ap.parse_args()

    params = checkpoint.load(str(args.ckpt.resolve()))
    config = checkpoint.load_config(args.ckpt.resolve())
    ns, pol, val = params[0], params[1], params[2]
    old_state = int(np.asarray(ns.mean["state"]).shape[0])
    cfg = E.default_config()
    cfg.bank_size = args.bank_size
    cfg.start_probs = (0.3, 0.15, 0.15, 0.25, 0.15, 0.0)
    env = E.SingleCubeSkill(cfg)
    s = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), args.n))
    # a few zero-action steps so the samples are not all start poses
    step = jax.jit(jax.vmap(env.step))
    obs = [s.obs]
    for _ in range(20):
        s = step(s, jp.zeros((args.n, env.action_size)))
        obs.append(s.obs)
    new_state = int(obs[0]["state"].shape[1])
    n_new = new_state - old_state
    assert n_new > 0, (old_state, new_state)
    x = {k: np.concatenate([np.asarray(o[k]) for o in obs]) for k in obs[0]}
    new_cols = slice(old_state, new_state)                  # same position in both keys
    mean, std, var = {}, {}, {}
    for k in ns.mean:
        m_new = x[k][:, new_cols].mean(0)
        s_new = np.maximum(x[k][:, new_cols].std(0), 1e-2)
        mean[k] = insert_rows(ns.mean[k], old_state, m_new)
        std[k] = insert_rows(ns.std[k], old_state, s_new)
        var[k] = std[k] ** 2 * args.count
        assert mean[k].shape[0] == x[k].shape[1], (k, mean[k].shape, x[k].shape)
        print(f"{k}: {old_state} -> +{n_new} inputs at {old_state} (size {mean[k].shape[0]})")
    ns = ns.replace(mean=mean, std=std, summed_variance=var, count=btypes.UInt64(hi=0, lo=args.count))
    pol, val = widen(pol, old_state, n_new), widen(val, old_state, n_new)
    obs_size = dict(config.observation_size)
    for k in obs_size:
        sh = list(obs_size[k]["shape"] if isinstance(obs_size[k], dict) else obs_size[k].shape)
        sh[0] += n_new
        obs_size[k] = jax.ShapeDtypeStruct(tuple(sh), jp.float32)
    config.observation_size = obs_size
    out = checkpoint.save(str(args.out.resolve()), 0, (ns, pol, val, *params[3:]), config)
    print("saved", out if out else args.out / "000000000000")


if __name__ == "__main__":
    main()
