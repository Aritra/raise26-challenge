"""Imitation (DAgger) of the joint-space path hint into a new skill network, before PPO.

PPO fine-tuning of the existing skill (tries 48-52) did not learn to follow the path hint
(path_dq, skill_spec 0.3): 8-10 cm off the planned path while copying the hint alone gives
1.6 cm, and the wall poses did not generalise. User decision 8 Dec: imitate the hint, then PPO.

Labels for every visited state:
* while carrying (the hint is on: fingers on the cube; before the pre-place point): the arm
  action = path_dq (the gripper and flags from the teacher);
* otherwise (reach, grasp, place, release, retreat): the teacher policy's deterministic action.

Data collection runs the label (expert) with probability beta and the student otherwise (beta
falls linearly from --beta0 to 0 over the rounds), plus Gaussian action noise; every round's data
is kept (DAgger aggregation). The student is built with --arch (train_skill.ARCHS); its observation
normaliser is fitted to all collected observations (all wall poses: nothing is constant). The
value network is freshly initialised: run critic_warmup.py before PPO.

  uv run python baseline/distill_hint.py --teacher <ckpt> --out runs/<date>_distill \\
      --arch wide --wall-poses 32 --canonical-frame
  then critic_warmup.py --policy runs/<date>_distill/000000000000 ..., then train_skill.py
  --init-from <warm-up checkpoint> --arch wide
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
from brax.training.acme import running_statistics, specs
from brax.training.agents.ppo import checkpoint
from brax.training.agents.ppo import networks as ppo_networks

from baseline.train_skill import INIT_STD, arch_of, make_networks
from raise26_challenge import env_train as E
from raise26_challenge import skill_spec as spec

DQ = spec.OBS_SLICES["path_dq"]


def env_config(args):
    cfg = E.default_config()
    cfg.start_probs = tuple(float(x) for x in args.start_probs.split(","))
    cfg.wall_poses = args.wall_poses
    cfg.wall_default_frac = args.wall_default_frac
    cfg.canonical_frame = args.canonical_frame
    cfg.bank_size = args.bank_size
    return cfg


def labels(teacher_act, obs_state, pre_reached):
    """Teacher action with the arm part replaced by path_dq while carrying."""
    hint = obs_state[:, DQ]
    carry = (jp.max(jp.abs(hint), axis=1) > 0) & (pre_reached == 0)
    lab = teacher_act.at[:, :7].set(jp.where(carry[:, None], hint, teacher_act[:, :7]))
    return lab, carry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="PPO checkpoint for the non-carry phases")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="wide")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=200, help="steps per round per env")
    ap.add_argument("--epochs", type=int, default=6, help="passes over the aggregate data per round")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta0", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--start-probs", default="0.1,0.25,0.25,0.25,0.15,0,0")
    ap.add_argument("--wall-poses", type=int, default=32)
    ap.add_argument("--wall-default-frac", type=float, default=0.25)
    ap.add_argument("--canonical-frame", action="store_true")
    ap.add_argument("--bank-size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = env_config(args)
    env = E.SingleCubeSkill(cfg)
    obs_size, act_size = env.observation_size, env.action_size

    tsrc = str(Path(args.teacher).resolve())
    tparams = checkpoint.load(tsrc)
    t_nets = make_networks(obs_size, act_size, arch=arch_of(tparams[1]),
                           preprocess_observations_fn=running_statistics.normalize)
    teacher = jax.jit(ppo_networks.make_inference_fn(t_nets)(tparams[:2], deterministic=True))

    s_nets = make_networks(obs_size, act_size, arch=args.arch,
                           preprocess_observations_fn=running_statistics.normalize)
    key = jax.random.PRNGKey(args.seed)
    pol = s_nets.policy_network.init(key)
    val = s_nets.value_network.init(jax.random.fold_in(key, 1))
    norm = running_statistics.init_state(
        {k: specs.Array((v,) if isinstance(v, int) else tuple(v), jp.dtype("float32"))
         for k, v in obs_size.items()})

    n_priv = obs_size["privileged_state"]
    n_priv = n_priv if isinstance(n_priv, int) else n_priv[0]

    def student_loc(p, nrm, s_obs):
        # the normaliser is a tree over both keys; the policy reads only "state"
        dummy = jp.zeros(s_obs.shape[:-1] + (n_priv,), s_obs.dtype)
        logits = s_nets.policy_network.apply(nrm, p, {"state": s_obs, "privileged_state": dummy})
        loc, scale = jp.split(logits, 2, axis=-1)
        return loc, scale

    def act_det(p, nrm, s_obs):
        return jp.tanh(student_loc(p, nrm, s_obs)[0])

    act_det_j = jax.jit(act_det)
    raw_std = float(np.log(np.expm1(INIT_STD - 0.001)))

    def loss_fn(p, nrm, s_obs, y, w):
        loc, scale = student_loc(p, nrm, s_obs)
        a = jp.tanh(loc)
        mse = jp.sum(w[:, None] * (a - y) ** 2) / jp.sum(w)
        reg = jp.mean((scale - raw_std) ** 2)               # keep the exploration std near INIT_STD
        return mse + 0.01 * reg, mse

    opt = optax.adam(args.lr)
    opt_state = opt.init(pol)

    @jax.jit
    def update(p, st, nrm, s_obs, y, w):
        (loss, mse), g = jax.value_and_grad(loss_fn, has_aux=True)(p, nrm, s_obs, y, w)
        g = optax.clip_by_global_norm(1.0).update(g, optax.EmptyState())[0]
        upd, st = opt.update(g, st, p)
        return optax.apply_updates(p, upd), st, mse

    reset, step = env.batched(args.envs, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    data_s, data_y, data_w = [], [], []
    log = (out / "distill.jsonl").open("a")
    t0 = time.time()
    for r in range(args.rounds):
        beta = args.beta0 * (1 - r / max(args.rounds - 1, 1))
        st = reset(jax.random.split(jax.random.PRNGKey(1000 * r + args.seed), args.envs))
        alive = np.ones(args.envs, bool)
        n_carry = 0
        for t in range(args.steps):
            s_obs = st.obs["state"]
            a_t = teacher(st.obs, key)[0]
            lab, carry = labels(a_t, s_obs, st.info["pre_reached"])
            if r > 0 or beta < 1:
                a_s = act_det_j(pol, norm, s_obs)
                use = jp.asarray(rng.random(args.envs) < beta)[:, None]
                a = jp.where(use, lab, a_s)
            else:
                a = lab
            a = jp.clip(a + args.noise * jp.asarray(rng.normal(size=a.shape), jp.float32), -1, 1)
            m = alive.copy()
            data_s.append(np.asarray(s_obs)[m])
            data_y.append(np.clip(np.asarray(lab)[m], -0.995, 0.995))
            data_w.append(np.where(np.asarray(carry)[m], 2.0, 1.0).astype(np.float32))
            n_carry += int(np.asarray(carry)[m].sum())
            norm = running_statistics.update(norm, jax.tree_util.tree_map(lambda x: x[m], st.obs))
            st = step(st, a)
            alive &= np.asarray(st.done) == 0
            if not alive.any():
                break
        S_ = np.concatenate(data_s)
        Y_ = np.concatenate(data_y)
        W_ = np.concatenate(data_w)
        bs = 4096
        mses = []
        for ep in range(args.epochs):
            perm = rng.permutation(len(Y_))
            for i in range(0, len(perm) - bs + 1, bs):
                j = perm[i:i + bs]
                pol, opt_state, mse = update(pol, opt_state, norm, S_[j], Y_[j], W_[j])
                mses.append(float(mse))
        # student alone: placed share and distance off the path while carrying
        ev = reset(jax.random.split(jax.random.PRNGKey(77 + r), args.envs))
        alive_e = np.ones(args.envs, bool)
        placed = np.zeros(args.envs, bool)
        errs = []
        for t in range(300):
            ev = step(ev, act_det_j(pol, norm, ev.obs["state"]))
            mt = {k: np.asarray(v) for k, v in ev.metrics.items()}
            placed |= alive_e & (mt["placed"] > 0)
            errs.append(mt["path_err"][alive_e & (mt["track"] > 0)])
            alive_e &= np.asarray(ev.done) == 0
        e = np.concatenate(errs) * 100
        rec = dict(round=r, beta=round(beta, 3), samples=int(len(Y_)), carry_samples=n_carry,
                   mse=float(np.mean(mses[-50:])), placed=float(placed.mean()),
                   path_err_cm=float(e.mean()) if len(e) else None,
                   path_err_p95_cm=float(np.percentile(e, 95)) if len(e) else None,
                   wall_s=round(time.time() - t0))
        print(rec, flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        checkpoint.save(out, 0, (norm, pol, val), checkpoint.load_config(Path(tsrc)))
    (out / "distill_meta.json").write_text(json.dumps(vars(args), indent=1))
    print(f"saved {out}/{0:012d}")


if __name__ == "__main__":
    main()
