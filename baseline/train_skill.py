"""Train the kit baseline skill policy with PPO (brax), adapted from playground PandaPickCube.

Resumable: checkpoints go to <out>/checkpoints/<offset>/<step> at every evaluation; with --resume the
latest checkpoint is restored and only the remaining steps are run. Metrics: <out>/metrics.jsonl.

  uv run python baseline/train_skill.py --out runs/2026-12-03_skill_l1 --steps 50_000_000
  uv run python baseline/train_skill.py --out runs/2026-12-03_skill_l1 --steps 50_000_000 --resume
  uv run python baseline/train_skill.py --out runs/smoke --steps 2_000_000 --num-envs 1024 --evals 2
"""
from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path

import jax

import baseline.jax_compat  # noqa: F401  (before brax)
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import wrapper

from raise26_challenge import env_train as E


NETWORK = dict(policy_hidden_layer_sizes=(256, 256, 128), value_hidden_layer_sizes=(256, 256, 256),
               policy_obs_key="state", value_obs_key="privileged_state")   # asymmetric actor-critic
# Network architectures (--arch). "base": tries 1-52. "wide": 512-512-256 policy with LayerNorm
# after each hidden activation (brax MLP layer_norm) and a 512x3 value network, 8 Dec.
ARCHS = {
    "base": dict(policy=(256, 256, 128), value=(256, 256, 256), layer_norm=False),
    "wide": dict(policy=(512, 512, 256), value=(512, 512, 512), layer_norm=True),
}
INIT_STD = 0.25   # initial exploration std (pre-tanh); brax's default (~0.69) is far too coarse for mm placement


def dense_layers(params) -> list[str]:
    """The policy's Dense layer names (hidden_0, hidden_1, ...) in order."""
    inner = params["params"]
    return sorted((k for k in inner if k.startswith("hidden_")), key=lambda k: int(k.split("_")[-1]))


def arch_of(policy_params) -> str:
    """The ARCHS key of a saved policy (by its layer sizes and LayerNorm)."""
    inner = policy_params["params"]
    sizes = tuple(int(inner[k]["kernel"].shape[1]) for k in dense_layers(policy_params))[:-1]
    ln = any(k.startswith("LayerNorm") for k in inner)
    for name, a in ARCHS.items():
        if a["policy"] == sizes and a["layer_norm"] == ln:
            return name
    raise ValueError(f"unknown policy architecture {sizes} layer_norm={ln}")


def make_networks(obs_size, act_size, init_std: float = INIT_STD, arch: str = "base", **kw):
    """brax PPO networks whose initial policy std is ``init_std``.

    brax's tanh-normal MLP policy ignores ``init_noise_std``: the last layer outputs [loc, scale]
    with std = softplus(scale) + 0.001. We set the scale half of the last bias so the initial std
    is ``init_std``. The parameter tree is unchanged, so export_onnx.py works as before."""
    import jax
    import jax.numpy as jp
    from brax.training import networks as bnet

    a = ARCHS[arch]
    net_kw = dict(NETWORK, policy_hidden_layer_sizes=a["policy"], value_hidden_layer_sizes=a["value"])
    nets = ppo_networks.make_ppo_networks(obs_size, act_size, **net_kw, **kw)
    pn = nets.policy_network
    if a["layer_norm"]:
        pn = bnet.make_policy_network(
            nets.parametric_action_distribution.param_size, obs_size,
            preprocess_observations_fn=kw.get("preprocess_observations_fn", bnet.types.identity_observation_preprocessor),
            hidden_layer_sizes=a["policy"], activation=jax.nn.silu, obs_key="state",
            kernel_init=jax.nn.initializers.lecun_uniform(), layer_norm=True)
    raw = float(jp.log(jp.expm1(init_std - 0.001)))       # softplus^-1

    def init(key):
        params = pn.init(key)
        inner = params["params"]
        last = dense_layers(params)[-1]
        bias = inner[last]["bias"]
        inner = {**inner, last: {**inner[last], "bias": bias.at[act_size:].set(raw)}}
        return {**params, "params": inner}

    return nets.replace(policy_network=bnet.FeedForwardNetwork(init=init, apply=pn.apply))


def latest_checkpoint(ckpt_dir: Path) -> tuple[Path | None, int]:
    """Checkpoints live at <ckpt_dir>/<offset>/<step>, global step = offset + step (brax counts
    from 0 in every resumed run)."""
    found = [(int(o.name) + int(p.name), p) for o in ckpt_dir.glob("*") if o.name.isdigit()
             for p in o.glob("*") if p.name.isdigit()] if ckpt_dir.exists() else []
    return (max(found)[1], max(found)[0]) if found else (None, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=50_000_000)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--evals", type=int, default=10, help="evaluations (= checkpoints) per run")
    ap.add_argument("--max-row", type=int, default=0, help="0: bottom row (L1), 2: full wall")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", help="start from another run's checkpoint (fine-tuning); step count starts at 0")
    ap.add_argument("--init-std", type=float, default=INIT_STD)
    ap.add_argument("--entropy", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--start-probs", help="comma-separated start-state probabilities (env_train)")
    ap.add_argument("--wall-poses", type=int, help="number of wall poses (1 = default pose only)")
    ap.add_argument("--held-obs-noise", type=float, help="held-cube observation error std (m)")
    ap.add_argument("--wall-side", type=int, choices=(-1, 0, 1), help="wall poses on one side of the robot only")
    ap.add_argument("--wall-default-frac", type=float, help="share of envs kept at the default wall pose")
    ap.add_argument("--canonical-frame", action="store_true", help="observations in the wall-bearing frame")
    ap.add_argument("--mirror", action="store_true", help="walls at -y as their mirror image (skill_spec.mirror_obs)")
    ap.add_argument("--reward", help="reward weight overrides, e.g. track=4,pickup=10")
    ap.add_argument("--bank-size", type=int, help="layout bank size (env_train)")
    ap.add_argument("--path-corridor", type=float, help="end the episode when the carry leaves the path by this (m)")
    ap.add_argument("--arch", choices=sorted(ARCHS), default="base", help="network architecture (ARCHS)")
    ap.add_argument("--wall-gap", help="min,max outward spread per column of the pre-built wall (m), env_train.wall_gap")
    ap.add_argument("--path-walls", help="obstacle kind probabilities, 3 (none/low/tall wall) or 7 "
                    "(none/low/V-notch/tall/T/U/L), env_train.path_walls")
    ap.add_argument("--bank-workers", type=int, help="processes for the bank precomputation (env_train.bank_workers)")
    args = ap.parse_args()

    out = Path(args.out)
    ckpt_dir = (out / "checkpoints").resolve()
    out.mkdir(parents=True, exist_ok=True)
    restore, done_steps = latest_checkpoint(ckpt_dir) if args.resume else (None, 0)
    if restore is None and args.init_from:
        restore = Path(args.init_from).resolve()
    remaining = args.steps - done_steps
    if remaining <= 0:
        print(f"already trained {done_steps} steps"); return

    cfg = E.default_config()
    cfg.max_row = args.max_row
    if args.start_probs:
        probs = tuple(float(x) for x in args.start_probs.split(","))
        assert len(probs) == len(cfg.start_probs) and abs(sum(probs) - 1) < 1e-6, probs
        cfg.start_probs = probs
    if args.wall_poses:
        cfg.wall_poses = args.wall_poses
    if args.path_walls:
        pw = tuple(float(x) for x in args.path_walls.split(","))
        assert len(pw) in (3, 7) and abs(sum(pw) - 1) < 1e-6, pw
        cfg.path_walls = pw
    if args.bank_workers:
        cfg.bank_workers = args.bank_workers
    if args.wall_gap:
        lo, hi = (float(x) for x in args.wall_gap.split(","))
        assert 0.0 <= lo <= hi, (lo, hi)
        cfg.wall_gap = (lo, hi)
    if args.held_obs_noise is not None:
        cfg.held_obs_noise = args.held_obs_noise
    if args.wall_side is not None:
        cfg.wall_side = args.wall_side
    if args.wall_default_frac is not None:
        cfg.wall_default_frac = args.wall_default_frac
    if args.canonical_frame:
        cfg.canonical_frame = True
    if args.mirror:
        cfg.mirror = True
    if args.bank_size:
        cfg.bank_size = args.bank_size
    if args.path_corridor is not None:
        cfg.path_corridor = args.path_corridor
    for kv in (args.reward.split(",") if args.reward else []):
        k, v = kv.split("=")
        assert k in cfg.reward, k
        cfg.reward[k] = float(v)
    env = E.SingleCubeSkill(cfg)
    eval_env = E.SingleCubeSkill(cfg)
    run_cfg = dict(vars(args), resumed_from=str(restore) if restore else None, done_steps=done_steps,
                   env_config=cfg.to_dict())
    (out / f"config_{done_steps}.json").write_text(json.dumps(run_cfg, indent=1, default=str))

    log = (out / "metrics.jsonl").open("a")
    t0 = time.time()

    def progress(step, metrics):
        rec = {"step": int(step) + done_steps, "wall_s": round(time.time() - t0, 1),
               **{k: float(v) for k, v in metrics.items() if getattr(v, "ndim", 0) == 0}}
        log.write(json.dumps(rec) + "\n"); log.flush()
        keys = ("eval/episode_reward", "eval/episode_success", "eval/episode_pos_err", "eval/episode_path_err",
                "eval/episode_pickup", "eval/episode_release_event", "eval/episode_off_path", "eval/episode_obstacle",
                "eval/episode_hint", "eval/avg_episode_length")
        print(rec["step"], f"{rec['wall_s']:.0f}s", {k.split('/')[-1]: round(rec[k], 3) for k in keys if k in rec},
              flush=True)

    train = functools.partial(
        ppo.train,
        num_timesteps=remaining,
        num_evals=args.evals + 1,
        episode_length=cfg.episode_length,
        unroll_length=10,
        num_minibatches=32,
        num_updates_per_batch=8,
        discounting=0.97,
        learning_rate=args.lr,
        entropy_cost=args.entropy,
        num_envs=args.num_envs,
        batch_size=512,
        reward_scaling=0.1,
        normalize_observations=True,
        max_grad_norm=1.0,
        num_resets_per_eval=1,
        num_eval_envs=256,
        network_factory=functools.partial(make_networks, init_std=args.init_std, arch=args.arch),
        seed=args.seed + done_steps,
        save_checkpoint_path=str(ckpt_dir / str(done_steps)),
        restore_checkpoint_path=str(restore) if restore else None,
        progress_fn=progress,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        randomization_fn=env.wall_randomization if int(cfg.wall_poses) > 1 else None,
    )
    make_inference_fn, params, _ = train(environment=env, eval_env=eval_env)
    print(f"done in {time.time() - t0:.0f}s on {jax.devices()[0]}")


if __name__ == "__main__":
    main()
