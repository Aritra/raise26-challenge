"""Export a brax PPO skill checkpoint to ONNX with the spec.py signature (state-only policy).

The graph is built directly with onnx.helper (no torch): observation normalisation, the MLP
(swish), the deterministic tanh action, split into ``action`` [1, 8] and ``flags`` [1, 2]
(flag logit = tanh output - env flag_threshold). The export is checked against brax's own
deterministic inference function on random and real observations.

  uv run python baseline/export_onnx.py runs/2026-12-03_skill_l1/checkpoints/0/000100000000 \
      --out runs/2026-12-03_skill_l1/policy.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from raise26_challenge import skill_spec as spec

OPSET = 17


def _np(x):
    return np.asarray(x, np.float32)


def build_onnx(normalizer, policy_params, act_size: int, flag_threshold: float) -> onnx.ModelProto:
    m, sd = normalizer.mean, normalizer.std
    if isinstance(m, dict):            # asymmetric actor-critic: the policy reads "state"
        m, sd = m["state"], sd["state"]
    mean = _np(m).reshape(1, -1)
    std = _np(sd).reshape(1, -1)
    layers = policy_params["params"]
    names = sorted((k for k in layers if k.startswith("hidden_")), key=lambda k: int(k.split("_")[-1]))
    # brax MLP with layer_norm: LayerNorm_i after the i-th hidden activation (flax epsilon 1e-6)
    norms = sorted((k for k in layers if k.startswith("LayerNorm")), key=lambda k: int(k.split("_")[-1]))
    inits = [numpy_helper.from_array(mean, "obs_mean"), numpy_helper.from_array(std, "obs_std")]
    nodes = [helper.make_node("Sub", ["obs", "obs_mean"], ["x0c"]),
             helper.make_node("Div", ["x0c", "obs_std"], ["h0"])]
    h = "h0"
    for i, name in enumerate(names):
        W, b = _np(layers[name]["kernel"]), _np(layers[name]["bias"])
        inits += [numpy_helper.from_array(W, f"W{i}"), numpy_helper.from_array(b, f"b{i}")]
        nodes += [helper.make_node("MatMul", [h, f"W{i}"], [f"m{i}"]),
                  helper.make_node("Add", [f"m{i}", f"b{i}"], [f"z{i}"])]
        if i < len(names) - 1:          # swish(x) = x * sigmoid(x)
            nodes += [helper.make_node("Sigmoid", [f"z{i}"], [f"s{i}"]),
                      helper.make_node("Mul", [f"z{i}", f"s{i}"], [f"h{i + 1}"])]
            h = f"h{i + 1}"
            if norms:
                ln = layers[norms[i]]
                inits += [numpy_helper.from_array(_np(ln["scale"]), f"ln_g{i}"),
                          numpy_helper.from_array(_np(ln["bias"]), f"ln_b{i}")]
                nodes += [helper.make_node("LayerNormalization", [h, f"ln_g{i}", f"ln_b{i}"],
                                           [f"hn{i + 1}"], axis=-1, epsilon=1e-6)]
                h = f"hn{i + 1}"
        else:
            h = f"z{i}"
    n_out = act_size + 2
    inits += [numpy_helper.from_array(np.array([0], np.int64), "s_start"),
              numpy_helper.from_array(np.array([n_out], np.int64), "s_end"),
              numpy_helper.from_array(np.array([1], np.int64), "s_axis"),
              numpy_helper.from_array(np.array([act_size, 2], np.int64), "split"),
              numpy_helper.from_array(np.full((1, 2), flag_threshold, np.float32), "flag_th")]
    nodes += [helper.make_node("Slice", [h, "s_start", "s_end", "s_axis"], ["loc"]),
              helper.make_node("Tanh", ["loc"], ["a"]),
              helper.make_node("Split", ["a", "split"], ["action", "flags_raw"], axis=1),
              helper.make_node("Sub", ["flags_raw", "flag_th"], ["flags"])]
    graph = helper.make_graph(
        nodes, "raise26_skill",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, spec.OBS_SIZE])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, act_size]),
         helper.make_tensor_value_info("flags", TensorProto.FLOAT, [1, 2])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)],
                              producer_name="raise26 baseline/export_onnx.py")
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import baseline.jax_compat  # noqa: F401
    import jax
    import onnxruntime as ort
    from brax.training.agents.ppo import checkpoint

    from raise26_challenge import env_train as E

    args.checkpoint = str(Path(args.checkpoint).resolve())   # orbax needs absolute paths
    params = checkpoint.load(args.checkpoint)
    cfg = E.default_config()
    model = build_onnx(params[0], params[1], spec.ACT_SIZE, cfg.flag_threshold)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.out)

    # check against brax's deterministic policy (network rebuilt with the training settings;
    # brax 0.14.2 checkpoint.load_policy fails on its own saved config)
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    from baseline.train_skill import arch_of, make_networks
    env = E.SingleCubeSkill(cfg)
    obs_size = jax.tree_util.tree_map(lambda x: x, env.observation_size)
    nets = make_networks(obs_size, env.action_size, arch=arch_of(params[1]),
                         preprocess_observations_fn=running_statistics.normalize)
    policy = ppo_networks.make_inference_fn(nets)(params[:2], deterministic=True)
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    s_obs = state.obs["state"] if isinstance(state.obs, dict) else state.obs
    obs = [np.asarray(s_obs)] + list(np.random.default_rng(0).normal(size=(16, spec.OBS_SIZE)))
    priv = (np.zeros((1,) + tuple(env.observation_size["privileged_state"]), np.float32)
            if isinstance(state.obs, dict) else None)
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    err = 0.0
    for o in obs:
        o = np.asarray(o, np.float32)
        inp = {"state": o[None], "privileged_state": priv} if priv is not None else o[None]
        ref = np.asarray(policy(inp, jax.random.PRNGKey(0))[0])[0]
        a, f = sess.run(["action", "flags"], {"obs": o[None]})
        err = max(err, np.abs(np.concatenate([a[0], f[0] + cfg.flag_threshold]) - ref).max())
    size = Path(args.out).stat().st_size
    print(f"wrote {args.out} ({size / 1e6:.2f} MB, opset {OPSET}); max |onnx - brax| = {err:.2e}")
    assert err < 1e-4, "ONNX export does not match the brax policy"


if __name__ == "__main__":
    main()
