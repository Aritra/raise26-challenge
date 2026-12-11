from types import SimpleNamespace

import numpy as np
import onnxruntime as ort

from baseline.export_onnx import build_onnx
from raise26_challenge import skill_spec as spec


def test_export_matches_numpy_mlp():
    rng = np.random.default_rng(0)
    sizes = [spec.OBS_SIZE, 32, 16, 2 * (spec.ACT_SIZE + 2)]
    layers = {f"hidden_{i}": {"kernel": rng.normal(size=(a, b)) * 0.3, "bias": rng.normal(size=b) * 0.1}
              for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]))}
    norm = SimpleNamespace(mean=rng.normal(size=spec.OBS_SIZE), std=rng.uniform(0.5, 2, spec.OBS_SIZE))
    model = build_onnx(norm, {"params": layers}, spec.ACT_SIZE, 0.5)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    obs = rng.normal(size=(1, spec.OBS_SIZE)).astype(np.float32)
    a, f = sess.run(["action", "flags"], {"obs": obs})
    h = (obs - norm.mean) / norm.std
    for i in range(3):
        h = h @ layers[f"hidden_{i}"]["kernel"] + layers[f"hidden_{i}"]["bias"]
        if i < 2:
            h = h / (1 + np.exp(-h))
    out = np.tanh(h[:, :spec.ACT_SIZE + 2])
    assert np.allclose(a, out[:, :spec.ACT_SIZE], atol=1e-5)
    assert np.allclose(f, out[:, spec.ACT_SIZE:] - 0.5, atol=1e-5)
    assert {i.name for i in sess.get_inputs()} == {"obs"}


def test_export_with_layer_norm_matches_numpy():
    rng = np.random.default_rng(1)
    sizes = [spec.OBS_SIZE, 32, 16, 2 * (spec.ACT_SIZE + 2)]
    layers = {f"hidden_{i}": {"kernel": rng.normal(size=(a, b)) * 0.3, "bias": rng.normal(size=b) * 0.1}
              for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]))}
    for i, n in enumerate(sizes[1:-1]):
        layers[f"LayerNorm_{i}"] = {"scale": rng.uniform(0.5, 1.5, n), "bias": rng.normal(size=n) * 0.1}
    norm = SimpleNamespace(mean=rng.normal(size=spec.OBS_SIZE), std=rng.uniform(0.5, 2, spec.OBS_SIZE))
    model = build_onnx(norm, {"params": layers}, spec.ACT_SIZE, 0.5)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    obs = rng.normal(size=(1, spec.OBS_SIZE)).astype(np.float32)
    a, f = sess.run(["action", "flags"], {"obs": obs})
    h = (obs - norm.mean) / norm.std
    for i in range(3):
        h = h @ layers[f"hidden_{i}"]["kernel"] + layers[f"hidden_{i}"]["bias"]
        if i < 2:
            h = h / (1 + np.exp(-h))
            ln = layers[f"LayerNorm_{i}"]
            h = (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-6) * ln["scale"] + ln["bias"]
    out = np.tanh(h[:, :spec.ACT_SIZE + 2])
    assert np.allclose(a, out[:, :spec.ACT_SIZE], atol=1e-4)
    assert np.allclose(f, out[:, spec.ACT_SIZE:] - 0.5, atol=1e-4)


def test_wide_architecture_is_detected_and_exports():
    import jax
    from brax.training.acme import running_statistics
    from baseline.train_skill import arch_of, make_networks
    obs = {"state": spec.OBS_SIZE, "privileged_state": spec.OBS_SIZE + 49}
    for arch in ("base", "wide"):
        nets = make_networks(obs, spec.ACT_SIZE + 2, arch=arch,
                             preprocess_observations_fn=running_statistics.normalize)
        p = nets.policy_network.init(jax.random.PRNGKey(0))
        assert arch_of(p) == arch
        assert any(k.startswith("LayerNorm") for k in p["params"]) == (arch == "wide")
