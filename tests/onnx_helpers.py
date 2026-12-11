"""Tiny ONNX policies for tests (opset 17)."""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from raise26_challenge import skill_spec, spec

F = TensorProto.FLOAT


def _save(nodes, ins, outs, inits, path):
    g = helper.make_graph(nodes, "policy", ins, outs, inits)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def episode_counter(path, finish_after: int = 5):
    """Episode signature: zero action; recurrent step counter; finished after `finish_after` steps."""
    _save([helper.make_node("MatMul", ["proprio", "W"], ["action"]),
           helper.make_node("Add", ["state_in", "one"], ["state_out"]),
           helper.make_node("Sub", ["state_in", "k"], ["finished"])],
          [helper.make_tensor_value_info("proprio", F, [1, spec.PROPRIO_SIZE]),
           helper.make_tensor_value_info("state_in", F, [1, 1])],
          [helper.make_tensor_value_info("action", F, [1, spec.ACT_SIZE]),
           helper.make_tensor_value_info("finished", F, [1, 1]),
           helper.make_tensor_value_info("state_out", F, [1, 1])],
          [numpy_helper.from_array(np.zeros((spec.PROPRIO_SIZE, spec.ACT_SIZE), np.float32), "W"),
           numpy_helper.from_array(np.ones((1, 1), np.float32), "one"),
           numpy_helper.from_array(np.full((1, 1), finish_after - 0.5, np.float32), "k")], path)


def skill_constant(path, flags=(1.0, -1.0), obs_size=None):
    """Skill signature: zero action, constant flags logits (obs_size: e.g. OBS_SIZE_V01)."""
    n = obs_size or skill_spec.OBS_SIZE
    W = np.zeros((n, skill_spec.ACT_SIZE), np.float32)
    _save([helper.make_node("MatMul", ["obs", "W"], ["action"]),
           helper.make_node("MatMul", ["obs", "Z"], ["z"]),
           helper.make_node("Add", ["z", "f"], ["flags"])],
          [helper.make_tensor_value_info("obs", F, [1, n])],
          [helper.make_tensor_value_info("action", F, [1, skill_spec.ACT_SIZE]),
           helper.make_tensor_value_info("flags", F, [1, 2])],
          [numpy_helper.from_array(W, "W"),
           numpy_helper.from_array(np.zeros((n, 2), np.float32), "Z"),
           numpy_helper.from_array(np.array([flags], np.float32), "f")], path)


def write_yaml(d, kit=False, recurrent=False):
    (d / "policy.yaml").write_text(f"team: test\nmembers: [a, b]\nrecurrent: {str(recurrent).lower()}\n"
                                   f"kit: {str(kit).lower()}\n")
