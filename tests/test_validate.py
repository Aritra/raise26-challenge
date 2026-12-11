import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from raise26_challenge import spec, validate as V
from tests import onnx_helpers as H


def test_episode_policy_passes(tmp_path):
    H.episode_counter(tmp_path / "policy.onnx")
    H.write_yaml(tmp_path, kit=False, recurrent=True)
    r = V.validate(tmp_path)
    assert r.ok, r.errors


def test_kit_skill_passes(tmp_path):
    H.skill_constant(tmp_path / "policy.onnx")
    H.write_yaml(tmp_path, kit=True)
    assert V.validate(tmp_path).ok


def test_mode_mismatch_and_recurrent_flag_fail(tmp_path):
    H.skill_constant(tmp_path / "policy.onnx")
    H.write_yaml(tmp_path, kit=False)                     # skill net declared as episode net
    errs = " ".join(V.validate(tmp_path).errors)
    assert "unknown input 'obs'" in errs and "missing required output 'finished'" in errs
    H.episode_counter(tmp_path / "policy.onnx")
    H.write_yaml(tmp_path, kit=False, recurrent=False)
    assert "recurrent" in " ".join(V.validate(tmp_path).errors)


def test_disallowed_op_and_missing_files(tmp_path):
    assert "missing policy.onnx" in V.validate(tmp_path).errors
    g = helper.make_graph(
        [helper.make_node("MatMul", ["proprio", "W"], ["y"]),
         helper.make_node("NonMaxSuppression", ["y", "y"], ["n"]),
         helper.make_node("Identity", ["y"], ["action"]),
         helper.make_node("ReduceMean", ["y"], ["finished"], keepdims=1)],
        "p", [helper.make_tensor_value_info("proprio", TensorProto.FLOAT, [1, spec.PROPRIO_SIZE])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, spec.ACT_SIZE]),
         helper.make_tensor_value_info("finished", TensorProto.FLOAT, [1, 1])],
        [numpy_helper.from_array(np.zeros((spec.PROPRIO_SIZE, spec.ACT_SIZE), np.float32), "W")])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), str(tmp_path / "policy.onnx"))
    H.write_yaml(tmp_path)
    errs = " ".join(V.validate(tmp_path).errors)
    assert "NonMaxSuppression" in errs or "does not load" in errs
