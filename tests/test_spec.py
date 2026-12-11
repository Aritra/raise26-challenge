"""Team submission interface (episode level): layout, robot readings, a minimal ONNX policy."""
import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from raise26_challenge import scene as S
from raise26_challenge import skill_spec
from raise26_challenge import spec


def _proprio():
    m = S.load_model()
    d = mujoco.MjData(m)
    S.reset_home(m, d, "perceive")
    mujoco.mj_forward(m, d)
    p = spec.robot_parts(m, d)
    p.update(joint_target=d.ctrl[:7].copy(), prev_action=np.zeros(spec.ACT_SIZE), episode_time=0.0)
    return p


def test_layout_is_contiguous_and_sized():
    assert sum(f.size for f in spec.PROPRIO_FIELDS) == spec.PROPRIO_SIZE == 48
    assert len({f.name for f in spec.PROPRIO_FIELDS}) == len(spec.PROPRIO_FIELDS)
    assert spec.CAMERAS == ("birdseye",) + S.CORNER_CAMERAS     # all exist in the scene
    assert set(spec.CAMERAS) <= set(S.CAMERAS)
    # the kit baseline's skill interface shares timing, action decoding and joint ranges
    assert skill_spec.decode_action is spec.decode_action
    assert skill_spec.CTRL_DT == spec.CTRL_DT and skill_spec.ACT_SIZE == spec.ACT_SIZE


def test_no_ground_truth_or_wall_pose_in_proprio():
    names = {f.name for f in spec.PROPRIO_FIELDS}
    assert not names & {"cube_pos", "target_pos", "waypoints", "neighbours"}


def test_build_proprio_roundtrip():
    p = _proprio()
    v = spec.build_proprio(**p)
    assert v.dtype == np.float32 and v.shape == (spec.PROPRIO_SIZE,)
    assert spec.proprio_field(v, "joint_pos") == pytest.approx(p["joint_pos"], abs=1e-6)
    assert spec.proprio_field(v, "gripper").shape == (2,)
    with pytest.raises(KeyError):
        spec.build_proprio(**{k: x for k, x in p.items() if k != "joint_torque"})
    with pytest.raises(KeyError):
        spec.build_proprio(**p, cube_pos=[0, 0, 0])


def test_episode_onnx_policy_runs():
    """A minimal ONNX graph with the published signature (images + proprio) runs."""
    W = np.zeros((spec.PROPRIO_SIZE, spec.ACT_SIZE + 1), np.float32)
    g = helper.make_graph(
        [helper.make_node("Cast", ["images"], ["imf"], to=TensorProto.FLOAT),
         helper.make_node("ReduceMean", ["imf"], ["im"], keepdims=0),
         helper.make_node("MatMul", ["proprio", "W"], ["y"]),
         helper.make_node("Mul", ["y", "im"], ["y2"]),
         helper.make_node("Tanh", ["y2"], ["t"]),
         helper.make_node("Split", ["t", "split"], ["action", "finished"], axis=1)],
        "policy",
        [helper.make_tensor_value_info("images", TensorProto.UINT8,
                                       [1, len(spec.CAMERAS), spec.IMG_H, spec.IMG_W, 3]),
         helper.make_tensor_value_info("proprio", TensorProto.FLOAT, [1, spec.PROPRIO_SIZE])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, spec.ACT_SIZE]),
         helper.make_tensor_value_info("finished", TensorProto.FLOAT, [1, 1])],
        [numpy_helper.from_array(W, "W"),
         numpy_helper.from_array(np.array([spec.ACT_SIZE, 1], np.int64), "split")])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    assert {i.name for i in sess.get_inputs()} <= set(spec.ONNX_INPUTS)
    imgs = np.zeros((1, len(spec.CAMERAS), spec.IMG_H, spec.IMG_W, 3), np.uint8)
    a, f = sess.run(["action", "finished"], {"images": imgs, "proprio": spec.build_proprio(**_proprio())[None]})
    assert a.shape == (1, spec.ACT_SIZE) and f.shape == (1, 1)
    assert spec.decode_finished(f) is False
