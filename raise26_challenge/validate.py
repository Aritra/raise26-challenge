"""Submission checks, shared by the local tools and the official scorer.

A submission is a directory with ``policy.onnx`` and ``policy.yaml``:
  team: <name>
  members: [<name>, ...]
  recurrent: true | false
  kit: true | false      # true: per-cube skill network inside the kit pipeline (skill_spec
                         # signature); false: episode network (spec signature)
  give_up: true | false  # kit mode only, optional (default true): honour the skill's give_up flag
  approach: true | false # kit mode only, optional (default true): the kit moves the hand to 6 cm
                         # above each cube before the skill starts
  use_done: true | false # kit mode only, optional (default true): false = ignore the skill's
                         # done flag (the kit's release detection and the timeout end a skill)
  canonical_frame: true | false  # kit mode only, optional (default false): skill obs in the
                         # wall-bearing frame (skill_spec.canonicalize)
  mirror: true | false   # kit mode only, optional (default false): a wall at -y runs as its mirror
                         # image (skill_spec.mirror_obs / mirror_action)
  release_gate: true | false  # kit mode only, optional (default false): the kit keeps the fingers
                         # closed while the held cube is over the slot but still above it
  max_row: 0 | 1 | 2     # kit mode only, optional (default 2): highest wall row the skill was
                         # trained for; the kit does not attempt rows above it
  stuck_retries: 0 | 1 | 2  # kit mode only, optional (default 0): extra attempts on a cube that a
                         # skill left where it was, before the kit skips it
  row_spread: <m>        # kit mode only, optional (default 0): the kit aims wall column c at
                         # (c - 1) * row_spread along the row (a small gap between neighbours)
  placement_check: true | false  # kit mode only, optional (default true): the task planner's
                         # strict check of placed wall cubes (task_planner.CHECK_*)

Checks: files present; size <= MAX_MB; ONNX well formed; opset == OPSET; only allow-listed
operators (no custom domains); input/output names, dtypes and shapes; recurrent state pairing;
a short dry run with finite outputs.

usage: python -m raise26_challenge.validate <submission dir>
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from raise26_challenge import skill_spec
from raise26_challenge import spec

MAX_MB = 50
OPSET = 17
ALLOWED_OPS = frozenset("""
Abs Add And ArgMax ArgMin AveragePool BatchNormalization Cast Ceil Clip Concat Constant
ConstantOfShape Conv ConvTranspose Cos Div Dropout Einsum Elu Equal Erf Exp Expand Flatten Floor
GRU Gather GatherElements Gemm GlobalAveragePool GlobalMaxPool Greater GreaterOrEqual
HardSigmoid HardSwish Identity InstanceNormalization LSTM LayerNormalization LeakyRelu Less
LessOrEqual Log LogSoftmax MatMul Max MaxPool Mean Min Mod Mul Neg Not Or Pad Pow PRelu
Range Reciprocal ReduceL2 ReduceMax ReduceMean ReduceMin ReduceProd ReduceSum Relu Reshape
Resize Round Selu Shape Sigmoid Sign Sin Size Slice Softmax Softplus Softsign Split Sqrt
Squeeze Sub Sum Tanh Tile TopK Transpose Unsqueeze Where Xor
""".split())

_DT = {"float32": np.float32, "uint8": np.uint8}


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def signature(kit: bool):
    """(inputs, outputs) dicts name -> (dtype, shape, required) for the chosen mode."""
    if kit:
        return skill_spec.ONNX_INPUTS, skill_spec.ONNX_OUTPUTS
    return spec.ONNX_INPUTS, spec.ONNX_OUTPUTS


def _dims(vi):
    return tuple(d.dim_value if d.HasField("dim_value") else None for d in vi.type.tensor_type.shape.dim)


def validate(sub_dir) -> Report:
    import onnx
    from onnx import TensorProto
    rep = Report()
    sub_dir = Path(sub_dir)
    p_onnx, p_yaml = sub_dir / "policy.onnx", sub_dir / "policy.yaml"
    for p in (p_onnx, p_yaml):
        if not p.exists():
            rep.errors.append(f"missing {p.name}")
    if rep.errors:
        return rep
    try:
        meta = yaml.safe_load(p_yaml.read_text()) or {}
    except yaml.YAMLError as e:
        rep.errors.append(f"policy.yaml: {e}")
        return rep
    for k in ("team", "members", "recurrent", "kit"):
        if k not in meta:
            rep.errors.append(f"policy.yaml: missing '{k}'")
    kit = bool(meta.get("kit", False))
    size_mb = p_onnx.stat().st_size / 2**20
    if size_mb > MAX_MB:
        rep.errors.append(f"policy.onnx is {size_mb:.1f} MB (max {MAX_MB})")
    try:
        model = onnx.load(str(p_onnx))
        onnx.checker.check_model(model)
    except Exception as e:          # noqa: BLE001 - any load/check failure is a validation error
        rep.errors.append(f"policy.onnx does not load: {e}")
        return rep
    for o in model.opset_import:
        if o.domain in ("", "ai.onnx"):
            if o.version != OPSET:
                rep.errors.append(f"opset {o.version}, required {OPSET}")
        else:
            rep.errors.append(f"custom operator domain '{o.domain}'")

    def walk(g):
        for n in g.node:
            yield n
            for a in n.attribute:
                if a.g is not None and len(a.g.node):
                    yield from walk(a.g)
    bad = sorted({n.op_type for n in walk(model.graph) if n.domain not in ("", "ai.onnx") or n.op_type not in ALLOWED_OPS})
    if bad:
        rep.errors.append(f"operators not allowed: {bad}")

    ins_spec, outs_spec = signature(kit)
    inits = {i.name for i in model.graph.initializer}
    ins = {i.name: i for i in model.graph.input if i.name not in inits}
    outs = {o.name: o for o in model.graph.output}
    np_type = {TensorProto.FLOAT: "float32", TensorProto.UINT8: "uint8"}
    for name, vi in ins.items():
        if name not in ins_spec:
            rep.errors.append(f"unknown input '{name}' (allowed: {sorted(ins_spec)})")
            continue
        dt, shape, _ = ins_spec[name]
        if np_type.get(vi.type.tensor_type.elem_type) != dt:
            rep.errors.append(f"input '{name}' must be {dt}")
        got = _dims(vi)
        if len(got) != len(shape) or any(s is not None and g is not None and g != s for g, s in zip(got, shape)):
            rep.errors.append(f"input '{name}' shape {got}, expected {shape}")
    for name, (dt, shape, req) in ins_spec.items():
        if req and name not in ins:
            rep.errors.append(f"missing required input '{name}'")
    if not kit and not {"images", "proprio"} & set(ins):
        rep.errors.append("the network reads neither 'images' nor 'proprio'")
    for name, (dt, shape, req) in outs_spec.items():
        if req and name not in outs:
            rep.errors.append(f"missing required output '{name}'")
    for name in outs:
        if name not in outs_spec:
            rep.warnings.append(f"extra output '{name}' is ignored")
    if ("state_in" in ins) != ("state_out" in outs):
        rep.errors.append("state_in and state_out must come together")
    if "state_in" in ins:
        r = _dims(ins["state_in"])[1]
        if r is None or r > spec.MAX_STATE:
            rep.errors.append(f"state size must be fixed and <= {spec.MAX_STATE}")
    if bool(meta.get("recurrent", False)) != ("state_in" in ins):
        rep.errors.append("policy.yaml 'recurrent' does not match the network's state inputs")
    if rep.errors:
        return rep

    # dry run
    try:
        from raise26_challenge.runner import _Net
        net = _Net(p_onnx)
        rng = np.random.default_rng(0)
        for _ in range(3):
            feed = {}
            for name, (dt, shape, _) in ins_spec.items():
                if name in ins and name != "state_in":
                    feed[name] = (rng.integers(0, 256, shape) if dt == "uint8" else rng.normal(size=shape)).astype(_DT[dt])
            out = net.run(feed)
            for name, (dt, shape, req) in outs_spec.items():
                if name in out and name != "state_out":
                    v = np.asarray(out[name])
                    if v.shape != shape:
                        rep.errors.append(f"output '{name}' has shape {v.shape}, expected {shape}")
                    if not np.all(np.isfinite(v)):
                        rep.errors.append(f"output '{name}' is not finite")
            if rep.errors:
                break
    except Exception as e:          # noqa: BLE001
        rep.errors.append(f"dry run failed: {e}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", type=Path)
    r = validate(ap.parse_args().submission)
    for w in r.warnings:
        print("warning:", w)
    print("OK" if r.ok else "INVALID:\n  " + "\n  ".join(r.errors))
    raise SystemExit(0 if r.ok else 1)


if __name__ == "__main__":
    main()
