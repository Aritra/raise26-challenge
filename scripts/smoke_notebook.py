"""Run notebooks/student_colab.ipynb headless outside Colab (smoke test before Colab testing).

Colab-only lines are replaced: `!git clone`, `!pip install/uninstall`, the Drive mount and `%cd`. Other
`!cmd` lines run through subprocess (with {var} substitution). `--skip-train` leaves out the PPO
cells (section 5.2 and the route-B export). Images/videos are not displayed.

usage: MUJOCO_GL=egl python scripts/smoke_notebook.py --pretrained <submission dir> [--ckpt <dir>]
       [--skip-train] [--work <dir>]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def to_python(nb, args, work: Path) -> str:
    out = ["import subprocess, os, sys, mediapy",
           "mediapy.show_images = lambda *a, **k: None",
           "mediapy.show_video = lambda *a, **k: None",
           "import matplotlib; matplotlib.use('Agg')",
           "def _sh(cmd):",
           "    print('$', cmd); r = subprocess.run(cmd, shell=True, cwd=KIT_DIR)",
           "    assert r.returncode == 0, cmd"]
    for i, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        src = "".join(cell["source"])
        if args.skip_train and ("train_skill.py" in src or "metrics.jsonl" in src or "export_onnx.py" in src):
            out.append(f"print('--- cell {i}: skipped (training)')")
            continue
        lines = []
        cont = ""
        for ln in src.splitlines():
            if cont:
                ln = cont + " " + ln.strip(); cont = ""
            if ln.rstrip().endswith("\\"):
                cont = ln.rstrip()[:-1]; continue
            s = ln.strip(); ind = ln[:len(ln) - len(ln.lstrip())]
            if "git clone" in s or "pip install" in s or "pip uninstall" in s or s.startswith("%cd") or "nvidia-smi" in s:
                lines.append(ind + "pass")
            elif "drive.mount" in s or "google.colab" in s:
                lines.append(ind + "pass")
            elif s.startswith('DRIVE = "/content'):
                lines.append(ind + f"DRIVE = {str(work)!r}")
            elif s.startswith("LIVE_VIDEOS ="):
                lines.append(ind + "LIVE_VIDEOS = True   # smoke: exercise the live recording path")
            elif s.startswith("KIT_DIR ="):
                lines.append(ind + f"KIT_DIR = {str(ROOT)!r}")
            elif s.startswith("PRETRAINED_SUB ="):
                lines.append(ind + f"PRETRAINED_SUB = {args.pretrained!r}")
            elif s.startswith("PRETRAINED_CKPT ="):
                lines.append(ind + f"PRETRAINED_CKPT = {args.ckpt!r}")
            elif s.startswith("out = f\"/content/"):
                lines.append(ind + s.replace('"/content/', f'"{work}/'))
            elif s.startswith("!"):
                cmd = re.sub(r"\{(\w+)\}", r"{\1}", s[1:])
                lines.append(ind + f"_sh(f{cmd!r})")
            else:
                lines.append(ln)
        out.append(f"print('--- cell {i}')")
        out.extend(lines)
    return "\n".join(out) + "\nprint('NOTEBOOK OK')\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", type=Path, default=ROOT / "notebooks" / "student_colab.ipynb")
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--work", type=Path)
    args = ap.parse_args()
    work = args.work or Path(tempfile.mkdtemp(prefix="nb_smoke_"))
    work.mkdir(parents=True, exist_ok=True)
    code = to_python(json.loads(args.notebook.read_text()), args, work)
    (work / "notebook.py").write_text(code)
    print("work dir", work)
    exec(compile(code, str(work / "notebook.py"), "exec"), {"__name__": "__main__"})


if __name__ == "__main__":
    sys.exit(main())
