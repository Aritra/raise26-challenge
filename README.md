# RAISE'26 Tricolour Wall Challenge

A simulated Franka Panda arm stacks nine cubes into a 3 x 3 wall shaped like the Indian
tricolour, guided only by five camera feeds, around obstacles. This repository is the student
kit: the MuJoCo scene, perception and planners, the training environment, a pretrained baseline,
the local scorer and validator, and the Colab notebook.

- **Challenge page:** https://aritra.github.io/raise26-challenge-page/
- **Start here:** [open the notebook in Colab](https://colab.research.google.com/github/Aritra/raise26-challenge/blob/main/notebooks/student_colab.ipynb)
- **Kit tour:** [kit/README.md](kit/README.md)
- **Rules and scoring:** [kit/RULES.md](kit/RULES.md)

## Quick start (local)

```bash
git clone https://github.com/Aritra/raise26-challenge.git
cd raise26-challenge
pip install -r requirements.txt          # Python 3.13; NVIDIA GPU for training
export MUJOCO_GL=egl                      # headless rendering

python -m raise26_challenge.suite kit/pretrained/submission --scenes practice --out runs/baseline --jobs 8
python -m raise26_challenge.validate kit/pretrained/submission
```

## Layout

| path | what |
| --- | --- |
| `raise26_challenge/` | scene, cameras and calibration, perception, planners, runner, metrics, scorer, validator |
| `baseline/` | PPO training (`train_skill.py`) and ONNX export (`export_onnx.py`) |
| `kit/pretrained/` | the pretrained baseline: checkpoint and a ready submission |
| `notebooks/student_colab.ipynb` | the student notebook |
| `scripts/` | rendering and calibration helpers |
| `tests/` | kit tests (`pytest`) |
| `index.html`, `media/` | the challenge page |

Questions: open an issue on this repository.
