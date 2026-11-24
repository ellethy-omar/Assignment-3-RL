"""Generate the Kaggle notebooks in notebooks/ from the .py sources.

The .py files stay the single source of truth: each notebook embeds them with
%%writefile cells, so a notebook is self-contained (no dataset upload needed).
Re-run this script after editing any .py file:

    python build_notebooks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "notebooks"
TRAIN_SOURCES = ["configs.py", "dqn.py", "train.py", "run_experiments.py", "make_figures.py"]
ENVS = {"CartPole-v1": "1_CartPole", "Acrobot-v1": "2_Acrobot", "MountainCar-v0": "3_MountainCar"}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def writefile_cells(files):
    cells = [md("## Source code\nThese cells write the project's Python files into the working directory "
                "(identical to the files in the GitHub repo).")]
    for f in files:
        cells.append(code(f"%%writefile {f}\n" + (ROOT / f).read_text(encoding="utf-8")))
    return cells


def notebook(cells):
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


INSTALL = '''
# Kaggle images already ship PyTorch; add/upgrade the rest.
# moviepy>=2.1 is required: Kaggle's preinstalled moviepy 1.0.3 is broken with the current
# `decorator` package (RecordVideo then crashes with "must be real number, not NoneType").
!pip install -q -U wandb "gymnasium[classic-control]>=1.0" "moviepy>=2.1" python-dotenv
'''

# Fail fast: check the installed versions and write a short test video BEFORE hours of training.
CHECK = '''
sh("-c", """
from importlib.metadata import version
import pathlib, tempfile
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
print({p: version(p) for p in ("gymnasium", "moviepy", "decorator", "torch", "wandb")})
d = tempfile.mkdtemp()
env = RecordVideo(gym.make("CartPole-v1", render_mode="rgb_array"), d, episode_trigger=lambda ep: True)
env.reset(seed=0)
for _ in range(20):
    env.step(env.action_space.sample())
env.close()
mp4 = list(pathlib.Path(d).glob("*.mp4"))
assert mp4, "RecordVideo wrote no file"
print("video check OK:", mp4[0].name, mp4[0].stat().st_size, "bytes")
""")
'''

# Helper used instead of "!python ..." so paths with spaces/non-ASCII characters
# work everywhere, output streams live, and a failed phase stops the notebook.
SH = '''
import os, sys, subprocess
from pathlib import Path

def sh(*args):
    """Run a project script with this kernel's Python, streaming its output live."""
    p = subprocess.Popen([sys.executable, *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
    for line in p.stdout:
        print(line, end="")
    if p.wait():
        raise RuntimeError(f"{args[0]} failed (exit code {p.returncode}), see the output above. "
                           "Re-running the cell resumes: finished runs are skipped.")

# Work in /kaggle/working: everything written there becomes the notebook's Output.
WORK = "/kaggle/working" if Path("/kaggle/working").is_dir() else os.getcwd()
os.chdir(WORK)
'''

SETUP = SH + '''
if USE_WANDB:
    try:  # on Kaggle: read the key from Kaggle Secrets (never hard-code it)
        from kaggle_secrets import UserSecretsClient
        os.environ["WEIGHTS_BIASES_API_KEY"] = UserSecretsClient().get_secret("WEIGHTS_BIASES_API_KEY")
    except ImportError:  # running locally: train.py reads it from .env
        pass
    except Exception as e:
        raise RuntimeError("Add a Kaggle Secret named WEIGHTS_BIASES_API_KEY "
                           "(Add-ons -> Secrets) and tick it for this notebook.") from e

COMMON_ARGS = ["--envs", ENV_ID, "--seeds", *SEEDS] + ([] if USE_WANDB else ["--no-wandb"])
print("working dir:", WORK, "| CPU cores:", os.cpu_count())
'''

SHOW = '''
from glob import glob
from IPython.display import Markdown, Image, Video, display

display(Markdown(Path("results/tables.md").read_text(encoding="utf-8")))
for f in sorted(glob("figures/*.png")):
    print(f)
    display(Image(f))
for v in sorted(glob("videos/*/*.mp4")):
    print(v)
    display(Video(v, embed=True, width=420))
'''


def env_notebook(env_id):
    cells = [
        md(f"""
# Assignment 3 – DQN / DDQN on **{env_id}**
CMPS458 Reinforcement Learning. This notebook trains, tests and records DQN and DDQN agents on `{env_id}`
and logs every run to Weights & Biases (project `cmps458-assignment3-dqn`).

**Before running** (see README for details):
1. *Settings → Internet → On* (needed for `pip` and W&B).
2. *Add-ons → Secrets*: add `WEIGHTS_BIASES_API_KEY` and tick it for this notebook.
3. Accelerator: **None (CPU)**. The networks are tiny, so a GPU does not help (see README).
4. Run with **Save Version → Save & Run All (Commit)** so it keeps going after you close the tab.

Phases: ① baseline DQN vs DDQN → ② hyper-parameter sweep (DDQN) → ③ best setup → ④ figures, tables, videos.
Re-running skips runs that already finished.
"""),
        code(f'''
# ---------------- settings ----------------
ENV_ID = "{env_id}"
SEEDS = [0, 1, 2]     # 3 seeds gives mean ± spread. [0] = ~3x faster but noisier conclusions
USE_WANDB = True      # log to Weights & Biases (needs the Kaggle Secret)
RUN_SWEEP = True      # phase 2 + 3 (hyper-parameter sweep); the longest part
'''),
        code(INSTALL),
        code(SETUP),
        md("Video check: if this cell fails, see *Video troubleshooting* in the README before training."),
        code(CHECK),
        *writefile_cells(TRAIN_SOURCES),
        md("## ① Baseline: DQN vs DDQN\nSame hyper-parameters, only the TD target differs. "
           "Seed 0 also records a video of the first test episode."),
        code('sh("run_experiments.py", "baseline", *COMMON_ARGS)'),
        md("## ② Hyper-parameter sweep (DDQN)\nOne factor at a time: each of the 5 hyper-parameters is set "
           "lower and higher than the baseline while the others stay fixed."),
        code('''
if RUN_SWEEP:
    sh("run_experiments.py", "ablation", *COMMON_ARGS)
'''),
        md("## ③ Best setup\n`make_figures.py` picks, per hyper-parameter, the value with the best test score "
           "(ties → faster solving → baseline) and writes `results/best_setup.json`; then DQN and DDQN are "
           "retrained with it."),
        code('''
if RUN_SWEEP:
    sh("make_figures.py")
    print(Path("results/best_setup.json").read_text())
    sh("run_experiments.py", "best", *COMMON_ARGS)
'''),
        md("## ④ Results"),
        code('sh("make_figures.py")'),
        code(SHOW),
    ]
    return notebook(cells)


def report_notebook():
    cells = [
        md("""
# Assignment 3 – combined results (all 3 environments)
Merges the outputs of the three training notebooks and builds the final figures and tables for the report.

**Before running:** *Add Input → Your Work (Notebooks)* and add the three notebooks
`A3_1_CartPole`, `A3_2_Acrobot`, `A3_3_MountainCar` (after each has finished a *Save & Run All*).
No Internet, secret or GPU needed.
"""),
        code(SH),
        *writefile_cells(["configs.py", "make_figures.py"]),
        md("## Merge the three notebooks' outputs"),
        code('''
import shutil
INPUT = Path("/kaggle/input")
n_runs = n_vids = 0
for summary in INPUT.rglob("results/*/*/summary.json"):
    run_dir = summary.parent
    dst = Path("results") / run_dir.parent.name / run_dir.name
    if not dst.exists():
        shutil.copytree(run_dir, dst)
        n_runs += 1
for mp4 in INPUT.rglob("videos/*/*.mp4"):
    dst = Path("videos") / mp4.parent.name / mp4.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(mp4, dst)
    n_vids += 1
print(f"merged {n_runs} runs and {n_vids} videos")
assert n_runs, "No results found: add the three training notebooks as inputs (Add Input -> Your Work)."
'''),
        md("## Figures and tables"),
        code('sh("make_figures.py")'),
        code(SHOW),
    ]
    return notebook(cells)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for env_id, slug in ENVS.items():
        (OUT / f"A3_{slug}.ipynb").write_text(json.dumps(env_notebook(env_id), indent=1), encoding="utf-8")
    (OUT / "A3_4_Report.ipynb").write_text(json.dumps(report_notebook(), indent=1), encoding="utf-8")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
