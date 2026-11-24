"""Launch the experiment grid as parallel subprocesses (one CPU core each).

    python run_experiments.py baseline   # DQN vs DDQN, every env x seed (seed 0 records a video)
    python run_experiments.py ablation   # one-factor-at-a-time sweep of the 5 hyper-parameters (DDQN)
    python run_experiments.py best       # best setup found by the sweep (results/best_setup.json,
                                         # written by make_figures.py)
Options
    --envs CartPole-v1 ...   restrict to some environments (default: all three)
    --seeds 0 1 2            seeds to run (default: 0 1 2)
    --workers N              parallel runs (default: number of CPU cores)
    --no-wandb               do not log to Weights & Biases

Runs whose results/<group>/<run>/summary.json already exists are skipped, so a
crashed / timed-out session can simply be re-run and it continues where it stopped.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from configs import ABLATION, ENV_CONFIGS

ROOT = Path(__file__).parent
FLAG = {"gamma": "--gamma", "eps_decay": "--eps-decay", "lr": "--lr",
        "buffer_size": "--buffer-size", "batch_size": "--batch-size"}


def run_name(env, algo, tag, seed):  # must match train.py
    return f"{env.split('-')[0]}-{algo}-{tag}-s{seed}"


def jobs(phase, envs, seeds):
    """Yield (group, run_name, train.py args)."""
    if phase == "baseline":
        for env in envs:
            for algo in ("dqn", "ddqn"):
                for seed in seeds:
                    yield "baseline", run_name(env, algo, "base", seed), \
                        ["--env", env, "--algo", algo, "--seed", str(seed), "--group", "baseline",
                         "--tag", "base"] + (["--video"] if seed == 0 else [])
    elif phase == "ablation":
        for hp, per_env in ABLATION.items():
            for env in envs:
                for value in per_env[env]:
                    tag = f"{hp}={value:g}"
                    for seed in seeds:
                        yield f"ablation_{hp}", run_name(env, "ddqn", tag, seed), \
                            ["--env", env, "--algo", "ddqn", "--seed", str(seed), "--group", f"ablation_{hp}",
                             "--tag", tag, FLAG[hp], str(value)]
    elif phase == "best":
        best = json.loads((ROOT / "results" / "best_setup.json").read_text())
        for env in envs:
            if not best.get(env):
                print(f"{env}: the baseline is already the best setup -> no extra 'best' runs needed", flush=True)
                continue
            overrides = [x for hp, v in best[env].items() for x in (FLAG[hp], str(v))]
            for algo in ("dqn", "ddqn"):
                for seed in seeds:
                    yield "best", run_name(env, algo, "best", seed), \
                        ["--env", env, "--algo", algo, "--seed", str(seed), "--group", "best",
                         "--tag", "best"] + overrides + (["--video"] if seed == 0 else [])
    else:
        raise SystemExit(f"unknown phase {phase}")


def run(job, no_wandb):
    group, name, args = job
    env = {**os.environ, "PYTHONUTF8": "1", "WANDB_SILENT": "true"}
    p = subprocess.run([sys.executable, str(ROOT / "train.py"), *args] + (["--no-wandb"] if no_wandb else []),
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=ROOT)
    if p.returncode == 0:
        lines = p.stdout.strip().splitlines() or ["<no output>"]
        warnings = "".join(f"\n     {l}" for l in lines if l.startswith("WARNING"))
        print("OK   " + lines[-1] + warnings, flush=True)
        return True
    print(f"FAIL {name}\n{p.stderr[-2000:]}", flush=True)
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["baseline", "ablation", "best"])
    ap.add_argument("--envs", nargs="+", default=list(ENV_CONFIGS), choices=list(ENV_CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()

    todo = [j for j in jobs(a.phase, a.envs, a.seeds)
            if not (ROOT / "results" / j[0] / j[1] / "summary.json").exists()]
    print(f"{a.phase}: {len(todo)} runs to do, {a.workers} in parallel", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        ok = list(ex.map(lambda j: run(j, a.no_wandb), todo))
    print(f"{a.phase}: done, {ok.count(True)} succeeded, {ok.count(False)} failed", flush=True)
    sys.exit(1 if False in ok else 0)
