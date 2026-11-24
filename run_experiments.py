"""Launch the full experiment grid as parallel subprocesses (one CPU core each).

    python run_experiments.py baseline   # DQN vs DDQN, 3 envs x 3 seeds (seed 0 records a video)
    python run_experiments.py ablation   # one-factor-at-a-time sweep of the 5 hyper-parameters (DDQN)
    python run_experiments.py best       # best setup found by the sweep (written by make_figures.py)
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from configs import ABLATION, ENV_CONFIGS

ROOT = Path(__file__).parent
ENVS = list(ENV_CONFIGS)
SEEDS = [0, 1, 2]
WORKERS = max(1, (os.cpu_count() or 2) - 2)
FLAG = {"gamma": "--gamma", "eps_decay": "--eps-decay", "lr": "--lr",
        "buffer_size": "--buffer-size", "batch_size": "--batch-size"}


def jobs(phase: str):
    if phase == "baseline":
        for env in ENVS:
            for algo in ("dqn", "ddqn"):
                for seed in SEEDS:
                    yield ["--env", env, "--algo", algo, "--seed", str(seed), "--group", "baseline",
                           "--tag", "base"] + (["--video"] if seed == 0 else [])
    elif phase == "ablation":
        for hp, per_env in ABLATION.items():
            for env in ENVS:
                for value in per_env[env]:
                    for seed in SEEDS:
                        yield ["--env", env, "--algo", "ddqn", "--seed", str(seed), "--group", f"ablation_{hp}",
                               "--tag", f"{hp}={value:g}", FLAG[hp], str(value)]
    elif phase == "best":
        best = json.loads((ROOT / "results" / "best_setup.json").read_text())
        for env in ENVS:
            overrides = [x for hp, v in best[env].items() for x in (FLAG[hp], str(v))]
            for algo in ("dqn", "ddqn"):
                for seed in SEEDS:
                    yield ["--env", env, "--algo", algo, "--seed", str(seed), "--group", "best",
                           "--tag", "best"] + overrides + (["--video"] if seed == 0 else [])
    else:
        raise SystemExit(f"unknown phase {phase}")


def run(args):
    env = {**os.environ, "PYTHONUTF8": "1", "WANDB_SILENT": "true"}
    p = subprocess.run([sys.executable, str(ROOT / "train.py"), *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, cwd=ROOT)
    if p.returncode == 0:
        print("OK   " + (p.stdout.strip().splitlines() or ["<no output>"])[-1], flush=True)
    else:
        print(f"FAIL {' '.join(args)}\n{p.stderr[-2000:]}", flush=True)


if __name__ == "__main__":
    all_jobs = list(jobs(sys.argv[1]))
    print(f"{len(all_jobs)} runs, {WORKERS} in parallel", flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(run, all_jobs))
