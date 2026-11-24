"""Gymnasium run script: train a DQN/DDQN agent, test it 100 times, record a video,
and track everything in Weights & Biases.

Examples
    python train.py --env CartPole-v1 --algo ddqn --seed 0 --video
    python train.py --env Acrobot-v1 --algo dqn --lr 1e-4 --group ablation_lr
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from dotenv import load_dotenv
from gymnasium.wrappers import RecordVideo

from configs import get_config
from dqn import DQNAgent

ROOT = Path(__file__).parent
WANDB_PROJECT = "cmps458-assignment3-dqn"
EVAL_SEED_BASE = 1_000_000   # evaluation / test episodes use seeds never seen in training
TEST_SEED_BASE = 2_000_000


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_greedy_episode(agent: DQNAgent, env: gym.Env, seed: int) -> tuple[int, float]:
    obs, _ = env.reset(seed=seed)
    done, length, ret = False, 0, 0.0
    while not done:
        obs, r, term, trunc, _ = env.step(agent.greedy_action(obs))
        done = term or trunc
        length += 1
        ret += r
    return length, ret


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def test_agent(agent, cfg, out_dir: Path, tag: str, wandb_run, video: bool) -> dict:
    """Run cfg['test_episodes'] greedy episodes and log every episode's duration."""
    env = gym.make(cfg["env_id"])
    rows = []
    for i in range(cfg["test_episodes"]):
        length, ret = run_greedy_episode(agent, env, TEST_SEED_BASE + i)
        rows.append({"episode": i, "duration": length, "return": ret})
        if wandb_run:
            wandb_run.log({f"{tag}/episode": i, f"{tag}/duration": length, f"{tag}/return": ret})
    env.close()
    write_csv(out_dir / f"{tag}.csv", rows)

    d = np.array([r["duration"] for r in rows])
    ret = np.array([r["return"] for r in rows])
    stats = {f"{tag}/duration_mean": d.mean(), f"{tag}/duration_std": d.std(),
             f"{tag}/duration_min": int(d.min()), f"{tag}/duration_max": int(d.max()),
             f"{tag}/return_mean": ret.mean(), f"{tag}/return_std": ret.std(),
             f"{tag}/success_rate": float((ret >= cfg["reward_threshold"]).mean())}
    if wandb_run:
        import wandb
        wandb_run.log({f"{tag}/duration_hist": wandb.Histogram(d)})
    if video:
        record_video(agent, cfg, out_dir, tag, wandb_run)
    return stats


def record_video(agent, cfg, out_dir: Path, tag: str, wandb_run):
    """Record one greedy episode with the RecordVideo wrapper.

    It replays test episode 0 (same seed, deterministic greedy policy -> same
    trajectory). It is separate from the 100 test episodes so that a video/ffmpeg
    problem can never destroy a finished training run: it only prints a warning.
    """
    folder = ROOT / "videos" / out_dir.name
    try:
        env = RecordVideo(gym.make(cfg["env_id"], render_mode="rgb_array"), video_folder=str(folder),
                          name_prefix=f"{out_dir.name}-{tag}", episode_trigger=lambda ep: ep == 0)
        run_greedy_episode(agent, env, TEST_SEED_BASE)
        env.close()  # the mp4 is written here
        if wandb_run:
            import wandb
            for mp4 in sorted(folder.glob(f"{out_dir.name}-{tag}*.mp4")):
                wandb_run.log({f"{tag}/video": wandb.Video(str(mp4), format="mp4")})
    except Exception as e:  # noqa: BLE001 - a missing video must not lose the run's results
        print(f"WARNING: video recording failed for {out_dir.name} ({type(e).__name__}: {e}). "
              "Results are saved; see README 'Video troubleshooting'.", flush=True)


def train(cfg: dict, seed: int, group: str, name: str, use_wandb: bool, video: bool) -> dict:
    set_seed(seed)
    torch.set_num_threads(1)  # tiny MLP: 1 thread is fastest and lets us run many runs in parallel
    device = torch.device("cpu")

    env = gym.make(cfg["env_id"])
    eval_env = gym.make(cfg["env_id"])
    cfg["reward_threshold"] = env.spec.reward_threshold
    cfg["max_episode_steps"] = env.spec.max_episode_steps
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, cfg, device, seed)

    out_dir = ROOT / "results" / group / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({**cfg, "seed": seed}, indent=2))

    wandb_run = None
    if use_wandb:
        import wandb
        # Locally the key comes from .env; on Kaggle the notebook puts the Kaggle
        # Secret into the environment (load_dotenv never overrides an existing var).
        load_dotenv(ROOT / ".env")
        key = os.environ.get("WEIGHTS_BIASES_API_KEY")
        if not key:
            raise SystemExit("WEIGHTS_BIASES_API_KEY not set (.env locally, Kaggle Secret on Kaggle)")
        wandb.login(key=key, verify=False)
        wandb_run = wandb.init(project=WANDB_PROJECT, group=group, name=name, job_type=cfg["algo"],
                               config={**cfg, "seed": seed}, reinit="finish_previous")
        # Each family of metrics gets its own x-axis.
        wandb_run.define_metric("global_step")
        wandb_run.define_metric("train/*", step_metric="global_step")
        wandb_run.define_metric("eval/*", step_metric="global_step")
        for tag in ("test", "test_final"):
            wandb_run.define_metric(f"{tag}/episode")
            wandb_run.define_metric(f"{tag}/*", step_metric=f"{tag}/episode")

    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    ep_ret, ep_len, n_episodes = 0.0, 0, 0
    loss = q_mean = float("nan")
    best_eval = -np.inf
    steps_to_threshold = time_to_threshold = None
    episode_rows, eval_rows = [], []
    t0 = time.perf_counter()

    for step in range(cfg["total_steps"]):
        action, eps = agent.act(obs, step)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        # Store `terminated`, not `terminated or truncated`: hitting the time limit
        # is not a real terminal state, so the TD target must still bootstrap there.
        agent.memory.push(obs, action, reward, next_obs, terminated)
        obs = next_obs
        ep_ret += reward
        ep_len += 1

        if step >= cfg["learning_starts"]:
            if step % cfg["train_freq"] == 0:
                for _ in range(cfg["gradient_steps"]):
                    loss, q_mean = agent.update()
            if step % cfg["target_update"] == 0:
                agent.sync_target()

        if terminated or truncated:
            n_episodes += 1
            row = {"global_step": step + 1, "train/episode_return": ep_ret, "train/episode_length": ep_len,
                   "train/epsilon": eps, "train/loss": loss, "train/q_mean": q_mean, "train/episode": n_episodes}
            episode_rows.append(row)
            if wandb_run:
                wandb_run.log(row)
            obs, _ = env.reset()
            ep_ret, ep_len = 0.0, 0

        if (step + 1) % cfg["eval_interval"] == 0:
            rets = [run_greedy_episode(agent, eval_env, EVAL_SEED_BASE + k)[1] for k in range(cfg["eval_episodes"])]
            mean_ret = float(np.mean(rets))
            elapsed = time.perf_counter() - t0
            if mean_ret >= best_eval:  # >= : on ties keep the more-trained network
                best_eval = mean_ret
                agent.save(out_dir / "best.pt")
            if steps_to_threshold is None and mean_ret >= cfg["reward_threshold"]:
                steps_to_threshold, time_to_threshold = step + 1, elapsed
            erow = {"global_step": step + 1, "eval/mean_return": mean_ret, "eval/std_return": float(np.std(rets)),
                    "eval/best_mean_return": best_eval, "eval/wall_time_s": elapsed}
            eval_rows.append(erow)
            if wandb_run:
                wandb_run.log(erow)

    train_time = time.perf_counter() - t0
    agent.save(out_dir / "final.pt")
    env.close()
    eval_env.close()
    write_csv(out_dir / "train_episodes.csv", episode_rows)
    write_csv(out_dir / "eval.csv", eval_rows)

    summary = {"train_time_s": train_time, "steps_per_s": cfg["total_steps"] / train_time,
               "train_episodes": n_episodes, "best_eval_return": best_eval,
               "steps_to_threshold": steps_to_threshold, "time_to_threshold_s": time_to_threshold}
    # Test the final network, then the best checkpoint (the "trained agent").
    summary.update(test_agent(agent, cfg, out_dir, "test_final", wandb_run, video=False))
    if (out_dir / "best.pt").exists():  # absent only if the run was shorter than eval_interval
        agent.load(out_dir / "best.pt")
    summary.update(test_agent(agent, cfg, out_dir, "test", wandb_run, video=video))

    summary = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in summary.items()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if wandb_run:
        wandb_run.summary.update({k: v for k, v in summary.items() if v is not None})
        wandb_run.finish()
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True, choices=["CartPole-v1", "Acrobot-v1", "MountainCar-v0"])
    p.add_argument("--algo", required=True, choices=["dqn", "ddqn"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--group", default="baseline")
    p.add_argument("--tag", default="base", help="label for the hyper-parameter setting")
    p.add_argument("--video", action="store_true", help="record the first test episode")
    p.add_argument("--no-wandb", action="store_true")
    # the 5 studied hyper-parameters (+ run length), default = env baseline
    p.add_argument("--gamma", type=float)
    p.add_argument("--eps-decay", type=float)
    p.add_argument("--lr", type=float)
    p.add_argument("--buffer-size", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--total-steps", type=int)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override any other config entry, e.g. --set train_freq=4")
    a = p.parse_args()

    cfg = get_config(a.env, a.algo, gamma=a.gamma, eps_decay=a.eps_decay, lr=a.lr,
                     buffer_size=a.buffer_size, batch_size=a.batch_size, total_steps=a.total_steps)
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = type(cfg[k])(float(v)) if isinstance(cfg[k], (int, float)) else v
    name = f"{a.env.split('-')[0]}-{a.algo}-{a.tag}-s{a.seed}"
    s = train(cfg, a.seed, a.group, name, use_wandb=not a.no_wandb, video=a.video)
    print(name, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()}))


if __name__ == "__main__":
    main()
