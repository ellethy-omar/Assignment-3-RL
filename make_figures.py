"""Aggregate the local copies of every run (results/<group>/<run>/) into
report figures (figures/*.png), markdown tables (results/*.md) and the
best hyper-parameter setup (results/best_setup.json).

    python make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs import ABLATION, ENV_CONFIGS, get_config

ROOT = Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
ENVS = list(ENV_CONFIGS)  # narrowed in __main__ to the envs that have results
COLORS = {"dqn": "#d1495b", "ddqn": "#00798c"}
HPS = list(ABLATION)


def load_runs():
    rows = []
    for s in RES.glob("*/*/summary.json"):
        d = s.parent
        cfg = json.loads((d / "config.json").read_text())
        rows.append({"group": d.parent.name, "run": d.name, "dir": d, **cfg, **json.loads(s.read_text())})
    return pd.DataFrame(rows)


def fmt(m, s, nd=1):
    return f"{m:.{nd}f}" if s != s else f"{m:.{nd}f} ± {s:.{nd}f}"  # s != s <=> NaN (1 seed)


def learning_and_test_figures(df, group):
    sub = df[df.group == group]
    if sub.empty:
        return
    envs = [e for e in ENVS if e in set(sub.env_id)]  # e.g. no "best" runs when baseline was already best
    fig, axes = plt.subplots(2, len(envs), figsize=(5.5 * len(envs), 8.5), squeeze=False)
    for j, env in enumerate(envs):
        ax, bx = axes[0, j], axes[1, j]
        e_sub = sub[sub.env_id == env]
        for algo in ("dqn", "ddqn"):
            runs = e_sub[e_sub.algo == algo]
            if runs.empty:
                continue
            ev = [pd.read_csv(d / "eval.csv") for d in runs.dir]
            x = ev[0]["global_step"].to_numpy()
            y = np.stack([e["eval/mean_return"].to_numpy() for e in ev])
            ax.plot(x, y.mean(0), color=COLORS[algo], label=f"{algo.upper()} (mean of {len(ev)} seeds)")
            ax.fill_between(x, y.min(0), y.max(0), color=COLORS[algo], alpha=0.2)
            # 100 test episodes of every seed, concatenated side by side
            t = pd.concat([pd.read_csv(d / "test.csv") for d in runs.sort_values("seed").dir], ignore_index=True)
            bx.plot(t.index, t["duration"], ".", ms=3, color=COLORS[algo], alpha=0.7,
                    label=f"{algo.upper()}: {fmt(t.duration.mean(), t.duration.std())}")
        ax.axhline(e_sub.reward_threshold.iloc[0], ls="--", c="gray", lw=1, label="solved threshold")
        ax.set(title=f"{env} – greedy eval return during training", xlabel="env steps", ylabel="mean return (10 ep.)")
        ax.legend(fontsize=8)
        n_seeds = e_sub.seed.nunique()
        for k in range(1, n_seeds):
            bx.axvline(100 * k - 0.5, c="lightgray", lw=0.8)
        bx.set(title=f"{env} – test episode duration ({n_seeds} seed(s) x 100 ep.)",
               xlabel="test episode (100 per seed, seeds side by side)",
               ylabel="duration (steps)")
        bx.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"{group}_curves_and_test_durations.png", dpi=110)
    plt.close(fig)


def summary_table(df, group):
    sub = df[df.group == group]
    if sub.empty:
        return ""
    lines = [f"### {group}", "",
             "| Env | Algo | Train time (s) | Steps to solve (eval) | Test duration (best ckpt) | Test return (best ckpt) "
             "| Success rate | Test return (final net) |",
             "|---|---|---|---|---|---|---|---|"]
    for env in ENVS:
        for algo in ("dqn", "ddqn"):
            r = sub[(sub.env_id == env) & (sub.algo == algo)]
            if r.empty:
                continue
            solved = r.steps_to_threshold.dropna()
            sts = f"{solved.mean():,.0f} ({len(solved)}/{len(r)} seeds)" if len(solved) else f"never (0/{len(r)})"
            t = pd.concat([pd.read_csv(d / "test.csv") for d in r.dir])
            tf = pd.concat([pd.read_csv(d / "test_final.csv") for d in r.dir])
            lines.append(f"| {env} | {algo.upper()} | {fmt(r.train_time_s.mean(), r.train_time_s.std(), 0)} | {sts} "
                         f"| {fmt(t.duration.mean(), t.duration.std())} | {fmt(t['return'].mean(), t['return'].std())} "
                         f"| {r['test/success_rate'].mean():.0%} | {fmt(tf['return'].mean(), tf['return'].std())} |")
    return "\n".join(lines) + "\n"


def ablation(df):
    base = df[(df.group == "baseline") & (df.algo == "ddqn")]
    abl = df[df.group.str.startswith("ablation_")]
    if abl.empty:
        return "", {}
    best_setup, lines = {}, ["### Hyper-parameter sweep (DDQN, mean over seeds)", "",
                             "Score = mean test return of the best checkpoint over the 100 test episodes of every seed. "
                             "Final = same for the last network. Solve = mean env steps until greedy eval >= threshold "
                             "(unsolved seeds counted as the full budget).", "",
                             "| Env | Hyper-parameter | Value | Score | Final | Solve steps | Train time (s) |",
                             "|---|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(len(ENVS), len(HPS), figsize=(20, 3.4 * len(ENVS)), squeeze=False)

    def stats(r):
        solve = r.steps_to_threshold.fillna(r.total_steps).mean()
        return r["test/return_mean"].mean(), r["test/return_mean"].std(), r["test_final/return_mean"].mean(), solve, \
            r.train_time_s.mean()

    for i, env in enumerate(ENVS):
        b = base[base.env_id == env]
        bcfg = get_config(env, "ddqn")
        best_setup[env] = {}
        for j, hp in enumerate(HPS):
            cands = [(bcfg[hp], b)] + [(v, abl[(abl.env_id == env) & (abl.group == f"ablation_{hp}") &
                                             (abl[hp] == v)]) for v in ABLATION[hp][env]]
            cands = sorted([(v, r) for v, r in cands if not r.empty], key=lambda c: c[0])
            st = [(v, *stats(r)) for v, r in cands]
            for v, m, s, f, solve, tt in st:
                tag = " (baseline)" if v == bcfg[hp] else ""
                lines.append(f"| {env} | {hp} | {v:g}{tag} | {fmt(m, s)} | {f:.1f} | {solve:,.0f} | {tt:.0f} |")
            # best = highest score; ties (within 1 reward unit) broken by faster solving,
            # then in favour of the baseline (only change a value if it actually helps)
            top = max(m for _, m, *_ in st)
            v_best = min([x for x in st if x[1] >= top - 1.0], key=lambda x: (x[4], x[0] != bcfg[hp]))[0]
            if v_best != bcfg[hp]:
                best_setup[env][hp] = v_best
            ax = axes[i, j]
            xs = [f"{v:g}" for v, *_ in st]
            ax.bar(xs, [m for _, m, *_ in st], yerr=[s if s == s else 0 for _, _, s, *_ in st],
                   color=["#00798c" if v == bcfg[hp] else "#edae49" for v, *_ in st], capsize=4)
            ax.set_title(f"{env.split('-')[0]}: {hp}", fontsize=10)
            ax.set_ylabel("test return" if j == 0 else "")
            lo = min(m - (s if s == s else 0) for _, m, s, *_ in st)
            ax.set_ylim(lo - 0.05 * abs(lo) - 5, (500 if env.startswith("Cart") else 0) + 5)
    fig.suptitle("One-factor-at-a-time sweep (DDQN). Blue = baseline value, error bar = std over seeds")
    fig.tight_layout()
    fig.savefig(FIG / "ablation_test_return.png", dpi=110)
    plt.close(fig)
    (RES / "best_setup.json").write_text(json.dumps(best_setup, indent=2))
    return "\n".join(lines) + "\n", best_setup


def ablation_curves(df):
    """Learning curves of every sweep value (helps explain *how* each hyper-parameter acts)."""
    base = df[(df.group == "baseline") & (df.algo == "ddqn")]
    abl = df[df.group.str.startswith("ablation_")]
    if abl.empty:
        return
    fig, axes = plt.subplots(len(ENVS), len(HPS), figsize=(22, 3.7 * len(ENVS)), squeeze=False)
    for i, env in enumerate(ENVS):
        bcfg = get_config(env, "ddqn")
        for j, hp in enumerate(HPS):
            ax = axes[i, j]
            groups = [(bcfg[hp], base[base.env_id == env])] + \
                     [(v, abl[(abl.env_id == env) & (abl.group == f"ablation_{hp}") & (abl[hp] == v)])
                      for v in ABLATION[hp][env]]
            for (v, r), c in zip(sorted(groups, key=lambda g: g[0]), ["#edae49", "#00798c", "#d1495b"]):
                if r.empty:
                    continue
                ev = [pd.read_csv(d / "eval.csv") for d in r.dir]
                y = np.stack([e["eval/mean_return"].to_numpy() for e in ev]).mean(0)
                ax.plot(ev[0].global_step, y, color=c, lw=2 if v == bcfg[hp] else 1.2,
                        label=f"{v:g}" + (" (base)" if v == bcfg[hp] else ""))
            ax.set_title(f"{env.split('-')[0]}: {hp}", fontsize=10)
            ax.legend(fontsize=7)
    fig.suptitle("Greedy eval return vs env steps for each sweep value (DDQN, mean over seeds)")
    fig.tight_layout()
    fig.savefig(FIG / "ablation_learning_curves.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    df = load_runs()
    df = df[df.group != "tune"]
    ENVS = [e for e in ENV_CONFIGS if e in set(df.env_id)]
    for g in ("baseline", "best"):
        learning_and_test_figures(df, g)
    text = summary_table(df, "baseline") + "\n" + summary_table(df, "best")
    abl_text, best = ablation(df)
    ablation_curves(df)
    (RES / "tables.md").write_text(text + "\n" + abl_text, encoding="utf-8")
    print(text, abl_text, "best setup:", json.dumps(best), sep="\n")
