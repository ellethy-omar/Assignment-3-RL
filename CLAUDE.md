# CMPS458 Assignment 3 – DQN/DDQN + W&B

## Layout
- `dqn.py` – QNetwork, ReplayMemory, DQNAgent (DQN vs DDQN differ only in `update()` target)
- `configs.py` – COMMON + per-env baselines (ENV_CONFIGS), sweep values (ABLATION), `get_config()`
- `train.py` – single run: train → test 100 ep (best + final ckpt) → RecordVideo → W&B; writes `results/<group>/<run>/`
- `run_experiments.py` – phases baseline/ablation/best, parallel subprocesses, skips finished runs
- `make_figures.py` – figures/, results/tables.md, results/best_setup.json
- `build_notebooks.py` – generates `notebooks/*.ipynb` (Kaggle) by embedding the .py files via %%writefile
- `quickstart.py` – W&B quickstart demo
- `README.md` – Kaggle/local usage + design rationale

## Conventions
- W&B key: env var `WEIGHTS_BIASES_API_KEY` (`.env` locally, Kaggle Secret on Kaggle). Never read `.env`.
- After editing any .py file, re-run `python build_notebooks.py`.
- Run name: `<Env>-<algo>-<tag>-s<seed>`; W&B project `cmps458-assignment3-dqn`.
