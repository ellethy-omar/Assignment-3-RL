# CMPS458 Assignment 3: DQN & DDQN with Weights & Biases

DQN and Double DQN (DDQN) in PyTorch, trained on `CartPole-v1`, `Acrobot-v1` and `MountainCar-v0`
(Gymnasium). Each trained agent is tested on 100 episodes, recorded with `RecordVideo`, and every run is
tracked in Weights & Biases (project **`cmps458-assignment3-dqn`**).

## Files

| File | What it is |
|---|---|
| `dqn.py` | Q-network, replay memory, DQN/DDQN agent |
| `configs.py` | Baseline hyper-parameters per environment and the sweep values |
| `train.py` | Gym run script: train → test 100 episodes → record video → log to W&B |
| `run_experiments.py` | Runs a phase (`baseline` / `ablation` / `best`) as parallel processes; resumable |
| `make_figures.py` | Builds figures (`figures/`), tables (`results/tables.md`) and `results/best_setup.json` |
| `quickstart.py` | The W&B quickstart demo (assignment step 3) |
| `build_notebooks.py` | Generates the Kaggle notebooks from the `.py` files |
| `notebooks/A3_1_CartPole.ipynb`, `A3_2_Acrobot.ipynb`, `A3_3_MountainCar.ipynb` | One Kaggle notebook per environment |
| `notebooks/A3_4_Report.ipynb` | Merges the three notebooks' outputs into the final figures and tables |

---

## How to run on Kaggle

### One-time setup
1. **Verify your phone number** on Kaggle (*Settings → Phone verification*). Notebooks can't use the
   Internet without it, and we need the Internet for `pip` and W&B.
2. Get your W&B API key from <https://wandb.ai/authorize> (it's the same value as in your local `.env`).

### For each of the 3 training notebooks (`A3_1_CartPole`, `A3_2_Acrobot`, `A3_3_MountainCar`)
1. On kaggle.com: **Create → New Notebook → File → Import Notebook**, then upload the `.ipynb` file.
   Keep the file name as the notebook title. The report notebook finds the outputs by search, so the
   title doesn't actually matter, but matching names keep things tidy.
2. In the right-hand panel (*Session options*):
   - **Accelerator: None**. Use the CPU. The networks are ~20k parameters, so a GPU spends more time
     copying data than computing and would only burn your GPU quota.
   - **Internet: On**.
3. **Add-ons → Secrets → Add Secret**. Label it `WEIGHTS_BIASES_API_KEY` and paste your key as the value.
   Make sure the checkbox next to it is ticked for *this* notebook. Do this in each notebook. Once the
   secret exists you only need to tick it.
4. Optional: edit the settings cell (the first code cell):
   - `SEEDS = [0, 1, 2]`: 3 independent repeats per configuration. Use `[0]` for a run ~3× faster, but
     DQN varies a lot from seed to seed, so 1-seed comparisons are unreliable.
   - `RUN_SWEEP = True`: the hyper-parameter sweep. This is ~85% of the compute.
   - `USE_WANDB = True`
5. Click **Save Version → "Save & Run All (Commit)" → Save**. This runs the notebook in the background:
   you can close the browser. Start all three notebooks this way so they run at the same time.
   If Kaggle queues one, it starts when a slot frees up.
6. Wait. Each notebook runs on 4 CPU cores (4 runs in parallel). With 3 seeds, expect roughly
   1.5–3 h for CartPole and 3–5 h each for Acrobot and MountainCar. That is below Kaggle's 12 h session
   limit, but the exact time depends on the Kaggle machine you get. You can follow live progress in
   W&B, where each run appears as soon as it starts.
7. When it's done, open the notebook's **Output** tab. You'll find `results/`, `figures/` and `videos/`,
   and the last cells of the notebook display the tables, plots and videos.

**If a session dies or times out:** run it again. `run_experiments.py` skips any run whose
`summary.json` already exists. This works inside an interactive session. A new commit starts from an
empty `/kaggle/working`, so to resume across commits, add the previous version's output as an input
and copy `results/` back first. Simplest fix: use `SEEDS = [0, 1]`.

### Video troubleshooting
The cell right after the setup writes a 20-step test video and prints the package versions. If it fails
with `TypeError: must be real number, not NoneType`, an old **moviepy 1.0.3** is being used. That version
is incompatible with `decorator` ≥ 5 and loses the video's fps. Fix:
`!pip install -U "moviepy>=2.1"` (or, if something pins moviepy 1.x, `!pip install "decorator<5"`),
then re-run the check.

Even if recording fails during training, the run is **not** lost. The 100 test episodes run without the
recorder, and the video is recorded afterwards as one extra episode, a replay of test episode 0. A
failure there only prints a `WARNING` line.

### The combined report notebook (`A3_4_Report`)
1. Import `A3_4_Report.ipynb` the same way.
2. **Add Input** (right panel) **→ Your Work → Notebooks**, then add the three finished training notebooks.
3. No Internet, secret or GPU needed. **Save & Run All**.
4. Its Output contains the final `figures/*.png`, `results/tables.md` (all numbers needed for the report)
   and all videos. Download it with **Output → Download all**.

### Getting it into GitHub
Download the report notebook's output and copy `figures/`, `results/tables.md`, `results/best_setup.json`
and the `videos/*/…-test-episode-0.mp4` files (~40–100 KB each) into the repo.
Note: `.gitignore` currently ignores `results/` and `videos/`. Either `git add -f` the specific files you
want, or remove those two lines.

W&B charts: open the project on wandb.ai. Group the runs by `group` (baseline / ablation_* / best), then
use each panel's "…" menu to export PNGs, or create a W&B Report and link it from the README.

---

## How to run locally (alternative)

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows
pip install torch "gymnasium[classic-control]" wandb moviepy python-dotenv matplotlib pandas
# put WEIGHTS_BIASES_API_KEY=... in .env (see example.env)
python quickstart.py                                  # W&B sanity check
python train.py --env CartPole-v1 --algo ddqn --video # one run
python run_experiments.py baseline --workers 12       # DQN vs DDQN, all envs, 3 seeds
python run_experiments.py ablation --workers 12       # hyper-parameter sweep
python make_figures.py && python run_experiments.py best --workers 12 && python make_figures.py
```
After changing any `.py` file, run `python build_notebooks.py` to regenerate the notebooks.

---

## Design decisions (and why)

### Algorithm
- **DQN and DDQN share one class; only the TD target differs.**
  - DQN: `y = r + γ·max_a Q_target(s',a)`.
  - DDQN: `y = r + γ·Q_target(s', argmax_a Q_online(s',a))`.

  Everything else is identical: network, memory, exploration, optimiser and seeds. So any measured
  difference is caused by the DDQN change itself, which separates *choosing* the next action (online
  net) from *scoring* it (target net). Taking a max over noisy estimates is biased upward; DDQN removes
  most of that bias.
- **Target network with hard copies every N env steps** (500, or 600 for MountainCar). This is what the
  DQN (Mnih et al. 2015) and Double-DQN (van Hasselt et al. 2016) papers do. DDQN's argument relies on
  the target net being an older, separate copy of the online net.
- **Huber loss and gradient-norm clipping at 10.** Early TD errors can be huge, especially in
  MountainCar where returns go down to −200. Huber loss grows linearly for large errors, so a single bad
  sample can't blow up the update. Clipping gives the same protection.
- **Adam optimiser.** It is the standard choice for DQN on these tasks and needs less tuning than
  RMSProp or SGD.
- **Episodes that end by time limit are not treated as terminal** (only `terminated` is stored, not
  `truncated`). CartPole stops at 500 steps and MountainCar at 200 purely as a time limit, not because
  the task ended. Treating that as terminal would teach the agent that a state is worth 0 just because
  the clock ran out, which is wrong. This matters most for CartPole, where a perfect agent *always* hits
  the limit.
- **MLP with 2 hidden layers of 128 units** (256 for MountainCar). The states are 4–6 numbers, so no
  convolutions are needed. MountainCar's value function has a sharp boundary between "has enough
  momentum" and "doesn't yet", so it gets more capacity.

### Replay memory and exploration
- **Circular replay buffer with uniform sampling**, stored in pre-allocated numpy arrays. Random
  minibatches break the correlation between consecutive steps, which is the main reason DQN is stable at
  all. Pre-allocated arrays make sampling one indexing operation instead of zipping Python tuples.
- **`learning_starts = 1000`.** The first gradient steps use a buffer of random data, not 128 nearly
  identical early transitions.
- **Exponential epsilon schedule** (same form as the PyTorch tutorial in the assignment):
  `ε(t) = ε_end + (ε_start − ε_end)·exp(−t / eps_decay)`. `eps_decay` is the "epsilon decay rate"
  hyper-parameter, expressed as a time constant in env steps: smaller means faster decay. It is counted
  in *steps*, not episodes, because episode length varies 10× during CartPole training, so a per-episode
  rate would decay at a different real speed in each environment and phase.

### Evaluation protocol
- **Greedy evaluation every 5,000 steps (10 episodes), keeping the best checkpoint.** DQN often scores
  500 on CartPole and then collapses to ~120 a few thousand steps later. We saw exactly this:
  500 → 116 → 500 between 45k and 60k steps. Keeping the best checkpoint is standard practice, the same
  as SB3's `EvalCallback`.
- **Both the best checkpoint and the final network are tested.** The gap between the two is itself a
  stability measurement (Q2).
- **100 test episodes on seeds never used in training or evaluation** (seeds 2,000,000+). The test
  measures generalisation to new start states, not memorised ones. Every episode's duration is logged to
  W&B (`test/duration` vs `test/episode`) and as a histogram.
- **Video of the first test episode of seed 0 only.** This keeps the clips to ~40–100 KB, following the
  assignment's "don't overuse storage".
- **3 seeds per configuration.** DQN results vary a lot from one seed to another, and conclusions drawn
  from a single seed are often wrong. All figures show the mean across seeds plus the min–max band.

### Hyper-parameter study
- **One factor at a time**, with DDQN: each of the 5 required hyper-parameters (discount factor, epsilon
  decay, learning rate, replay memory size, batch size) is set to a lower and a higher value while the
  others stay at baseline. That is 5 × 2 × 3 envs × 3 seeds = 90 runs. A full grid of 3 values each
  would be 3⁵ = 243 configs × 3 envs × 3 seeds ≈ 2,200 runs, which isn't feasible. One factor at a time
  also answers Q3 directly: "what is the effect of *each* hyper-parameter".
- **"Best setup"** keeps, for each hyper-parameter, the value with the highest mean test return. Ties
  (within 1 reward unit) go first to whichever solved faster, then to the baseline value, so nothing
  changes without evidence. DQN and DDQN are then retrained with that combined setup. Values that are
  each best on their own don't always combine well; if that happens, it is a finding to report.

### Environment-specific baselines
- **CartPole / Acrobot:** γ = 0.99, lr = 1e-3, batch 128, buffer 50k, one gradient step per env step.
  These are standard values; a test run (seed 0) solved both with DQN and with DDQN.
- **MountainCar:** with the same style of settings (γ = 0.99, buffer 50k, ε time constant 20k,
  150k steps), **neither DQN nor DDQN reached the flag even once in 150,000 steps**. With a reward of −1
  on every step and the goal never seen, every state has the same value, so there is nothing to learn
  from. It is the textbook hard-exploration problem. A configuration based on the RL-Baselines3-Zoo
  settings for MountainCar fixed it:
  - γ = 0.98,
  - buffer 10k,
  - ε time constant 8k, with ε_end = 0.07,
  - target copy every 600 steps,
  - 8 gradient steps every 16 env steps,
  - 120k steps.

  All 8 test runs (4 variants × 2 seeds) solved it, with best-checkpoint test returns between −99 and
  −112 (−110 counts as solved). Because several settings changed at once, we don't claim which single
  one was responsible.
  - **No reward shaping.** We kept the original task, so the results measure DQN on the real problem.
- **CPU, 1 thread per run, many runs in parallel.** For tiny MLPs with batch size 128, a CPU core is as
  fast as a GPU per run, and running N cores in parallel is N times faster overall.

### Secrets
The W&B key is never written in code. Locally it is read from `.env` (git-ignored, see `example.env`).
On Kaggle it is read from Kaggle Secrets.
