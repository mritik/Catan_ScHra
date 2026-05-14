# CS185 Catan Bots

Two trainable agents for 1v1 Settlers of Catan on the catanatron gymnasium environment, plus a script for playing trained checkpoints against the built-in opponents and replaying the games in the GUI.

- **`185_ppo.py`** — MaskablePPO (PPO with action masking) with a 25-dim hand-crafted feature observation and a 4-channel composite reward. Supports league training (curriculum vs. WeightedRandom / AlphaBeta-1 / ValueFunction).
- **`sc-hra.py`** — State-Conditioned Hybrid Reward Architecture: three Double-DQN critics (one per reward channel) combined via a learned meta-weighting network trained as a retrospective bandit against the terminal reward. Same league curriculum as the PPO path.
- **`simulate_ppo.py`** — Loads a trained PPO or SC-HRA checkpoint, plays N games against AlphaBeta or ValueFunction, saves replays to the DB, and opens the last game in the browser.

## Prerequisites

- Python 3.11+

## Setup

```bash
git clone <repo-url>
cd catan-185-proj
python -m venv .venv
source .venv/bin/activate            # macOS/Linux
# .venv\Scripts\activate              # Windows
pip install -e ".[gym,rl]"
```

Installs `catanatron` + gymnasium env, `stable-baselines3`, `sb3-contrib`, `torch`, `tensorboard`.

> **GPU note:** The above installs a CPU-only PyTorch. For CUDA, install torch with the matching index URL first, then run the `pip install -e` line:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
> pip install -e ".[gym,rl]"
> ```

## TensorBoard

In any of the training flows below, run this in a second terminal to watch curves live:

```bash
tensorboard --logdir ./ppo_catan_logs
```

Open <http://localhost:6006>.

---

## 185_ppo.py (MaskablePPO)

Script:
```
catanatron_experimental/catanatron_experimental/machine_learning/players/185_ppo.py
```

### Training modes

All modes accept `--save-path PATH` and `--log-dir PATH`. `--timesteps N` overrides the default for any mode.

| Flag | Default opponent | Default timesteps | Purpose |
|---|---|---|---|
| *(none)* | `WeightedRandomPlayer` | 500K | Fresh easy-opponent run |
| `--hard` | `AlphaBetaPlayer` | 500K | Fresh hard-opponent run |
| `--continue-training PATH` | `AlphaBetaPlayer` | 500K | Fine-tune a checkpoint vs. AlphaBeta |
| `--medium [--epsilon E]` | ε-greedy `ValueFunctionPlayer` | 15M | Fresh medium-opponent run |
| `--medium-continue PATH [--epsilon E]` | ε-greedy `ValueFunctionPlayer` | 5M | Fine-tune vs. ε-greedy ValueFunction |
| `--league` | Stage-mixed curriculum | 5M | Fresh league run |
| `--league-continue PATH [--start-stage N]` | Stage-mixed curriculum | 5M | Fine-tune league run |

Defaults: `--save-path` → `ppo_catan_model/`, `--log-dir` → `./ppo_catan_logs/`.

### Examples

```bash
# Fresh easy run, default save and log paths
python catanatron_experimental/catanatron_experimental/machine_learning/players/185_ppo.py

# Fresh league run, custom paths and 20M timesteps
python catanatron_experimental/catanatron_experimental/machine_learning/players/185_ppo.py \
    --league \
    --timesteps 20000000 \
    --save-path ppo_league \
    --log-dir ./ppo_catan_logs/league

# Continue a league checkpoint from stage 1 (medium)
python catanatron_experimental/catanatron_experimental/machine_learning/players/185_ppo.py \
    --league-continue ppo_league/league_model \
    --start-stage 1 \
    --save-path ppo_league_v2 \
    --log-dir ./ppo_catan_logs/league_v2
```

### League curriculum

Three tiers (`easy = WeightedRandom`, `medium = AlphaBeta depth=1`, `hard = ValueFunction`) with per-stage opponent-mix weights:

```
STAGE 0:  easy 0.70, medium 0.20, hard 0.10
STAGE 1:  easy 0.30, medium 0.50, hard 0.20
STAGE 2:  easy 0.20, medium 0.40, hard 0.40
```

Advancement: stage 0 → 1 when current-tier win rate ≥ 0.70 over the last 100 episodes; stage 1 → 2 when ≥ 0.50. Logged to `league/stage` and `league/win_rate_{easy,medium,hard}`.

### Reward channels

Composite reward from `CatanRewardWrapper`:

- **Resource flow** (`reward/ep_resource`): +0.05 per card gained, +0.05 per card spent in the same step a build landed, −0.05 per card held above the 9-card discard threshold.
- **Network position** (`reward/ep_position`): per-step delta of `network_position_score`, scaled ×0.3 (pip coverage by settlements/cities, resource diversity, ports, road count, reachable build-spot pip sums).
- **VP proximity** (`reward/ep_vp`): +1 per VP gained, plus a small knight bonus when largest-army progress is feasible.
- **Terminal** (`reward/ep_terminal`): ±15 on win/loss at episode end (0 on TURNS_LIMIT truncation).

Rolling 100-episode win rate logged as `reward/win_rate`.

---

## sc-hra.py (State-Conditioned HRA)

Script:
```
catanatron_experimental/catanatron_experimental/machine_learning/players/sc-hra.py
```

Three Double-DQN critics, one per reward channel (`resource`, `position`, `vp`), combined for action selection via a meta-network that outputs softmax weights conditioned on state. Critics train with experience replay and Polyak target updates; the meta-net trains as a retrospective bandit regressing weighted-Q against the discounted terminal reward.

### Training modes

```bash
# Single-env training (default --mode train)
python catanatron_experimental/catanatron_experimental/machine_learning/players/sc-hra.py \
    --timesteps 1000000 \
    --enemy random \
    --save-path schra_model \
    --log-dir ./schra_logs

# League training (vectorized SubprocVecEnv, same curriculum as 185_ppo)
python catanatron_experimental/catanatron_experimental/machine_learning/players/sc-hra.py \
    --league \
    --timesteps 100000000 \
    --save-path schraN5 \
    --log-dir ./ppo_catan_logs/schraN5 \
    --n-envs 15

# Resume a league checkpoint
python catanatron_experimental/catanatron_experimental/machine_learning/players/sc-hra.py \
    --league \
    --league-continue schraN5/checkpoint_league \
    --save-path schraN5 \
    --log-dir ./ppo_catan_logs/schraN5 \
    --timesteps 100000000

# Eval a saved checkpoint
python catanatron_experimental/catanatron_experimental/machine_learning/players/sc-hra.py \
    --mode eval \
    --model-path schraN5/league_final \
    --eval-games 100 \
    --enemy alphabeta
```

### Key flags

| Flag | Default | Purpose |
|---|---|---|
| `--mode {train,eval}` | `train` | Single-env training or eval (ignored when `--league` is set) |
| `--league` | off | Vectorized league training |
| `--league-continue PATH` | — | Resume from a `checkpoint_league/` directory |
| `--resume PATH` | — | Single-env resume from a `checkpoint/` directory |
| `--start-stage {0,1,2}` | `0` | Stage to resume from (overridden by the checkpoint's saved stage) |
| `--timesteps N` | `1_000_000` | Total env steps |
| `--n-envs N` | `15` | Parallel envs for `--league` |
| `--device {cpu,cuda,mps,gpu,auto}` | `cpu` | Compute device |
| `--enemy {random,value,alphabeta}` | `random` | Opponent for single-env modes |
| `--lr-critic`, `--lr-meta`, `--gamma`, `--epsilon-decay`, `--warmup`, `--checkpoint-freq` | see source | Hyperparameter overrides |
| `--save-path`, `--log-dir`, `--model-path`, `--eval-games` | see source | I/O |

### Resume safety

- The default ε and LR schedules are recomputed from the current `total_steps` (restored from the checkpoint) divided by `--timesteps`. **Keep `--timesteps` identical to the original run on resume**, or both schedules will shift (LR linearly, ε via the waypoints scaling).
- Replay buffer (200K samples), optimizer states, Q-normalizer running stats, meta-net weights, RNG state, league-stage value, and rolling stat deques are all persisted in `checkpoint_league/checkpoint.pt`.
- Reward-scale changes mid-run cause transient meta-net / Q-normalizer recalibration. The agent's response is usually visible on `omega/*` within ~minutes; see the in-source comments for the failure modes.

### Checkpoint layout (league mode)

Under `--save-path/`:
- `checkpoint_league/` — most recent full-state checkpoint, written every `--checkpoint-freq` env steps (default 25M). Contains `checkpoint.pt` (200MB+ with replay buffer) plus individual `critic_*.pt`, `target_critic_*.pt`, `meta_net.pt` for eval-only loads.
- `best_league/` — checkpoint at the highest observed 100-episode win rate.
- `league_final/` — weights at the end of training.

### TensorBoard scalars

| Group | Keys |
|---|---|
| `rollout/` | `ep_rew_mean`, `ep_len_mean`, `win_rate` |
| `channel/` | `resource`, `position`, `vp`, `terminal` (per-episode rolling means) |
| `league/` | `stage`, `win_rate_easy`, `win_rate_medium`, `win_rate_hard` |
| `train/` | `epsilon`, `lr_critic`, `lr_meta`, `critic_{0,1,2}_loss`, `meta_loss` |
| `omega/` | `resource`, `position`, `vp` plus `_std`, `_min`, `_max` |
| `time/` | `fps`, `iterations`, `time_elapsed`, `total_timesteps` |

---

## simulate_ppo.py — play a trained model against AlphaBeta / ValueFunction

```
simulate_ppo.py            (repo root)
```

Loads a trained PPO or SC-HRA checkpoint, plays N games against a chosen opponent, saves every game state to the DB for replay in the web GUI, and optionally opens the last game in your browser.

### Usage

```bash
# Default: league PPO model vs AlphaBeta(depth=2), 1 game, open in browser
python simulate_ppo.py

# Pick a model from the registry
python simulate_ppo.py --model best_league
python simulate_ppo.py --model medium
python simulate_ppo.py --model best_medium
python simulate_ppo.py --model schra
python simulate_ppo.py --model best_schra

# Point at any SC-HRA checkpoint directory directly
python simulate_ppo.py --schra-path continued_league/schraBest1/best_league

# Different opponent
python simulate_ppo.py --opponent value

# Multiple games, custom depth, no browser
python simulate_ppo.py --games 5 --depth 1 --no-gui

# Use a dedicated initial-placement model for the opening 4 placements,
# then hand off to --model for the rest of the game
python simulate_ppo.py --init-placement --model best_league

# Or use AlphaBeta for the opening placements only
python simulate_ppo.py --alphabeta-init --alphabeta-init-depth 2 --model best_league
```

### Model registry

Configured at the top of `simulate_ppo.py`. Each entry is a `(model_path, vecnormalize_path)` pair; SC-HRA entries don't have a VecNormalize and use `None`.

| `--model` | Backing path |
|---|---|
| `best` (default) | `continued_league/league_model.zip` |
| `league` | `ppo_league/league_model.zip` |
| `best_league` | `ppo_league/best_league/best_model.zip` |
| `medium` | `ppo_medium_eps/medium_model.zip` |
| `best_medium` | `ppo_medium_eps/best_medium/best_model.zip` |
| `schra` | `…/players/schra_model/checkpoint` |
| `best_schra` | `…/players/schra_model/best` |
| `schra_nsteps1` | `~/modal_downloads/schra-data/models/nsteps1/best_league_step_29000145` |
| `none` | no main model (only valid with `--init-placement` / `--alphabeta-init`) |

Edit `MODEL_REGISTRY` in the script to add your own. SC-HRA paths must be **directories** containing `critic_*.pt`, `target_critic_*.pt`, `meta_net.pt`, and (optionally) `checkpoint.pt`; PPO paths are `.zip` files.

### SC-HRA omega logging

When the main player is SC-HRA, every decision's ω weights and the chosen action's normalized per-channel Q are appended to a CSV under `schra_omega_logs/`. One file per game, named `omega_YYYYMMDD_HHMMSS_gameN_{BLUE,RED,draw}.csv`. The per-game mean / first / last ω are printed at the end of each game for a quick sanity check.

---

## Using a trained bot inside catanatron

PPO:
```python
from catanatron import Color
from catanatron_experimental.machine_learning.players.185_ppo import PPOPlayer

player = PPOPlayer(Color.BLUE)
```

SC-HRA: load via `simulate_ppo.SCHRAModelPlayer(color, model_path)`, since the hyphen in `sc-hra.py` blocks direct `import`.

## Core File overview

| File | Purpose |
|------|---------|
| `185_ppo.py` | MaskablePPO training (single-opponent + league) and `PPOPlayer` |
| `sc-hra.py` | SC-HRA training (single-env + vectorized league) and `SCHRAPlayer` |
| `simulate_ppo.py` | Play trained checkpoints vs. AlphaBeta / ValueFunction, save replays |
| `pyproject.toml` | Project dependencies (`gym`, `rl` extras) |

