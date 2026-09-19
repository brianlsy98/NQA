<div align="center" style="color-scheme: light dark; padding: 28px 20px; margin: 32px 0 24px;">
  <h1 style="color: light-dark(#404230, #d9d0c7); margin: 0 0 8px;">Noise-conditioned Q-Adjoint Anchoring</h1>
  <p style="color: light-dark(#5e6049, #aca795); margin: 0 0 18px;"><strong style="color: light-dark(#404230, #d9d0c7);">Preliminaries:</strong> <a href="https://arxiv.org/abs/2601.14234">Q-Adjoint Matching</a>, <a href="https://arxiv.org/abs/2605.01663">Flow Anchoring</a>, <a href="https://arxiv.org/abs/2512.10926">Decoupled Q-Chunking</a>, <a href="https://arxiv.org/abs/2605.01663">Noise-conditioned Q-Learning</a></p>
  <p>
    <a href="https://arxiv.org/pdf/2601.14234"><picture><source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/badge/Paper-d9d0c7?style=for-the-badge&amp;logo=arxiv&amp;logoColor=404230"><img alt="Paper" src="https://img.shields.io/badge/Paper-5e6049?style=for-the-badge&amp;logo=arxiv&amp;logoColor=d9d0c7"></picture></a>
    &nbsp;
    <a href="https://brianlsy98.github.io/nqa"><picture><source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/badge/Website-aca795?style=for-the-badge&amp;logo=githubpages&amp;logoColor=404230"><img alt="Website" src="https://img.shields.io/badge/Website-7c7e62?style=for-the-badge&amp;logo=githubpages&amp;logoColor=d9d0c7"></picture></a>
  </p>
  <p aria-label="NQA color palette">
    <img alt="#d9d0c7" src="https://img.shields.io/badge/%20-d9d0c7?style=flat-square" width="52" height="8">
    <img alt="#aca795" src="https://img.shields.io/badge/%20-aca795?style=flat-square" width="52" height="8">
    <img alt="#7c7e62" src="https://img.shields.io/badge/%20-7c7e62?style=flat-square" width="52" height="8">
    <img alt="#5e6049" src="https://img.shields.io/badge/%20-5e6049?style=flat-square" width="52" height="8">
    <img alt="#404230" src="https://img.shields.io/badge/%20-404230?style=flat-square" width="52" height="8">
  </p>
</div>

<p align="center">
  <img alt="NQA overview" src="./assets/NQA-Overview.svg" width="100%">
</p>

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Overview</h2>

Noise-conditioned Q-Adjoint Anchoring (NQA) is an offline-to-online reinforcement learning method with a noise-conditioned critic and a single-step flow policy. This repository contains the NQA implementation, baseline agents, and launch scripts for OGBench experiments and ablation studies.

Start with the setup below, then use the reproduction commands to run a single task or a benchmark suite.

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Setup</h2>

Run all commands from the repository root. The project uses Python 3.11 and [`uv`](https://docs.astral.sh/uv/) for environment management. Dependencies are defined in [`pyproject.toml`](pyproject.toml) and pinned in [`uv.lock`](uv.lock); the default environment includes `jax[cuda12]` for NVIDIA GPUs.

```bash
uv sync --locked
source .venv/bin/activate
```

For headless MuJoCo rendering:

```bash
export MUJOCO_GL=egl
```

Training logs to Weights & Biases by default. Sign in before launching experiments, or use offline logging:

```bash
wandb login
# Alternatively, store W&B logs locally:
# export WANDB_MODE=offline
```

Without activating the environment, prefix Python and shell-script commands with `uv run`.

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Reproducing Paper Results</h2>

### Run NQA on a single task

The following command uses the configuration in [`bash_scripts/ogbench_run/cube-triple/nqa.sh`](bash_scripts/ogbench_run/cube-triple/nqa.sh) for `cube-triple` task 2:

```bash
python main.py \
  --run_group=nqa \
  --tags=baseline \
  --seed=0 \
  --env_name=cube-triple-play-singletask-task2-v0 \
  --agent=agents/nqa.py \
  --agent.discount=0.995 \
  --agent.action_horizon_length=3 \
  --agent.inv_temp=1 \
  --agent.tr_bound=3 \
  --agent.expectile=0.9 \
  --horizon_length=5
```

By default, training runs for 1,000,000 offline steps followed by 500,000 online steps, with evaluation every 50,000 steps over 50 episodes. Override these with `--offline_steps`, `--online_steps`, `--eval_interval`, and `--eval_episodes`.

### Run benchmark suites and baselines

Environment-specific configurations are in [`bash_scripts/ogbench_run/`](bash_scripts/ogbench_run/). Each environment directory contains `nqa.sh` and `baseline.sh` launchers. For example:

```bash
# NQA on all five antmaze-giant tasks.
bash bash_scripts/ogbench_run/antmaze-giant/nqa.sh

# Baselines on the same tasks.
bash bash_scripts/ogbench_run/antmaze-giant/baseline.sh
```

These scripts run experiments sequentially. Check the seed lists, task lists, and method lists before launching: the antmaze-giant NQA launcher currently runs seeds 0–2, while its baseline launcher runs seed 0. Adjust the seed lists to match the experiment coverage you want to reproduce. Baselines include IDQL (`agents/ifql.py`), DSRL, QAM, DQC, ReBRAC, FQL, CGQ, and FAN.

### Configure 100M datasets

To obtain the 100M datasets, follow the [large-dataset instructions in the horizon-reduction repository](https://github.com/seohongpark/horizon-reduction#using-large-datasets).

The `humanoidmaze-giant-100M`, `cube-quadruple-100M`, and `puzzle-4x6-100M` launchers read dataset shards from `${OGBENCH_DIR}/data/`. Set `OGBENCH_DIR` to the parent of your `data` directory, with the following layout:

```text
${OGBENCH_DIR}/data/
├── humanoidmaze-giant-navigate-100m-v0/
├── cube-quadruple-play-100m-v0/
└── puzzle-4x6-play-100m-v0/
```

Each dataset directory should contain its `.npz` shards. Then launch the relevant experiment:

```bash
export OGBENCH_DIR=/path/to/ogbench
bash bash_scripts/ogbench_run/puzzle-4x6-100M/nqa.sh
```

For a direct `main.py` invocation, pass the dataset directory with `--ogbench_dataset_dir=/path/to/dataset`.

### Run ablations and observation studies

| Scripts | Experiment |
| --- | --- |
| [`bash_scripts/ablation/sensitivity/`](bash_scripts/ablation/sensitivity/) | Inverse-temperature and trust-region bound sweeps. |
| [`bash_scripts/ablation/actionh/`](bash_scripts/ablation/actionh/) | Action horizon ablations. |
| [`bash_scripts/ablation/horizon/`](bash_scripts/ablation/horizon/) | Chunk horizon ablations. |
| [`bash_scripts/ablation/kappa/`](bash_scripts/ablation/kappa/) | Expectile sweeps. |
| [`bash_scripts/ablation/qaa_nqc/`](bash_scripts/ablation/qaa_nqc/) | Critic ablations. |
| [`bash_scripts/observation/`](bash_scripts/observation/) | QAM comparisons and trajectory visualization. |
| [`bash_scripts/param_tuning/`](bash_scripts/param_tuning/) | Baseline hyperparameter tuning. |

For example:

```bash
bash bash_scripts/ablation/sensitivity/antmaze-giant.sh
```

Run configurations, CSV metrics, and checkpoints are stored under `exp/nqa/<run_group>/<env_name>/seed_<seed>/<experiment_id>/` by default. Evaluation success rates are recorded in `eval.csv`.

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Repository Layout</h2>

| Path | Description |
| --- | --- |
| [`main.py`](main.py) | Offline-to-online training entrypoint. |
| [`agents/nqa.py`](agents/nqa.py) | NQA agent implementation and default configuration. |
| [`agents/`](agents/) | Baseline agents and ablation implementations. |
| [`envs/`](envs/) | OGBench and D4RL environment and dataset utilities. |
| [`utils/`](utils/) | Dataset, network, evaluation, and logging utilities. |
| [`bash_scripts/`](bash_scripts/) | Benchmark, ablation, tuning, and visualization launchers. |
| [`assets/`](assets/) | Overview figure and result plots. |

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Acknowledgments</h2>

This codebase is built on top of [QC](https://github.com/colinqiyangli/qc), [DQC](https://github.com/ColinQiyangLi/dqc), [FQL](https://github.com/seohongpark/fql), and [FAN](https://github.com/brianlsy98/FAN).
