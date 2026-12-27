<div align="center" style="color-scheme: light dark; padding: 28px 20px; margin: 32px 0 24px;">
  <h1 style="color: light-dark(#404230, #d9d0c7); margin: 0;">Noise-conditioned Q-Adjoint Anchoring</h1>
  <h3 style="margin: 12px 0;"><a href="https://arxiv.org/abs/2612.35966">Paper</a> · <a href="https://brianlsy98.github.io/posts/nqa/">Website</a></h3>
  <img alt="NQA overview" src="./assets/NQA-Overview.svg" width="100%">
</div>

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Overview</h2>

Noise-conditioned Q-Adjoint Anchoring (NQA) is an inference- *and* training-efficient off-policy reinforcement learning (RL) algorithm evaluated on offline-to-online RL tasks. NQA is both highly efficient and expressive, building upon the theory of adjoint matching (left in the above figure) and distributional RL (right in the above figure).

The left panel compares NQA with other offline-to-online RL methods. The right panel shows results for HumanoidMaze Giant with a critic horizon of 15. See [Configure 100M datasets](#configure-100m-datasets) for the corresponding command.

<p align="center">
  <img alt="NQA performance results" src="./assets/NQA-Performance.svg" width="100%">
</p>

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Setup</h2>

Run all commands from the repository root. The project uses Python 3.11 and [`uv`](https://docs.astral.sh/uv/) for environment management. Dependencies are defined in [`pyproject.toml`](pyproject.toml) and pinned in [`uv.lock`](uv.lock); the default environment includes `jax[cuda12]` for NVIDIA GPUs.

```bash
uv sync --locked
source .venv/bin/activate
```

The OGBench experiments use the default installation. For legacy D4RL environments, run `uv sync --locked --extra d4rl` and use `uv run --extra d4rl` when running through uv.

To check the installation without downloading datasets or signing in to W&B, run

```bash
JAX_PLATFORMS=cpu python -m unittest discover -s tests -v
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

The following command uses the configuration in [`bash_scripts/ogbench_run/cube-triple/nqa.sh`](bash_scripts/ogbench_run/cube-triple/nqa.sh):

```bash
python main.py \
  --run_group=nqa \
  --tags=baseline \
  --seed=0 \
  --env_name=cube-triple-play-singletask-task2-v0 \
  --agent=agents/nqa.py \
  --agent.discount=0.995 \
  --agent.policy_execution_horizon=3 \
  --agent.inv_temp=1 \
  --agent.tr_bound=3 \
  --agent.expectile=0.9 \
  --horizon_length=5
```

By default, training runs for 1,000,000 offline steps followed by 500,000 online steps, with evaluation every 50,000 steps over 50 episodes. Override these with `--offline_steps`, `--online_steps`, `--eval_interval`, and `--eval_episodes`.

For a short check, append `--offline_steps=2 --online_steps=7 --start_training=5 --eval_episodes=1 --dataset_proportion=0.01` to the command above. The first run downloads the dataset. The fraction applies after loading. Use a separate `--run_group` for a fresh run with the same settings.

The run seed initializes Python, NumPy, JAX, the training environment, and its action space. The evaluation environment and its action space use the next seed. GPU computations can still produce small numerical differences between runs.

### Run benchmark suites and baselines

Environment-specific configurations are in [`bash_scripts/ogbench_run/`](bash_scripts/ogbench_run/). Each environment directory contains `nqa.sh` and `baseline.sh` launchers. For example:

```bash
# NQA on all five antmaze-giant tasks.
bash bash_scripts/ogbench_run/antmaze-giant/nqa.sh

# Baselines on the same tasks.
bash bash_scripts/ogbench_run/antmaze-giant/baseline.sh
```

These scripts run experiments sequentially. Check the seed lists, task lists, and method lists before launching. Adjust the seed lists to match the experiment coverage you want to reproduce. Baselines include IDQL (`agents/ifql.py`), DSRL, QAM, DQC, ReBRAC, FQL, CGQ, and FAN.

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

For a direct `main.py` invocation, pass the dataset directory with `--ogbench_dataset_dir=/path/to/dataset`. Each training shard needs its matching `-val.npz` file. With `--dataset_proportion=0.5`, the loader uses the first half of the training rows in every shard.

The HumanoidMaze Giant launcher defaults to a critic horizon of 5 and eight seeds for the main benchmark. For the four-seed, horizon-15 setting in [Table 2 of the paper](https://arxiv.org/pdf/2612.35966), run

```bash
HORIZON_LENGTH=15 bash bash_scripts/ogbench_run/humanoidmaze-giant-100M/nqa.sh 0 1 2 3
```

### Checkpoints and evaluation

Runs write `flags.json`, `eval.csv`, and the final `params_<step>.pkl` to `exp/nqa/<run_group>/<env_name>/seed_<seed>/<experiment_id>/` by default. The standard run produces `params_1500000.pkl`.

- `--save_interval` controls offline checkpoint frequency. Set `--online_save_interval=50000` to also save every 50,000 online steps.
- `--auto_cleanup=False` keeps intermediate checkpoints after training. The final checkpoint is always retained.
- Rerunning an interrupted experiment resumes from its latest recorded offline checkpoint. The online replay buffer and random streams are not restored. Online training starts over. A completed run is skipped.

Use a trusted checkpoint and install FFmpeg to render a rollout. Replace `RUN_DIR` with the directory containing `flags.json` and the checkpoint.

```bash
MUJOCO_GL=egl python -m utils.render_video --run_dir=RUN_DIR --episodes=1 --nosuccesses_only
```

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Repository Layout</h2>

| Path | Description |
| --- | --- |
| [`main.py`](main.py) | Offline-to-online training entrypoint. |
| [`agents/nqa.py`](agents/nqa.py) | NQA agent implementation and default configuration. |
| [`agents/`](agents/) | NQA and baseline agents. |
| [`envs/`](envs/) | OGBench environment and dataset utilities. |
| [`utils/`](utils/) | Dataset, network, evaluation, and logging utilities. |
| [`bash_scripts/`](bash_scripts/) | Benchmark and baseline launchers. |
| [`assets/`](assets/) | Overview figure and result plots. |

## Citation

```bibtex
@article{lee2026nqa,
  title   = {Noise-conditioned {Q}-Adjoint Anchoring},
  author  = {Lee, Sungyoung and Lee, Dongsu and Kim, Dongjun and Pingali, Keshav K.},
  journal = {arXiv preprint arXiv:2612.35966},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.35966}
}
```

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Acknowledgments</h2>

This codebase is built on top of [QAM](https://github.com/ColinQiyangLi/qam) and [FAN](https://github.com/brianlsy98/FAN).
