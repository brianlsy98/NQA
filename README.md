&nbsp;
<div id="user-content-toc" style="margin-bottom: 40px;margin-top: 60px">
  <ul align="center" style="list-style: none;">
    <summary>
      <h1>Q-learning with Adjoint Matching</h1>
      <br>
      <h2>[<a href="https://arxiv.org/pdf/2601.14234">Paper</a>]
       &emsp;|&emsp; [<a href="https://colinqiyangli.github.io/qam">Website</a>]</h2>
    </summary>
  </ul>
</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="./assets/title-light.png">
    <source media="(prefers-color-scheme: dark)" srcset="./assets/title-dark.png">
    <img alt="teaser figure" src="./assets/title-light.png" width="57.5%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="./assets/bar-light-updated-05-09.png">
    <source media="(prefers-color-scheme: dark)" srcset="./assets/bar-dark-updated-05-09.png">
    <img alt="bar plot" src="./assets/bar-light-updated-05-09.png" width="41.8%">
  </picture>
</p>

## Overview

Q-learning with Adjoint Matching (QAM) uses [Adjoint Matching](https://arxiv.org/abs/2409.08861) to fine-tune a flow policy toward the optimal behavior-regularized solution efficiently.

This repository contains the training code, experiment command generators, and released experiment data for reproducing the paper results.

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for Python, virtual environment, and dependency management. The top-level dependencies in [`pyproject.toml`](pyproject.toml) mirror the environment requirements from `../qam/requirements.txt`, with JAX installed using the CUDA-enabled wheel extra for GPU support. Resolved package versions are pinned in [`uv.lock`](uv.lock).

Use Python 3.11. The checked-in `.python-version` file lets `uv` select the right interpreter automatically when it is available. From a fresh checkout:

```bash
uv venv
uv sync
```

You can either activate the environment for an interactive shell:

```bash
source .venv/bin/activate
python main.py --help
```

or run commands through `uv` without activation:

```bash
uv run python main.py --help
```

The default lockfile installs `jax[cuda12]` for NVIDIA GPU support. If you change dependencies, update the lockfile and resync:

```bash
uv lock
uv sync
```

## Repository Layout

| Path | Description |
| --- | --- |
| `main.py` | Main offline-to-online training entrypoint. |
| `agents/` | Agent implementations, including QAM and baselines. |
| `envs/` | OGBench and D4RL environment/data loading utilities. |
| `utils/` | Dataset, model, diffusion, and Flax helper utilities. |
| `experiments/` | Scripts that generate reproduction commands. |
| `exp_data/` | Released experiment data and plotting examples. |
| `assets/` | README figures and additional result plots. |

## Reproducing Paper Results

The commands below reproduce the three QAM variants on `cube-triple-task2`.

```bash
# QAM_EDIT
MUJOCO_GL=egl uv run python main.py --run_group=reproduce --agent=agents/qam.py --tags=QAM_EDIT --seed=10001 --env_name=cube-triple-play-singletask-task2-v0 --sparse=False --horizon_length=5 --agent.action_chunking=True --agent.inv_temp=3.0 --agent.fql_alpha=0.0 --agent.edit_scale=0.1

# QAM_FQL
MUJOCO_GL=egl uv run python main.py --run_group=reproduce --agent=agents/qam.py --tags=QAM_FQL --seed=10001 --env_name=cube-triple-play-singletask-task2-v0 --sparse=False --horizon_length=5 --agent.action_chunking=True --agent.inv_temp=10.0 --agent.fql_alpha=300.0 --agent.edit_scale=0.0

# QAM
MUJOCO_GL=egl uv run python main.py --run_group=reproduce --agent=agents/qam.py --tags=QAM --seed=10001 --env_name=cube-triple-play-singletask-task2-v0 --sparse=False --horizon_length=5 --agent.action_chunking=True --agent.inv_temp=3.0 --agent.fql_alpha=0.0 --agent.edit_scale=0.0
```

Additional reproduction commands can be generated from the scripts in `experiments/`.

## Experiment Data

Released experiment data is available in [`exp_data/`](exp_data/). See [`exp_data/README.md`](exp_data/README.md) for the data format, update notes, and a pointer to the plotting notebook.

To obtain the 100M datasets for `puzzle-4x4` and `cube-quadruple`, follow the large-dataset instructions in the [horizon-reduction repository](https://github.com/seohongpark/horizon-reduction?tab=readme-ov-file#using-large-datasets).

## Notes

Update 05-09: There was a bug in the QSM implementation. The issue was fixed, affected experiments were rerun, and the paper and released data were updated. See [`exp_data/README.md`](exp_data/README.md) for details.

## Acknowledgments

This codebase is built on top of [QC](https://github.com/colinqiyangli/qc).

## Citation

```bibtex
@article{li2026qam,
  author = {Qiyang Li and Sergey Levine},
  title  = {Q-learning with Adjoint Matching},
  conference = {arXiv Pre-print},
  year = {2026},
  url = {http://arxiv.org/abs/2601.14234},
}
```
