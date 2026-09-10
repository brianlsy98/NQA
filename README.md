<div align="center" style="color-scheme: light dark; padding: 28px 20px; margin: 32px 0 24px;">
  <h1 style="color: light-dark(#404230, #d9d0c7); margin: 0 0 8px;">Noise-conditioned Q-Adjoint Anchoring</h1>
  <p style="color: light-dark(#5e6049, #aca795); margin: 0 0 18px;"><strong style="color: light-dark(#404230, #d9d0c7);">Keywords:</strong> <a href="https://arxiv.org/abs/2601.14234">Q-Adjoint Matching</a>, <a href="https://arxiv.org/abs/2605.01663">Flow Anchoring</a>, <a href="https://arxiv.org/abs/2512.10926">Decoupled Q-Chunking</a>, <a href="https://arxiv.org/abs/2605.01663">Noise-conditioned Q-Learning</a></p>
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

Q-learning with Adjoint Matching (QAM) uses [Adjoint Matching](https://arxiv.org/abs/2409.08861) to fine-tune a flow policy toward the optimal behavior-regularized solution efficiently.

This repository contains the training code, experiment command generators, and released experiment data for reproducing the paper results.

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Setup</h2>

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

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Repository Layout</h2>

| Path | Description |
| --- | --- |
| `main.py` | Main offline-to-online training entrypoint. |
| `agents/` | Agent implementations, including QAM and baselines. |
| `envs/` | OGBench and D4RL environment/data loading utilities. |
| `utils/` | Dataset, model, diffusion, and Flax helper utilities. |
| `bash_scripts/` | Launch scripts for the main results, ablations, and observation studies. |
| `exp_data/` | Released experiment data and plotting examples. |
| `assets/` | README figures and additional result plots. |

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Reproducing Paper Results</h2>

The commands below reproduce the three QAM variants on `cube-triple-task2`.

```bash
# QAM_EDIT
MUJOCO_GL=egl uv run python main.py --run_group=reproduce --agent=agents/qam.py --tags=QAM_EDIT --seed=10001 --env_name=cube-triple-play-singletask-task2-v0 --sparse=False --horizon_length=5 --agent.action_chunking=True --agent.inv_temp=3.0 --agent.fql_alpha=0.0 --agent.edit_scale=0.1

# QAM_FQL
MUJOCO_GL=egl uv run python main.py --run_group=reproduce --agent=agents/qam.py --tags=QAM_FQL --seed=10001 --env_name=cube-triple-play-singletask-task2-v0 --sparse=False --horizon_length=5 --agent.action_chunking=True --agent.inv_temp=10.0 --agent.fql_alpha=300.0 --agent.edit_scale=0.0

# QAM
MUJOCO_GL=egl uv run python main.py --run_group=reproduce --agent=agents/qam.py --tags=QAM --seed=10001 --env_name=cube-triple-play-singletask-task2-v0 --sparse=False --horizon_length=5 --agent.action_chunking=True --agent.inv_temp=3.0 --agent.fql_alpha=0.0 --agent.edit_scale=0.0
```

Launch scripts covering every environment, ablation, and observation study are in [`bash_scripts/`](bash_scripts/).

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Experiment Data</h2>

Released experiment data is available in [`exp_data/`](exp_data/). See [`exp_data/README.md`](exp_data/README.md) for the data format, update notes, and a pointer to the plotting notebook.

To obtain the 100M datasets, follow the large-dataset instructions in the [horizon-reduction repository](https://github.com/seohongpark/horizon-reduction?tab=readme-ov-file#using-large-datasets).

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Notes</h2>

<blockquote style="color-scheme: light dark; background-color: light-dark(#d9d0c7, #404230); border-left: 4px solid light-dark(#7c7e62, #aca795); color: light-dark(#404230, #d9d0c7); padding: 12px 16px;">
  <strong style="color: light-dark(#5e6049, #aca795);">Update 05-09:</strong> There was a bug in the QSM implementation. The issue was fixed, affected experiments were rerun, and the paper and released data were updated. See <a href="exp_data/README.md">exp_data/README.md</a> for details.
</blockquote>

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Acknowledgments</h2>

This codebase is built on top of [QC](https://github.com/colinqiyangli/qc), [DQC](https://github.com/ColinQiyangLi/dqc), [FQL](https://github.com/seohongpark/fql), [Value Flows](https://github.com/chongyi-zheng/value-flows), and [FAN](https://github.com/brianlsy98/FAN).

<h2 style="color-scheme: light dark; color: light-dark(#404230, #d9d0c7); border-bottom: 2px solid light-dark(#aca795, #7c7e62); padding-bottom: 0.3em;">Citation</h2>

```bibtex
@article{li2026qam,
  author = {Qiyang Li and Sergey Levine},
  title  = {Q-learning with Adjoint Matching},
  conference = {arXiv Pre-print},
  year = {2026},
  url = {http://arxiv.org/abs/2601.14234},
}
```
