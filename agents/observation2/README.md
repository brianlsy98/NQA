# Observation agents

- `agents/ablation/`: QAM-DQC, QAM-NQC, and QAA-DQC (still used by the ablation experiments).
- `agents/observation1/`: the four SDE/ODE endpoint/QGF variants; QAM itself remains in `agents/qam.py`.
- `agents/observation2/nfql.py`: one configurable NFQL implementation. Scalar arms use the existing `agents/fql.py` unchanged.

| Arm | Agent file | `--horizon_length` | `--agent.action_chunking` | Policy execution horizon |
| --- | --- | ---: | --- | ---: |
| FQL-TD(1) | `agents/fql.py` | 1 | False | 1 |
| FQL-TD(5) | `agents/fql.py` | 5 | False | 1 |
| FQL-QC(5) | `agents/fql.py` | 5 | True | 5 |
| NFQL-TD(1) | `agents/observation2/nfql.py` | 1 | False | 1 |
| NFQL-TD(5) | `agents/observation2/nfql.py` | 5 | False | 1 |
| NFQL-QC(5) | `agents/observation2/nfql.py` | 5 | True | 5 |

All six use FQL's BC flow matching, one-step policy distillation, and Q maximization.
NFQL replaces the scalar critic with a noise-conditioned critic and an auxiliary
expectile Z critic (kappa=0.9). Its critic input noise is also used to generate
the next one-step policy action in the Bellman target. The actor maximizes a
sample of noise-conditioned Q with independent return noise. Z is used only
for value learning; no additional Z actor objective or FAN anchoring penalty
is added.

The five-step TD arms still use the five-step cumulative discounted reward and
gamma^5 bootstrap, but condition on and execute only one action. QC arms
condition on and execute all five actions. Invalid sequences are masked in
both NFQL Q and Z losses. Existing FQL behavior is reused for scalar critics.

Run from the repository root:

```bash
bash bash_scripts/observation/fql_vs_critic_variants.sh
```

This launcher covers all three tasks in `param_observation.tex`, with alpha=3
for AntMaze-Large and alpha=300 for Cube-Double/Puzzle-4x4, one seed (0), and
kappa=0.9 for NFQL. Alpha is FQL's distillation coefficient, not inverse
temperature. It uses a separate run group to avoid mixing old QAM results.
Edit the seed list for multi-seed experiments; no training is started by setup.

For individual runs, set `--horizon_length=1` for TD(1) and
`--horizon_length=5` for TD(5)/QC(5): `main.py` overrides the config's horizon
with its global flag. Set `--agent.action_chunking=False` for TD and `True`
for QC (there is no top-level `--action_chunking` flag). NFQL defaults to
horizon 5 with chunking enabled and also supports other positive horizons.
The six arm labels are preserved in run tags, not registered as separate agents.
The old QAM critic launcher is retained for reproducing prior runs.
