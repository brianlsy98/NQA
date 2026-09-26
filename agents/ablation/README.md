# Policy/critic ablations

These entry points use the standard `main.py` training interface. Pass the
following flags alongside your environment and training settings:

| Variant | Agent flags |
| --- | --- |
| QAM + FQL, expected-return critic | `--agent=agents/ablation/qamf.py --agent.use_nqc=False` |
| QAM + FQL, noise-conditioned critic | `--agent=agents/ablation/qamf.py --agent.use_nqc=True` |
| FAN + noise-conditioned Q-chunking | `--agent=agents/ablation/fan_nqc.py` |
| Q-Adjoint Anchoring, expected-return critic | `--agent=agents/ablation/qaa.py` |

All default to a five-step critic backup and five-action execution. Set
`--horizon_length=5` explicitly when launching. QAMF and QAA also support
`--agent.action_chunking=False`: the policy executes one action and Q is
conditioned on that single action, while the backup remains five-step TD.
FAN-NQC requires action chunking.

For NQC with one-action execution, pass `--agent.policy_execution_horizon=1`
while keeping `--agent.action_chunking=True` and `--horizon_length=5`.
Both QAMF-NQC and FAN-NQC then condition Q on all five dataset actions
plus the one-action next-policy noise, but train Z and the actor on just
the first action. Z supplies policy improvement, marginalizing the
unexecuted chunk suffix as in NQA. FAN's short-policy mode retains its
flow-anchoring actor/backup penalties but does not additionally optimize
full-chunk Q, which cannot evaluate a one-action policy output.
The default policy horizon remains the full critic action horizon.

QAMF trains the BC flow and QAM adjoint-matching teacher, then trains a
one-step actor with `fql_alpha * distillation_MSE - Q`. The distillation
target is the QAM flow, not the BC flow. `inv_temp` controls QAM's adjoint
strength; `fql_alpha` independently controls FQL distillation. Both critic
modes bootstrap using the deployed one-step actor. In NQC mode, Q uses
the same noise that generates the next action, Z uses expectile regression
(`expectile=0.9`), adjoints use Z gradients, and FQL maximizes a sample of
noise-conditioned Q with independent return noise. Without NQC, all value
terms use ordinary expected-return Q. QAMF (including NQC mode), QAA, FAN,
FAN-NQC, and NQA draw directly from their one-step policies without critic-based
candidate selection, for both deployment and TD targets. Noise-conditioned
targets retain the noise used to generate the next action.
The separate QAA-DQC agent still scores candidates using its action critic.
The humanoidmaze launcher sets `horizon_length=1` and `action_chunking=False` for QAMF,
QAA, and FAN: single-action policies/critics with one-step TD backups.
QAMF-NQC and FAN-NQC retain five-step critic chunks and one-action policies.
NQA remains excluded from launches; historical results retain their original
sampling configurations.

FAN-NQC reuses `agents/fan.py` when its policy and critic horizons match,
including both actor and critic flow-anchoring penalties.
QAA retains NQA's straight-path adjoint anchoring, but uses an ordinary
expected-return Q gradient and TD loss, without Z, expectiles, or DQC.

CPU regression tests:

```sh
JAX_PLATFORMS=cpu .venv/bin/python -m unittest discover -s tests -p 'test_policy_ablations.py' -v
```
