# NQA — Noise‑conditioned Q‑Adjoint Matching (`nqa.py`)

This note states the three learning updates exactly as implemented in `nqa.py` and
argues why each is mathematically valid:

1. **Value update** (`critic_loss`),
2. **Offline policy update** (`actor_loss`, `online=False`),
3. **Online policy update** (`actor_loss`, `online=True`).

### Notation

| symbol | meaning | code |
|---|---|---|
| $s,\,s'$ | obs, and obs after the $H$‑step chunk | `observations`, `next_observations[...,-1,:]` |
| $a^{1:H}$ | full action chunk, flattened | `batch_action_chunks` |
| $a^{1:H_a}$ | first‑$H_a$ chunk, flattened (dim $d$) | `batch_actions` |
| $\gamma,\,H,\,H_a,\,\tau,\,c,\,N$ | discount, Q‑horizon, actor‑chunk len, expectile, trust bound, flow steps | `discount`,`horizon_length`,`action_horizon_length`,`expectile`,`tr_bound`,`flow_steps` |
| $\varepsilon,n$ | $\sim\mathcal N(0,I_d)$ | `noise`, `n` |
| $Q,\bar Q$ | critic $Q(s,[a^{1:H},\varepsilon])$ and its Polyak target | `critic`, `target_critic` |
| $Z$ | expectile value $Z(s,a^{1:H_a})$ (no target net) | `critic_z` |
| $v(s,x,t)$ | BC velocity field | `actor_bc_flow` |
| $\pi(s,\varepsilon)$ | one‑step actor (clipped to $[-1,1]$) | `actor_one_step` |

Ensemble heads are averaged; $\mathrm{sg}[\cdot]$ = stop‑gradient; $h=1/N$. From
`sample_sequence`, each chunk carries the **discounted $H$‑step return**
$R=\sum_{j=0}^{H-1}\gamma^j r_j$ (`rewards[...,-1]`), a bootstrap mask $m$
(`masks[...,-1]`, $=0$ iff the chunk hit a true termination), and a validity flag
$\nu\in\{0,1\}$ (`valid[...,-1]`, $=0$ for chunks that cross an episode boundary).

---

## 1. Value update (`critic_loss`)

With $a'=\mathrm{clip}(\pi(s',\varepsilon),-1,1)$ and a fresh $n$:

$$
y_Q = R + \gamma^{H}\,m\,Z(s',a'),
\qquad
\mathcal L_Q=\mathbb E\big[\,\nu\,\big(Q(s,[a^{1:H},\varepsilon])-\mathrm{sg}[y_Q]\big)^2\big],
$$

$$
y_Z=\bar Q(s,[a^{1:H},n]),
\qquad
\mathcal L_Z=\mathbb E\big[\,\ell^\tau_2\!\big(y_Z-Z(s,a^{1:H_a})\big)\big],
\quad
\ell^\tau_2(u)=\big|\tau-\mathbb 1[u<0]\big|\,u^2 .
$$

Total: $\mathcal L_{\text{value}}=\mathcal L_Q+\mathcal L_Z$. Only $\bar Q$ is Polyak‑updated
(rate `tau`); $Z$ has no target network; both targets are stop‑gradiented.

**Why it is valid.**

* **$Q$ is a contraction‑based TD regression.** Because $R$ is the discounted
  $H$‑step return and $m$ suppresses bootstrapping past true terminations,
  $y_Q=(\mathcal T^{H}Z)(s,a^{1:H})$ is the $H$‑step Bellman target for the chunked
  policy. The $H$‑step Bellman operator $\mathcal T^{H}$ is a $\gamma^{H}$‑contraction
  in $\lVert\cdot\rVert_\infty$, so it has a unique fixed point; minimizing the squared
  TD error against a **stop‑gradient Polyak target** is exactly semi‑gradient fitted
  iteration, a convergent stochastic approximation of that fixed point (under
  realizability/coverage). The flag $\nu$ removes boundary‑crossing chunks, so the
  loss is unbiased on well‑formed data. Finally, $y_Q$ does **not** depend on the
  noise input $\varepsilon$, so the least‑squares minimizer over the noise slot is
  $\varepsilon$‑constant: $Q$ is the well‑defined noise‑marginal chunk value.

* **$Z$ is consistent expectile regression.** The $\tau$‑expectile is the *unique*
  minimizer of $\mathbb E[\ell^\tau_2(\cdot)]$ (Newey–Powell), so $Z(s,a^{1:H_a})$
  consistently estimates the $\tau$‑expectile of $\bar Q(s,[a^{1:H},n])$ over the
  in‑data chunk completions and noise. With $\tau=0.9$ this is an **optimistic upper
  expectile** approximating $\max$ over *in‑support* actions without ever evaluating
  $Q$ at out‑of‑distribution actions — the IQL mechanism that controls extrapolation /
  over‑estimation. Together, ($Q$ bootstraps from $Z$; $Z$ is an expectile of $\bar Q$)
  is the standard IQL evaluation pair, a valid in‑support policy‑evaluation operator.

---

## 2. Offline policy update (`actor_loss`, `online=False`)

$\mathcal L^{\text{off}}_\pi=\mathcal L_{\text{BC}}+\mathcal L_{\text{adj}}$.

**Behavior‑cloning flow (CFM).** $x_0\sim\mathcal N(0,I)$, $x_1=a^{1:H_a}$,
$t\sim U[0,1]$, $x_t=(1-t)x_0+tx_1$:

$$
\mathcal L_{\text{BC}}=\mathbb E\big[\,\nu\,\lVert v(s,x_t,t)-(x_1-x_0)\rVert^2\big].
$$

**Adjoint matching.** Sample $\varepsilon$, set $a=\mathrm{clip}(\pi(s,\varepsilon),-1,1)$,
collocation points $t_i=ih$ and $x_i=\varepsilon+ih\,(\mathrm{sg}[a]-\varepsilon)$, and
base drift $b(x,t)=2v(s,x,t)-x/t$. Terminal adjoint and backward (lean‑adjoint)
recursion:

$$
\lambda^{(N)}=-\nabla_a Z(s,\mathrm{sg}[a]),
\qquad
\lambda^{(i)}=\lambda^{(i+1)}+h\,\big[\partial_x b(x_i,\,t_i+h)\big]^{\!\top}\lambda^{(i+1)} .
$$

With the SOC schedule $\sigma_i=\sqrt{2(1-t_i+h)/(t_i+h)}$:

$$
y_i=\varepsilon+v(s,x_i,t_i)-\mathrm{clip}\!\Big(\tfrac{\sigma_i^2}{2}\,\lambda^{(i)},\ \pm c\Big),
\qquad
\mathcal L_{\text{adj}}=\mathbb E\Big[\textstyle\sum_{i=0}^{N-1}\big\lVert \tfrac{2}{\sigma_i}\,(a-\mathrm{sg}[y_i])\big\rVert^2\Big].
$$

**Why it is valid.**

* **BC term.** The minimizer of $\mathcal L_{\text{BC}}$ is
  $v^*(s,x,t)=\mathbb E[x_1-x_0\mid x_t,s]$ (flow‑matching consistency), whose ODE
  $\dot X_t=v^*(s,X_t,t)$ transports $\mathcal N(0,I)$ to the behavior action law
  $\beta(\cdot\mid s)$. So $v$ consistently models the behavior policy.

* **Adjoint = exact co‑state.** $\lambda^{(i)}$ is the forward‑Euler discretization of
  the lean adjoint ODE $\dot\lambda=-(\partial_x b)^\top\lambda$ with terminal value
  $\nabla_{X_1}[-Z]$, whose solution is $\lambda(t)=\nabla_{X_t}[-Z(X_1)]$ — the exact
  sensitivity of the (negative) terminal value to the state; each step's VJP is the
  exact transpose‑Jacobian. Hence $-\mathrm{clip}(\tfrac{\sigma^2}{2}\lambda^{(i)},\pm c)$
  is a bounded **ascent step on $Z$** transported along the flow.

* **Objective it optimizes.** By the memoryless‑schedule stochastic‑optimal‑control
  theory of adjoint matching (Domingo‑Enrich et al., 2024), the control that tilts the
  base flow's terminal law toward $\propto e^{Z}$ has drift correction
  $\propto-\sigma_t^2\nabla(\cdot)$ — exactly $y_i$ — and the weight
  $(2/\sigma_i)^2\propto 1/\sigma_i^2$ is the **Girsanov inverse‑variance factor** that
  makes $\mathcal L_{\text{adj}}$ an unbiased empirical estimate of the path‑space
  $\mathrm{KL}$ between the controlled and the value‑tilted flow. Its minimizer is the
  **value‑tilted policy**, and $\mathrm{clip}(\cdot,\pm c)$ is a KL trust region,
  making it a conservative, well‑posed policy‑improvement step. Because $v_i$,
  $\lambda^{(i)}$, $\nabla Z$ and $a$'s critic gradient are all stop‑gradiented,
  $\mathcal L_{\text{adj}}$ trains only $\pi$ and $\mathcal L_{\text{BC}}$ only $v$ — two
  cleanly decoupled least‑squares problems.

---

## 3. Online policy update (`actor_loss`, `online=True`)

Identical to §2 **except the schedule is the constant** $\sigma_i\equiv 2$ (line 132).
Therefore the weight becomes $2/\sigma_i=1$ and the correction scale
$\tfrac{\sigma_i^2}{2}=2$:

$$
y_i=\varepsilon+v(s,x_i,t_i)-\mathrm{clip}\big(2\,\lambda^{(i)},\ \pm c\big),
\qquad
\mathcal L^{\text{on}}_{\text{adj}}=\mathbb E\Big[\textstyle\sum_{i=0}^{N-1}\big\lVert a-\mathrm{sg}[y_i]\big\rVert^2\Big].
$$

The BC term is unchanged.

**Why it is valid.**

* **The $\sigma$ schedule is a free modeling choice.** Adjoint matching is well‑defined
  for *any* positive reference noise schedule; choosing the time‑homogeneous
  $\sigma\equiv 2$ still yields a stop‑gradient target $y_i$ and a well‑posed
  least‑squares regression of $\pi$ onto it. $\sigma$ enters only the *geometry* of the
  loss, not its well‑posedness; the minimizer has the same fixed‑point structure as
  §2 ($\pi(s,\varepsilon)=\mathbb E[\mathrm{sg}[y(\varepsilon)]\mid\cdots]$), with the
  improvement direction still $\lambda^{(i)}\!\propto-\nabla Z$ transported along the
  flow and trust‑region clipped.

* **It is a valid Wasserstein projection.** With uniform weight,
  $\mathcal L^{\text{on}}_{\text{adj}}=\mathbb E_\varepsilon\lVert\pi(s,\varepsilon)-\mathrm{sg}[y(\varepsilon)]\rVert^2$
  is the expected squared transport cost under the shared‑noise coupling
  $(\pi(\varepsilon),y(\varepsilon))$, i.e. a valid **upper bound on
  $W_2^2\big(\pi(\cdot\mid s),\mu^*(\cdot\mid s)\big)$** that is tight ($=0$) iff
  $\pi=\mu^*$, where $\mu^*$ is the improved‑action target. Minimizing it is therefore
  a consistent Wasserstein projection of $\pi$ onto $\mu^*$.

* **Only the matching metric changes** relative to §2: reverse‑KL (inverse‑variance
  $1/\sigma^2$ weighting) $\to$ Wasserstein‑like (uniform weighting). Both are valid
  discrepancies whose minimization aligns $\pi$ with the value‑improved policy; they
  differ solely in how off‑target error is penalized geometrically. (The
  inverse‑variance weighting is statistically optimal only for a *stationary,
  well‑specified* target, which holds offline; online — where the flow and critic are
  nonstationary — the uniform/Wasserstein metric is the better‑conditioned choice,
  which is why the schedule is switched.)

---

## 4. Theorem: the online update minimizes an upper bound on $W_2$

This section proves the §3 claim. Fix a state $s$. Let $\rho=\mathcal N(0,I_d)$ be the
noise law, $f_\theta(\varepsilon):=\pi(s,\varepsilon)$ the policy map (parameters
$\theta$), $\{y_i(\varepsilon)\}_{i=0}^{N-1}$ the stop‑gradient adjoint‑matching targets
(deterministic functions of $\varepsilon$ once the networks are frozen), and
$\mu_\theta:=(f_\theta)_\#\rho$ the induced action law. Assume all maps lie in
$L^2(\rho)$, so the pushforwards are in $\mathcal P_2(\mathbb R^d)$ (finite second
moment). Write the $\theta$‑dependent part of the online loss (line 140 with
$\sigma\equiv 2$) as

$$
\mathcal J(\theta):=\mathbb E_{\varepsilon\sim\rho}\Big[\textstyle\sum_{i=0}^{N-1}\lVert f_\theta(\varepsilon)-y_i(\varepsilon)\rVert^2\Big].
$$

Recall $W_2^2(\mu,\nu)=\inf_{\gamma\in\Pi(\mu,\nu)}\int\lVert x-y\rVert^2\,d\gamma$, where
$\Pi(\mu,\nu)$ is the set of couplings (joint laws with marginals $\mu,\nu$).

**Lemma 1 (reduction to a single target).** Let $\bar y:=\tfrac1N\sum_i y_i$. Then

$$
\mathcal J(\theta)=N\,\mathbb E_\varepsilon\lVert f_\theta(\varepsilon)-\bar y(\varepsilon)\rVert^2+C,
\qquad C:=\mathbb E_\varepsilon\textstyle\sum_i\lVert y_i(\varepsilon)-\bar y(\varepsilon)\rVert^2,
$$

and $\partial_\theta C=0$ (the $y_i$ are stop‑gradient).

*Proof.* Fix $\varepsilon$ and put $a=f_\theta(\varepsilon)$. Then
$\sum_i\lVert a-y_i\rVert^2=\sum_i\lVert(a-\bar y)-(y_i-\bar y)\rVert^2
=N\lVert a-\bar y\rVert^2-2(a-\bar y)^\top\!\sum_i(y_i-\bar y)+\sum_i\lVert y_i-\bar y\rVert^2$.
The middle term vanishes since $\sum_i(y_i-\bar y)=0$. Take $\mathbb E_\varepsilon$. Since
each $y_i$ carries $\mathrm{sg}[\cdot]$, $\partial_\theta y_i=0$, hence $\partial_\theta C=0$. $\;\blacksquare$

Thus minimizing $\mathcal J$ is, in gradient, the single‑target regression
$\min_\theta \mathbb E_\varepsilon\lVert f_\theta-\bar y\rVert^2$ onto the fixed target law
$\nu:=(\bar y)_\#\rho$.

**Lemma 2 (coupling bound).** For measurable $f,g\in L^2(\rho)$ with $\mu=f_\#\rho$,
$\nu=g_\#\rho$,

$$
\mathbb E_{\varepsilon\sim\rho}\lVert f(\varepsilon)-g(\varepsilon)\rVert^2\ \ge\ W_2^2(\mu,\nu),
$$

with equality iff $\gamma:=(f,g)_\#\rho$ is an optimal transport plan for $(\mu,\nu)$.

*Proof.* The map $\varepsilon\mapsto(f(\varepsilon),g(\varepsilon))$ pushes $\rho$ to a
joint law $\gamma$ on $\mathbb R^d\times\mathbb R^d$. Its first marginal is
$f_\#\rho=\mu$ and its second is $g_\#\rho=\nu$, so $\gamma\in\Pi(\mu,\nu)$ is a feasible
coupling. By the change‑of‑variables formula
$\mathbb E_\rho\lVert f-g\rVert^2=\int\lVert x-y\rVert^2\,d\gamma$. Since $W_2^2$ is the
infimum of $\int\lVert x-y\rVert^2\,d\pi$ over all $\pi\in\Pi(\mu,\nu)$ and $\gamma$ is one
such $\pi$, the infimum is $\le$ this integral, giving the inequality. Equality holds iff
$\gamma$ attains the infimum, i.e. is an optimal plan. $\;\blacksquare$

**Theorem 1 (upper bound — the §3 claim).** For every $\theta$,

$$
\tfrac1N\big(\mathcal J(\theta)-C\big)=\mathbb E_\varepsilon\lVert f_\theta(\varepsilon)-\bar y(\varepsilon)\rVert^2\ \ge\ W_2^2(\mu_\theta,\nu).
$$

Hence the online policy update minimizes (up to the gradient‑constant $C$ and the factor
$N$) an upper bound on $W_2^2(\mu_\theta,\nu)$.

*Proof.* Lemma 1 gives the equality; Lemma 2 with $f=f_\theta,\ g=\bar y$ gives the
inequality. $\;\blacksquare$

**Theorem 2 (consistency).** $0\le W_2^2(\mu_\theta,\nu)\le \tfrac1N(\mathcal J(\theta)-C)$.
Therefore if $\theta_k$ drives $\mathbb E_\varepsilon\lVert f_{\theta_k}-\bar y\rVert^2\to 0$,
then $W_2(\mu_{\theta_k},\nu)\to 0$, so $\mu_{\theta_k}\to\nu$ weakly and in second moment.
If the policy class is expressive enough that $f_{\theta^\star}=\bar y$ $\rho$‑a.s. for some
$\theta^\star$, then $\theta^\star$ globally minimizes the surrogate with value $0$ and
$W_2(\mu_{\theta^\star},\nu)=0$ — the surrogate and the true $W_2$ objective share this
minimizer.

*Proof.* Lower bound is $W_2\ge 0$; upper bound is Theorem 1. On $\mathcal P_2$, $W_2$
metrizes weak convergence together with convergence of second moments (Villani, *Optimal
Transport*, Thm. 6.9), giving the limit. The realizable case is immediate from
$\mathbb E\lVert f_{\theta^\star}-\bar y\rVert^2=0$ and Theorem 1. $\;\blacksquare$

**Proposition 3 (when the bound is tight — Brenier).** Suppose the effective target is a
value‑ascent map of a source action, $\bar y(\varepsilon)=T(a_0(\varepsilon))$ with
$T=\mathrm{id}+\eta\,\nabla_a Z(s,\cdot)$ (the unclipped small‑step regime),
$\mu_0:=(a_0)_\#\rho\ll\mathrm{Leb}$, and $Z(s,\cdot)$ $L$‑smooth. If $0<\eta\le 1/L$ then
$\phi(a):=\tfrac12\lVert a\rVert^2+\eta Z(s,a)$ is convex with $\nabla\phi=T$, so by
Brenier's theorem $T$ is the unique optimal transport map from $\mu_0$ to $\nu:=T_\#\mu_0$.
Then the shared‑noise coupling is optimal and the bound is **exact**:

$$
\mathbb E_\varepsilon\lVert a_0(\varepsilon)-\bar y(\varepsilon)\rVert^2=W_2^2(\mu_0,\nu).
$$

*Proof.* $\nabla^2\phi=I+\eta\nabla^2 Z\succeq(1-\eta L)I\succeq 0$ for $\eta\le 1/L$, so
$\phi$ is convex and $T=\nabla\phi$. By Brenier's theorem, for $\mu_0$ absolutely
continuous with finite second moment the gradient of a convex function is the unique
optimal transport map between $\mu_0$ and its pushforward; hence $(\mathrm{id},T)_\#\mu_0$
is the optimal plan and Lemma 2 holds with equality. $\;\blacksquare$

**Interpretation.** Theorem 1 is precisely the §3 statement: the online loss lies *above*
$W_2^2(\mu_\theta,\nu)$ because the shared‑noise coupling is one feasible transport plan,
not necessarily the optimal one (Lemma 2). Theorem 2 shows the surrogate is *consistent* —
its global minimum coincides with $W_2=0$ and driving it down drives the policy to the
target in $W_2$. Proposition 3 isolates the design (a behavior‑anchored, small‑step
value‑ascent target) under which the surrogate becomes the *exact* $W_2$ — the strict
Wasserstein objective. The offline branch instead weights by $2/\sigma$
($\propto 1/\sigma^2$, the Girsanov/reverse‑KL geometry), which is **not** a transport
cost, so the $W_2$ reading is specific to the online ($\sigma\equiv 2$) update.
