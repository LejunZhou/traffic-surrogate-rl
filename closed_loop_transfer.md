# Closed-loop return transfer for a causal traffic surrogate

Date: 2026-09-15. A derivation accompanying `theory_analysis.md`; this does not
modify the implementation or certify the current trained models. The result
replaces the informal logic of Remark 2.1, not the surrounding experimental
claims. Its mathematical ingredients are Lipschitz perturbation bounds and a
discrete Gronwall argument, rather than a claimed new general RL theorem.

## 1. What is compared

Fix a demand profile, a horizon of K intervals of length tau hours, and a
deterministic feedback policy pi. Both systems start with the same observation.
Let z_k = (rho_k, Q_k) denote density and the end-of-interval ramp queue.
Exogenous observations (demand, time, and any prescribed demand forecast) are
the same in both systems. Set

\[
\|z-\tilde z\|_z=\Delta x\|\rho-\tilde\rho\|_1+|Q-\tilde Q|.
\]

This norm has units of vehicles. Densities are aggregated across lanes. A
per-lane convention instead needs lane-count weights in this norm and in N.

At interval k the requested action is u_k = pi_k(z_{k-1}), in [0,1]. Fixed
normalization, observation clipping, and action rescaling/clipping are part of
pi_k. A queue override can be included in the environment's meter, so u_k
always has the same meaning at the environment interface. The surrogate policy
uses its own observations: hat u_k = pi_k(hat z_{k-1}). The two action
sequences generally differ. Time indexing is causal: action k affects z_k,
which is first observed by the policy at k+1.

The reference system may be stochastic. Couple the two runs on the same
demand, and write xi for the reference system's randomness. The surrogate is
deterministic for now. Expectations below are over xi.

For any prescribed action prefix v_{0:k}, define the surrogate's replay maps

\[
\widehat F^z_k(v_{0:k}),\qquad
\widehat F^S_k(v_{0:k})=
\tau\sum_{j=0}^k\widehat F^q_j(v_{0:j}).
\]

These maps include the analytic meter, queue override if present, boundary
history construction, plant network, and output clipping. They do not run the
feedback policy: they replay the prescribed actions from the fixed initial
condition. No Markov assumption on the detector-density observation is needed.

Let S_k = tau sum_{j=0}^k q_j be cumulative reference departures, and let O_k
be common cumulative offered demand (empty initial road and queues). The
coherent end-of-interval reward considered by the theorem is

\[
N(z_k)=\Delta x\sum_i\rho_{i,k},\qquad
r_k=-\tau C_k(z_k,S_k),
\]
\[
C_k(z,S)=N(z)+Q+[O_k-S-N(z)-Q]_+
=\max\{N(z)+Q,O_k-S\}.
\tag{1}
\]

The same function is used in the surrogate. Define J_M(pi) and J_hatM(pi) as
the expectations of the undiscounted sums of their rewards, with no additional
terminal term. Actual code-specific reward discrepancies are handled in §7.

## 2. Assumptions and prediction errors

**Policy sensitivity.** For the relevant observations and each k,

\[
|\pi_k(z)-\pi_k(\tilde z)|\le L_\pi\|z-\tilde z\|_z.
\tag{2}
\]

L_pi has units of action per vehicle. It describes sensitivity to observations,
not PPO update size or KL divergence between successive policies.

**Surrogate sensitivity to action history.** There are finite nonnegative
constants L_z and L_S such that, for every relevant pair of prefixes v,w,

\[
\|\widehat F^z_k(v)-\widehat F^z_k(w)\|_z
\le L_z\tau\sum_{j=0}^k|v_j-w_j|,
\tag{3}
\]
\[
|\widehat F^S_k(v)-\widehat F^S_k(w)|
\le L_S\tau\sum_{j=0}^k|v_j-w_j|.
\tag{4}
\]

These gains have units of vehicles per hour per unit action. They must cover
the real action prefixes and the surrogate action prefixes, including the
pairs compared in the proof. They may depend on the time horizon, network,
and model; horizon-independent gains are not automatic. Only the surrogate
needs these regularity assumptions, not the stochastic SUMO map.

**Same-action replay errors on real policy rollouts.** Run pi in the reference
system and record its random action sequence U. Replay U in the surrogate and
define

\[
\delta^z_k=\mathbb E\|z_k-\widehat F^z_k(U_{0:k})\|_z,
\qquad
\delta^S_k=\mathbb E|S_k-\widehat F^S_k(U_{0:k})|.
\tag{5}
\]

These are not closed-loop transfer gaps: the surrogate in (5) is forced to
follow the reference actions. They are population expected replay errors for
the policy being analyzed. The fact that U depends on xi causes no problem:
the comparisons below are made for each paired realization, then averaged.
Do not replace these expectations with conditional-mean errors under an
independent noise draw without a separate argument.

They can be bounded using per-step physical errors:

\[
\varepsilon^\rho_k=\Delta x\mathbb E\|\rho_k-
\widehat F^\rho_k(U_{0:k})\|_1,
\quad
\varepsilon^Q_k=\mathbb E|Q_k-\widehat F^Q_k(U_{0:k})|,
\]
\[
\varepsilon^q_k=\mathbb E|q_k-\widehat F^q_k(U_{0:k})|.
\]

Then delta^z_k = epsilon^rho_k + epsilon^Q_k and

\[
\delta^S_k\le\tau\sum_{j=0}^k\varepsilon^q_j.
\tag{6}
\]

Using delta^S directly retains cancellation between flow errors. If both
systems have an identical deterministic meter driven by the same actions,
epsilon^Q = 0. With actual insertion delays, queue error must be measured;
the replay errors in density and flow also include the effects of the differing
admitted inflows. Ordinary regression errors at measured inflows alone do not
automatically equal the replay errors above.

## 3. The closed-loop bound

**Theorem (fixed-policy, finite-horizon closed-loop transfer).** Under (1)-(5),
let b_0=0 and, for k=1,...,K-1, define

\[
b_k=(1+\tau L_\pi L_z)b_{k-1}+\tau L_\pi\delta^z_{k-1}.
\tag{7}
\]

Then

\[
\boxed{
|J_M(\pi)-J_{\widehat M}(\pi)|
\le \tau\sum_{k=0}^{K-1}(\delta^z_k+\delta^S_k)
+\tau(L_z+L_S)\sum_{k=0}^{K-1}b_k.
}
\tag{8}
\]

For an explicit version define g=1+tau L_pi L_z and
H_n(g)=sum_{j=0}^{n-1}g^j, with H_0=0. Set

\[
w_k=1+\tau L_\pi(L_z+L_S)H_{K-1-k}(g).
\tag{9}
\]

The same bound is

\[
\boxed{
|J_M(\pi)-J_{\widehat M}(\pi)|
\le\tau\sum_{k=0}^{K-1}w_k\delta^z_k
+\tau\sum_{k=0}^{K-1}\delta^S_k
\le\tau\sum_{k=0}^{K-1}w_k(\varepsilon^\rho_k+\varepsilon^Q_k)
+\tau^2\sum_{j=0}^{K-1}(K-j)\varepsilon^q_j.
}
\tag{10}
\]

All terms are in vehicle-hours. If L_pi=0 (actions depend only on the common
exogenous inputs), w_k=1 and the result reduces to the open-loop bound, plus
the explicit meter-error term. No assumption L_z>0 is needed in (7)-(10).

### Proof

Let a_k = E|u_k-hat u_k| and A_k = tau sum_{j=0}^k a_j. Initially a_0=A_0=0
because the same policy sees the same initial observation and exogenous inputs.

Insert the replay prediction between the two actual closed-loop observations:

\[
\begin{aligned}
\mathbb E\|z_k-\hat z_k\|_z
&\le \mathbb E\|z_k-\widehat F^z_k(U)\|_z
+\mathbb E\|\widehat F^z_k(U)-\widehat F^z_k(\widehat U)\|_z\\
&\le\delta^z_k+L_z A_k.
\end{aligned}
\tag{11}
\]

Exactly the same decomposition of cumulative departures yields

\[
\mathbb E|S_k-\hat S_k|\le\delta^S_k+L_S A_k.
\tag{12}
\]

For k>=1, policy sensitivity gives

\[
a_k\le L_\pi\mathbb E\|z_{k-1}-\hat z_{k-1}\|_z
\le L_\pi(\delta^z_{k-1}+L_z A_{k-1}).
\]

Consequently,

\[
A_k=A_{k-1}+\tau a_k
\le(1+\tau L_\pi L_z)A_{k-1}+\tau L_\pi\delta^z_{k-1}.
\tag{13}
\]

Induction gives A_k <= b_k.

The maximum function is 1-Lipschitz in the infinity norm of its arguments.
Also |N(z)-N(hat z)| <= Delta x ||rho-hat rho||_1. Thus (1) implies

\[
|r_k-\hat r_k|
\le\tau\big(\|z_k-\hat z_k\|_z+|S_k-\hat S_k|\big).
\tag{14}
\]

Apply the triangle inequality to the sum of rewards, then (11), (12), and
A_k <= b_k, to obtain (8).

Unrolling (7) gives

\[
b_k=\tau L_\pi\sum_{i=0}^{k-1}g^{k-1-i}\delta^z_i.
\]

Sum this over k, interchange the two finite sums, and substitute into (8).
This gives the first inequality of (10). Equation (6), followed by a second
interchange of finite sums, gives its second inequality. QED.

## 4. Interpretation and physical-time growth

The sum with weights w_k separates direct reward sensitivity from feedback
amplification. Only observation errors initiate action differences; cumulative
served-flow error is not fed into the specified policy. This is why exit-flow
replay errors do not carry the same feedback weights. If the policy observes
served flow, augment z and redo the sensitivity definitions.

For L_z>0, put lambda=L_pi L_z. Equation (9) is equivalently

\[
w_k=1+\frac{L_z+L_S}{L_z}
\big[(1+\lambda\tau)^{K-1-k}-1\big]
\le 1+\frac{L_z+L_S}{L_z}
\big[e^{\lambda(T-(k+1)\tau)}-1\big].
\tag{15}
\]

This is a finite bound, not a stability claim. Large gains can make it
uninformative. The apparent control by physical time assumes the gains remain
controlled as the discretization or horizon changes. If L_z=0, use the finite
sum (9), which gives w_k=1+tau L_pi L_S(K-1-k).

An explicit uniform-error consequence, for delta^z_k<=bar delta_z and
epsilon^q_k<=bar epsilon_q, is

\[
|J_M-J_{\widehat M}|
\le T\bar\delta_z+\tfrac12T(T+\tau)\bar\varepsilon_q
+\tau^2L_\pi(L_z+L_S)\bar\delta_z B_K(g),
\]
\[
B_K(g)=\sum_{k=0}^{K-1}H_k(g)
=\begin{cases}
\dfrac{g^K-1-K(g-1)}{(g-1)^2},&g\ne1,\\
K(K-1)/2,&g=1.
\end{cases}
\tag{16}
\]

This is an upper bound on the same policy's return discrepancy, not a bound
on PPO's optimization gap or a guarantee of superiority over direct PPO.
Predictive accuracy measured on unrelated behavior histories does not supply
delta^z or delta^S without a distribution-shift argument. Without policy
regularity, an arbitrarily small observation error can cross a switching
threshold, cause an order-one action change, and invalidate any general
vanishing-error guarantee of this kind.

## 5. If TTS is computed purely by conservation

If both rewards are r_k=-tau(O_k-S_k), replace (14) by
|r_k-hat r_k| <= tau |S_k-hat S_k|. The same proof yields

\[
\boxed{
|J_M-J_{\widehat M}|
\le\tau\sum_k\delta^S_k+\tau L_S\sum_k b_k.
}
\tag{17}
\]

Density and queue prediction errors still enter b_k by changing actions. They
no longer have a direct reward term. This is the precise reason density
prediction can matter for a density-feedback policy with a flow-only TTS
calculation. If the policy ignores density and uses an exact analytic queue,
the corresponding observation errors vanish and only exit-flow replay error
remains. This does not prove that a full spatial field or DeepONet is necessary.

## 6. Obtaining history-sensitivity constants for an ideal analytic meter

The theorem takes (3)-(4) as assumptions on the full surrogate. The following
lemma supplies one way to obtain conservative constants without assuming an
incorrect per-step release bound at unequal queue states.

For a shared arrival sequence a_k and two action sequences u,v, use
m_k=min(Q_{k-1}+a_k,D tau u_k) and Q_k=Q_{k-1}+a_k-m_k, with equal initial
queues and D in vehicles/hour. Let Delta denote differences between the runs.
Then, pathwise,

\[
|\Delta Q_k|\le D\tau\sum_{j=0}^k|\Delta u_j|,
\qquad
\sum_{j=0}^k|\Delta m_j|\le2D\tau\sum_{j=0}^k|\Delta u_j|.
\tag{18}
\]

For the first bound use |(x-c)_+-(y-d)_+|<=|x-y|+|c-d| and induction.
For the second, the splitting map (x,c) -> ((x-c)_+,min(x,c)) obeys

\[
|\Delta Q_k|+|\Delta m_k|
\le |\Delta Q_{k-1}|+2D\tau|\Delta u_k|.
\]

Indeed, varying x with c fixed changes the two nonnegative outputs
monotonically with total change |Delta x|; varying c at fixed x changes the
two outputs by opposite amounts of magnitude at most |Delta c|. Sum this
inequality over k and telescope the queue terms. This proves (18).

Suppose the clipped plant model satisfies

\[
\Delta x\|\hat\rho_k(m)-\hat\rho_k(\tilde m)\|_1
\le S_\rho\sum_{j=0}^k|m_j-\tilde m_j|,
\quad
|\hat q_k(m)-\hat q_k(\tilde m)|
\le S_q\sum_{j=0}^k|m_j-\tilde m_j|.
\]

Then sufficient full-surrogate gains are

\[
L_z=D(2S_\rho+1),\qquad L_S=2D S_q T.
\tag{19}
\]

This derivation is for the basic analytic meter with no queue override; with
an override, bound the full composite map directly or derive a revised meter
lemma. Constants S_rho and S_q are assumptions, not established values for the
trained GRU. Notice that the cumulative-departure gain here depends on T.

## 7. Actual implementation and extensions

- **Reward timing mismatch.** Current SUMO code uses the interval-mean queue
  in the TTS sum, but the end queue in backlog estimation; SurrogateVecEnv
  uses its end queue in both. In unscaled, unmasked TTS mode, SUMO's stage
  cost is (1) plus Q_mean-Q_end. Its reward differs from (1) by
  -tau(Q_mean-Q_end). Add the sum of expected absolute reward residuals to
  (8), or augment the observable output and derive a matching reward norm.
  Thus (8) alone is not an exact certificate for current logged returns.
- **Other reward terms.** Warmup masks, scaling, ensemble pessimism, and
  terminal penalties must be included explicitly. More generally, if actual
  rewards equal the theorem rewards plus residuals e_k and hat e_k, add
  sum_k E|e_k-hat e_k| (or its triangle upper bound). Equal positive scaling
  divides the bound by that scale. Common deterministic masks or discount
  weights in [0,1] leave the undiscounted bound a valid conservative bound
  on the correspondingly weighted return gap.
- **Terminal cost.** If a common terminal cost Psi(z_{K-1},S_{K-1}) is
  Lipschitz with separate constants L_Psi,z and L_Psi,S, add
  L_Psi,z(delta^z_{K-1}+L_z b_{K-1}) +
  L_Psi,S(delta^S_{K-1}+L_S b_{K-1}). A true remaining-cost model may require
  a richer state/history, in which case the output and assumptions must be
  extended. Random clearance times are not covered by the fixed-K statement.
- **Demand distribution.** Average the conditional bound over profiles. Fixed
  constants must cover their union, or keep profile-dependent constants inside
  the expectation. A conditional result on the training family is not an OOD
  guarantee.
- **Stochastic policies.** The proof extends if actions can be coupled so that
  E|u_k-hat u_k| <= L_pi E||z_{k-1}-hat z_{k-1}||_z and a_0=0. Shared-noise
  clipped Gaussian actions with state-independent variance and a Lipschitz
  mean are one example. State-dependent variance needs its own bound.
- **Ensembles.** Condition on the sampled member, apply the result, and average.
  Either use valid uniform gains or keep member-dependent gains in the bound.
- **Stochastic reference.** The replay errors include aleatoric discrepancy
  from a deterministic surrogate; fitting the conditional mean exactly need
  not make these absolute-error terms vanish.
- **Certifying constants.** For the deterministic neural policy and surrogate,
  sensitivity can be bounded analytically or with certified derivative bounds
  over a specified input region. Numerical finite differences provide empirical
  estimates, not certified suprema. The observation normalization and action
  scaling must be included. For neural weights W_l, a product of compatible
  layer norm bounds gives a conservative starting point for L_pi; the full
  causal model requires its corresponding time-dependent sensitivity analysis.

## 8. What to measure next

1. Collect held-out real rollouts of a fixed policy and replay their requested
   actions through the entire surrogate environment. Record the per-step
   density, queue, and cumulative-departure errors in (5).
2. Distinguish these from plant regression errors at recorded physical inflows,
   and from the independently executed closed-loop return gap.
3. Estimate sensitivities on relevant paired histories; label resulting numbers
   empirical unless their upper-bound property is certified. Compute (7)-(8).
4. Check the queue-timing reward residual and other reward transformations
   before comparing the bound with logged returns. Population expectations
   require statistical estimation; this note supplies no finite-sample
   confidence guarantee or guarantee for adaptively selected checkpoints.

## References and novelty boundary

The underlying sensitivity/propagation argument belongs to established
model-based control and RL analysis. See Asadi, Misra, and Littman (2018),
*Lipschitz Continuity in Model-based Reinforcement Learning*,
https://proceedings.mlr.press/v80/asadi18a.html. That paper analyzes Lipschitz
transition models using Wasserstein distances; it is related background, not
a claim that its theorem is identical to (10).

The specialization here uses same-action replay of the causal history model,
separates observation errors from cumulative-departure errors, includes the
analytic meter in the sensitivity calculation, and exploits the TTS maximum
identity. These features make the bound relevant to this pipeline. They do
not by themselves establish publication novelty or prove a DeepONet advantage.
