# proof-carrying-decision

Constraint-native decisions, **advisor-only**: this crate recommends, it
never gates, blocks, or executes. A human or a downstream system (for
example a decision queue that enqueues approvals without stalling a
lane) disposes. The advisor's job is to make its recommendation
*checkable* and its uncertainty *honest*.

```toml
[dependencies]
proof-carrying-decision = "0.1"
```

```rust
use proof_carrying_decision::{BudgetSpec, Interval, Certificate};

let spec = BudgetSpec::new(100.0, 10.0,
    vec![8.0, 6.0, 5.0, 4.0], vec![40.0, 35.0, 30.0, 25.0]).unwrap();
let alloc = spec.allocate_weights(&[4.0, 2.0, 1.0, 1.0]).unwrap();
assert!((alloc.total() + spec.reserve() - spec.budget()).abs() < 1e-9);
let bounds = vec![Interval::new(0.8, 1.2).unwrap(); 4];
let cert = Certificate::issue(&spec, &alloc, bounds, None);
cert.verify(1e-9).unwrap();
```

## The four ideas

### 1. Decisions as budget allocation under a law — feasible by construction

A `BudgetSpec` declares a budget, a reserve that must not be spent, and
per-arm floors and caps. It is validated once: a law that cannot be
obeyed (`sum(floors) + reserve > budget`) or cannot be placed
(`sum(caps) + reserve < budget`) is rejected at construction, loudly,
instead of being violated quietly later.

An `Allocation` can only be produced by the spec's constructors, and
both land inside the feasible set *by construction*:

- `allocate_weights` — capped proportional water-filling. Start at the
  floors, distribute the free budget in proportion to weights, pin
  arms at their caps, redistribute the remainder. Any finite
  non-negative weights — including all zeros, including one arm
  demanding everything — produce a feasible allocation.
- `optimize_sqrt` — the KKT clamp `x_i = clamp((v_i/2λ)², floor_i,
  cap_i)` with λ bisected to meet the spend exactly. The optimizer
  never leaves the set, so it never has to be projected back into it.

Contrast the penalty route, `maximize U(x) − λ·violation(x)²`: in
simulation (below) no λ reached a zero violation rate — λ=1.0 still
breached in 40.5% of rounds, albeit by a mean magnitude of only
0.015 — and λ must be retuned whenever the payoff scale changes.
Construction has no λ.

### 2. Perception timing — when to decide is a snap

`SnapPolicy { deadband, deadline }` defers while the estimated margin
sits inside the deadband and snaps when the margin crosses the
boundary (sufficient information) or the deadline arrives. Deferral is
a decision with a recorded reason (`SnapReason::Boundary` vs
`Deadline`), not indecision. The same deadband governs reallocation:
`should_reallocate(predicted_gain)` keeps the previous — still
feasible — allocation instead of chasing estimation noise.

### 3. Honest uncertainty — bounds and partial identification

Values enter as `Interval`s. `payoff_bounds_sqrt` propagates them by
monotonicity. `identified_set` reports which arms *could* be best
given the intervals (`hi_i >= max_j lo_j`); a set larger than one
means the winner is **not identified** by the evidence, and the crate
says so instead of laundering a point estimate into a false answer.

The honesty has a measurable price: interval arithmetic treats every
arm as simultaneously at its worst/best, so bounds are conservative.
In simulation, nominal-90% value intervals produced payoff bounds
covering 99.7% of rounds at ~136% relative width. Tightening them
requires dependence assumptions between arms — which is exactly what
the evidence usually does not identify. Report the width; don't hide
it.

### 4. Proof-carrying decisions — a certificate a checker can verify

`Certificate` bundles the spec, allocation, value intervals, payoff
bounds, and snap record. `Certificate::verify` is an independent O(n)
checker: it rebuilds the spec from the certificate's own fields,
audits floors/caps/reserve/budget accounting, recomputes the payoff
bounds, and checks snap consistency, trusting nothing the advisor
claimed. Measured cost (`cargo run --release --example bench`):
**0.16 µs** per certificate at n=8, 1.0 µs at n=64, 9.2 µs at n=512 —
linear, and ~40× cheaper than producing the allocation.

What verification proves: the allocation obeys the declared law, the
bounds follow from the declared intervals, the timing record is
consistent with its policy. What it does **not** prove: that the law
was the right law, that the intervals were honest, or that the
allocation was optimal. Certificates carry feasibility and
accounting, not wisdom.

## Simulation (design evidence, not a benchmark claim)

`sim/sim.py`, deterministic seeds, advisor-only policies compared at
equal budget offered (B=100, reserve 10, 8 arms, floors/caps, drifting
values with regime shocks, lognormal observation noise σ=0.35,
utility `Σ v_i√x_i`, 4,000 rounds):

| policy | payoff | regret vs feasible oracle | violation rate | violation magnitude |
|---|---|---|---|---|
| constrained (KKT optimizer) | 33.30 | 0.884 | **0.000** | **0.000** |
| constrained (proportional) | 33.19 | 1.001 | **0.000** | **0.000** |
| unconstrained, spend 90 | 32.95 | 1.236 | 0.987 | 17.39 |
| unconstrained, spend 100 (reserve spent) | 34.73 | −0.547 | 1.000 | 30.98 |
| penalty λ=0.01 / 0.1 / 1.0 | 33.37 / 33.35 / 33.34 | 0.813 / 0.839 / 0.848 | 0.405 each | 0.600 / 0.132 / 0.015 |

Feasible oracle payoff 34.19; unconstrained oracle 36.39 — **the law
itself costs ~6%** of payoff. That is the honest price of floors,
caps, and a reserve; anyone selling constraints as free is lying.
Spending the reserve buys +0.43 payoff and breaches every round.

Regime dependence, also honest: at low observation noise (σ=0.05) the
unconstrained advisor's payoff beats the feasible oracle (regret
−1.34) — it wins *by* violating. At high noise (σ=0.6) the
proportional constructor beats the optimizer (regret 1.32 vs 1.38):
caps and floors act as shrinkage, and optimizing a noisy estimate
exactly is its own error. Constraint-native is a feasibility and
auditability claim, not a universal payoff claim.

**Snap timing** (20,000 trials; margin m~N(0,1), observations N(m,1),
loss 2|m| if wrong, delay cost c/observation): at a *known* c, a tuned
fixed delay beats every deadband (c=0.005: fixed-10 net −0.085 vs best
deadband −0.098; c=0.02: fixed-5 −0.171 vs deadband-0.6 −0.176). At
high delay cost the deadband wins outright (c=0.08: deadband-0.2
−0.297 vs immediate −0.325, fixed-5 −0.469). The deadband's real
advantage is robustness when c is *not* known in advance: worst-case
regret across the three regimes is 0.075 for deadband-0.4, vs 0.154
immediate, 0.172 fixed-5, 0.541 fixed-10. One policy, never
catastrophically wrong, with a recorded reason.

**Reallocation deadband** (switching cost 0.02/unit): δ=0 reallocates
every round; δ=1.0 reallocates 54% of rounds and *improves* net
payoff (+0.10/round) and regret — most re-solves were noise-chasing.
δ=2.0 is the net optimum in this regime; δ=5.0 turns net-negative
versus δ=0. The deadband is a real knob with a real optimum, not a
free lunch.

## Limitations

- One utility family is built in (sqrt-concave). `allocate_weights` is
  utility-agnostic, but a general concave optimizer is not included.
- Intervals are only as honest as whoever sets them; the certificate
  verifies arithmetic, not calibration.
- Payoff bounds are conservative by construction (see above).
- The snap policy is a threshold rule, not an optimal-stopping solver;
  at known delay cost, optimal stopping / tuned fixed delay can beat it.
- f64 arithmetic: feasibility holds to ~1e-9, reported by `Audit`,
  not exact rational accounting.
- Advisor-only, deliberately. If you need a gate, build it downstream
  and own that decision; this crate will not make it for you.

## Prior art

Proof-carrying / replay-verifiable decision kernels exist (e.g.
calybris-core: deterministic constraint decisions with digests and
replay verification). This crate's narrower bet is the combination of
budget-typed feasibility *by construction*, deadband snap timing with
recorded reasons, partial-identification reporting, and an explicit
advisor-only stance — no execution, no gating, no digests, zero
dependencies.

MIT. Zero dependencies.
