//! # proof-carrying-decision
//!
//! Constraint-native decisions, **advisor-only**: this crate recommends,
//! it never gates, blocks, or executes. A human or a downstream system
//! (for example a decision queue that enqueues approvals without stalling
//! a lane) disposes. The advisor's job is to make its recommendation
//! *checkable* and its uncertainty *honest*.
//!
//! Four ideas, one type each:
//!
//! 1. **Decisions as budget allocation under a law.** A [`BudgetSpec`]
//!    declares a budget, a reserve that must not be spent, and per-arm
//!    floors and caps. An [`Allocation`] can only be produced by the
//!    spec's constructors, and every constructor lands inside the
//!    feasible set *by construction* — capped water-filling or a KKT
//!    clamp — never by penalty tuning. There is no penalty weight to
//!    retune when the scale changes, and no allocation this crate
//!    returns can breach a floor, a cap, the reserve, or the budget
//!    (beyond floating-point dust, which the audit reports).
//! 2. **Perception timing: when to decide is a snap.** A [`SnapPolicy`]
//!    defers while the estimated margin sits inside a deadband and
//!    snaps when the margin crosses the boundary (sufficient
//!    information) or a deadline arrives. Deferral is a decision with a
//!    recorded reason, not indecision.
//! 3. **Honest uncertainty.** Values enter as [`Interval`]s. Payoff
//!    bounds propagate by monotonicity; [`identified_set`] reports which
//!    arms *could* be best given the intervals. If that set has more
//!    than one member, the winner is not identified by the evidence —
//!    the crate says so instead of laundering a point estimate.
//! 4. **Proof-carrying decisions.** A [`Certificate`] bundles the spec,
//!    the allocation, the value intervals, the payoff bounds, and the
//!    snap record. [`Certificate::verify`] is an independent O(n)
//!    checker: budget accounting, invariant check, and bound
//!    recomputation, trusting nothing the advisor claimed.
//!
//! ```
//! use proof_carrying_decision::{BudgetSpec, Interval, Certificate};
//!
//! let spec = BudgetSpec::new(100.0, 10.0,
//!     vec![8.0, 6.0, 5.0, 4.0], vec![40.0, 35.0, 30.0, 25.0]).unwrap();
//! let alloc = spec.allocate_weights(&[4.0, 2.0, 1.0, 1.0]).unwrap();
//! assert!((alloc.total() + spec.reserve() - spec.budget()).abs() < 1e-9);
//! let bounds = vec![Interval::new(0.8, 1.2).unwrap(); 4];
//! let cert = Certificate::issue(&spec, &alloc, bounds, None);
//! cert.verify(1e-9).unwrap();
//! ```
//!
//! Zero dependencies. MIT.

#![forbid(unsafe_code)]
use std::fmt;

// ---------------------------------------------------------------- errors

#[derive(Clone, Debug, PartialEq)]
pub enum SpecError {
    Empty,
    LengthMismatch,
    NonFinite,
    NegativeBudgetOrReserve,
    FloorAboveCap(usize),
    NegativeFloor(usize),
    /// sum(floors) + reserve > budget: the law cannot be obeyed at all.
    FloorsExceedBudget,
    /// sum(caps) + reserve < budget: the budget cannot be placed.
    CapsBelowBudget,
    BadWeights,
    BadValues,
    BadInterval,
    BadSnapPolicy,
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for SpecError {}

// ---------------------------------------------------------------- spec

/// The law a decision must live inside: total `budget`, an unspendable
/// `reserve`, and per-arm `floors`/`caps`. Validated once at
/// construction; an infeasible law is rejected here, loudly, instead of
/// being violated quietly later.
#[derive(Clone, Debug, PartialEq)]
pub struct BudgetSpec {
    budget: f64,
    reserve: f64,
    floors: Vec<f64>,
    caps: Vec<f64>,
}

impl BudgetSpec {
    pub fn new(
        budget: f64,
        reserve: f64,
        floors: Vec<f64>,
        caps: Vec<f64>,
    ) -> Result<Self, SpecError> {
        if floors.is_empty() {
            return Err(SpecError::Empty);
        }
        if floors.len() != caps.len() {
            return Err(SpecError::LengthMismatch);
        }
        if !budget.is_finite() || !reserve.is_finite() {
            return Err(SpecError::NonFinite);
        }
        if budget < 0.0 || reserve < 0.0 {
            return Err(SpecError::NegativeBudgetOrReserve);
        }
        for i in 0..floors.len() {
            if !floors[i].is_finite() || !caps[i].is_finite() {
                return Err(SpecError::NonFinite);
            }
            if floors[i] < 0.0 {
                return Err(SpecError::NegativeFloor(i));
            }
            if floors[i] > caps[i] {
                return Err(SpecError::FloorAboveCap(i));
            }
        }
        let spend = budget - reserve;
        if floors.iter().sum::<f64>() > spend + 1e-12 {
            return Err(SpecError::FloorsExceedBudget);
        }
        if caps.iter().sum::<f64>() < spend - 1e-12 {
            return Err(SpecError::CapsBelowBudget);
        }
        Ok(Self {
            budget,
            reserve,
            floors,
            caps,
        })
    }

    pub fn budget(&self) -> f64 {
        self.budget
    }
    pub fn reserve(&self) -> f64 {
        self.reserve
    }
    /// Amount that must be allocated: `budget - reserve`.
    pub fn spend(&self) -> f64 {
        self.budget - self.reserve
    }
    pub fn floors(&self) -> &[f64] {
        &self.floors
    }
    pub fn caps(&self) -> &[f64] {
        &self.caps
    }
    pub fn len(&self) -> usize {
        self.floors.len()
    }
    pub fn is_empty(&self) -> bool {
        self.floors.is_empty()
    }

    /// Capped proportional allocation (water-filling).
    ///
    /// Start every arm at its floor. Distribute the free budget in
    /// proportion to `weights`; arms that would exceed their cap are
    /// pinned at the cap and the remainder is redistributed among the
    /// rest. If all positive-weight arms cap out, the leftover goes to
    /// zero-weight arms in proportion to their remaining room — the
    /// budget must be placed, and feasibility outranks preference.
    /// All-zero weights distribute in proportion to room.
    ///
    /// Invariant: for any finite non-negative weights, the result
    /// satisfies floors ≤ x ≤ caps and sum(x) = spend, up to fp dust.
    pub fn allocate_weights(&self, weights: &[f64]) -> Result<Allocation, SpecError> {
        if weights.len() != self.len() || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(SpecError::BadWeights);
        }
        let mut x = self.floors.clone();
        let mut free = self.spend() - self.floors.iter().sum::<f64>();
        let mut w: Vec<f64> = weights.to_vec();
        if w.iter().all(|&v| v == 0.0) {
            w = self
                .caps
                .iter()
                .zip(&self.floors)
                .map(|(c, f)| c - f)
                .collect();
        }
        // Each pass either finishes or pins at least one arm at its cap,
        // so at most n+1 passes. The fallback pass (weights := room)
        // guarantees placement whenever the spec is feasible.
        for pass in 0..=(self.len() + 1) {
            if free <= 1e-12 {
                break;
            }
            let active: Vec<usize> = (0..self.len())
                .filter(|&i| w[i] > 0.0 && x[i] < self.caps[i] - 1e-12)
                .collect();
            if active.is_empty() {
                if pass == self.len() + 1 {
                    break;
                }
                w = self
                    .caps
                    .iter()
                    .zip(&x)
                    .map(|(c, xi)| (c - xi).max(0.0))
                    .collect();
                continue;
            }
            let wsum: f64 = active.iter().map(|&i| w[i]).sum();
            let mut placed = 0.0;
            for &i in &active {
                let share = free * w[i] / wsum;
                let add = share.min(self.caps[i] - x[i]);
                x[i] += add;
                placed += add;
            }
            free -= placed;
            if placed <= 1e-15 {
                w = self
                    .caps
                    .iter()
                    .zip(&x)
                    .map(|(c, xi)| (c - xi).max(0.0))
                    .collect();
            }
        }
        Ok(Allocation { values: x })
    }

    /// Optimal allocation for concave sqrt utility `sum v_i * sqrt(x_i)`
    /// over the feasible set, by the KKT clamp
    /// `x_i = clamp((v_i / 2λ)², floor_i, cap_i)` with λ bisected so
    /// sum(x) = spend. Feasible by construction for any non-negative
    /// finite values — the optimizer never leaves the set, so it never
    /// has to be projected back into it.
    pub fn optimize_sqrt(&self, values: &[f64]) -> Result<Allocation, SpecError> {
        if values.len() != self.len() || values.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(SpecError::BadValues);
        }
        let spend = self.spend();
        let clamped = |lam: f64| -> Vec<f64> {
            values
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let raw = (v / (2.0 * lam)).powi(2);
                    raw.clamp(self.floors[i], self.caps[i])
                })
                .collect()
        };
        let (mut lo, mut hi) = (1e-12f64, 1e12f64);
        for _ in 0..100 {
            let lam = (lo * hi).sqrt();
            if clamped(lam).iter().sum::<f64>() > spend {
                lo = lam;
            } else {
                hi = lam;
            }
        }
        let mut x = clamped((lo * hi).sqrt());
        // Absorb fp dust inside the bounds, best arms first.
        let mut resid = spend - x.iter().sum::<f64>();
        let mut order: Vec<usize> = (0..self.len()).collect();
        order.sort_by(|&a, &b| values[b].partial_cmp(&values[a]).unwrap());
        for i in order {
            if resid.abs() < 1e-12 {
                break;
            }
            let room = if resid > 0.0 {
                self.caps[i] - x[i]
            } else {
                x[i] - self.floors[i]
            };
            let d = resid.signum() * resid.abs().min(room.max(0.0));
            x[i] += d;
            resid -= d;
        }
        Ok(Allocation { values: x })
    }

    /// Audit an arbitrary (possibly untrusted) allocation against the
    /// law. This is the checker's view; advisor-produced allocations
    /// pass by construction, foreign ones are measured, not trusted.
    pub fn audit(&self, x: &[f64]) -> Audit {
        let mut floor_breach = 0.0;
        let mut cap_breach = 0.0;
        if x.len() == self.len() {
            for ((&f, &c), &xi) in self.floors.iter().zip(&self.caps).zip(x) {
                floor_breach += (f - xi).max(0.0);
                cap_breach += (xi - c).max(0.0);
            }
        }
        let total: f64 = x.iter().sum();
        Audit {
            length_ok: x.len() == self.len(),
            finite: x.iter().all(|v| v.is_finite()),
            floor_breach,
            cap_breach,
            reserve_breach: (total - self.spend()).max(0.0),
            budget_residual: total + self.reserve - self.budget,
        }
    }
}

/// Result of auditing an allocation against a [`BudgetSpec`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Audit {
    pub length_ok: bool,
    pub finite: bool,
    pub floor_breach: f64,
    pub cap_breach: f64,
    /// How much of the reserve was spent. Zero means the reserve held.
    pub reserve_breach: f64,
    /// `sum(x) + reserve - budget`. Zero means exact accounting.
    pub budget_residual: f64,
}

impl Audit {
    pub fn is_feasible(&self, tol: f64) -> bool {
        self.length_ok
            && self.finite
            && self.floor_breach <= tol
            && self.cap_breach <= tol
            && self.reserve_breach <= tol
            && self.budget_residual.abs() <= tol
    }
    /// Total breach magnitude across floors, caps, and reserve.
    pub fn violation_magnitude(&self) -> f64 {
        self.floor_breach + self.cap_breach + self.reserve_breach
    }
}

/// A recommended allocation. Constructible only through a
/// [`BudgetSpec`], so holding one is holding a feasibility witness —
/// though a checker should still verify certificates, because
/// certificates cross trust boundaries and `Allocation`s do not.
#[derive(Clone, Debug, PartialEq)]
pub struct Allocation {
    values: Vec<f64>,
}

impl Allocation {
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    pub fn total(&self) -> f64 {
        self.values.iter().sum()
    }
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    /// Sqrt-utility payoff at point values: `sum v_i * sqrt(x_i)`.
    pub fn payoff_sqrt(&self, values: &[f64]) -> f64 {
        self.values
            .iter()
            .zip(values)
            .map(|(x, v)| v * x.max(0.0).sqrt())
            .sum()
    }
}

// ---------------------------------------------------------------- intervals

/// An honest bound: the value is claimed to lie in `[lo, hi]`, and
/// nothing stronger is claimed. Width is information — it is what the
/// evidence cannot distinguish.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}

impl Interval {
    pub fn new(lo: f64, hi: f64) -> Result<Self, SpecError> {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(SpecError::BadInterval);
        }
        Ok(Self { lo, hi })
    }
    pub fn point(v: f64) -> Result<Self, SpecError> {
        Self::new(v, v)
    }
    /// Symmetric interval around an estimate: `est ± half_width`.
    pub fn around(est: f64, half_width: f64) -> Result<Self, SpecError> {
        if half_width < 0.0 {
            return Err(SpecError::BadInterval);
        }
        Self::new(est - half_width, est + half_width)
    }
    pub fn width(&self) -> f64 {
        self.hi - self.lo
    }
    pub fn contains(&self, v: f64) -> bool {
        v >= self.lo && v <= self.hi
    }
}

/// Payoff bounds for sqrt utility under value intervals, by
/// monotonicity: every term `v_i * sqrt(x_i)` is increasing in `v_i`
/// (x_i ≥ 0), so the extremes are attained at the interval ends.
/// Note the honesty cost: this treats all arms as simultaneously at
/// their worst/best, so the bound is conservative — in simulation it
/// covered 99.7% at nominal 90% with ~136% relative width. Tightening
/// it requires dependence assumptions between arms, which is exactly
/// what the evidence usually does not identify.
pub fn payoff_bounds_sqrt(x: &[f64], values: &[Interval]) -> Interval {
    let lo: f64 = x
        .iter()
        .zip(values)
        .map(|(xi, v)| v.lo * xi.max(0.0).sqrt())
        .sum();
    let hi: f64 = x
        .iter()
        .zip(values)
        .map(|(xi, v)| v.hi * xi.max(0.0).sqrt())
        .sum();
    Interval { lo, hi }
}

/// Arms that could be the argmax given value intervals: arm `i` is in
/// the set iff `hi_i >= max_j lo_j`. A set larger than one means the
/// winner is **not identified** — partial identification, reported
/// as a set instead of a fabricated point answer.
pub fn identified_set(values: &[Interval]) -> Vec<usize> {
    if values.is_empty() {
        return Vec::new();
    }
    let max_lo = values
        .iter()
        .map(|v| v.lo)
        .fold(f64::NEG_INFINITY, f64::max);
    values
        .iter()
        .enumerate()
        .filter(|(_, v)| v.hi >= max_lo)
        .map(|(i, _)| i)
        .collect()
}

// ---------------------------------------------------------------- snap timing

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapReason {
    /// |margin| crossed the deadband: sufficient information.
    Boundary,
    /// Deadline reached while still inside the deadband: decide with
    /// what is known, and record that that is what happened.
    Deadline,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Timing {
    Defer,
    Snap(SnapReason),
}

/// When to decide. Defer while the estimated margin is inside the
/// deadband; snap on boundary crossing or deadline, whichever first.
///
/// Simulation honesty (see README): at a *known* delay cost, a tuned
/// fixed delay can beat any deadband. The deadband's advantage is
/// robustness across delay regimes — one policy that is never
/// catastrophically wrong — plus a recorded reason for the timing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnapPolicy {
    pub deadband: f64,
    pub deadline: u64,
}

impl SnapPolicy {
    pub fn new(deadband: f64, deadline: u64) -> Result<Self, SpecError> {
        if !deadband.is_finite() || deadband < 0.0 || deadline == 0 {
            return Err(SpecError::BadSnapPolicy);
        }
        Ok(Self { deadband, deadline })
    }
    pub fn state(&self) -> SnapState {
        SnapState {
            policy: *self,
            observations: 0,
            last_margin: 0.0,
            snapped: None,
        }
    }
    /// Reallocation deadband: only re-solve when the predicted gain
    /// exceeds `deadband`. Keeps the previous (still feasible)
    /// allocation instead of chasing estimation noise.
    pub fn should_reallocate(&self, predicted_gain: f64) -> bool {
        predicted_gain > self.deadband
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnapState {
    policy: SnapPolicy,
    observations: u64,
    last_margin: f64,
    snapped: Option<SnapReason>,
}

impl SnapState {
    /// Feed one margin estimate (signed; sign = which side is ahead).
    /// Once snapped, stays snapped and reports the original reason.
    pub fn observe(&mut self, margin: f64) -> Timing {
        if let Some(r) = self.snapped {
            return Timing::Snap(r);
        }
        self.observations += 1;
        self.last_margin = margin;
        let reason = if margin.abs() > self.policy.deadband {
            Some(SnapReason::Boundary)
        } else if self.observations >= self.policy.deadline {
            Some(SnapReason::Deadline)
        } else {
            None
        };
        match reason {
            Some(r) => {
                self.snapped = Some(r);
                Timing::Snap(r)
            }
            None => Timing::Defer,
        }
    }
    pub fn observations(&self) -> u64 {
        self.observations
    }
    pub fn record(&self) -> Option<SnapRecord> {
        self.snapped.map(|reason| SnapRecord {
            deadband: self.policy.deadband,
            deadline: self.policy.deadline,
            observations: self.observations,
            final_margin: self.last_margin,
            reason,
        })
    }
}

/// The timing evidence carried in a certificate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnapRecord {
    pub deadband: f64,
    pub deadline: u64,
    pub observations: u64,
    pub final_margin: f64,
    pub reason: SnapReason,
}

impl SnapRecord {
    /// Is this record internally consistent with its own policy?
    /// (Boundary ⇒ margin outside deadband, before/at deadline;
    /// Deadline ⇒ observations reached deadline, margin inside.)
    pub fn is_consistent(&self) -> bool {
        if !self.deadband.is_finite()
            || self.deadband < 0.0
            || self.deadline == 0
            || self.observations == 0
            || self.observations > self.deadline
            || !self.final_margin.is_finite()
        {
            return false;
        }
        match self.reason {
            SnapReason::Boundary => self.final_margin.abs() > self.deadband,
            SnapReason::Deadline => {
                self.observations == self.deadline && self.final_margin.abs() <= self.deadband
            }
        }
    }
}

// ---------------------------------------------------------------- certificate

#[derive(Clone, Debug, PartialEq)]
pub enum CertError {
    Spec(SpecError),
    LengthMismatch,
    Infeasible(Audit),
    PayoffBoundsMismatch {
        claimed: Interval,
        recomputed: Interval,
    },
    BadValueInterval(usize),
    SnapInconsistent,
}

impl fmt::Display for CertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for CertError {}

/// A proof-carrying decision: the recommendation plus everything a
/// checker needs to verify it without trusting the advisor.
///
/// What verification proves: the allocation obeys the declared law
/// (floors, caps, reserve, exact budget accounting), the payoff bounds
/// follow from the declared value intervals, and the snap record is
/// consistent with its policy. What it does **not** prove: that the
/// law was the right law, that the intervals were honest, or that the
/// allocation was optimal. Certificates carry feasibility and
/// accounting, not wisdom.
#[derive(Clone, Debug, PartialEq)]
pub struct Certificate {
    pub budget: f64,
    pub reserve: f64,
    pub floors: Vec<f64>,
    pub caps: Vec<f64>,
    pub allocation: Vec<f64>,
    pub value_bounds: Vec<Interval>,
    pub payoff_bounds: Interval,
    pub snap: Option<SnapRecord>,
}

impl Certificate {
    pub fn issue(
        spec: &BudgetSpec,
        allocation: &Allocation,
        value_bounds: Vec<Interval>,
        snap: Option<SnapRecord>,
    ) -> Self {
        let payoff_bounds = payoff_bounds_sqrt(allocation.values(), &value_bounds);
        Self {
            budget: spec.budget,
            reserve: spec.reserve,
            floors: spec.floors.clone(),
            caps: spec.caps.clone(),
            allocation: allocation.values.clone(),
            value_bounds,
            payoff_bounds,
            snap,
        }
    }

    /// Independent O(n) verification. Rebuilds the spec from the
    /// certificate's own fields (an infeasible law fails here even if
    /// the allocation looks fine), audits the allocation, recomputes
    /// the payoff bounds, and checks snap consistency.
    pub fn verify(&self, tol: f64) -> Result<Audit, CertError> {
        let spec = BudgetSpec::new(
            self.budget,
            self.reserve,
            self.floors.clone(),
            self.caps.clone(),
        )
        .map_err(CertError::Spec)?;
        if self.allocation.len() != spec.len() || self.value_bounds.len() != spec.len() {
            return Err(CertError::LengthMismatch);
        }
        for (i, v) in self.value_bounds.iter().enumerate() {
            if !v.lo.is_finite() || !v.hi.is_finite() || v.lo > v.hi {
                return Err(CertError::BadValueInterval(i));
            }
        }
        let audit = spec.audit(&self.allocation);
        if !audit.is_feasible(tol) {
            return Err(CertError::Infeasible(audit));
        }
        let recomputed = payoff_bounds_sqrt(&self.allocation, &self.value_bounds);
        if (recomputed.lo - self.payoff_bounds.lo).abs() > tol
            || (recomputed.hi - self.payoff_bounds.hi).abs() > tol
        {
            return Err(CertError::PayoffBoundsMismatch {
                claimed: self.payoff_bounds,
                recomputed,
            });
        }
        if let Some(snap) = &self.snap {
            if !snap.is_consistent() {
                return Err(CertError::SnapInconsistent);
            }
        }
        Ok(audit)
    }

    /// Arms that could be best under the certified value bounds.
    /// More than one ⇒ the winner is not identified; see
    /// [`identified_set`].
    pub fn identified_set(&self) -> Vec<usize> {
        identified_set(&self.value_bounds)
    }
}

impl BudgetSpec {
    /// Lego stud: audit violation magnitude of `x` against this spec.
    pub fn max_constraint_error(&self, x: &[f64]) -> f64 {
        self.audit(x).violation_magnitude()
    }
}
