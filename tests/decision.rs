use proof_carrying_decision::*;

/// Deterministic LCG so property loops need no dependencies.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn random_spec(rng: &mut Rng, n: usize) -> BudgetSpec {
    let floors: Vec<f64> = (0..n).map(|_| rng.next() * 5.0).collect();
    let caps: Vec<f64> = floors.iter().map(|f| f + 1.0 + rng.next() * 30.0).collect();
    let reserve = rng.next() * 10.0;
    let lo = floors.iter().sum::<f64>() + reserve;
    let hi = caps.iter().sum::<f64>() + reserve;
    let budget = lo + rng.next() * (hi - lo);
    BudgetSpec::new(budget, reserve, floors, caps).unwrap()
}

#[test]
fn constructors_are_always_feasible() {
    let mut rng = Rng(0x20261227);
    for trial in 0..2000 {
        let n = 1 + (trial % 16);
        let spec = random_spec(&mut rng, n);
        let weights: Vec<f64> = (0..n)
            .map(|i| {
                if i % 5 == 0 {
                    0.0
                } else {
                    rng.next() * rng.next() * 100.0
                }
            })
            .collect();
        let a = spec.allocate_weights(&weights).unwrap();
        let audit = spec.audit(a.values());
        assert!(audit.is_feasible(1e-9), "weights trial {trial}: {audit:?}");
        let values: Vec<f64> = (0..n).map(|_| rng.next() * 3.0).collect();
        let b = spec.optimize_sqrt(&values).unwrap();
        let audit = spec.audit(b.values());
        assert!(audit.is_feasible(1e-9), "sqrt trial {trial}: {audit:?}");
        // optimizer beats (or ties) proportional on its own objective
        let w: Vec<f64> = values.iter().map(|v| v * v).collect();
        let p = spec.allocate_weights(&w).unwrap();
        assert!(b.payoff_sqrt(&values) >= p.payoff_sqrt(&values) - 1e-9);
    }
}

#[test]
fn infeasible_laws_are_rejected_at_construction() {
    // floors + reserve > budget
    assert_eq!(
        BudgetSpec::new(50.0, 10.0, vec![30.0, 30.0], vec![40.0, 40.0]),
        Err(SpecError::FloorsExceedBudget)
    );
    // caps + reserve < budget
    assert_eq!(
        BudgetSpec::new(100.0, 10.0, vec![0.0, 0.0], vec![10.0, 10.0]),
        Err(SpecError::CapsBelowBudget)
    );
    assert!(BudgetSpec::new(100.0, 0.0, vec![5.0], vec![4.0]).is_err());
    assert!(BudgetSpec::new(f64::NAN, 0.0, vec![0.0], vec![1.0]).is_err());
}

#[test]
fn all_zero_weights_still_place_the_budget() {
    let spec = BudgetSpec::new(100.0, 10.0, vec![8.0, 6.0], vec![60.0, 60.0]).unwrap();
    let a = spec.allocate_weights(&[0.0, 0.0]).unwrap();
    assert!(spec.audit(a.values()).is_feasible(1e-9));
    // one arm capped hard: leftover must go to the zero-weight arm
    let spec = BudgetSpec::new(100.0, 0.0, vec![0.0, 0.0], vec![10.0, 200.0]).unwrap();
    let a = spec.allocate_weights(&[1.0, 0.0]).unwrap();
    assert!((a.values()[0] - 10.0).abs() < 1e-9);
    assert!((a.values()[1] - 90.0).abs() < 1e-9);
}

#[test]
fn certificate_verifies_and_tampering_fails() {
    let spec = BudgetSpec::new(
        100.0,
        10.0,
        vec![8.0, 6.0, 5.0, 4.0],
        vec![40.0, 35.0, 30.0, 25.0],
    )
    .unwrap();
    let alloc = spec.optimize_sqrt(&[1.4, 1.0, 0.7, 0.5]).unwrap();
    let bounds: Vec<Interval> = [1.4, 1.0, 0.7, 0.5]
        .iter()
        .map(|v| Interval::around(*v, 0.3).unwrap())
        .collect();
    let mut snap = SnapPolicy::new(0.4, 20).unwrap().state();
    assert_eq!(snap.observe(0.1), Timing::Defer);
    assert_eq!(snap.observe(0.55), Timing::Snap(SnapReason::Boundary));
    let cert = Certificate::issue(&spec, &alloc, bounds, snap.record());
    cert.verify(1e-9).unwrap();

    let mut t = cert.clone();
    t.allocation[0] += 1.0; // spend the reserve / break accounting
    assert!(t.verify(1e-9).is_err());
    let mut t = cert.clone();
    t.allocation[0] = t.caps[0] + 1.0;
    t.allocation[1] -= 1.0; // keep total, breach a cap
    assert!(matches!(t.verify(1e-9), Err(CertError::Infeasible(_))));
    let mut t = cert.clone();
    t.payoff_bounds.hi += 1.0; // inflate claimed payoff
    assert!(matches!(
        t.verify(1e-9),
        Err(CertError::PayoffBoundsMismatch { .. })
    ));
    let mut t = cert.clone();
    t.floors = vec![90.0, 6.0, 5.0, 4.0]; // infeasible law smuggled in
    assert!(t.verify(1e-9).is_err());
    let mut t = cert.clone();
    t.snap.as_mut().unwrap().final_margin = 0.1; // boundary claim, inside deadband
    assert!(matches!(t.verify(1e-9), Err(CertError::SnapInconsistent)));
}

#[test]
fn snap_deadline_and_stickiness() {
    let mut s = SnapPolicy::new(0.9, 3).unwrap().state();
    assert_eq!(s.observe(0.2), Timing::Defer);
    assert_eq!(s.observe(-0.3), Timing::Defer);
    assert_eq!(s.observe(0.1), Timing::Snap(SnapReason::Deadline));
    assert_eq!(s.observe(5.0), Timing::Snap(SnapReason::Deadline)); // sticky
    let rec = s.record().unwrap();
    assert!(rec.is_consistent());
    assert_eq!(rec.observations, 3);
}

#[test]
fn identified_set_reports_non_identification() {
    let bounds = vec![
        Interval::new(0.8, 1.2).unwrap(),
        Interval::new(0.9, 1.1).unwrap(),
        Interval::new(0.1, 0.5).unwrap(),
    ];
    assert_eq!(identified_set(&bounds), vec![0, 1]); // winner not identified
    let sharp = vec![
        Interval::new(1.1, 1.2).unwrap(),
        Interval::new(0.9, 1.0).unwrap(),
    ];
    assert_eq!(identified_set(&sharp), vec![0]);
    assert!(identified_set(&[]).is_empty());
}

#[test]
fn payoff_bounds_contain_point_payoff() {
    let mut rng = Rng(42);
    for _ in 0..500 {
        let spec = random_spec(&mut rng, 6);
        let values: Vec<f64> = (0..6).map(|_| rng.next() * 2.0).collect();
        let alloc = spec.optimize_sqrt(&values).unwrap();
        let bounds: Vec<Interval> = values
            .iter()
            .map(|v| Interval::around(*v, 0.25).unwrap())
            .collect();
        let pb = payoff_bounds_sqrt(alloc.values(), &bounds);
        assert!(pb.contains(alloc.payoff_sqrt(&values)));
        assert!(pb.width() > 0.0);
    }
}
