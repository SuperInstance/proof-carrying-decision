// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use proof_carrying_decision::BudgetSpec;
    let spec = BudgetSpec::new(100.0, 10.0, vec![5.0, 5.0], vec![80.0, 80.0]).unwrap();
    let alloc = spec.allocate_weights(&[3.0, 1.0]).unwrap();
    assert!(spec.audit(alloc.values()).is_feasible(1e-9));
}
