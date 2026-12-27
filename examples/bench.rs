//! Certificate verification and allocation cost. Run:
//! `cargo run --release --example bench`
use proof_carrying_decision::*;
use std::time::Instant;

fn main() {
    for n in [8usize, 64, 512] {
        let floors: Vec<f64> = (0..n).map(|i| (i % 5) as f64).collect();
        let caps: Vec<f64> = floors.iter().map(|f| f + 25.0).collect();
        let spec = BudgetSpec::new(20.0 * n as f64, 10.0, floors, caps).unwrap();
        let values: Vec<f64> = (0..n).map(|i| 0.5 + (i % 7) as f64 * 0.2).collect();
        let bounds: Vec<Interval> = values
            .iter()
            .map(|v| Interval::around(*v, 0.3).unwrap())
            .collect();
        let alloc = spec.optimize_sqrt(&values).unwrap();
        let cert = Certificate::issue(&spec, &alloc, bounds, None);
        let reps = 200_000 / n.max(8) * 8;
        let t = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(cert.verify(1e-9).unwrap());
        }
        let verify_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        let t = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(spec.optimize_sqrt(&values).unwrap());
        }
        let alloc_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        println!("n={n:4}  verify {verify_us:8.2} us/cert   optimize_sqrt {alloc_us:8.2} us");
    }
}
