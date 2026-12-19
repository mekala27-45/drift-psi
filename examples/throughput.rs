//! Measures scoring and JSONL parsing together. Setup and profile fitting are untimed.
use drift_psi::{check, fit, Config, Verdict};
use std::{hint::black_box, time::Instant};

fn main() {
    const WIDTH: usize = 128;
    const ROWS: usize = 4096;
    let mut batch = Vec::new();
    for i in 0..ROWS {
        let row: Vec<_> = (0..WIDTH)
            .map(|j| ((i * 31 + j * 43) % 101) as f64 / 100.0)
            .collect();
        serde_json::to_writer(&mut batch, &row).unwrap();
        batch.push(b'\n');
    }
    let p = fit(&batch[..], Config::default()).unwrap();
    assert_eq!(check(&p, &batch[..]).unwrap().verdict, Verdict::Stable);
    let mut times = [0.0; 7];
    for elapsed in &mut times {
        let start = Instant::now();
        let report = check(black_box(&p), black_box(&batch[..])).unwrap();
        *elapsed = start.elapsed().as_secs_f64();
        assert_eq!(report.max_psi, 0.0);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "BENCH rows={ROWS} dims={WIDTH} repeats=7 median_ms={:.3} vectors_per_second={:.0}",
        times[3] * 1000.0,
        ROWS as f64 / times[3]
    );
}
