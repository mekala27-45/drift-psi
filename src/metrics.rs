//! Numerically stable primitives for bounded, finite inputs.

#[derive(Clone, Copy, Default)]
pub(crate) struct Sum {
    partial: f64,
    correction: f64,
}

impl Sum {
    // Neumaier summation keeps small values when large terms cancel.
    pub(crate) fn add(&mut self, x: f64) {
        let next = self.partial + x;
        self.correction += if self.partial.abs() >= x.abs() {
            (self.partial - next) + x
        } else {
            (x - next) + self.partial
        };
        self.partial = next;
    }

    pub(crate) fn mean(self, n: usize) -> f64 {
        (self.partial + self.correction) / n as f64
    }
}

fn unit(v: &[f64]) -> Option<Vec<f64>> {
    let peak = v.iter().map(|x| x.abs()).fold(0.0, f64::max);
    if peak == 0.0 {
        return None;
    }
    let length = v.iter().map(|x| (x / peak).powi(2)).sum::<f64>().sqrt();
    Some(v.iter().map(|x| (x / peak) / length).collect())
}

// Half the squared distance between unit vectors equals 1 - cosine similarity.
// Subtracting close unit vectors first preserves small angular shifts.
pub(crate) fn cosine(a: &[f64], b: &[f64]) -> Option<f64> {
    let a = unit(a)?;
    let b = unit(b)?;
    let squared = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
    Some((0.5 * squared).clamp(0.0, 2.0))
}

pub(crate) fn psi(a: &[usize], b: &[usize], epsilon: f64) -> f64 {
    let norm = 1.0 + a.len() as f64 * epsilon;
    let shares = |counts: &[usize]| {
        let n = counts.iter().sum::<usize>() as f64;
        counts
            .iter()
            .map(|&v| (v as f64 / n + epsilon) / norm)
            .collect::<Vec<_>>()
    };
    shares(a)
        .into_iter()
        .zip(shares(b))
        .map(|(p, q)| (q - p) * (q / p).ln())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_handles_extreme_scales_and_opposite_directions() {
        assert_eq!(cosine(&[0.0], &[1.0]), None);
        assert_eq!(cosine(&[1e-300], &[-1e300]), Some(2.0));
        assert_eq!(cosine(&[1.0, 0.0], &[0.0, 1.0]), Some(1.0));
        assert_eq!(cosine(&[2.0, 4.0], &[1.0, 2.0]), Some(0.0));
    }

    #[test]
    fn small_angles_survive_roundoff() {
        let d = cosine(&[1.0, 0.0], &[1.0, 1e-10]).unwrap();
        assert!((d - 5e-21).abs() < 1e-32);
    }

    #[test]
    fn normalized_psi_handles_sparse_bins_and_unequal_samples() {
        let a = [0, 2, 2, 0];
        let b = [2, 0, 0, 2];
        assert_eq!(psi(&a, &[0, 3, 3, 0], 0.001), 0.0);
        let expected = 2.0 * 501.0_f64.ln() / 1.004;
        assert!((psi(&a, &b, 0.001) - expected).abs() < 1e-12);
        assert!((psi(&b, &a, 0.001) - expected).abs() < 1e-12);
    }

    #[test]
    fn mean_retains_a_small_term_after_cancellation() {
        let mut sum = Sum::default();
        for x in [1e90, 3.0, -1e90] {
            sum.add(x);
        }
        assert_eq!(sum.mean(3), 1.0);
    }
}
