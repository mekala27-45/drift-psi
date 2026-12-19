use crate::{input, metrics::Sum, valid_value, Config, MAX_DIMS};
use serde::{Deserialize, Serialize};
use std::io::BufRead;

const MAX_CELLS: usize = 16_777_216;
const VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    version: u32,
    pub(crate) config: Config,
    pub(crate) rows: usize,
    pub(crate) axes: Vec<Axis>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Axis {
    pub min: f64,
    pub upper: Vec<f64>,
    pub counts: Vec<usize>,
    pub mean: f64,
}

impl Axis {
    fn fit(mut values: Vec<f64>, bins: usize, sum: Sum) -> Self {
        values.sort_unstable_by(f64::total_cmp);
        let n = values.len();
        let min = values[0];
        let mean = sum.mean(n).clamp(min, values[n - 1]);
        let mut upper: Vec<_> = (1..=bins)
            .map(|k| values[(k * n).div_ceil(bins) - 1])
            .collect();
        upper.dedup();
        let mut counts = vec![0; upper.len() + 2];
        let mut seen = 0;
        for (i, &limit) in upper.iter().enumerate() {
            let end = values.partition_point(|&x| x <= limit);
            counts[i + 1] = end - seen;
            seen = end;
        }
        Self {
            min,
            upper,
            counts,
            mean,
        }
    }

    pub fn bin(&self, x: f64) -> usize {
        if x < self.min {
            0
        } else {
            1 + self.upper.partition_point(|&bound| bound < x)
        }
    }

    fn valid(&self, n: usize, bins: usize) -> bool {
        if self.upper.is_empty()
            || self.upper.len() > bins
            || self.counts.len() != self.upper.len() + 2
            || !valid_value(self.min)
            || !valid_value(self.mean)
            || self.upper.iter().any(|&x| !valid_value(x))
            || self.upper.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return false;
        }
        let last = self.upper.len();
        if self.min > self.upper[0]
            || self.mean < self.min
            || self.mean > self.upper[last - 1]
            || self.counts[0] != 0
            || self.counts[last + 1] != 0
            || self.counts[1..=last].contains(&0)
            || self
                .counts
                .iter()
                .try_fold(0usize, |sum, &x| sum.checked_add(x))
                != Some(n)
        {
            return false;
        }
        // Every occupied upper bound must have been chosen by a nearest rank.
        let mut end = 0;
        for &count in &self.counts[1..=last] {
            let start = end;
            end += count;
            if !(1..=bins).any(|k| {
                let rank = (k * n).div_ceil(bins);
                start < rank && rank <= end
            }) {
                return false;
            }
        }
        true
    }
}

impl Profile {
    /// Validate profiles loaded from storage before accepting any current rows.
    pub fn validate(&self) -> Result<(), String> {
        self.config.validate()?;
        if self.version != VERSION
            || !(1..=MAX_DIMS).contains(&self.axes.len())
            || self.rows == 0
            || self.rows > MAX_CELLS / self.axes.len()
        {
            return Err("unsupported profile version or shape".into());
        }
        for (i, axis) in self.axes.iter().enumerate() {
            if !axis.valid(self.rows, self.config.bins) {
                return Err(format!("inconsistent reference profile at dimension {i}"));
            }
        }
        Ok(())
    }
}

/// Fit exact empirical quantiles using only the reference batch.
pub fn fit(reader: impl BufRead, config: Config) -> Result<Profile, String> {
    config.validate()?;
    let mut columns: Vec<Vec<f64>> = Vec::new();
    let mut sums = Vec::new();
    let rows = input::scan(reader, None, |row| {
        if columns.is_empty() {
            columns.resize_with(row.len(), Vec::new);
            sums.resize(row.len(), Sum::default());
        }
        if columns[0].len() >= MAX_CELLS / row.len() {
            return Err(format!("reference exceeds {MAX_CELLS} coordinates"));
        }
        for ((column, sum), &x) in columns.iter_mut().zip(&mut sums).zip(row) {
            column.push(x);
            sum.add(x);
        }
        Ok(())
    })?;
    let axes = columns
        .into_iter()
        .zip(sums)
        .map(|(col, sum)| Axis::fit(col, config.bins, sum))
        .collect();
    Ok(Profile {
        version: VERSION,
        config,
        rows,
        axes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_edges_and_both_tails_are_distinct() {
        let p = fit(
            &b"[0]\n[1]\n[2]\n[3]"[..],
            Config {
                bins: 2,
                ..Config::default()
            },
        )
        .unwrap();
        let axis = &p.axes[0];
        assert_eq!(axis.upper, [1.0, 3.0]);
        assert_eq!(axis.counts, [0, 2, 2, 0]);
        assert_eq!(
            [-1., 0., 1., 2., 3., 4.].map(|x| axis.bin(x)),
            [0, 1, 1, 2, 2, 3]
        );
    }

    #[test]
    fn a_constant_keeps_a_bin_for_equality() {
        let p = fit(&b"[7]\n[7]"[..], Config::default()).unwrap();
        assert_eq!(p.axes[0].counts, [0, 2, 0]);
        assert_eq!([6., 7., 9.].map(|x| p.axes[0].bin(x)), [0, 1, 2]);
    }

    #[test]
    fn duplicate_quantiles_collapse() {
        let p = fit(&b"[0]\n[1]\n[0]\n[0]"[..], Config::default()).unwrap();
        assert_eq!(p.axes[0].upper, [0., 1.]);
        assert_eq!(p.axes[0].counts, [0, 3, 1, 0]);
        p.validate().unwrap();
    }
}
