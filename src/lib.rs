//! Fit reference histograms once, then score independent JSON Lines batches.

mod input;
mod metrics;
mod profile;

use metrics::Sum;
pub use profile::{fit, Profile};
use serde::{Deserialize, Serialize};
use std::io::BufRead;

const MAX_DIMS: usize = 4096;

fn valid_value(x: f64) -> bool {
    x.is_finite() && x.abs() <= 1e100
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub bins: usize,
    pub epsilon: f64,
    pub psi_threshold: f64,
    pub cosine_threshold: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bins: 10,
            epsilon: 0.001,
            psi_threshold: 0.25,
            cosine_threshold: 0.1,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if !(2..=64).contains(&self.bins) {
            return Err("bins must be between 2 and 64".into());
        }
        if !(1e-12..=0.01).contains(&self.epsilon) {
            return Err("epsilon must be between 1e-12 and 0.01".into());
        }
        if !self.psi_threshold.is_finite() || self.psi_threshold <= 0.0 {
            return Err("psi_threshold must be finite and positive".into());
        }
        if !(self.cosine_threshold > 0.0 && self.cosine_threshold <= 2.0) {
            return Err("cosine_threshold must be in (0, 2]".into());
        }
        Ok(())
    }
}

#[derive(Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Stable,
    Drift,
    Indeterminate,
}

#[derive(Debug, Serialize)]
pub struct Dimension {
    pub index: usize,
    pub psi: f64,
    pub flagged: bool,
    pub min: f64,
    pub upper: Vec<f64>,
    pub reference_counts: Vec<usize>,
    pub current_counts: Vec<usize>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub verdict: Verdict,
    pub config: Config,
    pub reference_rows: usize,
    pub current_rows: usize,
    pub centroid_cosine_distance: Option<f64>,
    pub cosine_flagged: bool,
    pub flagged_dimensions: usize,
    pub max_psi: f64,
    pub dimensions: Vec<Dimension>,
}

/// Score a batch using fixed reference bins. No current vectors are retained.
pub fn check(profile: &Profile, reader: impl BufRead) -> Result<Report, String> {
    profile.validate()?;
    let config = profile.config;
    let width = profile.axes.len();
    let mut sums = vec![Sum::default(); width];
    let mut hist: Vec<_> = profile
        .axes
        .iter()
        .map(|a| vec![0; a.counts.len()])
        .collect();
    let n = input::scan(reader, Some(width), |row| {
        for (j, &x) in row.iter().enumerate() {
            sums[j].add(x);
            hist[j][profile.axes[j].bin(x)] += 1;
        }
        Ok(())
    })?;
    let old: Vec<_> = profile.axes.iter().map(|a| a.mean).collect();
    let new: Vec<_> = sums.iter().map(|s| s.mean(n)).collect();
    let distance = metrics::cosine(&old, &new);
    let cosine_flagged = distance.is_some_and(|d| d >= config.cosine_threshold);
    let mut dimensions: Vec<_> = profile
        .axes
        .iter()
        .zip(hist)
        .enumerate()
        .map(|(index, (axis, current_counts))| {
            let psi = metrics::psi(&axis.counts, &current_counts, config.epsilon);
            Dimension {
                index,
                psi,
                flagged: psi >= config.psi_threshold,
                min: axis.min,
                upper: axis.upper.clone(),
                reference_counts: axis.counts.clone(),
                current_counts,
            }
        })
        .collect();
    dimensions.sort_by(|a, b| b.psi.total_cmp(&a.psi).then(a.index.cmp(&b.index)));
    let flagged_dimensions = dimensions.iter().filter(|d| d.flagged).count();
    let verdict = if cosine_flagged || flagged_dimensions > 0 {
        Verdict::Drift
    } else if distance.is_none() {
        Verdict::Indeterminate
    } else {
        Verdict::Stable
    };
    Ok(Report {
        verdict,
        config,
        reference_rows: profile.rows,
        current_rows: n,
        centroid_cosine_distance: distance,
        cosine_flagged,
        flagged_dimensions,
        max_psi: dimensions[0].psi,
        dimensions,
    })
}
