# drift-psi

[![CI](https://github.com/mekala27-45/drift-psi/actions/workflows/ci.yml/badge.svg)](https://github.com/mekala27-45/drift-psi/actions/workflows/ci.yml)

I wanted to catch a change that a centroid comparison can miss. In the example below, the average embedding stays fixed while one coordinate spreads out. Its population stability index (PSI) rises to **0.4112**. Centroid cosine distance stays at **0.0000**.

This Rust CLI learns a reference distribution for each coordinate and scores subsequent batches one vector at a time. It works with embeddings you have already computed. No model weights or inference service are required.

![Offline report showing one flagged dimension, its reference bins and the new distribution](docs/preview.png)

## Reproduce the example

Install Rust with rustup. The repository pins the toolchain and dependencies.

```sh
git clone https://github.com/mekala27-45/drift-psi.git
cd drift-psi
cargo run --locked --release -- compare examples/reference.jsonl examples/current.jsonl --config examples/config.json --html --out report.html
```

Open `report.html` in a browser. Select a dimension to inspect its histogram, filter flagged dimensions, or save the JSON result. The report works offline. Omit `--html --out report.html` to print JSON instead.

The two synthetic batches each contain 40 six-dimensional vectors. Both have centroid `[4, 0, 0, 0, 0, 2.5]`. In dimension 1, the combined share at −3 and 3 grows from 50% to 80%. The [example configuration](examples/config.json) uses four target bins.

| Report field | Example value |
| --- | ---: |
| `verdict` | `drift` |
| `max_psi` | 0.4111851622 |
| `flagged_dimensions` | 1 |
| `centroid_cosine_distance` | 0.0 |

## Score the next batch

Fit once on the reference period. Keep the versioned profile alongside the model and preprocessing version that produced it.

```sh
cargo run --locked --release -- fit examples/reference.jsonl --config examples/config.json --out profile.json
cargo run --locked --release -- check profile.json examples/current.jsonl --gate
```

The second command deliberately returns **2** for this example. Without `--gate`, successful comparisons always return 0. The gate writes the same report before returning its status.

| Exit | Meaning |
| ---: | --- |
| 0 | Success, with no alert if gated |
| 1 | Invalid input, profile, configuration or I/O failure |
| 2 | At least one PSI or the centroid distance reached its threshold |
| 3 | No PSI alert and at least one centroid has zero norm |

Use `-` for a single batch on stdin. This Windows PowerShell 5.1 example uses the saved profile and the release binary built above. The batch reader tolerates repeated UTF-8 byte-order marks at the start of a pipe. A mark on a later line is an input error.

```powershell
Get-Content -LiteralPath .\examples\current.jsonl | .\target\release\drift-psi.exe check .\profile.json - --gate --out result.json
$code = $LASTEXITCODE
if ($code -eq 1) { throw 'Drift check failed' }
Get-Content -LiteralPath .\result.json -Raw | ConvertFrom-Json | Select-Object verdict, max_psi, flagged_dimensions
```

`--out` creates a new file and refuses to overwrite one. Use it to write UTF-8 directly from the CLI. A profile stores counts, cuts, means and settings. It omits the original rows, but the statistics can still disclose values from small cohorts.

## Data contract

Each line is a JSON array of finite numbers. Row counts may differ. The same coordinate must represent the same feature on both sides. Refit after changing the embedding model, feature order, pooling or normalization.

```jsonl
[0.4, -0.1, 0.8]
[0.1, 0.5, 0.3]
```

- Input accepts UTF-8 with an optional initial byte-order mark. Empty lines, ragged vectors and invalid numbers fail the batch.
- Each row is limited to 1 MiB including its newline, 4,096 coordinates and absolute values up to `1e100`. A reference can contain up to 16,777,216 coordinates in total. A scoring run accepts up to one billion rows.
- The optional JSON configuration requires all four fields below. The saved profile fixes the binning and thresholds for `check`. Unknown fields and incompatible profile versions are rejected.

| Setting | Default | Constraint |
| --- | ---: | --- |
| `bins` | 10 | 2 to 64 target bins before collapsing ties |
| `epsilon` | 0.001 | 1e-12 to 0.01 per bin |
| `psi_threshold` | 0.25 | Positive and finite |
| `cosine_threshold` | 0.1 | Greater than 0 and at most 2 |

## How the scores work

1. [Fit](src/profile.rs) sorts each reference coordinate and selects nearest-rank quantiles. Repeated upper bounds collapse. The first and last bins count values strictly below the reference minimum and above the maximum. Constant coordinates keep three bins for below, equal and above.
2. [Score](src/lib.rs) uses the same boundaries on every incoming vector. Let `p` and `q` be the reference and current bin shares. Each share becomes `(share + epsilon) / (1 + k × epsilon)` for `k` bins, including tails. PSI is the sum of `(q − p) × ln(q / p)` over the smoothed shares.
3. [Cosine distance](src/metrics.rs) uses compensated sums for the two means and half the squared distance between their unit vectors. This equals one minus cosine similarity. A zero mean vector produces JSON `null`. A PSI alert still takes precedence.
4. The report ranks dimensions by decreasing PSI, breaking ties by zero-based coordinate index. Scores use unrounded values for decisions.

For `d` dimensions, `n` reference rows and `b` target bins, fitting uses O(d n log n) time and O(d n) storage. Scoring uses O(d log b) time per vector and O(d b) working storage independent of the number of current rows.

**Blind spot.** Changing `[[1,1],[3,3]]` to `[[1,3],[3,1]]` reverses the correlation but preserves both marginals and the centroid. Both scores stay zero. A [test](tests/drift.rs) records that limitation. Calibrate thresholds on representative stable windows, especially when checking many dimensions. Measure model accuracy separately on labeled data.

## Verification and benchmark

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
cargo run --locked --release --example throughput
```

The [benchmark](examples/throughput.rs) scores 4,096 synthetic 128-dimensional vectors from an in-memory JSON Lines buffer. It times parsing and scoring over seven passes after a warm-up. It excludes fitting, disk access and rendering. A [GitHub-hosted Linux run](https://github.com/mekala27-45/drift-psi/actions/runs/50432024313) recorded a 14.332 ms median. Throughput depends on the machine and input.

[CI](.github/workflows/ci.yml) runs Rust tests on Linux and Windows, checks PowerShell pipes, compares the CLI with a [Python standard-library implementation](verification/oracle.py) on 100 deterministic cases, and exercises the HTML report in [Chrome](verification/report.py). The Linux job uploads the example HTML, JSON and screenshot as `drift-example`.

[Population stability index reference](https://support.minitab.com/en-us/model-ops/monitor-deployed-models/details-about-the-population-stability-index-psi/) · [Cosine distance definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cosine.html)
