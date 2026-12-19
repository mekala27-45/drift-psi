"""Cross-check the compiled CLI against a scalar implementation using the Python standard library."""

import json
import math
import random
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def histogram(values, floor, upper):
    counts = [0] * (len(upper) + 2)
    for value in values:
        if value < floor:
            counts[0] += 1
        else:
            # Explicit linear search is independent of the Rust binary search.
            for index, cut in enumerate(upper, start=1):
                if value <= cut:
                    counts[index] += 1
                    break
            else:
                counts[-1] += 1
    return counts


def psi(left, right, eps):
    def smooth(counts):
        raw = [c / sum(counts) + eps for c in counts]
        return [v / math.fsum(raw) for v in raw]

    return math.fsum((q - p) * (math.log(q) - math.log(p))
                     for p, q in zip(smooth(left), smooth(right)))


def oracle(a, b, cfg):
    scores = {}
    for i, (reference, current) in enumerate(zip(zip(*a), zip(*b))):
        ref = sorted(reference)
        bins = cfg["bins"]
        limits = sorted({ref[math.ceil(k * len(ref) / bins) - 1] for k in range(1, bins + 1)})
        r = histogram(ref, ref[0], limits)
        c = histogram(current, ref[0], limits)
        scores[i] = (limits, r, c, psi(r, c, cfg["epsilon"]))
    x, y = ([math.fsum(col) / len(rows) for col in zip(*rows)] for rows in (a, b))
    den = math.hypot(*x) * math.hypot(*y)
    dist = None if den == 0 else 1 - math.fsum(i * j for i, j in zip(x, y)) / den
    return scores, dist


def verify(binary, tmp, a, b, cfg):
    def run(*args):
        return subprocess.run([binary, *args], capture_output=True, text=True, check=False)

    ref, cur, config, profile = [tmp / name for name in ("ref", "cur", "cfg", "profile")]
    for path, data in ((ref, a), (cur, b)):
        path.write_text("".join(json.dumps(row) + "\n" for row in data), encoding="utf-8")
    config.write_text(json.dumps(cfg), encoding="utf-8")
    ref_scores, dist = oracle(a, b, cfg)
    direct = run("compare", ref, cur, "--config", config)
    assert direct.returncode == 0, direct.stderr
    fit = run("fit", ref, "--config", config)
    assert fit.returncode == 0, fit.stderr
    profile.write_text(fit.stdout, encoding="utf-8")
    checked = run("check", profile, cur, "--gate")
    assert direct.stdout == checked.stdout, checked.stderr
    report = json.loads(direct.stdout)
    n = sum(score >= cfg["psi_threshold"] for _, _, _, score in ref_scores.values())
    drift = n > 0 or (dist is not None and dist >= cfg["cosine_threshold"])
    expected = "drift" if drift else "indeterminate" if dist is None else "stable"
    assert report["verdict"] == expected
    assert checked.returncode == {"drift": 2, "indeterminate": 3, "stable": 0}[expected]
    assert report["flagged_dimensions"] == n
    got = report["centroid_cosine_distance"]
    if dist is None:
        assert got is None
    else:
        assert math.isclose(got, dist, abs_tol=1e-12)
    assert sorted(row["index"] for row in report["dimensions"]) == list(ref_scores)
    for row in report["dimensions"]:
        limits, r, c, score = ref_scores[row["index"]]
        assert (row["upper"], row["reference_counts"], row["current_counts"]) == (limits, r, c)
        assert math.isclose(row["psi"], score, rel_tol=1e-12, abs_tol=1e-12)
    return expected


def main(binary):
    rng = random.Random(451)
    cases = [
        ([[1, -1], [1, 1]], [[1, -10], [1, 10]]),
        ([[1, 1], [3, 3]], [[1, 3], [3, 1]]),
        ([[-1], [1]], [[1], [-1]]),
        ([[7]], [[9]]),
    ]
    for i in range(96):
        width = rng.randint(1, 15)

        def rows():
            return [[rng.randint(-4, 4) / 2 for _ in range(width)]
                    for _ in range(rng.randint(1, 50))]

        a = rows()
        cases.append((a, a[::-1] * 2 if i % 4 == 0 else rows()))

    counts = {"stable": 0, "drift": 0, "indeterminate": 0}
    with TemporaryDirectory() as folder:
        for a, b in cases:
            cfg = dict(bins=rng.choice([2, 4, 10, 64]), epsilon=rng.choice([1e-6, 0.001]),
                       psi_threshold=0.25, cosine_threshold=0.1)
            counts[verify(binary, Path(folder), a, b, cfg)] += 1
    print(f"ORACLE {len(cases)} cases passed {counts}")


if __name__ == "__main__":
    main(sys.argv[1])
