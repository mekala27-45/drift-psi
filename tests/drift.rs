use drift_psi::{check, fit, Config, Profile, Verdict};
use serde_json::{json, Value};

fn run(a: &str, b: &str) -> drift_psi::Report {
    let reference = fit(a.as_bytes(), Config::default()).unwrap();
    check(&reference, b.as_bytes()).unwrap()
}

#[test]
fn demo_has_exactly_one_flagged_coordinate_and_no_rotation() {
    let cfg = serde_json::from_str(include_str!("../examples/config.json")).unwrap();
    let p = fit(&include_bytes!("../examples/reference.jsonl")[..], cfg).unwrap();
    let r = check(&p, &include_bytes!("../examples/current.jsonl")[..]).unwrap();
    assert_eq!((r.reference_rows, r.current_rows), (40, 40));
    assert_eq!(r.verdict, Verdict::Drift);
    assert_eq!(r.centroid_cosine_distance, Some(0.0));
    assert_eq!(r.flagged_dimensions, 1);
    assert_eq!(r.dimensions[0].index, 1);
    assert_eq!(r.dimensions[0].current_counts, [0, 16, 4, 4, 16, 0]);
    assert_eq!(r.dimensions[0].reference_counts, [0, 10, 10, 10, 10, 0]);
    assert!((r.max_psi - 0.30 * (401.0_f64 / 101.0).ln() / 1.006).abs() < 1e-12);
}

#[test]
fn unchanged_marginals_can_hide_a_correlation_reversal() {
    let r = run("[1,1]\n[3,3]", "[1,3]\n[3,1]");
    assert_eq!(r.max_psi, 0.0);
    assert_eq!(r.centroid_cosine_distance, Some(0.0));
    assert_eq!(r.verdict, Verdict::Stable);
}

#[test]
fn zero_centroid_is_unknown_unless_psi_indicates_drift() {
    let p = "[-1]\n[1]";
    assert_eq!(run(p, p).verdict, Verdict::Indeterminate);
    let r = run(p, "[-10]\n[10]");
    assert_eq!(r.centroid_cosine_distance, None);
    assert!(!r.cosine_flagged);
    assert_eq!(r.verdict, Verdict::Drift);
}

#[test]
fn constant_coordinate_can_shift_without_rotation() {
    let r = run("[7]\n[7]", "[9]");
    assert_eq!(r.verdict, Verdict::Drift);
    assert_eq!(r.dimensions[0].current_counts, [0, 0, 1]);
    assert_eq!(r.centroid_cosine_distance, Some(0.0));
}

#[test]
fn cosine_alone_can_trigger_at_the_exact_limit() {
    let cfg = Config {
        psi_threshold: 100.,
        cosine_threshold: 1.,
        ..Config::default()
    };
    let p = fit(&b"[1,0]"[..], cfg).unwrap();
    let r = check(&p, &b"[0,1]"[..]).unwrap();
    assert_eq!(r.flagged_dimensions, 0);
    assert!(r.cosine_flagged);
    assert_eq!(r.verdict, Verdict::Drift);
}

#[test]
fn psi_threshold_is_inclusive() {
    let score = run("[7]", "[9]").max_psi;
    let cfg = Config {
        psi_threshold: score,
        ..Config::default()
    };
    let p = fit(&b"[7]"[..], cfg).unwrap();
    assert_eq!(check(&p, &b"[9]"[..]).unwrap().verdict, Verdict::Drift);
}

#[test]
fn ties_sort_by_dimension_and_unequal_batches_are_allowed() {
    let r = run("[2,2,2]", "[2,2,2]\n[2,2,2]");
    assert_eq!(r.verdict, Verdict::Stable);
    assert_eq!(
        r.dimensions.iter().map(|d| d.index).collect::<Vec<_>>(),
        [0, 1, 2]
    );
}

#[test]
fn rejects_malformed_rows_and_width_changes() {
    for bad in [
        "",
        "\n",
        "[]",
        "[1]\n[2,3]",
        "[NaN]",
        "[1e999]",
        "[1e101]",
        "[null]",
        "[true]",
        "[\"1\"]",
    ] {
        assert!(fit(bad.as_bytes(), Config::default()).is_err(), "{bad}");
    }
    let p = fit(&b"[1,2]"[..], Config::default()).unwrap();
    assert!(check(&p, &b"[1,2]\n[3]"[..])
        .unwrap_err()
        .contains("line 2"));
    assert!(check(&p, &b""[..]).is_err());
}

#[test]
fn input_limits_apply_before_scoring() {
    let wide = serde_json::to_vec(&vec![0; 4097]).unwrap();
    assert!(fit(&wide[..], Config::default()).is_err());
    let long = vec![b' '; 1_048_577];
    assert!(fit(&long[..], Config::default())
        .unwrap_err()
        .contains("1 MiB"));
}

#[test]
fn profile_roundtrip_preserves_subtle_decimal_boundaries() {
    let input = b"[0.12345678901234566]\r\n[0.12345678901234568]\r\n";
    let p = fit(&input[..], Config::default()).unwrap();
    let copy: Profile = serde_json::from_slice(&serde_json::to_vec(&p).unwrap()).unwrap();
    assert_eq!(check(&copy, &input[..]).unwrap().max_psi, 0.0);
}

#[test]
fn damaged_profiles_are_rejected_before_reading_rows() {
    let p = fit(&b"[1]\n[2]"[..], Config::default()).unwrap();
    let original = serde_json::to_value(p).unwrap();
    for (path, bad) in [
        ("/version", json!(2)),
        ("/rows", json!(0)),
        ("/axes", json!([])),
        ("/axes/0/upper", json!([2, 1])),
        ("/axes/0/upper", json!([1, 1])),
        ("/axes/0/counts", json!([1, 1])),
        ("/axes/0/counts", json!([0, 1, 2, 0])),
        ("/axes/0/counts", json!([0, usize::MAX, 1, 0])),
        ("/axes/0/counts", json!([1, 0, 1, 0])),
        ("/axes/0/mean", json!(4)),
        ("/config/epsilon", json!(0)),
        ("/config/bins", json!(65)),
    ] {
        let mut data: Value = original.clone();
        *data.pointer_mut(path).unwrap() = bad;
        let changed: Profile = serde_json::from_value(data).unwrap();
        assert!(changed.validate().is_err(), "{path}");
        assert!(check(&changed, &b"[1]"[..]).is_err());
    }
}

#[test]
fn configuration_is_strict() {
    for bad in [
        Config {
            bins: 1,
            ..Config::default()
        },
        Config {
            epsilon: f64::NAN,
            ..Config::default()
        },
        Config {
            psi_threshold: f64::INFINITY,
            ..Config::default()
        },
        Config {
            cosine_threshold: 2.1,
            ..Config::default()
        },
    ] {
        assert!(bad.validate().is_err());
    }
    let mut value = serde_json::to_value(Config::default()).unwrap();
    value["typo"] = json!(false);
    assert!(serde_json::from_value::<Config>(value).is_err());
}
