use std::{
    io::Write,
    process::{Command, Output, Stdio},
};

fn cmd() -> Command {
    Command::new(env!("CARGO_BIN_EXE_drift-psi"))
}

fn stdin(args: &[&str], data: &[u8]) -> Output {
    let mut p = cmd()
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    p.stdin.take().unwrap().write_all(data).unwrap();
    p.wait_with_output().unwrap()
}

#[test]
fn drift_gate_is_opt_in_and_keeps_the_report() {
    let args = [
        "compare",
        "examples/reference.jsonl",
        "examples/current.jsonl",
        "--config",
        "examples/config.json",
    ];
    let out = cmd().args(args).output().unwrap();
    assert!(out.status.success());
    let gated = cmd().args(args).arg("--gate").output().unwrap();
    assert_eq!(gated.status.code(), Some(2));
    assert_eq!(gated.stdout, out.stdout);
    let same = stdin(
        &["compare", "examples/reference.jsonl", "-", "--gate"],
        include_bytes!("../examples/reference.jsonl"),
    );
    assert!(same.status.success());
}

#[test]
fn fitted_profile_on_disk_matches_direct_comparison() {
    let path = std::env::temp_dir().join(format!("drift-psi-{}.json", std::process::id()));
    let fit = || {
        cmd()
            .args(["fit", "examples/reference.jsonl", "--out"])
            .arg(&path)
            .output()
            .unwrap()
    };
    assert!(fit().status.success());
    assert_eq!(fit().status.code(), Some(1));
    let saved = cmd()
        .arg("check")
        .arg(&path)
        .arg("examples/current.jsonl")
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    let direct = cmd()
        .args([
            "compare",
            "examples/reference.jsonl",
            "examples/current.jsonl",
        ])
        .output()
        .unwrap();
    assert!(saved.status.success() && direct.status.success());
    assert_eq!(saved.stdout, direct.stdout);
}

#[test]
fn invalid_calls_and_missing_inputs_never_emit_a_report() {
    for args in [
        vec![],
        vec!["compare", "-", "-"],
        vec!["fit", "absent.jsonl"],
        vec!["check", "-", "a"],
        vec!["fit", "examples/current.jsonl", "--gate"],
        vec!["compare", "a", "b", "--out"],
        vec!["fit", "-", "--typo"],
        vec![
            "fit",
            "examples/reference.jsonl",
            "--config",
            "examples/current.jsonl",
        ],
    ] {
        let out = cmd().args(args).output().unwrap();
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        assert!(!out.stderr.is_empty());
    }
}

#[test]
fn windows_bom_is_accepted_only_at_the_start() {
    let plain = stdin(&["fit", "-"], b"[1]\r\n[2]\r\n");
    let marked = stdin(&["fit", "-"], b"\xef\xbb\xbf[1]\r\n[2]\r\n");
    let middle = stdin(&["fit", "-"], b"[1]\r\n\xef\xbb\xbf[2]\r\n");
    assert!(plain.status.success() && marked.status.success());
    assert_eq!(plain.stdout, marked.stdout);
    let twice = stdin(&["fit", "-"], b"\xef\xbb\xbf\xef\xbb\xbf[1]\r\n[2]\r\n");
    assert_eq!(twice.stdout, plain.stdout);
    assert_eq!(middle.status.code(), Some(1));
}

#[test]
fn errors_do_not_echo_embedding_values() {
    let out = stdin(&["fit", "-"], b"[123456.7, \"private\"]");
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("line 1") && !err.contains("123456.7") && !err.contains("private"));
}
