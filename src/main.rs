use drift_psi::{check, fit, Config, Profile, Verdict};
use serde::de::DeserializeOwned;
use std::{
    env,
    fs::File,
    io::{self, BufRead, BufReader, Read, Write},
    process::ExitCode,
};

const HELP: &str = "drift-psi 0.1.0

  drift-psi fit REFERENCE [--config FILE] [--out FILE]
  drift-psi check PROFILE CURRENT [--gate] [--html] [--out FILE]
  drift-psi compare REFERENCE CURRENT [--config FILE] [--gate] [--html] [--out FILE]

Each batch is JSON Lines, one numeric array per line. Use - for one batch on stdin.
Output is JSON unless --html is set. --out creates a new file instead of using
stdout. --gate returns 2 for drift
and 3 for an indeterminate result. Bad inputs and I/O errors return 1.";

#[derive(Default)]
struct Options {
    config: Option<String>,
    out: Option<String>,
    gate: bool,
    html: bool,
    paths: Vec<String>,
}

fn filename(args: &mut impl Iterator<Item = String>) -> Result<String, String> {
    args.next()
        .filter(|s| !s.starts_with('-') && !s.is_empty())
        .ok_or_else(|| "expected a filename after option".to_owned())
}

fn options(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut o = Options::default();
    while let Some(s) = args.next() {
        match s.as_str() {
            "--gate" if !o.gate => o.gate = true,
            "--html" if !o.html => o.html = true,
            "--config" if o.config.is_none() => o.config = Some(filename(&mut args)?),
            "--out" if o.out.is_none() => o.out = Some(filename(&mut args)?),
            "-" => o.paths.push(s),
            _ if s.starts_with('-') => return Err(format!("unknown or repeated option: {s}")),
            _ => o.paths.push(s),
        }
    }
    if o.paths.iter().filter(|s| s.as_str() == "-").count() > 1 {
        return Err("stdin may be used only once".into());
    }
    Ok(o)
}

fn batch(path: &str) -> Result<Box<dyn BufRead>, String> {
    if path == "-" {
        return Ok(Box::new(io::stdin().lock()));
    }
    let f = File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
    Ok(Box::new(BufReader::new(f)))
}

fn read_json<T: DeserializeOwned>(path: &str, limit: u64) -> Result<T, String> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|f| f.take(limit + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("cannot read {path}: {e}"))?;
    if bytes.len() as u64 > limit {
        return Err(format!("{path} exceeds {limit} bytes"));
    }
    let json = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
    serde_json::from_slice(json).map_err(|e| {
        format!(
            "invalid JSON or schema in {path} at {}:{}",
            e.line(),
            e.column()
        )
    })
}

fn write_result(data: &[u8], dest: Option<&str>) -> Result<(), String> {
    let mut output: Box<dyn Write> = match dest {
        Some(path) => {
            Box::new(File::create_new(path).map_err(|e| format!("cannot create {path}: {e}"))?)
        }
        None => Box::new(io::stdout().lock()),
    };
    output
        .write_all(data)
        .and_then(|_| output.write_all(b"\n"))
        .and_then(|_| output.flush())
        .map_err(|e| format!("cannot write output: {e}"))
}

fn run() -> Result<u8, String> {
    let mut args = env::args().skip(1);
    let cmd = args.next().ok_or(HELP)?;
    if cmd == "--help" || cmd == "-h" {
        println!("{HELP}");
        return Ok(0);
    }
    let o = options(args)?;
    let make_profile = |path: &str| {
        let config: Config = match o.config.as_deref() {
            Some(p) => read_json(p, 65_536)?,
            None => Config::default(),
        };
        fit(batch(path)?, config).map_err(|e| format!("reference: {e}"))
    };
    let (profile, current) = match (cmd.as_str(), o.paths.as_slice()) {
        ("fit", [path]) if !o.gate && !o.html => {
            let profile = make_profile(path)?;
            let bytes = serde_json::to_vec(&profile).map_err(|e| e.to_string())?;
            write_result(&bytes, o.out.as_deref())?;
            return Ok(0);
        }
        ("compare", [path, current]) => (make_profile(path)?, current),
        ("check", [path, current]) if path != "-" && o.config.is_none() => {
            let profile: Profile = read_json(path, 32 * 1024 * 1024)?;
            (profile, current)
        }
        _ => return Err(HELP.into()),
    };
    let report = check(&profile, batch(current)?).map_err(|e| format!("check: {e}"))?;
    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    let body = if o.html {
        // Keep the JSON inert even if the report schema later gains text labels.
        include_str!("report.html").replace("__DRIFT_REPORT__", &json.replace('<', "\\u003c"))
    } else {
        json
    };
    write_result(body.as_bytes(), o.out.as_deref())?;
    Ok(match report.verdict {
        Verdict::Drift if o.gate => 2,
        Verdict::Indeterminate if o.gate => 3,
        _ => 0,
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("drift-psi: {e}");
            ExitCode::FAILURE
        }
    }
}
