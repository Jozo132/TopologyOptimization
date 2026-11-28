//! File-granted Wasm frontend + unmodified native FieldCraft solver and UI.
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
use serde::Deserialize;
use serde_json::{Value, json};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const MAX_REQUEST: u64 = 900_000;
const FIELDCRAFT: &str = "0.8.1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    protocol: u32,
    job_id: String,
    deck: String,
    force_n: [f64; 3],
    metadata: Value,
}

impl Request {
    fn validate(&self, filename: &str) -> Result<()> {
        if self.protocol != 1
            || !valid_id(&self.job_id)
            || filename != format!("{}.request.json", self.job_id)
        {
            return Err("unsupported request protocol or invalid analysis name".into());
        }
        if self
            .force_n
            .iter()
            .any(|f| !f.is_finite() || f.abs() > 100_000_000.0)
            || self.force_n.iter().all(|f| *f == 0.0)
        {
            return Err("force must be finite, nonzero and within 100 MN per axis".into());
        }
        // Only the mesh/material/sets handoff dialect, never paths, includes or scripts.
        let allowed = [
            "*NODE",
            "*ELEMENT",
            "*NSET",
            "*MATERIAL",
            "*ELASTIC",
            "*SOLID SECTION",
        ];
        if self.deck.is_empty()
            || self.deck.len() > MAX_REQUEST as usize
            || self.deck.lines().any(|line| {
                let line = line.trim();
                line.starts_with('*')
                    && !allowed.contains(&line.split(',').next().unwrap_or_default())
            })
        {
            return Err("deck contains an unsupported keyword".into());
        }
        Ok(())
    }
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 48 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

struct Options {
    exchange: PathBuf,
    cli: PathBuf,
    ui: Option<PathBuf>,
    once: bool,
}

fn options() -> Result<Option<Options>> {
    let mut args = std::env::args().skip(1);
    let (mut exchange, mut cli, mut ui, mut once, mut no_ui) = (None, None, None, false, false);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--exchange" => {
                exchange = Some(PathBuf::from(
                    args.next().ok_or("--exchange needs a folder")?,
                ))
            }
            "--fieldcraft-cli" => {
                cli = Some(PathBuf::from(
                    args.next().ok_or("--fieldcraft-cli needs an executable")?,
                ))
            }
            "--fieldcraft" => {
                ui = Some(PathBuf::from(
                    args.next().ok_or("--fieldcraft needs an executable")?,
                ))
            }
            "--once" => once = true,
            "--no-ui" => no_ui = true,
            "--help" | "-h" => {
                println!(
                    "topology-fieldcraft-bridge --exchange FOLDER --fieldcraft-cli EXE [--fieldcraft EXE | --no-ui] [--once]\n\
                    Uses unmodified FieldCraft 0.8.1. Watches the granted folder by default.\n\
                    --once processes pending jobs then exits. FieldCraft's full UI opens each solved model.\n\
                    Install the plugin and grant its 'fieldcraft' folder access to FOLDER."
                );
                return Ok(None);
            }
            _ => return Err(format!("unknown argument: {arg}").into()),
        }
    }
    if no_ui && ui.is_some() {
        return Err("choose --fieldcraft or --no-ui".into());
    }
    let sibling = std::env::current_exe()?
        .parent()
        .ok_or("executable has no parent")?
        .join("fieldcraft/bin");
    let suffix = std::env::consts::EXE_SUFFIX;
    if cli.is_none() && sibling.join(format!("fieldcraft-cli{suffix}")).is_file() {
        cli = Some(sibling.join(format!("fieldcraft-cli{suffix}")));
    }
    if !no_ui && ui.is_none() && sibling.join(format!("fieldcraft{suffix}")).is_file() {
        ui = Some(sibling.join(format!("fieldcraft{suffix}")));
    }
    if !no_ui && ui.is_none() {
        return Err("supply --fieldcraft for the results UI, or --no-ui for batch use".into());
    }
    Ok(Some(Options {
        exchange: exchange.ok_or("--exchange is required")?,
        cli: cli.ok_or("--fieldcraft-cli is required")?,
        ui,
        once,
    }))
}

fn write_new(path: &Path, data: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(data)?;
    file.sync_all()?;
    Ok(())
}

fn status(root: &Path, id: &str, state: &str, details: Value) -> Result<()> {
    let value = json!({"protocol":1,"job_id":id,"state":state,"backend":format!("FieldCraft {FIELDCRAFT}"),"details":details});
    let temporary = root.join(format!("{id}.status.tmp"));
    write_new(&temporary, &serde_json::to_vec_pretty(&value)?)?;
    fs::rename(temporary, root.join(format!("{id}.status.json")))?;
    Ok(())
}

fn execute(exe: &Path, args: &[&std::ffi::OsStr], log: &Path) -> Result<()> {
    let output = OpenOptions::new().write(true).create_new(true).open(log)?;
    let mut child = Command::new(exe)
        .args(args)
        .env("FIELDCRAFT_TELEMETRY", "0")
        .stdout(Stdio::from(output.try_clone()?))
        .stderr(Stdio::from(output))
        .spawn()?;
    let start = Instant::now();
    loop {
        if let Some(code) = child.try_wait()? {
            if !code.success() {
                return Err(
                    format!("{} failed ({code}); see {}", exe.display(), log.display()).into(),
                );
            }
            return Ok(());
        }
        if start.elapsed() > Duration::from_secs(300) {
            child.kill()?;
            child.wait()?;
            return Err("FieldCraft exceeded the 300 second job limit".into());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn script(request: &Request, folder: &Path) -> Value {
    json!([
        {"command":"deck.read","params":{"format":"abaqus","path":folder.join("mesh.inp"),"units":"mm-t-s-N-MPa"}},
        {"command":"model.units","params":{"system":"mm-t-s-N-MPa"}},
        {"command":"model.boundary_condition.create","params":{"name":"Clamp","type":"fixed","target":{"set":"Fixed"}}},
        {"command":"model.load.create","params":{"name":"Force","type":"force","target":{"set":"Loaded"},"vector":request.force_n,"distribution":"total"}},
        {"command":"model.step.create","params":{"name":"Static","procedure":{"type":"static"},"boundary_conditions":["Clamp"],"loads":["Force"]}},
        {"command":"solve.static","params":{"step":"Static"}},
        {"command":"results.contour","params":{"step":"Static","field":"von_mises"}},
        {"command":"results.deformed","params":{"step":"Static","scale":1.0}},
        {"command":"results.export.csv","params":{"what":"reactions","step":"Static","sets":["Fixed"],"path":folder.join("reactions.csv")}},
        {"command":"results.export.vtu","params":{"step":"Static","path":folder.join("results.vtu")}},
        {"command":"view.save","params":{"name":"FieldCraft FEA","results":true,"camera":{"yaw":0,"pitch":90,"fov":0,"fit":true}}},
        {"command":"file.save","params":{"path":folder.join("analysis.fieldcraft"),"results":true}}
    ])
}

fn read_capped(path: &Path, root: &Path) -> Result<Vec<u8>> {
    let canonical = path.canonicalize()?;
    if canonical.parent() != Some(root) {
        return Err("handoff file resolves outside the exchange folder".into());
    }
    let file = File::open(canonical)?;
    if file.metadata()?.len() > MAX_REQUEST {
        return Err("handoff file is too large".into());
    }
    let mut bytes = Vec::new();
    file.take(MAX_REQUEST + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_REQUEST {
        return Err("handoff file grew beyond the size limit".into());
    }
    Ok(bytes)
}

fn process(options: &Options, root: &Path, path: &Path) -> Result<()> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("invalid request name")?;
    let bytes = read_capped(path, root)?;
    let request: Request = serde_json::from_slice(&bytes)?;
    request.validate(name)?;
    let id = &request.job_id;
    let status_path = root.join(format!("{id}.status.json"));
    if status_path.exists() {
        let current: Value = serde_json::from_slice(&read_capped(&status_path, root)?)?;
        if matches!(
            current.get("state").and_then(Value::as_str),
            Some("complete" | "failed")
        ) {
            return Ok(());
        }
    }
    status(root, id, "running", json!({"metadata":request.metadata}))?;
    let result = (|| -> Result<Value> {
        let folder = root.join(format!("{id}.results"));
        // A previous or partially completed job is never overwritten.
        fs::create_dir(&folder)?;
        write_new(&folder.join("mesh.inp"), request.deck.as_bytes())?;
        write_new(&folder.join("request.json"), &bytes)?;
        let script_path = folder.join("analysis.json");
        write_new(
            &script_path,
            &serde_json::to_vec_pretty(&script(&request, &folder))?,
        )?;
        execute(
            &options.cli,
            &["run".as_ref(), script_path.as_os_str()],
            &folder.join("solver.log"),
        )?;
        // Snapshot the saved results, rather than solving for a second time.
        let snapshot = folder.join("snapshot.json");
        write_new(
            &snapshot,
            &serde_json::to_vec(
                &json!([{"command":"file.open","params":{"path":folder.join("analysis.fieldcraft")}}]),
            )?,
        )?;
        execute(
            &options.cli,
            &[
                "snapshot".as_ref(),
                snapshot.as_os_str(),
                "--out".as_ref(),
                folder.join("preview.png").as_os_str(),
            ],
            &folder.join("snapshot.log"),
        )?;
        let mut ui_opened = false;
        if let Some(ui) = &options.ui {
            let mut child = Command::new(ui)
                .arg(folder.join("analysis.fieldcraft"))
                .env("FIELDCRAFT_TELEMETRY", "0")
                .stdout(Stdio::null())
                .stderr(Stdio::from(
                    OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(folder.join("ui.log"))?,
                ))
                .spawn()?;
            std::thread::sleep(Duration::from_millis(400));
            if let Some(code) = child.try_wait()? {
                return Err(format!("FieldCraft UI exited ({code}); see ui.log").into());
            }
            ui_opened = true;
        }
        Ok(
            json!({"model":folder.join("analysis.fieldcraft"),"preview":folder.join("preview.png"),"reactions":folder.join("reactions.csv"),
            "vtu":folder.join("results.vtu"),"ui_launched":ui_opened,"metadata":request.metadata}),
        )
    })();
    match result {
        Ok(details) => {
            status(root, id, "complete", details)?;
            println!("Completed {id}");
            Ok(())
        }
        Err(error) => {
            status(root, id, "failed", json!({"error":error.to_string()}))?;
            Err(error)
        }
    }
}

struct Lock(PathBuf);
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn run() -> Result<()> {
    let Some(options) = options()? else {
        return Ok(());
    };
    let version = Command::new(&options.cli).arg("--version").output()?;
    if !version.status.success()
        || String::from_utf8(version.stdout)?.trim() != format!("fieldcraft-cli {FIELDCRAFT}")
    {
        return Err(format!("use the tested FieldCraft {FIELDCRAFT} release").into());
    }
    fs::create_dir_all(&options.exchange)?;
    let root = options.exchange.canonicalize()?;
    let lock = root.join(".fieldcraft-bridge.lock");
    write_new(&lock, std::process::id().to_string().as_bytes())?;
    let _lock = Lock(lock);
    println!("Watching {} with FieldCraft {FIELDCRAFT}", root.display());
    loop {
        let mut paths = fs::read_dir(&root)?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        paths.sort();
        let mut failed = false;
        for path in paths {
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".request.json"))
                && let Err(error) = process(&options, &root, &path)
            {
                eprintln!("{}: {error}", path.display());
                failed = true;
            }
        }
        if options.once {
            return if failed {
                Err("one or more analyses failed".into())
            } else {
                Ok(())
            };
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("FieldCraft bridge: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_paths_commands_unknown_versions_and_invalid_forces() -> Result<()> {
        let mut r = Request {
            protocol: 1,
            job_id: "bar".into(),
            deck: "*NODE\n1,0,0,0\n".into(),
            force_n: [0.0, 0.0, -100.0],
            metadata: json!({}),
        };
        assert!(r.validate("bar.request.json").is_ok());
        assert!(r.validate("other.request.json").is_err());
        r.job_id = "../bar".into();
        assert!(r.validate("../bar.request.json").is_err());
        r.job_id = "bar".into();
        r.protocol = 2;
        assert!(r.validate("bar.request.json").is_err());
        r.protocol = 1;
        r.deck = "*INCLUDE,INPUT=/etc/passwd".into();
        assert!(r.validate("bar.request.json").is_err());
        r.deck = "*NODE\n1,0,0,0".into();
        r.force_n[0] = f64::NAN;
        assert!(r.validate("bar.request.json").is_err());
        let bad = json!({"protocol":1,"job_id":"bar","deck":"x","force_n":[0,0,-1],"metadata":{},"command":"oops"});
        assert!(serde_json::from_value::<Request>(bad).is_err());
        Ok(())
    }
}
