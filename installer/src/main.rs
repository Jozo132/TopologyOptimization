//! User-local graphical companion installer and managed compute supervisor.
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]
mod control;
mod platform;
use eframe::egui;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
type Result<T> = std::result::Result<T, String>;
mod payload {
    include!(concat!(env!("OUT_DIR"), "/payload.rs"));
}
fn atomic(path: &Path, data: &[u8]) -> Result<()> {
    let parent = path.parent().ok_or("Missing parent folder")?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut file = std::fs::File::create(&temporary).map_err(|e| e.to_string())?;
    file.write_all(data).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    // std::fs::rename replaces regular files on all supported desktop OSes.
    // Keep the target intact until the fully flushed sibling is ready.
    std::fs::rename(temporary, path).map_err(|e| e.to_string())?;
    Ok(())
}
fn read_json(path: &Path) -> Result<Value> {
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    Read::by_ref(&mut file)
        .take(2 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 2 * 1024 * 1024 {
        return Err("Configuration is too large".into());
    }
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}
fn stage(base: &Path, worker: &[u8], plugin: &[u8]) -> Result<PathBuf> {
    if worker.is_empty() || plugin.is_empty() {
        return Err(
            "This developer build has no installation payload; use the packaged installer".into(),
        );
    }
    let mut archive =
        zip::ZipArchive::new(std::io::Cursor::new(plugin)).map_err(|e| e.to_string())?;
    let manifest: Value = serde_json::from_reader(
        archive
            .by_name("topology-optimization/plugin.json")
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let version = manifest
        .get("version")
        .and_then(Value::as_str)
        .filter(|v| {
            v.len() < 48
                && v.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b".-+".contains(&c))
        })
        .ok_or("Invalid plugin version")?;
    let hash = worker
        .iter()
        .chain(plugin)
        .fold(14695981039346656037u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(1099511628211)
        });
    let release = base.join("releases").join(format!("{version}-{hash:016x}"));
    std::fs::create_dir_all(base.join("jobs")).map_err(|e| e.to_string())?;
    atomic(&release.join(platform::worker_name()), worker)?;
    platform::executable(&release.join(platform::worker_name()))?;
    atomic(&release.join("topology-optimization.zip"), plugin)?;
    let this = std::fs::read(std::env::current_exe().map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let setup = release.join(platform::setup_name());
    if !setup.exists() {
        atomic(&setup, &this)?;
        platform::executable(&setup)?;
    }
    Ok(release)
}
fn running(base: &Path) -> bool {
    let path = base.join("supervisor.lock");
    let Ok(file) = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
    else {
        return false;
    };
    file.try_lock().is_err()
}
fn stop(base: &Path) -> Result<()> {
    atomic(&base.join("stop"), b"stop\n")?;
    let started = Instant::now();
    while running(base) {
        if started.elapsed() > Duration::from_secs(8) {
            return Err("Compute engine has not stopped yet".into());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Ok(())
}
fn install(login: bool, auto_import: bool, device: &str, os_integration: bool) -> Result<Value> {
    let base = platform::data_dir()?;
    platform::private_dir(&base)?;
    let _install_lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(base.join("install.lock"))
        .map_err(|e| e.to_string())?;
    _install_lock
        .try_lock()
        .map_err(|_| "Another Topology Setup installation is already running")?;
    // Inspect the running host before changing the service or registering startup.
    let _ = control::call("plugin.list", json!({}))?;
    if running(&base) {
        for entry in std::fs::read_dir(base.join("jobs")).map_err(|e| e.to_string())? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.to_string_lossy().ends_with(".status.json")
                && read_json(&path)
                    .ok()
                    .and_then(|s| s.get("state").and_then(Value::as_str).map(str::to_string))
                    .as_deref()
                    == Some("running")
            {
                return Err(
                    "A compute job is running. Finish or cancel it before updating the engine."
                        .into(),
                );
            }
        }
        stop(&base)?;
    }
    let release = stage(&base, payload::WORKER, payload::PLUGIN)?;
    let result = control::call(
        "plugin.install",
        json!({"path":release.join("topology-optimization.zip"),"replace":true,"approve":{"fuel":500000000000u64,"folders":[{"name":"compute","path":base.join("jobs"),"read":true,"write":true}]}}),
    )?;
    atomic(
        &base.join("current.json"),
        &serde_json::to_vec(
            &json!({"release":release,"device":device,"auto_import":auto_import,"login":login}),
        )
        .map_err(|e| e.to_string())?,
    )?;
    let setup = release.join(platform::setup_name());
    if os_integration {
        platform::launcher(&setup)?;
        platform::startup(&setup, login)?;
    }
    if base.join("stop").exists() {
        std::fs::remove_file(base.join("stop")).map_err(|e| e.to_string())?;
    }
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(base.join("service.log"))
        .map_err(|e| e.to_string())?;
    let mut command = Command::new(&setup);
    command
        .arg("--background")
        .stdin(Stdio::null())
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log);
    platform::background(&mut command);
    command.spawn().map_err(|e| e.to_string())?;
    let started = Instant::now();
    while !running(&base)
        || read_json(&base.join("jobs/engine.json"))
            .ok()
            .and_then(|v| v.get("state").and_then(Value::as_str).map(str::to_string))
            .as_deref()
            != Some("ready")
    {
        if started.elapsed() > Duration::from_secs(5) {
            return Err("Plugin installed, but engine startup failed. See service.log in the managed data folder.".into());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Ok(
        json!({"state":"installed","folder":base,"plugin":result,"device":device,"start_at_login":login}),
    )
}
fn import_completed(base: &Path, release: &Path) -> Result<()> {
    let entries = std::fs::read_dir(base.join("jobs")).map_err(|e| e.to_string())?;
    for entry in entries.take(4096) {
        let path = entry.map_err(|e| e.to_string())?.path();
        let Some(name) = path.file_name().and_then(|v| v.to_str()) else {
            continue;
        };
        let Some(id) = name.strip_suffix(".status.json") else {
            continue;
        };
        if id.is_empty()
            || id.len() > 48
            || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            continue;
        }
        let imported = base.join("jobs").join(format!("{id}.imported"));
        if imported.exists() {
            continue;
        }
        let state = read_json(&path)?;
        if state.get("state").and_then(Value::as_str) != Some("complete") {
            continue;
        }
        // Import only the latest pending job in the currently open document. Native import checks source/setup fingerprints again.
        let store = control::call("storage.get", json!({"plugin":"topology-optimization"}))?;
        if store
            .pointer(&format!("/document/native_jobs/{id}/visualize"))
            .and_then(Value::as_bool)
            == Some(false)
        {
            continue;
        }
        if store
            .pointer("/document/native_last")
            .and_then(Value::as_str)
            != Some(id)
        {
            continue;
        }
        let package = release.join("topology-optimization");
        if !package.join("plugin.json").exists() {
            continue;
        }
        let check = control::call("plugin.inspect", json!({"path":package}))?;
        control::call(
            "plugin.run",
            json!({"path":package,"approval":check.get("approval"),"entry":"native-import","params":{"job_id":id}}),
        )?;
        atomic(&imported, b"imported\n")?;
    }
    Ok(())
}
fn unpack_for_import(release: &Path) -> Result<()> {
    let path = release.join("topology-optimization.zip");
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(data)).map_err(|e| e.to_string())?;
    if zip.len() > 512 {
        return Err("Plugin archive has too many files".into());
    }
    for i in 0..zip.len() {
        let mut file = zip.by_index(i).map_err(|e| e.to_string())?;
        let enclosed = file
            .enclosed_name()
            .ok_or("Plugin contains an invalid archive path")?;
        let name = enclosed
            .strip_prefix("topology-optimization")
            .map_err(|_| "Plugin has an invalid root folder")?;
        if file.is_dir() {
            continue;
        }
        if file.size() > 16 * 1024 * 1024 {
            return Err("Plugin file is too large".into());
        }
        let mut data = Vec::new();
        file.read_to_end(&mut data).map_err(|e| e.to_string())?;
        atomic(&release.join("topology-optimization").join(name), &data)?;
    }
    Ok(())
}
fn interrupted_jobs(base: &Path, state: &str, reason: &str) -> Result<()> {
    for entry in std::fs::read_dir(base.join("jobs"))
        .map_err(|e| e.to_string())?
        .take(4096)
    {
        let path = entry.map_err(|e| e.to_string())?.path();
        let Some(id) = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix(".running.json"))
        else {
            continue;
        };
        if id.is_empty()
            || id.len() > 48
            || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            continue;
        }
        let status = base.join("jobs").join(format!("{id}.status.json"));
        let mut value = read_json(&status).unwrap_or_else(|_| json!({"protocol":1,"job_id":id}));
        if !value.is_object() {
            continue;
        }
        if matches!(
            value.get("state").and_then(Value::as_str),
            Some("complete" | "failed" | "cancelled" | "timed_out")
        ) {
            continue;
        }
        value["state"] = json!(state);
        value["error"] = json!(reason);
        atomic(
            &status,
            &serde_json::to_vec(&value).map_err(|e| e.to_string())?,
        )?;
    }
    Ok(())
}
fn supervisor() -> Result<()> {
    let base = platform::data_dir()?;
    platform::private_dir(&base)?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(base.join("supervisor.lock"))
        .map_err(|e| e.to_string())?;
    if lock.try_lock().is_err() {
        return Ok(());
    }
    let config = read_json(&base.join("current.json"))?;
    let release = PathBuf::from(
        config
            .get("release")
            .and_then(Value::as_str)
            .ok_or("Missing installed engine")?,
    );
    let release = release.canonicalize().map_err(|e| e.to_string())?;
    let releases = base
        .join("releases")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !release.starts_with(&releases) {
        return Err("Invalid managed engine path".into());
    }
    unpack_for_import(&release)?;
    let device = config
        .get("device")
        .and_then(Value::as_str)
        .filter(|d| matches!(*d, "auto" | "cpu" | "gpu"))
        .ok_or("Invalid compute device")?;
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(base.join("engine.log"))
        .map_err(|e| e.to_string())?;
    let mut failures = 0;
    let mut child = None;
    let mut next_import = Instant::now();
    let mut next_heartbeat = Instant::now();
    loop {
        if base.join("stop").exists() {
            let _ = std::fs::remove_file(base.join("jobs/engine.json"));
            if let Some(mut process) = child.take() {
                let _: std::io::Result<()> = std::process::Child::kill(&mut process);
                let _ = process.wait();
            }
            interrupted_jobs(
                &base,
                "cancelled",
                "Compute engine stopped; run the analysis or optimization again to start a new job",
            )?;
            return Ok(());
        }
        if child.is_none() {
            let mut command = Command::new(release.join(platform::worker_name()));
            command
                .arg("--watch")
                .arg(base.join("jobs"))
                .args(["--device", device])
                .stdin(Stdio::null())
                .stdout(log.try_clone().map_err(|e| e.to_string())?)
                .stderr(log.try_clone().map_err(|e| e.to_string())?);
            platform::background(&mut command);
            child = Some(command.spawn().map_err(|e| e.to_string())?);
        }
        if let Some(process) = child.as_mut()
            && let Some(status) = process.try_wait().map_err(|e| e.to_string())?
        {
            failures += 1;
            interrupted_jobs(
                &base,
                "failed",
                "Compute engine exited; the last checkpoint and input were preserved",
            )?;
            child = None;
            if failures >= 5 {
                return Err(format!(
                    "Compute engine repeatedly stopped ({status}); see engine.log"
                ));
            }
        }
        if Instant::now() >= next_heartbeat {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|e| e.to_string())?
                .as_secs();
            atomic(&base.join("jobs/engine.json"),&serde_json::to_vec(&json!({"state":"ready","updated_unix_seconds":now,"device":device,"supervisor_pid":std::process::id(),"worker_pid":child.as_ref().map(std::process::Child::id)})).map_err(|e|e.to_string())?)?;
            next_heartbeat = Instant::now() + Duration::from_secs(2);
        }
        if config.get("auto_import").and_then(Value::as_bool) == Some(true)
            && Instant::now() >= next_import
        {
            let _ = import_completed(&base, &release);
            next_import = Instant::now() + Duration::from_secs(2);
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}
struct Setup {
    login: bool,
    auto_import: bool,
    device: String,
    message: String,
    busy: bool,
    rx: Option<std::sync::mpsc::Receiver<Result<Value>>>,
}
impl Default for Setup {
    fn default() -> Self {
        Self {
            login: true,
            auto_import: true,
            device: "auto".into(),
            message: String::new(),
            busy: false,
            rx: None,
        }
    }
}
impl Setup {
    fn task(&mut self, work: impl FnOnce() -> Result<Value> + Send + 'static) {
        let (tx, rx) = std::sync::mpsc::channel();
        self.busy = true;
        self.rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(work());
        });
    }
    fn show(&mut self, ui: &mut egui::Ui) {
        if let Some(rx) = &self.rx
            && let Ok(result) = rx.try_recv()
        {
            self.busy = false;
            self.message=match result{Ok(value)=>value.get("message").and_then(Value::as_str).unwrap_or("Installed. The engine is running. In SolidCraft leave Compute backend on Automatic and run an analysis or optimization.").to_string(),Err(e)=>e};
            self.rx = None;
        }
        ui.spacing_mut().item_spacing = egui::vec2(8., 10.);
        ui.spacing_mut().interact_size.y = 28.;
        ui.heading(egui::RichText::new("Topology Optimization").size(24.));
        ui.label("Managed compute for SolidCraft 0.50.0+");
        ui.add_space(16.);
        ui.label("Open SolidCraft, then install. Setup chooses the data folder, installs the plugin and starts the compute engine.");
        ui.add_space(10.);
        egui::ComboBox::from_label("Compute device")
            .selected_text(match self.device.as_str() {
                "gpu" => "GPU required",
                "cpu" => "CPU",
                _ => "Automatic: GPU with CPU fallback",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut self.device,
                    "auto".into(),
                    "Automatic: GPU with CPU fallback",
                );
                ui.selectable_value(&mut self.device, "gpu".into(), "GPU required");
                ui.selectable_value(&mut self.device, "cpu".into(), "CPU");
            });
        ui.checkbox(
            &mut self.login,
            "Start the engine automatically when I sign in",
        );
        ui.checkbox(
            &mut self.auto_import,
            "Import completed results automatically into the matching open design",
        );
        ui.add_space(10.);
        ui.label("Install approves this plugin's access to its managed compute folder and its requested execution allowance. All computation stays on this computer.");
        ui.add_space(12.);
        if ui
            .add_enabled(!self.busy, egui::Button::new("Install / Update"))
            .clicked()
        {
            let login = self.login;
            let auto = self.auto_import;
            let device = self.device.clone();
            self.task(move || install(login, auto, &device, true));
        }
        if self.busy {
            ui.spinner();
            ui.label("Installing and starting the engine…");
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
        if !self.message.is_empty() {
            ui.add_space(10.);
            ui.label(&self.message);
        }
        ui.add_space(16.);
        ui.collapsing("Engine status and location", |ui| {
            if let Ok(base) = platform::data_dir() {
                ui.label(base.to_string_lossy());
                ui.label(if running(&base) {
                    "Engine: running"
                } else {
                    "Engine: stopped"
                });
                if ui
                    .add_enabled(!self.busy, egui::Button::new("Stop engine"))
                    .on_hover_text("Interrupts running compute jobs")
                    .clicked()
                {
                    let base = base.clone();
                    self.task(move || stop(&base).map(|_| json!({"message":"Engine stopped"})));
                }
                if ui
                    .add_enabled(!self.busy, egui::Button::new("Disable login startup"))
                    .clicked()
                {
                    let base = base.clone();
                    self.task(move || {
                        platform::startup(&base.join(platform::setup_name()), false)
                            .map(|_| json!({"message":"Login startup disabled"}))
                    });
                }
            }
        });
    }
}
impl eframe::App for Setup {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Frame::central_panel(ui.style())
            .inner_margin(24)
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                self.show(ui);
            });
    }
}
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let result = if args.first().map(String::as_str) == Some("--background") {
        supervisor()
    } else if args.first().map(String::as_str) == Some("--install") {
        let device = args
            .iter()
            .position(|a| a == "--device")
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
            .unwrap_or("auto");
        if !matches!(device, "auto" | "cpu" | "gpu") {
            Err("Invalid compute device".into())
        } else {
            install(
                !args.iter().any(|a| a == "--no-login"),
                !args.iter().any(|a| a == "--no-auto-import"),
                device,
                !args.iter().any(|a| a == "--isolated-test"),
            )
            .map(|v| println!("{v}"))
        }
    } else if args.first().map(String::as_str) == Some("--stop") {
        platform::data_dir().and_then(|base| stop(&base))
    } else if args.first().map(String::as_str) == Some("--version") {
        println!("Topology Setup {}", env!("CARGO_PKG_VERSION"));
        Ok(())
    } else if args.first().map(String::as_str) == Some("--stage-only") {
        // Packaging tests stage only in an explicit temporary directory, never install or register startup.
        args.get(1)
            .ok_or_else(|| "Missing staging directory".to_string())
            .and_then(|p| stage(Path::new(p), payload::WORKER, payload::PLUGIN))
            .map(|path| println!("{}", path.display()))
    } else {
        eframe::run_native(
            "Topology Setup",
            eframe::NativeOptions {
                viewport: egui::ViewportBuilder::default().with_inner_size([620., 510.]),
                ..Default::default()
            },
            Box::new(|_| Ok(Box::<Setup>::default())),
        )
        .map_err(|e| e.to_string())
    };
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    #[test]
    fn configuration_replacement_and_install_lock_are_portable() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let folder =
            std::env::temp_dir().join(format!("topology-setup-{}-{stamp}", std::process::id()));
        let path = folder.join("current.json");
        atomic(&path, b"old").unwrap();
        atomic(&path, b"new").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        assert!(!path.with_extension("previous").exists());
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(folder.join("lock"))
            .unwrap();
        let other = std::fs::OpenOptions::new()
            .write(true)
            .open(folder.join("lock"))
            .unwrap();
        lock.try_lock().unwrap();
        assert!(other.try_lock().is_err());
        drop(lock);
        other.try_lock().unwrap();
        drop(other);
        std::fs::remove_dir_all(folder).unwrap();
    }
}
