//! User-local installation and login startup; no administrator access or shell interpolation.
use crate::Result;
use std::path::{Path, PathBuf};
use std::process::Command;
fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}
pub fn data_dir() -> Result<PathBuf> {
    if cfg!(windows) {
        Ok(env_path("LOCALAPPDATA")
            .ok_or("Windows user data folder is unavailable")?
            .join("TopologyOptimization"))
    } else if cfg!(target_os = "macos") {
        Ok(env_path("HOME")
            .ok_or("Home folder is unavailable")?
            .join("Library/Application Support/TopologyOptimization"))
    } else {
        Ok(env_path("XDG_DATA_HOME")
            .or_else(|| env_path("HOME").map(|h| h.join(".local/share")))
            .ok_or("User data folder is unavailable")?
            .join("topology-optimization"))
    }
}
pub fn control_dir() -> Result<PathBuf> {
    if let Some(p) = env_path("SOLIDCRAFT_CONTROL_DIR") {
        return Ok(p);
    }
    let base = if cfg!(windows) {
        env_path("LOCALAPPDATA").map(|p| p.join("SolidCraft"))
    } else if cfg!(target_os = "macos") {
        env_path("HOME").map(|h| h.join("Library/Application Support/SolidCraft"))
    } else {
        env_path("XDG_DATA_HOME")
            .or_else(|| env_path("HOME").map(|h| h.join(".local/share")))
            .map(|p| p.join("solidcraft"))
    };
    Ok(base
        .ok_or("SolidCraft data folder is unavailable")?
        .join("control"))
}
pub fn worker_name() -> &'static str {
    if cfg!(windows) {
        "topology-worker.exe"
    } else {
        "topology-worker"
    }
}
pub fn setup_name() -> &'static str {
    if cfg!(windows) {
        "Topology Setup.exe"
    } else {
        "topology-setup"
    }
}
pub fn executable(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}
pub fn background(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    #[cfg(not(windows))]
    {
        let _ = command;
    }
}
fn quote_exec(path: &Path) -> Result<String> {
    let text = path.to_str().ok_or("Application path is not valid text")?;
    if text.contains(['\n', '\r', '\0']) {
        return Err("Application path contains a control character".into());
    }
    // Desktop Entry Exec supports double quoting; literal percent must be doubled.
    Ok(format!(
        "\"{}\"",
        text.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('`', "\\`")
            .replace('$', "\\$")
            .replace('%', "%%")
    ))
}
pub fn startup(exe: &Path, enable: bool) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let base = env_path("XDG_CONFIG_HOME")
            .or_else(|| env_path("HOME").map(|h| h.join(".config")))
            .ok_or("User configuration folder is unavailable")?;
        let file = base.join("autostart/topology-compute.desktop");
        if enable {
            let content = format!(
                "[Desktop Entry]\nType=Application\nName=Topology Compute\nComment=Managed GPU/CPU topology solver\nExec={} --background\nTerminal=false\nX-GNOME-Autostart-enabled=true\n",
                quote_exec(exe)?
            );
            crate::atomic(&file, content.as_bytes())?;
        } else if file.exists() {
            std::fs::remove_file(file).map_err(|e| e.to_string())?;
        }
    }
    #[cfg(target_os = "macos")]
    {
        let home = env_path("HOME").ok_or("Home folder is unavailable")?;
        let file = home.join("Library/LaunchAgents/org.topologyoptimization.compute.plist");
        let uid = Command::new("/usr/bin/id")
            .arg("-u")
            .output()
            .map_err(|e| e.to_string())?;
        let uid = String::from_utf8(uid.stdout).map_err(|e| e.to_string())?;
        let target = format!("gui/{}", uid.trim());
        if enable {
            let text = exe
                .to_str()
                .ok_or("Application path is not valid text")?
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('"', "&quot;");
            crate::atomic(&file,format!("<?xml version=\"1.0\"?><!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\"><plist version=\"1.0\"><dict><key>Label</key><string>org.topologyoptimization.compute</string><key>ProgramArguments</key><array><string>{text}</string><string>--background</string></array><key>RunAtLoad</key><true/><key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict></dict></plist>").as_bytes())?;
            let _ = Command::new("/bin/launchctl")
                .args([
                    "bootout",
                    &format!("{target}/org.topologyoptimization.compute"),
                ])
                .output();
            let output = Command::new("/bin/launchctl")
                .args(["bootstrap", &target])
                .arg(&file)
                .output()
                .map_err(|e| e.to_string())?;
            if !output.status.success() {
                return Err(format!(
                    "Could not enable login startup: {}",
                    String::from_utf8_lossy(&output.stderr)
                ));
            }
        } else {
            let _ = Command::new("/bin/launchctl")
                .args([
                    "bootout",
                    &format!("{target}/org.topologyoptimization.compute"),
                ])
                .output();
            if file.exists() {
                std::fs::remove_file(file).map_err(|e| e.to_string())?;
            }
        }
    }
    #[cfg(windows)]
    {
        let value = format!(
            "\"{}\" --background",
            exe.to_str().ok_or("Application path is not valid text")?
        );
        let mut cmd = Command::new("reg.exe");
        if enable {
            cmd.args([
                "add",
                r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run",
                "/v",
                "TopologyCompute",
                "/t",
                "REG_SZ",
                "/d",
                &value,
                "/f",
            ]);
        } else {
            cmd.args([
                "delete",
                r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run",
                "/v",
                "TopologyCompute",
                "/f",
            ]);
        }
        background(&mut cmd);
        let out = cmd.output().map_err(|e| e.to_string())?;
        if enable && !out.status.success() {
            return Err(format!(
                "Could not enable login startup: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
    }
    Ok(())
}

/// Create a launcher in the user's application menu so the setup UI remains discoverable.
pub fn launcher(exe: &Path) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let base = env_path("XDG_DATA_HOME")
            .or_else(|| env_path("HOME").map(|h| h.join(".local/share")))
            .ok_or("User application folder is unavailable")?;
        let text = format!(
            "[Desktop Entry]\nType=Application\nName=Topology Setup\nComment=Manage the SolidCraft topology compute engine\nExec={}\nTerminal=false\nCategories=Graphics;Engineering;\n",
            quote_exec(exe)?
        );
        crate::atomic(
            &base.join("applications/org.topologyoptimization.setup.desktop"),
            text.as_bytes(),
        )?;
    }
    #[cfg(windows)]
    {
        let base = env_path("APPDATA").ok_or("Windows application menu is unavailable")?;
        let menu = base.join("Microsoft/Windows/Start Menu/Programs");
        std::fs::create_dir_all(&menu).map_err(|e| e.to_string())?;
        // Values travel through environment variables, never PowerShell source text.
        let mut command = Command::new("powershell.exe");
        command.args(["-NoProfile","-NonInteractive","-Command", "$w=New-Object -ComObject WScript.Shell; $s=$w.CreateShortcut($env:TOPOLOGY_MENU_LINK); $s.TargetPath=$env:TOPOLOGY_MENU_TARGET; $s.Save()"])
            .env("TOPOLOGY_MENU_LINK",menu.join("Topology Setup.lnk")).env("TOPOLOGY_MENU_TARGET",exe);
        background(&mut command);
        let result = command.output().map_err(|e| e.to_string())?;
        if !result.status.success() {
            return Err(format!(
                "Could not create application shortcut: {}",
                String::from_utf8_lossy(&result.stderr)
            ));
        }
    }
    #[cfg(target_os = "macos")]
    {
        let base = env_path("HOME")
            .ok_or("Home folder is unavailable")?
            .join("Applications/Topology Setup.app/Contents");
        let target = base.join("MacOS/topology-setup");
        crate::atomic(&target, &std::fs::read(exe).map_err(|e| e.to_string())?)?;
        executable(&target)?;
        let plist = format!(
            "<?xml version=\"1.0\"?><plist version=\"1.0\"><dict><key>CFBundleName</key><string>Topology Setup</string><key>CFBundleIdentifier</key><string>org.topologyoptimization.setup</string><key>CFBundleExecutable</key><string>topology-setup</string><key>CFBundlePackageType</key><string>APPL</string><key>CFBundleVersion</key><string>{}</string></dict></plist>",
            env!("CARGO_PKG_VERSION")
        );
        crate::atomic(&base.join("Info.plist"), plist.as_bytes())?;
        let output = Command::new("/usr/bin/codesign")
            .args(["--force", "--sign", "-"])
            .arg(base.parent().ok_or("Missing app bundle")?)
            .output()
            .map_err(|e| e.to_string())?;
        if !output.status.success() {
            return Err(format!(
                "Could not sign application shortcut: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
    }
    Ok(())
}
pub fn private_dir(path: &Path) -> Result<()> {
    std::fs::create_dir_all(path).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}
#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    #[test]
    fn desktop_exec_escapes_hostile_paths() {
        assert_eq!(
            quote_exec(Path::new("/tmp/A $B% `C`/run")).unwrap(),
            "\"/tmp/A \\$B%% \\`C\\`/run\""
        );
        assert!(quote_exec(Path::new("/tmp/x\ny")).is_err());
    }
}
