//! Only SolidCraft's existing authenticated local control API; never edits preferences files.
use crate::Result;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;
pub fn call(command: &str, params: Value) -> Result<Value> {
    let folder = crate::platform::control_dir()?;
    let port = std::fs::read_to_string(folder.join("current.port"))
        .map_err(|_| {
            "Open SolidCraft, then click Install. No terminal setup is required.".to_string()
        })?
        .trim()
        .parse::<u16>()
        .map_err(|_| "SolidCraft discovery file is invalid")?;
    if port == 0 {
        return Err("SolidCraft control port is invalid".into());
    }
    let token = std::fs::read_to_string(folder.join(format!("{port}.token")))
        .map_err(|_| "Cannot read SolidCraft's local control token")?;
    if token.len() > 4096 || token.trim().len() < 16 {
        return Err("SolidCraft control token is invalid".into());
    }
    let mut stream = TcpStream::connect_timeout(
        &SocketAddr::from(([127, 0, 0, 1], port)),
        Duration::from_secs(1),
    )
    .map_err(|_| {
        "SolidCraft is not responding. Open the installed app and try again.".to_string()
    })?;
    stream
        .set_read_timeout(Some(Duration::from_secs(25)))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| e.to_string())?;
    let request = json!({"id":1,"method":"engine.execute","params":{"command":command,"params":params},"token":token.trim()});
    writeln!(stream, "{request}").map_err(|e| e.to_string())?;
    let mut line = String::new();
    BufReader::new(stream)
        .take(2 * 1024 * 1024)
        .read_line(&mut line)
        .map_err(|e| e.to_string())?;
    let answer: Value =
        serde_json::from_str(&line).map_err(|e| format!("Invalid SolidCraft response: {e}"))?;
    if answer.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(answer
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("SolidCraft refused the setup request")
            .to_string());
    }
    Ok(answer.get("result").cloned().unwrap_or(Value::Null))
}
