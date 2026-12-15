use std::path::Path;

/// Spike-only log sink: writes JSON log files the frontend flushes during
/// gate runs. File name is reduced to its basename; dir from
/// SPIKE_LOG_DIR or `./logs` relative to the process cwd.
#[tauri::command]
fn write_log(name: String, contents: String) -> Result<String, String> {
    let base = std::path::Path::new(&name)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .ok_or_else(|| "invalid log name".to_string())?;
    if base.is_empty() || base.contains("..") {
        return Err("invalid log name".to_string());
    }
    if contents.len() > 20_000_000 {
        return Err("log too large".to_string());
    }
    let dir = std::env::var("SPIKE_LOG_DIR").unwrap_or_else(|_| "logs".to_string());
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = Path::new(&dir).join(&base);
    std::fs::write(&path, contents).map_err(|e| e.to_string())?;
    Ok(path.to_string_lossy().into_owned())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![write_log])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
