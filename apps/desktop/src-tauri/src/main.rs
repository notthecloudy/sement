#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! sement desktop shell supervisor (ADR-0008). No engine logic here: this
//! process only spawns the Python stdio sidecar, forwards whitelisted
//! JSON-RPC requests to it, serves workspace files over the `workspace://`
//! custom protocol, and writes uploads confined to `<workspace>/uploads/`.
//!
//! Sidecar resolution order:
//!   1. `$SEMENT_DEV_SIDECAR=1` -> `<repo>/.venv/bin/python -m sement.sidecar`
//!      (cwd = repo root derived from CARGO_MANIFEST_DIR/../../..)
//!   2. bundled onedir RESOURCE dir: first existing
//!      `<resource_dir>/sidecar/sidecar` or `<resource_dir>/resources/sidecar/sidecar`
//!      (both layouts are probed; the .deb inspection decides the order)
//!
//! Workspace: `$SEMENT_WORKSPACE` or `~/sement-workspace` (created).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use tauri::{
    http::{header::CONTENT_TYPE, Response, StatusCode},
    AppHandle, Builder, Emitter, Manager, RunEvent, State,
};
use tauri_plugin_dialog::{DialogExt, FilePath};

/// Whitelist: the 24 WorkspaceTools methods + 2 installer methods
/// (mirrors sement.sidecar.METHODS).
const METHODS: [&str; 26] = [
    "capabilities",
    "inspect_project",
    "history",
    "import_image",
    "import_manual_masks",
    "analyse",
    "preview_recolour",
    "preview_warp",
    "preview_fill",
    "commit_preview",
    "discard_preview",
    "undo",
    "redo",
    "export_image",
    "current_info",
    "accept_proposal",
    "revalidate_region",
    "list_regions",
    "create_region",
    "apply_mask_op",
    "rename_region",
    "delete_region",
    "duplicate_region",
    "set_region_visible",
    "install_provider",
    "install_status",
];

const RPC_TIMEOUT: Duration = Duration::from_secs(120);
/// Downloads can take minutes; only install_provider gets the long timeout.
const INSTALL_TIMEOUT: Duration = Duration::from_secs(1800);

fn rpc_timeout(method: &str) -> Duration {
    if method == "install_provider" {
        INSTALL_TIMEOUT
    } else {
        RPC_TIMEOUT
    }
}
const MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024;

#[derive(Clone)]
struct SpawnSpec {
    program: PathBuf,
    args: Vec<String>,
    cwd: Option<PathBuf>,
}

struct Inner {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    workspace: PathBuf,
    next_id: u64,
}

type PendingMap = HashMap<u64, mpsc::Sender<Result<Value, String>>>;

struct Shared {
    inner: Mutex<Inner>,
    pending: Arc<Mutex<PendingMap>>,
    spec: Mutex<Option<SpawnSpec>>,
}

#[derive(Clone)]
struct SidecarState {
    shared: Arc<Shared>,
}

impl SidecarState {
    fn new(workspace: PathBuf) -> Self {
        Self {
            shared: Arc::new(Shared {
                inner: Mutex::new(Inner {
                    child: None,
                    stdin: None,
                    workspace,
                    next_id: 1,
                }),
                pending: Arc::new(Mutex::new(HashMap::new())),
                spec: Mutex::new(None),
            }),
        }
    }
}

fn default_workspace() -> PathBuf {
    if let Ok(ws) = std::env::var("SEMENT_WORKSPACE") {
        if !ws.trim().is_empty() {
            return PathBuf::from(ws).expanduser();
        }
    }
    PathBuf::from("sement-workspace").expanduser()
}

trait ExpandUser {
    fn expanduser(self) -> PathBuf;
}
impl ExpandUser for PathBuf {
    fn expanduser(self) -> PathBuf {
        let s = self.to_string_lossy();
        if let Some(rest) = s.strip_prefix("~/") {
            if let Some(home) = std::env::var_os("HOME") {
                return PathBuf::from(home).join(rest);
            }
        }
        self
    }
}

fn resolve_spec(app: &AppHandle) -> Option<(SpawnSpec, String)> {
    // 1) Dev fallback: SEMENT_DEV_SIDECAR=1
    if std::env::var("SEMENT_DEV_SIDECAR").is_ok_and(|v| v == "1") {
        let root: PathBuf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("..");
        let root = root.canonicalize().unwrap_or(root);
        let py = root.join(".venv/bin/python");
        let program = if py.is_file() {
            py
        } else {
            PathBuf::from("python3")
        };
        return Some((
            SpawnSpec {
                program,
                args: vec!["-m".into(), "sement.sidecar".into()],
                cwd: Some(root),
            },
            "dev (SEMENT_DEV_SIDECAR=1)".into(),
        ));
    }
    // 2) Bundled onedir resource. Probe both possible bundle layouts.
    if let Ok(resource_dir) = app.path().resource_dir() {
        for cand in [
            resource_dir.join("sidecar").join("sidecar"),
            resource_dir
                .join("resources")
                .join("sidecar")
                .join("sidecar"),
            resource_dir.join("sidecar").join("sidecar.exe"),
        ] {
            if cand.is_file() {
                return Some((
                    SpawnSpec {
                        program: cand,
                        args: vec![],
                        cwd: None,
                    },
                    "bundled resource (onedir)".into(),
                ));
            }
        }
    }
    None
}

fn envelope_error(resp: &Value) -> String {
    let err = resp.get("error").cloned().unwrap_or(Value::Null);
    let code = err
        .get("error_code")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            err.get("code").map(|c| match c {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
        })
        .unwrap_or_else(|| "E_ERROR".into());
    let msg = err
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("sidecar error");
    format!("{code}: {msg}")
}

fn spawn_locked(shared: &Shared, spec: &SpawnSpec, workspace: &Path) -> Result<(), String> {
    std::fs::create_dir_all(workspace)
        .map_err(|e| format!("E_INVALID_PATH: cannot create workspace: {e}"))?;
    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args)
        .arg("--workspace")
        .arg(workspace)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    if let Some(cwd) = &spec.cwd {
        cmd.current_dir(cwd);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("E_SIDECAR_SPAWN: failed to spawn {:?}: {e}", spec.program))?;
    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let pending = Arc::clone(&shared.pending);
    if let Some(stdout) = stdout {
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                let Ok(resp) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                let Some(id) = resp.get("id").and_then(Value::as_u64) else {
                    continue;
                };
                let sender = pending.lock().unwrap().remove(&id);
                if let Some(sender) = sender {
                    let out = if resp.get("error").is_some() {
                        Err(envelope_error(&resp))
                    } else {
                        Ok(resp.get("result").cloned().unwrap_or(Value::Null))
                    };
                    let _ = sender.send(out);
                }
            }
            // EOF: drop remaining senders so waiters wake with Disconnected.
            pending.lock().unwrap().clear();
        });
    }
    let mut inner = shared.inner.lock().unwrap();
    inner.child = Some(child);
    inner.stdin = stdin;
    inner.workspace = workspace.to_path_buf();
    Ok(())
}

fn kill_locked(shared: &Shared) {
    let (stdin, mut child) = {
        let mut inner = shared.inner.lock().unwrap();
        (inner.stdin.take(), inner.child.take())
    };
    drop(stdin); // EOF -> sidecar exits 0
    if let Some(child) = child.as_mut() {
        let _ = child.kill();
    }
    if let Some(mut child) = child {
        let _ = child.wait();
    }
    shared.pending.lock().unwrap().clear();
}

fn start_sidecar(shared: &Arc<Shared>, workspace: &Path) -> Result<Value, String> {
    let spec = shared
        .spec
        .lock()
        .unwrap()
        .clone()
        .ok_or_else(|| "E_SIDECAR_SPAWN: no sidecar binary resolved (resource missing and SEMENT_DEV_SIDECAR not set)".to_string())?;
    kill_locked(shared);
    spawn_locked(shared, &spec, workspace)?;
    eprintln!("sidecar spawned for workspace={}", workspace.display());
    request(shared, "__handshake__", json!({}))
}

fn request(shared: &Arc<Shared>, method: &str, params: Value) -> Result<Value, String> {
    // Lock order is never nested: inner and pending are taken separately.
    let id = {
        let mut inner = shared.inner.lock().unwrap();
        if inner.child.is_none() {
            return Err("E_SIDECAR_SPAWN: sidecar not running".into());
        }
        let id = inner.next_id;
        inner.next_id += 1;
        id
    };
    let (tx, rx) = mpsc::channel();
    shared.pending.lock().unwrap().insert(id, tx);
    let line = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    })
    .to_string();
    let write_result: Result<(), String> = {
        let mut inner = shared.inner.lock().unwrap();
        match inner.stdin.as_mut() {
            Some(stdin) => stdin
                .write_all(line.as_bytes())
                .and_then(|_| stdin.write_all(b"\n"))
                .and_then(|_| stdin.flush())
                .map_err(|e| format!("E_SIDECAR_SPAWN: write to sidecar failed: {e}")),
            None => Err("E_SIDECAR_SPAWN: sidecar stdin closed".into()),
        }
    };
    if let Err(e) = write_result {
        shared.pending.lock().unwrap().remove(&id);
        return Err(e);
    }
    let timeout = rpc_timeout(method);
    match rx.recv_timeout(timeout) {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(e),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            shared.pending.lock().unwrap().remove(&id);
            Err(format!(
                "E_TIMEOUT: sidecar did not answer {method} within {}s",
                timeout.as_secs()
            ))
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            Err("E_SIDECAR_SPAWN: sidecar exited during request".into())
        }
    }
}

/* ------------------------------------------------------------------ commands */

#[tauri::command]
async fn engine_rpc(
    state: State<'_, SidecarState>,
    method: String,
    params: Option<Value>,
) -> Result<Value, String> {
    if !METHODS.contains(&method.as_str()) {
        return Err(format!("E_UNKNOWN_METHOD: unknown method: {method:?}"));
    }
    let shared = Arc::clone(&state.shared);
    let params = params.unwrap_or_else(|| json!({}));
    tauri::async_runtime::spawn_blocking(move || request(&shared, &method, params))
        .await
        .map_err(|e| format!("E_SIDECAR_SPAWN: {e}"))?
}

#[tauri::command]
async fn engine_handshake(state: State<'_, SidecarState>) -> Result<Value, String> {
    let shared = Arc::clone(&state.shared);
    tauri::async_runtime::spawn_blocking(move || request(&shared, "__handshake__", json!({})))
        .await
        .map_err(|e| format!("E_SIDECAR_SPAWN: {e}"))?
}

#[tauri::command]
async fn set_workspace(
    app: AppHandle,
    state: State<'_, SidecarState>,
    path: String,
) -> Result<Value, String> {
    set_workspace_inner(&app, &state, PathBuf::from(path)).await
}

async fn set_workspace_inner(
    _app: &AppHandle,
    state: &SidecarState,
    path: PathBuf,
) -> Result<Value, String> {
    let shared = Arc::clone(&state.shared);
    tauri::async_runtime::spawn_blocking(move || start_sidecar(&shared, &path))
        .await
        .map_err(|e| format!("E_SIDECAR_SPAWN: {e}"))?
}

#[tauri::command]
async fn pick_workspace(app: AppHandle, state: State<'_, SidecarState>) -> Result<Value, String> {
    let (tx, rx) = mpsc::channel::<Option<FilePath>>();
    app.dialog().file().pick_folder(move |p| {
        let _ = tx.send(p);
    });
    let picked = tauri::async_runtime::spawn_blocking(move || rx.recv())
        .await
        .map_err(|e| format!("E_DIALOG: {e}"))?
        .map_err(|_| "E_DIALOG: folder picker closed".to_string())?;
    let Some(FilePath::Path(path)) = picked else {
        return Err("E_CANCELLED: no workspace folder picked".into());
    };
    let handshake = set_workspace_inner(&app, &state, path).await?;
    let _ = app.emit("workspace-changed", handshake.clone());
    Ok(handshake)
}

#[tauri::command]
async fn write_workspace_file(
    state: State<'_, SidecarState>,
    rel: String,
    data_base64: String,
) -> Result<String, String> {
    let shared = Arc::clone(&state.shared);
    tauri::async_runtime::spawn_blocking(move || write_upload(&shared, &rel, &data_base64))
        .await
        .map_err(|e| format!("E_UPLOAD: {e}"))?
}

fn write_upload(shared: &Arc<Shared>, rel: &str, data_base64: &str) -> Result<String, String> {
    let bytes = STANDARD
        .decode(data_base64)
        .map_err(|e| format!("E_UPLOAD: invalid base64: {e}"))?;
    if bytes.len() > MAX_UPLOAD_BYTES {
        return Err("E_UPLOAD: file exceeds 25MB cap".into());
    }
    let base = Path::new(rel)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty() && s != "." && s != ".." && !s.contains('/') && !s.contains('\\'))
        .ok_or_else(|| "E_INVALID_PATH: invalid upload name".to_string())?;
    let workspace = shared.inner.lock().unwrap().workspace.clone();
    let uploads = workspace.join("uploads");
    std::fs::create_dir_all(&uploads)
        .map_err(|e| format!("E_UPLOAD: cannot create uploads dir: {e}"))?;
    let dest = uploads.join(&base);
    if let Ok(meta) = std::fs::symlink_metadata(&dest) {
        if meta.file_type().is_symlink() {
            std::fs::remove_file(&dest).map_err(|e| format!("E_UPLOAD: {e}"))?;
        }
    }
    std::fs::write(&dest, &bytes).map_err(|e| format!("E_UPLOAD: write failed: {e}"))?;
    Ok(format!("uploads/{base}"))
}

/* ------------------------------------------------------------ workspace:// */

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(v) = u8::from_str_radix(&input[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn mime_for(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("svg") => "image/svg+xml",
        Some("json") => "application/json",
        Some("txt") => "text/plain",
        _ => "application/octet-stream",
    }
}

fn json_response(status: StatusCode, body: Value) -> Response<Vec<u8>> {
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "application/json")
        .body(body.to_string().into_bytes())
        .expect("valid response")
}

#[derive(Debug, PartialEq, Eq)]
enum ResolveError {
    /// Canonical target exists but is outside the workspace (traversal or symlink escape).
    Escape,
    /// Target (or workspace) missing, or target is not a regular file.
    NotFound,
}

/// Confine `rel` to `ws`: canonicalise both sides, so `../`, absolute-outside
/// and symlink escapes all fail. Absolute paths inside `ws` stay allowed
/// (legacy handler behaviour); relative paths join `ws`.
fn resolve_workspace_path(ws: &Path, rel: &Path) -> Result<PathBuf, ResolveError> {
    let ws_canon = ws.canonicalize().map_err(|_| ResolveError::NotFound)?;
    let candidate = if rel.is_absolute() {
        rel.to_path_buf()
    } else {
        ws_canon.join(rel)
    };
    let canon = candidate
        .canonicalize()
        .map_err(|_| ResolveError::NotFound)?;
    if canon != ws_canon && !canon.starts_with(&ws_canon) {
        return Err(ResolveError::Escape);
    }
    if !canon.is_file() {
        return Err(ResolveError::NotFound);
    }
    Ok(canon)
}

fn workspace_protocol(
    app: &AppHandle,
    request: tauri::http::Request<Vec<u8>>,
) -> Response<Vec<u8>> {
    let state = match app.try_state::<SidecarState>() {
        Some(s) => s,
        None => {
            return json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error_code":"E_SIDECAR_SPAWN","message":"sidecar state missing"}),
            )
        }
    };
    let workspace = state.shared.inner.lock().unwrap().workspace.clone();
    let uri = request.uri().clone();
    let raw_path = uri.path().trim_start_matches('/');
    let decoded = percent_decode(raw_path);
    let rel = decoded.trim_start_matches('/');
    match resolve_workspace_path(&workspace, Path::new(rel)) {
        Ok(canon) => match std::fs::read(&canon) {
            Ok(bytes) => Response::builder()
                .status(StatusCode::OK)
                .header(CONTENT_TYPE, mime_for(&canon))
                .body(bytes)
                .expect("valid response"),
            Err(e) => json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error_code":"E_ERROR","message": e.to_string()}),
            ),
        },
        Err(ResolveError::Escape) => json_response(
            StatusCode::FORBIDDEN,
            json!({"error_code":"E_INVALID_PATH","message":"path escapes workspace"}),
        ),
        Err(ResolveError::NotFound) => json_response(
            StatusCode::NOT_FOUND,
            json!({"error_code":"E_NO_TARGET","message":"file not found"}),
        ),
    }
}

/* --------------------------------------------------------------------- main */

fn main() {
    let workspace = default_workspace();
    let state = SidecarState::new(workspace.clone());

    let app = Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(state.clone())
        .setup(move |app| {
            let handle = app.handle().clone();
            match resolve_spec(&handle) {
                Some((spec, how)) => {
                    eprintln!("sidecar spec: {} ({how})", spec.program.display());
                    *state.shared.spec.lock().unwrap() = Some(spec);
                    match start_sidecar(&state.shared, &workspace) {
                        Ok(hs) => eprintln!("sidecar handshake ok: {hs}"),
                        Err(e) => eprintln!("sidecar handshake FAILED: {e}"),
                    }
                }
                None => {
                    eprintln!("sidecar spec: NONE (no bundled resource found; set SEMENT_DEV_SIDECAR=1 for dev)");
                }
            }
            Ok(())
        })
        .register_uri_scheme_protocol("workspace", |ctx, request| {
            workspace_protocol(ctx.app_handle(), request)
        })
        .invoke_handler(tauri::generate_handler![
            engine_rpc,
            engine_handshake,
            set_workspace,
            pick_workspace,
            write_workspace_file
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|handle, event| {
        if matches!(event, RunEvent::ExitRequested { .. }) {
            if let Some(state) = handle.try_state::<SidecarState>() {
                eprintln!("ExitRequested: killing sidecar child");
                kill_locked(&state.shared);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_root(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("sement-ws-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write(path: &Path, bytes: &[u8]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn normal_nested_file_ok() {
        let root = temp_root("nested");
        let ws = root.join("ws");
        let file = ws.join("proj/sub/a.png");
        write(&file, b"png");
        let got = resolve_workspace_path(&ws, Path::new("proj/sub/a.png")).unwrap();
        assert_eq!(got, file.canonicalize().unwrap());
        assert_eq!(mime_for(&got), "image/png");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn traversal_rejected_and_missing_not_found() {
        let root = temp_root("traversal");
        let ws = root.join("ws");
        write(&ws.join("a.txt"), b"a");
        write(&root.join("secret.txt"), b"s");
        assert_eq!(
            resolve_workspace_path(&ws, Path::new("../secret.txt")),
            Err(ResolveError::Escape)
        );
        assert_eq!(
            resolve_workspace_path(&ws, Path::new("nope.png")),
            Err(ResolveError::NotFound)
        );
        // Directory itself is not a servable file.
        assert_eq!(
            resolve_workspace_path(&ws, Path::new(".")),
            Err(ResolveError::NotFound)
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn absolute_outside_rejected_absolute_inside_ok() {
        let root = temp_root("absolute");
        let ws = root.join("ws");
        let inside = ws.join("ok.txt");
        write(&inside, b"ok");
        let secret = root.join("secret.txt");
        write(&secret, b"s");
        assert_eq!(
            resolve_workspace_path(&ws, &secret),
            Err(ResolveError::Escape)
        );
        assert_eq!(
            resolve_workspace_path(&ws, &inside).unwrap(),
            inside.canonicalize().unwrap()
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escape_rejected() {
        let root = temp_root("symlink");
        let ws = root.join("ws");
        let outside = root.join("outside");
        write(&ws.join("a.txt"), b"a");
        write(&outside.join("secret.txt"), b"s");
        std::os::unix::fs::symlink(&outside, ws.join("link")).unwrap();
        assert_eq!(
            resolve_workspace_path(&ws, Path::new("link/secret.txt")),
            Err(ResolveError::Escape)
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn content_type_mapping() {
        for (name, want) in [
            ("a.png", "image/png"),
            ("a.PNG", "image/png"),
            ("a.jpg", "image/jpeg"),
            ("a.jpeg", "image/jpeg"),
            ("a.webp", "image/webp"),
            ("a.gif", "image/gif"),
            ("a.svg", "image/svg+xml"),
            ("a.json", "application/json"),
            ("a.txt", "text/plain"),
            ("a.bin", "application/octet-stream"),
            ("noext", "application/octet-stream"),
        ] {
            assert_eq!(mime_for(Path::new(name)), want, "{name}");
        }
    }

    #[test]
    fn installer_methods_whitelisted_and_long_timeout() {
        assert_eq!(METHODS.len(), 26);
        assert!(METHODS.contains(&"install_provider"));
        assert!(METHODS.contains(&"install_status"));
        assert_eq!(rpc_timeout("install_provider"), Duration::from_secs(1800));
        assert_eq!(rpc_timeout("install_status"), Duration::from_secs(120));
        assert_eq!(rpc_timeout("capabilities"), Duration::from_secs(120));
    }
}
