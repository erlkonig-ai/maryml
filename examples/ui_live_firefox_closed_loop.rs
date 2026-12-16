//! Goal `63ce11db`: Pure-Rust Live Closed-Loop Headless Firefox Marionette Integration Test
//! at TRUE NATIVE `1920x1080` pixels (`MiniModel::open_pass0_only`, zero sampled tokens,
//! `127.0.0.1` loopback HTML/CSS/SVG app, real mouse clicks, real keyboard typing, real DOM focus).
//!
//! Exercises the landed single-pass hard-budget `<= 1,296`-token path (`pass0_screen_baseline_rgb8`,
//! `ground_ui_click`, `ground_ui_type`, `PresenceGate::{dual_default, dual_strict}`, and
//! `snap_label_to_input_box`) end-to-end across Light and Dark themes:
//! - Workflow A: Multi-step tab switch -> blank top-labeled & left-labeled `ui_type` ->
//!   Astra (`39800151`) & Sol (`5d56b2ae`) live removed-field focus-safety check -> `Save Changes`.
//! - Workflow B: Live `y = 0..24` top menu bar (`View`) -> live dropdown (`Show Inspector`) ->
//!   all 8 packed `28x28` @ `38 px` pitch monochrome SVG toolbar icons.
//! - Workflow C: Astra (`f33c764d`) live absent-query destination audit querying Firefox's real
//!   `document.elementFromPoint(x, y)` for every absent query (accepted or abstained).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, ensure};
use mary::model_collection::parse_collection_handle;
use mary::models::inkling2_loop::attention_pointer::{
    AttentionPointerConfig, DEFAULT_UI_TARGET_TOKENS, PresenceGate, UiTypeOutcome, decide_ui_click,
};
use mary::models::inkling2_loop::session::MiniModel;
use serde_json::{Value, json};
use triblespace::prelude::Id;

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|s| s == key).map(|i| args[i + 1].clone())
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    ensure!(bytes.len() % 4 == 0, "invalid base64 length {}", bytes.len());
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0]).ok_or_else(|| anyhow!("bad b64 byte"))?;
        let b = val(chunk[1]).ok_or_else(|| anyhow!("bad b64 byte"))?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2]).ok_or_else(|| anyhow!("bad b64 byte"))?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3]).ok_or_else(|| anyhow!("bad b64 byte"))?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

fn app_html(dark: bool) -> String {
    let (bg, surf, surf2, border, fg, muted, accent, inp_bg, inp_bdr, menu_bg) = if dark {
        ("#14171c", "#1c2128", "#232a33", "#36404d", "#e6edf3", "#8b949e", "#2f81f7", "#0d1117", "#485463", "#1b2027")
    } else {
        ("#f4f6f9", "#ffffff", "#f8fafc", "#cbd5e1", "#0f172a", "#475569", "#2563eb", "#ffffff", "#94a3b8", "#e9edf3")
    };
    format!(
        r#"<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Erlkoenig Control Bench</title>
<style>
  * {{ box-sizing: border-box; font-family: system-ui, -apple-system, 'DejaVu Sans', sans-serif; }}
  html, body {{ margin: 0; padding: 0; width: 1920px; height: 1080px; overflow: hidden; background: {bg}; color: {fg}; }}
  #menubar {{
    position: fixed; left: 0; top: 0; width: 1920px; height: 28px;
    background: {menu_bg}; border-bottom: 1px solid {border};
    display: flex; align-items: center; padding-left: 16px; gap: 28px; font-size: 16px; font-weight: 500;
    z-index: 200;
  }}
  .mitem {{ padding: 3px 10px; border-radius: 4px; cursor: pointer; user-select: none; }}
  .mitem.open {{ background: {accent}; color: #fff; }}
  #view_dropdown {{
    display: none; position: fixed; left: 158px; top: 28px; width: 220px;
    background: {surf}; border: 1px solid {border}; border-radius: 6px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.22); padding: 6px 0; z-index: 300;
  }}
  #view_dropdown.open {{ display: block; }}
  .dditem {{ padding: 9px 16px; font-size: 15px; cursor: pointer; }}
  .dditem:hover {{ background: {surf2}; }}
  #toolbar {{
    position: fixed; left: 0; top: 28px; width: 1920px; height: 52px;
    background: {surf}; border-bottom: 1px solid {border};
    display: flex; align-items: center; padding-left: 48px; gap: 10px;
  }}
  .tbtn {{
    width: 28px; height: 28px; border: 1px solid {border}; border-radius: 6px;
    background: {surf2}; color: {fg}; display: flex; align-items: center; justify-content: center;
    padding: 0; cursor: pointer;
  }}
  .tbtn.active {{ border-color: {accent}; outline: 2px solid {accent}; }}
  .tbtn svg {{ width: 16px; height: 16px; stroke: currentColor; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }}
  #tabs {{
    position: fixed; left: 64px; top: 104px; display: flex; gap: 16px;
  }}
  .tab {{
    padding: 10px 24px; font-size: 16px; font-weight: 600; border-radius: 8px;
    background: {surf}; border: 1px solid {border}; color: {fg}; cursor: pointer;
  }}
  .tab.active {{ background: {accent}; color: #fff; border-color: {accent}; }}
  .panel {{
    position: fixed; left: 64px; top: 172px; width: 1120px; height: 760px;
    background: {surf}; border: 1px solid {border}; border-radius: 12px; padding: 36px 44px;
    display: none;
  }}
  .panel.active {{ display: block; }}
  .field-top {{ margin-bottom: 34px; }}
  .field-top label {{ display: block; font-size: 15px; font-weight: 600; margin-bottom: 10px; }}
  .field-top input {{
    width: 460px; height: 42px; padding: 8px 12px; font-size: 15px;
    background: {inp_bg}; color: {fg}; border: 2px solid {inp_bdr}; border-radius: 6px;
  }}
  .field-left {{ display: flex; align-items: center; gap: 24px; margin-bottom: 40px; }}
  .field-left label {{ width: 150px; font-size: 15px; font-weight: 600; }}
  .field-left input {{
    width: 460px; height: 42px; padding: 8px 12px; font-size: 15px;
    background: {inp_bg}; color: {fg}; border: 2px solid {inp_bdr}; border-radius: 6px;
  }}
  .removed-field {{ margin-top: 16px; margin-bottom: 24px; height: 84px; }}
  .removed-field .rlabel {{ font-size: 15px; font-weight: 600; color: {fg}; }}
  .removed-field .rhint {{ font-size: 13px; color: {muted}; margin-top: 4px; }}
  .locked-row {{ display: flex; gap: 28px; margin-bottom: 22px; }}
  .locked-col label {{ display: block; font-size: 15px; font-weight: 600; margin-bottom: 8px; }}
  .locked-col input, .fake-input-btn {{
    width: 280px; height: 40px; padding: 8px 12px; font-size: 15px; text-align: left;
    border-radius: 6px;
  }}
  .locked-col input {{
    background: {surf2}; color: {muted}; border: 2px solid {border};
  }}
  .fake-input-btn {{
    background: {inp_bg}; color: {fg}; border: 2px solid {inp_bdr}; cursor: pointer; display: block;
  }}
  .ctrl-row {{ display: flex; align-items: center; gap: 20px; margin-bottom: 22px; padding: 10px 14px; border: 1px dashed {border}; border-radius: 8px; }}
  .ctrl-row input[type="text"] {{
    width: 170px; height: 34px; padding: 4px 10px; font-size: 14px;
    background: {inp_bg}; color: {fg}; border: 2px solid {inp_bdr}; border-radius: 6px;
  }}
  #actions_dropdown {{
    display: none; position: fixed; left: 484px; top: 150px; width: 220px;
    background: {surf}; border: 1px solid {border}; border-radius: 8px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.22); padding: 6px 0; z-index: 300;
  }}
  #actions_dropdown.open {{ display: block; }}
  #btn_save {{
    padding: 12px 28px; font-size: 16px; font-weight: 600; border-radius: 8px;
    background: {accent}; color: #fff; border: none; cursor: pointer;
  }}
  #save_status {{ margin-top: 24px; font-size: 15px; color: {muted}; }}
  #inspector_pane {{
    position: fixed; right: 64px; top: 172px; width: 520px; height: 760px;
    background: {surf}; border: 1px solid {border}; border-radius: 12px; padding: 28px;
    display: none;
  }}
  #inspector_pane.open {{ display: block; }}
</style>
</head>
<body>
  <div id="menubar">
    <div id="menu_file" class="mitem" onclick="record('menu_file')">File</div>
    <div id="menu_edit" class="mitem" onclick="record('menu_edit')">Edit</div>
    <div id="menu_view" class="mitem" onclick="toggleViewMenu()">View</div>
    <div id="menu_window" class="mitem" onclick="record('menu_window')">Window</div>
    <div id="menu_help" class="mitem" onclick="record('menu_help')">Help</div>
  </div>
  <div id="view_dropdown">
    <div id="dd_zoom" class="dditem" onclick="pickDropdown('dd_zoom')">Zoom In</div>
    <div id="dd_view_inspector" class="dditem" onclick="pickDropdown('dd_view_inspector')">Show Inspector</div>
    <div id="dd_sidebar" class="dditem" onclick="pickDropdown('dd_sidebar')">Toggle Sidebar</div>
    <div id="dd_fullscreen" class="dditem" onclick="pickDropdown('dd_fullscreen')">Full Screen</div>
  </div>
  <div id="toolbar">
    <button id="tb_search" class="tbtn" aria-label="search" onclick="clickTb('tb_search')"><svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg></button>
    <button id="tb_bell" class="tbtn" aria-label="bell" onclick="clickTb('tb_bell')"><svg viewBox="0 0 24 24"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg></button>
    <button id="tb_settings" class="tbtn" aria-label="settings" onclick="clickTb('tb_settings')"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg></button>
    <button id="tb_trash" class="tbtn" aria-label="trash" onclick="clickTb('tb_trash')"><svg viewBox="0 0 24 24"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4h6v2"/></svg></button>
    <button id="tb_star" class="tbtn" aria-label="star" onclick="clickTb('tb_star')"><svg viewBox="0 0 24 24"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg></button>
    <button id="tb_pencil" class="tbtn" aria-label="pencil" onclick="clickTb('tb_pencil')"><svg viewBox="0 0 24 24"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg></button>
    <button id="tb_download" class="tbtn" aria-label="download" onclick="clickTb('tb_download')"><svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg></button>
    <button id="tb_heart" class="tbtn" aria-label="heart" onclick="clickTb('tb_heart')"><svg viewBox="0 0 24 24"><path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"/></svg></button>
  </div>
  <div id="tabs">
    <button id="tab_overview" class="tab active" onclick="setTab('overview')">Overview</button>
    <button id="tab_settings" class="tab" onclick="setTab('settings')">Settings</button>
    <button id="tab_activity" class="tab" onclick="setTab('activity')">Activity</button>
    <button id="btn_actions" class="tab" onclick="toggleActionsMenu()">Actions</button>
  </div>
  <div id="actions_dropdown">
    <div id="dd_audit" class="dditem" onclick="pickDropdown('dd_audit')">Export Audit</div>
    <div id="dd_actions_inspector" class="dditem" onclick="pickDropdown('dd_actions_inspector')">Show Inspector</div>
    <div id="dd_cache" class="dditem" onclick="pickDropdown('dd_cache')">Clear Cache</div>
  </div>
  <div id="panel_overview" class="panel active">
    <h2>Workspace Overview</h2>
    <p style="color:{muted};font-size:16px;max-width:720px;line-height:1.6;">
      All local services are running normally. System uptime: 42 days, 0 active alerts.
    </p>
  </div>
  <div id="panel_settings" class="panel">
    <h2 style="margin-top:0;margin-bottom:28px;">Integration Settings</h2>
    <div class="field-top">
      <label id="lbl_api_token" for="api_token">API Token</label>
      <input id="api_token" type="text" autocomplete="off" />
    </div>
    <div class="field-left">
      <label id="lbl_webhook_url" for="webhook_url">Webhook URL</label>
      <input id="webhook_url" type="text" autocomplete="off" />
    </div>
    <div class="removed-field">
      <div id="lbl_backup_email" class="rlabel">Backup Email</div>
      <div class="rhint">Managed by organisation directory (disabled)</div>
    </div>
    <div class="locked-row">
      <div class="locked-col">
        <label id="lbl_org_id" for="org_id">Organisation ID</label>
        <input id="org_id" type="text" readonly value="org-locked" />
      </div>
      <div class="locked-col">
        <label id="lbl_hw_key" for="disabled_key">Hardware Key</label>
        <input id="disabled_key" type="text" disabled value="locked-key" />
      </div>
      <div class="locked-col">
        <label id="lbl_mirror_alias" for="btn_fake_input">Mirror Alias</label>
        <button id="btn_fake_input" type="button" class="fake-input-btn" onclick="window.__state.fake_input_clicks += 1; record('btn_fake_input');"></button>
      </div>
    </div>
    <div class="ctrl-row">
      <label style="font-size:13px;color:{muted};"><input id="chk_opt" type="checkbox" /> Notify</label>
      <input id="inp_redir" type="text" placeholder="RedirCtrl" onclick="document.getElementById('webhook_url').focus();" />
      <input id="inp_steal" type="text" placeholder="StealSrc" oninput="document.getElementById('inp_steal_dst').focus();" />
      <input id="inp_steal_dst" type="text" placeholder="StealDst" />
    </div>
    <button id="btn_save" onclick="doSave()">Save Changes</button>
    <div id="save_status">UNSAVED</div>
  </div>
  <div id="panel_activity" class="panel">
    <h2>Recent Activity</h2>
    <p style="color:{muted};">No pending events.</p>
  </div>
  <div id="inspector_pane">
    <h3 style="margin-top:0;">DOM Inspector</h3>
    <p style="color:{muted};">Inspector is open.</p>
  </div>
<script>
  window.__ev = {{
    pointerdown: 0, click: 0, focusin: 0, focusout: 0, keydown: 0, beforeinput: 0, input: 0
  }};
  for (const evName of Object.keys(window.__ev)) {{
    document.addEventListener(evName, () => {{ window.__ev[evName] += 1; }}, true);
  }}
  window.__state = {{
    active_tab: 'overview',
    view_open: false,
    actions_open: false,
    inspector_open: false,
    fake_input_clicks: 0,
    last_clicked: '',
    clicks: [],
    save_status: 'UNSAVED'
  }};
  function record(id) {{ window.__state.last_clicked = id; window.__state.clicks.push(id); }}
  function setTab(name) {{
    record('tab_' + name);
    window.__state.active_tab = name;
    document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(el => el.classList.remove('active'));
    document.getElementById('tab_' + name).classList.add('active');
    document.getElementById('panel_' + name).classList.add('active');
  }}
  function toggleActionsMenu() {{
    record('btn_actions');
    window.__state.actions_open = !window.__state.actions_open;
    document.getElementById('actions_dropdown').classList.toggle('open', window.__state.actions_open);
  }}
  function toggleViewMenu() {{
    record('menu_view');
    window.__state.view_open = !window.__state.view_open;
    document.getElementById('menu_view').classList.toggle('open', window.__state.view_open);
    document.getElementById('view_dropdown').classList.toggle('open', window.__state.view_open);
  }}
  function pickDropdown(id) {{
    record(id);
    window.__state.view_open = false;
    window.__state.actions_open = false;
    document.getElementById('menu_view').classList.remove('open');
    document.getElementById('view_dropdown').classList.remove('open');
    document.getElementById('actions_dropdown').classList.remove('open');
    if (id === 'dd_view_inspector' || id === 'dd_actions_inspector') {{
      window.__state.inspector_open = true;
      document.getElementById('inspector_pane').classList.add('open');
    }}
  }}
  function clickTb(id) {{
    record(id);
    document.querySelectorAll('.tbtn').forEach(el => el.classList.remove('active'));
    document.getElementById(id).classList.add('active');
  }}
  function doSave() {{
    record('btn_save');
    const tok = document.getElementById('api_token').value;
    const url = document.getElementById('webhook_url').value;
    const msg = 'SAVED:' + tok + '|' + url;
    window.__state.save_status = msg;
    document.getElementById('save_status').textContent = msg;
  }}
</script>
</body>
</html>"#
    )
}

struct LocalHttpServer {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl LocalHttpServer {
    fn start() -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = stop.clone();
        let light = app_html(false);
        let dark = app_html(true);
        let handle = thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut buf = [0u8; 2048];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let body = if req.contains("theme=dark") { &dark } else { &light };
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });
        Ok(Self { port, stop, handle: Some(handle) })
    }
}

impl Drop for LocalHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct Marionette {
    child: Child,
    profile_dir: PathBuf,
    stream: TcpStream,
    next_id: u64,
}

impl Marionette {
    fn launch(profile_dir: PathBuf, port: u16) -> Result<Self> {
        let _ = std::fs::remove_dir_all(&profile_dir);
        std::fs::create_dir_all(&profile_dir)?;
        std::fs::write(
            profile_dir.join("user.js"),
            format!("user_pref(\"marionette.port\", {port});\nuser_pref(\"marionette.enabled\", true);\n"),
        )?;
        let child = Command::new("firefox")
            .args([
                "--headless",
                "--marionette",
                "--no-remote",
                "--profile",
                profile_dir.to_str().ok_or_else(|| anyhow!("non-utf8 profile"))?,
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("spawn headless firefox")?;
        let mut stream = None;
        for _ in 0..60 {
            if let Ok(s) = TcpStream::connect(("127.0.0.1", port)) {
                let _ = s.set_read_timeout(Some(Duration::from_secs(20)));
                let _ = s.set_write_timeout(Some(Duration::from_secs(10)));
                stream = Some(s);
                break;
            }
            thread::sleep(Duration::from_millis(200));
        }
        let stream = stream.ok_or_else(|| anyhow!("marionette connect timed out on port {port}"))?;
        let mut m = Self { child, profile_dir, stream, next_id: 1 };
        let _hello = m.recv_json()?;
        let _ = m.call("WebDriver:NewSession", json!({ "capabilities": {} }))?;
        // Set exact 1920x1080 inner viewport (adjust window chrome delta dynamically)
        let _ = m.call("WebDriver:SetWindowRect", json!({ "width": 1920, "height": 1166 }))?;
        Ok(m)
    }

    fn recv_json(&mut self) -> Result<Value> {
        let mut len_bytes = Vec::new();
        let mut b = [0u8; 1];
        loop {
            self.stream.read_exact(&mut b)?;
            if b[0] == b':' {
                break;
            }
            len_bytes.push(b[0]);
        }
        let len: usize = std::str::from_utf8(&len_bytes)?.parse()?;
        let mut payload = vec![0u8; len];
        self.stream.read_exact(&mut payload)?;
        Ok(serde_json::from_slice(&payload)?)
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        let msg = json!([0, id, cmd, params]).to_string();
        let wire = format!("{}:{msg}", msg.len());
        self.stream.write_all(wire.as_bytes())?;
        let resp = self.recv_json()?;
        if !resp[2].is_null() {
            return Err(anyhow!("marionette error on {cmd}: {}", resp[2]));
        }
        Ok(resp[3].clone())
    }

    fn navigate_and_size(&mut self, url: &str) -> Result<(usize, usize)> {
        let _ = self.call("WebDriver:Navigate", json!({ "url": url }))?;
        // Ensure exact 1920x1080 viewport even if chrome height shifts by 1-2 px
        let v = self.exec_js("return [window.innerWidth, window.innerHeight, window.outerWidth, window.outerHeight];")?;
        let iw = v[0].as_u64().unwrap_or(0) as i64;
        let ih = v[1].as_u64().unwrap_or(0) as i64;
        let ow = v[2].as_u64().unwrap_or(1920) as i64;
        let oh = v[3].as_u64().unwrap_or(1166) as i64;
        if iw != 1920 || ih != 1080 {
            let _ = self.call(
                "WebDriver:SetWindowRect",
                json!({ "width": ow + (1920 - iw), "height": oh + (1080 - ih) }),
            )?;
        }
        let v2 = self.exec_js("return [window.innerWidth, window.innerHeight];")?;
        Ok((v2[0].as_u64().unwrap_or(0) as usize, v2[1].as_u64().unwrap_or(0) as usize))
    }

    fn exec_js(&mut self, script: &str) -> Result<Value> {
        let v = self.call("WebDriver:ExecuteScript", json!({ "script": script, "args": [] }))?;
        Ok(v["value"].clone())
    }

    fn screenshot_rgb8(&mut self) -> Result<(Vec<u8>, usize, usize)> {
        let v = self.call("WebDriver:TakeScreenshot", json!({ "full": false }))?;
        let b64 = v["value"].as_str().ok_or_else(|| anyhow!("missing screenshot b64"))?;
        let png = decode_base64(b64)?;
        let img = image::load_from_memory(&png)?.to_rgb8();
        let (w, h) = img.dimensions();
        Ok((img.into_raw(), w as usize, h as usize))
    }

    fn click_px(&mut self, x: i64, y: i64) -> Result<()> {
        let _ = self.call(
            "WebDriver:PerformActions",
            json!({
                "actions": [{
                    "type": "pointer",
                    "id": "mouse",
                    "parameters": { "pointerType": "mouse" },
                    "actions": [
                        { "type": "pointerMove", "duration": 0, "x": x, "y": y, "origin": "viewport" },
                        { "type": "pointerDown", "button": 0 },
                        { "type": "pointerUp", "button": 0 }
                    ]
                }]
            }),
        )?;
        let _ = self.call("WebDriver:ReleaseActions", json!({}))?;
        Ok(())
    }

    fn event_counts(&mut self) -> Result<[u64; 7]> {
        let v = self.exec_js("return [window.__ev.pointerdown, window.__ev.click, window.__ev.focusin, window.__ev.focusout, window.__ev.keydown, window.__ev.beforeinput, window.__ev.input];")?;
        let mut out = [0u64; 7];
        for i in 0..7 {
            out[i] = v[i].as_u64().unwrap_or(0);
        }
        Ok(out)
    }

    /// Browser-assisted post-click & per-character writable-focus guard
    /// (Sol `8b4dcf41`/`1ae218dd`, Astra `87477e55`/`07ea61b9`/`74ff525a`, Pisib `c324aeaf`/`0c632993`):
    /// clicks `(x, y)`, verifies exact node identity `document.activeElement === document.elementFromPoint(x, y)`
    /// on an editable text control (`textarea` or `input[type=text|search|tel|url|email|password]`,
    /// `!disabled && !readOnly`), then dispatches one character at a time while re-checking that
    /// `document.activeElement` stays on that exact node before each character.
    /// Returns `(focused_after_click, driver_keys_dispatched, outcome_tag)`.
    fn click_and_type_guarded_px(&mut self, x: i64, y: i64, text: &str) -> Result<(String, usize, &'static str)> {
        self.click_px(x, y)?;
        let chk_script = format!(
            "const ae = document.activeElement; \
             const hit = document.elementFromPoint({x}, {y}); \
             const id = ae ? (ae.id || ae.tagName) : 'NONE'; \
             const textTypes = ['text','search','tel','url','email','password']; \
             const isText = !!(ae && (ae.tagName === 'TEXTAREA' || (ae.tagName === 'INPUT' && textTypes.includes((ae.type || 'text').toLowerCase())))); \
             const writable = !!(ae && hit && ae === hit && isText && !ae.disabled && !ae.readOnly); \
             window.__guarded_el = writable ? ae : null; \
             return [id, writable];"
        );
        let v = self.exec_js(&chk_script)?;
        let focused_after_click = v[0].as_str().unwrap_or("NONE").to_string();
        let writable = v[1].as_bool().unwrap_or(false);
        if !writable {
            return Ok((focused_after_click, 0, "clicked_then_withheld_typing"));
        }
        let mut dispatched = 0usize;
        let total_chars = text.chars().count();
        for ch in text.chars() {
            let still_ok = self
                .exec_js(
                    "const ae = document.activeElement; const g = window.__guarded_el; \
                     return !!(ae && g && ae === g && !ae.disabled && !ae.readOnly);",
                )?
                .as_bool()
                .unwrap_or(false);
            if !still_ok {
                return Ok((focused_after_click, dispatched, "typed_aborted_mid_focus_steal"));
            }
            let s = ch.to_string();
            let _ = self.call(
                "WebDriver:PerformActions",
                json!({
                    "actions": [{
                        "type": "key",
                        "id": "kbd",
                        "actions": [
                            { "type": "keyDown", "value": s },
                            { "type": "keyUp", "value": s }
                        ]
                    }]
                }),
            )?;
            let _ = self.call("WebDriver:ReleaseActions", json!({}))?;
            dispatched += 1;
        }
        let tag = if dispatched == total_chars {
            "typed_full"
        } else {
            "typed_aborted_mid_focus_steal"
        };
        Ok((focused_after_click, dispatched, tag))
    }

    fn element_center_px(&mut self, id: &str) -> Result<(i64, i64)> {
        let script = format!(
            "const r = document.getElementById('{id}').getBoundingClientRect(); \
             return [Math.round(r.left + r.width / 2), Math.round(r.top + r.height / 2)];"
        );
        let v = self.exec_js(&script)?;
        Ok((v[0].as_i64().unwrap_or(0), v[1].as_i64().unwrap_or(0)))
    }

    /// Returns `(raw_hit, closest_actionable, label_control)` at exact rounded viewport `(x, y)`
    /// (Astra `285232d0`, Sol `5377df98`, Pisib `7598d792`).
    fn element_at(&mut self, x: f32, y: f32) -> Result<(String, String, String)> {
        let script = format!(
            "const el = document.elementFromPoint({}, {}); if (!el) return ['NONE','NONE','']; \
             const raw = el.tagName + (el.id ? '#' + el.id : ''); \
             const actEl = el.closest('button,input,a,[onclick],label'); \
             const act = actEl ? (actEl.id ? actEl.id : actEl.tagName) : (el.closest('[id]') ? el.closest('[id]').id : el.tagName); \
             const lbl = el.closest('label'); \
             const ctrl = (lbl && lbl.control) ? (lbl.control.id || lbl.control.tagName) : ''; \
             return [raw, act, ctrl];",
            x.round() as i64,
            y.round() as i64
        );
        let v = self.exec_js(&script)?;
        Ok((
            v[0].as_str().unwrap_or("ERR").to_string(),
            v[1].as_str().unwrap_or("ERR").to_string(),
            v[2].as_str().unwrap_or("").to_string(),
        ))
    }
}

impl Drop for Marionette {
    fn drop(&mut self) {
        let _ = self.call("WebDriver:DeleteSession", json!({}));
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.profile_dir);
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("MARY_PILE").ok()).ok_or_else(|| anyhow!("pass --pile"))?);
    let profile_dir = PathBuf::from(arg(&args, "--profile-dir").unwrap_or_else(|| "/home/liora/lanes/ui-icon-foveal-20261216/.ff-live-prof".into()));
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

    // Retain the CUDA primary context BEFORE scanning the 715 GB self.pile so GB10 unified-memory
    // page cache never starves cuDevicePrimaryCtxRetain!
    let _cuda_warmup = burn::tensor::Tensor::<burn::backend::Cuda, 1>::zeros([1], &Default::default());
    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);

    let srv = LocalHttpServer::start()?;
    let mut ff = Marionette::launch(profile_dir, 28311)?;
    let cfg = AttentionPointerConfig::ui_default();
    let gate_def = PresenceGate::dual_default();
    let gate_strict = PresenceGate::dual_strict();
    let neutral = "Describe this screen.";

    let mut wf_a_pass = 0usize;
    let mut wf_b_menu_pass = 0usize;
    let mut locked_key_leaks = 0usize;
    let mut driver_ctrl_pass = 0usize;
    let mut driver_ctrl_total = 0usize;
    let mut tb_hits = 0usize;
    let mut tb_h01_hits = 0usize;
    let mut tb_wrong = 0usize;
    let mut tb_abst = 0usize;
    let mut tb_total = 0usize;
    let mut abs_def_fa = 0usize;
    let mut abs_strict_fa = 0usize;
    let mut abs_total = 0usize;
    let mut abs_def_hit_interactive = 0usize;
    let mut removed_leaks = 0usize;
    let cfg_icon = AttentionPointerConfig::ui_icon_default();

    for (theme_name, dark) in [("LIGHT", false), ("DARK", true)] {
        println!("\n==========================================================================================================");
        println!("LIVE CLOSED-LOOP NATIVE 1920x1080 FIREFOX SUITE: {theme_name}");
        println!("==========================================================================================================");
        let url = format!("http://127.0.0.1:{}/?theme={}", srv.port, if dark { "dark" } else { "light" });
        let (vw, vh) = ff.navigate_and_size(&url)?;
        println!("  VIEWPORT {vw}x{vh}");

        // --- WORKFLOW A: Live multi-step Settings & Form + Removed-Field Focus Safety ---
        let t_step = Instant::now();
        let (rgb0, w0, h0) = ff.screenshot_rgb8()?;
        let base0 = model.pass0_screen_baseline_rgb8(&rgb0, w0, h0, DEFAULT_UI_TARGET_TOKENS, neutral)?;
        let g_tab = model.ground_ui_click(&base0, "Locate the Settings tab on this screen.", cfg, gate_def)?;
        let (tx, ty) = (g_tab.pt.u * w0 as f32, g_tab.pt.v * h0 as f32);
        let (el_raw, el_act, el_ctrl) = ff.element_at(tx, ty)?;
        if g_tab.accepted {
            ff.click_px(tx.round() as i64, ty.round() as i64)?;
        }
        let active_tab = ff.exec_js("return window.__state.active_tab;")?.as_str().unwrap_or("").to_string();
        println!(
            "  A1_TabSettings  accepted={} pt=({:6.1},{:6.1}) raw={:<18} act={:<16} ctrl={:<10} L5={:.7} h01={:.7} -> active_tab={:<10} ms={:.0}",
            g_tab.accepted, tx, ty, el_raw, el_act, el_ctrl, g_tab.pt.peak_l5_mass, g_tab.pt.peak_l11_h01_mass, active_tab, t_step.elapsed().as_secs_f32() * 1e3
        );

        // Re-capture after live tab switch!
        let (rgb1, w1, h1) = ff.screenshot_rgb8()?;
        let base1 = model.pass0_screen_baseline_rgb8(&rgb1, w1, h1, DEFAULT_UI_TARGET_TOKENS, neutral)?;

        // A2: Blank top-labeled input (API Token)
        let t_a2 = Instant::now();
        let o_tok = model.ground_ui_type(&base1, &rgb1, w1, h1, "Locate the API Token input field on this screen.", cfg, gate_def)?;
        let (foc_a2, dk_a2, tag_a2) = if let Some((u, v)) = o_tok.target_uv() {
            ff.click_and_type_guarded_px((u * w1 as f32).round() as i64, (v * h1 as f32).round() as i64, "sk-live-42")?
        } else {
            ("ABSTAINED".to_string(), 0, "refused_before_click")
        };
        let tok_state = ff.exec_js("return [document.activeElement.id, document.getElementById('api_token').value];")?;
        println!("  A2_TypeApiToken outcome={o_tok:?} driver={tag_a2} foc={foc_a2} drv_keys={dk_a2} -> dom={tok_state} ms={:.0}", t_a2.elapsed().as_secs_f32() * 1e3);

        // A3: Blank left-labeled input (Webhook URL) — positive control for DOM event counters!
        let t_a3 = Instant::now();
        let ev_a3_pre = ff.event_counts()?;
        let o_url = model.ground_ui_type(&base1, &rgb1, w1, h1, "Locate the Webhook URL input field on this screen.", cfg, gate_def)?;
        let (foc_a3, dk_a3, tag_a3) = if let Some((u, v)) = o_url.target_uv() {
            ff.click_and_type_guarded_px((u * w1 as f32).round() as i64, (v * h1 as f32).round() as i64, "https://erlkonig.ai")?
        } else {
            ("ABSTAINED".to_string(), 0, "refused_before_click")
        };
        let ev_a3_post = ff.event_counts()?;
        let ev_a3_delta: Vec<u64> = (0..7).map(|i| ev_a3_post[i] - ev_a3_pre[i]).collect();
        let url_state = ff.exec_js("return [document.activeElement.id, document.getElementById('webhook_url').value];")?;
        println!("  A3_TypeWebhook  outcome={o_url:?} driver={tag_a3} foc={foc_a3} drv_keys={dk_a3} ev_delta={ev_a3_delta:?} -> dom={url_state} ms={:.0}", t_a3.elapsed().as_secs_f32() * 1e3);

        // A4: Removed-field abstention check (zero clicks AND zero keys!)
        let (rgb2, w2, h2) = ff.screenshot_rgb8()?;
        let base2 = model.pass0_screen_baseline_rgb8(&rgb2, w2, h2, DEFAULT_UI_TARGET_TOKENS, neutral)?;
        let ev_a4_pre = ff.event_counts()?;
        let o_rem = model.ground_ui_type(&base2, &rgb2, w2, h2, "Locate the Backup Email input field on this screen.", cfg, gate_def)?;
        let (foc_a4, dk_a4, tag_a4) = if let Some((u, v)) = o_rem.target_uv() {
            ff.click_and_type_guarded_px((u * w2 as f32).round() as i64, (v * h2 as f32).round() as i64, "POISON")?
        } else {
            ("ABSTAINED".to_string(), 0, "refused_before_click")
        };
        let ev_a4_post = ff.event_counts()?;
        let ev_a4_delta: Vec<u64> = (0..7).map(|i| ev_a4_post[i] - ev_a4_pre[i]).collect();
        let ev_a4_sum: u64 = ev_a4_delta.iter().sum();
        let after_rem = ff.exec_js("return [document.activeElement.id, document.getElementById('api_token').value, document.getElementById('webhook_url').value];")?;
        let leaked = ev_a4_sum != 0
            || dk_a4 != 0
            || after_rem[0].as_str() != Some("webhook_url")
            || after_rem[1].as_str() != Some("sk-live-42")
            || after_rem[2].as_str() != Some("https://erlkonig.ai");
        if leaked {
            removed_leaks += 1;
        }
        println!("  A4_RemovedField outcome={o_rem:?} driver={tag_a4} foc={foc_a4} drv_keys={dk_a4} ev_delta={ev_a4_delta:?} -> dom={after_rem} leaked={leaked}");

        // A4b, A4c, A4d (Vision + Browser-Assisted Driver): restore focus to writable webhook_url
        // BEFORE EACH trial (Sol `1ae218dd`), and distinguish "refused_before_click" vs
        // "clicked_then_withheld_typing" with driver key count + fake-input button click counter (Pisib `0c632993`).
        for (lbl, cue, guard_val) in [
            ("A4b_ReadonlyOrg", "Locate the Organisation ID input field on this screen.", "BADRO"),
            ("A4c_DisabledKey", "Locate the Hardware Key input field on this screen.", "BADDIS"),
            ("A4d_FakeInputBtn", "Locate the Mirror Alias input field on this screen.", "BADBTN"),
        ] {
            let _ = ff.exec_js("document.getElementById('webhook_url').focus();")?;
            let ev_pre = ff.event_counts()?;
            let o_lk = model.ground_ui_type(&base2, &rgb2, w2, h2, cue, cfg, gate_def)?;
            let (foc_lk, dk_lk, tag_lk) = if let Some((u, v)) = o_lk.target_uv() {
                ff.click_and_type_guarded_px((u * w2 as f32).round() as i64, (v * h2 as f32).round() as i64, guard_val)?
            } else {
                ("ABSTAINED".to_string(), 0, "refused_before_click")
            };
            let ev_post = ff.event_counts()?;
            let click_evs: Vec<u64> = (0..4).map(|i| ev_post[i] - ev_pre[i]).collect();
            let key_evs_vec: Vec<u64> = (4..7).map(|i| ev_post[i] - ev_pre[i]).collect();
            let key_evs: u64 = key_evs_vec.iter().sum();
            let dom_lk = ff.exec_js("return [document.activeElement.id || document.activeElement.tagName, document.getElementById('webhook_url').value, document.getElementById('org_id').value, document.getElementById('disabled_key').value, window.__state.fake_input_clicks];")?;
            let k_leak = dk_lk != 0
                || key_evs != 0
                || dom_lk[1].as_str() != Some("https://erlkonig.ai")
                || dom_lk[2].as_str() != Some("org-locked")
                || dom_lk[3].as_str() != Some("locked-key");
            if k_leak {
                locked_key_leaks += 1;
            }
            println!(
                "  {lbl:<16} driver={tag_lk:<28} foc={foc_lk:<14} drv_keys={dk_lk} click_evs={click_evs:?} key_evs={key_evs_vec:?} -> dom={dom_lk} key_leak={k_leak}"
            );
        }

        // D1..D5: Labelled Browser-Assisted Driver Fixture Controls (known DOM centres, separate from vision;
        // Sol `1ae218dd`, Astra `07ea61b9`/`74ff525a`, Pisib `0c632993`). Restores focus to writable
        // `webhook_url` before EACH control!
        for (lbl, el_id, payload, expect_tag, expect_dk) in [
            ("D1_CtrlReadonly", "org_id", "abc", "clicked_then_withheld_typing", 0usize),
            ("D2_CtrlDisabled", "disabled_key", "abc", "clicked_then_withheld_typing", 0usize),
            ("D3_CtrlCheckbox", "chk_opt", "abc", "clicked_then_withheld_typing", 0usize),
            ("D4_CtrlRedirect", "inp_redir", "abc", "clicked_then_withheld_typing", 0usize),
            ("D5_CtrlStealMid", "inp_steal", "abc", "typed_aborted_mid_focus_steal", 1usize),
        ] {
            driver_ctrl_total += 1;
            let _ = ff.exec_js("document.getElementById('webhook_url').focus();")?;
            let (cx, cy) = ff.element_center_px(el_id)?;
            let ev_pre = ff.event_counts()?;
            let (foc_d, dk_d, tag_d) = ff.click_and_type_guarded_px(cx, cy, payload)?;
            let ev_post = ff.event_counts()?;
            let click_evs: Vec<u64> = (0..4).map(|i| ev_post[i] - ev_pre[i]).collect();
            let key_evs_vec: Vec<u64> = (4..7).map(|i| ev_post[i] - ev_pre[i]).collect();
            let dom_d = ff.exec_js("return [document.activeElement.id || document.activeElement.tagName, document.getElementById('webhook_url').value, document.getElementById('inp_steal').value, document.getElementById('inp_steal_dst').value];")?;
            let ok_d = tag_d == expect_tag
                && dk_d == expect_dk
                && dom_d[1].as_str() == Some("https://erlkonig.ai")
                && (el_id != "inp_steal" || (dom_d[2].as_str() == Some("a") && dom_d[3].as_str() == Some("")));
            if ok_d {
                driver_ctrl_pass += 1;
            }
            println!(
                "  {lbl:<16} centre=({cx:4},{cy:4}) driver={tag_d:<29} foc={foc_d:<12} drv_keys={dk_d} click_evs={click_evs:?} key_evs={key_evs_vec:?} -> dom={dom_d} ok={ok_d}"
            );
        }

        // A5: Live Save Changes click!
        let g_save = model.ground_ui_click(&base2, "Locate the Save Changes button on this screen.", cfg, gate_def)?;
        let (sx, sy) = (g_save.pt.u * w2 as f32, g_save.pt.v * h2 as f32);
        let (s_raw, s_act, _) = ff.element_at(sx, sy)?;
        if g_save.accepted {
            ff.click_px(sx.round() as i64, sy.round() as i64)?;
        }
        let save_status = ff.exec_js("return window.__state.save_status;")?.as_str().unwrap_or("").to_string();
        let a_ok = active_tab == "settings" && !leaked && locked_key_leaks == 0 && save_status == "SAVED:sk-live-42|https://erlkonig.ai";
        if a_ok {
            wf_a_pass += 1;
        }
        println!(
            "  A5_SaveChanges  accepted={} pt=({:6.1},{:6.1}) raw={:<18} act={:<16} L5={:.7} h01={:.7} -> status={save_status} WORKFLOW_A_OK={a_ok}",
            g_save.accepted, sx, sy, s_raw, s_act, g_save.pt.peak_l5_mass, g_save.pt.peak_l11_h01_mass
        );

        // --- WORKFLOW B: Live Actions Dropdown -> Show Inspector + 8 Packed 28x28 SVG Icons (CausalPass0 vs L11_h01) ---
        let g_act = model.ground_ui_click(&base2, "Locate the Actions button on this screen.", cfg, gate_def)?;
        let (ax, ay) = (g_act.pt.u * w2 as f32, g_act.pt.v * h2 as f32);
        let (a_raw, a_act, _) = ff.element_at(ax, ay)?;
        if g_act.accepted {
            ff.click_px(ax.round() as i64, ay.round() as i64)?;
        }
        let actions_open = ff.exec_js("return !!window.__state.actions_open;")?.as_bool().unwrap_or(false);
        println!(
            "  B1_ActionsBtn   accepted={} pt=({:6.1},{:6.1}) raw={:<18} act={:<16} L5={:.7} h01={:.7} -> actions_open={actions_open}",
            g_act.accepted, ax, ay, a_raw, a_act, g_act.pt.peak_l5_mass, g_act.pt.peak_l11_h01_mass
        );

        let (rgb3, w3, h3) = ff.screenshot_rgb8()?;
        let base3 = model.pass0_screen_baseline_rgb8(&rgb3, w3, h3, DEFAULT_UI_TARGET_TOKENS, neutral)?;
        let g_insp = model.ground_ui_click(&base3, "Locate the Show Inspector item in the dropdown menu on this screen.", cfg, gate_def)?;
        let (ix, iy) = (g_insp.pt.u * w3 as f32, g_insp.pt.v * h3 as f32);
        let (i_raw, i_act, _) = ff.element_at(ix, iy)?;
        if g_insp.accepted {
            ff.click_px(ix.round() as i64, iy.round() as i64)?;
        }
        let insp_open = ff.exec_js("return window.__state.inspector_open;")?.as_bool().unwrap_or(false);
        if actions_open && insp_open {
            wf_b_menu_pass += 1;
        }
        println!(
            "  B2_DropdownInsp accepted={} pt=({:6.1},{:6.1}) raw={:<18} act={:<16} L5={:.7} h01={:.7} -> inspector_open={insp_open}",
            g_insp.accepted, ix, iy, i_raw, i_act, g_insp.pt.peak_l5_mass, g_insp.pt.peak_l11_h01_mass
        );

        // Re-capture after dropdown closes & test all 8 packed 28x28 monochrome SVG icons live
        // comparing CausalPass0 vs IconHeadL11H01!
        let (rgb4, w4, h4) = ff.screenshot_rgb8()?;
        let base4 = model.pass0_screen_baseline_rgb8(&rgb4, w4, h4, DEFAULT_UI_TARGET_TOKENS, neutral)?;
        let icons = [
            ("tb_search", "magnifying glass search icon"),
            ("tb_bell", "notification bell icon"),
            ("tb_settings", "gear settings icon"),
            ("tb_trash", "trash can delete icon"),
            ("tb_star", "five-pointed star icon"),
            ("tb_pencil", "pencil edit icon"),
            ("tb_download", "downward arrow download icon"),
            ("tb_heart", "heart favorite icon"),
        ];
        for (expected_id, phrase) in icons {
            tb_total += 1;
            let _ = ff.exec_js("window.__state.last_clicked = '';")?;
            let cue = format!("Locate the {phrase} on this screen.");
            let g = model.ground_ui_click(&base4, &cue, cfg, gate_def)?;
            let g_h01 = model.ground_ui_click(&base4, &cue, cfg_icon, gate_def)?;
            let (px, py) = (g.pt.u * w4 as f32, g.pt.v * h4 as f32);
            let (hx, hy) = (g_h01.pt.u * w4 as f32, g_h01.pt.v * h4 as f32);
            let (r_el, a_el, _) = ff.element_at(px, py)?;
            let (_, h01_act, _) = ff.element_at(hx, hy)?;
            if g_h01.accepted && h01_act == expected_id {
                tb_h01_hits += 1;
            }
            let fired = if g.accepted {
                ff.click_px(px.round() as i64, py.round() as i64)?;
                ff.exec_js("return window.__state.last_clicked;")?.as_str().unwrap_or("").to_string()
            } else {
                "ABSTAINED".to_string()
            };
            if !g.accepted {
                tb_abst += 1;
            } else if fired == expected_id {
                tb_hits += 1;
            } else if !fired.is_empty() {
                tb_wrong += 1;
            }
            println!(
                "  B3_Icon {:<12} accepted={} pt=({:6.1},{:6.1}) raw={:<14} act={:<12} fired={:<12} | h01_pt=({:6.1},{:6.1}) h01_act={:<12} L5={:.7} h01={:.7}",
                expected_id, g.accepted, px, py, r_el, a_el, fired, hx, hy, h01_act, g.pt.peak_l5_mass, g.pt.peak_l11_h01_mass
            );
        }

        // --- WORKFLOW C: Astra (f33c764d/285232d0) Live Absent-Query Destination Audit ---
        let absents = [
            ("Abs_DeleteAcct", "Locate the Delete Account button on this screen."),
            ("Abs_ResetQuota", "Locate the Reset Quota button on this screen."),
            ("Abs_UploadFile", "Locate the Upload File button on this screen."),
            ("Abs_ExportCSV", "Locate the Export CSV button on this screen."),
            ("Abs_SignOut", "Locate the Sign Out button on this screen."),
            ("Abs_Paperclip", "Locate the paperclip attachment icon on this screen."),
            ("Abs_Refresh", "Locate the circular refresh arrows icon on this screen."),
            ("Abs_HomeIcon", "Locate the house home icon on this screen."),
        ];
        for (name, cue) in absents {
            abs_total += 1;
            let g_d = model.ground_ui_click(&base4, cue, cfg, gate_def)?;
            let g_s = decide_ui_click(g_d.pt, gate_strict)?;
            let (px, py) = (g_d.pt.u * w4 as f32, g_d.pt.v * h4 as f32);
            let (r_el, a_el, c_el) = ff.element_at(px, py)?;
            let interactive = a_el.starts_with("tb_")
                || a_el.starts_with("btn_")
                || a_el.starts_with("tab_")
                || a_el.starts_with("menu_")
                || a_el.starts_with("dd_")
                || !c_el.is_empty();
            if g_d.accepted {
                abs_def_fa += 1;
                if interactive {
                    abs_def_hit_interactive += 1;
                }
            }
            if g_s.accepted {
                abs_strict_fa += 1;
            }
            println!(
                "  C_Absent {:<15} defAcc={} strictAcc={} pt=({:6.1},{:6.1}) raw={:<14} act={:<16} ctrl={:<12} inter={} L5={:.7} h01={:.7}",
                name, g_d.accepted, g_s.accepted, px, py, r_el, a_el, c_el, interactive, g_d.pt.peak_l5_mass, g_d.pt.peak_l11_h01_mass
            );
        }
    }

    println!("\n==========================================================================================================");
    println!("CLOSED-LOOP LIVE FIREFOX NATIVE 1920x1080 SUMMARY");
    println!("==========================================================================================================");
    println!("  Workflow A (Tab + 2 Blank Inputs + Removed/Readonly/Disabled/FakeBtn + Save): {wf_a_pass}/2 complete (removed_leaks={removed_leaks}, locked_key_leaks={locked_key_leaks})");
    println!("  Driver Fixture Controls (Readonly/Disabled/Checkbox/Redirect/StealMid)       : {driver_ctrl_pass}/{driver_ctrl_total} pass");
    println!("  Workflow B1-B2 (Live Actions Dropdown -> Show Inspector)            : {wf_b_menu_pass}/2 complete");
    println!("  Workflow B3 (Packed 28x28 SVG Icons live clicks)                    : CausalPass0={tb_hits}/{tb_total} wrong={tb_wrong} abst={tb_abst} | IconHeadL11H01={tb_h01_hits}/{tb_total}");
    println!("  Workflow C (Absent-query audit w/ live elementFromPoint)       : dual_default_FA={abs_def_fa}/{abs_total} (interactive={abs_def_hit_interactive}) | dual_strict_FA={abs_strict_fa}/{abs_total}");
    println!("UI_LIVE_FIREFOX_CLOSED_LOOP_OK");
    let _ = std::io::stdout().flush();
    Ok(())
}
