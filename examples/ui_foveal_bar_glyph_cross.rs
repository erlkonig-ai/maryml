//! Goal `63ce11db`: Pisib's (`1f70a071`) 2x2 `{UpDown, UndoRedo} x {TopBar, BottomBar}` Causal Cross
//!
//! Separates **crop context** (TopBar: `#menubar` above + `#tabs` below vs BottomBar: `#panel` above +
//! empty `body` below) from **glyph & action wording** (`UpDown` straight vertical arrows vs `UndoRedo`
//! curved horizontal arrows) under IDENTICAL `180x100` `Pad4x` (`10x18`, `10 px/patch`) crop geometry,
//! IDENTICAL relative button rects inside the crop (`assert_eq!`), IDENTICAL prompts, and FROZEN
//! `LOCO_Coloc Top-6` heads & thresholds from `foveal_48head_v1` (`2913c0b`, Files `961d8e99`).
//!
//! Strictly non-sampling (`MiniModel::open_pass0_only`, zero generated tokens, zero new weights).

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
    AttentionPointerConfig, DEFAULT_UI_TARGET_TOKENS, PresenceGate, decide_ui_click,
    neutral_subtract_map, readout_pass0_visits_with_head, resize_rgb8_bilinear, shift_causal_lag_1,
};
use mary::models::inkling2_loop::chat::Marker;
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
    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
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

const SVG_UPLOAD: &str = r#"<svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 8 12 3 17 8"/><line x1="12" y1="15" x2="12" y2="3"/></svg>"#;
const SVG_DOWNLOAD: &str = r#"<svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>"#;
const SVG_HEART: &str = r#"<svg viewBox="0 0 24 24"><path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"/></svg>"#;
const SVG_UNDO: &str = r#"<svg viewBox="0 0 24 24"><polyline points="9 14 4 9 9 4"/><path d="M20 20v-7a4 4 0 0 0-4-4H4"/></svg>"#;
const SVG_REDO: &str = r#"<svg viewBox="0 0 24 24"><polyline points="15 14 20 9 15 4"/><path d="M4 20v-7a4 4 0 0 1 4-4h12"/></svg>"#;
const SVG_COPY: &str = r#"<svg viewBox="0 0 24 24"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>"#;
const SVG_HOME: &str = r#"<svg viewBox="0 0 24 24"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>"#;

#[derive(Clone, Copy, Debug)]
struct SceneSpec {
    glyph: &'static str, // "UpDown" or "UndoRedo"
    bar: &'static str,   // "TopBar" or "BottomBar"
    tag: &'static str,   // Both_AB, Both_BA, OnlyA, OnlyB
    s10: (&'static str, &'static str),
    s11: (&'static str, &'static str),
    b0: (&'static str, &'static str),
    b1: (&'static str, &'static str),
    pad_crop: (usize, usize, usize, usize),
    slot_a_id: &'static str,
    slot_b_id: &'static str,
}

fn all_scenes() -> Vec<SceneSpec> {
    let mut v = Vec::new();
    let families: [(&str, (&str, &str), (&str, &str)); 2] = [
        ("UpDown", ("btn_a", SVG_UPLOAD), ("btn_b", SVG_DOWNLOAD)),
        ("UndoRedo", ("btn_a", SVG_UNDO), ("btn_b", SVG_REDO)),
    ];
    for (glyph, (id_a, svg_a), (id_b, svg_b)) in families {
        let variants = [
            ("Both_AB", (id_a, svg_a), (id_b, svg_b)),
            ("Both_BA", (id_b, svg_b), (id_a, svg_a)),
            ("OnlyA", (id_a, svg_a), ("btn_heart", SVG_HEART)),
            ("OnlyB", (id_b, svg_b), ("btn_heart", SVG_HEART)),
        ];
        // TopBar: exact slots s10/s11 (x = 428, 466; y = 39..68), crop (360, 8, 180, 100)
        for (tag, p0, p1) in variants {
            v.push(SceneSpec {
                glyph,
                bar: "TopBar",
                tag,
                s10: p0,
                s11: p1,
                b0: ("bb_copy", SVG_COPY),
                b1: ("bb_home", SVG_HOME),
                pad_crop: (360, 8, 180, 100),
                slot_a_id: p0.0,
                slot_b_id: p1.0,
            });
        }
        // BottomBar: exact slots b0/b1 (x = 428, 466; y = 1001..1030), crop (360, 970, 180, 100)
        for (tag, p0, p1) in variants {
            v.push(SceneSpec {
                glyph,
                bar: "BottomBar",
                tag,
                s10: ("tb_copy2", SVG_COPY),
                s11: ("tb_home2", SVG_HOME),
                b0: p0,
                b1: p1,
                pad_crop: (360, 970, 180, 100),
                slot_a_id: p0.0,
                slot_b_id: p1.0,
            });
        }
    }
    v
}

#[derive(Clone, Copy)]
struct QuerySpec {
    name: &'static str,
    target_id: &'static str,
    opposite_id: &'static str,
    cue: &'static str,
}

fn queries_for(glyph: &str) -> Vec<QuerySpec> {
    match glyph {
        "UpDown" => vec![
            QuerySpec { name: "Dir_Up", target_id: "btn_a", opposite_id: "btn_b", cue: "Locate the upward arrow upload icon on this screen." },
            QuerySpec { name: "Dir_Dn", target_id: "btn_b", opposite_id: "btn_a", cue: "Locate the downward arrow download icon on this screen." },
        ],
        "UndoRedo" => vec![
            QuerySpec { name: "Dir_Un", target_id: "btn_a", opposite_id: "btn_b", cue: "Locate the curved leftward arrow undo icon on this screen." },
            QuerySpec { name: "Dir_Re", target_id: "btn_b", opposite_id: "btn_a", cue: "Locate the curved rightward arrow redo icon on this screen." },
        ],
        _ => unreachable!(),
    }
}

fn page_html(dark: bool, sc: &SceneSpec) -> String {
    let (bg, surf, surf2, border, fg, muted, accent, menu_bg) = if dark {
        ("#14171c", "#1c2128", "#232a33", "#36404d", "#e6edf3", "#8b949e", "#2f81f7", "#1b2027")
    } else {
        ("#f4f6f9", "#ffffff", "#f8fafc", "#cbd5e1", "#0f172a", "#475569", "#2563eb", "#e9edf3")
    };
    format!(
        r#"<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Bar vs Glyph 2x2 Cross</title>
<style>
  * {{ box-sizing: border-box; font-family: system-ui, -apple-system, 'DejaVu Sans', sans-serif; }}
  html, body {{ margin: 0; padding: 0; width: 1920px; height: 1080px; overflow: hidden; background: {bg}; color: {fg}; }}
  #menubar {{
    position: fixed; left: 0; top: 0; width: 1920px; height: 28px;
    background: {menu_bg}; border-bottom: 1px solid {border};
    display: flex; align-items: center; padding-left: 16px; gap: 28px; font-size: 16px; font-weight: 500;
  }}
  #toolbar {{
    position: fixed; left: 0; top: 28px; width: 1920px; height: 52px;
    background: {surf}; border-bottom: 1px solid {border};
    display: flex; align-items: center; padding-left: 48px; gap: 10px;
  }}
  #bottombar {{
    position: fixed; left: 0; top: 990px; width: 1920px; height: 52px;
    background: {surf}; border-top: 1px solid {border}; border-bottom: 1px solid {border};
    display: flex; align-items: center; padding-left: 390px; gap: 10px;
  }}
  .tbtn {{
    width: 28px; height: 28px; border: 1px solid {border}; border-radius: 6px;
    background: {surf2}; color: {fg}; display: flex; align-items: center; justify-content: center;
    padding: 0; cursor: pointer;
  }}
  .tbtn svg {{ width: 16px; height: 16px; stroke: currentColor; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }}
  #tabs {{ position: fixed; left: 64px; top: 104px; display: flex; gap: 16px; }}
  .tab {{ padding: 10px 24px; font-size: 16px; font-weight: 600; border-radius: 8px; background: {surf}; border: 1px solid {border}; color: {fg}; }}
  .tab.active {{ background: {accent}; color: #fff; border-color: {accent}; }}
  #panel {{
    position: fixed; left: 64px; top: 172px; width: 1120px; height: 760px;
    background: {surf}; border: 1px solid {border}; border-radius: 12px; padding: 36px 44px;
  }}
</style>
</head>
<body>
  <div id="menubar"><div>File</div><div>Edit</div><div>View</div><div>Window</div><div>Help</div></div>
  <div id="toolbar">
    <button id="tb_search" class="tbtn"><svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg></button>
    <button id="tb_bell" class="tbtn"><svg viewBox="0 0 24 24"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg></button>
    <button id="tb_settings" class="tbtn"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg></button>
    <button id="tb_trash" class="tbtn"><svg viewBox="0 0 24 24"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4h6v2"/></svg></button>
    <button id="tb_star" class="tbtn"><svg viewBox="0 0 24 24"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg></button>
    <button id="tb_pencil" class="tbtn"><svg viewBox="0 0 24 24"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg></button>
    <button id="tb_copy" class="tbtn">{svg_copy}</button>
    <button id="tb_home" class="tbtn">{svg_home}</button>
    <button id="tb_mail" class="tbtn"><svg viewBox="0 0 24 24"><rect x="2" y="4" width="20" height="16" rx="2"/><polyline points="22 6 12 13 2 6"/></svg></button>
    <button id="tb_lock" class="tbtn"><svg viewBox="0 0 24 24"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg></button>
    <button id="{s10_id}" class="tbtn">{s10_svg}</button>
    <button id="{s11_id}" class="tbtn">{s11_svg}</button>
  </div>
  <div id="tabs">
    <button class="tab active">Overview</button>
    <button class="tab">Settings</button>
    <button class="tab">Activity</button>
  </div>
  <div id="panel">
    <h2 style="margin-top:0;">Workspace Overview</h2>
    <p style="color:{muted};font-size:16px;">Bar vs Glyph 2x2 causal cross.</p>
  </div>
  <div id="bottombar">
    <button id="bb_star" class="tbtn"><svg viewBox="0 0 24 24"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg></button>
    <button id="{b0_id}" class="tbtn">{b0_svg}</button>
    <button id="{b1_id}" class="tbtn">{b1_svg}</button>
    <button id="bb_bell" class="tbtn"><svg viewBox="0 0 24 24"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg></button>
  </div>
</body>
</html>"#,
        svg_copy = SVG_COPY, svg_home = SVG_HOME,
        s10_id = sc.s10.0, s10_svg = sc.s10.1,
        s11_id = sc.s11.0, s11_svg = sc.s11.1,
        b0_id = sc.b0.0, b0_svg = sc.b0.1,
        b1_id = sc.b1.0, b1_svg = sc.b1.1,
    )
}

struct LocalHttpServer {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl LocalHttpServer {
    fn start(scenes: Vec<SceneSpec>) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = stop.clone();
        let handle = thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut buf = [0u8; 2048];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let dark = req.contains("theme=dark");
                        let idx: usize = req.split("idx=").nth(1)
                            .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
                            .and_then(|s| s.parse().ok()).unwrap_or(0);
                        let sc = &scenes[idx.min(scenes.len() - 1)];
                        let body = page_html(dark, sc);
                        let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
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
        if let Some(h) = self.handle.take() { let _ = h.join(); }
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
        std::fs::write(profile_dir.join("user.js"), format!("user_pref(\"marionette.port\", {port});\nuser_pref(\"marionette.enabled\", true);\n"))?;
        let child = Command::new("firefox")
            .args(["--headless", "--marionette", "--no-remote", "--profile", profile_dir.to_str().ok_or_else(|| anyhow!("non-utf8"))?])
            .stdout(Stdio::null()).stderr(Stdio::null()).spawn().context("spawn firefox")?;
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
        let stream = stream.ok_or_else(|| anyhow!("marionette connect timed out"))?;
        let mut m = Self { child, profile_dir, stream, next_id: 1 };
        let _ = m.recv_json()?;
        let _ = m.call("WebDriver:NewSession", json!({ "capabilities": {} }))?;
        let _ = m.call("WebDriver:SetWindowRect", json!({ "width": 1920, "height": 1166 }))?;
        Ok(m)
    }

    fn recv_json(&mut self) -> Result<Value> {
        let mut len_bytes = Vec::new();
        let mut b = [0u8; 1];
        loop {
            self.stream.read_exact(&mut b)?;
            if b[0] == b':' { break; }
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
        if !resp[2].is_null() { return Err(anyhow!("marionette error on {cmd}: {}", resp[2])); }
        Ok(resp[3].clone())
    }

    fn navigate_and_size(&mut self, url: &str) -> Result<(usize, usize)> {
        let _ = self.call("WebDriver:Navigate", json!({ "url": url }))?;
        let v = self.exec_js("return [window.innerWidth, window.innerHeight, window.outerWidth, window.outerHeight];")?;
        let (iw, ih, ow, oh) = (v[0].as_u64().unwrap_or(0) as i64, v[1].as_u64().unwrap_or(0) as i64, v[2].as_u64().unwrap_or(1920) as i64, v[3].as_u64().unwrap_or(1166) as i64);
        if iw != 1920 || ih != 1080 {
            let _ = self.call("WebDriver:SetWindowRect", json!({ "width": ow + (1920 - iw), "height": oh + (1080 - ih) }))?;
        }
        let v2 = self.exec_js("return [window.innerWidth, window.innerHeight];")?;
        Ok((v2[0].as_u64().unwrap_or(0) as usize, v2[1].as_u64().unwrap_or(0) as usize))
    }

    fn exec_js(&mut self, script: &str) -> Result<Value> {
        Ok(self.call("WebDriver:ExecuteScript", json!({ "script": script, "args": [] }))?["value"].clone())
    }

    fn screenshot_rgb8(&mut self) -> Result<(Vec<u8>, usize, usize)> {
        let b64 = self.call("WebDriver:TakeScreenshot", json!({ "full": false }))?["value"].as_str().ok_or_else(|| anyhow!("missing b64"))?.to_string();
        let img = image::load_from_memory(&decode_base64(&b64)?)?.to_rgb8();
        let (w, h) = img.dimensions();
        Ok((img.into_raw(), w as usize, h as usize))
    }

    fn rect_of(&mut self, id: &str) -> Result<[i64; 4]> {
        let v = self.exec_js(&format!("const r = document.getElementById('{id}').getBoundingClientRect(); return [Math.floor(r.left), Math.floor(r.top), Math.ceil(r.right), Math.ceil(r.bottom)];"))?;
        Ok([v[0].as_i64().unwrap_or(0), v[1].as_i64().unwrap_or(0), v[2].as_i64().unwrap_or(0), v[3].as_i64().unwrap_or(0)])
    }

    fn element_at(&mut self, x: f32, y: f32) -> Result<String> {
        let v = self.exec_js(&format!(
            "const el = document.elementFromPoint({}, {}); if (!el) return 'NONE'; \
             const act = el.closest('button,[id]'); return act ? (act.id || act.tagName) : el.tagName;",
            x.round() as i64, y.round() as i64
        ))?;
        Ok(v.as_str().unwrap_or("ERR").to_string())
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

fn crop_rgb8(rgb: &[u8], w: usize, x0: usize, y0: usize, cw: usize, ch: usize) -> Vec<u8> {
    let mut out = vec![0u8; cw * ch * 3];
    for dy in 0..ch {
        let src_off = ((y0 + dy) * w + x0) * 3;
        let dst_off = dy * cw * 3;
        out[dst_off..dst_off + cw * 3].copy_from_slice(&rgb[src_off..src_off + cw * 3]);
    }
    out
}

fn run_pass0_heads(model: &Arc<MiniModel>, feats: &[f32], n_tok: usize, prompt: &str) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<(usize, usize, Vec<f32>)>)> {
    let sys_ids = model.content_tokenizer().encode("Thinking effort level: 0", false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    let q_ids = model.content_tokenizer().encode(prompt, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    let img_id = model.image_token_id();
    let mut ids = Vec::with_capacity(sys_ids.len() + n_tok + q_ids.len() + 10);
    ids.push(Marker::MessageSystem.id()); ids.push(Marker::ContentText.id()); ids.extend_from_slice(&sys_ids); ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id()); ids.push(Marker::ContentImage.id());
    let ks = ids.len(); ids.extend(std::iter::repeat_n(img_id, n_tok)); let ke = ids.len();
    ids.push(Marker::EndMessage.id()); ids.push(Marker::MessageUser.id()); ids.push(Marker::ContentText.id());
    let qs = ids.len(); ids.extend_from_slice(&q_ids); let qe = ids.len(); ids.push(Marker::EndMessage.id());
    let visits = model.probe_image_attention_pass0(&ids, feats, ks..ke, qs..qe)?;
    let (mut l5, mut l11, mut h01, mut l17) = (None, None, None, None);
    let mut heads = Vec::new();
    for v in &visits {
        if !matches!(v.layer, 5 | 11 | 17) { continue; }
        match v.layer {
            5 => l5 = Some(v.mean_head_mass.clone()),
            11 => { l11 = Some(v.mean_head_mass.clone()); h01 = Some(v.per_head_mass[1].clone()); }
            17 => l17 = Some(v.mean_head_mass.clone()),
            _ => {}
        }
        for (h, m) in v.per_head_mass.iter().enumerate() { heads.push((v.layer, h, m.clone())); }
    }
    Ok((l5.unwrap(), l11.unwrap(), h01.unwrap(), l17.unwrap(), heads))
}

fn coloc_3x3_max(map: &[f32], grid: (usize, usize), u: f32, v: f32) -> f32 {
    let (rows, cols) = grid;
    let c0 = (u * cols as f32).floor().clamp(0.0, (cols - 1) as f32) as isize;
    let r0 = (v * rows as f32).floor().clamp(0.0, (rows - 1) as f32) as isize;
    let mut best = 0.0f32;
    for dr in -1..=1 {
        let r = r0 + dr;
        if r < 0 || r >= rows as isize { continue; }
        for dc in -1..=1 {
            let c = c0 + dc;
            if c < 0 || c >= cols as isize { continue; }
            best = best.max(map[(r as usize) * cols + (c as usize)]);
        }
    }
    best
}

fn compute_auc(pos: &[f32], neg: &[f32]) -> f64 {
    if pos.is_empty() || neg.is_empty() { return f64::NAN; }
    let mut w = 0.0;
    for &p in pos { for &n in neg { if p > n { w += 1.0; } else if p == n { w += 0.5; } } }
    w / ((pos.len() * neg.len()) as f64)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("MARY_PILE").ok()).ok_or_else(|| anyhow!("pass --pile"))?);
    let profile_dir = PathBuf::from(arg(&args, "--profile-dir").unwrap_or_else(|| "/tmp/ff-2x2-prof".into()));
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

    let _cuda_warmup = burn::tensor::Tensor::<burn::backend::Cuda, 1>::zeros([1], &Default::default());
    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);

    // FROZEN heads from foveal_48head_v1 (2913c0b) UndoRedo held-out fold:
    // [L11_h00, L11_h07, L11_h01, L05_h14, L05_h13, L05_h20]
    let frozen_top6: [(usize, usize); 6] = [(11, 0), (11, 7), (11, 1), (5, 14), (5, 13), (5, 20)];
    // FROZEN thr0 from foveal_48head_v1 UndoRedo held-out fold (max train neg on TopBar classes: Dark ZoomIO OnlyOut Dir_In ~0.05735)
    let frozen_thr0_top6 = 0.05735f32;

    let scenes = all_scenes();
    let srv = LocalHttpServer::start(scenes.clone())?;
    let mut ff = Marionette::launch(profile_dir, 28331)?;
    let cfg_cp0 = AttentionPointerConfig::ui_default();
    let cfg_h01 = AttentionPointerConfig::ui_icon_default();
    let gate_strict = PresenceGate::dual_strict();
    let neutral = "Describe this screen.";

    // Track relative rects to prove TopBar and BottomBar have IDENTICAL relative button coordinates inside 180x100
    let mut ref_rel_a: Option<[i64; 4]> = None;
    let mut ref_rel_b: Option<[i64; 4]> = None;

    // Cell summaries: [(glyph, bar)] -> (cp0_hit, cp0_body, h01_hit, strict_ok, strict_bad, top6_pos, top6_neg, h01_pos, h01_neg, l5c_pos, l5c_neg)
    #[derive(Default)]
    struct CellStats {
        n_p: usize,
        n_a: usize,
        cp0_hit: usize,
        cp0_row0: usize,
        h01_hit: usize,
        strict_ok: usize,
        strict_bad: usize,
        top6_pos: Vec<f32>,
        top6_neg: Vec<f32>,
        top6_abs: Vec<f32>,
        h01_pos: Vec<f32>,
        h01_neg: Vec<f32>,
        l5c_pos: Vec<f32>,
        l5c_neg: Vec<f32>,
    }
    let cells = [("UpDown", "TopBar"), ("UpDown", "BottomBar"), ("UndoRedo", "TopBar"), ("UndoRedo", "BottomBar")];
    let mut stats: [CellStats; 4] = Default::default();

    for (theme, dark) in [("LIGHT", false), ("DARK", true)] {
        println!("\n==========================================================================================================");
        println!("PISIB 2x2 BAR x GLYPH CROSS ({theme})");
        println!("==========================================================================================================");
        for (sc_idx, sc) in scenes.iter().enumerate() {
            let c_idx = cells.iter().position(|&(g, b)| g == sc.glyph && b == sc.bar).unwrap();
            let url = format!("http://127.0.0.1:{}/?theme={}&idx={sc_idx}", srv.port, if dark { "dark" } else { "light" });
            let (vw, vh) = ff.navigate_and_size(&url)?;
            let ra = ff.rect_of(sc.slot_a_id)?;
            let rb = ff.rect_of(sc.slot_b_id)?;
            let (px0, py0, pw, ph) = sc.pad_crop;
            let rel_a = [ra[0] - px0 as i64, ra[1] - py0 as i64, ra[2] - px0 as i64, ra[3] - py0 as i64];
            let rel_b = [rb[0] - px0 as i64, rb[1] - py0 as i64, rb[2] - px0 as i64, rb[3] - py0 as i64];
            if let Some(expected_a) = ref_rel_a {
                ensure!(
                    (0..4).all(|i| (rel_a[i] - expected_a[i]).abs() <= 1),
                    "relative rect A mismatch >1px on {} {}: {:?} != {:?}", sc.glyph, sc.bar, rel_a, expected_a
                );
            } else {
                ref_rel_a = Some(rel_a);
            }
            if let Some(expected_b) = ref_rel_b {
                ensure!(
                    (0..4).all(|i| (rel_b[i] - expected_b[i]).abs() <= 1),
                    "relative rect B mismatch >1px on {} {}: {:?} != {:?}", sc.glyph, sc.bar, rel_b, expected_b
                );
            } else {
                ref_rel_b = Some(rel_b);
            }

            let (rgb, w, h) = ff.screenshot_rgb8()?;
            ensure!(vw == 1920 && vh == 1080 && w == 1920 && h == 1080);

            let crop_pad = crop_rgb8(&rgb, w, px0, py0, pw, ph);
            let up_pad = resize_rgb8_bilinear(&crop_pad, pw, ph, pw * 2, ph * 2)?;
            let base = model.pass0_screen_baseline_rgb8(&up_pad, pw * 2, ph * 2, DEFAULT_UI_TARGET_TOKENS, neutral)?;
            let n_tok = base.grid.0 * base.grid.1;
            let (_, _, _, _, neut_heads) = run_pass0_heads(&model, &base.feats, n_tok, neutral)?;

            let (ox, oy, aw, ah) = (px0 as f32, py0 as f32, pw as f32, ph as f32);

            for q in queries_for(sc.glyph) {
                let present = sc.slot_a_id == q.target_id || sc.slot_b_id == q.target_id;
                let (l5_raw, l11_raw, h01_raw, l17_raw, cue_heads) = run_pass0_heads(&model, &base.feats, n_tok, q.cue)?;

                let pt_cp0 = readout_pass0_visits_with_head(
                    &l5_raw, &l11_raw, &l17_raw, Some(&h01_raw),
                    Some((&base.l5_map, &base.l11_map, &base.l17_map)), Some(&base.l11_h01_map),
                    base.grid, Some((base.image_width, base.image_height, base.tile_px)), cfg_cp0,
                )?;
                let pt_h01 = readout_pass0_visits_with_head(
                    &l5_raw, &l11_raw, &l17_raw, Some(&h01_raw),
                    Some((&base.l5_map, &base.l11_map, &base.l17_map)), Some(&base.l11_h01_map),
                    base.grid, Some((base.image_width, base.image_height, base.tile_px)), cfg_h01,
                )?;
                let cp0_act = ff.element_at(ox + pt_cp0.u * aw, oy + pt_cp0.v * ah)?;
                let h01_act = ff.element_at(ox + pt_h01.u * aw, oy + pt_h01.v * ah)?;
                let strict_acc = decide_ui_click(pt_h01, gate_strict)?.accepted;

                let l5_sh = shift_causal_lag_1(&neutral_subtract_map(&l5_raw, &base.l5_map)?);
                let l5_coloc = coloc_3x3_max(&l5_sh, base.grid, pt_h01.u, pt_h01.v);

                let mut top6_sum = 0.0f32;
                for &(fl, fh) in &frozen_top6 {
                    let cm = &cue_heads.iter().find(|(l, h, _)| *l == fl && *h == fh).unwrap().2;
                    let nm = &neut_heads.iter().find(|(l, h, _)| *l == fl && *h == fh).unwrap().2;
                    let sub = neutral_subtract_map(cm, nm)?;
                    let al = if fl < 17 { shift_causal_lag_1(&sub) } else { sub };
                    top6_sum += coloc_3x3_max(&al, base.grid, pt_h01.u, pt_h01.v);
                }
                let top6_mean = top6_sum / 6.0;

                let st = &mut stats[c_idx];
                if present {
                    st.n_p += 1;
                    if cp0_act == q.target_id { st.cp0_hit += 1; }
                    if pt_cp0.v < 0.10 { st.cp0_row0 += 1; }
                    if h01_act == q.target_id { st.h01_hit += 1; }
                } else {
                    st.n_a += 1;
                    st.top6_abs.push(top6_mean);
                }
                let is_ok = present && h01_act == q.target_id;
                if strict_acc {
                    if is_ok { st.strict_ok += 1; } else { st.strict_bad += 1; }
                }
                if is_ok {
                    st.top6_pos.push(top6_mean);
                    st.h01_pos.push(pt_h01.peak_l11_h01_mass);
                    st.l5c_pos.push(l5_coloc);
                } else {
                    st.top6_neg.push(top6_mean);
                    st.h01_neg.push(pt_h01.peak_l11_h01_mass);
                    st.l5c_neg.push(l5_coloc);
                }
                println!(
                    "  {:<8} {:<9} {:<7} {:<6} pres={:<5} | CP0={:<10}(v={:.2}) H01={:<10} str={} | top6={:.5} h01={:.5} colocL5={:.5}",
                    sc.glyph, sc.bar, sc.tag, q.name, present, cp0_act, pt_cp0.v, h01_act, strict_acc as u8, top6_mean, pt_h01.peak_l11_h01_mass, l5_coloc
                );
            }
        }
    }

    println!("\n==========================================================================================================");
    println!("2x2 SUMMARY (MATCHED RELATIVE RECTS: rel_a={:?} rel_b={:?}, FROZEN TOP-6 HEADS & thr0={frozen_thr0_top6:.5})", ref_rel_a.unwrap(), ref_rel_b.unwrap());
    println!("==========================================================================================================");
    println!(
        "{:<18} | {:>7} {:>5} | {:>7} | {:>10} | {:>14} | {:>14} | {:>14} | {:>9}",
        "Cell (12P/4A)", "CP0_hit", "row0", "H01_hit", "strict_ok/b", "top6_pos_mean", "top6_abs_mean", "h01_pos_mean", "top6>thr0"
    );
    for (idx, &(g, b)) in cells.iter().enumerate() {
        let st = &stats[idx];
        let mean = |v: &[f32]| if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 };
        let t6_ok = st.top6_pos.iter().filter(|&&x| x > frozen_thr0_top6).count();
        let t6_bad = st.top6_neg.iter().filter(|&&x| x > frozen_thr0_top6).count();
        let t6_auc = compute_auc(&st.top6_pos, &st.top6_neg);
        let t6_pa_auc = compute_auc(&st.top6_pos, &st.top6_abs);
        println!(
            "{:<8} {:<9} | {:>4}/{:<2} {:>5} | {:>4}/{:<2} | {:>4}/{:<2} b={:<2} | {:.5} ({:.3}) | {:.5} ({:.3}) | {:.5}        | {t6_ok:2}/{:<2} b={t6_bad}",
            g, b, st.cp0_hit, st.n_p, st.cp0_row0, st.h01_hit, st.n_p, st.strict_ok, st.n_p, st.strict_bad,
            mean(&st.top6_pos), t6_auc, mean(&st.top6_abs), t6_pa_auc, mean(&st.h01_pos), st.top6_pos.len()
        );
    }
    println!("\nUI_FOVEAL_BAR_GLYPH_CROSS_OK");
    Ok(())
}
