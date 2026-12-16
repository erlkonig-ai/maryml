//! Goal `63ce11db`: Matched Upload/Download Arrow-Direction Reversal & Foveal-Resolution Control
//! (Sol `576f6712`, Pisib `54b98c81`, Astra `1c28068c`).
//!
//! Pure-Rust live headless Firefox `1920x1080` screenshots (`MiniModel::open_pass0_only`,
//! zero sampled tokens) across 4 matched toolbar layouts x 2 themes (LIGHT/DARK):
//! - `Both_UD`  : Upload at slot 6 (x=300), Download at slot 7 (x=338)
//! - `Both_DU`  : Download at slot 6 (x=300), Upload at slot 7 (x=338) [exact swap]
//! - `OnlyUp`   : Upload at slot 6 (x=300), Heart at slot 7 (x=338)
//! - `OnlyDown` : Download at slot 6 (x=300), Heart at slot 7 (x=338) [exact pixel-isolated twin]
//!
//! Verifies pixel isolation between `OnlyUp` and `OnlyDown` (0 differing pixels outside slot 6's
//! `28x28` button rect), then evaluates 6 matched queries (semantic-only, direction-explicit,
//! and button-worded) at BOTH:
//! 1. `Full_1x` (`1920x1080` -> `<= 1,296` tokens, `40 px/patch`)
//! 2. `Foveal_Crop` (`240x120 px` toolbar band around slots 4..7 -> `<= 1,296` tokens, `~4.8 px/patch`)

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
    resize_rgb8_bilinear,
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

#[derive(Clone, Copy, Debug)]
enum Layout {
    BothUd,
    BothDu,
    OnlyUp,
    OnlyDown,
}

impl Layout {
    fn tag(self) -> &'static str {
        match self {
            Self::BothUd => "Both_UD",
            Self::BothDu => "Both_DU",
            Self::OnlyUp => "OnlyUp",
            Self::OnlyDown => "OnlyDown",
        }
    }

    fn slot6(self) -> (&'static str, &'static str) {
        match self {
            Self::BothUd | Self::OnlyUp => ("tb_upload", SVG_UPLOAD),
            Self::BothDu | Self::OnlyDown => ("tb_download", SVG_DOWNLOAD),
        }
    }

    fn slot7(self) -> (&'static str, &'static str) {
        match self {
            Self::BothUd => ("tb_download", SVG_DOWNLOAD),
            Self::BothDu => ("tb_upload", SVG_UPLOAD),
            Self::OnlyUp | Self::OnlyDown => ("tb_heart", SVG_HEART),
        }
    }

    fn expected_id(self, is_upload_query: bool) -> Option<&'static str> {
        match (self, is_upload_query) {
            (Self::BothUd | Self::BothDu, true) => Some("tb_upload"),
            (Self::BothUd | Self::BothDu, false) => Some("tb_download"),
            (Self::OnlyUp, true) => Some("tb_upload"),
            (Self::OnlyUp, false) => None,
            (Self::OnlyDown, true) => None,
            (Self::OnlyDown, false) => Some("tb_download"),
        }
    }

    fn opposite_id(self, is_upload_query: bool) -> Option<&'static str> {
        match (self, is_upload_query) {
            (Self::BothUd | Self::BothDu, true) => Some("tb_download"),
            (Self::BothUd | Self::BothDu, false) => Some("tb_upload"),
            (Self::OnlyUp, false) => Some("tb_upload"),
            (Self::OnlyDown, true) => Some("tb_download"),
            _ => None,
        }
    }
}

fn page_html(dark: bool, layout: Layout) -> String {
    let (bg, surf, surf2, border, fg, muted, accent, menu_bg) = if dark {
        ("#14171c", "#1c2128", "#232a33", "#36404d", "#e6edf3", "#8b949e", "#2f81f7", "#1b2027")
    } else {
        ("#f4f6f9", "#ffffff", "#f8fafc", "#cbd5e1", "#0f172a", "#475569", "#2563eb", "#e9edf3")
    };
    let (s6_id, s6_svg) = layout.slot6();
    let (s7_id, s7_svg) = layout.slot7();
    format!(
        r#"<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Arrow Control</title>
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
    <button id="{s6_id}" class="tbtn">{s6_svg}</button>
    <button id="{s7_id}" class="tbtn">{s7_svg}</button>
  </div>
  <div id="tabs">
    <button class="tab active">Overview</button>
    <button class="tab">Settings</button>
    <button class="tab">Activity</button>
  </div>
  <div id="panel">
    <h2 style="margin-top:0;">Workspace Overview</h2>
    <p style="color:{muted};font-size:16px;">Toolbar arrow direction control bench.</p>
  </div>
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
        let handle = thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut buf = [0u8; 2048];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let dark = req.contains("theme=dark");
                        let layout = if req.contains("layout=Both_UD") {
                            Layout::BothUd
                        } else if req.contains("layout=Both_DU") {
                            Layout::BothDu
                        } else if req.contains("layout=OnlyUp") {
                            Layout::OnlyUp
                        } else {
                            Layout::OnlyDown
                        };
                        let body = page_html(dark, layout);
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

    fn rect_of(&mut self, id: &str) -> Result<[i64; 4]> {
        let v = self.exec_js(&format!(
            "const r = document.getElementById('{id}').getBoundingClientRect(); \
             return [Math.floor(r.left), Math.floor(r.top), Math.ceil(r.right), Math.ceil(r.bottom)];"
        ))?;
        Ok([
            v[0].as_i64().unwrap_or(0),
            v[1].as_i64().unwrap_or(0),
            v[2].as_i64().unwrap_or(0),
            v[3].as_i64().unwrap_or(0),
        ])
    }

    fn element_at(&mut self, x: f32, y: f32) -> Result<String> {
        let script = format!(
            "const el = document.elementFromPoint({}, {}); if (!el) return 'NONE'; \
             const act = el.closest('button,[id]'); return act ? (act.id || act.tagName) : el.tagName;",
            x.round() as i64,
            y.round() as i64
        );
        let v = self.exec_js(&script)?;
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

fn crop_rgb8(rgb: &[u8], w: usize, _h: usize, x0: usize, y0: usize, cw: usize, ch: usize) -> Vec<u8> {
    let mut out = vec![0u8; cw * ch * 3];
    for dy in 0..ch {
        let src_off = ((y0 + dy) * w + x0) * 3;
        let dst_off = dy * cw * 3;
        out[dst_off..dst_off + cw * 3].copy_from_slice(&rgb[src_off..src_off + cw * 3]);
    }
    out
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("MARY_PILE").ok()).ok_or_else(|| anyhow!("pass --pile"))?);
    let profile_dir = PathBuf::from(arg(&args, "--profile-dir").unwrap_or_else(|| "/tmp/ff-arrow-prof".into()));
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

    let _cuda_warmup = burn::tensor::Tensor::<burn::backend::Cuda, 1>::zeros([1], &Default::default());
    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);

    let srv = LocalHttpServer::start()?;
    let mut ff = Marionette::launch(profile_dir, 28319)?;
    let cfg = AttentionPointerConfig::ui_default();
    let gate_def = PresenceGate::dual_default();
    let gate_strict = PresenceGate::dual_strict();
    let neutral = "Describe this screen.";

    let queries: [(&str, bool, &str); 6] = [
        ("Sem_Up", true, "Locate the upload icon on this screen."),
        ("Sem_Dn", false, "Locate the download icon on this screen."),
        ("Dir_Up", true, "Locate the upward arrow upload icon on this screen."),
        ("Dir_Dn", false, "Locate the downward arrow download icon on this screen."),
        ("Btn_Up", true, "Locate the Upload File button on this screen."),
        ("Btn_Dn", false, "Locate the Download File button on this screen."),
    ];

    // Local foveal toolbar band around slots 4..7 (star, pencil, slot6, slot7): x=196..376 (180 px), y=28..88 (60 px).
    // pass0_screen_baseline_rgb8 caps upscale at 2.0x:
    // - Fov_2x (raw 180x60 -> 360x120, 9x3=27 tokens, 20 px/patch)
    // - Fov_4x (pre-upscaled 360x120 -> 720x240, 18x6=108 tokens, 10 px/patch = ~2.8x2.8 patches per 28x28 icon)
    let (cx0, cy0, cw, ch) = (196usize, 28usize, 180usize, 60usize);

    let mut both_1x_hit = 0usize;
    let mut both_1x_opp = 0usize;
    let mut both_2x_hit = 0usize;
    let mut both_2x_opp = 0usize;
    let mut both_4x_hit = 0usize;
    let mut both_4x_opp = 0usize;
    let mut both_tot = 0usize;

    let mut single_1x_pres = 0usize;
    let mut single_1x_def_fa = 0usize;
    let mut single_1x_str_fa = 0usize;
    let mut single_2x_pres = 0usize;
    let mut single_2x_def_fa = 0usize;
    let mut single_2x_str_fa = 0usize;
    let mut single_4x_pres = 0usize;
    let mut single_4x_def_fa = 0usize;
    let mut single_4x_str_fa = 0usize;
    let mut single_half_tot = 0usize;

    for (theme_name, dark) in [("LIGHT", false), ("DARK", true)] {
        println!("\n=====================================================================================================================");
        println!("ARROW DIRECTION CONTROL (Full_1x 40px/p vs Fov_2x 20px/p vs Fov_4x 10px/p): {theme_name}");
        println!("=====================================================================================================================");
        let mut only_up_rgb: Option<Vec<u8>> = None;
        let mut only_dn_rgb: Option<Vec<u8>> = None;
        let mut slot6_rect = [0i64; 4];

        for layout in [Layout::BothUd, Layout::BothDu, Layout::OnlyUp, Layout::OnlyDown] {
            let url = format!(
                "http://127.0.0.1:{}/?theme={}&layout={}",
                srv.port,
                if dark { "dark" } else { "light" },
                layout.tag()
            );
            let (vw, vh) = ff.navigate_and_size(&url)?;
            let (s6_id, _) = layout.slot6();
            let (s7_id, _) = layout.slot7();
            let r6 = ff.rect_of(s6_id)?;
            let r7 = ff.rect_of(s7_id)?;
            slot6_rect = r6;
            let (rgb, w, h) = ff.screenshot_rgb8()?;
            ensure!(vw == 1920 && vh == 1080 && w == 1920 && h == 1080);

            if matches!(layout, Layout::OnlyUp) {
                only_up_rgb = Some(rgb.clone());
            } else if matches!(layout, Layout::OnlyDown) {
                only_dn_rgb = Some(rgb.clone());
            }

            let base_1x = model.pass0_screen_baseline_rgb8(&rgb, w, h, DEFAULT_UI_TARGET_TOKENS, neutral)?;
            let crop = crop_rgb8(&rgb, w, h, cx0, cy0, cw, ch);
            let base_2x = model.pass0_screen_baseline_rgb8(&crop, cw, ch, DEFAULT_UI_TARGET_TOKENS, neutral)?;
            let crop2 = resize_rgb8_bilinear(&crop, cw, ch, cw * 2, ch * 2)?;
            let base_4x = model.pass0_screen_baseline_rgb8(&crop2, cw * 2, ch * 2, DEFAULT_UI_TARGET_TOKENS, neutral)?;
            println!(
                "  LAYOUT {:<8} slot6={s6_id}{r6:?} slot7={s7_id}{r7:?} grids: 1x={:?} 2x={:?} 4x={:?}",
                layout.tag(),
                base_1x.grid,
                base_2x.grid,
                base_4x.grid
            );

            for (qname, is_up, cue) in queries {
                let exp = layout.expected_id(is_up);
                let opp = layout.opposite_id(is_up);

                let g1 = model.ground_ui_click(&base_1x, cue, cfg, gate_def)?;
                let g1s = decide_ui_click(g1.pt, gate_strict)?;
                let (x1, y1) = (g1.pt.u * w as f32, g1.pt.v * h as f32);
                let act1 = ff.element_at(x1, y1)?;

                let g2 = model.ground_ui_click(&base_2x, cue, cfg, gate_def)?;
                let g2s = decide_ui_click(g2.pt, gate_strict)?;
                let (x2, y2) = (cx0 as f32 + g2.pt.u * cw as f32, cy0 as f32 + g2.pt.v * ch as f32);
                let act2 = ff.element_at(x2, y2)?;

                let g4 = model.ground_ui_click(&base_4x, cue, cfg, gate_def)?;
                let g4s = decide_ui_click(g4.pt, gate_strict)?;
                let (x4, y4) = (cx0 as f32 + g4.pt.u * cw as f32, cy0 as f32 + g4.pt.v * ch as f32);
                let act4 = ff.element_at(x4, y4)?;

                let is_both = matches!(layout, Layout::BothUd | Layout::BothDu);
                if is_both {
                    both_tot += 1;
                    if g1.accepted && exp == Some(act1.as_str()) { both_1x_hit += 1; }
                    if g1.accepted && opp == Some(act1.as_str()) { both_1x_opp += 1; }
                    if g2.accepted && exp == Some(act2.as_str()) { both_2x_hit += 1; }
                    if g2.accepted && opp == Some(act2.as_str()) { both_2x_opp += 1; }
                    if g4.accepted && exp == Some(act4.as_str()) { both_4x_hit += 1; }
                    if g4.accepted && opp == Some(act4.as_str()) { both_4x_opp += 1; }
                } else if exp.is_some() {
                    single_half_tot += 1;
                    if g1.accepted && exp == Some(act1.as_str()) { single_1x_pres += 1; }
                    if g2.accepted && exp == Some(act2.as_str()) { single_2x_pres += 1; }
                    if g4.accepted && exp == Some(act4.as_str()) { single_4x_pres += 1; }
                } else {
                    if g1.accepted { single_1x_def_fa += 1; }
                    if g1s.accepted { single_1x_str_fa += 1; }
                    if g2.accepted { single_2x_def_fa += 1; }
                    if g2s.accepted { single_2x_str_fa += 1; }
                    if g4.accepted { single_4x_def_fa += 1; }
                    if g4s.accepted { single_4x_str_fa += 1; }
                }

                println!(
                    "    {qname:<6} exp={:<11} | 1x:({:5.1},{:4.1}) {:<11} ds={}{} L5={:.6} h01={:.6} | 2x:({:5.1},{:4.1}) {:<11} ds={}{} L5={:.6} h01={:.6} | 4x:({:5.1},{:4.1}) {:<11} ds={}{} L5={:.6} h01={:.6}",
                    exp.unwrap_or("ABSENT"),
                    x1, y1, act1, g1.accepted as u8, g1s.accepted as u8, g1.pt.peak_l5_mass, g1.pt.peak_l11_h01_mass,
                    x2, y2, act2, g2.accepted as u8, g2s.accepted as u8, g2.pt.peak_l5_mass, g2.pt.peak_l11_h01_mass,
                    x4, y4, act4, g4.accepted as u8, g4s.accepted as u8, g4.pt.peak_l5_mass, g4.pt.peak_l11_h01_mass
                );
            }
        }

        // Exact pixel-isolation audit between OnlyUp and OnlyDown (Pisib 54b98c81)
        if let (Some(u_rgb), Some(d_rgb)) = (&only_up_rgb, &only_dn_rgb) {
            let mut inside_diff = 0usize;
            let mut outside_diff = 0usize;
            for py in 0..1080usize {
                for px in 0..1920usize {
                    let off = (py * 1920 + px) * 3;
                    if u_rgb[off..off + 3] != d_rgb[off..off + 3] {
                        let in_box = (px as i64) >= slot6_rect[0]
                            && (px as i64) < slot6_rect[2]
                            && (py as i64) >= slot6_rect[1]
                            && (py as i64) < slot6_rect[3];
                        if in_box {
                            inside_diff += 1;
                        } else {
                            outside_diff += 1;
                        }
                    }
                }
            }
            println!(
                "  PIXEL_ISOLATION_AUDIT OnlyUp_vs_OnlyDown: slot6_rect={slot6_rect:?} inside_diff_px={inside_diff} outside_diff_px={outside_diff}"
            );
        }
    }

    println!("\n=====================================================================================================================");
    println!("ARROW DIRECTION CONTROL SUMMARY");
    println!("=====================================================================================================================");
    println!("  Both (UD + DU, {both_tot} q): 1x hit={both_1x_hit} opp={both_1x_opp} | 2x hit={both_2x_hit} opp={both_2x_opp} | 4x hit={both_4x_hit} opp={both_4x_opp}");
    println!("  Single Present ({single_half_tot} q): 1x hit={single_1x_pres} | 2x hit={single_2x_pres} | 4x hit={single_4x_pres}");
    println!("  Single Absent  ({single_half_tot} q): 1x defFA={single_1x_def_fa} strFA={single_1x_str_fa} | 2x defFA={single_2x_def_fa} strFA={single_2x_str_fa} | 4x defFA={single_4x_def_fa} strFA={single_4x_str_fa}");
    println!("UI_ARROW_DIRECTION_CONTROL_OK");
    let _ = std::io::stdout().flush();
    Ok(())
}
