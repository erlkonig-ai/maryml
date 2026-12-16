//! Goal `63ce11db`: Causal Sharp-vs-Box4x4-Degraded Glyph Detail Isolation, Separate `L5`/`L11_h01` Peak & Fixed-Slot Scores,
//! and Tile-Phase-Preserving Row-0 Padding Control (`Pisib f1581582`, `Astra 573bb074`/`e12cb11f`, `Sol 9a163f51`/`31181167`).
//!
//! Pure-Rust live headless Firefox `1920x1080` screenshots (`MiniModel::open_pass0_only`, zero sampled tokens)
//! across `Both_UD / Both_DU / OnlyUp / OnlyDown` x `LIGHT / DARK` x `6` matched queries on 3 `10 px/patch` arms:
//! 1. `Sharp_4x` (`180x60` @ `y=28..88` -> `720x240`, grid `(6, 18)`): native Firefox pixels.
//! 2. `Glyph4x4` (identical `180x60` @ `y=28..88` -> `(6, 18)` grid, identical borders & neighbours): ONLY the inner
//!    `16x16` `<svg>` rect of arrow buttons (`tb_upload` / `tb_download`, never `tb_heart` or `28x28` borders) is
//!    box-averaged `4x4` (`16x16 -> 4x4`, touching all 256/256 SVG pixels) and bilinear-upscaled back to `16x16`;
//!    NOT claimed equivalent to native 1x raster (`Sol 31181167`). Audits exact `OnlyUp` vs `OnlyDown` 4x4 cell diffs.
//! 3. `Pad4x` (`180x100` @ `y=8..108` -> `720x400`, grid `(10, 18)`): exact `Sol 31181167` tile-phase-preserving
//!    +2-row vertical shift (`28 - 8 = 20 = 2 * 10 px/tile`), moving toolbar buttons from rows 1..3 to rows 3..5.
//!
//! Computes combined `CausalPass0` centroid, exact separate `L5` & `L11_h01` global peak `(x, y)` + DOM target,
//! AND fixed-cell local `L5` / `L11_h01` maxima on slot 6 and slot 7 (`Astra e12cb11f`) in ONE Pass-0 call per query.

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

    fn expected_id(self, is_up: bool) -> Option<&'static str> {
        match (self, is_up) {
            (Self::BothUd | Self::BothDu, true) => Some("tb_upload"),
            (Self::BothUd | Self::BothDu, false) => Some("tb_download"),
            (Self::OnlyUp, true) => Some("tb_upload"),
            (Self::OnlyUp, false) => None,
            (Self::OnlyDown, true) => None,
            (Self::OnlyDown, false) => Some("tb_download"),
        }
    }

    fn opposite_id(self, is_up: bool) -> Option<&'static str> {
        match (self, is_up) {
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
<title>Arrow Detail Control</title>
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
    <p style="color:{muted};font-size:16px;">Toolbar arrow detail isolation bench.</p>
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

    fn svg_rect_of(&mut self, id: &str) -> Result<[i64; 4]> {
        let v = self.exec_js(&format!(
            "const r = document.querySelector('#{id} svg').getBoundingClientRect(); \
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

fn crop_rgb8(rgb: &[u8], w: usize, x0: usize, y0: usize, cw: usize, ch: usize) -> Vec<u8> {
    let mut out = vec![0u8; cw * ch * 3];
    for dy in 0..ch {
        let src_off = ((y0 + dy) * w + x0) * 3;
        let dst_off = dy * cw * 3;
        out[dst_off..dst_off + cw * 3].copy_from_slice(&rgb[src_off..src_off + cw * 3]);
    }
    out
}

/// Exact area-box downsample (`rw x rh -> dw x dh`, averaging every source pixel covering each cell,
/// so 100% of SVG pixels participate — Sol `31181167`).
fn box_downsample_rgb8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    for dy in 0..dh {
        let y0 = (dy * sh) / dh;
        let y1 = (((dy + 1) * sh) / dh).max(y0 + 1).min(sh);
        for dx in 0..dw {
            let x0 = (dx * sw) / dw;
            let x1 = (((dx + 1) * sw) / dw).max(x0 + 1).min(sw);
            let mut sum = [0u64; 3];
            let mut cnt = 0u64;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let off = (sy * sw + sx) * 3;
                    sum[0] += src[off] as u64;
                    sum[1] += src[off + 1] as u64;
                    sum[2] += src[off + 2] as u64;
                    cnt += 1;
                }
            }
            let doff = (dy * dw + dx) * 3;
            for c in 0..3 {
                out[doff + c] = ((sum[c] + cnt / 2) / cnt) as u8;
            }
        }
    }
    out
}

/// Degrade ONLY the given arrow `<svg>` rects inside `crop` by 4x4 box-averaging (e.g. 16x16 -> 4x4 -> 16x16),
/// leaving button borders, neighbours (including `tb_heart`), and every outside pixel byte-identical.
/// Returns `(degraded_crop, in_diff_px, out_diff_px, pooled_4x4_cells_per_rect)`.
fn degrade_svg_rects_box4x4(
    crop: &[u8],
    cx0: usize,
    cy0: usize,
    cw: usize,
    ch: usize,
    rects: &[[i64; 4]],
) -> Result<(Vec<u8>, usize, usize, Vec<Vec<u8>>)> {
    let mut out = crop.to_vec();
    let mut pooled = Vec::with_capacity(rects.len());
    for r in rects {
        let rx0 = (r[0] as usize).saturating_sub(cx0).min(cw);
        let ry0 = (r[1] as usize).saturating_sub(cy0).min(ch);
        let rx1 = (r[2] as usize).saturating_sub(cx0).min(cw);
        let ry1 = (r[3] as usize).saturating_sub(cy0).min(ch);
        let rw = rx1.saturating_sub(rx0);
        let rh = ry1.saturating_sub(ry0);
        if rw == 0 || rh == 0 {
            pooled.push(Vec::new());
            continue;
        }
        let patch = crop_rgb8(crop, cw, rx0, ry0, rw, rh);
        let dw = (rw / 4).max(1);
        let dh = (rh / 4).max(1);
        let small = box_downsample_rgb8(&patch, rw, rh, dw, dh);
        let blurred = resize_rgb8_bilinear(&small, dw, dh, rw, rh)?;
        for dy in 0..rh {
            let src_off = dy * rw * 3;
            let dst_off = ((ry0 + dy) * cw + rx0) * 3;
            out[dst_off..dst_off + rw * 3].copy_from_slice(&blurred[src_off..src_off + rw * 3]);
        }
        pooled.push(small);
    }
    let mut in_diff = 0usize;
    let mut out_diff = 0usize;
    for y in 0..ch {
        for x in 0..cw {
            let off = (y * cw + x) * 3;
            if out[off..off + 3] != crop[off..off + 3] {
                let vx = (cx0 + x) as i64;
                let vy = (cy0 + y) as i64;
                let inside = rects.iter().any(|r| vx >= r[0] && vx < r[2] && vy >= r[1] && vy < r[3]);
                if inside { in_diff += 1; } else { out_diff += 1; }
            }
        }
    }
    Ok((out, in_diff, out_diff, pooled))
}

/// Argmax patch centre `(u, v)` and max value on an already-aligned map.
fn peak_uv_and_val(aligned: &[f32], grid: (usize, usize)) -> (f32, f32, f32) {
    let (rows, cols) = grid;
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in aligned.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    let r = best_i / cols;
    let c = best_i % cols;
    ((c as f32 + 0.5) / cols as f32, (r as f32 + 0.5) / rows as f32, best_v)
}

/// Fixed-cell local maximum of an aligned map over all grid cells whose centres fall inside `rect`
/// (`Astra e12cb11f`: read the exact same fixed cells across images).
fn fixed_rect_max(
    aligned: &[f32],
    grid: (usize, usize),
    ox: f32,
    oy: f32,
    aw: f32,
    ah: f32,
    rect: [i64; 4],
) -> (f32, usize) {
    let (rows, cols) = grid;
    let mut best = 0.0f32;
    let mut count = 0usize;
    for r in 0..rows {
        let cy = oy + ((r as f32 + 0.5) / rows as f32) * ah;
        if cy < rect[1] as f32 || cy >= rect[3] as f32 {
            continue;
        }
        for c in 0..cols {
            let cx = ox + ((c as f32 + 0.5) / cols as f32) * aw;
            if cx >= rect[0] as f32 && cx < rect[2] as f32 {
                best = best.max(aligned[r * cols + c]);
                count += 1;
            }
        }
    }
    (best, count)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("MARY_PILE").ok()).ok_or_else(|| anyhow!("pass --pile"))?);
    let profile_dir = PathBuf::from(arg(&args, "--profile-dir").unwrap_or_else(|| "/tmp/ff-arrow-detail-prof".into()));
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

    let _cuda_warmup = burn::tensor::Tensor::<burn::backend::Cuda, 1>::zeros([1], &Default::default());
    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);

    let srv = LocalHttpServer::start()?;
    let mut ff = Marionette::launch(profile_dir, 28323)?;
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

    let (cx0, cy0, cw, ch) = (196usize, 28usize, 180usize, 60usize);
    // Exact tile-phase-preserving +2-row shift (Sol 31181167: 28 - 8 = 20 = 2 * 10 px/tile)
    let (px0, py0, pw, ph) = (196usize, 8usize, 180usize, 100usize);

    // Tallies for Dir_* (explicit geometric) and Sem/Btn (non-geometric) across Sharp_4x / Glyph4x4 / Pad4x
    let mut dir_both_hit = [0usize; 3];
    let mut dir_both_opp = [0usize; 3];
    let mut dir_abs_str = [0usize; 3];
    let mut sb_both_hit = [0usize; 3];
    let mut sb_both_row0 = [0usize; 3];
    let mut sb_single_row0 = [0usize; 3];
    let mut l5_cell0_overrides = [0usize; 3];

    for (theme_name, dark) in [("LIGHT", false), ("DARK", true)] {
        println!("\n==================================================================================================================================");
        println!("ARROW DETAIL ISOLATION (Sharp_4x vs Glyph4x4 [4x4 box-avg arrow SVG only] vs Pad4x [y=8..108, phase-preserved +2 rows]): {theme_name}");
        println!("==================================================================================================================================");

        let mut only_up_sharp: Option<Vec<u8>> = None;
        let mut only_up_pool: Option<Vec<u8>> = None;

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
            let svg6 = ff.svg_rect_of(s6_id)?;
            let svg7 = ff.svg_rect_of(s7_id)?;
            let (rgb, w, h) = ff.screenshot_rgb8()?;
            ensure!(vw == 1920 && vh == 1080 && w == 1920 && h == 1080);

            let crop_sharp = crop_rgb8(&rgb, w, cx0, cy0, cw, ch);
            let deg_rects: Vec<[i64; 4]> = match layout {
                Layout::BothUd | Layout::BothDu => vec![svg6, svg7],
                Layout::OnlyUp | Layout::OnlyDown => vec![svg6],
            };
            let (crop_deg, in_diff, out_diff, pooled) =
                degrade_svg_rects_box4x4(&crop_sharp, cx0, cy0, cw, ch, &deg_rects)?;
            ensure!(out_diff == 0, "degradation leaked outside arrow SVG rects: {out_diff}");
            let crop_pad = crop_rgb8(&rgb, w, px0, py0, pw, ph);

            if matches!(layout, Layout::OnlyUp) {
                only_up_sharp = Some(crop_sharp.clone());
                only_up_pool = Some(pooled[0].clone());
            } else if matches!(layout, Layout::OnlyDown) {
                if let (Some(up_s), Some(up_p)) = (&only_up_sharp, &only_up_pool) {
                    let sharp_diff_px = up_s
                        .chunks_exact(3)
                        .zip(crop_sharp.chunks_exact(3))
                        .filter(|(a, b)| a != b)
                        .count();
                    let dn_p = &pooled[0];
                    let total_cells = up_p.len() / 3;
                    let mut diff_cells = 0usize;
                    let mut max_ch_diff = 0u8;
                    for (a, b) in up_p.chunks_exact(3).zip(dn_p.chunks_exact(3)) {
                        if a != b {
                            diff_cells += 1;
                            for c in 0..3 {
                                max_ch_diff = max_ch_diff.max(a[c].abs_diff(b[c]));
                            }
                        }
                    }
                    println!(
                        "  PAIR_AUDIT {theme_name} OnlyUp vs OnlyDown: sharp_diff={sharp_diff_px}px | Glyph4x4 pooled_cell_diff={diff_cells}/{total_cells} (max_rgb_diff={max_ch_diff})"
                    );
                }
            }

            let up_sharp = resize_rgb8_bilinear(&crop_sharp, cw, ch, cw * 2, ch * 2)?;
            let up_deg = resize_rgb8_bilinear(&crop_deg, cw, ch, cw * 2, ch * 2)?;
            let up_pad = resize_rgb8_bilinear(&crop_pad, pw, ph, pw * 2, ph * 2)?;

            let b_sharp = model.pass0_screen_baseline_rgb8(&up_sharp, cw * 2, ch * 2, DEFAULT_UI_TARGET_TOKENS, neutral)?;
            let b_deg = model.pass0_screen_baseline_rgb8(&up_deg, cw * 2, ch * 2, DEFAULT_UI_TARGET_TOKENS, neutral)?;
            let b_pad = model.pass0_screen_baseline_rgb8(&up_pad, pw * 2, ph * 2, DEFAULT_UI_TARGET_TOKENS, neutral)?;

            println!(
                "  LAYOUT {:<8} s6={s6_id}{r6:?} svg6={svg6:?} s7={s7_id}{r7:?} deg_audit=(in={in_diff}px,out={out_diff}px,rects={}) grids: sharp={:?} glyph={:?} pad={:?}",
                layout.tag(), deg_rects.len(), b_sharp.grid, b_deg.grid, b_pad.grid
            );

            let arms = [
                ("Sharp", &b_sharp, cx0 as f32, cy0 as f32, cw as f32, ch as f32),
                ("G4x4 ", &b_deg, cx0 as f32, cy0 as f32, cw as f32, ch as f32),
                ("Pad4x", &b_pad, px0 as f32, py0 as f32, pw as f32, ph as f32),
            ];

            for (qname, is_up, cue) in queries {
                let exp = layout.expected_id(is_up);
                let opp = layout.opposite_id(is_up);
                let is_dir = qname.starts_with("Dir_");
                let is_both = matches!(layout, Layout::BothUd | Layout::BothDu);
                let mut parts = Vec::new();
                for (a_idx, &(aname, base, ox, oy, aw, ah)) in arms.iter().enumerate() {
                    let (l5, l11, h01, l17) = model.pass0_maps_with_baseline(base, cue)?;
                    let pt = readout_pass0_visits_with_head(
                        &l5, &l11, &l17, Some(&h01),
                        Some((&base.l5_map, &base.l11_map, &base.l17_map)),
                        Some(&base.l11_h01_map),
                        base.grid,
                        Some((base.image_width, base.image_height, base.tile_px)),
                        cfg,
                    )?;
                    let g_d = decide_ui_click(pt, gate_def)?;
                    let g_s = decide_ui_click(pt, gate_strict)?;
                    let (x, y) = (ox + pt.u * aw, oy + pt.v * ah);
                    let act = ff.element_at(x, y)?;

                    // Exact separate L5 and h01 delta-peak locations (Astra 573bb074)
                    // + fixed-cell local maxima on slot 6 (and slot 7) (Astra e12cb11f)
                    let l5_d = neutral_subtract_map(&l5, &base.l5_map)?;
                    let h01_d = neutral_subtract_map(&h01, &base.l11_h01_map)?;
                    let l5_sh = shift_causal_lag_1(&l5_d);
                    let h01_sh = shift_causal_lag_1(&h01_d);
                    let (u5, v5, l5_sh_max) = peak_uv_and_val(&l5_sh, base.grid);
                    let (uh, vh, _h01_sh_max) = peak_uv_and_val(&h01_sh, base.grid);
                    let act5 = ff.element_at(ox + u5 * aw, oy + v5 * ah)?;
                    let acth = ff.element_at(ox + uh * aw, oy + vh * ah)?;
                    let c0_flag = if l5_d[0] > l5_sh_max + 1e-7 {
                        l5_cell0_overrides[a_idx] += 1;
                        "!"
                    } else {
                        ""
                    };
                    let (s6_l5, s6_n) = fixed_rect_max(&l5_sh, base.grid, ox, oy, aw, ah, r6);
                    let (s6_h01, _) = fixed_rect_max(&h01_sh, base.grid, ox, oy, aw, ah, r6);
                    let (s7_l5, _) = fixed_rect_max(&l5_sh, base.grid, ox, oy, aw, ah, r7);
                    let (s7_h01, _) = fixed_rect_max(&h01_sh, base.grid, ox, oy, aw, ah, r7);
                    ensure!(s6_n > 0, "no grid cells inside slot6 rect {r6:?}");

                    if is_dir {
                        if is_both {
                            if g_d.accepted && exp == Some(act.as_str()) { dir_both_hit[a_idx] += 1; }
                            if g_d.accepted && opp == Some(act.as_str()) { dir_both_opp[a_idx] += 1; }
                        } else if exp.is_none() && g_s.accepted {
                            dir_abs_str[a_idx] += 1;
                        }
                    } else {
                        let in_row0 = (y - oy) < 10.5;
                        if is_both {
                            if g_d.accepted && exp == Some(act.as_str()) { sb_both_hit[a_idx] += 1; }
                            if in_row0 { sb_both_row0[a_idx] += 1; }
                        } else if in_row0 {
                            sb_single_row0[a_idx] += 1;
                        }
                    }

                    parts.push(format!(
                        "{aname}:({:5.1},{:4.1}) {:<11} ds={}{} L5={:.6}{c0_flag}[{:<11}] h01={:.6}[{:<11}] s6=({:.5},{:.4}) s7=({:.5},{:.4})",
                        x, y, act, g_d.accepted as u8, g_s.accepted as u8,
                        pt.peak_l5_mass, act5, pt.peak_l11_h01_mass, acth,
                        s6_l5, s6_h01, s7_l5, s7_h01
                    ));
                }
                println!("    {qname:<6} exp={:<11} | {}", exp.unwrap_or("ABSENT"), parts.join(" | "));
            }
        }
    }

    println!("\n==================================================================================================================================");
    println!("ARROW DETAIL ISOLATION SUMMARY (Sharp_4x vs Glyph4x4 vs Pad4x [y=8..108])");
    println!("==================================================================================================================================");
    println!("  Dir_* Both (8 q)    : Sharp={}/8 (opp={}) | Glyph4x4={}/8 (opp={}) | Pad4x={}/8 (opp={})",
        dir_both_hit[0], dir_both_opp[0], dir_both_hit[1], dir_both_opp[1], dir_both_hit[2], dir_both_opp[2]);
    println!("  Dir_* Absent strFA  : Sharp={}/4 | Glyph4x4={}/4 | Pad4x={}/4",
        dir_abs_str[0], dir_abs_str[1], dir_abs_str[2]);
    println!("  Sem/Btn Both hits   : Sharp={}/16 | Glyph4x4={}/16 | Pad4x={}/16",
        sb_both_hit[0], sb_both_hit[1], sb_both_hit[2]);
    println!("  Sem/Btn crop row-0  : Sharp Both={}/16 Single={}/16 | Glyph4x4 Both={}/16 Single={}/16 | Pad4x Both={}/16 Single={}/16",
        sb_both_row0[0], sb_single_row0[0], sb_both_row0[1], sb_single_row0[1], sb_both_row0[2], sb_single_row0[2]);
    println!("  L5 raw cell-0 > sh  : Sharp={} | Glyph4x4={} | Pad4x={}",
        l5_cell0_overrides[0], l5_cell0_overrides[1], l5_cell0_overrides[2]);
    println!("UI_ARROW_DETAIL_ISOLATION_OK");
    let _ = std::io::stdout().flush();
    Ok(())
}
