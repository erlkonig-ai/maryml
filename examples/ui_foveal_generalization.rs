//! Goal `63ce11db`: Held-Out Generalization of `Pad4x` + Explicit Geometric Wording + Untouched `dual_strict`
//! (`Pisib 513c68f3`, `Astra 79168eb3`, `Sol e84f7483`).
//!
//! Pure-Rust live headless Firefox `1920x1080` screenshots (`MiniModel::open_pass0_only`, zero sampled tokens)
//! testing the EXACT untouched `Pad4x` (`180x100` -> `720x400`, `(10, 18)` = `10 px/patch`, +2-row pad above buttons)
//! + untouched `PresenceGate::dual_strict()` recipe against `Full_1x` (`40 px/patch`) across 4 controls x 2 themes:
//! 1. `DnFixed` (`Pisib 513c68f3`): Download fixed in slot 5 while Upload swaps with Heart across slots 6 & 7.
//! 2. `BackFwd`: Held-out horizontal arrow pair (`<-` vs `->`) at new top-toolbar x-slots (`x ~ 428, 466`).
//! 3. `ZoomIO`: Held-out magnifying-glass `+` vs `-` pair (differing ONLY by the vertical `+` stroke) at `x ~ 428, 466`.
//! 4. `UndoRedo`: Held-out curved arrow pair (`Undo` vs `Redo`) in a DIFFERENT vertical region (bottom bar `y = 990..1042`,
//!    padded `y = 970..1070`).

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

const SVG_BACK: &str = r#"<svg viewBox="0 0 24 24"><line x1="19" y1="12" x2="5" y2="12"/><polyline points="12 19 5 12 12 5"/></svg>"#;
const SVG_FWD: &str = r#"<svg viewBox="0 0 24 24"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>"#;

const SVG_ZOOM_IN: &str = r#"<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="8" y1="11" x2="14" y2="11"/><line x1="11" y1="8" x2="11" y2="14"/></svg>"#;
const SVG_ZOOM_OUT: &str = r#"<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="8" y1="11" x2="14" y2="11"/></svg>"#;

const SVG_UNDO: &str = r#"<svg viewBox="0 0 24 24"><polyline points="9 14 4 9 9 4"/><path d="M20 20v-7a4 4 0 0 0-4-4H4"/></svg>"#;
const SVG_REDO: &str = r#"<svg viewBox="0 0 24 24"><polyline points="15 14 20 9 15 4"/><path d="M4 20v-7a4 4 0 0 1 4-4h12"/></svg>"#;

#[derive(Clone, Copy, Debug)]
struct SceneSpec {
    suite: &'static str,
    tag: &'static str,
    // Top slots 5, 6, 7 (Control A) or slots 10, 11 (Controls B, C) or bottom bar slots (Control D)
    s5: (&'static str, &'static str),
    s6: (&'static str, &'static str),
    s7: (&'static str, &'static str),
    s10: (&'static str, &'static str),
    s11: (&'static str, &'static str),
    b0: (&'static str, &'static str),
    b1: (&'static str, &'static str),
    pad_crop: (usize, usize, usize, usize),
    slot_a_id: &'static str,
    slot_b_id: &'static str,
    is_both: bool,
}

const SVG_PENCIL: &str = r#"<svg viewBox="0 0 24 24"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>"#;
const SVG_COPY: &str = r#"<svg viewBox="0 0 24 24"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>"#;
const SVG_HOME: &str = r#"<svg viewBox="0 0 24 24"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>"#;

fn default_scene(suite: &'static str, tag: &'static str, pad_crop: (usize, usize, usize, usize), slot_a_id: &'static str, slot_b_id: &'static str, is_both: bool) -> SceneSpec {
    SceneSpec {
        suite,
        tag,
        s5: ("tb_pencil", SVG_PENCIL),
        s6: ("tb_copy", SVG_COPY),
        s7: ("tb_home", SVG_HOME),
        s10: ("tb_copy2", SVG_COPY),
        s11: ("tb_home2", SVG_HOME),
        b0: ("bb_copy", SVG_COPY),
        b1: ("bb_home", SVG_HOME),
        pad_crop,
        slot_a_id,
        slot_b_id,
        is_both,
    }
}

fn all_scenes() -> Vec<SceneSpec> {
    let mut v = Vec::new();
    // Control A: Pisib 513c68f3 — Download fixed in slot 5, Upload swaps with Heart across slots 6 & 7
    let mut a1 = default_scene("DnFixed", "Dn_Up_Heart", (196, 8, 180, 100), "tb_upload", "tb_heart", false);
    a1.s5 = ("tb_download", SVG_DOWNLOAD);
    a1.s6 = ("tb_upload", SVG_UPLOAD);
    a1.s7 = ("tb_heart", SVG_HEART);
    v.push(a1);

    let mut a2 = default_scene("DnFixed", "Dn_Heart_Up", (196, 8, 180, 100), "tb_heart", "tb_upload", false);
    a2.s5 = ("tb_download", SVG_DOWNLOAD);
    a2.s6 = ("tb_heart", SVG_HEART);
    a2.s7 = ("tb_upload", SVG_UPLOAD);
    v.push(a2);

    // Control B: Back / Forward at top toolbar slots 10 & 11 (x = 428, 466), crop (360, 8, 180, 100)
    for (tag, s10, s11, is_both) in [
        ("Both_BF", ("tb_back", SVG_BACK), ("tb_fwd", SVG_FWD), true),
        ("Both_FB", ("tb_fwd", SVG_FWD), ("tb_back", SVG_BACK), true),
        ("OnlyBack", ("tb_back", SVG_BACK), ("tb_heart", SVG_HEART), false),
        ("OnlyFwd", ("tb_fwd", SVG_FWD), ("tb_heart", SVG_HEART), false),
    ] {
        let mut s = default_scene("BackFwd", tag, (360, 8, 180, 100), s10.0, s11.0, is_both);
        s.s10 = s10;
        s.s11 = s11;
        v.push(s);
    }

    // Control C: Zoom In (+) / Zoom Out (-) at top toolbar slots 10 & 11 (x = 428, 466), crop (360, 8, 180, 100)
    for (tag, s10, s11, is_both) in [
        ("Both_IO", ("tb_zoom_in", SVG_ZOOM_IN), ("tb_zoom_out", SVG_ZOOM_OUT), true),
        ("Both_OI", ("tb_zoom_out", SVG_ZOOM_OUT), ("tb_zoom_in", SVG_ZOOM_IN), true),
        ("OnlyIn", ("tb_zoom_in", SVG_ZOOM_IN), ("tb_heart", SVG_HEART), false),
        ("OnlyOut", ("tb_zoom_out", SVG_ZOOM_OUT), ("tb_heart", SVG_HEART), false),
    ] {
        let mut s = default_scene("ZoomIO", tag, (360, 8, 180, 100), s10.0, s11.0, is_both);
        s.s10 = s10;
        s.s11 = s11;
        v.push(s);
    }

    // Control D: Undo / Redo on bottom bar (y = 990..1042, buttons at y = 1001..1030), crop (360, 970, 180, 100)
    for (tag, b0, b1, is_both) in [
        ("Both_UR", ("bb_undo", SVG_UNDO), ("bb_redo", SVG_REDO), true),
        ("Both_RU", ("bb_redo", SVG_REDO), ("bb_undo", SVG_UNDO), true),
        ("OnlyUndo", ("bb_undo", SVG_UNDO), ("bb_heart", SVG_HEART), false),
        ("OnlyRedo", ("bb_redo", SVG_REDO), ("bb_heart", SVG_HEART), false),
    ] {
        let mut s = default_scene("UndoRedo", tag, (360, 970, 180, 100), b0.0, b1.0, is_both);
        s.b0 = b0;
        s.b1 = b1;
        v.push(s);
    }
    v
}

#[derive(Clone, Copy)]
struct QuerySpec {
    name: &'static str,
    is_dir: bool,
    target_id: &'static str,
    opposite_id: &'static str,
    cue: &'static str,
}

fn queries_for(suite: &str) -> Vec<QuerySpec> {
    match suite {
        "DnFixed" => vec![
            QuerySpec { name: "Dir_Up", is_dir: true, target_id: "tb_upload", opposite_id: "tb_download", cue: "Locate the upward arrow upload icon on this screen." },
            QuerySpec { name: "Sem_Up", is_dir: false, target_id: "tb_upload", opposite_id: "tb_download", cue: "Locate the upload icon on this screen." },
            QuerySpec { name: "Btn_Up", is_dir: false, target_id: "tb_upload", opposite_id: "tb_download", cue: "Locate the Upload File button on this screen." },
            QuerySpec { name: "Dir_Dn", is_dir: true, target_id: "tb_download", opposite_id: "tb_upload", cue: "Locate the downward arrow download icon on this screen." },
        ],
        "BackFwd" => vec![
            QuerySpec { name: "Dir_Bk", is_dir: true, target_id: "tb_back", opposite_id: "tb_fwd", cue: "Locate the leftward arrow back icon on this screen." },
            QuerySpec { name: "Dir_Fw", is_dir: true, target_id: "tb_fwd", opposite_id: "tb_back", cue: "Locate the rightward arrow forward icon on this screen." },
            QuerySpec { name: "Sem_Bk", is_dir: false, target_id: "tb_back", opposite_id: "tb_fwd", cue: "Locate the back icon on this screen." },
            QuerySpec { name: "Sem_Fw", is_dir: false, target_id: "tb_fwd", opposite_id: "tb_back", cue: "Locate the forward icon on this screen." },
        ],
        "ZoomIO" => vec![
            QuerySpec { name: "Dir_In", is_dir: true, target_id: "tb_zoom_in", opposite_id: "tb_zoom_out", cue: "Locate the magnifying glass with plus sign zoom in icon on this screen." },
            QuerySpec { name: "Dir_Ot", is_dir: true, target_id: "tb_zoom_out", opposite_id: "tb_zoom_in", cue: "Locate the magnifying glass with minus sign zoom out icon on this screen." },
            QuerySpec { name: "Sem_In", is_dir: false, target_id: "tb_zoom_in", opposite_id: "tb_zoom_out", cue: "Locate the zoom in icon on this screen." },
            QuerySpec { name: "Sem_Ot", is_dir: false, target_id: "tb_zoom_out", opposite_id: "tb_zoom_in", cue: "Locate the zoom out icon on this screen." },
        ],
        "UndoRedo" => vec![
            QuerySpec { name: "Dir_Un", is_dir: true, target_id: "bb_undo", opposite_id: "bb_redo", cue: "Locate the curved leftward arrow undo icon on this screen." },
            QuerySpec { name: "Dir_Re", is_dir: true, target_id: "bb_redo", opposite_id: "bb_undo", cue: "Locate the curved rightward arrow redo icon on this screen." },
            QuerySpec { name: "Sem_Un", is_dir: false, target_id: "bb_undo", opposite_id: "bb_redo", cue: "Locate the undo icon on this screen." },
            QuerySpec { name: "Sem_Re", is_dir: false, target_id: "bb_redo", opposite_id: "bb_undo", cue: "Locate the redo icon on this screen." },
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
<title>Foveal Generalization</title>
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
    <button id="{s5_id}" class="tbtn">{s5_svg}</button>
    <button id="{s6_id}" class="tbtn">{s6_svg}</button>
    <button id="{s7_id}" class="tbtn">{s7_svg}</button>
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
    <p style="color:{muted};font-size:16px;">Held-out foveal icon generalization bench.</p>
  </div>
  <div id="bottombar">
    <button id="bb_star" class="tbtn"><svg viewBox="0 0 24 24"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg></button>
    <button id="{b0_id}" class="tbtn">{b0_svg}</button>
    <button id="{b1_id}" class="tbtn">{b1_svg}</button>
    <button id="bb_bell" class="tbtn"><svg viewBox="0 0 24 24"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg></button>
  </div>
</body>
</html>"#,
        s5_id = sc.s5.0, s5_svg = sc.s5.1,
        s6_id = sc.s6.0, s6_svg = sc.s6.1,
        s7_id = sc.s7.0, s7_svg = sc.s7.1,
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
                        let idx: usize = req
                            .split("idx=")
                            .nth(1)
                            .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(0);
                        let sc = &scenes[idx.min(scenes.len() - 1)];
                        let body = page_html(dark, sc);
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

fn crop_rgb8(rgb: &[u8], w: usize, x0: usize, y0: usize, cw: usize, ch: usize) -> Vec<u8> {
    let mut out = vec![0u8; cw * ch * 3];
    for dy in 0..ch {
        let src_off = ((y0 + dy) * w + x0) * 3;
        let dst_off = dy * cw * 3;
        out[dst_off..dst_off + cw * 3].copy_from_slice(&rgb[src_off..src_off + cw * 3]);
    }
    out
}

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
    if count == 0 {
        // Fallback to single cell covering rect centre (used only on coarse 1x grids)
        let rcx = 0.5 * (rect[0] + rect[2]) as f32;
        let rcy = 0.5 * (rect[1] + rect[3]) as f32;
        let c = (((rcx - ox) / aw) * cols as f32).floor().clamp(0.0, (cols - 1) as f32) as usize;
        let r = (((rcy - oy) / ah) * rows as f32).floor().clamp(0.0, (rows - 1) as f32) as usize;
        return (aligned[r * cols + c], 0);
    }
    (best, count)
}

fn diff_rgb_inside_outside(a: &[u8], b: &[u8], w: usize, h: usize, rect: [i64; 4]) -> (usize, usize) {
    let mut inside = 0usize;
    let mut outside = 0usize;
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 3;
            if a[off..off + 3] != b[off..off + 3] {
                let ix = x as i64;
                let iy = y as i64;
                if ix >= rect[0] && ix < rect[2] && iy >= rect[1] && iy < rect[3] {
                    inside += 1;
                } else {
                    outside += 1;
                }
            }
        }
    }
    (inside, outside)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("MARY_PILE").ok()).ok_or_else(|| anyhow!("pass --pile"))?);
    let profile_dir = PathBuf::from(arg(&args, "--profile-dir").unwrap_or_else(|| "/tmp/ff-foveal-gen-prof".into()));
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

    let _cuda_warmup = burn::tensor::Tensor::<burn::backend::Cuda, 1>::zeros([1], &Default::default());
    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);

    let scenes = all_scenes();
    let srv = LocalHttpServer::start(scenes.clone())?;
    let mut ff = Marionette::launch(profile_dir, 28325)?;
    let cfg = AttentionPointerConfig::ui_default();
    let gate_def = PresenceGate::dual_default();
    let gate_strict = PresenceGate::dual_strict();
    let neutral = "Describe this screen.";

    // Summary counters per suite: [Full_1x, Pad4x]
    // For DnFixed: dir_up_hit (out of 4), sem_up_hit (4), dir_dn_hit (4)
    // For held-out pairs (BackFwd, ZoomIO, UndoRedo):
    //   dir_both_str (out of 8), dir_both_opp (8), dir_sing_pres_str (4), dir_sing_abs_strFA (4)
    //   sem_both_str (8), sem_sing_pres_str (4), sem_sing_abs_strFA (4)
    let suites = ["DnFixed", "BackFwd", "ZoomIO", "UndoRedo"];
    let mut dir_pres_def = [[0usize; 2]; 4];
    let mut dir_pres_str = [[0usize; 2]; 4];
    let mut dir_pres_tot = [0usize; 4];
    let mut dir_pres_opp = [[0usize; 2]; 4];
    let mut dir_abs_def = [[0usize; 2]; 4];
    let mut dir_abs_str = [[0usize; 2]; 4];
    let mut dir_abs_tot = [0usize; 4];
    let mut sem_pres_str = [[0usize; 2]; 4];
    let mut sem_pres_tot = [0usize; 4];
    let mut sem_abs_str = [[0usize; 2]; 4];
    let mut sem_abs_tot = [0usize; 4];

    for (theme_name, dark) in [("LIGHT", false), ("DARK", true)] {
        println!("\n==================================================================================================================================");
        println!("HELD-OUT FOVEAL GENERALIZATION (Full_1x vs Untouched Pad4x + dual_strict): {theme_name}");
        println!("==================================================================================================================================");

        let mut prev_only_rgb: Option<(&str, Vec<u8>, [i64; 4])> = None;

        for (sc_idx, sc) in scenes.iter().enumerate() {
            let s_idx = suites.iter().position(|&s| s == sc.suite).unwrap();
            let url = format!(
                "http://127.0.0.1:{}/?theme={}&idx={sc_idx}",
                srv.port,
                if dark { "dark" } else { "light" },
            );
            let (vw, vh) = ff.navigate_and_size(&url)?;
            let ra = ff.rect_of(sc.slot_a_id)?;
            let rb = ff.rect_of(sc.slot_b_id)?;
            let (rgb, w, h) = ff.screenshot_rgb8()?;
            ensure!(vw == 1920 && vh == 1080 && w == 1920 && h == 1080);

            if sc.tag.starts_with("Only") {
                if let Some((prev_suite, prev_rgb, prev_ra)) = prev_only_rgb.take() {
                    if prev_suite == sc.suite {
                        let (in_px, out_px) = diff_rgb_inside_outside(&prev_rgb, &rgb, w, h, ra);
                        println!(
                            "  PAIR_AUDIT {theme_name} {} OnlyA vs OnlyB: inside_slotA_diff={in_px}px outside_diff={out_px}px (rectA={ra:?} prevA={prev_ra:?})",
                            sc.suite
                        );
                        ensure!(out_px == 0, "OnlyA vs OnlyB differed outside slotA: {out_px}");
                    } else {
                        prev_only_rgb = Some((sc.suite, rgb.clone(), ra));
                    }
                } else {
                    prev_only_rgb = Some((sc.suite, rgb.clone(), ra));
                }
            } else {
                prev_only_rgb = None;
            }

            let (px0, py0, pw, ph) = sc.pad_crop;
            let crop_pad = crop_rgb8(&rgb, w, px0, py0, pw, ph);
            let up_pad = resize_rgb8_bilinear(&crop_pad, pw, ph, pw * 2, ph * 2)?;

            let b_1x = model.pass0_screen_baseline_rgb8(&rgb, w, h, DEFAULT_UI_TARGET_TOKENS, neutral)?;
            let b_pad = model.pass0_screen_baseline_rgb8(&up_pad, pw * 2, ph * 2, DEFAULT_UI_TARGET_TOKENS, neutral)?;

            println!(
                "  [{:<8}] {:<12} sA={}({:?}) sB={}({:?}) crop=({px0},{py0},{pw}x{ph}) grids: 1x={:?} pad4x={:?}",
                sc.suite, sc.tag, sc.slot_a_id, ra, sc.slot_b_id, rb, b_1x.grid, b_pad.grid
            );

            let arms = [
                ("1x   ", &b_1x, 0.0f32, 0.0f32, w as f32, h as f32),
                ("Pad4x", &b_pad, px0 as f32, py0 as f32, pw as f32, ph as f32),
            ];

            for q in queries_for(sc.suite) {
                let present = sc.s5.0 == q.target_id
                    || sc.s6.0 == q.target_id
                    || sc.s7.0 == q.target_id
                    || sc.s10.0 == q.target_id
                    || sc.s11.0 == q.target_id
                    || sc.b0.0 == q.target_id
                    || sc.b1.0 == q.target_id;
                let exp = if present { Some(q.target_id) } else { None };
                if q.is_dir {
                    if present { dir_pres_tot[s_idx] += 1; } else { dir_abs_tot[s_idx] += 1; }
                } else if present {
                    sem_pres_tot[s_idx] += 1;
                } else {
                    sem_abs_tot[s_idx] += 1;
                }

                let mut parts = Vec::new();
                for (a_idx, &(aname, base, ox, oy, aw, ah)) in arms.iter().enumerate() {
                    let (l5, l11, h01, l17) = model.pass0_maps_with_baseline(base, q.cue)?;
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

                    let l5_d = neutral_subtract_map(&l5, &base.l5_map)?;
                    let h01_d = neutral_subtract_map(&h01, &base.l11_h01_map)?;
                    let l5_sh = shift_causal_lag_1(&l5_d);
                    let h01_sh = shift_causal_lag_1(&h01_d);
                    let (u5, v5, _) = peak_uv_and_val(&l5_sh, base.grid);
                    let (uh, vh, _) = peak_uv_and_val(&h01_sh, base.grid);
                    let act5 = ff.element_at(ox + u5 * aw, oy + v5 * ah)?;
                    let acth = ff.element_at(ox + uh * aw, oy + vh * ah)?;
                    let (sa_l5, sa_n) = fixed_rect_max(&l5_sh, base.grid, ox, oy, aw, ah, ra);
                    let (sa_h01, _) = fixed_rect_max(&h01_sh, base.grid, ox, oy, aw, ah, ra);
                    let (sb_l5, sb_n) = fixed_rect_max(&l5_sh, base.grid, ox, oy, aw, ah, rb);
                    let (sb_h01, _) = fixed_rect_max(&h01_sh, base.grid, ox, oy, aw, ah, rb);
                    if a_idx == 1 {
                        ensure!(sa_n > 0 && sb_n > 0, "Pad4x missing cells inside slotA/slotB: {sa_n}/{sb_n}");
                    }

                    if q.is_dir {
                        if present {
                            if g_d.accepted && exp == Some(act.as_str()) { dir_pres_def[s_idx][a_idx] += 1; }
                            if g_s.accepted && exp == Some(act.as_str()) { dir_pres_str[s_idx][a_idx] += 1; }
                            if g_s.accepted && act.as_str() == q.opposite_id { dir_pres_opp[s_idx][a_idx] += 1; }
                        } else {
                            if g_d.accepted { dir_abs_def[s_idx][a_idx] += 1; }
                            if g_s.accepted { dir_abs_str[s_idx][a_idx] += 1; }
                        }
                    } else if present {
                        if g_s.accepted && exp == Some(act.as_str()) { sem_pres_str[s_idx][a_idx] += 1; }
                    } else if g_s.accepted {
                        sem_abs_str[s_idx][a_idx] += 1;
                    }

                    parts.push(format!(
                        "{aname}:({:6.1},{:6.1}) {:<11} ds={}{} L5={:.6}[{:<11}] h01={:.6}[{:<11}] sA=({:.5},{:.4}) sB=({:.5},{:.4})",
                        x, y, act, g_d.accepted as u8, g_s.accepted as u8,
                        pt.peak_l5_mass, act5, pt.peak_l11_h01_mass, acth,
                        sa_l5, sa_h01, sb_l5, sb_h01
                    ));
                }
                println!("    {:<6} exp={:<11} | {}", q.name, exp.unwrap_or("ABSENT"), parts.join(" | "));
            }
        }
    }

    println!("\n==================================================================================================================================");
    println!("HELD-OUT FOVEAL GENERALIZATION SUMMARY (Untouched dual_default & dual_strict: Full_1x vs Pad4x)");
    println!("==================================================================================================================================");
    for (i, s) in suites.iter().enumerate() {
        println!(
            "  {:<8} | Dir Present (def/str): 1x={:2}/{:2} (str {:2}, opp={})  Pad4x={:2}/{:2} (str {:2}, opp={}) | Dir Abs FA (def/str): 1x={}/{}/{}  Pad4x={}/{}/{} | Sem str Pres: 1x={:2}/{:2} Pad4x={:2}/{:2} | Sem str AbsFA: 1x={}/{} Pad4x={}/{}",
            s,
            dir_pres_def[i][0], dir_pres_tot[i], dir_pres_str[i][0], dir_pres_opp[i][0],
            dir_pres_def[i][1], dir_pres_tot[i], dir_pres_str[i][1], dir_pres_opp[i][1],
            dir_abs_def[i][0], dir_abs_str[i][0], dir_abs_tot[i],
            dir_abs_def[i][1], dir_abs_str[i][1], dir_abs_tot[i],
            sem_pres_str[i][0], sem_pres_tot[i],
            sem_pres_str[i][1], sem_pres_tot[i],
            sem_abs_str[i][0], sem_abs_tot[i],
            sem_abs_str[i][1], sem_abs_tot[i],
        );
    }
    println!("UI_FOVEAL_GENERALIZATION_OK");
    let _ = std::io::stdout().flush();
    Ok(())
}
