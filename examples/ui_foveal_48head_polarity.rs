//! Goal `63ce11db`: 48-Head Pass-0 Fine-Stroke Polarity & Colocated Presence Dissection
//! with Strict 4-Fold Leave-One-Icon-Class-Out (`LOCO`) Cross-Validation.
//!
//! Strictly non-sampling (`MiniModel::open_pass0_only`, zero generated tokens, zero new weights,
//! zero extra FLOPs via `AttnVisitMass::per_head_mass`).
//!
//! Directly tests three mechanistic questions raised by `foveal_gen_v1` (`bdc23cd`, Files `b8577fb3`),
//! Astra (`b00278db`, `4ad700da`), Sol (`45d01da5`), and Pisib (`cdcf8aa0`):
//! 1. Localization: `CausalPass0` (`ui_default()`) vs `IconHeadL11H01` (`ui_icon_default()`) —
//!    does `L11_h01` eliminate `UndoRedo` bottom-bar crop-row-0 `(445, 975) BODY` drift?
//! 2. Colocated vs Global presence gating: evaluating `L5` inside the `3x3` neighborhood of the
//!    proposed `(u, v)` point (`coloc_3x3`, ZERO target-rect oracle) vs global `max(L5)` (which
//!    landed on `[toolbar]`/`[bottombar]` background sinks in `ZoomIO` Dark `OnlyOut`).
//! 3. Full 48-head (`L05_h00..15`, `L11_h00..15`, `L17_h00..15`) dissection + strict 4-fold
//!    Leave-One-Icon-Class-Out (`LOCO`) head selection & threshold transfer across 4 completely
//!    disjoint icon classes:
//!      - Class 0: `UpDown` (`Both_UD`, `Both_DU`, `OnlyUp`, `OnlyDown`) + `DnFixed` (`Dn_Up_Heart`, `Dn_Heart_Up`)
//!      - Class 1: `BackFwd` (`Both_BF`, `Both_FB`, `OnlyBack`, `OnlyFwd`)
//!      - Class 2: `ZoomIO` (`Both_IO`, `Both_OI`, `OnlyIn`, `OnlyOut`)
//!      - Class 3: `UndoRedo` (`Both_UR`, `Both_RU`, `OnlyUndo`, `OnlyRedo`, bottom bar)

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
const SVG_BACK: &str = r#"<svg viewBox="0 0 24 24"><line x1="19" y1="12" x2="5" y2="12"/><polyline points="12 19 5 12 12 5"/></svg>"#;
const SVG_FWD: &str = r#"<svg viewBox="0 0 24 24"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>"#;
const SVG_ZOOM_IN: &str = r#"<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="8" y1="11" x2="14" y2="11"/><line x1="11" y1="8" x2="11" y2="14"/></svg>"#;
const SVG_ZOOM_OUT: &str = r#"<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="8" y1="11" x2="14" y2="11"/></svg>"#;
const SVG_UNDO: &str = r#"<svg viewBox="0 0 24 24"><polyline points="9 14 4 9 9 4"/><path d="M20 20v-7a4 4 0 0 0-4-4H4"/></svg>"#;
const SVG_REDO: &str = r#"<svg viewBox="0 0 24 24"><polyline points="15 14 20 9 15 4"/><path d="M4 20v-7a4 4 0 0 1 4-4h12"/></svg>"#;
const SVG_PENCIL: &str = r#"<svg viewBox="0 0 24 24"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>"#;
const SVG_COPY: &str = r#"<svg viewBox="0 0 24 24"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>"#;
const SVG_HOME: &str = r#"<svg viewBox="0 0 24 24"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>"#;

#[derive(Clone, Copy, Debug)]
struct SceneSpec {
    class_idx: usize, // 0=UpDown(+DnFixed), 1=BackFwd, 2=ZoomIO, 3=UndoRedo
    suite: &'static str,
    tag: &'static str,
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
    in_gen4: bool, // true for exact 4 suites of foveal_gen_v1 (b8577fb3)
}

fn default_scene(
    class_idx: usize,
    suite: &'static str,
    tag: &'static str,
    pad_crop: (usize, usize, usize, usize),
    slot_a_id: &'static str,
    slot_b_id: &'static str,
    in_gen4: bool,
) -> SceneSpec {
    SceneSpec {
        class_idx,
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
        in_gen4,
    }
}

fn all_scenes() -> Vec<SceneSpec> {
    let mut v = Vec::new();
    // Class 0a: UpDown (slots 6 & 7, crop (196, 8, 180, 100))
    for (tag, s6, s7) in [
        ("Both_UD", ("tb_upload", SVG_UPLOAD), ("tb_download", SVG_DOWNLOAD)),
        ("Both_DU", ("tb_download", SVG_DOWNLOAD), ("tb_upload", SVG_UPLOAD)),
        ("OnlyUp", ("tb_upload", SVG_UPLOAD), ("tb_heart", SVG_HEART)),
        ("OnlyDown", ("tb_download", SVG_DOWNLOAD), ("tb_heart", SVG_HEART)),
    ] {
        let mut s = default_scene(0, "UpDown", tag, (196, 8, 180, 100), s6.0, s7.0, false);
        s.s6 = s6;
        s.s7 = s7;
        v.push(s);
    }
    // Class 0b: DnFixed (exact foveal_gen_v1 Control A)
    let mut a1 = default_scene(0, "DnFixed", "Dn_Up_Heart", (196, 8, 180, 100), "tb_upload", "tb_heart", true);
    a1.s5 = ("tb_download", SVG_DOWNLOAD);
    a1.s6 = ("tb_upload", SVG_UPLOAD);
    a1.s7 = ("tb_heart", SVG_HEART);
    v.push(a1);
    let mut a2 = default_scene(0, "DnFixed", "Dn_Heart_Up", (196, 8, 180, 100), "tb_heart", "tb_upload", true);
    a2.s5 = ("tb_download", SVG_DOWNLOAD);
    a2.s6 = ("tb_heart", SVG_HEART);
    a2.s7 = ("tb_upload", SVG_UPLOAD);
    v.push(a2);

    // Class 1: BackFwd (exact foveal_gen_v1 Control B)
    for (tag, s10, s11) in [
        ("Both_BF", ("tb_back", SVG_BACK), ("tb_fwd", SVG_FWD)),
        ("Both_FB", ("tb_fwd", SVG_FWD), ("tb_back", SVG_BACK)),
        ("OnlyBack", ("tb_back", SVG_BACK), ("tb_heart", SVG_HEART)),
        ("OnlyFwd", ("tb_fwd", SVG_FWD), ("tb_heart", SVG_HEART)),
    ] {
        let mut s = default_scene(1, "BackFwd", tag, (360, 8, 180, 100), s10.0, s11.0, true);
        s.s10 = s10;
        s.s11 = s11;
        v.push(s);
    }

    // Class 2: ZoomIO (exact foveal_gen_v1 Control C)
    for (tag, s10, s11) in [
        ("Both_IO", ("tb_zoom_in", SVG_ZOOM_IN), ("tb_zoom_out", SVG_ZOOM_OUT)),
        ("Both_OI", ("tb_zoom_out", SVG_ZOOM_OUT), ("tb_zoom_in", SVG_ZOOM_IN)),
        ("OnlyIn", ("tb_zoom_in", SVG_ZOOM_IN), ("tb_heart", SVG_HEART)),
        ("OnlyOut", ("tb_zoom_out", SVG_ZOOM_OUT), ("tb_heart", SVG_HEART)),
    ] {
        let mut s = default_scene(2, "ZoomIO", tag, (360, 8, 180, 100), s10.0, s11.0, true);
        s.s10 = s10;
        s.s11 = s11;
        v.push(s);
    }

    // Class 3: UndoRedo (exact foveal_gen_v1 Control D, bottom bar)
    for (tag, b0, b1) in [
        ("Both_UR", ("bb_undo", SVG_UNDO), ("bb_redo", SVG_REDO)),
        ("Both_RU", ("bb_redo", SVG_REDO), ("bb_undo", SVG_UNDO)),
        ("OnlyUndo", ("bb_undo", SVG_UNDO), ("bb_heart", SVG_HEART)),
        ("OnlyRedo", ("bb_redo", SVG_REDO), ("bb_heart", SVG_HEART)),
    ] {
        let mut s = default_scene(3, "UndoRedo", tag, (360, 970, 180, 100), b0.0, b1.0, true);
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
        "UpDown" => vec![
            QuerySpec { name: "Dir_Up", is_dir: true, target_id: "tb_upload", opposite_id: "tb_download", cue: "Locate the upward arrow upload icon on this screen." },
            QuerySpec { name: "Dir_Dn", is_dir: true, target_id: "tb_download", opposite_id: "tb_upload", cue: "Locate the downward arrow download icon on this screen." },
            QuerySpec { name: "Sem_Up", is_dir: false, target_id: "tb_upload", opposite_id: "tb_download", cue: "Locate the upload icon on this screen." },
            QuerySpec { name: "Sem_Dn", is_dir: false, target_id: "tb_download", opposite_id: "tb_upload", cue: "Locate the download icon on this screen." },
        ],
        "DnFixed" => vec![
            QuerySpec { name: "Dir_Up", is_dir: true, target_id: "tb_upload", opposite_id: "tb_download", cue: "Locate the upward arrow upload icon on this screen." },
            QuerySpec { name: "Dir_Dn", is_dir: true, target_id: "tb_download", opposite_id: "tb_upload", cue: "Locate the downward arrow download icon on this screen." },
            QuerySpec { name: "Sem_Up", is_dir: false, target_id: "tb_upload", opposite_id: "tb_download", cue: "Locate the upload icon on this screen." },
            QuerySpec { name: "Btn_Up", is_dir: false, target_id: "tb_upload", opposite_id: "tb_download", cue: "Locate the Upload File button on this screen." },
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
<title>Foveal 48-Head Polarity</title>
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
                "--headless", "--marionette", "--no-remote", "--profile",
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
            let _ = self.call("WebDriver:SetWindowRect", json!({ "width": ow + (1920 - iw), "height": oh + (1080 - ih) }))?;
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
            v[0].as_i64().unwrap_or(0), v[1].as_i64().unwrap_or(0),
            v[2].as_i64().unwrap_or(0), v[3].as_i64().unwrap_or(0),
        ])
    }

    fn all_button_rects(&mut self) -> Result<Vec<(String, [i64; 4])>> {
        let v = self.exec_js(
            "return Array.from(document.querySelectorAll('button[id]')).map(b => { \
               const r = b.getBoundingClientRect(); \
               return [b.id, Math.floor(r.left), Math.floor(r.top), Math.ceil(r.right), Math.ceil(r.bottom)]; \
             });"
        )?;
        let mut out = Vec::new();
        for row in v.as_array().ok_or_else(|| anyhow!("expected button array"))? {
            out.push((
                row[0].as_str().unwrap_or("").to_string(),
                [
                    row[1].as_i64().unwrap_or(0), row[2].as_i64().unwrap_or(0),
                    row[3].as_i64().unwrap_or(0), row[4].as_i64().unwrap_or(0),
                ],
            ));
        }
        Ok(out)
    }

    fn elements_at_batch(&mut self, pts: &[(f32, f32)]) -> Result<Vec<String>> {
        let coords: Vec<Value> = pts.iter().map(|&(x, y)| json!([x.round() as i64, y.round() as i64])).collect();
        let v = self.call(
            "WebDriver:ExecuteScript",
            json!({
                "script": "const pts = arguments[0]; return pts.map(([x, y]) => { \
                    const el = document.elementFromPoint(x, y); \
                    if (!el) return 'NONE'; \
                    const act = el.closest('button,[id]'); \
                    return act ? (act.id || act.tagName) : el.tagName; \
                });",
                "args": [coords],
            }),
        )?;
        let arr = v["value"].as_array().ok_or_else(|| anyhow!("expected element array"))?;
        Ok(arr.iter().map(|x| x.as_str().unwrap_or("ERR").to_string()).collect())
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

struct Pass0AllHeads {
    l5_mean: Vec<f32>,
    l11_mean: Vec<f32>,
    l11_h01: Vec<f32>,
    l17_mean: Vec<f32>,
    /// Sorted `(layer, head_idx, mass)` across all Pass-0 global visits (`L5`, `L11`, `L17`).
    heads: Vec<(usize, usize, Vec<f32>)>,
}

fn run_pass0_all_heads(
    model: &Arc<MiniModel>,
    feats: &[f32],
    n_tok: usize,
    prompt_text: &str,
) -> Result<Pass0AllHeads> {
    let sys_ids = model.content_tokenizer().encode("Thinking effort level: 0", false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    let q_ids = model.content_tokenizer().encode(prompt_text, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    let img_id = model.image_token_id();
    let mut ids = Vec::with_capacity(sys_ids.len() + n_tok + q_ids.len() + 10);
    ids.push(Marker::MessageSystem.id());
    ids.push(Marker::ContentText.id());
    ids.extend_from_slice(&sys_ids);
    ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id());
    ids.push(Marker::ContentImage.id());
    let key_start = ids.len();
    ids.extend(std::iter::repeat_n(img_id, n_tok));
    let key_end = ids.len();
    ids.push(Marker::EndMessage.id());
    ids.push(Marker::MessageUser.id());
    ids.push(Marker::ContentText.id());
    let q_start = ids.len();
    ids.extend_from_slice(&q_ids);
    let q_end = ids.len();
    ids.push(Marker::EndMessage.id());

    let visits = model.probe_image_attention_pass0(&ids, feats, key_start..key_end, q_start..q_end)?;
    let mut l5_mean = None;
    let mut l11_mean = None;
    let mut l11_h01 = None;
    let mut l17_mean = None;
    let mut heads: Vec<(usize, usize, Vec<f32>)> = Vec::new();
    for v in &visits {
        if !matches!(v.layer, 5 | 11 | 17) { continue; }
        ensure!(v.mean_head_mass.len() == n_tok);
        match v.layer {
            5 => l5_mean = Some(v.mean_head_mass.clone()),
            11 => {
                l11_mean = Some(v.mean_head_mass.clone());
                l11_h01 = Some(v.per_head_mass.get(1).ok_or_else(|| anyhow!("missing L11_h01"))?.clone());
            }
            17 => l17_mean = Some(v.mean_head_mass.clone()),
            _ => {}
        }
        for (h, m) in v.per_head_mass.iter().enumerate() {
            ensure!(m.len() == n_tok);
            heads.push((v.layer, h, m.clone()));
        }
    }
    heads.sort_by_key(|(l, h, _)| (*l, *h));
    Ok(Pass0AllHeads {
        l5_mean: l5_mean.ok_or_else(|| anyhow!("missing L5"))?,
        l11_mean: l11_mean.ok_or_else(|| anyhow!("missing L11"))?,
        l11_h01: l11_h01.ok_or_else(|| anyhow!("missing L11_h01"))?,
        l17_mean: l17_mean.ok_or_else(|| anyhow!("missing L17"))?,
        heads,
    })
}

fn head_label(layer: usize, local: usize) -> String {
    format!("L{layer:02}_h{local:02}")
}

fn centroid_3x3(map: &[f32], grid: (usize, usize), rel_thr: f32) -> (f32, f32, f32) {
    let (rows, cols) = grid;
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in map.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    let r0 = (best_i / cols) as isize;
    let c0 = (best_i % cols) as isize;
    let floor = (best_v * rel_thr).max(0.0);
    let mut sw = 0.0f32;
    let mut sr = 0.0f32;
    let mut sc = 0.0f32;
    for dr in -1..=1 {
        let r = r0 + dr;
        if r < 0 || r >= rows as isize { continue; }
        for dc in -1..=1 {
            let c = c0 + dc;
            if c < 0 || c >= cols as isize { continue; }
            let v = map[(r as usize) * cols + (c as usize)];
            if v >= floor && v > 0.0 {
                sw += v;
                sr += v * (r as f32 + 0.5);
                sc += v * (c as f32 + 0.5);
            }
        }
    }
    if sw > 0.0 {
        ((sc / sw) / cols as f32, (sr / sw) / rows as f32, best_v)
    } else {
        ((c0 as f32 + 0.5) / cols as f32, (r0 as f32 + 0.5) / rows as f32, best_v)
    }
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

fn rect_max(map: &[f32], grid: (usize, usize), ox: f32, oy: f32, aw: f32, ah: f32, rect: [i64; 4]) -> f32 {
    let (rows, cols) = grid;
    let mut best = 0.0f32;
    for r in 0..rows {
        let cy = oy + ((r as f32 + 0.5) / rows as f32) * ah;
        if cy < rect[1] as f32 || cy >= rect[3] as f32 { continue; }
        for c in 0..cols {
            let cx = ox + ((c as f32 + 0.5) / cols as f32) * aw;
            if cx >= rect[0] as f32 && cx < rect[2] as f32 {
                best = best.max(map[r * cols + c]);
            }
        }
    }
    best
}

fn hit_from_rects(x: f32, y: f32, rects: &[(String, [i64; 4])]) -> Option<&str> {
    let ix = x.round() as i64;
    let iy = y.round() as i64;
    for (id, r) in rects {
        if ix >= r[0] && ix < r[2] && iy >= r[1] && iy < r[3] {
            return Some(id.as_str());
        }
    }
    None
}

fn compute_auc(pos: &[f32], neg: &[f32]) -> f64 {
    if pos.is_empty() || neg.is_empty() { return f64::NAN; }
    let mut wins = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n { wins += 1.0; }
            else if p == n { wins += 0.5; }
        }
    }
    wins / ((pos.len() * neg.len()) as f64)
}

fn zero_fa_recall(pos: &[f32], neg: &[f32]) -> (usize, f32) {
    let max_neg = neg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let hits = pos.iter().filter(|&&p| p > max_neg).count();
    (hits, max_neg)
}

/// Exact Astra (b00278db) 2D OR-gate and arbitrary monotone 2D zero-error ceilings.
fn exact_2d_ceilings(pos: &[(f32, f32)], neg: &[(f32, f32)]) -> (usize, usize) {
    // 1. Any single OR gate (x >= tx || y >= ty) with 0 neg accepted:
    //    must satisfy tx > max_neg_x AND ty > max_neg_y!
    let max_nx = neg.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
    let max_ny = neg.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
    let or_hits = pos.iter().filter(|&&(x, y)| x > max_nx || y > max_ny).count();
    // 2. Any monotone 2D rule with 0 neg accepted:
    //    a positive (x, y) is usable iff NO negative (nx, ny) satisfies nx >= x && ny >= y.
    let mono_hits = pos.iter().filter(|&&(x, y)| !neg.iter().any(|&(nx, ny)| nx >= x && ny >= y)).count();
    (or_hits, mono_hits)
}

struct QueryRec {
    class_idx: usize,
    suite: &'static str,
    theme: &'static str,
    tag: &'static str,
    qname: &'static str,
    is_dir: bool,
    in_gen4: bool,
    present: bool,
    target_id: &'static str,
    opposite_id: &'static str,
    grid: (usize, usize),
    ox: f32,
    oy: f32,
    aw: f32,
    ah: f32,
    slot_a_id: &'static str,
    slot_b_id: &'static str,
    ra: [i64; 4],
    rb: [i64; 4],
    button_rects: Vec<(String, [i64; 4])>,
    // Baselines (exact Firefox element_at)
    cp0_act: String,
    cp0_strict_acc: bool,
    cp0_def_acc: bool,
    h01_act: String,
    h01_u: f32,
    h01_v: f32,
    h01_strict_acc: bool,
    h01_def_acc: bool,
    glob_l5: f32,
    glob_h01: f32,
    coloc_l5_at_h01: f32,
    coloc_l5_at_cp0: f32,
    // All 48 neutral-subtracted, lag-aligned head maps (length 180 each)
    maps48: Vec<Vec<f32>>,
    // Per-head Firefox exact element_at at 3x3 centroid
    head_acts: Vec<String>,
    // Per-head global peak & colocated 3x3 max at L11_h01's proposed point
    head_glob: Vec<f32>,
    head_coloc_h01: Vec<f32>,
    // Per-head fixed-rect max on slot A and slot B (diagnostic only)
    head_sa: Vec<f32>,
    head_sb: Vec<f32>,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("MARY_PILE").ok()).ok_or_else(|| anyhow!("pass --pile"))?);
    let profile_dir = PathBuf::from(arg(&args, "--profile-dir").unwrap_or_else(|| "/tmp/ff-48h-prof".into()));
    let tsv_path = arg(&args, "--tsv").map(PathBuf::from);
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

    let _cuda_warmup = burn::tensor::Tensor::<burn::backend::Cuda, 1>::zeros([1], &Default::default());
    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);

    let scenes = all_scenes();
    let srv = LocalHttpServer::start(scenes.clone())?;
    let mut ff = Marionette::launch(profile_dir, 28329)?;
    let cfg_cp0 = AttentionPointerConfig::ui_default();
    let cfg_h01 = AttentionPointerConfig::ui_icon_default();
    let gate_def = PresenceGate::dual_default();
    let gate_strict = PresenceGate::dual_strict();
    let neutral = "Describe this screen.";

    let mut recs: Vec<QueryRec> = Vec::new();
    let mut head_meta: Vec<(usize, usize)> = Vec::new();

    for (theme_name, dark) in [("LIGHT", false), ("DARK", true)] {
        let mut prev_only: Option<(&str, Vec<u8>, [i64; 4])> = None;
        for (sc_idx, sc) in scenes.iter().enumerate() {
            let url = format!("http://127.0.0.1:{}/?theme={}&idx={sc_idx}", srv.port, if dark { "dark" } else { "light" });
            let (vw, vh) = ff.navigate_and_size(&url)?;
            let ra = ff.rect_of(sc.slot_a_id)?;
            let rb = ff.rect_of(sc.slot_b_id)?;
            let btn_rects = ff.all_button_rects()?;
            let (rgb, w, h) = ff.screenshot_rgb8()?;
            ensure!(vw == 1920 && vh == 1080 && w == 1920 && h == 1080);

            if sc.tag.starts_with("Only") {
                if let Some((ps, prgb, _)) = prev_only.take() {
                    if ps == sc.suite {
                        let (in_px, out_px) = diff_rgb_inside_outside(&prgb, &rgb, w, h, ra);
                        println!("PAIR_AUDIT {theme_name:<5} {:<8} OnlyA vs OnlyB: inside_slotA={in_px}px outside={out_px}px", sc.suite);
                        ensure!(out_px == 0, "OnlyA vs OnlyB outside diff {out_px}");
                    } else {
                        prev_only = Some((sc.suite, rgb.clone(), ra));
                    }
                } else {
                    prev_only = Some((sc.suite, rgb.clone(), ra));
                }
            } else {
                prev_only = None;
            }

            let (px0, py0, pw, ph) = sc.pad_crop;
            let crop_pad = crop_rgb8(&rgb, w, px0, py0, pw, ph);
            let up_pad = resize_rgb8_bilinear(&crop_pad, pw, ph, pw * 2, ph * 2)?;
            let base = model.pass0_screen_baseline_rgb8(&up_pad, pw * 2, ph * 2, DEFAULT_UI_TARGET_TOKENS, neutral)?;
            let n_tok = base.grid.0 * base.grid.1;
            let neut_all = run_pass0_all_heads(&model, &base.feats, n_tok, neutral)?;
            if head_meta.is_empty() {
                head_meta = neut_all.heads.iter().map(|(l, h, _)| (*l, *h)).collect();
                println!("DISCOVERED_PASS0_HEADS count={}", head_meta.len());
            }
            let n_heads = head_meta.len();
            ensure!(neut_all.heads.len() == n_heads);

            let ox = px0 as f32;
            let oy = py0 as f32;
            let aw = pw as f32;
            let ah = ph as f32;

            for q in queries_for(sc.suite) {
                let present = sc.s5.0 == q.target_id || sc.s6.0 == q.target_id || sc.s7.0 == q.target_id
                    || sc.s10.0 == q.target_id || sc.s11.0 == q.target_id
                    || sc.b0.0 == q.target_id || sc.b1.0 == q.target_id;
                let cue_all = run_pass0_all_heads(&model, &base.feats, n_tok, q.cue)?;
                ensure!(cue_all.heads.len() == n_heads);

                let pt_cp0 = readout_pass0_visits_with_head(
                    &cue_all.l5_mean, &cue_all.l11_mean, &cue_all.l17_mean, Some(&cue_all.l11_h01),
                    Some((&base.l5_map, &base.l11_map, &base.l17_map)), Some(&base.l11_h01_map),
                    base.grid, Some((base.image_width, base.image_height, base.tile_px)), cfg_cp0,
                )?;
                let pt_h01 = readout_pass0_visits_with_head(
                    &cue_all.l5_mean, &cue_all.l11_mean, &cue_all.l17_mean, Some(&cue_all.l11_h01),
                    Some((&base.l5_map, &base.l11_map, &base.l17_map)), Some(&base.l11_h01_map),
                    base.grid, Some((base.image_width, base.image_height, base.tile_px)), cfg_h01,
                )?;

                let l5_sh = shift_causal_lag_1(&neutral_subtract_map(&cue_all.l5_mean, &base.l5_map)?);
                let coloc_l5_at_h01 = coloc_3x3_max(&l5_sh, base.grid, pt_h01.u, pt_h01.v);
                let coloc_l5_at_cp0 = coloc_3x3_max(&l5_sh, base.grid, pt_cp0.u, pt_cp0.v);

                let mut maps48 = Vec::with_capacity(n_heads);
                let mut head_pts = Vec::with_capacity(n_heads + 2);
                head_pts.push((ox + pt_cp0.u * aw, oy + pt_cp0.v * ah));
                head_pts.push((ox + pt_h01.u * aw, oy + pt_h01.v * ah));
                let mut head_glob = Vec::with_capacity(n_heads);
                let mut head_coloc_h01 = Vec::with_capacity(n_heads);
                let mut head_sa = Vec::with_capacity(n_heads);
                let mut head_sb = Vec::with_capacity(n_heads);

                for h in 0..n_heads {
                    let (layer, _, ref cm) = cue_all.heads[h];
                    let (_, _, ref nm) = neut_all.heads[h];
                    let sub = neutral_subtract_map(cm, nm)?;
                    let aligned = if layer < 17 { shift_causal_lag_1(&sub) } else { sub };
                    let (u, v, gmax) = centroid_3x3(&aligned, base.grid, 0.40);
                    head_pts.push((ox + u * aw, oy + v * ah));
                    head_glob.push(gmax);
                    head_coloc_h01.push(coloc_3x3_max(&aligned, base.grid, pt_h01.u, pt_h01.v));
                    head_sa.push(rect_max(&aligned, base.grid, ox, oy, aw, ah, ra));
                    head_sb.push(rect_max(&aligned, base.grid, ox, oy, aw, ah, rb));
                    maps48.push(aligned);
                }

                let mut acts = ff.elements_at_batch(&head_pts)?;
                let cp0_act = acts.remove(0);
                let h01_act = acts.remove(0);

                recs.push(QueryRec {
                    class_idx: sc.class_idx,
                    suite: sc.suite,
                    theme: theme_name,
                    tag: sc.tag,
                    qname: q.name,
                    is_dir: q.is_dir,
                    in_gen4: sc.in_gen4,
                    present,
                    target_id: q.target_id,
                    opposite_id: q.opposite_id,
                    grid: base.grid,
                    ox, oy, aw, ah,
                    slot_a_id: sc.slot_a_id,
                    slot_b_id: sc.slot_b_id,
                    ra, rb,
                    button_rects: btn_rects.clone(),
                    cp0_act,
                    cp0_strict_acc: decide_ui_click(pt_cp0, gate_strict)?.accepted,
                    cp0_def_acc: decide_ui_click(pt_cp0, gate_def)?.accepted,
                    h01_act,
                    h01_u: pt_h01.u,
                    h01_v: pt_h01.v,
                    h01_strict_acc: decide_ui_click(pt_h01, gate_strict)?.accepted,
                    h01_def_acc: decide_ui_click(pt_h01, gate_def)?.accepted,
                    glob_l5: pt_h01.peak_l5_mass,
                    glob_h01: pt_h01.peak_l11_h01_mass,
                    coloc_l5_at_h01,
                    coloc_l5_at_cp0,
                    maps48,
                    head_acts: acts,
                    head_glob,
                    head_coloc_h01,
                    head_sa,
                    head_sb,
                });
            }
        }
    }

    // =========================================================================
    // SECTION 1: PARITY WITH foveal_gen_v1 (b8577fb3) & LOCALIZATION FIX (CausalPass0 vs L11_h01)
    // =========================================================================
    let classes = ["UpDown", "BackFwd", "ZoomIO", "UndoRedo"];
    println!("\n==========================================================================================================");
    println!("SECTION 1: PARITY (gen4=56 Dir) & LOCALIZATION (CausalPass0 vs IconHeadL11H01 across all 72 Dir queries)");
    println!("==========================================================================================================");
    for (label, only_gen4) in [("GEN4 (DnFixed+BackFwd+ZoomIO+UndoRedo, 44P/12A)", true), ("ALL4CLASSES (+UpDown, 56P/16A)", false)] {
        let sub: Vec<&QueryRec> = recs.iter().filter(|r| r.is_dir && (!only_gen4 || r.in_gen4)).collect();
        let n_p = sub.iter().filter(|r| r.present).count();
        let n_a = sub.iter().filter(|r| !r.present).count();
        let cp0_hit = sub.iter().filter(|r| r.present && r.cp0_act == r.target_id).count();
        let cp0_opp = sub.iter().filter(|r| r.present && r.cp0_act == r.opposite_id).count();
        let cp0_str_ok = sub.iter().filter(|r| r.present && r.cp0_act == r.target_id && r.cp0_strict_acc).count();
        let cp0_str_bad = sub.iter().filter(|r| r.cp0_strict_acc && (!r.present || r.cp0_act != r.target_id)).count();
        let h01_hit = sub.iter().filter(|r| r.present && r.h01_act == r.target_id).count();
        let h01_opp = sub.iter().filter(|r| r.present && r.h01_act == r.opposite_id).count();
        let h01_str_ok = sub.iter().filter(|r| r.present && r.h01_act == r.target_id && r.h01_strict_acc).count();
        let h01_str_bad = sub.iter().filter(|r| r.h01_strict_acc && (!r.present || r.h01_act != r.target_id)).count();
        println!("  {label} (nP={n_p}, nA={n_a}):");
        println!("    CausalPass0 (ui_default)      : raw_hit={cp0_hit:2}/{n_p} opp={cp0_opp:2} | dual_strict ok={cp0_str_ok:2}/{n_p} bad={cp0_str_bad:2}");
        println!("    IconHeadL11H01 (ui_icon_def)  : raw_hit={h01_hit:2}/{n_p} opp={h01_opp:2} | dual_strict ok={h01_str_ok:2}/{n_p} bad={h01_str_bad:2}");

        // Exact Astra (b00278db) ceilings: Global vs Colocated L5
        let ceil_report = |tag: &str, f: &dyn Fn(&QueryRec) -> (bool, f32, f32)| {
            let mut pos = Vec::new();
            let mut neg = Vec::new();
            for r in &sub {
                let (ok, x, y) = f(r);
                if ok { pos.push((x, y)); } else { neg.push((x, y)); }
            }
            let (or_c, mono_c) = exact_2d_ceilings(&pos, &neg);
            let px: Vec<f32> = pos.iter().map(|p| p.0).collect();
            let nx: Vec<f32> = neg.iter().map(|p| p.0).collect();
            let (x0, _) = zero_fa_recall(&px, &nx);
            let auc_x = compute_auc(&px, &nx);
            println!("      {tag:<38}: 1D_x(0FA)={x0:2}/{n_p} (AUC={auc_x:.4}) | 2D_OR(0FA)={or_c:2}/{n_p} | 2D_Mono(0FA)={mono_c:2}/{n_p}");
        };
        ceil_report("CP0 + (Glob_L5, Glob_h01)", &|r| (r.present && r.cp0_act == r.target_id, r.glob_l5, r.glob_h01));
        ceil_report("CP0 + (Coloc_L5, Glob_h01)", &|r| (r.present && r.cp0_act == r.target_id, r.coloc_l5_at_cp0, r.glob_h01));
        ceil_report("H01 + (Glob_L5, Glob_h01)", &|r| (r.present && r.h01_act == r.target_id, r.glob_l5, r.glob_h01));
        ceil_report("H01 + (Coloc_L5, Glob_h01)", &|r| (r.present && r.h01_act == r.target_id, r.coloc_l5_at_h01, r.glob_h01));
    }

    println!("\n  Per-class localization breakdown (all 72 Dir queries, Present=56):");
    for c in 0..4 {
        let sub: Vec<&QueryRec> = recs.iter().filter(|r| r.is_dir && r.class_idx == c && r.present).collect();
        let n = sub.len();
        let ch = sub.iter().filter(|r| r.cp0_act == r.target_id).count();
        let co = sub.iter().filter(|r| r.cp0_act == r.opposite_id).count();
        let hh = sub.iter().filter(|r| r.h01_act == r.target_id).count();
        let ho = sub.iter().filter(|r| r.h01_act == r.opposite_id).count();
        println!("    {:<10} (n={n:2}): CausalPass0 hit={ch:2}/{n} opp={co:2} | IconHeadL11H01 hit={hh:2}/{n} opp={ho:2}", classes[c]);
    }
    println!("\n  Key ZoomIO Dark OnlyOut & UndoRedo Both_UR diagnostic rows:");
    for r in recs.iter().filter(|r| r.is_dir && r.theme == "DARK" && ((r.suite == "ZoomIO" && (r.tag == "OnlyOut" || r.tag == "Both_OI")) || (r.suite == "UndoRedo" && r.tag == "Both_UR"))) {
        println!(
            "    {:<8} {:<8} {:<6} pres={:<5} | CP0={:<11} H01={:<11} | glob_L5={:.6} coloc_L5@H01={:.6} glob_h01={:.6}",
            r.suite, r.tag, r.qname, r.present, r.cp0_act, r.h01_act, r.glob_l5, r.coloc_l5_at_h01, r.glob_h01
        );
    }

    let n_heads = head_meta.len();
    let hname = |h: usize| head_label(head_meta[h].0, head_meta[h].1);

    // =========================================================================
    // SECTION 2: FULL PASS-0 HEAD DISSECTION (ALL 72 DIR QUERIES: 56 PRESENT / 16 ABSENT)
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("SECTION 2: ALL {n_heads} PASS-0 HEADS (Dir queries: 56 Present / 16 Absent across 4 disjoint icon classes)");
    println!("==========================================================================================================");
    println!(
        "{:<8} | {:>9} {:>4} | {:>15} | {:>7} {:>6} | {:>8} {:>6} | {:>14} | {:>14}",
        "Head", "LocHit/56", "Opp", "UD/BF/ZO/UR", "GlbAUC", "Glb0FA", "ColocAUC", "Col0FA", "Coloc+H01 OR/M", "SlotPol/Act"
    );

    let dir_recs: Vec<&QueryRec> = recs.iter().filter(|r| r.is_dir).collect();

    let mut head_stats: Vec<(usize, usize, f64, usize, f64, usize, usize, usize)> = Vec::new();
    for h in 0..n_heads {
        let mut loc_hit = 0usize;
        let mut loc_opp = 0usize;
        let mut cls_hit = [0usize; 4];
        let mut g_pos = Vec::new();
        let mut g_neg = Vec::new();
        let mut c_pos = Vec::new();
        let mut c_neg = Vec::new();
        let mut c2_pos = Vec::new();
        let mut c2_neg = Vec::new();

        for r in &dir_recs {
            let is_h_ok = r.present && r.head_acts[h] == r.target_id;
            if r.present {
                if r.head_acts[h] == r.target_id {
                    loc_hit += 1;
                    cls_hit[r.class_idx] += 1;
                } else if r.head_acts[h] == r.opposite_id {
                    loc_opp += 1;
                }
            }
            if is_h_ok { g_pos.push(r.head_glob[h]); } else { g_neg.push(r.head_glob[h]); }

            let is_h01_ok = r.present && r.h01_act == r.target_id;
            if is_h01_ok {
                c_pos.push(r.head_coloc_h01[h]);
                c2_pos.push((r.head_coloc_h01[h], r.glob_h01));
            } else {
                c_neg.push(r.head_coloc_h01[h]);
                c2_neg.push((r.head_coloc_h01[h], r.glob_h01));
            }
        }

        // Fixed-slot polarity (Astra 4ad700da): pair adjacent Dir queries (i, i+1) on the same scene
        let mut slot_act_ok = 0usize;
        let mut slot_act_tot = 0usize;
        let mut i = 0usize;
        while i + 1 < dir_recs.len() {
            let r0 = dir_recs[i];
            let r1 = dir_recs[i + 1];
            if r0.suite == r1.suite && r0.theme == r1.theme && r0.tag == r1.tag {
                // Slot A
                if r0.slot_a_id == r0.target_id {
                    slot_act_tot += 1;
                    if r0.head_sa[h] > r1.head_sa[h] { slot_act_ok += 1; }
                } else if r0.slot_a_id == r1.target_id {
                    slot_act_tot += 1;
                    if r1.head_sa[h] > r0.head_sa[h] { slot_act_ok += 1; }
                }
                // Slot B
                if r0.slot_b_id == r0.target_id {
                    slot_act_tot += 1;
                    if r0.head_sb[h] > r1.head_sb[h] { slot_act_ok += 1; }
                } else if r0.slot_b_id == r1.target_id {
                    slot_act_tot += 1;
                    if r1.head_sb[h] > r0.head_sb[h] { slot_act_ok += 1; }
                }
                i += 2;
            } else {
                i += 1;
            }
        }

        let g_auc = compute_auc(&g_pos, &g_neg);
        let (g_0fa, _) = zero_fa_recall(&g_pos, &g_neg);
        let c_auc = compute_auc(&c_pos, &c_neg);
        let (c_0fa, _) = zero_fa_recall(&c_pos, &c_neg);
        let (or2, mo2) = exact_2d_ceilings(&c2_pos, &c2_neg);
        head_stats.push((h, loc_hit, g_auc, g_0fa, c_auc, c_0fa, or2, slot_act_ok));
        println!(
            "{:<8} | {:>5}/56  {:>3} | {:2}/20 {:2}/12 {:2}/12 {:2}/12 | {:>7.4} {:>3}/56 | {:>8.4} {:>3}/56 | {:>3}/56  {:>3}/56 | {:>3}/{:<3}",
            hname(h), loc_hit, loc_opp, cls_hit[0], cls_hit[1], cls_hit[2], cls_hit[3],
            g_auc, g_0fa, c_auc, c_0fa, or2, mo2, slot_act_ok, slot_act_tot
        );
    }

    // =========================================================================
    // SECTION 3: STRICT 4-FOLD LEAVE-ONE-ICON-CLASS-OUT (LOCO) CROSS-VALIDATION
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("SECTION 3: STRICT 4-FOLD LEAVE-ONE-ICON-CLASS-OUT (LOCO) — ZERO LEAKAGE, ZERO TARGET-RECT ORACLE");
    println!("==========================================================================================================");

    // 3A. LOCO Localization: pick Top-K heads strictly on 3 train classes by LocHit, average maps, score on held-out class
    for &k in &[1usize, 2, 3, 4, 6] {
        let mut tot_hit = 0usize;
        let mut tot_opp = 0usize;
        let mut tot_p = 0usize;
        let mut fold_strs = Vec::new();
        for held in 0..4 {
            let mut scores: Vec<(usize, usize)> = (0..n_heads)
                .map(|h| {
                    let hits = dir_recs.iter().filter(|r| r.class_idx != held && r.present && r.head_acts[h] == r.target_id).count();
                    (h, hits)
                })
                .collect();
            scores.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let sel: Vec<usize> = scores.iter().take(k).map(|x| x.0).collect();

            let mut f_hit = 0usize;
            let mut f_opp = 0usize;
            let mut f_p = 0usize;
            for r in dir_recs.iter().filter(|r| r.class_idx == held && r.present) {
                f_p += 1;
                let n_tok = r.grid.0 * r.grid.1;
                let mut avg = vec![0.0f32; n_tok];
                for &h in &sel {
                    for i in 0..n_tok { avg[i] += r.maps48[h][i]; }
                }
                let (u, v, _) = centroid_3x3(&avg, r.grid, 0.40);
                let act = hit_from_rects(r.ox + u * r.aw, r.oy + v * r.ah, &r.button_rects).unwrap_or("BG");
                if act == r.target_id { f_hit += 1; }
                else if act == r.opposite_id { f_opp += 1; }
            }
            tot_hit += f_hit;
            tot_opp += f_opp;
            tot_p += f_p;
            let sel_names: Vec<String> = sel.iter().map(|&h| hname(h)).collect();
            fold_strs.push(format!("{}:{f_hit}/{f_p}(opp={f_opp})[{}]", classes[held], sel_names.join("+")));
        }
        println!("  LOCO_Loc Top-{k}: {tot_hit:2}/{tot_p} (opp={tot_opp:2}) | {}", fold_strs.join(" ; "));
    }

    // 3B. LOCO Colocated Presence/Polarity Gate (at fixed L11_h01 proposed point — zero oracle!):
    //     Select Top-K colocated heads on 3 train classes by ColocAUC, average their coloc_3x3 score at L11_h01's point,
    //     fit 0-FA threshold (max_neg on train) AND 1-FA threshold (2nd-highest neg on train), evaluate cold on held-out class!
    println!("\n  LOCO Colocated Gate at L11_h01 proposed point (heads & threshold fitted strictly on 3 train classes):");
    for &k in &[1usize, 2, 3, 4, 6] {
        let mut tot_ok0 = 0usize;
        let mut tot_bad0 = 0usize;
        let mut tot_ok1 = 0usize;
        let mut tot_bad1 = 0usize;
        let mut tot_p = 0usize;
        let mut tot_n = 0usize;
        let mut fold_desc = Vec::new();
        let mut all_oos_pos = Vec::new();
        let mut all_oos_neg = Vec::new();

        for held in 0..4 {
            let mut h_scores: Vec<(usize, f64)> = (0..n_heads)
                .map(|h| {
                    let mut tr_p = Vec::new();
                    let mut tr_n = Vec::new();
                    for r in dir_recs.iter().filter(|r| r.class_idx != held) {
                        if r.present && r.h01_act == r.target_id { tr_p.push(r.head_coloc_h01[h]); }
                        else { tr_n.push(r.head_coloc_h01[h]); }
                    }
                    (h, compute_auc(&tr_p, &tr_n))
                })
                .collect();
            h_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let sel: Vec<usize> = h_scores.iter().take(k).map(|x| x.0).collect();

            let score_of = |r: &QueryRec| -> f32 {
                sel.iter().map(|&h| r.head_coloc_h01[h]).sum::<f32>() / (k as f32)
            };
            let mut tr_negs: Vec<f32> = dir_recs
                .iter()
                .filter(|r| r.class_idx != held && !(r.present && r.h01_act == r.target_id))
                .map(|r| score_of(r))
                .collect();
            tr_negs.sort_by(|a, b| b.total_cmp(a));
            let thr0 = tr_negs[0];
            let thr1 = tr_negs.get(1).copied().unwrap_or(thr0);

            let mut f_ok0 = 0usize;
            let mut f_bad0 = 0usize;
            let mut f_ok1 = 0usize;
            let mut f_bad1 = 0usize;
            let mut f_p = 0usize;
            let mut f_n = 0usize;
            for r in dir_recs.iter().filter(|r| r.class_idx == held) {
                let sc = score_of(r);
                let is_ok = r.present && r.h01_act == r.target_id;
                if is_ok {
                    f_p += 1;
                    all_oos_pos.push(sc);
                    if sc > thr0 { f_ok0 += 1; }
                    if sc > thr1 { f_ok1 += 1; }
                } else {
                    f_n += 1;
                    all_oos_neg.push(sc);
                    if sc > thr0 { f_bad0 += 1; }
                    if sc > thr1 { f_bad1 += 1; }
                }
            }
            tot_ok0 += f_ok0; tot_bad0 += f_bad0;
            tot_ok1 += f_ok1; tot_bad1 += f_bad1;
            tot_p += f_p; tot_n += f_n;
            let sel_names: Vec<String> = sel.iter().map(|&h| hname(h)).collect();
            fold_desc.push(format!("{}:0FA={f_ok0}/{f_p}(bad={f_bad0})[{}]", classes[held], sel_names.join("+")));
        }
        let oos_auc = compute_auc(&all_oos_pos, &all_oos_neg);
        println!(
            "    LOCO_Coloc Top-{k}: OOS_AUC={oos_auc:.4} | thr0->ok={tot_ok0:2}/{tot_p} bad={tot_bad0:2}/{tot_n} | thr1->ok={tot_ok1:2}/{tot_p} bad={tot_bad1:2}/{tot_n}"
        );
        println!("      folds: {}", fold_desc.join(" ; "));
    }

    // 3C. Also check LOCO Colocated Gate using LOCO Top-1/Top-2 LOC heads' proposed point (fully decoupled from L11_h01!)
    //     plus Sem_* summary across all 48 heads.
    println!("\n==========================================================================================================");
    println!("SECTION 4: SEMANTIC QUERIES (Sem_*, non-geometric wording) — BEST PASS-0 HEADS OUT OF 48");
    println!("==========================================================================================================");
    let sem_recs: Vec<&QueryRec> = recs.iter().filter(|r| !r.is_dir).collect();
    let sem_p = sem_recs.iter().filter(|r| r.present).count();
    let sem_a = sem_recs.iter().filter(|r| !r.present).count();
    let mut sem_ranked: Vec<(usize, usize, usize, f64)> = (0..n_heads)
        .map(|h| {
            let hit = sem_recs.iter().filter(|r| r.present && r.head_acts[h] == r.target_id).count();
            let opp = sem_recs.iter().filter(|r| r.present && r.head_acts[h] == r.opposite_id).count();
            let pos: Vec<f32> = sem_recs.iter().filter(|r| r.present && r.head_acts[h] == r.target_id).map(|r| r.head_glob[h]).collect();
            let neg: Vec<f32> = sem_recs.iter().filter(|r| !(r.present && r.head_acts[h] == r.target_id)).map(|r| r.head_glob[h]).collect();
            (h, hit, opp, compute_auc(&pos, &neg))
        })
        .collect();
    sem_ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.cmp(&b.2)));
    println!("  Total Sem queries: {sem_p} Present, {sem_a} Absent. Top-8 single heads by LocHit:");
    for &(h, hit, opp, auc) in sem_ranked.iter().take(8) {
        println!("    {:<8}: hit={hit:2}/{sem_p} opp={opp:2} GlbAUC={auc:.4}", hname(h));
    }

    if let Some(path) = tsv_path {
        let mut f = std::fs::File::create(&path)?;
        write!(f, "class\tsuite\ttheme\ttag\tqname\tis_dir\tin_gen4\tpresent\ttarget\topp\tcp0_act\th01_act\tglob_l5\tcoloc_l5_h01\tglob_h01")?;
        for h in 0..n_heads {
            write!(f, "\t{}_act\t{}_coloc\t{}_glob\t{}_sa\t{}_sb", hname(h), hname(h), hname(h), hname(h), hname(h))?;
        }
        writeln!(f)?;
        for r in &recs {
            write!(
                f, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}",
                classes[r.class_idx], r.suite, r.theme, r.tag, r.qname, r.is_dir as u8, r.in_gen4 as u8,
                r.present as u8, r.target_id, r.opposite_id, r.cp0_act, r.h01_act,
                r.glob_l5, r.coloc_l5_at_h01, r.glob_h01
            )?;
            for h in 0..n_heads {
                write!(f, "\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}", r.head_acts[h], r.head_coloc_h01[h], r.head_glob[h], r.head_sa[h], r.head_sb[h])?;
            }
            writeln!(f)?;
        }
        println!("\nWROTE_TSV path={} rows={}", path.display(), recs.len());
    }

    println!("\nUI_FOVEAL_48HEAD_POLARITY_OK");
    Ok(())
}
