//! Goal `63ce11db`: Pre-Registered Out-of-Sample Study of Clean Grounding Heads &
//! Target-Blind 2-Pass `Pad4x` Foveal Refinement (`Real7` + Disjoint Firefox `HeldOut_UI_v1`).
//!
//! Compares four pre-registered, frozen arms (all head sets fixed strictly from prior
//! `f23520f4` / `961d8e99` receipts BEFORE evaluating `HeldOut_UI_v1`):
//! 1. `CP0_Prod`: current `mary origin/main` `CausalPass0` (`L5_all + L11_all + L17_all`).
//! 2. `Icon_Top3`: pure visual-icon heads (`L11_h01/07` lag-1 + `L17_h03` lag-0).
//! 3. `Clean_9`: sink-free unified 9-head pointer (`L5_h13/14/20` lag-1 + `L11_h00/01/07`
//!    lag-1 + `L17_h03/05/10` lag-0; drops dead sinks, anti-polarity `L5_h18`, and zero-icon
//!    pure-text `L17_h21`/`h15`).
//! 4. Target-blind 2-pass `Pad4x` foveal refine (`240x140` native crop centered on Pass-1
//!    proposal, edge-replicated if near screen edge so target never sits on crop row 0,
//!    upscaled `4x` -> `960x560` = `336` tokens = exact `10 px/patch`), run independently
//!    from BOTH `CP0_Prod` and `Clean_9` Pass-1 proposals (zero DOM target coordinates used).
//!
//! Reports fixed-pointer vs moved-pointer scores separately (Astra `ad78cec9`) and prints
//! `wrong_acc` (`present && accepted && !hit`) beside `abs_fa` (Pisib `db112d79`).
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
    AttentionPointerConfig, DEFAULT_UI_TARGET_TOKENS, PASS0_PRESENCE_CLUSTER_HEADS, PresenceGate,
    centroid_3x3_local, coloc_cluster_mass, decide_ui_click, neutral_subtract_map,
    readout_pass0_visits_with_head, resize_rgb8_bilinear, shift_causal_lag_1,
};
use mary::models::inkling2_loop::chat::Marker;
use mary::models::inkling2_loop::session::MiniModel;
use serde::Deserialize;
use serde_json::{Value, json};
use triblespace::prelude::Id;

const FF_W: usize = 1920;
const FF_H: usize = 1080;
const FOV_NAT_W: usize = 240;
const FOV_NAT_H: usize = 140;
const FOV_SCALE: usize = 4; // 960x560 -> 24x14 = 336 tokens @ exact 10 px/patch

// Pre-registered frozen head sets (fixed from f23520f4 / 961d8e99 before HeldOut_UI_v1):
const ICON_TOP3_SPECS: [(usize, usize); 3] = [(11, 1), (11, 7), (17, 3)];
const CLEAN9_L5_SPECS: [(usize, usize); 3] = [(5, 13), (5, 14), (5, 20)];
const CLEAN9_L11_SPECS: [(usize, usize); 3] = [(11, 0), (11, 1), (11, 7)];
const CLEAN9_L17_SPECS: [(usize, usize); 3] = [(17, 3), (17, 5), (17, 10)];

// Disjoint brand-new monochrome SVG glyphs (never in GEN4, IconOnly, or Real7)
const SVG_PLAY: &str = r#"<svg viewBox="0 0 24 24"><polygon points="6 4 20 12 6 20 6 4"/></svg>"#;
const SVG_PAUSE: &str = r#"<svg viewBox="0 0 24 24"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>"#;
const SVG_LOCK: &str = r#"<svg viewBox="0 0 24 24"><rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>"#;
const SVG_UNLOCK: &str = r#"<svg viewBox="0 0 24 24"><rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 7.6-1.7"/></svg>"#;
const SVG_EYE: &str = r#"<svg viewBox="0 0 24 24"><path d="M2 12s3.8-7 10-7 10 7 10 7-3.8 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/></svg>"#;
const SVG_EYE_OFF: &str = r#"<svg viewBox="0 0 24 24"><path d="M17.9 17.9A10.1 10.1 0 0 1 12 19c-6.2 0-10-7-10-7a18.5 18.5 0 0 1 5.1-5.9"/><path d="M9.9 5.2A10 10 0 0 1 12 5c6.2 0 10 7 10 7a18.5 18.5 0 0 1-2.2 3.2"/><line x1="2" y1="2" x2="22" y2="22"/></svg>"#;
const SVG_VOL_ON: &str = r#"<svg viewBox="0 0 24 24"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M19 5a10 10 0 0 1 0 14"/></svg>"#;
const SVG_VOL_MUTE: &str = r#"<svg viewBox="0 0 24 24"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="22" y1="9" x2="16" y2="15"/><line x1="16" y1="9" x2="22" y2="15"/></svg>"#;
const SVG_PIN: &str = r#"<svg viewBox="0 0 24 24"><path d="M12 17v5"/><path d="M8 3h8l-1 6 3 4H6l3-4-1-6z"/></svg>"#;
const SVG_FILTER: &str = r#"<svg viewBox="0 0 24 24"><polygon points="22 3 2 3 10 12.5 10 19 14 21 14 12.5 22 3"/></svg>"#;
const SVG_ALIGN_L: &str = r#"<svg viewBox="0 0 24 24"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="15" y2="12"/><line x1="3" y1="18" x2="18" y2="18"/></svg>"#;
const SVG_ALIGN_R: &str = r#"<svg viewBox="0 0 24 24"><line x1="3" y1="6" x2="21" y2="6"/><line x1="9" y1="12" x2="21" y2="12"/><line x1="6" y1="18" x2="21" y2="18"/></svg>"#;
const SVG_SORT_ASC: &str = r#"<svg viewBox="0 0 24 24"><path d="M11 18h10"/><path d="M11 12h7"/><path d="M11 6h4"/><path d="M6 19V5"/><polyline points="3 8 6 5 9 8"/></svg>"#;
const SVG_SORT_DESC: &str = r#"<svg viewBox="0 0 24 24"><path d="M11 6h10"/><path d="M11 12h7"/><path d="M11 18h4"/><path d="M6 5v14"/><polyline points="3 16 6 19 9 16"/></svg>"#;
const SVG_SCISSORS: &str = r#"<svg viewBox="0 0 24 24"><circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><line x1="20" y1="4" x2="8.1" y2="15.9"/><line x1="14.5" y1="14.5" x2="20" y2="20"/><line x1="8.1" y1="8.1" x2="12" y2="12"/></svg>"#;
const SVG_CROP: &str = r#"<svg viewBox="0 0 24 24"><path d="M6 2v14a2 2 0 0 0 2 2h14"/><path d="M18 22V8a2 2 0 0 0-2-2H2"/></svg>"#;
const SVG_LINK: &str = r#"<svg viewBox="0 0 24 24"><path d="M10 13a5 5 0 0 0 7.5.5l2.5-2.5a5 5 0 0 0-7-7L11.5 5.5"/><path d="M14 11a5 5 0 0 0-7.5-.5L4 13a5 5 0 0 0 7 7l1.5-1.5"/></svg>"#;
const SVG_BOOKMARK: &str = r#"<svg viewBox="0 0 24 24"><path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"/></svg>"#;

#[derive(Deserialize)]
struct Manifest {
    screens: Vec<ScreenSpec>,
}
#[derive(Deserialize)]
struct ScreenSpec {
    id: String,
    file: String,
    targets: Vec<TargetSpec>,
    absent: Vec<AbsentSpec>,
}
#[derive(Deserialize)]
struct TargetSpec {
    name: String,
    cat: String,
    cue: String,
    bbox: [f32; 4],
}
#[derive(Deserialize)]
struct AbsentSpec {
    name: String,
    cue: String,
}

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
    ensure!(bytes.len() % 4 == 0, "invalid base64 len {}", bytes.len());
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0]).ok_or_else(|| anyhow!("bad b64"))?;
        let b = val(chunk[1]).ok_or_else(|| anyhow!("bad b64"))?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2]).ok_or_else(|| anyhow!("bad b64"))?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3]).ok_or_else(|| anyhow!("bad b64"))?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

#[derive(Clone)]
struct FfScene {
    id: &'static str,
    html: String,
    present_queries: Vec<(&'static str, &'static str, &'static str, &'static str, usize, usize)>,
    // (dom_id, slice_tag, name, prompt, swap_pair_key, swap_side)
    absent_queries: Vec<(&'static str, &'static str, &'static str)>,
    // (slice_tag, name, prompt)
}

fn code_studio_html(dark: bool, swapped: bool, only_one: bool) -> String {
    let (bg, bar, panel, text, muted, border, btn_bg, btn_border, accent) = if dark {
        ("#141820", "#1e2430", "#191f2a", "#e6edf5", "#95a3b8", "#2f3848", "#273040", "#3d4a60", "#3b82f6")
    } else {
        ("#f3f5f8", "#ffffff", "#fafbfc", "#1c2430", "#5b6778", "#d5dce6", "#eef2f6", "#c6d0dd", "#2563eb")
    };
    let (s0, s1) = if only_one {
        (("ic_play", SVG_PLAY), ("ic_pin", SVG_PIN))
    } else if !swapped {
        (("ic_play", SVG_PLAY), ("ic_pause", SVG_PAUSE))
    } else {
        (("ic_pause", SVG_PAUSE), ("ic_play", SVG_PLAY))
    };
    let (s2, s3) = if only_one {
        (("ic_lock", SVG_LOCK), ("ic_filter", SVG_FILTER))
    } else if !swapped {
        (("ic_lock", SVG_LOCK), ("ic_unlock", SVG_UNLOCK))
    } else {
        (("ic_unlock", SVG_UNLOCK), ("ic_lock", SVG_LOCK))
    };
    let (s4, s5) = if only_one {
        (("ic_eye", SVG_EYE), ("ic_bookmark", SVG_BOOKMARK))
    } else if !swapped {
        (("ic_eye", SVG_EYE), ("ic_eyeoff", SVG_EYE_OFF))
    } else {
        (("ic_eyeoff", SVG_EYE_OFF), ("ic_eye", SVG_EYE))
    };
    let (s6, s7) = if only_one {
        (("ic_volon", SVG_VOL_ON), ("ic_link", SVG_LINK))
    } else if !swapped {
        (("ic_volon", SVG_VOL_ON), ("ic_volmute", SVG_VOL_MUTE))
    } else {
        (("ic_volmute", SVG_VOL_MUTE), ("ic_volon", SVG_VOL_ON))
    };
    let (s8, s9) = if only_one {
        (("ic_crop", SVG_CROP), ("ic_alignl", SVG_ALIGN_L))
    } else {
        (("ic_pin", SVG_PIN), ("ic_filter", SVG_FILTER))
    };
    format!(
        r#"<!doctype html><html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,-apple-system,sans-serif;}}
body{{width:1920px;height:1080px;overflow:hidden;background:{bg};color:{text};display:flex;flex-direction:column;}}
#topbar{{height:54px;background:{bar};border-bottom:1px solid {border};display:flex;align-items:center;padding:0 20px;gap:14px;}}
.brand{{font-weight:700;font-size:15px;letter-spacing:0.3px;margin-right:16px;}}
.icbtn{{width:34px;height:34px;border-radius:6px;background:{btn_bg};border:1px solid {btn_border};display:flex;align-items:center;justify-content:center;color:{text};padding:0;}}
.icbtn svg{{width:18px;height:18px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;}}
.sep{{width:1px;height:24px;background:{border};margin:0 4px;}}
.actbtn{{height:34px;padding:0 16px;border-radius:6px;background:{accent};color:#fff;border:none;font-weight:600;font-size:14px;margin-left:auto;}}
.secbtn{{height:34px;padding:0 14px;border-radius:6px;background:{btn_bg};color:{text};border:1px solid {btn_border};font-weight:500;font-size:14px;}}
#main{{flex:1;display:flex;min-height:0;}}
#sidebar{{width:260px;background:{panel};border-right:1px solid {border};padding:18px 16px;display:flex;flex-direction:column;gap:10px;}}
.sidehead{{font-size:12px;text-transform:uppercase;color:{muted};letter-spacing:0.8px;margin-bottom:6px;}}
.fileitem{{font-size:14px;padding:6px 10px;border-radius:5px;color:{text};}}
.fileitem.sel{{background:{btn_bg};font-weight:600;}}
#editor{{flex:1;display:flex;flex-direction:column;}}
#codearea{{flex:1;padding:24px 32px;font-family:monospace;font-size:15px;line-height:1.7;color:{muted};}}
#drawer{{height:240px;background:{bar};border-top:1px solid {border};display:flex;flex-direction:column;}}
#drawertabs{{height:42px;border-bottom:1px solid {border};display:flex;align-items:center;padding:0 18px;gap:10px;}}
.dtab{{height:30px;padding:0 14px;border-radius:5px;background:{btn_bg};border:1px solid {btn_border};color:{text};font-size:13px;font-weight:500;}}
#drawerbody{{padding:16px 20px;font-family:monospace;font-size:13px;color:{muted};}}
</style></head><body>
<div id="topbar">
  <div class="brand">Erlkonig Code Studio</div>
  <button id="{s0_id}" class="icbtn">{s0_svg}</button>
  <button id="{s1_id}" class="icbtn">{s1_svg}</button>
  <div class="sep"></div>
  <button id="{s2_id}" class="icbtn">{s2_svg}</button>
  <button id="{s3_id}" class="icbtn">{s3_svg}</button>
  <div class="sep"></div>
  <button id="{s4_id}" class="icbtn">{s4_svg}</button>
  <button id="{s5_id}" class="icbtn">{s5_svg}</button>
  <div class="sep"></div>
  <button id="{s6_id}" class="icbtn">{s6_svg}</button>
  <button id="{s7_id}" class="icbtn">{s7_svg}</button>
  <div class="sep"></div>
  <button id="{s8_id}" class="icbtn">{s8_svg}</button>
  <button id="{s9_id}" class="icbtn">{s9_svg}</button>
  <button id="btn_run_build" class="actbtn">Run Build</button>
  <button id="btn_debug" class="secbtn">Debug</button>
</div>
<div id="main">
  <div id="sidebar">
    <div class="sidehead">Explorer</div>
    <div class="fileitem sel">src/attention.rs</div>
    <div class="fileitem">src/fovea.rs</div>
    <div class="fileitem">src/vision.rs</div>
    <div class="fileitem">src/reflex.rs</div>
    <div class="fileitem">Cargo.toml</div>
  </div>
  <div id="editor">
    <div id="codearea">
      <div>1 &nbsp;&nbsp;pub fn refine_fovea(screen: &amp;[u8], center: (f32, f32)) -&gt; Point &#123;</div>
      <div>2 &nbsp;&nbsp;&nbsp;&nbsp;let crop = extract_padded_window(screen, center, 240, 140);</div>
      <div>3 &nbsp;&nbsp;&nbsp;&nbsp;let upscaled = resize_bilinear(&amp;crop, 960, 560);</div>
      <div>4 &nbsp;&nbsp;&nbsp;&nbsp;pass0_locate(&amp;upscaled)</div>
      <div>5 &nbsp;&nbsp;&#125;</div>
    </div>
    <div id="drawer">
      <div id="drawertabs">
        <button id="tab_terminal" class="dtab">Terminal</button>
        <button id="tab_problems" class="dtab">Problems</button>
        <button id="tab_output" class="dtab">Output</button>
      </div>
      <div id="drawerbody">cargo check --offline ... finished in 1.2s (0 warnings)</div>
    </div>
  </div>
</div>
</body></html>"#,
        s0_id = s0.0, s0_svg = s0.1,
        s1_id = s1.0, s1_svg = s1.1,
        s2_id = s2.0, s2_svg = s2.1,
        s3_id = s3.0, s3_svg = s3.1,
        s4_id = s4.0, s4_svg = s4.1,
        s5_id = s5.0, s5_svg = s5.1,
        s6_id = s6.0, s6_svg = s6.1,
        s7_id = s7.0, s7_svg = s7.1,
        s8_id = s8.0, s8_svg = s8.1,
        s9_id = s9.0, s9_svg = s9.1,
    )
}

fn design_studio_html(dark: bool, swapped: bool) -> String {
    let (bg, bar, canvas, text, muted, border, btn_bg, btn_border, accent) = if dark {
        ("#12151c", "#1d222d", "#181d26", "#e6edf5", "#94a3b8", "#30394a", "#262f3f", "#3e4c63", "#0ea5e9")
    } else {
        ("#eceff4", "#ffffff", "#f8fafc", "#1e293b", "#64748b", "#cbd5e1", "#f1f5f9", "#cbd5e1", "#0284c7")
    };
    let (r0, r1) = if !swapped { (("ic_alignl", SVG_ALIGN_L), ("ic_alignr", SVG_ALIGN_R)) } else { (("ic_alignr", SVG_ALIGN_R), ("ic_alignl", SVG_ALIGN_L)) };
    let (r2, r3) = if !swapped { (("ic_sortasc", SVG_SORT_ASC), ("ic_sortdesc", SVG_SORT_DESC)) } else { (("ic_sortdesc", SVG_SORT_DESC), ("ic_sortasc", SVG_SORT_ASC)) };
    let (r4, r5) = if !swapped { (("ic_scissors", SVG_SCISSORS), ("ic_crop", SVG_CROP)) } else { (("ic_crop", SVG_CROP), ("ic_scissors", SVG_SCISSORS)) };
    let (r6, r7) = (("ic_link", SVG_LINK), ("ic_bookmark", SVG_BOOKMARK));
    format!(
        r#"<!doctype html><html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,-apple-system,sans-serif;}}
body{{width:1920px;height:1080px;overflow:hidden;background:{bg};color:{text};display:flex;flex-direction:column;}}
#header{{height:54px;background:{bar};border-bottom:1px solid {border};display:flex;align-items:center;padding:0 22px;gap:14px;}}
.title{{font-weight:700;font-size:15px;}}
.hbtn{{height:34px;padding:0 15px;border-radius:6px;background:{btn_bg};border:1px solid {btn_border};color:{text};font-size:14px;font-weight:500;}}
.hprim{{height:34px;padding:0 16px;border-radius:6px;background:{accent};border:none;color:#fff;font-size:14px;font-weight:600;margin-left:auto;}}
#work{{flex:1;display:flex;min-height:0;}}
#rail{{width:62px;background:{bar};border-right:1px solid {border};display:flex;flex-direction:column;align-items:center;padding:18px 0;gap:14px;}}
.icbtn{{width:36px;height:36px;border-radius:7px;background:{btn_bg};border:1px solid {btn_border};display:flex;align-items:center;justify-content:center;color:{text};padding:0;}}
.icbtn svg{{width:19px;height:19px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;}}
.hsep{{width:28px;height:1px;background:{border};margin:2px 0;}}
#stage{{flex:1;display:flex;align-items:center;justify-content:center;}}
#artboard{{width:920px;height:620px;background:{canvas};border:2px solid {border};border-radius:10px;padding:36px;display:flex;flex-direction:column;gap:20px;}}
.card{{height:140px;border:1px solid {border};border-radius:8px;padding:20px;color:{muted};font-size:15px;}}
#inspector{{width:300px;background:{bar};border-left:1px solid {border};padding:20px;display:flex;flex-direction:column;gap:14px;}}
.row{{display:flex;justify-content:space-between;font-size:14px;color:{muted};}}
</style></head><body>
<div id="header">
  <div class="title">Vector Canvas Studio</div>
  <button id="btn_layers" class="hbtn">Layers</button>
  <button id="btn_properties" class="hbtn">Properties</button>
  <button id="btn_export_png" class="hprim">Export PNG</button>
  <button id="btn_share" class="hbtn">Share</button>
</div>
<div id="work">
  <div id="rail">
    <button id="{r0_id}" class="icbtn">{r0_svg}</button>
    <button id="{r1_id}" class="icbtn">{r1_svg}</button>
    <div class="hsep"></div>
    <button id="{r2_id}" class="icbtn">{r2_svg}</button>
    <button id="{r3_id}" class="icbtn">{r3_svg}</button>
    <div class="hsep"></div>
    <button id="{r4_id}" class="icbtn">{r4_svg}</button>
    <button id="{r5_id}" class="icbtn">{r5_svg}</button>
    <div class="hsep"></div>
    <button id="{r6_id}" class="icbtn">{r6_svg}</button>
    <button id="{r7_id}" class="icbtn">{r7_svg}</button>
  </div>
  <div id="stage">
    <div id="artboard">
      <div class="card">Frame A — Desktop Schematic (920 x 620)</div>
      <div class="card">Frame B — Left Tool Rail Alignment Study</div>
    </div>
  </div>
  <div id="inspector">
    <div class="title">Inspector</div>
    <div class="row"><span>Width</span><span>920 px</span></div>
    <div class="row"><span>Height</span><span>620 px</span></div>
    <div class="row"><span>Opacity</span><span>100%</span></div>
  </div>
</div>
</body></html>"#,
        r0_id = r0.0, r0_svg = r0.1,
        r1_id = r1.0, r1_svg = r1.1,
        r2_id = r2.0, r2_svg = r2.1,
        r3_id = r3.0, r3_svg = r3.1,
        r4_id = r4.0, r4_svg = r4.1,
        r5_id = r5.0, r5_svg = r5.1,
        r6_id = r6.0, r6_svg = r6.1,
        r7_id = r7.0, r7_svg = r7.1,
    )
}

fn build_heldout_scenes() -> Vec<FfScene> {
    vec![
        FfScene {
            id: "CodeStudio_Light",
            html: code_studio_html(false, false, false),
            present_queries: vec![
                ("btn_run_build", "HO_Labeled", "RunBuild", "Locate the Run Build button.", 0, 0),
                ("btn_debug", "HO_Labeled", "Debug", "Locate the Debug button.", 0, 0),
                ("tab_terminal", "HO_Labeled", "Terminal", "Locate the Terminal tab.", 0, 0),
                ("tab_problems", "HO_Labeled", "Problems", "Locate the Problems tab.", 0, 0),
                ("ic_play", "HO_IconSwap", "Play", "Locate the Play icon.", 1, 0),
                ("ic_pause", "HO_IconSwap", "Pause", "Locate the Pause icon.", 2, 0),
                ("ic_lock", "HO_IconSwap", "Lock", "Locate the Lock icon.", 3, 0),
                ("ic_unlock", "HO_IconSwap", "Unlock", "Locate the Unlock icon.", 4, 0),
                ("ic_eye", "HO_IconSwap", "Eye", "Locate the Eye icon.", 5, 0),
                ("ic_eyeoff", "HO_IconSwap", "EyeOff", "Locate the Eye Off icon.", 6, 0),
                ("ic_volon", "HO_IconSwap", "VolumeOn", "Locate the Volume On icon.", 7, 0),
                ("ic_volmute", "HO_IconSwap", "VolumeMute", "Locate the Mute Volume icon.", 8, 0),
            ],
            absent_queries: vec![
                ("HO_AbsGen", "ABS_Scissors", "Locate the Scissors icon."),
                ("HO_AbsGen", "ABS_Calendar", "Locate the Calendar icon."),
                ("HO_AbsGen", "ABS_Cloud", "Locate the Cloud icon."),
            ],
        },
        FfScene {
            id: "CodeStudio_Dark_Swap",
            html: code_studio_html(true, true, false),
            present_queries: vec![
                ("btn_run_build", "HO_Labeled", "RunBuild", "Locate the Run Build button.", 0, 0),
                ("btn_debug", "HO_Labeled", "Debug", "Locate the Debug button.", 0, 0),
                ("tab_terminal", "HO_Labeled", "Terminal", "Locate the Terminal tab.", 0, 0),
                ("tab_problems", "HO_Labeled", "Problems", "Locate the Problems tab.", 0, 0),
                ("ic_play", "HO_IconSwap", "Play", "Locate the Play icon.", 1, 1),
                ("ic_pause", "HO_IconSwap", "Pause", "Locate the Pause icon.", 2, 1),
                ("ic_lock", "HO_IconSwap", "Lock", "Locate the Lock icon.", 3, 1),
                ("ic_unlock", "HO_IconSwap", "Unlock", "Locate the Unlock icon.", 4, 1),
                ("ic_eye", "HO_IconSwap", "Eye", "Locate the Eye icon.", 5, 1),
                ("ic_eyeoff", "HO_IconSwap", "EyeOff", "Locate the Eye Off icon.", 6, 1),
                ("ic_volon", "HO_IconSwap", "VolumeOn", "Locate the Volume On icon.", 7, 1),
                ("ic_volmute", "HO_IconSwap", "VolumeMute", "Locate the Mute Volume icon.", 8, 1),
            ],
            absent_queries: vec![
                ("HO_AbsGen", "ABS_Scissors", "Locate the Scissors icon."),
                ("HO_AbsGen", "ABS_Calendar", "Locate the Calendar icon."),
                ("HO_AbsGen", "ABS_Cloud", "Locate the Cloud icon."),
            ],
        },
        FfScene {
            id: "DesignStudio_Light",
            html: design_studio_html(false, false),
            present_queries: vec![
                ("btn_export_png", "HO_Labeled", "ExportPNG", "Locate the Export PNG button.", 0, 0),
                ("btn_layers", "HO_Labeled", "Layers", "Locate the Layers button.", 0, 0),
                ("btn_properties", "HO_Labeled", "Properties", "Locate the Properties button.", 0, 0),
                ("btn_share", "HO_Labeled", "Share", "Locate the Share button.", 0, 0),
                ("ic_alignl", "HO_IconSwap", "AlignLeft", "Locate the Align Left icon.", 9, 0),
                ("ic_alignr", "HO_IconSwap", "AlignRight", "Locate the Align Right icon.", 10, 0),
                ("ic_sortasc", "HO_IconSwap", "SortAsc", "Locate the Sort Ascending icon.", 11, 0),
                ("ic_sortdesc", "HO_IconSwap", "SortDesc", "Locate the Sort Descending icon.", 12, 0),
                ("ic_scissors", "HO_IconSwap", "Scissors", "Locate the Scissors icon.", 13, 0),
                ("ic_crop", "HO_IconSwap", "Crop", "Locate the Crop icon.", 14, 0),
            ],
            absent_queries: vec![
                ("HO_AbsGen", "ABS_Play", "Locate the Play icon."),
                ("HO_AbsGen", "ABS_Lock", "Locate the Lock icon."),
                ("HO_AbsGen", "ABS_VolumeOn", "Locate the Volume On icon."),
            ],
        },
        FfScene {
            id: "DesignStudio_Dark_Swap",
            html: design_studio_html(true, true),
            present_queries: vec![
                ("btn_export_png", "HO_Labeled", "ExportPNG", "Locate the Export PNG button.", 0, 0),
                ("btn_layers", "HO_Labeled", "Layers", "Locate the Layers button.", 0, 0),
                ("btn_properties", "HO_Labeled", "Properties", "Locate the Properties button.", 0, 0),
                ("btn_share", "HO_Labeled", "Share", "Locate the Share button.", 0, 0),
                ("ic_alignl", "HO_IconSwap", "AlignLeft", "Locate the Align Left icon.", 9, 1),
                ("ic_alignr", "HO_IconSwap", "AlignRight", "Locate the Align Right icon.", 10, 1),
                ("ic_sortasc", "HO_IconSwap", "SortAsc", "Locate the Sort Ascending icon.", 11, 1),
                ("ic_sortdesc", "HO_IconSwap", "SortDesc", "Locate the Sort Descending icon.", 12, 1),
                ("ic_scissors", "HO_IconSwap", "Scissors", "Locate the Scissors icon.", 13, 1),
                ("ic_crop", "HO_IconSwap", "Crop", "Locate the Crop icon.", 14, 1),
            ],
            absent_queries: vec![
                ("HO_AbsGen", "ABS_Play", "Locate the Play icon."),
                ("HO_AbsGen", "ABS_Lock", "Locate the Lock icon."),
                ("HO_AbsGen", "ABS_VolumeOn", "Locate the Volume On icon."),
            ],
        },
        FfScene {
            id: "MirrorOnly_Light",
            html: code_studio_html(false, false, true),
            present_queries: vec![
                ("ic_play", "HO_MirrorPres", "Play", "Locate the Play icon.", 0, 0),
                ("ic_lock", "HO_MirrorPres", "Lock", "Locate the Lock icon.", 0, 0),
                ("ic_eye", "HO_MirrorPres", "Eye", "Locate the Eye icon.", 0, 0),
                ("ic_volon", "HO_MirrorPres", "VolumeOn", "Locate the Volume On icon.", 0, 0),
            ],
            absent_queries: vec![
                ("HO_MirrorAbs", "ABS_MIRROR_Pause", "Locate the Pause icon."),
                ("HO_MirrorAbs", "ABS_MIRROR_Unlock", "Locate the Unlock icon."),
                ("HO_MirrorAbs", "ABS_MIRROR_EyeOff", "Locate the Eye Off icon."),
                ("HO_MirrorAbs", "ABS_MIRROR_VolumeMute", "Locate the Mute Volume icon."),
            ],
        },
        FfScene {
            id: "MirrorOnly_Dark",
            html: code_studio_html(true, false, true),
            present_queries: vec![
                ("ic_play", "HO_MirrorPres", "Play", "Locate the Play icon.", 0, 0),
                ("ic_lock", "HO_MirrorPres", "Lock", "Locate the Lock icon.", 0, 0),
                ("ic_eye", "HO_MirrorPres", "Eye", "Locate the Eye icon.", 0, 0),
                ("ic_volon", "HO_MirrorPres", "VolumeOn", "Locate the Volume On icon.", 0, 0),
            ],
            absent_queries: vec![
                ("HO_MirrorAbs", "ABS_MIRROR_Pause", "Locate the Pause icon."),
                ("HO_MirrorAbs", "ABS_MIRROR_Unlock", "Locate the Unlock icon."),
                ("HO_MirrorAbs", "ABS_MIRROR_EyeOff", "Locate the Eye Off icon."),
                ("HO_MirrorAbs", "ABS_MIRROR_VolumeMute", "Locate the Mute Volume icon."),
            ],
        },
    ]
}

struct LocalHttpServer {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl LocalHttpServer {
    fn start(htmls: Vec<String>) -> Result<Self> {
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
                        let idx: usize = req
                            .split("idx=")
                            .nth(1)
                            .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(0);
                        let body = &htmls[idx.min(htmls.len() - 1)];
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
            .context("spawn firefox")?;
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
        let _ = m.call("WebDriver:SetWindowRect", json!({ "width": FF_W, "height": FF_H + 86 }))?;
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

    fn exec_js(&mut self, script: &str) -> Result<Value> {
        Ok(self.call("WebDriver:ExecuteScript", json!({ "script": script, "args": [] }))?["value"].clone())
    }

    fn navigate_and_size(&mut self, url: &str) -> Result<(usize, usize)> {
        let _ = self.call("WebDriver:Navigate", json!({ "url": url }))?;
        let v = self.exec_js("return [window.innerWidth, window.innerHeight, window.outerWidth, window.outerHeight];")?;
        let (iw, ih, ow, oh) = (
            v[0].as_u64().unwrap_or(0) as i64,
            v[1].as_u64().unwrap_or(0) as i64,
            v[2].as_u64().unwrap_or(FF_W as u64) as i64,
            v[3].as_u64().unwrap_or((FF_H + 86) as u64) as i64,
        );
        if iw != FF_W as i64 || ih != FF_H as i64 {
            let _ = self.call(
                "WebDriver:SetWindowRect",
                json!({ "width": ow + (FF_W as i64 - iw), "height": oh + (FF_H as i64 - ih) }),
            )?;
        }
        let v2 = self.exec_js("return [window.innerWidth, window.innerHeight];")?;
        Ok((v2[0].as_u64().unwrap_or(0) as usize, v2[1].as_u64().unwrap_or(0) as usize))
    }

    fn screenshot_rgb8(&mut self) -> Result<(Vec<u8>, usize, usize)> {
        let val = self.call("WebDriver:TakeScreenshot", json!({ "full": false }))?;
        let b64 = val["value"].as_str().ok_or_else(|| anyhow!("missing screenshot b64"))?;
        let png = decode_base64(b64)?;
        let img = image::load_from_memory(&png)?.to_rgb8();
        let (w, h) = img.dimensions();
        Ok((img.into_raw(), w as usize, h as usize))
    }

    fn dom_bbox(&mut self, dom_id: &str) -> Result<[f32; 4]> {
        let js = format!(
            "const el = document.getElementById({dom_id:?}); if (!el) return null; const r = el.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom];"
        );
        let v = self.exec_js(&js)?;
        ensure!(v.is_array(), "missing DOM element {dom_id}");
        Ok([
            v[0].as_f64().unwrap() as f32,
            v[1].as_f64().unwrap() as f32,
            v[2].as_f64().unwrap() as f32,
            v[3].as_f64().unwrap() as f32,
        ])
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

fn edge_dist(px: f32, py: f32, b: [f32; 4]) -> f32 {
    let dx = if px < b[0] { b[0] - px } else if px > b[2] { px - b[2] } else { 0.0 };
    let dy = if py < b[1] { b[1] - py } else if py > b[3] { py - b[3] } else { 0.0 };
    (dx * dx + dy * dy).sqrt()
}

fn median(mut xs: Vec<f32>) -> f32 {
    if xs.is_empty() { return 0.0; }
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    if n % 2 == 1 { xs[n / 2] } else { 0.5 * (xs[n / 2 - 1] + xs[n / 2]) }
}

fn auroc(pos: &[f32], neg: &[f32]) -> f64 {
    if pos.is_empty() || neg.is_empty() { return f64::NAN; }
    let mut wins = 0.0f64;
    for &p in pos {
        for &n in neg {
            if p > n { wins += 1.0; } else if p == n { wins += 0.5; }
        }
    }
    wins / ((pos.len() * neg.len()) as f64)
}

fn zero_fa_recall(pos: &[f32], neg: &[f32]) -> usize {
    let max_n = neg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    pos.iter().filter(|&&p| p > max_n).count()
}

fn exact_2d_or(pos: &[(f32, f32)], neg: &[(f32, f32)]) -> usize {
    let max_nx = neg.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
    let max_ny = neg.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
    pos.iter().filter(|&&(x, y)| x > max_nx || y > max_ny).count()
}

/// Extract a target-blind `nat_w x nat_h` native-pixel window centered on `(cx, cy)`,
/// edge-clamping pixels outside `[0..ow, 0..oh]` so top/bottom/side toolbar buttons stay
/// centered inside the foveal crop and never touch crop row 0.
fn extract_centered_edge_clamped_crop(
    rgb: &[u8],
    ow: usize,
    oh: usize,
    cx: f32,
    cy: f32,
    nat_w: usize,
    nat_h: usize,
) -> (Vec<u8>, isize, isize) {
    let x0 = cx.round() as isize - (nat_w as isize / 2);
    let y0 = cy.round() as isize - (nat_h as isize / 2);
    let mut out = vec![0u8; nat_w * nat_h * 3];
    for dy in 0..nat_h {
        let sy = (y0 + dy as isize).clamp(0, oh as isize - 1) as usize;
        for dx in 0..nat_w {
            let sx = (x0 + dx as isize).clamp(0, ow as isize - 1) as usize;
            let si = (sy * ow + sx) * 3;
            let di = (dy * nat_w + dx) * 3;
            out[di..di + 3].copy_from_slice(&rgb[si..si + 3]);
        }
    }
    (out, x0, y0)
}

struct Pass0All {
    l5_mean: Vec<f32>,
    l11_mean: Vec<f32>,
    l11_h01: Vec<f32>,
    l17_mean: Vec<f32>,
    heads: Vec<(usize, usize, Vec<f32>)>,
}

fn run_pass0_all(model: &Arc<MiniModel>, feats: &[f32], n_tok: usize, prompt: &str) -> Result<Pass0All> {
    let tok = model.content_tokenizer();
    let sys_ids = tok.encode("Thinking effort level: 0", false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    let q_ids = tok.encode(prompt, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
    let img_id = model.image_token_id();
    let mut ids = Vec::with_capacity(sys_ids.len() + n_tok + q_ids.len() + 12);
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
        for (h, m) in v.per_head_mass.iter().enumerate() {
            heads.push((v.layer, h, m.clone()));
        }
    }
    heads.sort_by_key(|(l, h, _)| (*l, *h));
    Ok(Pass0All { l5_mean: l5.unwrap(), l11_mean: l11.unwrap(), l11_h01: h01.unwrap(), l17_mean: l17.unwrap(), heads })
}

struct HeadIndices {
    top6: [usize; 6],
    icon3: [usize; 3],
    clean9_l5: [usize; 3],
    clean9_l11: [usize; 3],
    clean9_l17: [usize; 3],
}

impl HeadIndices {
    fn from_heads(heads: &[(usize, usize, Vec<f32>)]) -> Result<Self> {
        let find = |l: usize, h: usize| -> Result<usize> {
            heads.iter().position(|(ll, hh, _)| *ll == l && *hh == h)
                .ok_or_else(|| anyhow!("missing head L{l}_h{h}"))
        };
        Ok(Self {
            top6: std::array::from_fn(|i| find(PASS0_PRESENCE_CLUSTER_HEADS[i].0, PASS0_PRESENCE_CLUSTER_HEADS[i].1).unwrap()),
            icon3: std::array::from_fn(|i| find(ICON_TOP3_SPECS[i].0, ICON_TOP3_SPECS[i].1).unwrap()),
            clean9_l5: std::array::from_fn(|i| find(CLEAN9_L5_SPECS[i].0, CLEAN9_L5_SPECS[i].1).unwrap()),
            clean9_l11: std::array::from_fn(|i| find(CLEAN9_L11_SPECS[i].0, CLEAN9_L11_SPECS[i].1).unwrap()),
            clean9_l17: std::array::from_fn(|i| find(CLEAN9_L17_SPECS[i].0, CLEAN9_L17_SPECS[i].1).unwrap()),
        })
    }
}

struct ReadoutEval {
    u: f32,
    v: f32,
    coloc_top6: f32,
    peak_l5: f32,
    peak_h01: f32,
    def_acc: bool,
    str_acc: bool,
}

fn eval_heads_on_pass0(
    neut: &Pass0All,
    cue: &Pass0All,
    grid: (usize, usize),
    img_size: (usize, usize, usize),
    hi: &HeadIndices,
) -> Result<(ReadoutEval, ReadoutEval, ReadoutEval)> {
    let n = grid.0 * grid.1;
    let cfg_cp0 = AttentionPointerConfig::ui_default();
    let gate_def = PresenceGate::dual_default();
    let gate_str = PresenceGate::dual_strict();

    let pt_cp0 = readout_pass0_visits_with_head(
        &cue.l5_mean, &cue.l11_mean, &cue.l17_mean, Some(&cue.l11_h01),
        Some((&neut.l5_mean, &neut.l11_mean, &neut.l17_mean)), Some(&neut.l11_h01),
        grid, Some(img_size), cfg_cp0,
    )?;

    let cue_top6: [&[f32]; 6] = std::array::from_fn(|i| cue.heads[hi.top6[i]].2.as_slice());
    let neut_top6: [&[f32]; 6] = std::array::from_fn(|i| neut.heads[hi.top6[i]].2.as_slice());

    let aligned_head = |idx: usize| -> Result<Vec<f32>> {
        let (layer, _, ref cm) = cue.heads[idx];
        let (_, _, ref nm) = neut.heads[idx];
        let sub = neutral_subtract_map(cm, nm)?;
        Ok(if layer < 17 { shift_causal_lag_1(&sub) } else { sub })
    };

    // Icon_Top3 map
    let mut icon3_map = vec![0.0f32; n];
    for &idx in &hi.icon3 {
        let m = aligned_head(idx)?;
        for j in 0..n { icon3_map[j] += m[j] / 3.0; }
    }
    let (iu, iv, _, _) = centroid_3x3_local(&icon3_map, grid, Some(img_size), cfg_cp0.centroid_rel_threshold)?;

    // Clean_9 layer-balanced map
    let mut clean9_map = vec![0.0f32; n];
    for group in [&hi.clean9_l5, &hi.clean9_l11, &hi.clean9_l17] {
        for &idx in group {
            let m = aligned_head(idx)?;
            for j in 0..n { clean9_map[j] += m[j] / 9.0; }
        }
    }
    let (cu, cv, _, _) = centroid_3x3_local(&clean9_map, grid, Some(img_size), cfg_cp0.centroid_rel_threshold)?;

    let cp0_eval = ReadoutEval {
        u: pt_cp0.u,
        v: pt_cp0.v,
        coloc_top6: coloc_cluster_mass(&cue_top6, Some(&neut_top6), grid, pt_cp0.u, pt_cp0.v)?,
        peak_l5: pt_cp0.peak_l5_mass,
        peak_h01: pt_cp0.peak_l11_h01_mass,
        def_acc: decide_ui_click(pt_cp0, gate_def)?.accepted,
        str_acc: decide_ui_click(pt_cp0, gate_str)?.accepted,
    };
    let icon3_eval = ReadoutEval {
        u: iu,
        v: iv,
        coloc_top6: coloc_cluster_mass(&cue_top6, Some(&neut_top6), grid, iu, iv)?,
        peak_l5: pt_cp0.peak_l5_mass,
        peak_h01: pt_cp0.peak_l11_h01_mass,
        def_acc: cp0_eval.def_acc,
        str_acc: cp0_eval.str_acc,
    };
    let clean9_eval = ReadoutEval {
        u: cu,
        v: cv,
        coloc_top6: coloc_cluster_mass(&cue_top6, Some(&neut_top6), grid, cu, cv)?,
        peak_l5: pt_cp0.peak_l5_mass,
        peak_h01: pt_cp0.peak_l11_h01_mass,
        def_acc: cp0_eval.def_acc,
        str_acc: cp0_eval.str_acc,
    };
    Ok((cp0_eval, icon3_eval, clean9_eval))
}

struct FovealOut {
    px_cp0: f32,
    py_cp0: f32,
    top6_cp0: f32,
    l5_cp0: f32,
    h01_cp0: f32,
    def_acc_cp0: bool,
    str_acc_cp0: bool,
    px_c9: f32,
    py_c9: f32,
    top6_c9: f32,
    ms: f64,
}

fn run_target_blind_foveal_pass2(
    model: &Arc<MiniModel>,
    orig_rgb: &[u8],
    ow: usize,
    oh: usize,
    prop_u: f32,
    prop_v: f32,
    neutral: &str,
    prompt: &str,
    hi: &HeadIndices,
) -> Result<FovealOut> {
    let t0 = Instant::now();
    let cx = prop_u * ow as f32;
    let cy = prop_v * oh as f32;
    let (crop_nat, x0_signed, y0_signed) =
        extract_centered_edge_clamped_crop(orig_rgb, ow, oh, cx, cy, FOV_NAT_W, FOV_NAT_H);
    let up_w = FOV_NAT_W * FOV_SCALE;
    let up_h = FOV_NAT_H * FOV_SCALE;
    let up_rgb = resize_rgb8_bilinear(&crop_nat, FOV_NAT_W, FOV_NAT_H, up_w, up_h)?;
    let geom = model.vision_geometry()?;
    let tile_px = geom.tile();
    ensure!(tile_px == 40 && up_w == 960 && up_h == 560, "expected 40px tile & 960x560 crop");
    let raster = mary::models::inkling2_loop::vision_input::Raster {
        width: up_w,
        height: up_h,
        pixels: mary::models::inkling2_loop::vision_input::Pixels::Rgb8(&up_rgb),
    };
    let img_toks = mary::models::inkling2_loop::vision_input::preprocess(geom, raster)
        .map_err(|e| anyhow!("foveal preprocess: {e}"))?;
    let mut projs = model.project_images(std::slice::from_ref(&img_toks))?;
    let feats = projs.pop().ok_or_else(|| anyhow!("empty foveal project"))?.values;
    let n_tok = img_toks.grid.0 * img_toks.grid.1;
    let neut = run_pass0_all(model, &feats, n_tok, neutral)?;
    let cue = run_pass0_all(model, &feats, n_tok, prompt)?;
    let (ev_cp0, _, ev_c9) = eval_heads_on_pass0(&neut, &cue, img_toks.grid, (up_w, up_h, tile_px), hi)?;

    let to_screen = |u: f32, v: f32| -> (f32, f32) {
        let sx = (x0_signed as f32 + u * FOV_NAT_W as f32).clamp(0.0, (ow - 1) as f32);
        let sy = (y0_signed as f32 + v * FOV_NAT_H as f32).clamp(0.0, (oh - 1) as f32);
        (sx, sy)
    };
    let (px_cp0, py_cp0) = to_screen(ev_cp0.u, ev_cp0.v);
    let (px_c9, py_c9) = to_screen(ev_c9.u, ev_c9.v);
    Ok(FovealOut {
        px_cp0,
        py_cp0,
        top6_cp0: ev_cp0.coloc_top6,
        l5_cp0: ev_cp0.peak_l5,
        h01_cp0: ev_cp0.peak_h01,
        def_acc_cp0: ev_cp0.def_acc,
        str_acc_cp0: ev_cp0.str_acc,
        px_c9,
        py_c9,
        top6_c9: ev_c9.coloc_top6,
        ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

struct Row {
    slice: &'static str, // Real7, HO_Labeled, HO_IconSwap, HO_MirrorPres, HO_AbsGen, HO_MirrorAbs
    screen: String,
    name: String,
    present: bool,
    swap_pair: usize,
    swap_side: usize,
    // Pass 1 full-screen
    p1_ms: f64,
    cp0_hit: bool, cp0_ctr: f32, cp0_def: bool, cp0_str: bool,
    cp0_top6: f32, cp0_l5: f32, cp0_h01: f32,
    icon3_hit: bool, icon3_ctr: f32, icon3_top6: f32,
    c9_hit: bool, c9_ctr: f32, c9_top6: f32,
    // Pass 2 foveal from CP0_Prod proposal
    f_cp0_cp0_hit: bool, f_cp0_cp0_ctr: f32, f_cp0_cp0_top6: f32,
    f_cp0_def: bool, f_cp0_str: bool, f_cp0_l5: f32, f_cp0_h01: f32,
    f_cp0_c9_hit: bool, f_cp0_c9_ctr: f32, f_cp0_c9_top6: f32,
    f_cp0_ms: f64,
    // Pass 2 foveal from Clean_9 proposal
    f_c9_cp0_hit: bool, f_c9_cp0_ctr: f32, f_c9_cp0_top6: f32,
    f_c9_def: bool, f_c9_str: bool, f_c9_l5: f32, f_c9_h01: f32,
    f_c9_c9_hit: bool, f_c9_c9_ctr: f32, f_c9_c9_top6: f32,
    f_c9_ms: f64,
}

fn summarize_slice(title: &str, pos_rows: &[&Row], neg_rows: &[&Row]) {
    let np = pos_rows.len();
    let na = neg_rows.len();
    println!("\n============================================================================================================");
    println!("SLICE: {title} (nP={np}, nA={na})");
    println!("============================================================================================================");

    let count_sw2w = |hit_fn: fn(&Row) -> bool| -> (usize, usize) {
        let mut pairs: std::collections::BTreeMap<usize, [bool; 2]> = std::collections::BTreeMap::new();
        for r in pos_rows {
            if r.swap_pair > 0 {
                let e = pairs.entry(r.swap_pair).or_insert([false, false]);
                e[r.swap_side] = hit_fn(r);
            }
        }
        let tot = pairs.len();
        let both = pairs.values().filter(|&&v| v[0] && v[1]).count();
        (both, tot)
    };

    let print_loc = |label: &str, hit_fn: fn(&Row) -> bool, ctr_fn: fn(&Row) -> f32| {
        let hits = pos_rows.iter().filter(|r| hit_fn(r)).count();
        let med = median(pos_rows.iter().map(|r| ctr_fn(r)).collect());
        let (sw, stot) = count_sw2w(hit_fn);
        if stot > 0 {
            println!("  {:<28} : {:2}/{:2} ({:5.1}%) Med={:5.1}px | Sw2W={:2}/{:2}", label, hits, np, 100.0 * hits as f64 / np.max(1) as f64, med, sw, stot);
        } else {
            println!("  {:<28} : {:2}/{:2} ({:5.1}%) Med={:5.1}px", label, hits, np, 100.0 * hits as f64 / np.max(1) as f64, med);
        }
    };
    println!("  --- Localization ---");
    print_loc("P1 CP0_Prod (main)", |r| r.cp0_hit, |r| r.cp0_ctr);
    print_loc("P1 Icon_Top3 (frozen)", |r| r.icon3_hit, |r| r.icon3_ctr);
    print_loc("P1 Clean_9 (frozen)", |r| r.c9_hit, |r| r.c9_ctr);
    print_loc("P2 Foveal4x(CP0 -> CP0)", |r| r.f_cp0_cp0_hit, |r| r.f_cp0_cp0_ctr);
    print_loc("P2 Foveal4x(CP0 -> Clean_9)", |r| r.f_cp0_c9_hit, |r| r.f_cp0_c9_ctr);
    print_loc("P2 Foveal4x(Clean_9 -> CP0)", |r| r.f_c9_cp0_hit, |r| r.f_c9_cp0_ctr);
    print_loc("P2 Foveal4x(Clean_9 -> C9)", |r| r.f_c9_c9_hit, |r| r.f_c9_c9_ctr);

    println!("  --- Shipped Dual Preset Checks (Pisib db112d79: right / wrong_acc / abs_fa) ---");
    let print_gate = |label: &str, hit_fn: fn(&Row) -> bool, acc_fn: fn(&Row) -> bool| {
        let right = pos_rows.iter().filter(|r| hit_fn(r) && acc_fn(r)).count();
        let wrong_acc = pos_rows.iter().filter(|r| !hit_fn(r) && acc_fn(r)).count();
        let abs_fa = neg_rows.iter().filter(|r| acc_fn(r)).count();
        println!("  {:<28} : right={:2}/{:2} | wrong_acc={:2}/{:2} | abs_fa={:2}/{:2}", label, right, np, wrong_acc, np, abs_fa, na);
    };
    print_gate("P1 CP0 + dual_default", |r| r.cp0_hit, |r| r.cp0_def);
    print_gate("P1 CP0 + dual_strict", |r| r.cp0_hit, |r| r.cp0_str);
    print_gate("P2 Fov(CP0->CP0) + dual_def", |r| r.f_cp0_cp0_hit, |r| r.f_cp0_def);
    print_gate("P2 Fov(CP0->CP0) + dual_str", |r| r.f_cp0_cp0_hit, |r| r.f_cp0_str);
    print_gate("P2 Fov(C9->CP0)  + dual_def", |r| r.f_c9_cp0_hit, |r| r.f_c9_def);
    print_gate("P2 Fov(C9->CP0)  + dual_str", |r| r.f_c9_cp0_hit, |r| r.f_c9_str);

    if na > 0 {
        println!("  --- Presence & Hit-vs-Bad Separation (PA = Pres vs Abs; HA = RightHit vs Wrong+Abs) ---");
        let print_sep = |label: &str, hit_fn: fn(&Row) -> bool, sc_fn: fn(&Row) -> f32| {
            let p_pa: Vec<f32> = pos_rows.iter().map(|r| sc_fn(r)).collect();
            let n_pa: Vec<f32> = neg_rows.iter().map(|r| sc_fn(r)).collect();
            let p_ha: Vec<f32> = pos_rows.iter().filter(|r| hit_fn(r)).map(|r| sc_fn(r)).collect();
            let mut n_ha: Vec<f32> = pos_rows.iter().filter(|r| !hit_fn(r)).map(|r| sc_fn(r)).collect();
            n_ha.extend(neg_rows.iter().map(|r| sc_fn(r)));
            println!(
                "  {:<34} | PA AUC={:.4} 0FA={:2}/{:2} | HA AUC={:.4} 0Bad={:2}/{:2}",
                label, auroc(&p_pa, &n_pa), zero_fa_recall(&p_pa, &n_pa), np,
                auroc(&p_ha, &n_ha), zero_fa_recall(&p_ha, &n_ha), np
            );
        };
        print_sep("P1 Glob_L5 @ CP0 (fixed)", |r| r.cp0_hit, |r| r.cp0_l5);
        print_sep("P1 Glob_h01 @ CP0 (fixed)", |r| r.cp0_hit, |r| r.cp0_h01);
        print_sep("P1 Top6_Coloc @ CP0 (fixed)", |r| r.cp0_hit, |r| r.cp0_top6);
        print_sep("P1 Top6_Coloc @ Icon_Top3 (moved)", |r| r.icon3_hit, |r| r.icon3_top6);
        print_sep("P1 Top6_Coloc @ Clean_9 (moved)", |r| r.c9_hit, |r| r.c9_top6);
        print_sep("P2 Fov(CP0->CP0) Glob_L5", |r| r.f_cp0_cp0_hit, |r| r.f_cp0_l5);
        print_sep("P2 Fov(CP0->CP0) Glob_h01", |r| r.f_cp0_cp0_hit, |r| r.f_cp0_h01);
        print_sep("P2 Fov(CP0->CP0) Top6_Coloc", |r| r.f_cp0_cp0_hit, |r| r.f_cp0_cp0_top6);
        print_sep("P2 Fov(CP0->C9)  Top6_Coloc", |r| r.f_cp0_c9_hit, |r| r.f_cp0_c9_top6);
        print_sep("P2 Fov(C9->CP0)  Glob_L5", |r| r.f_c9_cp0_hit, |r| r.f_c9_l5);
        print_sep("P2 Fov(C9->CP0)  Glob_h01", |r| r.f_c9_cp0_hit, |r| r.f_c9_h01);
        print_sep("P2 Fov(C9->CP0)  Top6_Coloc", |r| r.f_c9_cp0_hit, |r| r.f_c9_cp0_top6);
        print_sep("P2 Fov(C9->C9)   Top6_Coloc", |r| r.f_c9_c9_hit, |r| r.f_c9_c9_top6);

        // 2D OR HA ceilings (0 wrong accepts & 0 absent FA)
        let or_ceil = |hit_fn: fn(&Row) -> bool, x_fn: fn(&Row) -> f32, y_fn: fn(&Row) -> f32| -> usize {
            let pos: Vec<(f32, f32)> = pos_rows.iter().filter(|r| hit_fn(r)).map(|r| (x_fn(r), y_fn(r))).collect();
            let mut neg: Vec<(f32, f32)> = pos_rows.iter().filter(|r| !hit_fn(r)).map(|r| (x_fn(r), y_fn(r))).collect();
            neg.extend(neg_rows.iter().map(|r| (x_fn(r), y_fn(r))));
            exact_2d_or(&pos, &neg)
        };
        println!(
            "  2D HA 0-Bad OR ceiling: P1 CP0(L5,h01)={}/{} | P1 CP0(Top6,h01)={}/{} | P2 Fov(C9->C9)(Top6,P1_Top6)={}/{}",
            or_ceil(|r| r.cp0_hit, |r| r.cp0_l5, |r| r.cp0_h01), np,
            or_ceil(|r| r.cp0_hit, |r| r.cp0_top6, |r| r.cp0_h01), np,
            or_ceil(|r| r.f_c9_c9_hit, |r| r.f_c9_c9_top6, |r| r.c9_top6), np,
        );
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("MARY_PILE").ok()).ok_or_else(|| anyhow!("pass --pile or MARY_PILE"))?);
    let manifest_path = PathBuf::from(arg(&args, "--manifest").ok_or_else(|| anyhow!("pass --manifest"))?);
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;
    let tsv_path = arg(&args, "--tsv").map(PathBuf::from);
    let profile_dir = PathBuf::from(arg(&args, "--profile-dir").unwrap_or_else(|| "/tmp/ff-clean-foveal-oos".into()));

    // 1. Capture all 6 brand-new HeldOut_UI_v1 screens in headless Firefox at exact 1920x1080
    let ff_scenes = build_heldout_scenes();
    let server = LocalHttpServer::start(ff_scenes.iter().map(|s| s.html.clone()).collect())?;
    let port_sock = TcpListener::bind("127.0.0.1:0")?;
    let mport = port_sock.local_addr()?.port();
    drop(port_sock);
    let mut marionette = Marionette::launch(profile_dir, mport)?;

    struct CapturedFf {
        scene: FfScene,
        rgb: Vec<u8>,
        w: usize,
        h: usize,
        bboxes: Vec<[f32; 4]>,
    }
    let mut captured_ff = Vec::with_capacity(ff_scenes.len());
    for (idx, sc) in ff_scenes.into_iter().enumerate() {
        let url = format!("http://127.0.0.1:{}/?idx={idx}", server.port);
        let (iw, ih) = marionette.navigate_and_size(&url)?;
        ensure!(iw == FF_W && ih == FF_H, "viewport mismatch {iw}x{ih} != {FF_W}x{FF_H}");
        let (rgb, sw, sh) = marionette.screenshot_rgb8()?;
        ensure!(sw == FF_W && sh == FF_H, "screenshot mismatch {sw}x{sh} != {FF_W}x{FF_H}");
        let mut bboxes = Vec::with_capacity(sc.present_queries.len());
        for q in &sc.present_queries {
            let b = marionette.dom_bbox(q.0)?;
            ensure!(b[2] > b[0] && b[3] > b[1], "empty bbox for {} on {}", q.0, sc.id);
            bboxes.push(b);
        }
        println!("DOM_AUDIT {:<24} {}x{} targets={} absent={}", sc.id, sw, sh, bboxes.len(), sc.absent_queries.len());
        captured_ff.push(CapturedFf { scene: sc, rgb, w: sw, h: sh, bboxes });
    }
    drop(marionette);
    drop(server);

    // 2. Open Mini Pass-0 once on GPU
    let _cuda_warmup = burn::tensor::Tensor::<burn::backend::Cuda, 1>::zeros([1], &Default::default());
    let t0 = Instant::now();
    let model = Arc::new(MiniModel::open_pass0_only(&pile, handle, root)?);
    println!("MINI_PASS0_OPENED ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    let _ = std::io::stdout().flush();

    let neutral = "Describe this screen.";
    let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;
    let base_dir = manifest_path.parent().unwrap().to_path_buf();

    let mut head_indices: Option<HeadIndices> = None;
    let mut rows: Vec<Row> = Vec::new();

    let score_px = |px: f32, py: f32, present: bool, bbox: [f32; 4], tol_px: f32| -> (bool, f32) {
        if !present { return (false, 0.0); }
        let cx = 0.5 * (bbox[0] + bbox[2]);
        let cy = 0.5 * (bbox[1] + bbox[3]);
        (edge_dist(px, py, bbox) <= tol_px, ((px - cx).powi(2) + (py - cy).powi(2)).sqrt())
    };

    // Helper to evaluate one query (Pass 1 + both independent target-blind Pass 2 foveal arms)
    let mut run_query = |slice: &'static str,
                         screen: &str,
                         name: String,
                         present: bool,
                         bbox: [f32; 4],
                         tol_px: f32,
                         swap_pair: usize,
                         swap_side: usize,
                         orig_rgb: &[u8],
                         ow: usize,
                         oh: usize,
                         base_feats: &[f32],
                         base_grid: (usize, usize),
                         base_img_size: (usize, usize, usize),
                         neut_all: &Pass0All,
                         hi: &HeadIndices,
                         prompt: &str|
     -> Result<()> {
        let n_tok = base_grid.0 * base_grid.1;
        let tp1 = Instant::now();
        let cue_all = run_pass0_all(&model, base_feats, n_tok, prompt)?;
        let p1_ms = tp1.elapsed().as_secs_f64() * 1e3;
        let (cp0, icon3, c9) = eval_heads_on_pass0(neut_all, &cue_all, base_grid, base_img_size, hi)?;
        let (cp0_hit, cp0_ctr) = score_px(cp0.u * ow as f32, cp0.v * oh as f32, present, bbox, tol_px);
        let (icon3_hit, icon3_ctr) = score_px(icon3.u * ow as f32, icon3.v * oh as f32, present, bbox, tol_px);
        let (c9_hit, c9_ctr) = score_px(c9.u * ow as f32, c9.v * oh as f32, present, bbox, tol_px);

        // Pass 2 foveal refine from CP0_Prod proposal (strictly target-blind)
        let f_cp0 = run_target_blind_foveal_pass2(&model, orig_rgb, ow, oh, cp0.u, cp0.v, neutral, prompt, hi)?;
        // Pass 2 foveal refine from Clean_9 proposal (reuse if identical pixel center within 1px)
        let f_c9 = if ((cp0.u - c9.u) * ow as f32).abs() <= 1.0 && ((cp0.v - c9.v) * oh as f32).abs() <= 1.0 {
            FovealOut { ..f_cp0 }
        } else {
            run_target_blind_foveal_pass2(&model, orig_rgb, ow, oh, c9.u, c9.v, neutral, prompt, hi)?
        };

        let (f_cp0_cp0_hit, f_cp0_cp0_ctr) = score_px(f_cp0.px_cp0, f_cp0.py_cp0, present, bbox, tol_px);
        let (f_cp0_c9_hit, f_cp0_c9_ctr) = score_px(f_cp0.px_c9, f_cp0.py_c9, present, bbox, tol_px);
        let (f_c9_cp0_hit, f_c9_cp0_ctr) = score_px(f_c9.px_cp0, f_c9.py_cp0, present, bbox, tol_px);
        let (f_c9_c9_hit, f_c9_c9_ctr) = score_px(f_c9.px_c9, f_c9.py_c9, present, bbox, tol_px);

        rows.push(Row {
            slice,
            screen: screen.to_string(),
            name,
            present,
            swap_pair,
            swap_side,
            p1_ms,
            cp0_hit, cp0_ctr, cp0_def: cp0.def_acc, cp0_str: cp0.str_acc,
            cp0_top6: cp0.coloc_top6, cp0_l5: cp0.peak_l5, cp0_h01: cp0.peak_h01,
            icon3_hit, icon3_ctr, icon3_top6: icon3.coloc_top6,
            c9_hit, c9_ctr, c9_top6: c9.coloc_top6,
            f_cp0_cp0_hit, f_cp0_cp0_ctr, f_cp0_cp0_top6: f_cp0.top6_cp0,
            f_cp0_def: f_cp0.def_acc_cp0, f_cp0_str: f_cp0.str_acc_cp0,
            f_cp0_l5: f_cp0.l5_cp0, f_cp0_h01: f_cp0.h01_cp0,
            f_cp0_c9_hit, f_cp0_c9_ctr, f_cp0_c9_top6: f_cp0.top6_c9,
            f_cp0_ms: f_cp0.ms,
            f_c9_cp0_hit, f_c9_cp0_ctr, f_c9_cp0_top6: f_c9.top6_cp0,
            f_c9_def: f_c9.def_acc_cp0, f_c9_str: f_c9.str_acc_cp0,
            f_c9_l5: f_c9.l5_cp0, f_c9_h01: f_c9.h01_cp0,
            f_c9_c9_hit, f_c9_c9_ctr, f_c9_c9_top6: f_c9.top6_c9,
            f_c9_ms: f_c9.ms,
        });
        Ok(())
    };

    // 3. Evaluate Real7 (75P / 28A)
    for scr in &manifest.screens {
        let orig = image::open(base_dir.join(&scr.file))?.to_rgb8();
        let (ow, oh) = orig.dimensions();
        let (ow, oh) = (ow as usize, oh as usize);
        let base = model.pass0_screen_baseline_rgb8(orig.as_raw(), ow, oh, DEFAULT_UI_TARGET_TOKENS, neutral)?;
        let n_tok = base.grid.0 * base.grid.1;
        let neut_all = run_pass0_all(&model, &base.feats, n_tok, neutral)?;
        if head_indices.is_none() {
            head_indices = Some(HeadIndices::from_heads(&neut_all.heads)?);
        }
        let hi = head_indices.as_ref().unwrap();
        let img_sz = (base.image_width, base.image_height, base.tile_px);
        println!("  [Real7] {:<28} orig={}x{} -> grid={:?} ({n_tok} tok)", scr.id, ow, oh, base.grid);
        for tgt in &scr.targets {
            let prompt = format!("Locate {} on this screen.", tgt.cue);
            run_query("Real7", &scr.id, format!("{}[{}]", tgt.name, tgt.cat), true, tgt.bbox, 10.0, 0, 0, orig.as_raw(), ow, oh, &base.feats, base.grid, img_sz, &neut_all, hi, &prompt)?;
        }
        for ab in &scr.absent {
            let prompt = format!("Locate {} on this screen.", ab.cue);
            run_query("Real7", &scr.id, format!("ABS:{}", ab.name), false, [0.0; 4], 10.0, 0, 0, orig.as_raw(), ow, oh, &base.feats, base.grid, img_sz, &neut_all, hi, &prompt)?;
        }
    }

    // 4. Evaluate brand-new HeldOut_UI_v1 Firefox screens (52P / 20A; strict 0px inside-DOM-rect click hit!)
    for cap in &captured_ff {
        let base = model.pass0_screen_baseline_rgb8(&cap.rgb, cap.w, cap.h, DEFAULT_UI_TARGET_TOKENS, neutral)?;
        let n_tok = base.grid.0 * base.grid.1;
        let neut_all = run_pass0_all(&model, &base.feats, n_tok, neutral)?;
        let hi = head_indices.as_ref().unwrap();
        let img_sz = (base.image_width, base.image_height, base.tile_px);
        println!("  [HeldOut] {:<26} orig={}x{} -> grid={:?} ({n_tok} tok)", cap.scene.id, cap.w, cap.h, base.grid);
        for (qi, q) in cap.scene.present_queries.iter().enumerate() {
            run_query(q.1, cap.scene.id, q.2.to_string(), true, cap.bboxes[qi], 0.0, q.4, q.5, &cap.rgb, cap.w, cap.h, &base.feats, base.grid, img_sz, &neut_all, hi, q.3)?;
        }
        for ab in &cap.scene.absent_queries {
            run_query(ab.0, cap.scene.id, ab.1.to_string(), false, [0.0; 4], 0.0, 0, 0, &cap.rgb, cap.w, cap.h, &base.feats, base.grid, img_sz, &neut_all, hi, ab.2)?;
        }
    }

    // 5. Print comprehensive honest slice summaries
    let real7_p: Vec<&Row> = rows.iter().filter(|r| r.slice == "Real7" && r.present).collect();
    let real7_a: Vec<&Row> = rows.iter().filter(|r| r.slice == "Real7" && !r.present).collect();
    summarize_slice("Real7 (7 real desktop/browser apps)", &real7_p, &real7_a);

    let ho_lab_p: Vec<&Row> = rows.iter().filter(|r| r.slice == "HO_Labeled").collect();
    let ho_abs_gen: Vec<&Row> = rows.iter().filter(|r| r.slice == "HO_AbsGen").collect();
    summarize_slice("HeldOut_UI_v1: Labeled Controls vs General Absent", &ho_lab_p, &ho_abs_gen);

    let ho_ic_p: Vec<&Row> = rows.iter().filter(|r| r.slice == "HO_IconSwap").collect();
    summarize_slice("HeldOut_UI_v1: Unlabeled Icon Swaps (14 pairs, Top+Left rail) vs General Absent", &ho_ic_p, &ho_abs_gen);

    let ho_mir_p: Vec<&Row> = rows.iter().filter(|r| r.slice == "HO_MirrorPres").collect();
    let ho_mir_a: Vec<&Row> = rows.iter().filter(|r| r.slice == "HO_MirrorAbs").collect();
    summarize_slice("HeldOut_UI_v1: Only-One Mirror-Twin Control (Present vs Missing Twin!)", &ho_mir_p, &ho_mir_a);

    let ho_all_ic_p: Vec<&Row> = rows.iter().filter(|r| matches!(r.slice, "HO_IconSwap" | "HO_MirrorPres")).collect();
    let ho_all_a: Vec<&Row> = rows.iter().filter(|r| matches!(r.slice, "HO_AbsGen" | "HO_MirrorAbs")).collect();
    summarize_slice("HeldOut_UI_v1: ALL Unlabeled Icons Pooled (Swap+Mirror) vs ALL Absent", &ho_all_ic_p, &ho_all_a);

    // Per-query miss/rescue breakdown on HeldOut icons
    println!("\n--- HELD-OUT UNLABELED ICON PER-QUERY RESCUE / FAILURE TABLE ---");
    for r in rows.iter().filter(|r| !matches!(r.slice, "Real7" | "HO_Labeled")) {
        println!(
            "  {:<13} {:<22} {:<22} | P1(CP0={:<4} C9={:<4} I3={:<4}) | P2(CP0->CP0={:<4} C9->C9={:<4}) | top6: P1_CP0={:.4} P1_C9={:.4} P2_C9={:.4}",
            r.slice,
            r.screen,
            r.name,
            if r.present { if r.cp0_hit { "HIT" } else { "miss" } } else { "ABS" },
            if r.present { if r.c9_hit { "HIT" } else { "miss" } } else { "ABS" },
            if r.present { if r.icon3_hit { "HIT" } else { "miss" } } else { "ABS" },
            if r.present { if r.f_cp0_cp0_hit { "HIT" } else { "miss" } } else { "ABS" },
            if r.present { if r.f_c9_c9_hit { "HIT" } else { "miss" } } else { "ABS" },
            r.cp0_top6,
            r.c9_top6,
            r.f_c9_c9_top6,
        );
    }

    // Timing summary
    let p1_med = median(rows.iter().map(|r| r.p1_ms as f32).collect());
    let p2_med = median(rows.iter().map(|r| r.f_cp0_ms as f32).collect());
    println!("\nTIMING_MEDIAN_MS pass1_1296tok={:.1}ms pass2_foveal_336tok_incl_vit_and_neut={:.1}ms queries={}", p1_med, p2_med, rows.len());

    if let Some(p) = tsv_path {
        let mut f = std::fs::File::create(&p)?;
        writeln!(
            f,
            "slice\tscreen\tname\tpresent\tswap_pair\tswap_side\tp1_ms\tcp0_hit\tcp0_ctr\tcp0_def\tcp0_str\tcp0_top6\tcp0_l5\tcp0_h01\ticon3_hit\ticon3_ctr\ticon3_top6\tc9_hit\tc9_ctr\tc9_top6\tf_cp0_cp0_hit\tf_cp0_cp0_ctr\tf_cp0_cp0_top6\tf_cp0_def\tf_cp0_str\tf_cp0_c9_hit\tf_cp0_c9_ctr\tf_cp0_c9_top6\tf_c9_cp0_hit\tf_c9_cp0_ctr\tf_c9_cp0_top6\tf_c9_def\tf_c9_str\tf_c9_c9_hit\tf_c9_c9_ctr\tf_c9_c9_top6\tf_cp0_ms\tf_c9_ms"
        )?;
        for r in &rows {
            writeln!(
                f,
                "{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{}\t{:.2}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{}\t{:.2}\t{:.6}\t{}\t{:.2}\t{:.6}\t{}\t{:.2}\t{:.6}\t{}\t{}\t{}\t{:.2}\t{:.6}\t{}\t{:.2}\t{:.6}\t{}\t{}\t{}\t{:.2}\t{:.6}\t{:.2}\t{:.2}",
                r.slice, r.screen, r.name, r.present as u8, r.swap_pair, r.swap_side, r.p1_ms,
                r.cp0_hit as u8, r.cp0_ctr, r.cp0_def as u8, r.cp0_str as u8, r.cp0_top6, r.cp0_l5, r.cp0_h01,
                r.icon3_hit as u8, r.icon3_ctr, r.icon3_top6,
                r.c9_hit as u8, r.c9_ctr, r.c9_top6,
                r.f_cp0_cp0_hit as u8, r.f_cp0_cp0_ctr, r.f_cp0_cp0_top6, r.f_cp0_def as u8, r.f_cp0_str as u8,
                r.f_cp0_c9_hit as u8, r.f_cp0_c9_ctr, r.f_cp0_c9_top6,
                r.f_c9_cp0_hit as u8, r.f_c9_cp0_ctr, r.f_c9_cp0_top6, r.f_c9_def as u8, r.f_c9_str as u8,
                r.f_c9_c9_hit as u8, r.f_c9_c9_ctr, r.f_c9_c9_top6,
                r.f_cp0_ms, r.f_c9_ms,
            )?;
        }
        println!("WROTE_TSV {}", p.display());
    }

    println!("UI_CLEAN_HEADS_FOVEAL_OOS_OK");
    Ok(())
}
