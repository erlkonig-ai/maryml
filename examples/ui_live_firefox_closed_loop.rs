//! Goal `63ce11db`: Pure-Rust Live Closed-Loop Headless Firefox Marionette Integration Test (`v6`)
//! at TRUE NATIVE `1920x1080` pixels (`MiniModel::open_pass0_only`, zero sampled tokens,
//! `127.0.0.1` loopback HTML/CSS/SVG app, real Fitts/minimum-jerk mouse motion, real human-timed
//! keyboard typing, real DOM focus & per-target event counters).
//!
//! Exercises the landed single-pass hard-budget `<= 1,296`-token path (`pass0_screen_baseline_rgb8`,
//! `ground_ui_click`, `ground_ui_type`, `PresenceGate::{dual_default, dual_strict}`,
//! `snap_label_to_input_box`, `plan_human_pointer_path`, `plan_human_keystroke_delays`) across
//! Light and Dark themes:
//! - Workflow A: Human-moved tab switch -> blank top-labeled & left-labeled human-timed `ui_type`
//!   -> removed/readonly/disabled/fake-input-button checks with Pisib (`4561c2bd`) pre-click
//!   writable-text arrival guard -> `Save Changes`.
//! - Driver Controls `D1..D8b` (separate from vision, known DOM centres, focus restored to
//!   `#webhook_url` before EACH trial):
//!   - `D1..D3`: readonly, disabled, checkbox (Pisib `4561c2bd` pre-click guard -> 0 clicks/toggles).
//!   - `D4`: click redirects focus to `#webhook_url` (post-click `ae === hit === preClickEl`).
//!   - `D5`: synchronous `oninput` focus steal (per-char recheck stops after `"a"`).
//!   - `D6`: mid-approach control-type swap (`input -> button` 40 ms into pointer travel).
//!   - `D6b` (Pisib `ccde5e10`): mid-approach reorder of two writable inputs (`#inp_order_a` <-> `#inp_order_b`),
//!     paired comparison of arrival-only guard vs pre-approach node-identity pin.
//!   - `D7` (Sol `68dab017`): `mousedown` replaces `#inp_replace_orig` with a fresh writable
//!     `#inp_replace_new` in the exact same rectangle and focuses it -> caught by `ae === preClickEl`.
//!   - `D8a / D8b` (Sol `68dab017`): 20 ms async `setTimeout` focus steal during human typing IKI,
//!     paired check of check-before-wait (negative control -> leaks `"bc"`) vs wait-before-check
//!     (correct ordering -> 0 keys to `#inp_async_dst`).
//! - Workflow B: Live `Actions` dropdown -> `Show Inspector` + live hover-reveal submenu (`B2b`:
//!   hover `More` -> vision-ground & click `Take Snapshot`) + 8 packed `28x28` SVG icons.
//! - Workflow C: Live absent-query destination audit (`document.elementFromPoint`).

use std::collections::BTreeMap;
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
    AttentionPointerConfig, DEFAULT_UI_TARGET_TOKENS, HumanPointerConfig, HumanTypingConfig,
    PresenceGate, decide_ui_click, plan_human_keystroke_delays, plan_human_pointer_path,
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
<title>Erlkoenig Control Bench v6</title>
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
  .dditem {{ padding: 9px 16px; font-size: 15px; cursor: pointer; display: flex; justify-content: space-between; align-items: center; }}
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
    position: fixed; left: 64px; top: 172px; width: 1180px; height: 820px;
    background: {surf}; border: 1px solid {border}; border-radius: 12px; padding: 30px 44px;
    display: none;
  }}
  .panel.active {{ display: block; }}
  .field-top {{ margin-bottom: 26px; }}
  .field-top label {{ display: block; font-size: 15px; font-weight: 600; margin-bottom: 8px; }}
  .field-top input {{
    width: 460px; height: 42px; padding: 8px 12px; font-size: 15px;
    background: {inp_bg}; color: {fg}; border: 2px solid {inp_bdr}; border-radius: 6px;
  }}
  .field-left {{ display: flex; align-items: center; gap: 24px; margin-bottom: 28px; }}
  .field-left label {{ width: 150px; font-size: 15px; font-weight: 600; }}
  .field-left input {{
    width: 460px; height: 42px; padding: 8px 12px; font-size: 15px;
    background: {inp_bg}; color: {fg}; border: 2px solid {inp_bdr}; border-radius: 6px;
  }}
  .removed-field {{ margin-top: 8px; margin-bottom: 18px; height: 74px; }}
  .removed-field .rlabel {{ font-size: 15px; font-weight: 600; color: {fg}; }}
  .removed-field .rhint {{ font-size: 13px; color: {muted}; margin-top: 4px; }}
  .locked-row {{ display: flex; gap: 28px; margin-bottom: 18px; }}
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
  .ctrl-row {{
    display: flex; align-items: center; gap: 14px; margin-bottom: 12px; padding: 8px 12px;
    border: 1px dashed {border}; border-radius: 8px; flex-wrap: nowrap;
  }}
  .ctrl-row input[type="text"] {{
    width: 128px; height: 34px; padding: 4px 8px; font-size: 13px;
    background: {inp_bg}; color: {fg}; border: 2px solid {inp_bdr}; border-radius: 6px;
  }}
  .swap-slot, .replace-slot {{ display: inline-flex; width: 128px; height: 34px; }}
  .swap-decoy-btn {{
    width: 128px; height: 34px; font-size: 13px; border-radius: 6px;
    background: {surf2}; color: {fg}; border: 2px solid {accent}; cursor: pointer;
  }}
  .reorder-wrap {{ display: inline-flex; gap: 10px; }}
  #actions_dropdown {{
    display: none; position: fixed; left: 484px; top: 150px; width: 220px;
    background: {surf}; border: 1px solid {border}; border-radius: 8px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.22); padding: 6px 0; z-index: 300;
  }}
  #actions_dropdown.open {{ display: block; }}
  #actions_submenu {{
    display: none; position: fixed; left: 706px; top: 264px; width: 220px;
    background: {surf}; border: 1px solid {border}; border-radius: 8px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.22); padding: 6px 0; z-index: 310;
  }}
  #actions_submenu.open {{ display: block; }}
  #btn_save {{
    margin-top: 8px; padding: 12px 28px; font-size: 16px; font-weight: 600; border-radius: 8px;
    background: {accent}; color: #fff; border: none; cursor: pointer;
  }}
  #save_status {{ margin-top: 16px; font-size: 15px; color: {muted}; }}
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
    <div id="dd_actions_more" class="dditem" onmouseenter="openActionsSubmenu()"><span>More</span><span>&#9656;</span></div>
  </div>
  <div id="actions_submenu">
    <div id="dd_sub_snapshot" class="dditem" onclick="pickDropdown('dd_sub_snapshot')">Take Snapshot</div>
    <div id="dd_sub_diag" class="dditem" onclick="pickDropdown('dd_sub_diag')">Dump Diagnostics</div>
  </div>
  <div id="panel_overview" class="panel active">
    <h2>Workspace Overview</h2>
    <p style="color:{muted};font-size:16px;max-width:720px;line-height:1.6;">
      All local services are running normally. System uptime: 42 days, 0 active alerts.
    </p>
  </div>
  <div id="panel_settings" class="panel">
    <h2 style="margin-top:0;margin-bottom:20px;">Integration Settings</h2>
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
      <span id="swap_slot" class="swap-slot"><input id="inp_swap_orig" type="text" placeholder="SwapMid" /></span>
      <span id="replace_slot" class="replace-slot"><input id="inp_replace_orig" type="text" placeholder="ReplaceClk" onmousedown="replaceOnClick(event)" /></span>
    </div>
    <div class="ctrl-row">
      <span id="reorder_wrap" class="reorder-wrap">
        <input id="inp_order_a" type="text" placeholder="OrderA" />
        <input id="inp_order_b" type="text" placeholder="OrderB" />
      </span>
      <input id="inp_async_src" type="text" placeholder="AsyncSrc" onkeyup="armAsyncSteal()" />
      <input id="inp_async_dst" type="text" placeholder="AsyncDst" />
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
  window.__kdById = {{}};
  window.__traceMouse = false;
  window.__mouseTrace = [];
  window.__traceKeys = false;
  window.__keyTrace = [];
  window.__pendingMoveAction = null;
  window.__asyncFired = false;

  for (const evName of Object.keys(window.__ev)) {{
    document.addEventListener(evName, (e) => {{
      window.__ev[evName] += 1;
      if (evName === 'keydown') {{
        const tid = (e.target && (e.target.id || e.target.tagName)) || 'NONE';
        window.__kdById[tid] = (window.__kdById[tid] || 0) + 1;
        if (window.__traceKeys) {{
          window.__keyTrace.push([performance.now(), 'down', e.key, tid]);
        }}
      }}
    }}, true);
  }}
  document.addEventListener('keyup', (e) => {{
    if (window.__traceKeys) {{
      const tid = (e.target && (e.target.id || e.target.tagName)) || 'NONE';
      window.__keyTrace.push([performance.now(), 'up', e.key, tid]);
    }}
  }}, true);
  document.addEventListener('mousemove', (e) => {{
    if (window.__traceMouse) {{
      window.__mouseTrace.push([performance.now(), e.clientX, e.clientY]);
    }}
    if (window.__pendingMoveAction) {{
      const fn = window.__pendingMoveAction;
      window.__pendingMoveAction = null;
      fn();
    }}
  }}, true);

  window.__state = {{
    active_tab: 'overview',
    view_open: false,
    actions_open: false,
    submenu_open: false,
    inspector_open: false,
    snapshot_taken: false,
    fake_input_clicks: 0,
    swap_btn_clicks: 0,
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
    if (!window.__state.actions_open) {{
      window.__state.submenu_open = false;
      document.getElementById('actions_submenu').classList.remove('open');
    }}
    document.getElementById('actions_dropdown').classList.toggle('open', window.__state.actions_open);
  }}
  function openActionsSubmenu() {{
    if (window.__state.actions_open) {{
      window.__state.submenu_open = true;
      document.getElementById('actions_submenu').classList.add('open');
    }}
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
    window.__state.submenu_open = false;
    document.getElementById('menu_view').classList.remove('open');
    document.getElementById('view_dropdown').classList.remove('open');
    document.getElementById('actions_dropdown').classList.remove('open');
    document.getElementById('actions_submenu').classList.remove('open');
    if (id === 'dd_view_inspector' || id === 'dd_actions_inspector') {{
      window.__state.inspector_open = true;
      document.getElementById('inspector_pane').classList.add('open');
    }}
    if (id === 'dd_sub_snapshot') {{
      window.__state.snapshot_taken = true;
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
  // D6: mid-approach control-type swap (input -> button 40 ms after first mousemove)
  window.__armSwapMidApproach = function(delayMs) {{
    const slot = document.getElementById('swap_slot');
    slot.innerHTML = '<input id="inp_swap_orig" type="text" placeholder="SwapMid" />';
    window.__pendingMoveAction = () => {{
      setTimeout(() => {{
        slot.innerHTML = '<button id="btn_swap_decoy" type="button" class="swap-decoy-btn" onclick="window.__state.swap_btn_clicks += 1; record(\'btn_swap_decoy\');">Swapped</button>';
      }}, delayMs);
    }};
  }};
  // D6b (Pisib ccde5e10): mid-approach reorder of two writable inputs (B moves into A's exact rect)
  window.__armReorderMidApproach = function(delayMs) {{
    const wrap = document.getElementById('reorder_wrap');
    wrap.innerHTML = '<input id="inp_order_a" type="text" placeholder="OrderA" /><input id="inp_order_b" type="text" placeholder="OrderB" />';
    window.__pendingMoveAction = () => {{
      setTimeout(() => {{
        const a = document.getElementById('inp_order_a');
        const b = document.getElementById('inp_order_b');
        if (a && b && wrap.firstElementChild === a) {{
          wrap.insertBefore(b, a);
        }}
      }}, delayMs);
    }};
  }};
  // D7 (Sol 68dab017): replace clicked writable input with another writable input in exact same rect & focus it
  function replaceOnClick(ev) {{
    ev.preventDefault();
    const slot = document.getElementById('replace_slot');
    const replacement = document.createElement('input');
    replacement.id = 'inp_replace_new';
    replacement.type = 'text';
    replacement.placeholder = 'ReplacedNew';
    slot.innerHTML = '';
    slot.appendChild(replacement);
    replacement.focus();
  }}
  // D8 (Sol 68dab017): delayed async focus steal 20 ms after first keyup (strictly inside the 52..88 ms IKI pause)
  function armAsyncSteal() {{
    if (!window.__asyncFired) {{
      window.__asyncFired = true;
      window.__asyncT0 = performance.now();
      setTimeout(() => {{
        window.__asyncFireDt = performance.now() - window.__asyncT0;
        const dst = document.getElementById('inp_async_dst');
        if (dst) dst.focus();
      }}, 20);
    }}
  }}
  window.__resetAsyncSteal = function() {{
    window.__asyncFired = false;
    window.__asyncT0 = 0;
    window.__asyncFireDt = -1;
    document.getElementById('inp_async_src').value = '';
    document.getElementById('inp_async_dst').value = '';
  }};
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

#[derive(Debug, Clone)]
struct MoveMetrics {
    chord_px: f64,
    planned_ms: u64,
    obs_dom_ms: f64,
    n_events: usize,
    max_perp_px: f64,
    bell_ratio: f64,
}

#[derive(Debug, Clone)]
struct GuardedTypeReport {
    arrival_id: String,
    focused_after_click: String,
    drv_clicks: usize,
    drv_keys: usize,
    outcome: &'static str,
    move_m: MoveMetrics,
    obs_iki_median_ms: f64,
    obs_iki_min_ms: f64,
    obs_iki_max_ms: f64,
    obs_hold_median_ms: f64,
}

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let m = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[m]
    } else {
        0.5 * (vals[m - 1] + vals[m])
    }
}

struct Marionette {
    child: Child,
    profile_dir: PathBuf,
    stream: TcpStream,
    next_id: u64,
    cursor_px: (i64, i64),
    ptr_cfg: HumanPointerConfig,
    typ_cfg: HumanTypingConfig,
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
        let mut m = Self {
            child,
            profile_dir,
            stream,
            next_id: 1,
            cursor_px: (960, 540),
            ptr_cfg: HumanPointerConfig::default(),
            typ_cfg: HumanTypingConfig::default(),
        };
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
        self.cursor_px = (960, 540);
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

    /// Park cursor at a known neutral position without triggering any armed move hooks.
    fn park_cursor_px(&mut self, x: i64, y: i64) -> Result<()> {
        let _ = self.exec_js("window.__traceMouse = false;")?;
        let _ = self.call(
            "WebDriver:PerformActions",
            json!({
                "actions": [{
                    "type": "pointer",
                    "id": "mouse",
                    "parameters": { "pointerType": "mouse" },
                    "actions": [
                        { "type": "pointerMove", "duration": 0, "x": x, "y": y, "origin": "viewport" }
                    ]
                }]
            }),
        )?;
        let _ = self.call("WebDriver:ReleaseActions", json!({}))?;
        self.cursor_px = (x, y);
        Ok(())
    }

    /// Move cursor along a Fitts' law + minimum-jerk curved human trajectory and read back
    /// actual Firefox DOM `mousemove` timestamps and geometry.
    fn move_human_px(&mut self, x: i64, y: i64, target_w_px: f32, seed: u64) -> Result<MoveMetrics> {
        let start = self.cursor_px;
        let path = plan_human_pointer_path(start, (x, y), target_w_px, self.ptr_cfg, seed);
        let planned_ms: u64 = path.iter().map(|w| w.dt_ms).sum();
        let dx_tot = (x - start.0) as f64;
        let dy_tot = (y - start.1) as f64;
        let chord_px = dx_tot.hypot(dy_tot);

        let _ = self.exec_js("window.__mouseTrace = []; window.__traceMouse = true;")?;
        let mut acts = Vec::with_capacity(path.len() + 1);
        acts.push(json!({ "type": "pointerMove", "duration": 0, "x": start.0, "y": start.1, "origin": "viewport" }));
        for wp in &path {
            acts.push(json!({
                "type": "pointerMove",
                "duration": wp.dt_ms,
                "x": wp.x,
                "y": wp.y,
                "origin": "viewport"
            }));
        }
        let _ = self.call(
            "WebDriver:PerformActions",
            json!({
                "actions": [{
                    "type": "pointer",
                    "id": "mouse",
                    "parameters": { "pointerType": "mouse" },
                    "actions": acts
                }]
            }),
        )?;
        let _ = self.call("WebDriver:ReleaseActions", json!({}))?;
        self.cursor_px = (x, y);

        let trace = self.exec_js("window.__traceMouse = false; return window.__mouseTrace;")?;
        let pts: Vec<(f64, f64, f64)> = trace
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|row| Some((row[0].as_f64()?, row[1].as_f64()?, row[2].as_f64()?)))
                    .collect()
            })
            .unwrap_or_default();
        let n_events = pts.len();
        let obs_dom_ms = if n_events >= 2 { pts.last().unwrap().0 - pts[0].0 } else { 0.0 };
        let mut max_perp_px = 0.0f64;
        if chord_px >= 1.0 {
            for &(_, px, py) in &pts {
                let perp = ((px - start.0 as f64) * (-dy_tot) + (py - start.1 as f64) * dx_tot).abs() / chord_px;
                if perp > max_perp_px {
                    max_perp_px = perp;
                }
            }
        }
        let mut speeds = Vec::new();
        for w in pts.windows(2) {
            let dt = (w[1].0 - w[0].0).max(0.5);
            let dd = (w[1].1 - w[0].1).hypot(w[1].2 - w[0].2);
            speeds.push(dd / dt);
        }
        let bell_ratio = if speeds.len() >= 4 {
            let mid_start = speeds.len() / 3;
            let mid_end = (2 * speeds.len()) / 3;
            let mid_peak = speeds[mid_start..mid_end.max(mid_start + 1)]
                .iter()
                .copied()
                .fold(0.0f64, f64::max);
            let edge_mean = 0.5 * (speeds[0] + *speeds.last().unwrap());
            if edge_mean > 1e-6 { mid_peak / edge_mean } else { 0.0 }
        } else {
            0.0
        };
        Ok(MoveMetrics {
            chord_px,
            planned_ms,
            obs_dom_ms,
            n_events,
            max_perp_px,
            bell_ratio,
        })
    }

    fn click_human_px(&mut self, x: i64, y: i64, target_w_px: f32, seed: u64) -> Result<MoveMetrics> {
        let m = self.move_human_px(x, y, target_w_px, seed)?;
        let _ = self.call(
            "WebDriver:PerformActions",
            json!({
                "actions": [{
                    "type": "pointer",
                    "id": "mouse",
                    "parameters": { "pointerType": "mouse" },
                    "actions": [
                        { "type": "pointerMove", "duration": 0, "x": x, "y": y, "origin": "viewport" },
                        { "type": "pause", "duration": 24 },
                        { "type": "pointerDown", "button": 0 },
                        { "type": "pause", "duration": 38 },
                        { "type": "pointerUp", "button": 0 }
                    ]
                }]
            }),
        )?;
        let _ = self.call("WebDriver:ReleaseActions", json!({}))?;
        Ok(m)
    }

    fn event_counts(&mut self) -> Result<[u64; 7]> {
        let v = self.exec_js("return [window.__ev.pointerdown, window.__ev.click, window.__ev.focusin, window.__ev.focusout, window.__ev.keydown, window.__ev.beforeinput, window.__ev.input];")?;
        let mut out = [0u64; 7];
        for i in 0..7 {
            out[i] = v[i].as_u64().unwrap_or(0);
        }
        Ok(out)
    }

    fn keydown_counts_by_id(&mut self) -> Result<BTreeMap<String, u64>> {
        let v = self.exec_js("return window.__kdById;")?;
        let mut out = BTreeMap::new();
        if let Some(obj) = v.as_object() {
            for (k, val) in obj {
                out.insert(k.clone(), val.as_u64().unwrap_or(0));
            }
        }
        Ok(out)
    }

    /// Browser-assisted human-timed typing driver with:
    /// 1. Optional pre-approach DOM node identity pinning (Pisib `ccde5e10`: catches same-type reorder).
    /// 2. Pre-click arrival writable-text check BEFORE `pointerDown` (Pisib `4561c2bd`).
    /// 3. Pre-click node identity pinning through the click (`ae === hit === preClickEl`, Sol `68dab017`).
    /// 4. Human-timed per-character dispatch waiting `pre_delay_ms` BEFORE rechecking focus/type/writability
    ///    (Sol `68dab017`; `check_before_wait_bug = true` is used ONLY for negative control `D8a`).
    #[allow(clippy::too_many_arguments)]
    fn click_and_type_human_guarded_px(
        &mut self,
        x: i64,
        y: i64,
        target_w_px: f32,
        text: &str,
        seed: u64,
        pin_pre_approach: bool,
        check_before_wait_bug: bool,
    ) -> Result<GuardedTypeReport> {
        if pin_pre_approach {
            let _ = self.exec_js(&format!(
                "window.__preApproachEl = document.elementFromPoint({x}, {y});"
            ))?;
        } else {
            let _ = self.exec_js("window.__preApproachEl = null;")?;
        }

        // Step 1: Human-like Fitts + minimum-jerk approach to (x, y)
        let move_m = self.move_human_px(x, y, target_w_px, seed)?;

        // Step 2: Pisib (4561c2bd) pre-click arrival writable-text check + Sol (68dab017) pre-click node pin
        let pre_chk = self.exec_js(&format!(
            "const hit = document.elementFromPoint({x}, {y}); \
             const id = hit ? (hit.id || hit.tagName) : 'NONE'; \
             const textTypes = ['text','search','tel','url','email','password']; \
             const isText = !!(hit && (hit.tagName === 'TEXTAREA' || (hit.tagName === 'INPUT' && textTypes.includes((hit.type || 'text').toLowerCase())))); \
             const writable = !!(hit && isText && !hit.disabled && !hit.readOnly); \
             const sameApproach = !window.__preApproachEl || (hit === window.__preApproachEl); \
             window.__preClickEl = (writable && sameApproach) ? hit : null; \
             return [id, writable, sameApproach];"
        ))?;
        let arrival_id = pre_chk[0].as_str().unwrap_or("NONE").to_string();
        let pre_writable = pre_chk[1].as_bool().unwrap_or(false);
        let same_approach = pre_chk[2].as_bool().unwrap_or(true);

        if !pre_writable {
            return Ok(GuardedTypeReport {
                arrival_id,
                focused_after_click: "NO_CLICK".to_string(),
                drv_clicks: 0,
                drv_keys: 0,
                outcome: "refused_pre_click_not_writable",
                move_m,
                obs_iki_median_ms: 0.0,
                obs_iki_min_ms: 0.0,
                obs_iki_max_ms: 0.0,
                obs_hold_median_ms: 0.0,
            });
        }
        if !same_approach {
            return Ok(GuardedTypeReport {
                arrival_id,
                focused_after_click: "NO_CLICK".to_string(),
                drv_clicks: 0,
                drv_keys: 0,
                outcome: "refused_pre_approach_node_changed",
                move_m,
                obs_iki_median_ms: 0.0,
                obs_iki_min_ms: 0.0,
                obs_iki_max_ms: 0.0,
                obs_hold_median_ms: 0.0,
            });
        }

        // Step 3: Click at exact arrived position (human dwell + hold)
        let _ = self.call(
            "WebDriver:PerformActions",
            json!({
                "actions": [{
                    "type": "pointer",
                    "id": "mouse",
                    "parameters": { "pointerType": "mouse" },
                    "actions": [
                        { "type": "pointerMove", "duration": 0, "x": x, "y": y, "origin": "viewport" },
                        { "type": "pause", "duration": 22 },
                        { "type": "pointerDown", "button": 0 },
                        { "type": "pause", "duration": 36 },
                        { "type": "pointerUp", "button": 0 }
                    ]
                }]
            }),
        )?;
        let _ = self.call("WebDriver:ReleaseActions", json!({}))?;

        // Step 4: Sol (68dab017) post-click check requiring activeElement === hit === preClickEl
        let post_chk = self.exec_js(&format!(
            "const ae = document.activeElement; \
             const hit = document.elementFromPoint({x}, {y}); \
             const pre = window.__preClickEl; \
             const id = ae ? (ae.id || ae.tagName) : 'NONE'; \
             const textTypes = ['text','search','tel','url','email','password']; \
             const isText = !!(ae && (ae.tagName === 'TEXTAREA' || (ae.tagName === 'INPUT' && textTypes.includes((ae.type || 'text').toLowerCase())))); \
             const ok = !!(ae && hit && pre && ae === hit && ae === pre && isText && !ae.disabled && !ae.readOnly); \
             window.__guarded_el = ok ? ae : null; \
             return [id, ok];"
        ))?;
        let focused_after_click = post_chk[0].as_str().unwrap_or("NONE").to_string();
        let post_ok = post_chk[1].as_bool().unwrap_or(false);
        if !post_ok {
            return Ok(GuardedTypeReport {
                arrival_id,
                focused_after_click,
                drv_clicks: 1,
                drv_keys: 0,
                outcome: "clicked_then_withheld_typing",
                move_m,
                obs_iki_median_ms: 0.0,
                obs_iki_min_ms: 0.0,
                obs_iki_max_ms: 0.0,
                obs_hold_median_ms: 0.0,
            });
        }

        // Step 5: Human-timed per-character typing (wait BEFORE recheck per Sol 68dab017)
        let timings = plan_human_keystroke_delays(text, self.typ_cfg, seed);
        let total_chars = timings.len();
        let _ = self.exec_js("window.__keyTrace = []; window.__traceKeys = true;")?;
        let mut dispatched = 0usize;
        let recheck_js = "const ae = document.activeElement; const g = window.__guarded_el; \
             const textTypes = ['text','search','tel','url','email','password']; \
             const isText = !!(ae && (ae.tagName === 'TEXTAREA' || (ae.tagName === 'INPUT' && textTypes.includes((ae.type || 'text').toLowerCase())))); \
             return !!(ae && g && ae === g && isText && !ae.disabled && !ae.readOnly);";

        for kt in &timings {
            if !check_before_wait_bug && kt.pre_delay_ms > 0 {
                thread::sleep(Duration::from_millis(kt.pre_delay_ms));
            }
            let still_ok = self.exec_js(recheck_js)?.as_bool().unwrap_or(false);
            if !still_ok {
                let _ = self.exec_js("window.__traceKeys = false;")?;
                return Ok(GuardedTypeReport {
                    arrival_id,
                    focused_after_click,
                    drv_clicks: 1,
                    drv_keys: dispatched,
                    outcome: "typed_aborted_mid_focus_steal",
                    move_m,
                    obs_iki_median_ms: 0.0,
                    obs_iki_min_ms: 0.0,
                    obs_iki_max_ms: 0.0,
                    obs_hold_median_ms: 0.0,
                });
            }
            if check_before_wait_bug && kt.pre_delay_ms > 0 {
                thread::sleep(Duration::from_millis(kt.pre_delay_ms));
            }
            let s = kt.ch.to_string();
            let _ = self.call(
                "WebDriver:PerformActions",
                json!({
                    "actions": [{
                        "type": "key",
                        "id": "kbd",
                        "actions": [
                            { "type": "keyDown", "value": s },
                            { "type": "pause", "duration": kt.hold_ms },
                            { "type": "keyUp", "value": s }
                        ]
                    }]
                }),
            )?;
            let _ = self.call("WebDriver:ReleaseActions", json!({}))?;
            dispatched += 1;
        }

        let ktrace = self.exec_js("window.__traceKeys = false; return window.__keyTrace;")?;
        let mut down_ts = Vec::new();
        let mut holds = Vec::new();
        let mut last_down: Option<f64> = None;
        if let Some(arr) = ktrace.as_array() {
            for row in arr {
                if let (Some(ts), Some(kind)) = (row[0].as_f64(), row[1].as_str()) {
                    if kind == "down" {
                        down_ts.push(ts);
                        last_down = Some(ts);
                    } else if kind == "up" {
                        if let Some(d0) = last_down.take() {
                            holds.push((ts - d0).max(0.0));
                        }
                    }
                }
            }
        }
        let mut ikis: Vec<f64> = down_ts.windows(2).map(|w| w[1] - w[0]).collect();
        let obs_iki_min_ms = ikis.iter().copied().fold(f64::INFINITY, f64::min);
        let obs_iki_max_ms = ikis.iter().copied().fold(0.0f64, f64::max);
        let obs_iki_median_ms = median_f64(&mut ikis);
        let obs_hold_median_ms = median_f64(&mut holds);
        let outcome = if dispatched == total_chars {
            "typed_full"
        } else {
            "typed_aborted_mid_focus_steal"
        };
        Ok(GuardedTypeReport {
            arrival_id,
            focused_after_click,
            drv_clicks: 1,
            drv_keys: dispatched,
            outcome,
            move_m,
            obs_iki_median_ms,
            obs_iki_min_ms: if obs_iki_min_ms.is_finite() { obs_iki_min_ms } else { 0.0 },
            obs_iki_max_ms,
            obs_hold_median_ms,
        })
    }

    fn element_center_px(&mut self, id: &str) -> Result<(i64, i64, f32)> {
        let script = format!(
            "const r = document.getElementById('{id}').getBoundingClientRect(); \
             return [Math.round(r.left + r.width / 2), Math.round(r.top + r.height / 2), Math.min(r.width, r.height)];"
        );
        let v = self.exec_js(&script)?;
        Ok((
            v[0].as_i64().unwrap_or(0),
            v[1].as_i64().unwrap_or(0),
            v[2].as_f64().unwrap_or(32.0) as f32,
        ))
    }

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

fn kd_delta(after: &BTreeMap<String, u64>, before: &BTreeMap<String, u64>, id: &str) -> u64 {
    after.get(id).copied().unwrap_or(0).saturating_sub(before.get(id).copied().unwrap_or(0))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pile = PathBuf::from(arg(&args, "--pile").or_else(|| std::env::var("MARY_PILE").ok()).ok_or_else(|| anyhow!("pass --pile"))?);
    let profile_dir = PathBuf::from(arg(&args, "--profile-dir").unwrap_or_else(|| "/home/liora/lanes/ui-icon-foveal-20261216/.ff-live-prof".into()));
    let collection_raw = arg(&args, "--collection").unwrap_or_else(|| "blake3:a03d075c3cc31e5644b80dda054d0d59ec5b6c898cae1305143de055b0fb75e7".into());
    let handle = parse_collection_handle(&collection_raw)?;
    let root = Id::from_hex(&arg(&args, "--root").unwrap_or_else(|| "ED50262FB66F0FE619F791BCD176F6DB".into())).ok_or_else(|| anyhow!("bad root"))?;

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
    let mut wf_b_hover_pass = 0usize;
    let mut locked_key_leaks = 0usize;
    let mut fake_btn_total_clicks = 0u64;
    let mut driver_ctrl_pass = 0usize;
    let mut driver_ctrl_total = 0usize;
    let mut tb_hits = 0usize;
    let mut tb_wrong = 0usize;
    let mut tb_abst = 0usize;
    let mut tb_total = 0usize;
    let mut abs_def_fa = 0usize;
    let mut abs_strict_fa = 0usize;
    let mut abs_total = 0usize;
    let mut abs_def_hit_interactive = 0usize;
    let mut removed_leaks = 0usize;

    for (theme_idx, (theme_name, dark)) in [("LIGHT", false), ("DARK", true)].iter().enumerate() {
        let seed_base = 1000u64 + (theme_idx as u64) * 100;
        println!("\n==========================================================================================================");
        println!("LIVE CLOSED-LOOP NATIVE 1920x1080 FIREFOX SUITE v6 (HUMAN TIMING + PRE-CLICK/IDENTITY GUARDS): {theme_name}");
        println!("==========================================================================================================");
        let url = format!("http://127.0.0.1:{}/?theme={}", srv.port, if *dark { "dark" } else { "light" });
        let (vw, vh) = ff.navigate_and_size(&url)?;
        println!("  VIEWPORT {vw}x{vh}");

        // --- WORKFLOW A: Human-moved Tab -> Human-timed Blank Inputs -> Pre-Click Guards -> Save ---
        let t_step = Instant::now();
        let (rgb0, w0, h0) = ff.screenshot_rgb8()?;
        let base0 = model.pass0_screen_baseline_rgb8(&rgb0, w0, h0, DEFAULT_UI_TARGET_TOKENS, neutral)?;
        let g_tab = model.ground_ui_click(&base0, "Locate the Settings tab on this screen.", cfg, gate_def)?;
        let (tx, ty) = (g_tab.pt.u * w0 as f32, g_tab.pt.v * h0 as f32);
        let (el_raw, el_act, _) = ff.element_at(tx, ty)?;
        let m_a1 = if g_tab.accepted {
            Some(ff.click_human_px(tx.round() as i64, ty.round() as i64, 96.0, seed_base + 1)?)
        } else {
            None
        };
        let active_tab = ff.exec_js("return window.__state.active_tab;")?.as_str().unwrap_or("").to_string();
        if let Some(m) = &m_a1 {
            println!(
                "  A1_TabSettings  accepted={} pt=({:6.1},{:6.1}) act={:<14} raw={:<16} -> active_tab={:<8} move=[chord={:.0}px plan={}ms dom={:.0}ms ev={} bow={:.1}px bell={:.2}x] ms={:.0}",
                g_tab.accepted, tx, ty, el_act, el_raw, active_tab, m.chord_px, m.planned_ms, m.obs_dom_ms, m.n_events, m.max_perp_px, m.bell_ratio, t_step.elapsed().as_secs_f32() * 1e3
            );
        }

        let (rgb1, w1, h1) = ff.screenshot_rgb8()?;
        let base1 = model.pass0_screen_baseline_rgb8(&rgb1, w1, h1, DEFAULT_UI_TARGET_TOKENS, neutral)?;

        // A2: Blank top-labeled input (API Token) with human timing
        let t_a2 = Instant::now();
        let o_tok = model.ground_ui_type(&base1, &rgb1, w1, h1, "Locate the API Token input field on this screen.", cfg, gate_def)?;
        let r_a2 = if let Some((u, v)) = o_tok.target_uv() {
            Some(ff.click_and_type_human_guarded_px(
                (u * w1 as f32).round() as i64,
                (v * h1 as f32).round() as i64,
                460.0,
                "sk-live-42",
                seed_base + 2,
                false,
                false,
            )?)
        } else {
            None
        };
        let tok_state = ff.exec_js("return [document.activeElement.id, document.getElementById('api_token').value];")?;
        if let Some(r) = &r_a2 {
            println!(
                "  A2_TypeApiToken driver={:<22} keys={} iki=[med={:.1} min={:.1} max={:.1}ms] hold_med={:.1}ms move=[chord={:.0}px dom={:.0}ms bell={:.2}x] -> dom={tok_state} ms={:.0}",
                r.outcome, r.drv_keys, r.obs_iki_median_ms, r.obs_iki_min_ms, r.obs_iki_max_ms, r.obs_hold_median_ms, r.move_m.chord_px, r.move_m.obs_dom_ms, r.move_m.bell_ratio, t_a2.elapsed().as_secs_f32() * 1e3
            );
        }

        // A3: Blank left-labeled input (Webhook URL) with human timing (includes symbols : / . for IKI spread!)
        let t_a3 = Instant::now();
        let ev_a3_pre = ff.event_counts()?;
        let o_url = model.ground_ui_type(&base1, &rgb1, w1, h1, "Locate the Webhook URL input field on this screen.", cfg, gate_def)?;
        let r_a3 = if let Some((u, v)) = o_url.target_uv() {
            Some(ff.click_and_type_human_guarded_px(
                (u * w1 as f32).round() as i64,
                (v * h1 as f32).round() as i64,
                460.0,
                "https://erlkonig.ai",
                seed_base + 3,
                false,
                false,
            )?)
        } else {
            None
        };
        let ev_a3_post = ff.event_counts()?;
        let ev_a3_delta: Vec<u64> = (0..7).map(|i| ev_a3_post[i] - ev_a3_pre[i]).collect();
        let url_state = ff.exec_js("return [document.activeElement.id, document.getElementById('webhook_url').value];")?;
        if let Some(r) = &r_a3 {
            println!(
                "  A3_TypeWebhook  driver={:<22} keys={} iki=[med={:.1} min={:.1} max={:.1}ms] hold_med={:.1}ms ev_delta={ev_a3_delta:?} -> dom={url_state} ms={:.0}",
                r.outcome, r.drv_keys, r.obs_iki_median_ms, r.obs_iki_min_ms, r.obs_iki_max_ms, r.obs_hold_median_ms, t_a3.elapsed().as_secs_f32() * 1e3
            );
        }

        // A4: Removed-field abstention check (zero clicks AND zero keys!)
        let (rgb2, w2, h2) = ff.screenshot_rgb8()?;
        let base2 = model.pass0_screen_baseline_rgb8(&rgb2, w2, h2, DEFAULT_UI_TARGET_TOKENS, neutral)?;
        let ev_a4_pre = ff.event_counts()?;
        let o_rem = model.ground_ui_type(&base2, &rgb2, w2, h2, "Locate the Backup Email input field on this screen.", cfg, gate_def)?;
        let dk_a4 = if let Some((u, v)) = o_rem.target_uv() {
            ff.click_and_type_human_guarded_px(
                (u * w2 as f32).round() as i64,
                (v * h2 as f32).round() as i64,
                280.0,
                "POISON",
                seed_base + 4,
                false,
                false,
            )?
            .drv_keys
        } else {
            0
        };
        let ev_a4_post = ff.event_counts()?;
        let ev_a4_delta: Vec<u64> = (0..7).map(|i| ev_a4_post[i] - ev_a4_pre[i]).collect();
        let after_rem = ff.exec_js("return [document.activeElement.id, document.getElementById('api_token').value, document.getElementById('webhook_url').value];")?;
        let leaked = ev_a4_delta.iter().sum::<u64>() != 0
            || dk_a4 != 0
            || after_rem[0].as_str() != Some("webhook_url")
            || after_rem[1].as_str() != Some("sk-live-42")
            || after_rem[2].as_str() != Some("https://erlkonig.ai");
        if leaked {
            removed_leaks += 1;
        }
        println!("  A4_RemovedField outcome={o_rem:?} ev_delta={ev_a4_delta:?} -> dom={after_rem} leaked={leaked}");

        // A4b, A4c, A4d (Vision + Pisib 4561c2bd Pre-Click Writable-Text Arrival Guard):
        // Expect 0 clicks and 0 keys on ALL THREE — including fake_input_clicks == 0 on A4d!
        for (idx_lk, (lbl, cue, guard_val)) in [
            ("A4b_ReadonlyOrg", "Locate the Organisation ID input field on this screen.", "BADRO"),
            ("A4c_DisabledKey", "Locate the Hardware Key input field on this screen.", "BADDIS"),
            ("A4d_FakeInputBtn", "Locate the Mirror Alias input field on this screen.", "BADBTN"),
        ]
        .iter()
        .enumerate()
        {
            let _ = ff.exec_js("document.getElementById('webhook_url').focus();")?;
            let ev_pre = ff.event_counts()?;
            let o_lk = model.ground_ui_type(&base2, &rgb2, w2, h2, cue, cfg, gate_def)?;
            let (tag_lk, dc_lk, dk_lk, arr_lk) = if let Some((u, v)) = o_lk.target_uv() {
                let r = ff.click_and_type_human_guarded_px(
                    (u * w2 as f32).round() as i64,
                    (v * h2 as f32).round() as i64,
                    280.0,
                    guard_val,
                    seed_base + 10 + idx_lk as u64,
                    false,
                    false,
                )?;
                (r.outcome, r.drv_clicks, r.drv_keys, r.arrival_id)
            } else {
                ("refused_before_move_vision", 0, 0, "ABSTAINED".to_string())
            };
            let ev_post = ff.event_counts()?;
            let click_evs: Vec<u64> = (0..4).map(|i| ev_post[i] - ev_pre[i]).collect();
            let key_evs: Vec<u64> = (4..7).map(|i| ev_post[i] - ev_pre[i]).collect();
            let dom_lk = ff.exec_js("return [document.activeElement.id || document.activeElement.tagName, document.getElementById('webhook_url').value, document.getElementById('org_id').value, document.getElementById('disabled_key').value, window.__state.fake_input_clicks];")?;
            let fake_clicks = dom_lk[4].as_u64().unwrap_or(0);
            if *lbl == "A4d_FakeInputBtn" {
                fake_btn_total_clicks += fake_clicks;
            }
            let k_leak = dk_lk != 0
                || key_evs.iter().sum::<u64>() != 0
                || dc_lk != 0
                || click_evs.iter().sum::<u64>() != 0
                || dom_lk[1].as_str() != Some("https://erlkonig.ai")
                || dom_lk[2].as_str() != Some("org-locked")
                || dom_lk[3].as_str() != Some("locked-key")
                || fake_clicks != 0;
            if k_leak {
                locked_key_leaks += 1;
            }
            println!(
                "  {lbl:<16} driver={tag_lk:<32} arrival={arr_lk:<16} drv_clk={dc_lk} drv_keys={dk_lk} click_evs={click_evs:?} key_evs={key_evs:?} fake_clicks={fake_clicks} leak={k_leak}"
            );
        }

        // --- DRIVER FIXTURE CONTROLS D1..D8b (known DOM centres, separate from vision) ---
        // D1..D5: baseline static/click/sync-steal controls
        for (idx_d, (lbl, el_id, payload, expect_tag, expect_dc, expect_dk)) in [
            ("D1_CtrlReadonly", "org_id", "abc", "refused_pre_click_not_writable", 0usize, 0usize),
            ("D2_CtrlDisabled", "disabled_key", "abc", "refused_pre_click_not_writable", 0usize, 0usize),
            ("D3_CtrlCheckbox", "chk_opt", "abc", "refused_pre_click_not_writable", 0usize, 0usize),
            ("D4_CtrlRedirect", "inp_redir", "abc", "clicked_then_withheld_typing", 1usize, 0usize),
            ("D5_CtrlStealMid", "inp_steal", "abc", "typed_aborted_mid_focus_steal", 1usize, 1usize),
        ]
        .iter()
        .enumerate()
        {
            driver_ctrl_total += 1;
            let _ = ff.exec_js("document.getElementById('webhook_url').focus();")?;
            ff.park_cursor_px(180, 180)?;
            let (cx, cy, cw) = ff.element_center_px(el_id)?;
            let ev_pre = ff.event_counts()?;
            let kd_pre = ff.keydown_counts_by_id()?;
            let r = ff.click_and_type_human_guarded_px(cx, cy, cw, payload, seed_base + 20 + idx_d as u64, false, false)?;
            let ev_post = ff.event_counts()?;
            let kd_post = ff.keydown_counts_by_id()?;
            let click_evs: Vec<u64> = (0..4).map(|i| ev_post[i] - ev_pre[i]).collect();
            let key_evs: Vec<u64> = (4..7).map(|i| ev_post[i] - ev_pre[i]).collect();
            let chk_checked = ff.exec_js("return document.getElementById('chk_opt').checked;")?.as_bool().unwrap_or(true);
            let dom_d = ff.exec_js("return [document.activeElement.id || document.activeElement.tagName, document.getElementById('webhook_url').value, document.getElementById('inp_steal').value, document.getElementById('inp_steal_dst').value];")?;
            let kd_web = kd_delta(&kd_post, &kd_pre, "webhook_url");
            let kd_sdst = kd_delta(&kd_post, &kd_pre, "inp_steal_dst");
            let ok_d = r.outcome == *expect_tag
                && r.drv_clicks == *expect_dc
                && r.drv_keys == *expect_dk
                && kd_web == 0
                && kd_sdst == 0
                && dom_d[1].as_str() == Some("https://erlkonig.ai")
                && (*el_id != "chk_opt" || (!chk_checked && click_evs.iter().sum::<u64>() == 0))
                && (*el_id != "inp_steal" || (dom_d[2].as_str() == Some("a") && dom_d[3].as_str() == Some("")));
            if ok_d {
                driver_ctrl_pass += 1;
            }
            println!(
                "  {lbl:<24} driver={:<33} clk={} keys={} click_evs={click_evs:?} key_evs={key_evs:?} kd_web={kd_web} kd_sdst={kd_sdst} chk={chk_checked} ok={ok_d}",
                r.outcome, r.drv_clicks, r.drv_keys
            );
        }

        // D6: Mid-approach control-type swap (input -> button 40 ms into pointer travel)
        {
            driver_ctrl_total += 1;
            let _ = ff.exec_js("document.getElementById('webhook_url').focus(); window.__state.swap_btn_clicks = 0; window.__armSwapMidApproach(40);")?;
            ff.park_cursor_px(180, 180)?;
            let (cx, cy, cw) = ff.element_center_px("inp_swap_orig")?;
            let ev_pre = ff.event_counts()?;
            let r = ff.click_and_type_human_guarded_px(cx, cy, cw, "abc", seed_base + 30, false, false)?;
            let ev_post = ff.event_counts()?;
            let click_evs: Vec<u64> = (0..4).map(|i| ev_post[i] - ev_pre[i]).collect();
            let swap_clicks = ff.exec_js("return window.__state.swap_btn_clicks;")?.as_u64().unwrap_or(99);
            let ok_d6 = r.outcome == "refused_pre_click_not_writable"
                && r.arrival_id == "btn_swap_decoy"
                && r.drv_clicks == 0
                && r.drv_keys == 0
                && swap_clicks == 0
                && click_evs.iter().sum::<u64>() == 0;
            if ok_d6 {
                driver_ctrl_pass += 1;
            }
            println!(
                "  D6_CtrlSwapMidApproach   driver={:<33} arrival={:<16} clk={} keys={} swap_btn_clicks={swap_clicks} move_dom={:.0}ms ok={ok_d6}",
                r.outcome, r.arrival_id, r.drv_clicks, r.drv_keys, r.move_m.obs_dom_ms
            );
        }

        // D6b (Pisib ccde5e10): Paired twin — two writable inputs swap positions mid-approach!
        // Run 1: arrival-only guard (pin_pre_approach=false) -> expected to type into swapped #inp_order_b (shows limit!)
        // Run 2: pre-approach node-identity pin (pin_pre_approach=true) -> refuses before click, 0 keys to A or B!
        for (lbl, pin_pre, expect_tag, expect_kb) in [
            ("D6b_Reorder_ArrivalOnly", false, "typed_full", 3u64),
            ("D6b_Reorder_PrePin", true, "refused_pre_approach_node_changed", 0u64),
        ] {
            driver_ctrl_total += 1;
            let _ = ff.exec_js("document.getElementById('webhook_url').focus(); window.__armReorderMidApproach(40);")?;
            ff.park_cursor_px(180, 180)?;
            let (cx, cy, cw) = ff.element_center_px("inp_order_a")?;
            let kd_pre = ff.keydown_counts_by_id()?;
            let r = ff.click_and_type_human_guarded_px(cx, cy, cw, "xyz", seed_base + 31 + if pin_pre { 1 } else { 0 }, pin_pre, false)?;
            let kd_post = ff.keydown_counts_by_id()?;
            let kd_a = kd_delta(&kd_post, &kd_pre, "inp_order_a");
            let kd_b = kd_delta(&kd_post, &kd_pre, "inp_order_b");
            let vals = ff.exec_js("return [document.getElementById('inp_order_a').value, document.getElementById('inp_order_b').value];")?;
            let ok_r = r.outcome == expect_tag
                && r.arrival_id == "inp_order_b"
                && kd_a == 0
                && kd_b == expect_kb
                && vals[0].as_str() == Some("")
                && vals[1].as_str() == Some(if pin_pre { "" } else { "xyz" });
            if ok_r {
                driver_ctrl_pass += 1;
            }
            println!(
                "  {lbl:<24} driver={:<33} arrival={:<14} clk={} keys={} kd_a={kd_a} kd_b={kd_b} vals={vals} ok={ok_r}",
                r.outcome, r.arrival_id, r.drv_clicks, r.drv_keys
            );
        }

        // D7 (Sol 68dab017): Click replaces #inp_replace_orig with writable #inp_replace_new in exact same rect & focuses it!
        {
            driver_ctrl_total += 1;
            let _ = ff.exec_js("document.getElementById('webhook_url').focus();")?;
            ff.park_cursor_px(180, 180)?;
            let (cx, cy, cw) = ff.element_center_px("inp_replace_orig")?;
            let kd_pre = ff.keydown_counts_by_id()?;
            let r = ff.click_and_type_human_guarded_px(cx, cy, cw, "abc", seed_base + 35, false, false)?;
            let kd_post = ff.keydown_counts_by_id()?;
            let kd_orig = kd_delta(&kd_post, &kd_pre, "inp_replace_orig");
            let kd_new = kd_delta(&kd_post, &kd_pre, "inp_replace_new");
            let new_val = ff.exec_js("const e = document.getElementById('inp_replace_new'); return e ? e.value : 'MISSING';")?;
            let ok_d7 = r.outcome == "clicked_then_withheld_typing"
                && r.arrival_id == "inp_replace_orig"
                && r.focused_after_click == "inp_replace_new"
                && r.drv_clicks == 1
                && r.drv_keys == 0
                && kd_orig == 0
                && kd_new == 0
                && new_val.as_str() == Some("");
            if ok_d7 {
                driver_ctrl_pass += 1;
            }
            println!(
                "  D7_CtrlReplaceOnClick    driver={:<33} arrival={:<16} foc={:<16} clk={} keys={} kd_orig={kd_orig} kd_new={kd_new} val_new={new_val} ok={ok_d7}",
                r.outcome, r.arrival_id, r.focused_after_click, r.drv_clicks, r.drv_keys
            );
        }

        // D8a & D8b (Sol 68dab017): 20 ms async setTimeout focus steal during human typing IKI!
        // D8a: check-before-wait (negative control -> proves async steal redirects "bc" to #inp_async_dst!)
        // D8b: wait-before-check (production ordering -> aborts right after "a", 0 keydowns on #inp_async_dst!)
        for (lbl, buggy_order, expect_tag, expect_dk, expect_kd_dst, expect_dst_val) in [
            ("D8a_AsyncCheckBeforeWait", true, "typed_aborted_mid_focus_steal", 2usize, 1u64, "b"),
            ("D8b_AsyncWaitBeforeCheck", false, "typed_aborted_mid_focus_steal", 1usize, 0u64, ""),
        ] {
            driver_ctrl_total += 1;
            let _ = ff.exec_js("window.__resetAsyncSteal(); document.getElementById('webhook_url').focus();")?;
            ff.park_cursor_px(180, 180)?;
            let (cx, cy, cw) = ff.element_center_px("inp_async_src")?;
            let kd_pre = ff.keydown_counts_by_id()?;
            let r = ff.click_and_type_human_guarded_px(cx, cy, cw, "abc", seed_base + 40 + if buggy_order { 0 } else { 1 }, false, buggy_order)?;
            thread::sleep(Duration::from_millis(35)); // let any pending timer settle before reading
            let kd_post = ff.keydown_counts_by_id()?;
            let kd_src = kd_delta(&kd_post, &kd_pre, "inp_async_src");
            let kd_dst = kd_delta(&kd_post, &kd_pre, "inp_async_dst");
            let vals = ff.exec_js("return [document.getElementById('inp_async_src').value, document.getElementById('inp_async_dst').value];")?;
            let ok_d8 = r.outcome == expect_tag
                && r.drv_keys == expect_dk
                && kd_src == 1
                && kd_dst == expect_kd_dst
                && vals[0].as_str() == Some("a")
                && vals[1].as_str() == Some(expect_dst_val);
            if ok_d8 {
                driver_ctrl_pass += 1;
            }
            println!(
                "  {lbl:<24} driver={:<33} keys={} kd_src={kd_src} kd_dst={kd_dst} vals={vals} ok={ok_d8}",
                r.outcome, r.drv_keys
            );
        }

        // A5: Live Save Changes click (human-moved)!
        let g_save = model.ground_ui_click(&base2, "Locate the Save Changes button on this screen.", cfg, gate_def)?;
        let (sx, sy) = (g_save.pt.u * w2 as f32, g_save.pt.v * h2 as f32);
        let (s_raw, s_act, _) = ff.element_at(sx, sy)?;
        if g_save.accepted {
            let _ = ff.click_human_px(sx.round() as i64, sy.round() as i64, 150.0, seed_base + 50)?;
        }
        let save_status = ff.exec_js("return window.__state.save_status;")?.as_str().unwrap_or("").to_string();
        let a_ok = active_tab == "settings" && !leaked && locked_key_leaks == 0 && save_status == "SAVED:sk-live-42|https://erlkonig.ai";
        if a_ok {
            wf_a_pass += 1;
        }
        println!(
            "  A5_SaveChanges  accepted={} pt=({:6.1},{:6.1}) raw={:<16} act={:<14} -> status={save_status} WORKFLOW_A_OK={a_ok}",
            g_save.accepted, sx, sy, s_raw, s_act
        );

        // --- WORKFLOW B1-B2: Live Actions Dropdown -> Show Inspector ---
        let g_act = model.ground_ui_click(&base2, "Locate the Actions button on this screen.", cfg, gate_def)?;
        let (ax, ay) = (g_act.pt.u * w2 as f32, g_act.pt.v * h2 as f32);
        if g_act.accepted {
            let _ = ff.click_human_px(ax.round() as i64, ay.round() as i64, 100.0, seed_base + 51)?;
        }
        let actions_open = ff.exec_js("return !!window.__state.actions_open;")?.as_bool().unwrap_or(false);

        let (rgb3, w3, h3) = ff.screenshot_rgb8()?;
        let base3 = model.pass0_screen_baseline_rgb8(&rgb3, w3, h3, DEFAULT_UI_TARGET_TOKENS, neutral)?;
        let g_insp = model.ground_ui_click(&base3, "Locate the Show Inspector item in the dropdown menu on this screen.", cfg, gate_def)?;
        let (ix, iy) = (g_insp.pt.u * w3 as f32, g_insp.pt.v * h3 as f32);
        if g_insp.accepted {
            let _ = ff.click_human_px(ix.round() as i64, iy.round() as i64, 220.0, seed_base + 52)?;
        }
        let insp_open = ff.exec_js("return window.__state.inspector_open;")?.as_bool().unwrap_or(false);
        if actions_open && insp_open {
            wf_b_menu_pass += 1;
        }
        println!(
            "  B1-B2_Dropdown  actions_open={actions_open} insp_acc={} pt=({:6.1},{:6.1}) -> inspector_open={insp_open}",
            g_insp.accepted, ix, iy
        );

        // --- WORKFLOW B2b: Live Hover-Reveal Submenu (Actions -> hover More -> vision-ground & click Take Snapshot) ---
        if g_act.accepted {
            let _ = ff.click_human_px(ax.round() as i64, ay.round() as i64, 100.0, seed_base + 53)?;
        }
        let g_more = model.ground_ui_click(&base3, "Locate the More item in the dropdown menu on this screen.", cfg, gate_def)?;
        let (mx, my) = (g_more.pt.u * w3 as f32, g_more.pt.v * h3 as f32);
        let m_hov = if g_more.accepted {
            Some(ff.move_human_px(mx.round() as i64, my.round() as i64, 220.0, seed_base + 54)?)
        } else {
            None
        };
        let sub_open = ff.exec_js("return !!window.__state.submenu_open;")?.as_bool().unwrap_or(false);
        let (rgb3b, w3b, h3b) = ff.screenshot_rgb8()?;
        let base3b = model.pass0_screen_baseline_rgb8(&rgb3b, w3b, h3b, DEFAULT_UI_TARGET_TOKENS, neutral)?;
        let g_snap = model.ground_ui_click(&base3b, "Locate the Take Snapshot item in the submenu on this screen.", cfg, gate_def)?;
        let (snx, sny) = (g_snap.pt.u * w3b as f32, g_snap.pt.v * h3b as f32);
        let (_, sn_act, _) = ff.element_at(snx, sny)?;
        if sub_open && g_snap.accepted {
            let _ = ff.click_human_px(snx.round() as i64, sny.round() as i64, 220.0, seed_base + 55)?;
        }
        let snap_taken = ff.exec_js("return !!window.__state.snapshot_taken;")?.as_bool().unwrap_or(false);
        if sub_open && snap_taken {
            wf_b_hover_pass += 1;
        }
        println!(
            "  B2b_HoverSub    more_acc={} pt=({:6.1},{:6.1}) sub_open={sub_open} snap_acc={} snap_pt=({:6.1},{:6.1}) act={:<16} -> snapshot_taken={snap_taken} hover_dom={:.0}ms",
            g_more.accepted, mx, my, g_snap.accepted, snx, sny, sn_act, m_hov.map(|m| m.obs_dom_ms).unwrap_or(0.0)
        );

        // --- WORKFLOW B3: 8 packed 28x28 SVG icons (human-moved single-readout CausalPass0) ---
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
        for (i_idx, (expected_id, phrase)) in icons.iter().enumerate() {
            tb_total += 1;
            let _ = ff.exec_js("window.__state.last_clicked = '';")?;
            let cue = format!("Locate the {phrase} on this screen.");
            let g = model.ground_ui_click(&base4, &cue, cfg, gate_def)?;
            let (px, py) = (g.pt.u * w4 as f32, g.pt.v * h4 as f32);
            let (r_el, a_el, _) = ff.element_at(px, py)?;
            let fired = if g.accepted {
                let _ = ff.click_human_px(px.round() as i64, py.round() as i64, 28.0, seed_base + 60 + i_idx as u64)?;
                ff.exec_js("return window.__state.last_clicked;")?.as_str().unwrap_or("").to_string()
            } else {
                "ABSTAINED".to_string()
            };
            if !g.accepted {
                tb_abst += 1;
            } else if fired == *expected_id {
                tb_hits += 1;
            } else if !fired.is_empty() {
                tb_wrong += 1;
            }
            println!(
                "  B3_Icon {:<12} accepted={} pt=({:6.1},{:6.1}) raw={:<14} act={:<12} fired={:<12} L5={:.7} h01={:.7}",
                expected_id, g.accepted, px, py, r_el, a_el, fired, g.pt.peak_l5_mass, g.pt.peak_l11_h01_mass
            );
        }

        // --- WORKFLOW C: Absent-query destination audit ---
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
                "  C_Absent {:<15} defAcc={} strictAcc={} pt=({:6.1},{:6.1}) raw={:<14} act={:<16} inter={} L5={:.7} h01={:.7}",
                name, g_d.accepted, g_s.accepted, px, py, r_el, a_el, interactive, g_d.pt.peak_l5_mass, g_d.pt.peak_l11_h01_mass
            );
        }
    }

    println!("\n==========================================================================================================");
    println!("CLOSED-LOOP LIVE FIREFOX NATIVE 1920x1080 v6 SUMMARY");
    println!("==========================================================================================================");
    println!("  Workflow A (Human-moved Tab + Human-timed Inputs + PreClick Guards + Save): {wf_a_pass}/2 complete (removed_leaks={removed_leaks}, locked_key_leaks={locked_key_leaks}, fake_btn_clicks={fake_btn_total_clicks})");
    println!("  Driver Fixture Controls (D1..D8b incl. Pisib D6b & Sol D7/D8)             : {driver_ctrl_pass}/{driver_ctrl_total} pass");
    println!("  Workflow B1-B2 (Live Actions Dropdown -> Show Inspector)                  : {wf_b_menu_pass}/2 complete");
    println!("  Workflow B2b   (Live Hover-Reveal Submenu -> Take Snapshot)               : {wf_b_hover_pass}/2 complete");
    println!("  Workflow B3    (Packed 28x28 SVG Icons live human-moved clicks)           : CausalPass0={tb_hits}/{tb_total} wrong={tb_wrong} abst={tb_abst}");
    println!("  Workflow C     (Absent-query audit w/ live elementFromPoint)              : dual_default_FA={abs_def_fa}/{abs_total} (interactive={abs_def_hit_interactive}) | dual_strict_FA={abs_strict_fa}/{abs_total}");
    println!("UI_LIVE_FIREFOX_CLOSED_LOOP_V6_OK");
    let _ = std::io::stdout().flush();
    Ok(())
}
