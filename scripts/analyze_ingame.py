#!/usr/bin/env python3
"""Worlds 2026 In-Game HUD Telemetry Extractor (single-pass 10 fps POC with GPU hwaccel, parallel workers, progress bar & ETA).

Links to the Pick Phase output (.draft_feed.json) and produces per game:
  - <stem>.g<N>.hud_10fps.parquet    10fps unified telemetry across ALL 4 HUD zones:
                                     10x HP/Mana/XP bars, Top objectives & scoreboard, Bottom-left
                                     selected champ stats & spell CDs, Bottom-center levels/ults/summs/
                                     quests/CS/KDA/vision/lane-gold-diff, Bottom-right minimap towers,
                                     plates, jungle camps, lane minions, 10x champ (x,y) & 45 distances
  - <stem>.g<N>.ingame_meta.json     Roster linkage, timing, mode breakdown, replay intervals, hwaccel info
  - <stem>.g<N>.ingame_summary.png   Annotated multi-timestamp verification sheet with minimap overlay
  - <stem>.g<N>.ingame_viewer.html   Interactive video + live synchronized HUD & SVG minimap radar

Optional `--bars-fps 60` also runs the dedicated 60 fps cropped HP/Mana/XP bar pass (`fast_60fps.parquet`).

Usage:
    # Full Game 1 extraction (10 fps single-pass, GPU hwaccel, 4 workers, progress bar + ETA)
    python scripts/analyze_ingame.py <trimmed.mp4> --game 1

    # Custom slice or FPS
    python scripts/analyze_ingame.py <trimmed.mp4> --game 1 --window 770:1040 --fps 10
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
import concurrent.futures
import html
import json
import multiprocessing
import os
import re
import queue
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from analyze_draft import DEFAULT_DDRAGON_VERSION, fmt_hms, map_segments_to_trimmed_timeline, run_ffprobe_info  # noqa: E402
from ingame.layout import (  # noqa: E402
    BASE_H,
    BASE_W,
    BOT_CENTER_CROP,
    HUD_MODE_REPLAY,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    HUD_MODE_UNKNOWN,
    INHIBITOR_COORDS,
    JUNGLE_CAMP_COORDS,
    LANE_POLYLINES,
    MINIMAP_ENLARGED_RECT,
    MINIMAP_STD_RECT,
    TOP_GOLD_STRIP,
    TOP_KILLS_STRIP,
    TOWER_COORDS,
    TOWER_LANE_PROGRESS,
    classify_hud_mode,
    detect_minimap_rect,
)
from ingame.baron_reconcile import (  # noqa: E402
    build_baron_events,
    encode_baron_strip_png,
    extract_baron_strip_bgr,
    reconcile_and_verify_baron,
)
from ingame.elder_reconcile import (  # noqa: E402
    build_elder_events,
    encode_elder_strip_png,
    extract_elder_strip_bgr,
    reconcile_and_verify_elder,
)
from ingame.focus_reconcile import (  # noqa: E402
    encode_focus_panel_png,
    extract_focus_panel_bgr,
    reconcile_and_verify_focus,
)
from ingame.gold_reconcile import reconcile_and_verify_gold  # noqa: E402
from ingame.kill_feed import KillFeedExtractor  # noqa: E402
from ingame.kills_reconcile import (  # noqa: E402
    aggregate_kill_feed_events,
    build_kill_events,
    encode_kills_strip_png,
    reconcile_and_verify_kills,
)
from ingame.objectives_reconcile import (  # noqa: E402
    encode_top_left_strip_png,
    extract_top_left_strip_bgr,
    reconcile_and_verify_objectives,
)
from ingame.ocr_digits import DigitReader  # noqa: E402
from ingame.towers_reconcile import encode_tower_strip_png, reconcile_and_verify_towers  # noqa: E402
from ingame.bottom_center_reconcile import (  # noqa: E402
    encode_z3_gear_strip_png,
    extract_z3_gear_strip_bgr,
    reconcile_and_verify_bottom_center,
)
from ingame.zone_bottom_center import BottomCenterZoneExtractor, extract_bars_60fps  # noqa: E402
from ingame.zone_bottom_left import BottomLeftZoneExtractor, load_champ_resource_types  # noqa: E402
from ingame.zone_minimap import MinimapZoneExtractor  # noqa: E402
from ingame.minimap_reconcile import reconcile_and_verify_minimap  # noqa: E402
from ingame.zone_top import TopZoneExtractor  # noqa: E402


# ---------------------------------------------------------------------------
# Hardware Acceleration Auto-Probe
# ---------------------------------------------------------------------------

def probe_hwaccel(video: Path, preferred: str = "auto") -> str:
    """Verify which ffmpeg hardware decoder works cleanly on this video (fallback to CPU if none)."""
    if preferred == "none":
        return "none"
    order = ["cuda", "d3d12va", "d3d11va"] if preferred == "auto" else [preferred, "cuda", "d3d12va", "d3d11va"]
    seen: set[str] = set()
    for hw in order:
        if hw in seen or hw == "none":
            continue
        seen.add(hw)
        cmd = [
            "ffmpeg", "-v", "error", "-hwaccel", hw,
            "-ss", "10", "-t", "0.5", "-i", str(video),
            "-frames:v", "1", "-f", "null", "-",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=15)
            if r.returncode == 0:
                return hw
        except Exception:
            pass
    return "none"


def render_progress_bar(done: int, total: int, elapsed: float, prefix: str = "") -> str:
    total = max(1, total)
    frac = min(1.0, max(0.0, done / total))
    width = 26
    filled = int(round(frac * width))
    bar = "#" * filled + "-" * (width - filled)
    fps = done / max(elapsed, 0.05)
    rem = max(0, total - done)
    eta_sec = rem / max(fps, 0.05) if done > 0 else 0.0
    eta_str = fmt_hms(eta_sec) if done > 0 else "--:--"
    return (
        f"{prefix}[{bar}] {frac * 100:5.1f}% | "
        f"{done:,}/{total:,} frames | {fps:5.1f} fps | "
        f"elapsed {fmt_hms(elapsed)} | ETA {eta_str}"
    )


# ---------------------------------------------------------------------------
# Worker: Single-Pass 10fps Full 4-Zone + Bars Chunk Extractor
# ---------------------------------------------------------------------------

def _read_frame_into(stream: Any, mv: memoryview, frame_bytes: int) -> bool:
    """Read exactly one rawvideo frame into a reusable buffer without allocating or copying."""
    got = 0
    while got < frame_bytes:
        n = stream.readinto(mv[got:])
        if not n:
            return False
        got += n
    return True


def _process_chunk_worker(
    args_tuple: tuple,
) -> tuple[
    int,
    list[dict[str, Any]],
    list[tuple[str, float, bytes, dict[str, Any]]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[dict[str, Any]],
]:
    """Process one chronological chunk [start_sec, end_sec) at target fps in a worker process."""
    (
        chunk_id,
        video_str,
        start_sec,
        end_sec,
        fps,
        hwaccel,
        roster_champ_ids,
        dd_dir_str,
        progress_queue,
        capture_targets,
        need_scale,
    ) = args_tuple

    # Avoid thread oversubscription across parallel worker processes
    cv2.setNumThreads(1)

    video = Path(video_str)
    dd_dir = Path(dd_dir_str)
    dur = max(0.2, end_sec - start_sec)
    frame_bytes = BASE_W * BASE_H * 3

    cmd = ["ffmpeg", "-v", "error"]
    if hwaccel and hwaccel != "none":
        cmd += ["-hwaccel", hwaccel]
    vf = f"fps={fps:.4f},scale={BASE_W}:{BASE_H}" if need_scale else f"fps={fps:.4f}"
    cmd += [
        "-ss", f"{max(0.0, start_sec):.3f}",
        "-t", f"{dur:.3f}",
        "-i", str(video),
        "-vf", vf,
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1",
    ]

    reader = DigitReader()
    top_ex = TopZoneExtractor(reader)
    bl_ex = BottomLeftZoneExtractor(reader, dd_dir, roster_champ_ids)
    bc_ex = BottomCenterZoneExtractor(reader, dd_dir, roster_champ_ids=roster_champ_ids)
    mm_ex = MinimapZoneExtractor(reader, dd_dir, roster_champ_ids)
    kf_ex = KillFeedExtractor(dd_dir, roster_champ_ids)
    res_map = load_champ_resource_types(dd_dir, roster_champ_ids)
    roster_res_types = [res_map.get(cid, "mana") for cid in roster_champ_ids]

    bx0, by0, bx1, by1 = BOT_CENTER_CROP
    gx0, gy0, gx1, gy1 = TOP_GOLD_STRIP
    rows: list[dict[str, Any]] = []
    captured: dict[str, tuple[str, float, bytes, dict[str, Any]]] = {}
    gold_crops: list[tuple[float, bytes]] = []
    tower_crops: list[tuple[float, bytes]] = []
    kill_crops: list[tuple[float, bytes]] = []
    baron_crops: list[tuple[float, bytes]] = []
    baron_seen_t: set[float] = set()
    baron_pre_buf: deque[tuple[float, np.ndarray]] = deque(maxlen=2)
    post_baron_capture = 0
    elder_crops: list[tuple[float, bytes]] = []
    elder_seen_t: set[float] = set()
    elder_pre_buf: deque[tuple[float, np.ndarray]] = deque(maxlen=2)
    post_elder_capture = 0
    top_left_crops: list[tuple[float, bytes]] = []
    last_obj_flag_t = -999.0
    focus_crops: list[tuple[float, bytes]] = []
    prev_focus_champ: str | None = None
    last_focus_anchor_t = -999.0
    last_focus_flag_t = -999.0
    z3_crops: list[tuple[float, bytes]] = []
    last_z3_anchor_t = -999.0
    last_z3_flag_t = -999.0
    z3_early_count = 0
    kill_feed_obs: list[dict[str, Any]] = []
    saw_first_live = False
    last_anchor_t = -999.0
    last_flag_crop_t = -999.0
    last_tw_anchor_t = -999.0
    last_tw_flag_t = -999.0
    prev_obs_tw_strip: tuple[float, bytes] | None = None
    last_kl_anchor_t = -999.0
    last_kl_flag_t = -999.0
    prev_obs_kl_strip: tuple[float, bytes] | None = None
    MAX_GOLD_CROPS = 400
    MAX_TOWER_CROPS = 300
    MAX_KILL_CROPS = 320
    MAX_BARON_CROPS = 320
    MAX_ELDER_CROPS = 320
    MAX_OBJ_CROPS = 180
    MAX_FOCUS_CROPS = 220
    MAX_Z3_CROPS = 120

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    idx = 0
    reported = 0
    REPORT_BATCH = 20
    raw_buf = bytearray(frame_bytes)
    raw_mv = memoryview(raw_buf)
    frame = np.frombuffer(raw_buf, dtype=np.uint8).reshape((BASE_H, BASE_W, 3))

    try:
        while True:
            if not _read_frame_into(proc.stdout, raw_mv, frame_bytes):
                break
            t_sec = round(start_sec + idx / fps, 3)

            hud_mode = classify_hud_mode(frame)
            row: dict[str, Any] = {
                "t_sec": t_sec,
                "t_hms": fmt_hms(t_sec),
                "hud_mode": hud_mode,
            }

            if hud_mode in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
                # 10x HP / Resource / XP bars directly from bottom-center crop!
                hp, mp, xp, mp_cols = extract_bars_60fps(frame[by0:by1, bx0:bx1], hud_mode, res_types=roster_res_types)
                for i in range(10):
                    row[f"p{i}_hp_pct"] = None if np.isnan(hp[i]) else float(hp[i])
                    row[f"p{i}_mana_pct"] = None if np.isnan(mp[i]) else float(mp[i])
                    row[f"p{i}_xp_pct"] = None if np.isnan(xp[i]) else float(xp[i])
                    row[f"p{i}_res_type"] = roster_res_types[i] if i < len(roster_res_types) else "mana"
                    row[f"p{i}_res_color"] = mp_cols[i]

                # All 4 HUD zones!
                row.update(top_ex.extract(frame))
                row.update(bl_ex.extract(frame))
                row.update(bc_ex.extract(frame, hud_mode))
                row.update(mm_ex.extract(frame, t_sec))

                # Buffer compact 360x62 TOP_GOLD_STRIP PNG for Stage-2 Windows OCR second attempt
                if len(gold_crops) < MAX_GOLD_CROPS and not row.get("gold_occluded", False):
                    need_buf = False
                    if not saw_first_live:
                        saw_first_live = True
                        need_buf = True
                        last_anchor_t = t_sec
                    elif t_sec - last_anchor_t >= 120.0:
                        need_buf = True
                        last_anchor_t = t_sec
                    elif row.get("_gold_needs_recheck") and (t_sec - last_flag_crop_t >= 0.5):
                        need_buf = True
                        last_flag_crop_t = t_sec
                    if need_buf:
                        ok_g, enc_g = cv2.imencode(".png", frame[gy0:gy1, gx0:gx1])
                        if ok_g:
                            gold_crops.append((t_sec, enc_g.tobytes()))

                # Buffer compact 132x44 tower strips for Stage-2 transition verification
                if not row.get("towers_occluded", False):
                    need_tw_buf = False
                    if prev_obs_tw_strip is None:
                        need_tw_buf = True
                        last_tw_anchor_t = t_sec
                    elif t_sec - last_tw_anchor_t >= 120.0:
                        need_tw_buf = True
                        last_tw_anchor_t = t_sec
                    elif row.get("_towers_changed"):
                        need_tw_buf = True
                        if len(tower_crops) < MAX_TOWER_CROPS:
                            tower_crops.append(prev_obs_tw_strip)
                    elif row.get("_towers_needs_recheck") and (t_sec - last_tw_flag_t >= 0.5):
                        need_tw_buf = True
                        last_tw_flag_t = t_sec
                    tw_png = encode_tower_strip_png(frame) if (need_tw_buf or row.get("_towers_changed") or prev_obs_tw_strip is None) else None
                    if tw_png is not None:
                        prev_obs_tw_strip = (t_sec, tw_png)
                        if need_tw_buf and len(tower_crops) < MAX_TOWER_CROPS:
                            tower_crops.append((t_sec, tw_png))

                # Buffer compact 128x44 kill strips for Stage-2 transition verification
                if not row.get("kills_occluded", False):
                    need_kl_buf = False
                    if prev_obs_kl_strip is None:
                        need_kl_buf = True
                        last_kl_anchor_t = t_sec
                    elif t_sec - last_kl_anchor_t >= 120.0:
                        need_kl_buf = True
                        last_kl_anchor_t = t_sec
                    elif row.get("_kills_changed"):
                        need_kl_buf = True
                        if len(kill_crops) < MAX_KILL_CROPS:
                            kill_crops.append(prev_obs_kl_strip)
                    elif row.get("_kills_needs_recheck") and (t_sec - last_kl_flag_t >= 0.5):
                        need_kl_buf = True
                        last_kl_flag_t = t_sec
                    kl_png = encode_kills_strip_png(frame) if (need_kl_buf or row.get("_kills_changed") or prev_obs_kl_strip is None) else None
                    if kl_png is not None:
                        prev_obs_kl_strip = (t_sec, kl_png)
                        if need_kl_buf and len(kill_crops) < MAX_KILL_CROPS:
                            kill_crops.append((t_sec, kl_png))

                kf_hits = kf_ex.extract(frame, t_sec)
                if kf_hits:
                    kill_feed_obs.extend(kf_hits)

                # Buffer compact 348x60 Baron strips around every transition (2 pre + current + 5 post)
                if not row.get("baron_occluded", False):
                    b_strip = extract_baron_strip_bgr(frame)
                    if row.get("_baron_changed"):
                        for pt, ps in list(baron_pre_buf):
                            if pt not in baron_seen_t and len(baron_crops) < MAX_BARON_CROPS:
                                enc_p = encode_baron_strip_png(ps)
                                if enc_p is not None:
                                    baron_crops.append((pt, enc_p))
                                    baron_seen_t.add(pt)
                        if t_sec not in baron_seen_t and len(baron_crops) < MAX_BARON_CROPS:
                            enc_c = encode_baron_strip_png(b_strip)
                            if enc_c is not None:
                                baron_crops.append((t_sec, enc_c))
                                baron_seen_t.add(t_sec)
                        post_baron_capture = 5
                    elif post_baron_capture > 0:
                        if t_sec not in baron_seen_t and len(baron_crops) < MAX_BARON_CROPS:
                            enc_c = encode_baron_strip_png(b_strip)
                            if enc_c is not None:
                                baron_crops.append((t_sec, enc_c))
                                baron_seen_t.add(t_sec)
                        post_baron_capture -= 1
                    baron_pre_buf.append((t_sec, b_strip))

                # Buffer compact 360x100 Elder Buff strips around every transition (2 pre + current + 5 post)
                if not row.get("elder_occluded", False):
                    e_strip = extract_elder_strip_bgr(frame)
                    if row.get("_elder_changed"):
                        for pt, ps in list(elder_pre_buf):
                            if pt not in elder_seen_t and len(elder_crops) < MAX_ELDER_CROPS:
                                enc_ep = encode_elder_strip_png(ps)
                                if enc_ep is not None:
                                    elder_crops.append((pt, enc_ep))
                                    elder_seen_t.add(pt)
                        if t_sec not in elder_seen_t and len(elder_crops) < MAX_ELDER_CROPS:
                            enc_ec = encode_elder_strip_png(e_strip)
                            if enc_ec is not None:
                                elder_crops.append((t_sec, enc_ec))
                                elder_seen_t.add(t_sec)
                        post_elder_capture = 5
                    elif post_elder_capture > 0:
                        if t_sec not in elder_seen_t and len(elder_crops) < MAX_ELDER_CROPS:
                            enc_ec = encode_elder_strip_png(e_strip)
                            if enc_ec is not None:
                                elder_crops.append((t_sec, enc_ec))
                                elder_seen_t.add(t_sec)
                        post_elder_capture -= 1
                    elder_pre_buf.append((t_sec, e_strip))

                # Buffer compact 230x54 Top-Left objective strips on flagged/changed rows
                if len(top_left_crops) < MAX_OBJ_CROPS and (
                    row.get("_obj_needs_recheck")
                    or (row.get("_obj_changed") and not row.get("obj_timers_occluded", False))
                ) and (t_sec - last_obj_flag_t >= 0.25):
                    enc_tl = encode_top_left_strip_png(extract_top_left_strip_bgr(frame))
                    if enc_tl is not None:
                        top_left_crops.append((t_sec, enc_tl))
                        last_obj_flag_t = t_sec

                # Buffer compact 274x112 focus strips for Stage-2 verification (on switch, flagged, or 25s anchor)
                cur_fc = row.get("selected_champ")
                if row.get("focus_visible") and len(focus_crops) < MAX_FOCUS_CROPS:
                    need_fc = False
                    if cur_fc != prev_focus_champ:
                        need_fc = True
                        last_focus_anchor_t = t_sec
                    elif t_sec - last_focus_anchor_t >= 25.0:
                        need_fc = True
                        last_focus_anchor_t = t_sec
                    elif row.get("_focus_needs_stage2") and (t_sec - last_focus_flag_t >= 0.2):
                        need_fc = True
                        last_focus_flag_t = t_sec
                    if need_fc:
                        enc_f = encode_focus_panel_png(extract_focus_panel_bgr(frame))
                        if enc_f:
                            focus_crops.append((t_sec, enc_f))
                prev_focus_champ = cur_fc if row.get("focus_visible") else None

                # Buffer compact 488x260 Zone 3 gear strips (early anchors, 90s periodic, changes, low-conf)
                if hud_mode == HUD_MODE_STANDARD and len(z3_crops) < MAX_Z3_CROPS:
                    need_z3 = False
                    if z3_early_count < 3 and (t_sec - last_z3_anchor_t >= 20.0):
                        need_z3 = True
                        z3_early_count += 1
                        last_z3_anchor_t = t_sec
                    elif t_sec - last_z3_anchor_t >= 90.0:
                        need_z3 = True
                        last_z3_anchor_t = t_sec
                    elif row.get("_z3_gear_changed") and (t_sec - last_z3_flag_t >= 2.0):
                        need_z3 = True
                        last_z3_flag_t = t_sec
                    elif row.get("_z3_needs_stage2") and (t_sec - last_z3_flag_t >= 3.0):
                        need_z3 = True
                        last_z3_flag_t = t_sec
                    if need_z3:
                        enc_z3 = encode_z3_gear_strip_png(extract_z3_gear_strip_bgr(frame))
                        if enc_z3 is not None:
                            z3_crops.append((t_sec, enc_z3))
            else:
                row["minimap_mode"] = detect_minimap_rect(frame)[0]
                prev_focus_champ = None

            rows.append(row)

            # Capture representative verification frames (JPEG-encoded bytes for lightweight IPC)
            for cap_key, cap_label, want_mode, min_t in capture_targets:
                if cap_key not in captured and hud_mode == want_mode and t_sec >= min_t:
                    ok, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if ok:
                        captured[cap_key] = (cap_label, t_sec, enc.tobytes(), dict(row))

            idx += 1
            if progress_queue is not None and (idx - reported) >= REPORT_BATCH:
                progress_queue.put(idx - reported)
                reported = idx
    finally:
        if progress_queue is not None and idx > reported:
            progress_queue.put(idx - reported)
        if proc.stdout:
            proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    return chunk_id, rows, list(captured.values()), gold_crops, tower_crops, kill_crops, baron_crops, elder_crops, top_left_crops, focus_crops, z3_crops, kill_feed_obs


def run_parallel_10fps_extraction(
    video: Path,
    start_sec: float,
    end_sec: float,
    fps: float,
    hwaccel: str,
    workers: int,
    roster_champ_ids: list[str],
    dd_dir: Path,
    need_scale: bool = True,
    blue_team: str = "BLUE",
    red_team: str = "RED",
) -> tuple[
    list[dict[str, Any]],
    list[tuple[str, float, np.ndarray, dict[str, Any]]],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Run single-pass 10fps extraction across parallel chunks with live progress bar + ETA."""
    dur = max(0.5, end_sec - start_sec)
    total_frames_est = int(round(dur * fps))
    n_workers = max(1, min(workers, int(dur // 45) or 1))

    # Split timeline evenly into n_workers chunks
    edges = np.linspace(start_sec, end_sec, n_workers + 1)
    t_early = start_sec + min(25.0, dur * 0.06)
    t_mid = start_sec + dur * 0.45
    t_late = start_sec + dur * 0.80

    # Assign capture targets to chunks that cover each timestamp
    all_targets = [
        ("early", "EARLY STANDARD HUD", HUD_MODE_STANDARD, t_early),
        ("teamfight", "TEAMFIGHT HUD", HUD_MODE_TEAMFIGHT, start_sec + 5.0),
        ("mid", "MID-GAME STANDARD HUD", HUD_MODE_STANDARD, t_mid),
        ("late", "LATE-GAME STANDARD HUD", HUD_MODE_STANDARD, t_late),
        ("replay", "REPLAY DETECTED (MASKED)", HUD_MODE_REPLAY, start_sec + 5.0),
    ]

    t0 = time.time()
    print(
        f"  Decoding: hwaccel={hwaccel} | workers={n_workers} | target={total_frames_est:,} frames @ {fps:.1f} fps",
        flush=True,
    )

    all_rows_by_chunk: dict[int, list[dict[str, Any]]] = {}
    all_caps_raw: list[tuple[str, float, bytes, dict[str, Any]]] = []
    all_gold_crops: dict[float, bytes] = {}
    all_tower_crops: dict[float, bytes] = {}
    all_kill_crops: dict[float, bytes] = {}
    all_baron_crops: dict[float, bytes] = {}
    all_elder_crops: dict[float, bytes] = {}
    all_top_left_crops: dict[float, bytes] = {}
    all_focus_crops: dict[float, bytes] = {}
    all_z3_crops: dict[float, bytes] = {}
    all_kill_feed_obs: list[dict[str, Any]] = []
    chunk_start_t_secs: list[float] = []

    if n_workers == 1:
        chunk_id, rows, caps, g_crops, t_crops, k_crops, b_crops, e_crops, tl_crops, f_crops, z3_crops, kf_obs = _run_single_worker_with_progress(
            video, start_sec, end_sec, fps, hwaccel, roster_champ_ids, dd_dir, all_targets, total_frames_est,
            need_scale=need_scale,
        )
        all_rows_by_chunk[chunk_id] = rows
        all_caps_raw.extend(caps)
        if rows:
            chunk_start_t_secs.append(float(rows[0]["t_sec"]))
        for ts_c, png_b in g_crops:
            all_gold_crops[float(ts_c)] = png_b
        for ts_c, png_b in t_crops:
            all_tower_crops[float(ts_c)] = png_b
        for ts_c, png_b in k_crops:
            all_kill_crops[float(ts_c)] = png_b
        for ts_c, png_b in b_crops:
            all_baron_crops[float(ts_c)] = png_b
        for ts_c, png_b in e_crops:
            all_elder_crops[float(ts_c)] = png_b
        for ts_c, png_b in tl_crops:
            all_top_left_crops[float(ts_c)] = png_b
        for ts_c, png_b in f_crops:
            all_focus_crops[float(ts_c)] = png_b
        for ts_c, png_b in z3_crops:
            all_z3_crops[float(ts_c)] = png_b
        all_kill_feed_obs.extend(kf_obs)
    else:
        manager = multiprocessing.Manager()
        prog_q = manager.Queue()
        job_args = []
        for cid in range(n_workers):
            c_start, c_end = float(edges[cid]), float(edges[cid + 1])
            c_targets = [
                tgt for tgt in all_targets
                if (tgt[3] < c_end and (tgt[0] in ("teamfight", "replay") or tgt[3] >= c_start - 1.0))
            ]
            job_args.append((
                cid, str(video), c_start, c_end, fps, hwaccel,
                roster_champ_ids, str(dd_dir), prog_q, c_targets, need_scale,
            ))

        done_frames = 0
        last_print = 0.0
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_process_chunk_worker, ja) for ja in job_args]
            while True:
                # Drain progress queue
                while True:
                    try:
                        inc = prog_q.get_nowait()
                        done_frames += int(inc)
                    except queue.Empty:
                        break
                now = time.time()
                if now - last_print >= 1.5:
                    print("  " + render_progress_bar(done_frames, total_frames_est, now - t0), flush=True)
                    last_print = now
                if all(f.done() for f in futs):
                    # Drain any remaining items
                    while True:
                        try:
                            done_frames += int(prog_q.get_nowait())
                        except queue.Empty:
                            break
                    break
                time.sleep(0.15)

            for f in futs:
                cid, rows, caps, g_crops, t_crops, k_crops, b_crops, e_crops, tl_crops, f_crops, z3_crops, kf_obs = f.result()
                all_rows_by_chunk[cid] = rows
                all_caps_raw.extend(caps)
                if rows:
                    chunk_start_t_secs.append(float(rows[0]["t_sec"]))
                for ts_c, png_b in g_crops:
                    all_gold_crops[float(ts_c)] = png_b
                for ts_c, png_b in t_crops:
                    all_tower_crops[float(ts_c)] = png_b
                for ts_c, png_b in k_crops:
                    all_kill_crops[float(ts_c)] = png_b
                for ts_c, png_b in b_crops:
                    all_baron_crops[float(ts_c)] = png_b
                for ts_c, png_b in e_crops:
                    all_elder_crops[float(ts_c)] = png_b
                for ts_c, png_b in tl_crops:
                    all_top_left_crops[float(ts_c)] = png_b
                for ts_c, png_b in f_crops:
                    all_focus_crops[float(ts_c)] = png_b
                for ts_c, png_b in z3_crops:
                    all_z3_crops[float(ts_c)] = png_b
                all_kill_feed_obs.extend(kf_obs)

        print("  " + render_progress_bar(done_frames, max(done_frames, total_frames_est), time.time() - t0), flush=True)
        manager.shutdown()

    # Merge chunks chronologically & assign sequential sample_idx
    merged_rows: list[dict[str, Any]] = []
    for cid in sorted(all_rows_by_chunk.keys()):
        merged_rows.extend(all_rows_by_chunk[cid])
    merged_rows.sort(key=lambda r: r["t_sec"])
    t_to_idx: dict[float, int] = {}
    for idx, r in enumerate(merged_rows):
        r["sample_idx"] = idx
        t_to_idx[float(r["t_sec"])] = idx

    # Stage-2 global verification & reconciliation (all 8 passes write disjoint columns & are independent)
    chunk_start_indices = sorted({t_to_idx[t] for t in chunk_start_t_secs if t in t_to_idx})
    crop_cache = {t_to_idx[t]: b for t, b in all_gold_crops.items() if t in t_to_idx}
    tower_crop_cache = {t_to_idx[t]: b for t, b in all_tower_crops.items() if t in t_to_idx}
    kill_crop_cache = {t_to_idx[t]: b for t, b in all_kill_crops.items() if t in t_to_idx}
    baron_crop_cache = {t_to_idx[t]: b for t, b in all_baron_crops.items() if t in t_to_idx}
    elder_crop_cache = {t_to_idx[t]: b for t, b in all_elder_crops.items() if t in t_to_idx}
    t_s2 = time.time()
    print(
        f"  Running 8 Stage-2 reconciliation passes in parallel "
        f"(gold={len(crop_cache)}, towers={len(tower_crop_cache)}, kills={len(kill_crop_cache)}, "
        f"baron={len(baron_crop_cache)}, elder={len(elder_crop_cache)}, "
        f"obj={len(all_top_left_crops)}, focus={len(all_focus_crops)}, z3={len(all_z3_crops)} strips)...",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as s2_pool:
        s2_futs = {
            "gold": s2_pool.submit(reconcile_and_verify_gold, merged_rows, video, chunk_start_indices, crop_cache),
            "towers": s2_pool.submit(reconcile_and_verify_towers, merged_rows, video, chunk_start_indices, tower_crop_cache),
            "kills": s2_pool.submit(reconcile_and_verify_kills, merged_rows, video, chunk_start_indices, kill_crop_cache),
            "baron": s2_pool.submit(reconcile_and_verify_baron, merged_rows, video, chunk_start_indices, baron_crop_cache),
            "elder": s2_pool.submit(reconcile_and_verify_elder, merged_rows, video, chunk_start_indices, elder_crop_cache, DigitReader()),
            "obj": s2_pool.submit(reconcile_and_verify_objectives, merged_rows, all_top_left_crops, DigitReader()),
            "focus": s2_pool.submit(reconcile_and_verify_focus, merged_rows, all_focus_crops, DigitReader(), dd_dir, roster_champ_ids),
            "z3": s2_pool.submit(reconcile_and_verify_bottom_center, merged_rows, dd_dir, roster_champ_ids, all_z3_crops),
            "kill_feed": s2_pool.submit(aggregate_kill_feed_events, all_kill_feed_obs, game_end_sec=end_sec),
        }
        s2_results: dict[str, Any] = {}
        s2_pending = {f: name for name, f in s2_futs.items()}
        s2_total = len(s2_pending)
        s2_last_print = 0.0
        while s2_pending:
            done_futs, _ = concurrent.futures.wait(
                s2_pending.keys(), timeout=1.0, return_when=concurrent.futures.FIRST_COMPLETED
            )
            completed_names: list[str] = []
            for df in done_futs:
                name = s2_pending.pop(df)
                s2_results[name] = df.result()
                completed_names.append(name)
            now = time.time()
            if completed_names or (now - s2_last_print >= 1.5):
                done_n = s2_total - len(s2_pending)
                frac = done_n / max(1, s2_total)
                width = 26
                filled = int(round(frac * width))
                bar = "#" * filled + "-" * (width - filled)
                waiting = ",".join(sorted(s2_pending.values()))
                done_tag = f" | done: {','.join(sorted(completed_names))}" if completed_names else ""
                rem_tag = f" | waiting: {waiting}" if waiting else ""
                print(
                    f"  Stage-2 [{bar}] {frac * 100:5.1f}% | {done_n}/{s2_total} passes | "
                    f"elapsed {fmt_hms(now - t_s2)}{done_tag}{rem_tag}",
                    flush=True,
                )
                s2_last_print = now

    gold_qa = s2_results["gold"]
    towers_qa = s2_results["towers"]
    kills_qa = s2_results["kills"]
    baron_qa = s2_results["baron"]
    elder_qa = s2_results["elder"]
    obj_timers_qa = s2_results["obj"]
    focus_qa = s2_results["focus"]
    z3_qa = s2_results["z3"]
    kf_events = s2_results["kill_feed"]
    print(f"  Stage-2 completed in {time.time() - t_s2:.2f}s", flush=True)

    # Stage-2 Zone 4 Minimap Reconciliation (runs AFTER top/kills/z3 so it fuses verified outputs!)
    t_mm2 = time.time()
    print("  Running Stage-2 minimap reconciliation (infrastructure, Viterbi champs, wards, waves)...", flush=True)
    map_qa, wards_list, map_events = reconcile_and_verify_minimap(
        merged_rows, dd_dir, roster_champ_ids, kill_feed_events=kf_events,
        blue_team=blue_team, red_team=red_team,
    )
    print(f"  Stage-2 minimap completed in {time.time() - t_mm2:.2f}s", flush=True)

    # Deduplicate captured verification frames (keep 1 per label) and decode JPEG back to BGR
    seen_lbls: set[str] = set()
    decoded_caps: list[tuple[str, float, np.ndarray, dict[str, Any]]] = []
    for lbl, t_s, jpg_bytes, rdict in sorted(all_caps_raw, key=lambda x: x[1]):
        if lbl in seen_lbls:
            continue
        seen_lbls.add(lbl)
        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is not None:
            decoded_caps.append((lbl, t_s, im, rdict))

    return merged_rows, decoded_caps, gold_qa, towers_qa, kills_qa, baron_qa, elder_qa, obj_timers_qa, focus_qa, z3_qa, kf_events, map_qa, wards_list, map_events


def _run_single_worker_with_progress(
    video: Path,
    start_sec: float,
    end_sec: float,
    fps: float,
    hwaccel: str,
    roster_champ_ids: list[str],
    dd_dir: Path,
    capture_targets: list[tuple[str, str, str, float]],
    total_frames_est: int,
    need_scale: bool = True,
) -> tuple[
    int,
    list[dict[str, Any]],
    list[tuple[str, float, bytes, dict[str, Any]]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[tuple[float, bytes]],
    list[dict[str, Any]],
]:
    """Single-worker path with direct inline progress bar + ETA."""
    cv2.setNumThreads(1)
    dur = max(0.2, end_sec - start_sec)
    frame_bytes = BASE_W * BASE_H * 3
    cmd = ["ffmpeg", "-v", "error"]
    if hwaccel and hwaccel != "none":
        cmd += ["-hwaccel", hwaccel]
    vf = f"fps={fps:.4f},scale={BASE_W}:{BASE_H}" if need_scale else f"fps={fps:.4f}"
    cmd += [
        "-ss", f"{max(0.0, start_sec):.3f}",
        "-t", f"{dur:.3f}",
        "-i", str(video),
        "-vf", vf,
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1",
    ]
    reader = DigitReader()
    top_ex = TopZoneExtractor(reader)
    bl_ex = BottomLeftZoneExtractor(reader, dd_dir, roster_champ_ids)
    bc_ex = BottomCenterZoneExtractor(reader, dd_dir, roster_champ_ids=roster_champ_ids)
    mm_ex = MinimapZoneExtractor(reader, dd_dir, roster_champ_ids)
    kf_ex = KillFeedExtractor(dd_dir, roster_champ_ids)
    res_map = load_champ_resource_types(dd_dir, roster_champ_ids)
    roster_res_types = [res_map.get(cid, "mana") for cid in roster_champ_ids]
    bx0, by0, bx1, by1 = BOT_CENTER_CROP
    gx0, gy0, gx1, gy1 = TOP_GOLD_STRIP

    rows: list[dict[str, Any]] = []
    captured: dict[str, tuple[str, float, bytes, dict[str, Any]]] = {}
    gold_crops: list[tuple[float, bytes]] = []
    tower_crops: list[tuple[float, bytes]] = []
    kill_crops: list[tuple[float, bytes]] = []
    baron_crops: list[tuple[float, bytes]] = []
    baron_seen_t: set[float] = set()
    baron_pre_buf: deque[tuple[float, np.ndarray]] = deque(maxlen=2)
    post_baron_capture = 0
    elder_crops: list[tuple[float, bytes]] = []
    elder_seen_t: set[float] = set()
    elder_pre_buf: deque[tuple[float, np.ndarray]] = deque(maxlen=2)
    post_elder_capture = 0
    top_left_crops: list[tuple[float, bytes]] = []
    last_obj_flag_t = -999.0
    focus_crops: list[tuple[float, bytes]] = []
    prev_focus_champ: str | None = None
    last_focus_anchor_t = -999.0
    last_focus_flag_t = -999.0
    z3_crops: list[tuple[float, bytes]] = []
    last_z3_anchor_t = -999.0
    last_z3_flag_t = -999.0
    z3_early_count = 0
    kill_feed_obs: list[dict[str, Any]] = []
    saw_first_live = False
    last_anchor_t = -999.0
    last_flag_crop_t = -999.0
    last_tw_anchor_t = -999.0
    last_tw_flag_t = -999.0
    prev_obs_tw_strip: tuple[float, bytes] | None = None
    last_kl_anchor_t = -999.0
    last_kl_flag_t = -999.0
    prev_obs_kl_strip: tuple[float, bytes] | None = None
    MAX_GOLD_CROPS = 400
    MAX_TOWER_CROPS = 300
    MAX_KILL_CROPS = 320
    MAX_BARON_CROPS = 320
    MAX_ELDER_CROPS = 320
    MAX_OBJ_CROPS = 180
    MAX_FOCUS_CROPS = 220
    MAX_Z3_CROPS = 120
    t0 = time.time()
    last_print = 0.0

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    idx = 0
    raw_buf = bytearray(frame_bytes)
    raw_mv = memoryview(raw_buf)
    frame = np.frombuffer(raw_buf, dtype=np.uint8).reshape((BASE_H, BASE_W, 3))
    try:
        while True:
            if not _read_frame_into(proc.stdout, raw_mv, frame_bytes):
                break
            t_sec = round(start_sec + idx / fps, 3)
            hud_mode = classify_hud_mode(frame)
            row: dict[str, Any] = {"t_sec": t_sec, "t_hms": fmt_hms(t_sec), "hud_mode": hud_mode}

            if hud_mode in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
                hp, mp, xp, mp_cols = extract_bars_60fps(frame[by0:by1, bx0:bx1], hud_mode, res_types=roster_res_types)
                for i in range(10):
                    row[f"p{i}_hp_pct"] = None if np.isnan(hp[i]) else float(hp[i])
                    row[f"p{i}_mana_pct"] = None if np.isnan(mp[i]) else float(mp[i])
                    row[f"p{i}_xp_pct"] = None if np.isnan(xp[i]) else float(xp[i])
                    row[f"p{i}_res_type"] = roster_res_types[i] if i < len(roster_res_types) else "mana"
                    row[f"p{i}_res_color"] = mp_cols[i]
                row.update(top_ex.extract(frame))
                row.update(bl_ex.extract(frame))
                row.update(bc_ex.extract(frame, hud_mode))
                row.update(mm_ex.extract(frame, t_sec))

                if len(gold_crops) < MAX_GOLD_CROPS and not row.get("gold_occluded", False):
                    need_buf = False
                    if not saw_first_live:
                        saw_first_live = True
                        need_buf = True
                        last_anchor_t = t_sec
                    elif t_sec - last_anchor_t >= 120.0:
                        need_buf = True
                        last_anchor_t = t_sec
                    elif row.get("_gold_needs_recheck") and (t_sec - last_flag_crop_t >= 0.5):
                        need_buf = True
                        last_flag_crop_t = t_sec
                    if need_buf:
                        ok_g, enc_g = cv2.imencode(".png", frame[gy0:gy1, gx0:gx1])
                        if ok_g:
                            gold_crops.append((t_sec, enc_g.tobytes()))

                if not row.get("towers_occluded", False):
                    need_tw_buf = False
                    if prev_obs_tw_strip is None:
                        need_tw_buf = True
                        last_tw_anchor_t = t_sec
                    elif t_sec - last_tw_anchor_t >= 120.0:
                        need_tw_buf = True
                        last_tw_anchor_t = t_sec
                    elif row.get("_towers_changed"):
                        need_tw_buf = True
                        if len(tower_crops) < MAX_TOWER_CROPS:
                            tower_crops.append(prev_obs_tw_strip)
                    elif row.get("_towers_needs_recheck") and (t_sec - last_tw_flag_t >= 0.5):
                        need_tw_buf = True
                        last_tw_flag_t = t_sec
                    tw_png = encode_tower_strip_png(frame) if (need_tw_buf or row.get("_towers_changed") or prev_obs_tw_strip is None) else None
                    if tw_png is not None:
                        prev_obs_tw_strip = (t_sec, tw_png)
                        if need_tw_buf and len(tower_crops) < MAX_TOWER_CROPS:
                            tower_crops.append((t_sec, tw_png))

                # Buffer compact 128x44 kill strips for Stage-2 transition verification
                if not row.get("kills_occluded", False):
                    need_kl_buf = False
                    if prev_obs_kl_strip is None:
                        need_kl_buf = True
                        last_kl_anchor_t = t_sec
                    elif t_sec - last_kl_anchor_t >= 120.0:
                        need_kl_buf = True
                        last_kl_anchor_t = t_sec
                    elif row.get("_kills_changed"):
                        need_kl_buf = True
                        if len(kill_crops) < MAX_KILL_CROPS:
                            kill_crops.append(prev_obs_kl_strip)
                    elif row.get("_kills_needs_recheck") and (t_sec - last_kl_flag_t >= 0.5):
                        need_kl_buf = True
                        last_kl_flag_t = t_sec
                    kl_png = encode_kills_strip_png(frame) if (need_kl_buf or row.get("_kills_changed") or prev_obs_kl_strip is None) else None
                    if kl_png is not None:
                        prev_obs_kl_strip = (t_sec, kl_png)
                        if need_kl_buf and len(kill_crops) < MAX_KILL_CROPS:
                            kill_crops.append((t_sec, kl_png))

                kf_hits = kf_ex.extract(frame, t_sec)
                if kf_hits:
                    kill_feed_obs.extend(kf_hits)

                if not row.get("baron_occluded", False):
                    b_strip = extract_baron_strip_bgr(frame)
                    if row.get("_baron_changed"):
                        for pt, ps in list(baron_pre_buf):
                            if pt not in baron_seen_t and len(baron_crops) < MAX_BARON_CROPS:
                                enc_p = encode_baron_strip_png(ps)
                                if enc_p is not None:
                                    baron_crops.append((pt, enc_p))
                                    baron_seen_t.add(pt)
                        if t_sec not in baron_seen_t and len(baron_crops) < MAX_BARON_CROPS:
                            enc_c = encode_baron_strip_png(b_strip)
                            if enc_c is not None:
                                baron_crops.append((t_sec, enc_c))
                                baron_seen_t.add(t_sec)
                        post_baron_capture = 5
                    elif post_baron_capture > 0:
                        if t_sec not in baron_seen_t and len(baron_crops) < MAX_BARON_CROPS:
                            enc_c = encode_baron_strip_png(b_strip)
                            if enc_c is not None:
                                baron_crops.append((t_sec, enc_c))
                                baron_seen_t.add(t_sec)
                        post_baron_capture -= 1
                    baron_pre_buf.append((t_sec, b_strip))

                if not row.get("elder_occluded", False):
                    e_strip = extract_elder_strip_bgr(frame)
                    if row.get("_elder_changed"):
                        for pt, ps in list(elder_pre_buf):
                            if pt not in elder_seen_t and len(elder_crops) < MAX_ELDER_CROPS:
                                enc_ep = encode_elder_strip_png(ps)
                                if enc_ep is not None:
                                    elder_crops.append((pt, enc_ep))
                                    elder_seen_t.add(pt)
                        if t_sec not in elder_seen_t and len(elder_crops) < MAX_ELDER_CROPS:
                            enc_ec = encode_elder_strip_png(e_strip)
                            if enc_ec is not None:
                                elder_crops.append((t_sec, enc_ec))
                                elder_seen_t.add(t_sec)
                        post_elder_capture = 5
                    elif post_elder_capture > 0:
                        if t_sec not in elder_seen_t and len(elder_crops) < MAX_ELDER_CROPS:
                            enc_ec = encode_elder_strip_png(e_strip)
                            if enc_ec is not None:
                                elder_crops.append((t_sec, enc_ec))
                                elder_seen_t.add(t_sec)
                        post_elder_capture -= 1
                    elder_pre_buf.append((t_sec, e_strip))

                if len(top_left_crops) < MAX_OBJ_CROPS and (
                    row.get("_obj_needs_recheck")
                    or (row.get("_obj_changed") and not row.get("obj_timers_occluded", False))
                ) and (t_sec - last_obj_flag_t >= 0.25):
                    enc_tl = encode_top_left_strip_png(extract_top_left_strip_bgr(frame))
                    if enc_tl is not None:
                        top_left_crops.append((t_sec, enc_tl))
                        last_obj_flag_t = t_sec

                cur_fc = row.get("selected_champ")
                if row.get("focus_visible") and len(focus_crops) < MAX_FOCUS_CROPS:
                    need_fc = False
                    if cur_fc != prev_focus_champ:
                        need_fc = True
                        last_focus_anchor_t = t_sec
                    elif t_sec - last_focus_anchor_t >= 25.0:
                        need_fc = True
                        last_focus_anchor_t = t_sec
                    elif row.get("_focus_needs_stage2") and (t_sec - last_focus_flag_t >= 0.2):
                        need_fc = True
                        last_focus_flag_t = t_sec
                    if need_fc:
                        enc_f = encode_focus_panel_png(extract_focus_panel_bgr(frame))
                        if enc_f:
                            focus_crops.append((t_sec, enc_f))
                prev_focus_champ = cur_fc if row.get("focus_visible") else None

                # Buffer compact 488x260 Zone 3 gear strips (early anchors, 90s periodic, changes, low-conf)
                if hud_mode == HUD_MODE_STANDARD and len(z3_crops) < MAX_Z3_CROPS:
                    need_z3 = False
                    if z3_early_count < 3 and (t_sec - last_z3_anchor_t >= 20.0):
                        need_z3 = True
                        z3_early_count += 1
                        last_z3_anchor_t = t_sec
                    elif t_sec - last_z3_anchor_t >= 90.0:
                        need_z3 = True
                        last_z3_anchor_t = t_sec
                    elif row.get("_z3_gear_changed") and (t_sec - last_z3_flag_t >= 2.0):
                        need_z3 = True
                        last_z3_flag_t = t_sec
                    elif row.get("_z3_needs_stage2") and (t_sec - last_z3_flag_t >= 3.0):
                        need_z3 = True
                        last_z3_flag_t = t_sec
                    if need_z3:
                        enc_z3 = encode_z3_gear_strip_png(extract_z3_gear_strip_bgr(frame))
                        if enc_z3 is not None:
                            z3_crops.append((t_sec, enc_z3))
            else:
                row["minimap_mode"] = detect_minimap_rect(frame)[0]
                prev_focus_champ = None
            rows.append(row)

            for cap_key, cap_label, want_mode, min_t in capture_targets:
                if cap_key not in captured and hud_mode == want_mode and t_sec >= min_t:
                    ok, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if ok:
                        captured[cap_key] = (cap_label, t_sec, enc.tobytes(), dict(row))
            idx += 1
            now = time.time()
            if now - last_print >= 1.5:
                print("  " + render_progress_bar(idx, total_frames_est, now - t0), flush=True)
                last_print = now
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    print("  " + render_progress_bar(idx, max(idx, total_frames_est), time.time() - t0), flush=True)
    return 0, rows, list(captured.values()), gold_crops, tower_crops, kill_crops, baron_crops, elder_crops, top_left_crops, focus_crops, z3_crops, kill_feed_obs


# ---------------------------------------------------------------------------
# Parquet Writer, Verification Contact Sheet & Interactive HTML Viewer
# ---------------------------------------------------------------------------

def save_hud_parquet(hud_rows: list[dict[str, Any]], hud_path: Path) -> pd.DataFrame:
    flat_rows = []
    for r in hud_rows:
        fr = {k: v for k, v in r.items() if not str(k).startswith("_")}
        if isinstance(fr.get("blue_dragons"), list):
            fr["blue_dragons"] = ",".join(fr["blue_dragons"])
        if isinstance(fr.get("red_dragons"), list):
            fr["red_dragons"] = ",".join(fr["red_dragons"])
        flat_rows.append(fr)
    df = pd.DataFrame(flat_rows)
    df.to_parquet(str(hud_path), index=False, compression="zstd")
    return df


def save_ingame_summary_sheet(
    captured: list[tuple[str, float, np.ndarray, dict[str, Any]]],
    roster_names: list[str],
    roster_champs: list[str],
    out_path: Path,
) -> None:
    """Save annotated visual verification contact sheet with extracted telemetry + drawn minimap overlays."""
    panels: list[np.ndarray] = []
    pw = 1360
    for label, t_sec, frame, row in captured:
        vis = frame.copy()
        mm_mode, rect = detect_minimap_rect(vis)
        if mm_mode != "hidden" and row.get("hud_mode") != HUD_MODE_REPLAY:
            x0, y0, x1, y1 = rect
            mw, mh = x1 - x0, y1 - y0
            for tid, (side, _lane, tier, nx, ny) in TOWER_COORDS.items():
                tx, ty = x0 + int(round(nx * mw)), y0 + int(round(ny * mh))
                if row.get(f"tower_{tid}_alive"):
                    col = (255, 190, 50) if side == "blue" else (70, 90, 255)
                    cv2.circle(vis, (tx, ty), 5, col, 1)
                    pl = row.get(f"plate_{tid}")
                    if tier in (1, 2, 3) and pl is not None and pl > 0:
                        cv2.putText(vis, str(pl), (tx + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
            for i in range(10):
                cx_n, cy_n = row.get(f"p{i}_map_x"), row.get(f"p{i}_map_y")
                if cx_n is not None and cy_n is not None and row.get(f"p{i}_map_vis"):
                    cx, cy = x0 + int(round(cx_n * mw)), y0 + int(round(cy_n * mh))
                    col = (255, 210, 0) if i < 5 else (0, 80, 255)
                    cv2.circle(vis, (cx, cy), 13, col, 2)
                    cv2.putText(vis, roster_champs[i][:4], (cx - 14, cy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

        img_scaled = cv2.resize(vis, (pw, int(pw * BASE_H / BASE_W)), interpolation=cv2.INTER_AREA)
        hdr = np.full((115, pw, 3), (20, 24, 32), dtype=np.uint8)
        mode = row.get("hud_mode", "?")
        clk = row.get("game_clock_sec")
        clk_s = f"{int(clk // 60):02d}:{int(clk % 60):02d}" if clk is not None else "--:--"
        hdr_title = (
            f"{label}  @ {fmt_hms(t_sec)}  |  Mode: {mode.upper()}  |  Clock: {clk_s}  |  "
            f"Kills: {row.get('blue_kills')}-{row.get('red_kills')}  |  "
            f"Gold: {row.get('blue_gold_k')}K vs {row.get('red_gold_k')}K (diff {row.get('gold_diff_k')}K)  |  "
            f"Towers: {row.get('blue_towers')}-{row.get('red_towers')}  |  Grubs: {row.get('blue_grubs')}-{row.get('red_grubs')}"
        )
        cv2.putText(hdr, hdr_title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

        obj_line = (
            f"OBJ: Top={row.get('top_obj_type')} (up={row.get('top_obj_up')}, t={row.get('top_obj_timer_sec')}s) | "
            f"Drag={row.get('dragon_next_type')} (up={row.get('dragon_up')}, t={row.get('dragon_timer_sec')}s) | "
            f"Buffs: B={row.get('baron_active_side')} E={row.get('elder_active_side')}({row.get('elder_buff_sec')}s,stk={row.get('elder_buff_stacked')}) | "
            f"Taken B={row.get('blue_dragons')} R={row.get('red_dragons')} | "
            f"Map: {row.get('minimap_mode')} Towers={row.get('map_blue_towers_alive')}/{row.get('map_red_towers_alive')}"
        )
        cv2.putText(hdr, obj_line, (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (150, 225, 255), 1, cv2.LINE_AA)

        sel_line = (
            f"SELECTED: {row.get('selected_champ')} Lv{row.get('selected_level')} "
            f"HP={row.get('selected_hp_cur')}/{row.get('selected_hp_max')} ({row.get('selected_hp_pct')}) "
            f"Res={row.get('selected_res_type')}:{row.get('selected_res_cur')}/{row.get('selected_res_max')} "
            f"XP={row.get('selected_xp_pct')} "
            f"AD={row.get('selected_ad')} AP={row.get('selected_ap')} AR={row.get('selected_armor')} "
            f"MR={row.get('selected_mr')} AS={row.get('selected_as')} MS={row.get('selected_ms')} "
            f"P=(cd={row.get('selected_passive_cd_sec')},st={row.get('selected_passive_stacks')}) "
            f"Ranks=({row.get('selected_q_rank')},{row.get('selected_w_rank')},{row.get('selected_e_rank')},{row.get('selected_r_rank')}) "
            f"Summs=({row.get('selected_summ1_id')}[st={row.get('selected_summ1_stacks')}],{row.get('selected_summ2_id')}[st={row.get('selected_summ2_stacks')}])"
        )
        cv2.putText(hdr, sel_line, (14, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 225, 145), 1, cv2.LINE_AA)

        p_txt = "  |  ".join(
            f"{roster_names[i]}:Lv{row.get(f'p{i}_level')} CS{row.get(f'p{i}_cs')} "
            f"{row.get(f'p{i}_kills')}/{row.get(f'p{i}_deaths')}/{row.get(f'p{i}_assists')} "
            f"HP{int(round((row.get(f'p{i}_hp_pct') or 0)*100))}%"
            for i in range(5)
        )
        cv2.putText(hdr, f"BLUE: {p_txt}", (14, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 220, 255), 1, cv2.LINE_AA)

        panels.append(np.vstack([hdr, img_scaled]))

    if panels:
        cv2.imwrite(str(out_path), np.vstack(panels))


def _img_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def _img_data_uri_resized(path: Path, size: int = 32, alpha_ok: bool = True) -> str:
    if not path.exists():
        return ""
    flag = cv2.IMREAD_UNCHANGED if alpha_ok else cv2.IMREAD_COLOR
    im = cv2.imread(str(path), flag)
    if im is None:
        return ""
    if im.shape[0] != size or im.shape[1] != size:
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", im)
    if not ok:
        return ""
    return f"data:image/png;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def extract_timeline_events(
    df_10: pd.DataFrame,
    blue_team: str,
    red_team: str,
    roster: list[dict[str, Any]] | None = None,
    kill_feed_events: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract clean debounced Kill (with kill-feed fusion), Tower, Drake, Voidgrub, and Baron events."""
    if df_10.empty:
        return [], {}
    live = df_10[df_10["hud_mode"].isin([HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT])].reset_index(drop=True)
    if live.empty:
        return [], {}

    events: list[dict[str, Any]] = []
    kf_stats: dict[str, int] = {}

    def scan_monotonic(col: str, ev_type: str, side: str, max_step: int = 5, max_val: int = 99, max_clk: int | None = None):
        if col not in live.columns:
            return
        cur: int | None = None
        cand: int | None = None
        streak = 0
        for idx, r in live.iterrows():
            v = r[col]
            if pd.isna(v):
                continue
            clk = int(r["game_clock_sec"]) if pd.notna(r.get("game_clock_sec")) else None
            if max_clk is not None and clk is not None and clk > max_clk:
                continue
            iv = int(v)
            if iv < 0 or iv > max_val:
                continue
            if cur is None:
                if iv == 0:
                    cur = 0
                continue
            if iv > cur and (iv - cur) <= max_step:
                if cand == iv:
                    streak += 1
                else:
                    cand = iv
                    streak = 1
                if streak >= 15:
                    r0 = live.iloc[max(0, idx - 14)]
                    t_s = round(float(r0["t_sec"]), 1)
                    clk0 = int(r0["game_clock_sec"]) if pd.notna(r0.get("game_clock_sec")) else clk
                    team = blue_team if side == "blue" else red_team
                    extra = ""
                    if ev_type == "dragon":
                        d_str = str(r.get(f"{side}_dragons", "") or "")
                        elems = [e for e in d_str.split(",") if e]
                        el = elems[-1].capitalize() if elems else "Drake"
                        label = f"{team} {el} Drake (#{iv})"
                        extra = el.lower()
                    elif ev_type == "kill":
                        delta = iv - cur
                        label = f"{team} {'Kill' if delta == 1 else f'+{delta} Kills'} ({iv})"
                    elif ev_type == "tower":
                        label = f"{team} Tower #{iv}"
                    elif ev_type == "grub":
                        label = f"{team} Voidgrub #{iv}"
                    else:
                        label = f"{team} {ev_type} ({iv})"
                    events.append({
                        "t_sec": t_s,
                        "t_hms": fmt_hms(t_s),
                        "game_clock_sec": clk0,
                        "type": ev_type,
                        "side": side,
                        "team": team,
                        "value": iv,
                        "detail": extra,
                        "label": label,
                    })
                    cur = iv
                    cand = None
                    streak = 0
            else:
                cand = None
                streak = 0

    def scan_tower_events(col: str, side: str) -> None:
        if col not in live.columns:
            return
        if "towers_occluded" in live.columns:
            obs = live[~live["towers_occluded"].fillna(False).astype(bool)].reset_index(drop=True)
        else:
            obs = live
        if obs.empty:
            return
        cur: int | None = None
        cand: int | None = None
        streak = 0
        team = blue_team if side == "blue" else red_team
        n_obs = len(obs)
        for idx, r in obs.iterrows():
            v = r[col]
            if pd.isna(v):
                continue
            iv = int(v)
            if iv < 0 or iv > 11:
                continue
            if cur is None:
                cur = iv
                continue
            if iv > cur:
                if cand == iv:
                    streak += 1
                else:
                    cand = iv
                    streak = 1
                is_end_hold = (idx == n_obs - 1 and streak >= 2)
                if streak >= 5 or is_end_hold:
                    r0 = obs.iloc[max(0, idx - streak + 1)]
                    t_s = round(float(r0["t_sec"]), 1)
                    clk0 = int(r0["game_clock_sec"]) if pd.notna(r0.get("game_clock_sec")) else None
                    detail = "during_replay" if (iv - cur) > 1 else ""
                    for v_k in range(cur + 1, iv + 1):
                        events.append({
                            "t_sec": t_s,
                            "t_hms": fmt_hms(t_s),
                            "game_clock_sec": clk0,
                            "type": "tower",
                            "side": side,
                            "team": team,
                            "value": v_k,
                            "detail": detail,
                            "label": f"{team} Tower #{v_k}",
                        })
                    cur = iv
                    cand = None
                    streak = 0
            else:
                cand = None
                streak = 0

    if roster is not None:
        kill_evs, kf_stats = build_kill_events(live, kill_feed_events or [], roster, blue_team, red_team)
        events.extend(kill_evs)
    else:
        scan_monotonic("blue_kills", "kill", "blue", max_step=5, max_val=99)
        scan_monotonic("red_kills", "kill", "red", max_step=5, max_val=99)
    scan_tower_events("blue_towers", "blue")
    scan_tower_events("red_towers", "red")
    scan_monotonic("blue_grubs", "grub", "blue", max_step=2, max_val=3, max_clk=15 * 60)
    scan_monotonic("red_grubs", "grub", "red", max_step=2, max_val=3, max_clk=15 * 60)
    scan_monotonic("blue_dragon_count", "dragon", "blue", max_step=1, max_val=4)
    scan_monotonic("red_dragon_count", "dragon", "red", max_step=1, max_val=4)

    # Baron Powerplay & Elder Dragon Buff events: top-HUD side bubbles with exact duration & gold swing
    events.extend(build_baron_events(df_10, blue_team, red_team))
    events.extend(build_elder_events(df_10, blue_team, red_team))

    events.sort(key=lambda e: e["t_sec"])
    return events, kf_stats


def _parse_ddragon_item_detail(iid: str, info: dict[str, Any]) -> dict[str, Any]:
    """Parse Data Dragon item metadata into safe, structured stats, prices, and description blocks."""
    name = str(info.get("name") or iid)
    sub = str(info.get("plaintext") or "").strip()
    gold = info.get("gold") or {}
    buy = int(gold.get("total") or 0)
    sell = int(gold.get("sell") or 0)
    purch = bool(gold.get("purchasable", True))
    desc_raw = str(info.get("description") or "")

    stats: list[str] = []
    stats_m = re.search(r"<stats>(.*?)</stats>", desc_raw, flags=re.S | re.I)
    if stats_m:
        st_txt = re.sub(r"<br\s*/?>", "\n", stats_m.group(1), flags=re.I)
        st_txt = html.unescape(re.sub(r"<[^>]+>", "", st_txt))
        stats = [re.sub(r"[ \t]+", " ", ln).strip() for ln in st_txt.splitlines()]
        stats = [ln for ln in stats if ln]
        body_raw = desc_raw[stats_m.end():]
    else:
        body_raw = desc_raw

    body = re.sub(r"<br\s*/?>", "\n", body_raw, flags=re.I)
    body = re.sub(r"<li[^>]*>", "\n• ", body, flags=re.I)
    body = re.sub(r"</li>", "", body, flags=re.I)

    def _tag_lines(tag: str, marker: str, txt: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            inner = html.unescape(re.sub(r"<[^>]+>", "", m.group(1)))
            lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in inner.splitlines()]
            tagged = [f"[[{marker}]]{ln}[[/{marker}]]" for ln in lines if ln]
            return "\n" + "\n".join(tagged) + "\n" if tagged else "\n"
        return re.sub(rf"<{tag}[^>]*>(.*?)</{tag}>", _repl, txt, flags=re.S | re.I)

    body = _tag_lines("passive", "P", body)
    body = _tag_lines("active", "A", body)
    body = _tag_lines("rules", "R", body)
    body = html.unescape(re.sub(r"<[^>]+>", "", body))

    blocks: list[list[str]] = []
    for raw_ln in body.splitlines():
        ln = re.sub(r"[ \t]+", " ", raw_ln).strip()
        if not ln:
            continue
        matched_kind: str | None = None
        for marker, kind in (("P", "p"), ("A", "a"), ("R", "r")):
            if ln.startswith(f"[[{marker}]]") and ln.endswith(f"[[/{marker}]]"):
                inner = ln[len(marker) + 4 : -(len(marker) + 5)].strip()
                if inner:
                    blocks.append([kind, inner])
                matched_kind = kind
                break
        if matched_kind is None:
            blocks.append(["t", ln])

    return {
        "n": name,
        "sub": sub,
        "buy": buy,
        "sell": sell,
        "purch": purch,
        "st": stats,
        "bl": blocks,
    }


def generate_ingame_html_viewer(
    meta: dict[str, Any],
    df_10: pd.DataFrame,
    video_path: Path,
    dd_dir: Path,
    out_path: Path,
    viewer_hz: float = 2.0,
) -> None:
    """Generate standalone interactive video + live synchronized 4-zone HUD, Timeline & SVG minimap viewer."""
    roster = meta["roster"]
    icon_map = {p["champion_id"]: _img_data_uri(dd_dir / "icons" / f"{p['champion_id']}.png") for p in roster}
    med_map_uri = _img_data_uri(ROOT_DIR / "scripts" / "profiles" / "worlds_2026_ingame" / "minimap_terrain_median.png")
    events = meta.get("events") or extract_timeline_events(df_10, meta["blue_team"], meta["red_team"], roster=roster)[0]

    # Lean embedding: only used summoner icons, 10 roster R-ability icons, distinct items/trinkets/quest & runes
    from ingame.zone_bottom_left import SUMMONER_SHORT_NAMES
    summ_short_to_file = {v: k for k, v in SUMMONER_SHORT_NAMES.items()}
    summ_icons: dict[str, str] = {}
    used_summs: set[str] = set()
    for i in range(10):
        for si in (1, 2):
            col = f"p{i}_summ{si}_id"
            if col in df_10.columns:
                used_summs.update(str(v) for v in df_10[col].dropna().unique())
    for sname in sorted(used_summs):
        sfile = summ_short_to_file.get(sname)
        if sfile:
            uri = _img_data_uri_resized(dd_dir / "summoners" / f"{sfile}.png", size=32)
            if uri:
                summ_icons[sname] = uri

    ult_icons: dict[str, str] = {}
    cf_path = dd_dir / "championFull.json"
    if cf_path.exists():
        try:
            cf_data = json.loads(cf_path.read_text(encoding="utf-8")).get("data", {})
            for p in roster:
                cid = p["champion_id"]
                sp_list = (cf_data.get(cid) or {}).get("spells") or []
                if len(sp_list) >= 4:
                    fn = (sp_list[3].get("image") or {}).get("full")
                    if fn:
                        uri = _img_data_uri_resized(dd_dir / "spells" / fn, size=36)
                        if uri:
                            ult_icons[cid] = uri
        except Exception:
            pass

    item_icons: dict[str, str] = {}
    item_names: dict[str, str] = {
        "quest_tp": "Unleashed Teleport",
        "quest_mid_boots": "Empowered Recall (Mid Quest)",
    }
    item_details: dict[str, dict[str, Any]] = {
        "quest_tp": {
            "n": "Unleashed Teleport",
            "sub": "Top Lane Role Quest reward",
            "buy": 0,
            "sell": 0,
            "purch": False,
            "st": [],
            "bl": [["p", "Top Lane Role Quest"], ["t", "Grants Unleashed Teleport in the Role Quest bonus slot."]],
        },
        "quest_mid_boots": {
            "n": "Empowered Recall (Mid Quest)",
            "sub": "Mid Lane Role Quest reward",
            "buy": 0,
            "sell": 0,
            "purch": False,
            "st": [],
            "bl": [["p", "Mid Lane Role Quest"], ["t", "Grants Empowered Recall and Tier-3 Boot upgrade access upon completing the Mid Lane Role Quest."]],
        },
    }
    used_items: set[str] = set()
    for i in range(10):
        for col in [f"p{i}_trinket", f"p{i}_quest_item"] + [f"p{i}_item{k}" for k in range(6)]:
            if col in df_10.columns:
                used_items.update(str(v) for v in df_10[col].dropna().unique())
    ij_path = dd_dir / "item.json"
    if ij_path.exists():
        try:
            ij_data = json.loads(ij_path.read_text(encoding="utf-8")).get("data", {})
            for iid in sorted(used_items):
                if iid == "quest_tp":
                    uri = _img_data_uri_resized(dd_dir / "summoners" / "SummonerTeleport.png", size=32)
                    if uri:
                        item_icons["quest_tp"] = uri
                    continue
                if iid == "quest_mid_boots":
                    uri = _img_data_uri_resized(ROOT_DIR / "scripts" / "profiles" / "worlds_2026_ingame" / "quest_mid_boots.png", size=32)
                    if uri:
                        item_icons["quest_mid_boots"] = uri
                    continue
                info = ij_data.get(iid) or {}
                item_names[iid] = str(info.get("name") or iid)
                item_details[iid] = _parse_ddragon_item_detail(iid, info)
                fn = (info.get("image") or {}).get("full") or f"{iid}.png"
                uri = _img_data_uri_resized(dd_dir / "items" / fn, size=32)
                if uri:
                    item_icons[iid] = uri
        except Exception:
            pass

    rune_icons: dict[str, str] = {}
    rune_names: dict[str, str] = {}
    used_runes: set[str] = set()
    for i in range(10):
        for col in (f"p{i}_rune_keystone", f"p{i}_rune_secondary"):
            if col in df_10.columns:
                used_runes.update(str(v) for v in df_10[col].dropna().unique())
    rj_path = dd_dir / "runesReforged.json"
    if rj_path.exists():
        try:
            trees = json.loads(rj_path.read_text(encoding="utf-8"))
            for tree in trees:
                tid = str(tree["id"])
                rune_names[tid] = str(tree.get("name") or tid)
                if tid in used_runes and tree.get("icon"):
                    uri = _img_data_uri_resized(dd_dir / "runes" / tree["icon"], size=32, alpha_ok=True)
                    if uri:
                        rune_icons[tid] = uri
                slots = tree.get("slots") or []
                if slots:
                    for ro in (slots[0].get("runes") or []):
                        rid = str(ro["id"])
                        rune_names[rid] = str(ro.get("name") or rid)
                        if rid in used_runes and ro.get("icon"):
                            uri = _img_data_uri_resized(dd_dir / "runes" / ro["icon"], size=32, alpha_ok=True)
                            if uri:
                                rune_icons[rid] = uri
        except Exception:
            pass

    # Compute Teamfight HUD intervals for timeline bands
    tf_intervals: list[list[float]] = []
    if len(df_10):
        in_tf = False
        tf_s = 0.0
        for _, r in df_10.iterrows():
            is_tf = r["hud_mode"] == HUD_MODE_TEAMFIGHT
            if is_tf and not in_tf:
                tf_s = float(r["t_sec"])
                in_tf = True
            elif not is_tf and in_tf:
                if float(r["t_sec"]) - tf_s >= 2.0:
                    tf_intervals.append([round(tf_s, 1), round(float(r["t_sec"]), 1)])
                in_tf = False
        if in_tf:
            tf_intervals.append([round(tf_s, 1), round(float(df_10.iloc[-1]["t_sec"]), 1)])

    step = max(1, int(round(meta["hud_fps"] / viewer_hz)))
    sub_10 = df_10.iloc[::step]

    # Compact gold-diff curve (~300 points) for the timeline sparkline
    gd_step = max(1, len(df_10) // 320)
    gd_curve = []
    for _, r in df_10.iloc[::gd_step].iterrows():
        gd_val = None if pd.isna(r.get("gold_diff_k")) else round(float(r["gold_diff_k"]), 2)
        if gd_val is not None:
            gd_curve.append([round(float(r["t_sec"]), 1), gd_val])

    # Build compact ward lookup dict indexed by ward_id
    wards_by_id: dict[str, dict[str, Any]] = {}
    for w in (meta.get("wards") or []):
        if isinstance(w, dict) and w.get("ward_id"):
            wards_by_id[str(w["ward_id"])] = {
                "s": w["side"][0],
                "ty": w["ward_type"][0],  # s=stealth, c=control, f=farsight
                "x": round(float(w["map_x"]), 3),
                "y": round(float(w["map_y"]), 3),
                "pt": w.get("placed_clock_sec"),
                "dur": w.get("duration_sec"),
                "fv": bool(w.get("fog_verified", False)),
            }

    samples: list[dict[str, Any]] = []
    for _, r in sub_10.iterrows():
        t_s = float(r["t_sec"])
        obj: dict[str, Any] = {
            "t": round(t_s, 2),
            "m": str(r.get("hud_mode", "unknown")),
            "clk": None if pd.isna(r.get("game_clock_sec")) else int(r["game_clock_sec"]),
            "bk": None if pd.isna(r.get("blue_kills")) else int(r["blue_kills"]),
            "rk": None if pd.isna(r.get("red_kills")) else int(r["red_kills"]),
            "bt": None if pd.isna(r.get("blue_towers")) else int(r["blue_towers"]),
            "rt": None if pd.isna(r.get("red_towers")) else int(r["red_towers"]),
            "bg": None if pd.isna(r.get("blue_gold_k")) else round(float(r["blue_gold_k"]), 1),
            "rg": None if pd.isna(r.get("red_gold_k")) else round(float(r["red_gold_k"]), 1),
            "gd": None if pd.isna(r.get("gold_diff_k")) else round(float(r["gold_diff_k"]), 1),
            "bgr": None if pd.isna(r.get("blue_grubs")) else int(r["blue_grubs"]),
            "rgr": None if pd.isna(r.get("red_grubs")) else int(r["red_grubs"]),
            "bd": str(r.get("blue_dragons", "")) if pd.notna(r.get("blue_dragons")) else "",
            "rd": str(r.get("red_dragons", "")) if pd.notna(r.get("red_dragons")) else "",
            "obj": [
                None if pd.isna(r.get("top_obj_type")) else str(r["top_obj_type"]),
                bool(r["top_obj_up"]) if pd.notna(r.get("top_obj_up")) else False,
                None if pd.isna(r.get("top_obj_timer_sec")) else int(r["top_obj_timer_sec"]),
                None if pd.isna(r.get("dragon_next_type")) else str(r["dragon_next_type"]),
                bool(r["dragon_up"]) if pd.notna(r.get("dragon_up")) else False,
                None if pd.isna(r.get("dragon_timer_sec")) else int(r["dragon_timer_sec"]),
            ],
            "buff": [
                None if pd.isna(r.get("baron_active_side")) else str(r["baron_active_side"]),
                None if pd.isna(r.get("elder_active_side")) else str(r["elder_active_side"]),
                None if pd.isna(r.get("elder_buff_sec")) else int(r["elder_buff_sec"]),
                bool(r["elder_buff_stacked"]) if pd.notna(r.get("elder_buff_stacked")) else False,
            ],
            "sel": {
                "c": None if pd.isna(r.get("selected_champ")) else str(r["selected_champ"]),
                "lv": None if pd.isna(r.get("selected_level")) else int(r["selected_level"]),
                "xp": None if pd.isna(r.get("selected_xp_pct")) else round(float(r["selected_xp_pct"]), 3),
                "hp": [
                    None if pd.isna(r.get("selected_hp_cur")) else int(r["selected_hp_cur"]),
                    None if pd.isna(r.get("selected_hp_max")) else int(r["selected_hp_max"]),
                    None if pd.isna(r.get("selected_hp_pct")) else round(float(r["selected_hp_pct"]), 3),
                ],
                "res": [
                    None if pd.isna(r.get("selected_res_type")) else str(r["selected_res_type"]),
                    None if pd.isna(r.get("selected_res_cur")) else int(r["selected_res_cur"]),
                    None if pd.isna(r.get("selected_res_max")) else int(r["selected_res_max"]),
                    None if pd.isna(r.get("selected_res_pct")) else round(float(r["selected_res_pct"]), 3),
                    None if pd.isna(r.get("selected_res_color")) else str(r["selected_res_color"]),
                ],
                "st": [
                    None if pd.isna(r.get("selected_ad")) else int(r["selected_ad"]),
                    None if pd.isna(r.get("selected_ap")) else int(r["selected_ap"]),
                    None if pd.isna(r.get("selected_armor")) else int(r["selected_armor"]),
                    None if pd.isna(r.get("selected_mr")) else int(r["selected_mr"]),
                    None if pd.isna(r.get("selected_as")) else round(float(r["selected_as"]), 2),
                    None if pd.isna(r.get("selected_ms")) else int(r["selected_ms"]),
                ],
                "pas": [
                    bool(r.get("selected_passive_on_cd", False)),
                    None if pd.isna(r.get("selected_passive_cd_sec")) else round(float(r["selected_passive_cd_sec"]), 1),
                    None if pd.isna(r.get("selected_passive_stacks")) else int(r["selected_passive_stacks"]),
                ],
                "sp": [
                    [None if pd.isna(r.get(f"selected_{k}_rank")) else int(r[f"selected_{k}_rank"]),
                     bool(r.get(f"selected_{k}_on_cd", False)),
                     None if pd.isna(r.get(f"selected_{k}_cd_sec")) else round(float(r[f"selected_{k}_cd_sec"]), 1),
                     None if pd.isna(r.get(f"selected_{k}_stacks")) else int(r[f"selected_{k}_stacks"])]
                    for k in ("q", "w", "e", "r")
                ],
                "sm": [
                    [None if pd.isna(r.get("selected_summ1_id")) else str(r["selected_summ1_id"]),
                     bool(r.get("selected_summ1_on_cd", False)),
                     None if pd.isna(r.get("selected_summ1_cd_sec")) else round(float(r["selected_summ1_cd_sec"]), 1),
                     None if pd.isna(r.get("selected_summ1_stacks")) else int(r["selected_summ1_stacks"])],
                    [None if pd.isna(r.get("selected_summ2_id")) else str(r["selected_summ2_id"]),
                     bool(r.get("selected_summ2_on_cd", False)),
                     None if pd.isna(r.get("selected_summ2_cd_sec")) else round(float(r["selected_summ2_cd_sec"]), 1),
                     None if pd.isna(r.get("selected_summ2_stacks")) else int(r["selected_summ2_stacks"])],
                ],
            },
            "lgd": [None if pd.isna(r.get(f"lane_gd_{k}")) else int(r[f"lane_gd_{k}"]) for k in ("top", "jng", "mid", "bot", "sup")],
        }

        players = []
        for i in range(10):
            players.append({
                "hp": None if pd.isna(r.get(f"p{i}_hp_pct")) else round(float(r[f"p{i}_hp_pct"]), 3),
                "mp": None if pd.isna(r.get(f"p{i}_mana_pct")) else round(float(r[f"p{i}_mana_pct"]), 3),
                "rt": None if pd.isna(r.get(f"p{i}_res_type")) else str(r[f"p{i}_res_type"]),
                "rc": None if pd.isna(r.get(f"p{i}_res_color")) else str(r[f"p{i}_res_color"]),
                "xp": None if pd.isna(r.get(f"p{i}_xp_pct")) else round(float(r[f"p{i}_xp_pct"]), 3),
                "lv": None if pd.isna(r.get(f"p{i}_level")) else int(r[f"p{i}_level"]),
                "u": bool(r.get(f"p{i}_ult_ready", False)),
                "up": None if pd.isna(r.get(f"p{i}_ult_progress")) else round(float(r[f"p{i}_ult_progress"]), 2),
                "s1": None if pd.isna(r.get(f"p{i}_summ1_id")) else str(r[f"p{i}_summ1_id"]),
                "s1r": bool(r.get(f"p{i}_summ1_ready", True)),
                "s1c": None if pd.isna(r.get(f"p{i}_summ1_cd_sec")) else round(float(r[f"p{i}_summ1_cd_sec"]), 1),
                "s2": None if pd.isna(r.get(f"p{i}_summ2_id")) else str(r[f"p{i}_summ2_id"]),
                "s2r": bool(r.get(f"p{i}_summ2_ready", True)),
                "s2c": None if pd.isna(r.get(f"p{i}_summ2_cd_sec")) else round(float(r[f"p{i}_summ2_cd_sec"]), 1),
                "cs": None if pd.isna(r.get(f"p{i}_cs")) else int(r[f"p{i}_cs"]),
                "kda": [
                    None if pd.isna(r.get(f"p{i}_kills")) else int(r[f"p{i}_kills"]),
                    None if pd.isna(r.get(f"p{i}_deaths")) else int(r[f"p{i}_deaths"]),
                    None if pd.isna(r.get(f"p{i}_assists")) else int(r[f"p{i}_assists"]),
                ],
                "vis": None if pd.isna(r.get(f"p{i}_vision")) else int(r[f"p{i}_vision"]),
                "tr": None if pd.isna(r.get(f"p{i}_trinket")) else str(r[f"p{i}_trinket"]),
                "it": [None if pd.isna(r.get(f"p{i}_item{k}")) else str(r[f"p{i}_item{k}"]) for k in range(6)],
                "rk": None if pd.isna(r.get(f"p{i}_rune_keystone")) else str(r[f"p{i}_rune_keystone"]),
                "rs": None if pd.isna(r.get(f"p{i}_rune_secondary")) else str(r[f"p{i}_rune_secondary"]),
                "qd": bool(r["p{}_quest_done".format(i)]) if pd.notna(r.get(f"p{i}_quest_done")) else False,
                "qi": None if pd.isna(r.get(f"p{i}_quest_item")) else str(r[f"p{i}_quest_item"]),
                "x": None if pd.isna(r.get(f"p{i}_map_x")) else round(float(r[f"p{i}_map_x"]), 3),
                "y": None if pd.isna(r.get(f"p{i}_map_y")) else round(float(r[f"p{i}_map_y"]), 3),
                "mv": bool(r.get(f"p{i}_map_vis", False)),
                "st": (str(r[f"p{i}_map_state"])[0] if pd.notna(r.get(f"p{i}_map_state")) else "h"),
                "ne": None if pd.isna(r.get(f"p{i}_nearest_enemy_dist")) else int(round(float(r[f"p{i}_nearest_enemy_dist"]))),
            })
        obj["p"] = players
        obj["mm"] = (str(r["minimap_mode"])[0] if pd.notna(r.get("minimap_mode")) and str(r.get("minimap_mode")) else "s")
        obj["tw"] = {
            tid: [bool(r.get(f"tower_{tid}_alive", False)), None if pd.isna(r.get(f"plate_{tid}")) else int(r[f"plate_{tid}"])]
            for tid in TOWER_COORDS
        }
        obj["inh"] = {
            iid: [bool(r.get(f"inhib_{iid}_alive", True)), None if pd.isna(r.get(f"inhib_{iid}_respawn_sec")) else int(r[f"inhib_{iid}_respawn_sec"])]
            for iid in INHIBITOR_COORDS
        }
        aw_raw = str(r.get("active_ward_ids") or "") if pd.notna(r.get("active_ward_ids")) else ""
        obj["wd"] = [
            [x for x in aw_raw.split(",") if x],
            [
                0 if pd.isna(r.get(f"wards_{s}_{wt}")) else int(r[f"wards_{s}_{wt}"])
                for s in ("blue", "red") for wt in ("stealth", "control", "farsight")
            ],
        ]
        obj["wv"] = {
            l: [
                None if pd.isna(r.get(f"wave_{l}_blue_front")) else round(float(r[f"wave_{l}_blue_front"]), 3),
                None if pd.isna(r.get(f"wave_{l}_red_front")) else round(float(r[f"wave_{l}_red_front"]), 3),
                None if pd.isna(r.get(f"wave_{l}_clash_pos")) else round(float(r[f"wave_{l}_clash_pos"]), 3),
                0 if pd.isna(r.get(f"wave_{l}_blue_size")) else int(r[f"wave_{l}_blue_size"]),
                0 if pd.isna(r.get(f"wave_{l}_red_size")) else int(r[f"wave_{l}_red_size"]),
                str(r.get(f"wave_{l}_state") or "empty") if pd.notna(r.get(f"wave_{l}_state")) else "empty",
            ]
            for l in ("top", "mid", "bot")
        }
        obj["cp"] = {cid: str(r.get(f"camp_{cid}", "cleared")) for cid in JUNGLE_CAMP_COORDS}
        obj["mn"] = {
            f"{l}_{s[0]}": [
                0 if pd.isna(r.get(f"minions_{l}_{s}_count")) else int(r[f"minions_{l}_{s}_count"]),
                None if pd.isna(r.get(f"minions_{l}_{s}_front")) else round(float(r[f"minions_{l}_{s}_front"]), 3),
            ]
            for l in ("top", "mid", "bot") for s in ("blue", "red")
        }
        samples.append(obj)

    local_game_mp4 = out_path.parent / f"{video_path.stem}.g{meta['game']}.mp4"
    if local_game_mp4.exists():
        rel_video = local_game_mp4.name
    else:
        try:
            rel_video = os.path.relpath(video_path, out_path.parent).replace("\\", "/")
        except ValueError:
            rel_video = video_path.name

    # Auto-load sibling draft feed so Pick Phase view, coaches, bans, picks & swaps are embedded
    draft_game: dict[str, Any] | None = None
    champ_names: dict[str, str] = {}
    base_stem = re.sub(r"\.g\d+$", "", video_path.stem)
    game_num = int(meta["game"])
    draft_candidates = [
        out_path.parent / f"{base_stem}.g{game_num}.draft_feed.json",
        out_path.parent / f"{video_path.stem}.draft_feed.json",
        out_path.parent / f"{base_stem}.draft_feed.json",
        video_path.parent / f"{base_stem}.draft_feed.json",
        ROOT_DIR / "outputs" / f"{base_stem}.draft_feed.json",
    ]
    for cand in draft_candidates:
        if not cand.exists():
            continue
        try:
            df_raw = json.loads(cand.read_text(encoding="utf-8"))
            if "game" in df_raw and isinstance(df_raw["game"], dict) and int(df_raw["game"].get("game", game_num)) == game_num:
                draft_game = df_raw["game"]
            elif "games" in df_raw and isinstance(df_raw["games"], list):
                for g_obj in df_raw["games"]:
                    if int(g_obj.get("game", -1)) == game_num:
                        draft_game = g_obj
                        break
            if draft_game is not None:
                break
        except Exception:
            continue

    if draft_game is not None:
        for side_key in ("blue_side", "red_side"):
            side_obj = draft_game.get(side_key) or {}
            for b in side_obj.get("bans") or []:
                cid = b.get("champion_id")
                if cid:
                    champ_names[cid] = b.get("champion_name") or cid
            for p in side_obj.get("players") or []:
                cid = p.get("champion_id")
                if cid:
                    champ_names[cid] = p.get("champion_name") or cid
        for cid in sorted(champ_names):
            if cid not in icon_map or not icon_map[cid]:
                ic_p = dd_dir / "icons" / f"{cid}.png"
                if ic_p.exists():
                    icon_map[cid] = _img_data_uri(ic_p)

    # Determine pick_end_sec & total_vid_end_sec dynamically from draft / meta
    if draft_game is not None and draft_game.get("draft_end_sec") is not None:
        pick_end_sec = float(draft_game["draft_end_sec"])
    else:
        pick_end_sec = max(0.0, float(meta["window_start_sec"]) - 40.0)
    vid_end_sec = max(float(meta["window_end_sec"]), float(meta["window_end_sec"]) + 12.0)

    payload = json.dumps(
        {
            "meta": meta,
            "icons": icon_map,
            "summ_icons": summ_icons,
            "ult_icons": ult_icons,
            "item_icons": item_icons,
            "item_names": item_names,
            "item_details": item_details,
            "rune_icons": rune_icons,
            "rune_names": rune_names,
            "champ_names": champ_names,
            "draft": draft_game,
            "pick_end_sec": pick_end_sec,
            "vid_end_sec": vid_end_sec,
            "map_bg": med_map_uri,
            "map_rects": {
                "w": BASE_W,
                "h": BASE_H,
                "s": list(MINIMAP_STD_RECT),
                "e": list(MINIMAP_ENLARGED_RECT),
            },
            "towers": {k: {"side": v[0], "tier": v[2], "x": v[3], "y": v[4]} for k, v in TOWER_COORDS.items()},
            "inhibitors": {k: {"side": v[0], "lane": v[1], "x": v[2], "y": v[3]} for k, v in INHIBITOR_COORDS.items()},
            "camps": {k: {"x": v[0], "y": v[1]} for k, v in JUNGLE_CAMP_COORDS.items()},
            "lane_polylines": {k: [[round(x, 3), round(y, 3)] for x, y in pts] for k, pts in LANE_POLYLINES.items()},
            "tower_lane_progress": TOWER_LANE_PROGRESS,
            "wards": wards_by_id,
            "events": events,
            "tf_intervals": tf_intervals,
            "gd_curve": gd_curve,
            "samples": samples,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    title = html.escape(f"In-Game HUD Telemetry POC — Game {meta['game']} ({meta['blue_team']} vs {meta['red_team']})")
    doc = (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8" />\n<title>__TITLE__</title>\n<style>\n  :root { --bg:#0a0d13; --p1:#121722; --p2:#192131; --bd:#273247; --tx:#edf2f8; --mu:#8ea0ba; --bl:#3b82f6; --rd:#ef4444; --gd:#f5c451; --gr:#22c55e; --pr:#a855f7; }\n  * { box-sizing:border-box; }\n  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--tx); }\n  body.tl-pinned-pad { padding-bottom:320px; }\n  header { display:flex; align-items:center; justify-content:space-between; padding:10px 16px; background:var(--p1); border-bottom:1px solid var(--bd); font-size:13px; }\n  .brand { font-weight:800; color:var(--gd); letter-spacing:.04em; }\n  .badge { padding:3px 8px; border-radius:4px; background:var(--p2); border:1px solid var(--bd); font-size:11px; color:var(--mu); }\n  .stage-grid { display:grid; grid-template-columns:minmax(0,1.15fr) minmax(560px,0.95fr); gap:12px; padding:12px 12px 0; align-items:stretch; }\n  .stage-grid.map-xl { grid-template-columns:minmax(0,0.82fr) minmax(700px,1.28fr); }\n  .stage-grid.map-compare { grid-template-columns:minmax(0,1fr) minmax(0,1.16fr); }\n  .stage-grid.map-compare.map-xl { grid-template-columns:minmax(0,1fr) minmax(0,1.14fr); }\n  .deck-grid { display:grid; grid-template-columns:minmax(0,1.65fr) minmax(320px,390px); gap:12px; padding:12px; align-items:start; }\n  @media (max-width:1280px) { .stage-grid, .stage-grid.map-xl, .stage-grid.map-compare, .stage-grid.map-compare.map-xl { grid-template-columns:1fr; } }\n  @media (max-width:1200px) { .deck-grid { grid-template-columns:1fr; } }\n  .card { background:var(--p1); border:1px solid var(--bd); border-radius:10px; overflow:hidden; margin-bottom:12px; }\n  .top-score-card { margin:12px 12px 0; }\n  .vid-card { margin-bottom:0; display:flex; flex-direction:column; justify-content:space-between; }\n  .vid-hdr { display:none; align-items:center; justify-content:space-between; gap:8px; padding:8px 12px; background:var(--p2); border-bottom:1px solid var(--bd); flex-wrap:wrap; }\n  .vid-card.is-map-zoom .vid-hdr { display:flex; }\n  .vid-wrap { position:relative; background:#000; flex:1; display:flex; align-items:center; justify-content:center; }\n  .vid-wrap.map-zoom { position:relative; width:calc(100% - 24px); max-width:560px; aspect-ratio:1/1; margin:10px auto; border:1px solid var(--bd); border-radius:8px; overflow:hidden; flex:0 0 auto; cursor:pointer; background:#000; }\n  .vid-wrap.map-zoom video { position:absolute; top:0; left:0; max-height:none; max-width:none; object-fit:fill; display:block; }\n  .vid-wrap.map-zoom .phase-overlay { display:none; }\n  .zoom-ctrl { display:none; align-items:center; justify-content:space-between; gap:6px; padding:6px 12px; background:#0d121c; border-top:1px solid var(--bd); flex-wrap:wrap; }\n  .vid-card.is-map-zoom .zoom-ctrl { display:flex; }\n  .zstep-grp { display:flex; align-items:center; gap:3px; flex-wrap:wrap; }\n  .mm-xhair { position:absolute; inset:0; pointer-events:none; display:none; z-index:8; }\n  .mm-xhair.show { display:block; }\n  .mm-xhair .xh-h { position:absolute; left:0; right:0; height:1px; background:rgba(245,196,81,.85); box-shadow:0 0 2px #000; }\n  .mm-xhair .xh-v { position:absolute; top:0; bottom:0; width:1px; background:rgba(245,196,81,.85); box-shadow:0 0 2px #000; }\n  .mm-xhair .xh-dot { position:absolute; width:8px; height:8px; border-radius:50%; border:1.5px solid #f5c451; transform:translate(-50%,-50%); box-shadow:0 0 4px #000; }\n  .mm-xhair .xh-lbl { position:absolute; padding:1px 5px; border-radius:3px; background:rgba(10,13,19,.88); border:1px solid rgba(245,196,81,.65); color:#fde047; font-size:9px; font-weight:800; font-variant-numeric:tabular-nums; white-space:nowrap; transform:translate(8px,-18px); }\n  .draft-card-stage { margin-bottom:0; }\n  .map-card { margin-bottom:0; display:flex; flex-direction:column; }\n  .deck-card { margin-bottom:0; }\n  .sel-card-hdr { display:flex; align-items:center; justify-content:space-between; padding:8px 12px; background:var(--p2); border-bottom:1px solid var(--bd); font-size:10.5px; font-weight:800; letter-spacing:.05em; color:var(--gd); }\n  .hidden { display:none !important; }\n  video { width:100%; display:block; background:#000; max-height:62vh; }\n  .phase-overlay { position:absolute; top:10px; right:10px; padding:4px 10px; border-radius:999px; font-size:11px; font-weight:700; letter-spacing:.04em; background:rgba(10,13,19,.82); border:1px solid var(--bd); color:var(--tx); pointer-events:none; backdrop-filter:blur(4px); }\n  .phase-overlay.pick { border-color:var(--bl); color:#93c5fd; }\n  .phase-overlay.sep { border-color:var(--gd); background:rgba(245,196,81,.22); color:var(--gd); }\n  .phase-overlay.game { border-color:var(--gr); color:#86efac; }\n  .phase-bar { position:relative; height:10px; background:#0c1018; border-top:1px solid var(--bd); cursor:pointer; overflow:hidden; }\n  .phase-bar .seg { position:absolute; top:0; bottom:0; }\n  .phase-bar .seg.pick { background:rgba(59,130,246,.32); }\n  .phase-bar .seg.sep { background:rgba(245,196,81,.85); border-left:2px solid #fff; border-right:2px solid #fff; }\n  .phase-bar .seg.game { background:rgba(34,197,94,.22); }\n  .phase-bar .head { position:absolute; top:0; bottom:0; width:2px; background:#f5c451; pointer-events:none; }\n  .bar-row { display:flex; justify-content:space-between; align-items:center; padding:8px 12px; border-top:1px solid var(--bd); font-size:12px; color:var(--mu); gap:8px; flex-wrap:wrap; }\n  .spd-row { display:flex; align-items:center; gap:4px; }\n  .sbtn { background:var(--p2); color:var(--mu); border:1px solid var(--bd); padding:2px 7px; border-radius:4px; cursor:pointer; font-size:11px; font-weight:600; font-variant-numeric:tabular-nums; }\n  .sbtn:hover { border-color:var(--gd); color:var(--tx); }\n  .sbtn.active { color:#0a0d13; background:var(--gd); border-color:var(--gd); }\n  .top-hud { display:grid; grid-template-columns:1fr auto 1fr; gap:10px; align-items:center; padding:8px 16px; border-bottom:1px solid var(--bd); }\n  .t-side { display:flex; flex-direction:column; gap:4px; }\n  .t-side.r { align-items:flex-end; text-align:right; }\n  .t-tag { font-size:20px; font-weight:800; }\n  .t-stats { font-size:12px; color:var(--mu); }\n  .t-mid { text-align:center; }\n  .score { font-size:24px; font-weight:800; font-variant-numeric:tabular-nums; }\n  .clk { font-size:13px; color:var(--gd); font-weight:700; font-variant-numeric:tabular-nums; }\n  .obj-strip { display:flex; justify-content:space-between; align-items:center; padding:7px 14px; background:var(--p2); font-size:11px; color:var(--mu); border-bottom:1px solid var(--bd); flex-wrap:wrap; gap:6px; }\n  .obj-pills { display:flex; align-items:center; gap:6px; flex-wrap:wrap; }\n  .obj-pill { display:inline-flex; align-items:center; gap:5px; padding:2px 8px; border-radius:999px; background:#0f1520; border:1px solid #334155; font-size:10.5px; color:#cbd5e1; font-variant-numeric:tabular-nums; }\n  .obj-pill b { color:#fff; }\n  .obj-pill.baron { border-color:#a855f7; background:rgba(168,85,247,.12); color:#e9d5ff; }\n  .obj-pill.elder { border-color:#22d3ee; background:rgba(34,211,238,.12); color:#cffafe; }\n  .obj-pill.ocean { border-color:#14b8a6; color:#99f6e4; }\n  .obj-pill.chemtech { border-color:#84cc16; color:#d9f99d; }\n  .obj-pill.hextech { border-color:#38bdf8; color:#bae6fd; }\n  .obj-pill.cloud { border-color:#cbd5e1; color:#e2e8f0; }\n  .obj-pill.mountain { border-color:#d97706; color:#fde68a; }\n  .obj-pill.infernal { border-color:#ef4444; color:#fecaca; }\n  .obj-pill.up b { color:#86efac; }\n  .obj-pill.active-baron { background:rgba(168,85,247,.26); border-width:1.5px; color:#f3e8ff; font-weight:800; box-shadow:0 0 8px rgba(168,85,247,.45); }\n  .obj-pill.active-elder { background:rgba(6,182,212,.26); border-width:1.5px; color:#ecfeff; font-weight:800; box-shadow:0 0 8px rgba(34,211,238,.45); }\n  .obj-pill.blue { border-color:#3b82f6; }\n  .obj-pill.red { border-color:#ef4444; }\n  .obj-dot { width:7px; height:7px; border-radius:50%; display:inline-block; flex-shrink:0; }\n  .roster { padding:8px 10px; display:flex; flex-direction:column; gap:7px; }\n  .lane-row { display:grid; grid-template-columns:1fr 62px 1fr; gap:5px; align-items:stretch; }\n  .pbox { display:flex; flex-direction:column; gap:5px; padding:6px 8px; background:#141b28; border-radius:6px; border:1px solid #253147; cursor:pointer; transition:border-color .12s ease, background .12s ease; min-width:0; }\n  .pbox:hover { background:#182133; }\n  .pbox.b { border-left:3px solid var(--bl); }\n  .pbox.r { border-right:3px solid var(--rd); }\n  .pbox.focus { outline:1.5px solid var(--gd); border-color:var(--gd); }\n  .p-top { display:flex; align-items:center; gap:6px; min-width:0; }\n  .pbox.r .p-top { flex-direction:row-reverse; }\n  .p-summs { display:flex; flex-direction:column; gap:2px; flex-shrink:0; }\n  .p-summ { position:relative; width:19px; height:19px; border-radius:3px; overflow:hidden; background:#0b0f17; border:1px solid #334155; display:flex; align-items:center; justify-content:center; font-size:8px; color:#94a3b8; }\n  .p-summ img { width:100%; height:100%; object-fit:cover; display:block; }\n  .p-summ.cd img { filter:grayscale(1) brightness(.38); }\n  .p-summ .scd { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-size:8.5px; font-weight:900; color:#fff; text-shadow:0 1px 2px #000, 0 0 3px #000; font-variant-numeric:tabular-nums; }\n  .p-port-wrap { position:relative; width:40px; height:40px; flex-shrink:0; }\n  .p-port-wrap img { width:40px; height:40px; border-radius:5px; border:1px solid #334155; display:block; object-fit:cover; }\n  .p-lv { position:absolute; bottom:-2px; right:-2px; min-width:16px; height:15px; padding:0 3px; border-radius:4px; background:#0a0d13; border:1px solid #64748b; color:#f8fafc; font-size:9px; font-weight:800; line-height:13px; text-align:center; font-variant-numeric:tabular-nums; }\n  .pbox.r .p-lv { right:auto; left:-2px; }\n  .p-ult { position:relative; width:26px; height:26px; border-radius:50%; overflow:hidden; flex-shrink:0; background:#0b0f17; border:1.5px solid #475569; }\n  .p-ult img { width:100%; height:100%; object-fit:cover; display:block; }\n  .p-ult.up { border-color:#f5c451; box-shadow:0 0 7px rgba(245,196,81,.55); }\n  .p-ult.cd { border-color:#334155; }\n  .p-ult.cd img { filter:grayscale(1) brightness(.32); opacity:.72; }\n  .p-name { font-size:11.5px; font-weight:800; color:#f1f5f9; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; flex:1; min-width:0; letter-spacing:.01em; }\n  .pbox.r .p-name { text-align:right; }\n  .p-stats { display:flex; flex-direction:column; align-items:flex-end; justify-content:center; flex-shrink:0; line-height:1.15; font-variant-numeric:tabular-nums; }\n  .pbox.r .p-stats { align-items:flex-start; }\n  .p-cs { font-size:12px; font-weight:800; color:#e2a857; }\n  .p-kda { font-size:10.5px; font-weight:700; color:#e2e8f0; }\n  .p-bars { display:flex; flex-direction:column; gap:3px; }\n  .btrack { position:relative; background:#0b0f17; border-radius:3px; overflow:hidden; border:1px solid rgba(51,65,85,.55); display:flex; }\n  .pbox.r .btrack { justify-content:flex-end; }\n  .btrack.xp { height:6px; }\n  .btrack.hp { height:11px; }\n  .btrack.mp { height:11px; }\n  .btrack.mp-empty { background:#0c111b; border-style:dashed; border-color:rgba(71,85,105,.65); }\n  .bfill { height:100%; transition:width .08s linear; }\n  .bfill.xp { background:linear-gradient(90deg,#7e22ce,#a855f7); }\n  .bfill.hp { background:linear-gradient(90deg,#16a34a,#22c55e); }\n  .bfill.mana { background:linear-gradient(90deg,#0284c7,#38bdf8); }\n  .bfill.energy { background:linear-gradient(90deg,#ca8a04,#facc15); }\n  .bfill.rage-white { background:linear-gradient(90deg,#cbd5e1,#f8fafc); }\n  .bfill.rage-yellow { background:linear-gradient(90deg,#d97706,#facc15); }\n  .bfill.rage-red { background:linear-gradient(90deg,#dc2626,#f97316); }\n  .bfill.flow { background:linear-gradient(90deg,#94a3b8,#e2e8f0); }\n  .p-gear { display:flex; align-items:center; justify-content:space-between; gap:5px; padding-top:3px; border-top:1px solid rgba(39,50,71,.75); min-width:0; }\n  .pbox.r .p-gear { flex-direction:row-reverse; }\n  .p-gear-grp { display:flex; align-items:center; gap:3px; min-width:0; }\n  .pbox.r .p-gear-grp { flex-direction:row-reverse; }\n  .p-vis { font-size:9.5px; font-weight:700; color:#94a3b8; font-variant-numeric:tabular-nums; min-width:22px; }\n  .pbox.r .p-vis { text-align:right; }\n  .p-sock { width:19px; height:19px; border-radius:3px; background:#0b0f17; border:1px solid #2c384e; overflow:hidden; flex-shrink:0; display:flex; align-items:center; justify-content:center; }\n  .p-sock img { width:100%; height:100%; object-fit:cover; display:block; }\n  .p-sock.tr { border-color:#475569; }\n  .p-sock.quest { border:1.5px solid #f5c451; box-shadow:0 0 4px rgba(245,196,81,.35); }\n  .p-runes { display:flex; align-items:center; gap:2px; flex-shrink:0; }\n  .p-rune { width:17px; height:17px; border-radius:50%; background:#0b0f17; border:1px solid #334155; display:flex; align-items:center; justify-content:center; overflow:hidden; }\n  .p-rune.sec { width:15px; height:15px; opacity:.9; }\n  .p-rune img { width:100%; height:100%; object-fit:contain; display:block; }\n  .p-dist { font-size:8.5px; color:#64748b; font-variant-numeric:tabular-nums; white-space:nowrap; margin-left:2px; }\n  .lgd-box { display:flex; align-items:center; justify-content:center; gap:3px; font-size:11px; font-weight:800; font-variant-numeric:tabular-nums; background:#0f1520; border:1px solid #222c3f; border-radius:5px; padding:2px 3px; position:relative; }\n  .lgd-box.blue { border-left:3px solid var(--bl); color:#60a5fa; }\n  .lgd-box.red { border-right:3px solid var(--rd); color:#f87171; }\n  .lgd-box.even { color:#64748b; }\n  .lgd-tri { width:0; height:0; flex-shrink:0; }\n  .lgd-tri.blue { border-top:4px solid transparent; border-bottom:4px solid transparent; border-right:5px solid var(--bl); }\n  .lgd-tri.red { border-top:4px solid transparent; border-bottom:4px solid transparent; border-left:5px solid var(--rd); }\n  .sel-bar-fill.rage-white { background:linear-gradient(90deg,#cbd5e1,#f8fafc); }\n  .sel-bar-fill.rage-yellow { background:linear-gradient(90deg,#d97706,#facc15); }\n  .sel-bar-fill.rage-red { background:linear-gradient(90deg,#dc2626,#f97316); }\n  .sel-bar-fill.flow { background:linear-gradient(90deg,#94a3b8,#e2e8f0); }\n  .sel-bar-fill.none { background:#1e293b; }\n  .map-hdr { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:8px 12px; background:var(--p2); border-bottom:1px solid var(--bd); flex-wrap:wrap; }\n  .map-title-grp { display:flex; align-items:center; gap:8px; min-width:0; }\n  .map-title { font-size:11px; font-weight:800; letter-spacing:.05em; color:var(--gd); white-space:nowrap; }\n  .map-focus-pill { font-size:10px; font-weight:700; color:#e2e8f0; background:#0f1520; border:1px solid #334155; border-radius:999px; padding:2px 8px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:190px; }\n  .map-ctrls { display:flex; align-items:center; gap:4px; flex-wrap:wrap; }\n  .mbtn { background:#0f1520; color:var(--mu); border:1px solid #2a364d; padding:2px 7px; border-radius:4px; cursor:pointer; font-size:10px; font-weight:700; transition:border-color .12s ease, color .12s ease, background .12s ease; }\n  .mbtn:hover { border-color:var(--gd); color:var(--tx); }\n  .mbtn.active { color:#0a0d13; background:var(--gd); border-color:var(--gd); }\n  .map-sz-grp { display:flex; align-items:center; gap:2px; margin-left:4px; padding-left:6px; border-left:1px solid var(--bd); }\n  .map-panel { display:grid; grid-template-columns:minmax(0,1fr) 114px; gap:10px; align-items:stretch; padding:10px 12px; flex:1; }\n  @media (max-width:640px) { .map-panel { grid-template-columns:1fr; } .wave-cols { width:100% !important; } }\n  .wave-cols { width:114px; flex-shrink:0; background:#0d121c; border:1px solid var(--bd); border-radius:8px; padding:8px 6px; display:flex; flex-direction:column; gap:6px; }\n  .wc-title { font-size:9.5px; font-weight:800; letter-spacing:.05em; color:var(--gd); text-align:center; }\n  .wc-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; flex:1; min-height:0; }\n  .wc-col { display:flex; flex-direction:column; align-items:center; gap:4px; height:100%; min-height:0; }\n  .wc-lbl { font-size:8.5px; font-weight:800; color:var(--mu); }\n  .wc-track { position:relative; width:18px; flex:1; min-height:240px; border-radius:4px; background:linear-gradient(to top, rgba(59,130,246,.18), rgba(15,23,42,.92) 50%, rgba(239,68,68,.18)); border:1px solid #2a364d; overflow:visible; }\n  .map-foot { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:7px 12px; background:#0d121c; border-top:1px solid var(--bd); font-size:10px; color:var(--mu); flex-wrap:wrap; }\n  .map-leg { display:flex; align-items:center; gap:9px; flex-wrap:wrap; font-size:9.5px; color:#94a3b8; }\n  .map-leg-it { display:inline-flex; align-items:center; gap:3px; white-space:nowrap; }\n  .map-leg-sw { display:inline-block; width:8px; height:8px; flex-shrink:0; }\n  .map-leg-sw.st { width:0; height:0; border-left:4px solid transparent; border-right:4px solid transparent; border-bottom:7px solid #38bdf8; }\n  .map-leg-sw.ct { width:7px; height:7px; background:#38bdf8; border:1px solid #fff; transform:rotate(45deg); margin:0 1px; }\n  .map-leg-sw.fs { border-radius:50%; background:#38bdf8; border:1px solid #fff; }\n  .map-leg-sw.oc { border-radius:50%; border:1.5px dashed #94a3b8; background:transparent; }\n  .map-leg-sw.cl { border-radius:50%; background:#f5c451; border:1px solid #0a0d13; }\n  .wc-mid { position:absolute; left:0; right:0; top:50%; height:1px; background:#334155; }\n  .wc-tick { position:absolute; left:-2px; right:-2px; height:1.5px; pointer-events:none; }\n  .wc-tick.b { background:rgba(96,165,250,.55); }\n  .wc-tick.r { background:rgba(248,113,113,.55); }\n  .wc-tick.in { height:2px; background:rgba(226,232,240,.65); }\n  .wc-dot { position:absolute; left:50%; width:10px; height:6px; border-radius:2px; transform:translate(-50%, 50%); border:1px solid #0a0d13; }\n  .wc-dot.b { background:#38bdf8; }\n  .wc-dot.r { background:#f87171; }\n  .wc-clash { position:absolute; left:50%; width:9px; height:9px; border-radius:50%; background:#f5c451; border:1.5px solid #0a0d13; transform:translate(-50%, 50%); box-shadow:0 0 6px rgba(245,196,81,.8); }\n  .wc-st { font-size:7.5px; font-weight:700; color:#94a3b8; text-align:center; line-height:1; height:10px; }\n  .wc-st.b { color:#60a5fa; }\n  .wc-st.r { color:#f87171; }\n  .wc-st.e { color:#f5c451; }\n  .wc-wards { border-top:1px solid #253147; padding-top:4px; font-size:8.5px; color:var(--mu); display:flex; flex-direction:column; gap:2px; font-variant-numeric:tabular-nums; }\n  .wc-wrow { display:flex; justify-content:space-between; }\n  .sel-box { background:var(--p1); border:none; border-radius:0; padding:10px 12px; font-size:12px; }\n  .sel-head { display:flex; align-items:center; gap:9px; }\n  .sel-head img { width:40px; height:40px; border-radius:6px; border:1px solid var(--bd); object-fit:cover; }\n  .sel-lv { display:inline-block; padding:1px 6px; border-radius:999px; background:rgba(245,196,81,.18); border:1px solid var(--gd); color:var(--gd); font-size:10px; font-weight:800; margin-left:6px; font-variant-numeric:tabular-nums; }\n  .sel-bars { display:flex; flex-direction:column; gap:4px; margin-top:7px; }\n  .sel-bar { position:relative; height:14px; background:#0b0f17; border-radius:4px; overflow:hidden; border:1px solid rgba(51,65,85,.7); }\n  .sel-bar.xp { height:8px; }\n  .sel-bar-fill { height:100%; transition:width .08s linear; }\n  .sel-bar-fill.hp { background:linear-gradient(90deg,#16a34a,#22c55e); }\n  .sel-bar-fill.mana { background:linear-gradient(90deg,#0284c7,#38bdf8); }\n  .sel-bar-fill.energy { background:linear-gradient(90deg,#ca8a04,#facc15); }\n  .sel-bar-fill.xp { background:linear-gradient(90deg,#7e22ce,#a855f7); }\n  .sel-bar-txt { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-size:9.5px; font-weight:800; color:#fff; text-shadow:0 1px 2px #000, 0 0 3px #000; font-variant-numeric:tabular-nums; }\n  .sel-bar-other { font-size:10px; color:var(--mu); padding:2px 6px; border-radius:4px; background:#0b0f17; border:1px dashed #334155; text-align:center; }\n  .sel-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:4px 8px; margin-top:7px; font-size:10.5px; color:var(--mu); background:#0f1520; padding:6px 8px; border-radius:6px; border:1px solid rgba(51,65,85,.6); font-variant-numeric:tabular-nums; }\n  .sel-grid b { color:var(--tx); }\n  .sel-tiles { display:grid; grid-template-columns:repeat(5,1fr); gap:4px; margin-top:7px; }\n  .sel-summs { display:grid; grid-template-columns:repeat(2,1fr); gap:4px; margin-top:4px; }\n  .sel-tile { position:relative; background:#0c1018; border:1px solid #334155; border-radius:5px; padding:4px 3px 3px; text-align:center; font-size:9.5px; font-variant-numeric:tabular-nums; }\n  .sel-tile.cd { background:#111622; border-color:#475569; opacity:.78; }\n  .sel-tile.unl { background:#0b0e14; border-style:dashed; border-color:#334155; opacity:.55; }\n  .sel-tile .k { font-weight:800; color:var(--gd); font-size:9px; }\n  .sel-tile .st { display:block; font-size:9px; font-weight:700; margin-top:1px; color:#86efac; }\n  .sel-tile.cd .st { color:#fca5a5; }\n  .sel-tile.unl .st { color:#64748b; }\n  .sel-tile .rk { display:block; font-size:8.5px; color:#94a3b8; }\n  .sel-tile .stk { position:absolute; top:-5px; right:-4px; padding:0 3px; min-width:14px; height:13px; border-radius:999px; background:#f5c451; color:#0a0d13; font-size:8px; font-weight:900; line-height:13px; box-shadow:0 1px 3px #000; }\n  .map-wrap { position:relative; width:100%; aspect-ratio:1/1; max-width:560px; margin:0 auto; align-self:center; border:1px solid var(--bd); border-radius:8px; overflow:hidden; background:#000; }\n  .stage-grid.map-xl .map-wrap, .stage-grid.map-xl .vid-wrap.map-zoom { max-width:740px; }\n  .map-wrap svg { position:absolute; inset:0; width:100%; height:100%; }\n  .btn { background:var(--p2); color:var(--tx); border:1px solid var(--bd); padding:5px 10px; border-radius:6px; cursor:pointer; font-size:12px; }\n  .btn:hover { border-color:var(--gd); }\n  .draft-head { display:grid; grid-template-columns:1fr auto 1fr; gap:10px; align-items:center; padding:12px 14px; border-bottom:1px solid var(--bd); }\n  .d-side { display:flex; flex-direction:column; gap:2px; }\n  .d-side.r { align-items:flex-end; text-align:right; }\n  .d-coach { font-size:11px; color:var(--mu); }\n  .d-order { font-size:10px; font-weight:700; letter-spacing:.04em; color:var(--gd); }\n  .bans-row { display:grid; grid-template-columns:1fr auto 1fr; gap:8px; align-items:center; padding:10px 14px; background:var(--p2); border-bottom:1px solid var(--bd); }\n  .ban-strip { display:flex; gap:5px; }\n  .ban-strip.r { justify-content:flex-end; }\n  .ban-slot { width:34px; height:34px; border-radius:5px; border:1px solid var(--bd); background:#0c1018; overflow:hidden; position:relative; display:flex; align-items:center; justify-content:center; font-size:9px; color:#475569; }\n  .ban-slot img { width:100%; height:100%; object-fit:cover; filter:grayscale(.75) brightness(.7); }\n  .ban-slot.locked { border-color:var(--rd); }\n  .ban-slot.locked::after { content:\'\'; position:absolute; inset:0; background:linear-gradient(135deg, transparent 46%, rgba(239,68,68,.9) 48%, rgba(239,68,68,.9) 52%, transparent 54%); pointer-events:none; }\n  .d-picks { padding:10px 12px; display:flex; flex-direction:column; gap:6px; }\n  .d-row { display:grid; grid-template-columns:1fr 56px 1fr; gap:6px; align-items:center; }\n  .d-pbox { display:grid; grid-template-columns:38px 1fr; gap:8px; align-items:center; padding:6px 8px; background:var(--p2); border-radius:6px; border:1px solid var(--bd); min-height:52px; }\n  .d-pbox.b { border-left:3px solid var(--bl); }\n  .d-pbox.r { border-right:3px solid var(--rd); grid-template-columns:1fr 38px; text-align:right; }\n  .d-pbox.r .d-ico { order:2; }\n  .d-ico { width:38px; height:38px; border-radius:5px; border:1px solid var(--bd); background:#0c1018; overflow:hidden; display:flex; align-items:center; justify-content:center; font-size:10px; color:#475569; }\n  .d-ico img { width:100%; height:100%; object-fit:cover; }\n  .d-name { font-size:12px; font-weight:700; }\n  .d-sub { font-size:11px; color:var(--mu); margin-top:1px; }\n  .d-role { text-align:center; font-size:10px; font-weight:700; letter-spacing:.04em; color:var(--mu); text-transform:uppercase; }\n  .d-note { padding:8px 14px 12px; font-size:11px; color:var(--mu); border-top:1px solid var(--bd); display:flex; justify-content:space-between; align-items:center; }\n  .tl-card { margin:0 12px 12px; }\n  .tl-card.pinned { position:fixed; left:0; right:0; bottom:0; margin:0; z-index:900; border-radius:10px 10px 0 0; border-left:none; border-right:none; border-bottom:none; box-shadow:0 -10px 32px rgba(0,0,0,.65); background:rgba(18,23,34,.97); backdrop-filter:blur(8px); }\n  .tl-card.pinned .tl-canvas { height:172px; }\n  .tl-card.pinned .ev-feed { max-height:76px; }\n  .tl-card.is-hidden { display:none !important; }\n  .tl-show-tab { position:fixed; left:50%; bottom:0; transform:translateX(-50%); z-index:910; background:rgba(18,23,34,.96); color:var(--gd); border:1px solid var(--bd); border-bottom:none; border-radius:10px 10px 0 0; padding:6px 16px; font-size:11.5px; font-weight:700; letter-spacing:.04em; cursor:pointer; box-shadow:0 -4px 18px rgba(0,0,0,.5); backdrop-filter:blur(6px); display:none; }\n  .tl-show-tab:hover { border-color:var(--gd); background:#1d2536; }\n  .tl-show-tab.show { display:block; }\n  .tl-head { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:9px 14px; border-bottom:1px solid var(--bd); flex-wrap:wrap; }\n  .tl-filters { display:flex; gap:5px; flex-wrap:wrap; }\n  .fbtn { background:var(--p2); color:var(--mu); border:1px solid var(--bd); padding:3px 9px; border-radius:999px; font-size:11px; cursor:pointer; font-weight:600; }\n  .fbtn.active { color:#fff; border-color:var(--gd); background:#252d40; }\n  .tl-svg-wrap { padding:10px 14px 6px; position:relative; }\n  .tl-canvas { position:relative; width:100%; height:240px; cursor:pointer; background:#0c1018; border-radius:6px; border:1px solid var(--bd); overflow:hidden; }\n  .tl-svg { position:absolute; inset:0; width:100%; height:100%; display:block; pointer-events:none; }\n  .tl-layer { position:absolute; inset:0; pointer-events:none; }\n  .tl-sep-band { position:absolute; top:0; bottom:0; background:repeating-linear-gradient(-45deg, rgba(245,196,81,.10), rgba(245,196,81,.10) 4px, rgba(245,196,81,.04) 4px, rgba(245,196,81,.04) 8px); border-left:1px solid rgba(245,196,81,.85); border-right:1px solid rgba(245,196,81,.85); pointer-events:none; z-index:2; }\n  .tl-lbl { position:absolute; font-size:10px; font-weight:700; letter-spacing:.04em; white-space:nowrap; pointer-events:none; text-shadow:0 1px 2px #000; }\n  .tl-lbl.pick-title { top:8px; transform:translateX(-50%); color:#93c5fd; opacity:.9; }\n  .tl-lbl.lane { left:6px; font-size:8.5px; color:#64748b; }\n  .tl-lbl.sep { top:7px; transform:translateX(-50%); color:#0a0d13; background:#f5c451; padding:2px 8px; border-radius:999px; font-size:8.5px; font-weight:800; letter-spacing:.05em; pointer-events:auto; cursor:pointer; z-index:7; text-shadow:none; box-shadow:0 2px 8px rgba(0,0,0,.55); border:1px solid rgba(10,13,19,.35); }\n  .tl-lbl.gd { font-size:9.5px; }\n  .tl-mk { position:absolute; transform:translate(-50%,-50%); pointer-events:auto; cursor:pointer; display:flex; align-items:center; justify-content:center; z-index:3; transition:transform .1s ease; }\n  .tl-mk:hover { transform:translate(-50%,-50%) scale(1.35); z-index:6; }\n  .tl-mk.ban { width:13px; height:13px; border-radius:50%; background:#0f172a; border:1.8px solid #60a5fa; color:#60a5fa; font-size:8px; font-weight:900; line-height:1; }\n  .tl-mk.ban.red { border-color:#f87171; color:#f87171; }\n  .tl-mk.pick { width:11px; height:11px; border-radius:2.5px; background:#3b82f6; border:1.5px solid #0a0d13; box-shadow:0 0 0 1px rgba(147,197,253,.45); }\n  .tl-mk.pick.red { background:#ef4444; box-shadow:0 0 0 1px rgba(252,165,165,.45); }\n  .tl-mk.swap { width:15px; height:15px; border-radius:4px; background:#a855f7; border:1.5px solid #fde047; color:#fff; font-size:9px; font-weight:900; line-height:1; box-shadow:0 0 6px rgba(168,85,247,.55); }\n  .tl-mk.spade { width:16px; height:16px; filter:drop-shadow(0 1px 2px rgba(0,0,0,.95)); }\n  .tl-mk.spade svg { width:15px; height:15px; display:block; }\n  .tl-mk.spade.blue { color:#3b82f6; }\n  .tl-mk.spade.blue svg { transform:scaleX(-1); }\n  .tl-mk.spade.red { color:#ef4444; }\n  .tl-mk.obj { width:18px; height:18px; border-radius:4px; background:rgba(15,23,42,.88); border:1.2px solid #334155; }\n  .tl-mk.obj.blue { border-color:#3b82f6; color:#60a5fa; }\n  .tl-mk.obj.red { border-color:#ef4444; color:#f87171; }\n  .tl-mk.obj.neutral { border-color:#a855f7; color:#c084fc; }\n  .tl-mk.obj.baron { border-radius:50%; color:#c084fc; }\n  .tl-mk.obj.baron svg { color:#c084fc; }\n  .tl-mk.obj.elder { border-radius:50%; color:#22d3ee; background:rgba(8,51,68,.92); }\n  .tl-mk.obj.elder svg { color:#22d3ee; }\n  .tl-mk.obj svg { width:13px; height:13px; display:block; }\n  .tl-baron-span { position:absolute; height:4px; transform:translateY(-50%); border-radius:999px; background:linear-gradient(90deg,#a855f7,#c084fc); pointer-events:auto; cursor:pointer; z-index:2; transition:height .12s ease, filter .12s ease; }\n  .tl-baron-span.blue { box-shadow:0 0 0 1px rgba(59,130,246,.78), 0 0 6px rgba(168,85,247,.55); }\n  .tl-baron-span.red { box-shadow:0 0 0 1px rgba(239,68,68,.78), 0 0 6px rgba(168,85,247,.55); }\n  .tl-baron-span:hover { height:6px; filter:brightness(1.22); z-index:4; }\n  .tl-elder-span { position:absolute; height:4px; transform:translateY(-50%); border-radius:999px; background:linear-gradient(90deg,#06b6d4,#22d3ee); pointer-events:auto; cursor:pointer; z-index:2; transition:height .12s ease, filter .12s ease; }\n  .tl-elder-span.blue { box-shadow:0 0 0 1px rgba(59,130,246,.78), 0 0 6px rgba(34,211,238,.62); }\n  .tl-elder-span.red { box-shadow:0 0 0 1px rgba(239,68,68,.78), 0 0 6px rgba(34,211,238,.62); }\n  .tl-elder-span:hover { height:6px; filter:brightness(1.25); z-index:4; }\n  .tl-mk .cnt { position:absolute; top:-6px; right:-7px; min-width:13px; height:13px; padding:0 3px; border-radius:999px; background:#0a0d13; border:1px solid #f5c451; color:#f5c451; font-size:8.5px; font-weight:800; line-height:11px; text-align:center; pointer-events:none; }\n  .tl-playhead { position:absolute; top:0; bottom:0; width:2px; background:#f5c451; transform:translateX(-1px); pointer-events:none; z-index:5; box-shadow:0 0 6px rgba(245,196,81,.65); }\n  .tl-sub-wrap { padding:0 14px 6px; }\n  .tl-sub { position:relative; width:100%; height:18px; background:#0c1018; border:1px solid var(--bd); border-radius:4px; overflow:hidden; cursor:pointer; }\n  .tl-sub-lbl { position:absolute; left:6px; top:50%; transform:translateY(-50%); font-size:8px; font-weight:700; letter-spacing:.05em; color:#64748b; pointer-events:none; z-index:4; text-transform:uppercase; }\n  .tl-sub-seg { position:absolute; top:0; bottom:0; z-index:2; }\n  .tl-sub-seg.pick { background:rgba(59,130,246,.22); pointer-events:none; z-index:1; }\n  .tl-sub-seg.sep { background:rgba(245,196,81,.35); border-left:1px solid rgba(245,196,81,.8); border-right:1px solid rgba(245,196,81,.8); pointer-events:none; z-index:2; }\n  .tl-sub-seg.tf { background:rgba(34,211,238,.62); }\n  .tl-sub-seg.tf:hover { background:rgba(34,211,238,.9); }\n  .tl-sub-seg.rp { background:rgba(148,163,184,.58); }\n  .tl-sub-seg.rp:hover { background:rgba(148,163,184,.88); }\n  .tl-sub-head { position:absolute; top:0; bottom:0; width:2px; background:#f5c451; transform:translateX(-1px); pointer-events:none; z-index:5; }\n  .tl-legend { display:flex; align-items:center; gap:12px; padding:2px 14px 8px; font-size:10.5px; color:var(--mu); flex-wrap:wrap; }\n  .tl-leg-it { display:inline-flex; align-items:center; gap:5px; }\n  .tl-leg-sw { display:inline-flex; align-items:center; justify-content:center; width:12px; height:12px; font-size:8px; font-weight:900; }\n  .tl-leg-sw.ban { border-radius:50%; background:#0f172a; border:1.8px solid #94a3b8; color:#cbd5e1; }\n  .tl-leg-sw.pick { width:10px; height:10px; border-radius:2px; background:#60a5fa; }\n  .tl-leg-sw.swap { border-radius:3px; background:#a855f7; border:1px solid #fde047; color:#fff; }\n  .tl-leg-sw.sep { width:10px; height:10px; border-radius:2px; background:#f5c451; }\n  .tl-leg-sw.spade { color:#60a5fa; }\n  .tl-leg-sw.spade svg { width:13px; height:13px; display:block; }\n  .tl-leg-sw.obj-ico { color:#cbd5e1; }\n  .tl-leg-sw.obj-ico svg { width:12px; height:12px; display:block; }\n  .tl-leg-sw.baron-span { width:16px; height:4px; border-radius:999px; background:linear-gradient(90deg,#a855f7,#c084fc); box-shadow:0 0 4px rgba(168,85,247,.75); }\n  .tl-leg-sw.elder-span { width:16px; height:4px; border-radius:999px; background:linear-gradient(90deg,#06b6d4,#22d3ee); box-shadow:0 0 4px rgba(34,211,238,.78); }\n  .tl-leg-sw.elder-dot { width:10px; height:10px; border-radius:50%; background:rgba(8,51,68,.95); border:1.5px solid #22d3ee; box-shadow:0 0 4px rgba(34,211,238,.65); }\n  .tl-leg-sw.tf { width:12px; height:8px; border-radius:2px; background:rgba(34,211,238,.75); }\n  .tl-leg-sw.rp { width:12px; height:8px; border-radius:2px; background:rgba(148,163,184,.65); }\n  .tl-tip { position:fixed; z-index:9999; pointer-events:none; background:rgba(15,23,42,.96); border:1px solid #334155; border-radius:8px; padding:7px 10px; box-shadow:0 10px 28px rgba(0,0,0,.55); backdrop-filter:blur(6px); max-width:520px; font-size:11px; color:#edf2f8; display:none; }\n  .tl-tip.show { display:block; }\n  .tl-tip-hdr { font-size:9.5px; font-weight:800; letter-spacing:.05em; text-transform:uppercase; color:#f5c451; margin-bottom:4px; }\n  .tl-tip-row { display:flex; align-items:center; gap:7px; padding:2px 0; white-space:nowrap; }\n  .tl-tip-row + .tl-tip-row { border-top:1px solid rgba(51,65,85,.55); margin-top:2px; padding-top:4px; }\n  .tl-tip-kill { display:flex; flex-direction:column; gap:3px; padding:3px 0; }\n  .tl-tip-kill + .tl-tip-kill { border-top:1px solid rgba(51,65,85,.55); margin-top:3px; padding-top:5px; }\n  .tl-tip-krow { display:flex; align-items:center; gap:6px; white-space:nowrap; }\n  .tl-tip-swords { color:#f5c451; font-size:12px; font-weight:900; }\n  .tl-tip-fb { font-size:8.5px; font-weight:800; padding:1px 5px; border-radius:999px; background:rgba(245,196,81,.2); border:1px solid #f5c451; color:#fde047; letter-spacing:.04em; }\n  .tl-tip-asst { display:flex; align-items:center; gap:5px; padding-left:34px; font-size:10px; color:#94a3b8; flex-wrap:wrap; }\n  .tl-tip-aico { width:16px; height:16px; border-radius:3px; border:1px solid #475569; object-fit:cover; vertical-align:middle; }\n  .tl-tip-dot { width:8px; height:8px; border-radius:50%; flex-shrink:0; }\n  .tl-tip-t { color:#94a3b8; font-variant-numeric:tabular-nums; font-size:10px; }\n  .tl-tip-lbl { font-weight:600; }\n  .tl-tip-tag { font-size:9px; font-weight:800; padding:1px 4px; border-radius:3px; background:#1e293b; color:#cbd5e1; text-transform:uppercase; }\n  .tl-tip-ico { position:relative; width:24px; height:24px; border-radius:4px; overflow:hidden; flex-shrink:0; border:1px solid #475569; background:#0c1018; }\n  .tl-tip-ico img { width:100%; height:100%; object-fit:cover; display:block; }\n  .tl-tip-ico.pick { border-color:#60a5fa; }\n  .tl-tip-ico.pick.red { border-color:#f87171; }\n  .tl-tip-ico.ban { border-color:#ef4444; }\n  .tl-tip-ico.ban img { filter:grayscale(.85) brightness(.65); }\n  .tl-tip-ico.ban::before, .tl-tip-ico.ban::after { content:\'\'; position:absolute; left:50%; top:50%; width:130%; height:2px; background:rgba(239,68,68,.95); transform-origin:center; pointer-events:none; box-shadow:0 0 2px #000; }\n  .tl-tip-ico.ban::before { transform:translate(-50%,-50%) rotate(45deg); }\n  .tl-tip-ico.ban::after { transform:translate(-50%,-50%) rotate(-45deg); }\n  .tl-tip-swap { display:inline-flex; align-items:center; gap:3px; flex-shrink:0; }\n  .tl-tip-arr { color:#c084fc; font-size:12px; font-weight:900; line-height:1; }\n  .p-sock:hover { border-color:#f5c451; }\n  .p-sock[data-item-id], .btrack[data-bar-idx] { cursor:help; }\n  .btrack[data-bar-idx]:hover { border-color:rgba(245,196,81,.72); }\n  .hud-tip { position:fixed; z-index:10000; pointer-events:none; background:rgba(12,17,28,.97); border:1px solid #334155; border-radius:9px; padding:9px 11px; box-shadow:0 12px 32px rgba(0,0,0,.65); backdrop-filter:blur(8px); max-width:340px; min-width:210px; font-size:11px; color:#edf2f8; display:none; line-height:1.38; }\n  .hud-tip.show { display:block; }\n  .ht-ihdr { display:flex; align-items:center; gap:9px; }\n  .ht-iico { width:34px; height:34px; border-radius:5px; border:1px solid #475569; object-fit:cover; background:#0b0f17; flex-shrink:0; }\n  .ht-iico.quest { border-color:#f5c451; box-shadow:0 0 6px rgba(245,196,81,.35); }\n  .ht-iico.trinket { border-color:#64748b; }\n  .ht-imeta { min-width:0; flex:1; }\n  .ht-iname { font-size:12.5px; font-weight:800; color:#f8fafc; line-height:1.2; }\n  .ht-gold { display:flex; align-items:center; flex-wrap:wrap; gap:6px; margin-top:2px; font-size:10.5px; font-variant-numeric:tabular-nums; }\n  .ht-buy { color:#f5c451; font-weight:800; }\n  .ht-sell { color:#94a3b8; font-weight:600; }\n  .ht-slot { font-size:8.5px; font-weight:800; letter-spacing:.04em; text-transform:uppercase; padding:1px 5px; border-radius:999px; background:#1e293b; border:1px solid #475569; color:#cbd5e1; }\n  .ht-slot.quest { border-color:#f5c451; color:#fde047; background:rgba(245,196,81,.12); }\n  .ht-sub { font-size:10px; font-style:italic; color:#94a3b8; margin-top:5px; }\n  .ht-stats { margin-top:6px; padding:5px 8px; border-radius:5px; background:#0f1624; border:1px solid #26324a; display:flex; flex-direction:column; gap:1.5px; font-size:10.5px; color:#86efac; font-weight:700; }\n  .ht-desc { margin-top:6px; padding-top:6px; border-top:1px solid rgba(51,65,85,.65); display:flex; flex-direction:column; gap:3px; font-size:10.5px; }\n  .ht-p { color:#f5c451; font-weight:800; margin-top:2px; }\n  .ht-a { color:#38bdf8; font-weight:800; margin-top:2px; }\n  .ht-r { color:#94a3b8; font-style:italic; font-size:10px; }\n  .ht-t { color:#cbd5e1; }\n  .ht-vhdr { display:flex; align-items:center; gap:7px; padding-bottom:6px; margin-bottom:6px; border-bottom:1px solid rgba(51,65,85,.65); }\n  .ht-vhdr img { width:22px; height:22px; border-radius:4px; border:1px solid #475569; object-fit:cover; flex-shrink:0; }\n  .ht-vname { font-size:11.5px; font-weight:800; color:#f8fafc; }\n  .ht-vchamp { font-size:10px; color:#94a3b8; margin-left:4px; }\n  .ht-vlv { margin-left:auto; font-size:9.5px; font-weight:800; padding:1px 6px; border-radius:999px; background:rgba(245,196,81,.15); border:1px solid #f5c451; color:#fde047; font-variant-numeric:tabular-nums; }\n  .ht-vrows { display:flex; flex-direction:column; gap:5px; }\n  .ht-vrow { padding:4px 6px; border-radius:5px; background:#0f1624; border:1px solid rgba(51,65,85,.45); }\n  .ht-vrow.hl { background:#182338; border-color:rgba(245,196,81,.72); box-shadow:0 0 0 1px rgba(245,196,81,.18); }\n  .ht-vtop { display:flex; align-items:center; justify-content:space-between; gap:8px; font-size:10.5px; margin-bottom:3px; font-variant-numeric:tabular-nums; }\n  .ht-vlbl { display:inline-flex; align-items:center; gap:5px; color:#cbd5e1; font-weight:700; }\n  .ht-vdot { width:7px; height:7px; border-radius:50%; flex-shrink:0; }\n  .ht-vval { font-weight:800; color:#f8fafc; }\n  .ht-vval small { font-weight:600; color:#94a3b8; margin-left:4px; font-size:9.5px; }\n  .ht-vbar { height:5px; background:#0a0e17; border-radius:999px; overflow:hidden; border:1px solid rgba(51,65,85,.55); }\n  .ht-vbar.empty { border-style:dashed; border-color:rgba(71,85,105,.65); }\n  .ev-feed { display:flex; gap:6px; flex-wrap:wrap; padding:8px 14px 12px; max-height:140px; overflow-y:auto; }\n  .ev-chip { display:inline-flex; align-items:center; gap:5px; padding:4px 9px; border-radius:999px; background:var(--p2); border:1px solid var(--bd); color:var(--tx); font-size:11px; cursor:pointer; }\n  .ev-chip:hover { border-color:var(--gd); }\n  .ev-chip.blue { border-left:3px solid var(--bl); }\n  .ev-chip.red { border-left:3px solid var(--rd); }\n  .ev-chip.neutral { border-left:3px solid var(--pr); }\n  .ev-chip.active { background:#26324a; border-color:var(--gd); }\n  .ev-chip .et { color:var(--mu); font-variant-numeric:tabular-nums; font-size:10px; }\n</style>\n</head>\n<body>\n<header>\n  <div class="brand">WORLDS 2026 IN-GAME TELEMETRY POC &bull; GAME __GAME__ (__BLUE__ vs __RED__)</div>\n  <div style="display:flex;gap:8px;align-items:center">\n    <span class="badge">__FPS__fps Full 4-Zone HUD &bull; __ROWS__ samples</span>\n    <button class="btn" id="jumpStart">Jump to Game Start</button>\n    <label class="btn">Load MP4 <input id="fp" type="file" accept="video/*" hidden /></label>\n  </div>\n</header>\n<div class="card top-score-card hidden" id="topScoreCard">\n  <div class="top-hud" id="topHud"></div>\n  <div class="obj-strip" id="objStrip"></div>\n</div>\n<section class="stage-grid" id="stageGrid">\n  <div class="card vid-card" id="vidCard">\n    <div class="vid-hdr">\n      <div class="map-title-grp">\n        <span class="map-title">BROADCAST MINIMAP (VIDEO)</span>\n        <span class="map-focus-pill" id="vidMapRectBadge">STD 270px</span>\n      </div>\n      <div class="map-ctrls">\n        <button class="mbtn active" id="xhairBtn" title="Toggle synchronized crosshair between video and SVG minimap">Crosshair</button>\n        <button class="mbtn" id="exitZoomBtn" title="Return to full broadcast video">Full Video</button>\n      </div>\n    </div>\n    <div class="vid-wrap" id="vidWrap">\n      <video id="vid" controls preload="metadata" src="__VIDEO__"></video>\n      <div id="phaseOverlay" class="phase-overlay pick">PICK PHASE</div>\n      <div id="vidXhair" class="mm-xhair"><div class="xh-h"></div><div class="xh-v"></div><div class="xh-dot"></div><div class="xh-lbl"></div></div>\n    </div>\n    <div>\n      <div class="zoom-ctrl">\n        <div class="zstep-grp">\n          <button class="sbtn active" id="vidPlayBtn">▶ Play</button>\n          <button class="sbtn" data-step="-5">-5s</button>\n          <button class="sbtn" data-step="-1">-1s</button>\n          <button class="sbtn" data-step="-0.1">-0.1s</button>\n          <button class="sbtn" data-step="0.1">+0.1s</button>\n          <button class="sbtn" data-step="1">+1s</button>\n          <button class="sbtn" data-step="5">+5s</button>\n        </div>\n        <span style="font-size:10px;color:var(--mu)">Click map to play/pause &bull; Hover to sync crosshair</span>\n      </div>\n      <div id="phaseBar" class="phase-bar" title="Click to seek"></div>\n      <div class="bar-row">\n        <span id="vTime">Video: 0:00:00</span>\n        <div class="spd-row" id="spdRow" title="Playback speed">\n          <button class="sbtn" data-r="0.25">0.25x</button>\n          <button class="sbtn" data-r="0.5">0.5x</button>\n          <button class="sbtn active" data-r="1">1x</button>\n          <button class="sbtn" data-r="2">2x</button>\n          <button class="sbtn" data-r="4">4x</button>\n          <button class="sbtn" data-r="8">8x</button>\n        </div>\n        <div style="display:flex;gap:6px;align-items:center">\n          <button class="sbtn" id="vidZoomBtn" title="Zoom video onto the broadcast minimap for side-by-side comparison">Map Zoom</button>\n          <span id="phaseBadge" class="badge">PHASE: PICK</span>\n          <span id="modeBadge" class="badge">MODE: —</span>\n        </div>\n      </div>\n    </div>\n  </div>\n  <div class="card draft-card-stage" id="draftCard">\n    <div class="draft-head" id="draftHead"></div>\n    <div class="bans-row" id="draftBans"></div>\n    <div class="d-picks" id="draftPicks"></div>\n    <div class="d-note" id="draftNote"></div>\n  </div>\n  <div class="card map-card hidden" id="mapCard">\n    <div class="map-hdr">\n      <div class="map-title-grp">\n        <span class="map-title">TACTICAL MINIMAP</span>\n        <span class="map-focus-pill" id="mapFocusLbl">Focus: —</span>\n      </div>\n      <div class="map-ctrls">\n        <button class="mbtn active" data-layer="champs" title="Toggle champions">Champs</button>\n        <button class="mbtn active" data-layer="wards" title="Toggle wards">Wards</button>\n        <button class="mbtn active" data-layer="waves" title="Toggle lane waves">Waves</button>\n        <button class="mbtn active" data-layer="towers" title="Toggle towers &amp; inhibitors">Towers</button>\n        <button class="mbtn active" data-layer="camps" title="Toggle jungle camps">Camps</button>\n        <button class="mbtn active" data-layer="dist" title="Toggle enemy distance lines">Dist</button>\n        <div class="map-sz-grp" title="Minimap size &amp; video compare">\n          <button class="mbtn" id="mapCompareBtn" title="Zoom left video onto the broadcast minimap for side-by-side comparison">Compare Video</button>\n          <button class="mbtn active" id="mapSzM">M</button>\n          <button class="mbtn" id="mapSzL">L</button>\n        </div>\n      </div>\n    </div>\n    <div class="map-panel">\n      <div class="map-wrap" id="mapWrap">\n        <img id="mapBg" style="width:100%;height:100%;object-fit:cover;opacity:.68;display:block" />\n        <svg id="mapSvg" viewBox="0 0 270 270"></svg>\n        <div id="svgXhair" class="mm-xhair"><div class="xh-h"></div><div class="xh-v"></div><div class="xh-dot"></div><div class="xh-lbl"></div></div>\n      </div>\n      <div class="wave-cols" id="waveCols"></div>\n    </div>\n    <div class="map-foot">\n      <span id="minionsTxt"></span>\n      <div class="map-leg">\n        <span class="map-leg-it"><span class="map-leg-sw st"></span>Stealth</span>\n        <span class="map-leg-it"><span class="map-leg-sw ct"></span>Control</span>\n        <span class="map-leg-it"><span class="map-leg-sw fs"></span>Farsight</span>\n        <span class="map-leg-it"><span class="map-leg-sw oc"></span>Occluded</span>\n        <span class="map-leg-it"><span class="map-leg-sw cl"></span>Clash</span>\n      </div>\n    </div>\n  </div>\n</section>\n<section class="deck-grid hidden" id="gameDeck">\n  <div class="card deck-card" id="gameHudCard">\n    <div class="roster" id="rosterBox"></div>\n  </div>\n  <div class="card deck-card" id="selCard">\n    <div class="sel-card-hdr"><span>SELECTED CHAMPION FOCUS</span></div>\n    <div class="sel-box" id="selBox">Selected Champion: —</div>\n  </div>\n</section>\n<div class="card tl-card">\n  <div class="tl-head">\n    <span style="font-size:12px;font-weight:700;letter-spacing:.04em;color:var(--gd)">INTERACTIVE GAME TIMELINE &bull; GOLD / KILLS / OBJECTIVES (click bar or event to seek)</span>\n    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">\n      <div class="tl-filters" id="tlFilters">\n        <button class="fbtn active" data-f="all">All</button>\n        <button class="fbtn" data-f="kill">Kills</button>\n        <button class="fbtn" data-f="tower">Towers</button>\n        <button class="fbtn" data-f="dragon">Drakes / Elder</button>\n        <button class="fbtn" data-f="baron">Baron / Grubs</button>\n      </div>\n      <button class="btn" id="pinTlBtn" title="Pin timeline as a persistent bar at the bottom of the screen">Unpin ⤒</button>\n      <button class="btn" id="hideTlBtn" title="Hide the timeline bar">Hide ▾</button>\n    </div>\n  </div>\n  <div class="tl-svg-wrap">\n    <div id="tlCanvas" class="tl-canvas">\n      <svg id="tlSvg" class="tl-svg" viewBox="0 0 1000 240" preserveAspectRatio="none"></svg>\n      <div id="tlLayer" class="tl-layer"></div>\n    </div>\n  </div>\n  <div class="tl-sub-wrap">\n    <div id="tlSub" class="tl-sub" title="Broadcast HUD mode timeline — click to seek">\n      <span class="tl-sub-lbl">HUD MODES</span>\n    </div>\n  </div>\n  <div class="tl-legend">\n    <span class="tl-leg-it"><span class="tl-leg-sw ban">✕</span>Ban</span>\n    <span class="tl-leg-it"><span class="tl-leg-sw pick"></span>Pick</span>\n    <span class="tl-leg-it"><span class="tl-leg-sw swap">⇄</span>Swap</span>\n    <span class="tl-leg-it"><span class="tl-leg-sw sep"></span>Pick End / Game Start</span>\n    <span class="tl-leg-it"><span class="tl-leg-sw spade"><svg viewBox="0 0 24 24" fill="currentColor"><path d="M21 3l-2.5.5-9.8 9.8-2.2-2.2-1.4 1.4 1.8 1.8L3 18.2 5.8 21l3.9-3.9 1.8 1.8 1.4-1.4-2.2-2.2 9.8-9.8L21 3z"/></svg></span>Kill</span>\n    <span class="tl-leg-it"><span class="tl-leg-sw obj-ico"><svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 2c-1.5 2-3.5 3.5-6 4 1 2 2.2 3.5 4 4.5-3 .3-5.5 1.8-7 4.5 2.5-.5 4.5-.2 6.2.8-.6 1.7-.7 3.7 0 6.2 1.2-1.8 2.2-3 2.8-3.6.6.6 1.6 1.8 2.8 3.6.7-2.5.6-4.5 0-6.2 1.7-1 3.7-1.3 6.2-.8-1.5-2.7-4-4.2-7-4.5 1.8-1 3-2.5 4-4.5-2.5-.5-4.5-2-6-4z"/></svg></span>Dragon</span>\n    <span class="tl-leg-it"><span class="tl-leg-sw obj-ico"><svg viewBox="0 0 24 24" fill="currentColor"><path d="M5 19l2-7L3 8l4-1 2-4 3 3 3-3 2 4 4 1-4 4 2 7-4-2-3 2-3-2-4 2zm4-8a1.2 1.2 0 100 2.4A1.2 1.2 0 009 11zm6 0a1.2 1.2 0 100 2.4 1.2 1.2 0 000-2.4z"/></svg></span>Baron</span>\n    <span class="tl-leg-it"><span class="tl-leg-sw baron-span"></span>Baron Duration</span>\n    <span class="tl-leg-it"><span class="tl-leg-sw elder-dot"></span>Elder Buff</span>\n    <span class="tl-leg-it"><span class="tl-leg-sw elder-span"></span>Elder Duration</span>\n    <span class="tl-leg-it"><span class="tl-leg-sw obj-ico"><svg viewBox="0 0 24 24" fill="currentColor"><path d="M5 3h3v3h2V3h4v3h2V3h3v6l-2 2v8l2 2H5l2-2v-8L5 9V3zm5 12h4v4h-4v-4z"/></svg></span>Tower</span>\n    <span class="tl-leg-it"><span class="tl-leg-sw tf"></span>Teamfight HUD</span>\n    <span class="tl-leg-it"><span class="tl-leg-sw rp"></span>Replay</span>\n    <span style="margin-left:auto;font-size:10px;color:#64748b">Hover any marker or gold curve for details &bull; Click to jump</span>\n  </div>\n  <div class="ev-feed" id="evFeed"></div>\n</div>\n<button id="showTlTab" class="tl-show-tab" title="Show interactive timeline bar">▲ Show Timeline</button>\n<div id="tlTip" class="tl-tip"></div>\n<div id="hudTip" class="hud-tip"></div>\n<script>\nconst D = __PAYLOAD__;\nconst vid = document.getElementById(\'vid\');\nconst mapBg = document.getElementById(\'mapBg\');\nconst mapSvg = document.getElementById(\'mapSvg\');\nconst waveCols = document.getElementById(\'waveCols\');\nconst topHud = document.getElementById(\'topHud\');\nconst objStrip = document.getElementById(\'objStrip\');\nconst rosterBox = document.getElementById(\'rosterBox\');\nconst selBox = document.getElementById(\'selBox\');\nconst minionsTxt = document.getElementById(\'minionsTxt\');\nconst vTime = document.getElementById(\'vTime\');\nconst phaseOverlay = document.getElementById(\'phaseOverlay\');\nconst phaseBar = document.getElementById(\'phaseBar\');\nconst phaseBadge = document.getElementById(\'phaseBadge\');\nconst modeBadge = document.getElementById(\'modeBadge\');\nconst tlCanvas = document.getElementById(\'tlCanvas\');\nconst tlSvg = document.getElementById(\'tlSvg\');\nconst tlLayer = document.getElementById(\'tlLayer\');\nconst tlSub = document.getElementById(\'tlSub\');\nconst evFeed = document.getElementById(\'evFeed\');\nconst tlFilters = document.getElementById(\'tlFilters\');\nconst tlTip = document.getElementById(\'tlTip\');\nconst hudTip = document.getElementById(\'hudTip\');\nconst draftCard = document.getElementById(\'draftCard\');\nconst draftHead = document.getElementById(\'draftHead\');\nconst draftBans = document.getElementById(\'draftBans\');\nconst draftPicks = document.getElementById(\'draftPicks\');\nconst draftNote = document.getElementById(\'draftNote\');\nconst stageGrid = document.getElementById(\'stageGrid\');\nconst topScoreCard = document.getElementById(\'topScoreCard\');\nconst mapCard = document.getElementById(\'mapCard\');\nconst gameDeck = document.getElementById(\'gameDeck\');\nconst gameHudCard = document.getElementById(\'gameHudCard\');\nconst mapFocusLbl = document.getElementById(\'mapFocusLbl\');\nconst mapLayerBtns = document.querySelectorAll(\'.mbtn[data-layer]\');\nconst mapSzM = document.getElementById(\'mapSzM\');\nconst mapSzL = document.getElementById(\'mapSzL\');\nconst vidCard = document.getElementById(\'vidCard\');\nconst vidWrap = document.getElementById(\'vidWrap\');\nconst mapWrap = document.getElementById(\'mapWrap\');\nconst vidMapRectBadge = document.getElementById(\'vidMapRectBadge\');\nconst xhairBtn = document.getElementById(\'xhairBtn\');\nconst exitZoomBtn = document.getElementById(\'exitZoomBtn\');\nconst vidXhair = document.getElementById(\'vidXhair\');\nconst svgXhair = document.getElementById(\'svgXhair\');\nconst vidPlayBtn = document.getElementById(\'vidPlayBtn\');\nconst vidZoomBtn = document.getElementById(\'vidZoomBtn\');\nconst mapCompareBtn = document.getElementById(\'mapCompareBtn\');\nconst mapLayers = { camps: true, waves: true, wards: true, towers: true, dist: true, champs: true };\nlet mapZoomOn = false;\nlet xhairOn = true;\nmapBg.src = D.map_bg || \'\';\n\nfunction hideXhairs() {\n  if (vidXhair) vidXhair.classList.remove(\'show\');\n  if (svgXhair) svgXhair.classList.remove(\'show\');\n}\nfunction _posXhair(el, u, v) {\n  if (!el) return;\n  const up = (u * 100).toFixed(2) + \'%\';\n  const vp = (v * 100).toFixed(2) + \'%\';\n  el.querySelector(\'.xh-h\').style.top = vp;\n  el.querySelector(\'.xh-v\').style.left = up;\n  const dot = el.querySelector(\'.xh-dot\');\n  dot.style.left = up;\n  dot.style.top = vp;\n  const lbl = el.querySelector(\'.xh-lbl\');\n  lbl.style.left = up;\n  lbl.style.top = vp;\n  lbl.textContent = u.toFixed(3) + \', \' + v.toFixed(3);\n  lbl.style.transform = u > 0.72 ? \'translate(-108%,-18px)\' : (v < 0.08 ? \'translate(8px,8px)\' : \'translate(8px,-18px)\');\n  el.classList.add(\'show\');\n}\nfunction showXhairs(u, v) {\n  _posXhair(vidXhair, u, v);\n  _posXhair(svgXhair, u, v);\n}\nfunction applyVideoMapZoom(s, isDraftView) {\n  const effectiveZoom = mapZoomOn && !isDraftView;\n  stageGrid.classList.toggle(\'map-compare\', effectiveZoom);\n  if (vidCard) vidCard.classList.toggle(\'is-map-zoom\', effectiveZoom);\n  if (vidWrap) vidWrap.classList.toggle(\'map-zoom\', effectiveZoom);\n  if (vidZoomBtn) vidZoomBtn.classList.toggle(\'active\', mapZoomOn);\n  if (mapCompareBtn) mapCompareBtn.classList.toggle(\'active\', mapZoomOn);\n  vid.controls = !effectiveZoom;\n  if (effectiveZoom) {\n    const mr = D.map_rects || { w: 1920, h: 1080, s: [1644, 804, 1914, 1074], e: [1395, 558, 1906, 1069] };\n    const mm = (s && s.mm) || \'s\';\n    const rect = mm === \'e\' ? mr.e : mr.s;\n    const rw = Math.max(1, rect[2] - rect[0]);\n    const rh = Math.max(1, rect[3] - rect[1]);\n    vid.style.width = ((mr.w / rw) * 100).toFixed(4) + \'%\';\n    vid.style.height = ((mr.h / rh) * 100).toFixed(4) + \'%\';\n    vid.style.left = (-(rect[0] / rw) * 100).toFixed(4) + \'%\';\n    vid.style.top = (-(rect[1] / rh) * 100).toFixed(4) + \'%\';\n    if (vidMapRectBadge) {\n      vidMapRectBadge.textContent = mm === \'e\' ? \'ENLARGED 511px\' : (mm === \'h\' ? \'HIDDEN / REPLAY\' : \'STD 270px\');\n      vidMapRectBadge.style.color = mm === \'e\' ? \'#f5c451\' : (mm === \'h\' ? \'#f87171\' : \'#86efac\');\n    }\n  } else {\n    vid.style.width = \'\';\n    vid.style.height = \'\';\n    vid.style.left = \'\';\n    vid.style.top = \'\';\n    hideXhairs();\n  }\n}\n\nconst HAS_DRAFT = Boolean(D.draft);\nconst PICK_END_SEC = D.pick_end_sec != null ? D.pick_end_sec : Math.max(0, D.meta.window_start_sec - 40);\nconst GAME_START_SEC = D.meta.window_start_sec;\nconst VID_END_SEC = Math.max(D.meta.window_end_sec, D.vid_end_sec || D.meta.window_end_sec);\n\nlet focusIdx = 0;\nlet activeFilter = \'all\';\nlet tlGroups = [];\nlet hudHover = null;\nlet hudLastPos = { x: 0, y: 0 };\nlet lastRenderedSample = null;\n\nconst _champIdByName = {};\nfor (const [cid, cname] of Object.entries(D.champ_names || {})) {\n  _champIdByName[cname.toLowerCase()] = cid;\n  _champIdByName[cid.toLowerCase()] = cid;\n}\nfunction champName(cid) {\n  if (!cid) return \'Pending...\';\n  return (D.champ_names && D.champ_names[cid]) || cid;\n}\nfunction champIcon(idOrName) {\n  if (!idOrName) return \'\';\n  if (D.icons && D.icons[idOrName]) return D.icons[idOrName];\n  const cid = _champIdByName[String(idOrName).toLowerCase()];\n  return (cid && D.icons && D.icons[cid]) || \'\';\n}\n\nfunction tToX(t) {\n  return Math.max(0, Math.min(1000, (t / Math.max(1, VID_END_SEC)) * 1000));\n}\nfunction hms(s) { s = Math.max(0, Math.round(s)); const h=Math.floor(s/3600), m=Math.floor((s%3600)/60), sc=s%60; return h+\':\'+String(m).padStart(2,\'0\')+\':\'+String(sc).padStart(2,\'0\'); }\nfunction clkFmt(s) { if (s==null) return \'--:--\'; return String(Math.floor(s/60)).padStart(2,\'0\')+\':\'+String(s%60).padStart(2,\'0\'); }\nfunction escHtml(s) { return String(s ?? \'\').replace(/&/g,\'&amp;\').replace(/</g,\'&lt;\').replace(/>/g,\'&gt;\').replace(/"/g,\'&quot;\').replace(/\'/g,\'&#39;\'); }\nfunction durFmt(s) { if (s==null) return \'\'; const r=Math.max(0,Math.round(s)); return Math.floor(r/60)+\'m \'+String(r%60).padStart(2,\'0\')+\'s\'; }\nfunction durShort(s) { if (s==null) return \'\'; const r=Math.max(0,Math.round(s)); return Math.floor(r/60)+\':\'+String(r%60).padStart(2,\'0\'); }\n\nfunction phaseState(t) {\n  if (t < PICK_END_SEC) return { cls: \'pick\', label: \'PICK PHASE\' };\n  if (t < GAME_START_SEC) return { cls: \'sep\', label: \'PICK END / GAME START\' };\n  return { cls: \'game\', label: \'IN-GAME\' };\n}\n\nfunction renderPhaseBar(curT) {\n  const total = Math.max(1, vid.duration || VID_END_SEC);\n  const pEnd = (PICK_END_SEC / total) * 100;\n  const gStart = (GAME_START_SEC / total) * 100;\n  const cur = Math.max(0, Math.min(100, (curT / total) * 100));\n  phaseBar.innerHTML =\n    `<div class="seg pick" style="left:0;width:${pEnd.toFixed(2)}%" title="Pick Phase"></div>` +\n    `<div class="seg sep" style="left:${pEnd.toFixed(2)}%;width:${Math.max(0.8, gStart - pEnd).toFixed(2)}%" title="Pick End → Game Start"></div>` +\n    `<div class="seg game" style="left:${gStart.toFixed(2)}%;width:${Math.max(0, 100 - gStart).toFixed(2)}%" title="In-Game"></div>` +\n    `<div class="head" style="left:${cur.toFixed(2)}%"></div>`;\n}\n\nfunction matchFilter(ev) {\n  if (activeFilter === \'all\') return true;\n  if (activeFilter === \'baron\') return ev.type === \'baron\' || ev.type === \'grub\';\n  if (activeFilter === \'dragon\') return ev.type === \'dragon\' || ev.type === \'elder\';\n  return ev.type === activeFilter;\n}\n\nfunction showTlTip(e, groupIdx) {\n  const g = tlGroups[groupIdx];\n  if (!g || !g.items.length) return;\n  const hdr = g.items.length > 1 ? `${escHtml(g.title)} (${g.items.length} events)` : escHtml(g.title);\n  const rows = g.items.map(it => {\n    if (it.evType === \'baron\' || it.evType === \'elder\') {\n      const spanTxt = it.end_game_clock_sec != null ? `${clkFmt(it.game_clock_sec)} → ${clkFmt(it.end_game_clock_sec)}` : `${escHtml(it.time)}`;\n      const dTxt = it.duration_sec != null ? ` (${durFmt(it.duration_sec)})` : \'\';\n      const endTag = it.ended_by_game_end ? ` <span class="tl-tip-tag" style="background:rgba(245,196,81,.2);color:#fde047">Game End</span>` : \'\';\n      const gdTxt = it.gold_diff_delta_k != null ? ` &bull; <span style="color:${it.gold_diff_delta_k>=0?\'#86efac\':\'#fca5a5\'}">${it.gold_diff_delta_k>=0?\'+\':\'\'}${it.gold_diff_delta_k.toFixed(1)}K gold swing</span>` : \'\';\n      const glowCol = it.evType === \'elder\' ? \'#22d3ee\' : \'#a855f7\';\n      return `<div class="tl-tip-row"><span class="tl-tip-dot" style="background:${it.color};box-shadow:0 0 6px ${glowCol}"></span><span class="tl-tip-tag">${escHtml(it.team || it.tag)}</span><span class="tl-tip-lbl">${escHtml(it.label)}</span>${endTag}</div><div class="tl-tip-row" style="padding-left:15px;border-top:none;margin-top:0;padding-top:1px;font-size:10px;color:#cbd5e1"><span>${spanTxt}${dTxt}${gdTxt}</span></div>`;\n    }\n    if (it.evType === \'kill\' && it.kill_feed_verified) {\n      const kSrc = champIcon(it.killer_champ);\n      const vSrc = champIcon(it.victim_champ);\n      const oppSide = it.side === \'blue\' ? \'red\' : \'blue\';\n      const kIco = kSrc ? `<span class="tl-tip-ico pick ${it.side || \'\'}"><img src="${kSrc}" alt="" /></span>` : \'\';\n      const vIco = vSrc ? `<span class="tl-tip-ico pick ${oppSide}"><img src="${vSrc}" alt="" /></span>` : \'\';\n      const fbBadge = it.first_blood ? `<span class="tl-tip-fb">FIRST BLOOD</span>` : \'\';\n      let asstHtml = \'\';\n      if (it.assists && it.assists.length) {\n        const aItems = it.assists.map(a => {\n          const aSrc = champIcon(a.champion_id);\n          const aIco = aSrc ? `<img class="tl-tip-aico" src="${aSrc}" alt="" />` : \'\';\n          return `<span style="display:inline-flex;align-items:center;gap:3px">${aIco}<span>${escHtml(a.player)}</span></span>`;\n        }).join(\'\');\n        asstHtml = `<div class="tl-tip-asst"><span>Assists:</span>${aItems}</div>`;\n      }\n      return `<div class="tl-tip-kill"><div class="tl-tip-krow"><span class="tl-tip-t">${escHtml(it.time)}</span>${kIco}<span><b>${escHtml(it.killer)}</b> <span style="color:#94a3b8">(${escHtml(it.killer_name || it.killer_champ)})</span></span><span class="tl-tip-swords">⚔</span>${vIco}<span><b>${escHtml(it.victim)}</b> <span style="color:#94a3b8">(${escHtml(it.victim_name || it.victim_champ)})</span></span>${fbBadge}</div>${asstHtml}</div>`;\n    }\n    const tagHtml = it.tag ? `<span class="tl-tip-tag">${escHtml(it.tag)}</span>` : \'\';\n    let vis = `<span class="tl-tip-dot" style="background:${it.color}"></span>`;\n    if (it.kind === \'ban\' && it.cid) {\n      const src = champIcon(it.cid);\n      if (src) vis = `<span class="tl-tip-ico ban"><img src="${src}" alt="" /></span>`;\n    } else if (it.kind === \'pick\' && it.cid) {\n      const src = champIcon(it.cid);\n      if (src) vis = `<span class="tl-tip-ico pick ${it.side || \'\'}"><img src="${src}" alt="" /></span>`;\n    } else if (it.kind === \'swap\' && it.cid) {\n      const fromSrc = champIcon(it.fromCid);\n      const toSrc = champIcon(it.cid);\n      if (fromSrc && toSrc) {\n        vis = `<span class="tl-tip-swap"><span class="tl-tip-ico pick ${it.side || \'\'}"><img src="${fromSrc}" alt="" /></span><span class="tl-tip-arr">⇄</span><span class="tl-tip-ico pick ${it.side || \'\'}"><img src="${toSrc}" alt="" /></span></span>`;\n      } else if (toSrc) {\n        vis = `<span class="tl-tip-swap"><span class="tl-tip-arr">⇄</span><span class="tl-tip-ico pick ${it.side || \'\'}"><img src="${toSrc}" alt="" /></span></span>`;\n      }\n    }\n    return `<div class="tl-tip-row">${vis}<span class="tl-tip-t">${escHtml(it.time)}</span>${tagHtml}<span class="tl-tip-lbl">${escHtml(it.label)}</span></div>`;\n  }).join(\'\');\n  tlTip.innerHTML = `<div class="tl-tip-hdr">${hdr}</div>${rows}`;\n  tlTip.classList.add(\'show\');\n  moveTlTip(e);\n}\nfunction moveTlTip(e) {\n  if (!tlTip.classList.contains(\'show\')) return;\n  const rect = tlTip.getBoundingClientRect();\n  let x = e.clientX + 14;\n  let y = e.clientY - rect.height - 14;\n  if (x + rect.width > window.innerWidth - 10) x = e.clientX - rect.width - 14;\n  if (x < 10) x = 10;\n  if (y < 10) y = e.clientY + 16;\n  tlTip.style.left = x + \'px\';\n  tlTip.style.top = y + \'px\';\n}\nfunction hideTlTip() { tlTip.classList.remove(\'show\'); }\n\nfunction positionHudTip(x, y) {\n  if (!hudTip || !hudTip.classList.contains(\'show\')) return;\n  const rect = hudTip.getBoundingClientRect();\n  let left = x + 14;\n  let top = y - rect.height - 12;\n  if (left + rect.width > window.innerWidth - 10) left = x - rect.width - 14;\n  if (left < 10) left = 10;\n  if (top < 10) top = y + 16;\n  if (top + rect.height > window.innerHeight - 10) top = Math.max(10, window.innerHeight - rect.height - 10);\n  hudTip.style.left = left + \'px\';\n  hudTip.style.top = top + \'px\';\n}\n\nfunction hideHudTip() {\n  hudHover = null;\n  if (hudTip) hudTip.classList.remove(\'show\');\n}\n\nfunction renderHudTipContent() {\n  if (!hudHover || !hudTip) return;\n  if (hudHover.kind === \'item\') {\n    const iid = hudHover.iid;\n    const d = (D.item_details && D.item_details[iid]) || null;\n    const nm = (d && d.n) || (D.item_names && D.item_names[iid]) || iid;\n    const src = (D.item_icons && D.item_icons[iid]) || \'\';\n    const slot = hudHover.slot || \'item\';\n    const slotBadge = slot === \'quest\' ? \'<span class="ht-slot quest">Role Quest</span>\' : (slot === \'trinket\' ? \'<span class="ht-slot">Trinket</span>\' : \'\');\n    const buyVal = d && d.buy != null ? Number(d.buy) : 0;\n    const sellVal = d && d.sell != null ? Number(d.sell) : 0;\n    const purch = d ? Boolean(d.purch) : true;\n    const buyTxt = buyVal > 0 ? (purch ? `${buyVal.toLocaleString()}g` : `${buyVal.toLocaleString()}g (Rune / Quest)`) : \'Free\';\n    const sellTxt = sellVal > 0 ? `${sellVal.toLocaleString()}g` : \'Cannot sell\';\n    const subHtml = (d && d.sub) ? `<div class="ht-sub">${escHtml(d.sub)}</div>` : \'\';\n    let statsHtml = \'\';\n    if (d && Array.isArray(d.st) && d.st.length) {\n      const lines = d.st.map(ln => {\n        const sLn = String(ln || \'\').trim();\n        const c0 = sLn.charAt(0);\n        const pref = (c0 >= \'0\' && c0 <= \'9\') ? \'+\' : \'\';\n        return `<div>${escHtml(pref + sLn)}</div>`;\n      }).join(\'\');\n      statsHtml = `<div class="ht-stats">${lines}</div>`;\n    }\n    let descHtml = \'\';\n    if (d && Array.isArray(d.bl) && d.bl.length) {\n      const parts = d.bl.map(pair => {\n        const k = pair[0];\n        const tx = pair[1];\n        const cls = k === \'p\' ? \'ht-p\' : (k === \'a\' ? \'ht-a\' : (k === \'r\' ? \'ht-r\' : \'ht-t\'));\n        return `<div class="${cls}">${escHtml(tx)}</div>`;\n      }).join(\'\');\n      descHtml = `<div class="ht-desc">${parts}</div>`;\n    }\n    const icoHtml = src ? `<img class="ht-iico ${escHtml(slot)}" src="${src}" alt="${escHtml(nm)}" />` : \'\';\n    hudTip.innerHTML = `<div class="ht-ihdr">${icoHtml}<div class="ht-imeta"><div class="ht-iname">${escHtml(nm)}</div><div class="ht-gold"><span class="ht-buy">Buy: ${escHtml(buyTxt)}</span><span class="ht-sell">&bull; Sell: ${escHtml(sellTxt)}</span>${slotBadge}</div></div></div>${subHtml}${statsHtml}${descHtml}`;\n    return;\n  }\n  if (hudHover.kind === \'bar\') {\n    const s = lastRenderedSample;\n    if (!s || !s.p || !s.p[hudHover.idx] || !D.meta.roster || !D.meta.roster[hudHover.idx]) {\n      hideHudTip();\n      return;\n    }\n    const p = s.p[hudHover.idx];\n    const r = D.meta.roster[hudHover.idx];\n    const isSel = Boolean(s.sel && s.sel.c === r.champion_id);\n    const hpPct = Math.max(0, Math.min(100, Math.round((p.hp ?? 0) * 100)));\n    const xpPct = Math.max(0, Math.min(100, Math.round((p.xp ?? 0) * 100)));\n    const rt = p.rt || \'mana\';\n    const rc = p.rc || \'blue\';\n    const isEmptyRes = rt === \'none\' || rt === \'other\';\n    const mpPct = isEmptyRes ? 0 : Math.max(0, Math.min(100, Math.round((p.mp ?? 0) * 100)));\n    const resName = rt === \'energy\' ? \'Energy\' : (rt === \'rage\' ? \'Rage\' : (rt === \'flow\' ? \'Flow\' : (rt === \'none\' ? \'No Resource\' : (rt === \'other\' ? \'Resource\' : \'Mana\'))));\n    const resCls = rt === \'energy\' ? \'energy\' : (rt === \'rage\' ? (rc === \'red\' ? \'rage-red\' : (rc === \'yellow\' ? \'rage-yellow\' : \'rage-white\')) : (rt === \'flow\' ? \'flow\' : (isEmptyRes ? \'none\' : \'mana\')));\n    const resDot = rt === \'energy\' ? \'#facc15\' : (rt === \'rage\' ? (rc === \'red\' ? \'#f97316\' : (rc === \'yellow\' ? \'#facc15\' : \'#f8fafc\')) : (rt === \'flow\' ? \'#cbd5e1\' : (isEmptyRes ? \'#475569\' : \'#38bdf8\')));\n    const hpExact = (isSel && s.sel.hp && s.sel.hp[0] != null && s.sel.hp[1] != null) ? `<small>${escHtml(s.sel.hp[0])} / ${escHtml(s.sel.hp[1])}</small>` : \'\';\n    const mpExact = (!isEmptyRes && isSel && s.sel.res && s.sel.res[1] != null && s.sel.res[2] != null) ? `<small>${escHtml(s.sel.res[1])} / ${escHtml(s.sel.res[2])}</small>` : \'\';\n    const mpTxt = rt === \'none\' ? \'—\' : (rt === \'other\' ? \'N/A\' : `${mpPct}%`);\n    const cSrc = (D.icons && D.icons[r.champion_id]) || \'\';\n    const cIco = cSrc ? `<img src="${cSrc}" alt="${escHtml(r.champion_id)}" />` : \'\';\n    const mkRow = (key, label, dotCol, valHtml, pct, fillCls, empty) => `<div class="ht-vrow ${hudHover.bar === key ? \'hl\' : \'\'}"><div class="ht-vtop"><span class="ht-vlbl"><span class="ht-vdot" style="background:${dotCol}"></span>${escHtml(label)}</span><span class="ht-vval">${valHtml}</span></div><div class="ht-vbar ${empty ? \'empty\' : \'\'}"><div class="bfill ${escHtml(fillCls)}" style="width:${pct}%"></div></div></div>`;\n    hudTip.innerHTML = `<div class="ht-vhdr">${cIco}<div><span class="ht-vname">${escHtml(r.name)}</span><span class="ht-vchamp">${escHtml(champName(r.champion_id))}</span></div><span class="ht-vlv">Lv ${escHtml(p.lv ?? \'?\')}</span></div><div class="ht-vrows">${mkRow(\'hp\', \'Health\', \'#22c55e\', `${hpPct}%${hpExact}`, hpPct, \'hp\', false)}${mkRow(\'mp\', resName, resDot, `${mpTxt}${mpExact}`, mpPct, resCls, isEmptyRes)}${mkRow(\'xp\', \'Experience\', \'#a855f7\', `${xpPct}%`, xpPct, \'xp\', false)}</div>`;\n  }\n}\n\nrosterBox.addEventListener(\'mousemove\', (e) => {\n  const el = e.target && e.target.closest ? e.target.closest(\'[data-item-id], [data-bar-idx]\') : null;\n  if (!el) {\n    hideHudTip();\n    return;\n  }\n  hudLastPos = { x: e.clientX, y: e.clientY };\n  if (el.dataset.itemId) {\n    hudHover = { kind: \'item\', iid: el.dataset.itemId, slot: el.dataset.itemSlot || \'item\' };\n  } else {\n    hudHover = { kind: \'bar\', idx: Number(el.dataset.barIdx), bar: el.dataset.barKind || \'hp\' };\n  }\n  renderHudTipContent();\n  hudTip.classList.add(\'show\');\n  positionHudTip(e.clientX, e.clientY);\n});\nrosterBox.addEventListener(\'mouseleave\', hideHudTip);\n\nfunction clusterMarkers(items, pctGap) {\n  if (!items.length) return [];\n  const sorted = items.slice().sort((a, b) => a.pct - b.pct);\n  const groups = [];\n  for (const it of sorted) {\n    const last = groups[groups.length - 1];\n    if (last && (it.pct - last.maxPct) <= pctGap) {\n      last.items.push(it);\n      last.maxPct = Math.max(last.maxPct, it.pct);\n      last.pct = last.items.reduce((s, x) => s + x.pct, 0) / last.items.length;\n    } else {\n      groups.push({ pct: it.pct, maxPct: it.pct, items: [it] });\n    }\n  }\n  return groups;\n}\n\nfunction findDraftSnap(t) {\n  const arr = (D.draft && D.draft.timeline) || [];\n  if (!arr.length) return null;\n  let lo = 0, hi = arr.length - 1;\n  while (lo < hi) {\n    const mid = (lo + hi + 1) >> 1;\n    if (arr[mid].t_sec <= t + 0.05) lo = mid; else hi = mid - 1;\n  }\n  return arr[lo];\n}\n\nfunction renderDraft(t) {\n  const dr = D.draft;\n  if (!dr) {\n    draftHead.innerHTML = `<div class="d-side"><div class="t-tag" style="color:var(--bl)">${D.meta.blue_team}</div></div><div class="t-mid"><div class="clk" style="color:#93c5fd">PICK PHASE</div></div><div class="d-side r"><div class="t-tag" style="color:var(--rd)">${D.meta.red_team}</div></div>`;\n    draftBans.innerHTML = \'\';\n    draftPicks.innerHTML = \'\';\n    draftNote.innerHTML = `<span>No draft_feed.json found next to this video. Auto-switches to Game Mode at ${hms(GAME_START_SEC)}.</span><span style="color:var(--gd);font-weight:700">${hms(t)}</span>`;\n    return;\n  }\n  const snap = findDraftSnap(t);\n  const bs = dr.blue_side, rs = dr.red_side;\n  const inSep = t >= PICK_END_SEC;\n  const phaseTxt = inSep ? \'DRAFT COMPLETE\' : ((snap && snap.phase) ? snap.phase.toUpperCase() + \' PHASE\' : \'PICK PHASE\');\n  draftHead.innerHTML = `\n    <div class="d-side">\n      <div class="t-tag" style="color:var(--bl)">${bs.team}</div>\n      <div class="d-coach">Coach: ${bs.coach || \'—\'}</div>\n      <div class="d-order">${bs.pick_order || \'\'}</div>\n    </div>\n    <div class="t-mid">\n      <div class="score">${dr.series_score.blue} &ndash; ${dr.series_score.red}</div>\n      <div class="clk" style="color:${inSep ? \'#f5c451\' : \'#93c5fd\'}">${phaseTxt}</div>\n      <div class="t-stats">${dr.bo_format} &bull; Patch ${dr.patch}</div>\n    </div>\n    <div class="d-side r">\n      <div class="t-tag" style="color:var(--rd)">${rs.team}</div>\n      <div class="d-coach">Coach: ${rs.coach || \'—\'}</div>\n      <div class="d-order">${rs.pick_order || \'\'}</div>\n    </div>`;\n  const renderBans = (sideObj, snapArr) => sideObj.bans.map((b, i) => {\n    const snapCid = (!inSep && snapArr) ? snapArr[i] : null;\n    const cid = snapCid || (t >= b.locked_at_sec ? b.champion_id : null);\n    const title = cid ? `${champName(cid)} (banned ${hms(b.locked_at_sec)})` : `Ban ${b.slot}`;\n    return `<div class="ban-slot ${cid ? \'locked\' : \'\'}" title="${title}">${cid ? `<img src="${champIcon(cid)}" alt="${champName(cid)}" />` : b.slot}</div>`;\n  }).join(\'\');\n  draftBans.innerHTML = `<div class="ban-strip">${renderBans(bs, snap && snap.blue_bans)}</div><div class="d-role" style="color:var(--rd)">BANS</div><div class="ban-strip r">${renderBans(rs, snap && snap.red_bans)}</div>`;\n  let ph = \'\';\n  const roleNames = [\'TOP\', \'JGL\', \'MID\', \'BOT\', \'SUP\'];\n  for (let i = 0; i < 5; i++) {\n    const bp = bs.players[i], rp = rs.players[i];\n    const bCid = inSep ? bp.champion_id : (snap && snap.blue_picks ? snap.blue_picks[i] : null);\n    const rCid = inSep ? rp.champion_id : (snap && snap.red_picks ? snap.red_picks[i] : null);\n    const pcell = (side, p, cid) => `\n      <div class="d-pbox ${side}">\n        <div class="d-ico">${cid ? `<img src="${champIcon(cid)}" alt="${champName(cid)}" />` : \'?\'}</div>\n        <div>\n          <div class="d-name">${p.name}</div>\n          <div class="d-sub" style="color:${cid ? \'var(--tx)\' : \'var(--mu)\'}">${cid ? champName(cid) : \'Selecting...\'}</div>\n        </div>\n      </div>`;\n    ph += `<div class="d-row">${pcell(\'b\', bp, bCid)}<div class="d-role">${roleNames[i]}</div>${pcell(\'r\', rp, rCid)}</div>`;\n  }\n  draftPicks.innerHTML = ph;\n  draftNote.innerHTML = `<span>${inSep ? `Transitioning to Game ${D.meta.game} — switching to In-Game HUD at ${hms(GAME_START_SEC)}` : `Live Pick Phase View — auto-switches to Game Mode at ${hms(GAME_START_SEC)}`}</span><span style="color:var(--gd);font-weight:700">${hms(t)}</span>`;\n}\n\nconst OBJ_SVGS = {\n  dragon: \'<svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 2c-1.5 2-3.5 3.5-6 4 1 2 2.2 3.5 4 4.5-3 .3-5.5 1.8-7 4.5 2.5-.5 4.5-.2 6.2.8-.6 1.7-.7 3.7 0 6.2 1.2-1.8 2.2-3 2.8-3.6.6.6 1.6 1.8 2.8 3.6.7-2.5.6-4.5 0-6.2 1.7-1 3.7-1.3 6.2-.8-1.5-2.7-4-4.2-7-4.5 1.8-1 3-2.5 4-4.5-2.5-.5-4.5-2-6-4z"/></svg>\',\n  baron: \'<svg viewBox="0 0 24 24" fill="currentColor"><path d="M5 19l2-7L3 8l4-1 2-4 3 3 3-3 2 4 4 1-4 4 2 7-4-2-3 2-3-2-4 2zm4-8a1.2 1.2 0 100 2.4A1.2 1.2 0 009 11zm6 0a1.2 1.2 0 100 2.4 1.2 1.2 0 000-2.4z"/></svg>\',\n  tower: \'<svg viewBox="0 0 24 24" fill="currentColor"><path d="M5 3h3v3h2V3h4v3h2V3h3v6l-2 2v8l2 2H5l2-2v-8L5 9V3zm5 12h4v4h-4v-4z"/></svg>\',\n  grub: \'<svg viewBox="0 0 24 24" fill="currentColor"><circle cx="12" cy="12" r="6"/><circle cx="10" cy="10.5" r="1.3" fill="#0c1018"/><circle cx="14" cy="10.5" r="1.3" fill="#0c1018"/></svg>\',\n};\n\nfunction renderTimeline(curT) {\n  const H = 240;\n  const GOLD_TOP = 0, GOLD_BOT = 120, GOLD_MID = 60;\n  const KILL_BOT = 180;\n  const pxEnd = tToX(PICK_END_SEC);\n  const gxStart = tToX(GAME_START_SEC);\n  const pxEndPct = pxEnd / 10;\n  const gxStartPct = gxStart / 10;\n  const tToPct = (t) => Math.max(0.8, Math.min(99.2, tToX(t) / 10));\n\n  let svg = \'\';\n  let ov = \'\';\n  tlGroups = [];\n\n  svg += `<rect x="0" y="0" width="${pxEnd}" height="${H}" fill="#3b82f6" opacity="0.11" />`;\n  svg += `<line x1="0" y1="60" x2="${pxEnd}" y2="60" stroke="#334155" stroke-width="1" stroke-dasharray="3,4" opacity="0.55" />`;\n  svg += `<line x1="0" y1="120" x2="${pxEnd}" y2="120" stroke="#334155" stroke-width="1" stroke-dasharray="3,4" opacity="0.55" />`;\n  svg += `<line x1="0" y1="180" x2="${pxEnd}" y2="180" stroke="#334155" stroke-width="1" stroke-dasharray="3,4" opacity="0.55" />`;\n\n  svg += `<line x1="${gxStart}" y1="${GOLD_MID}" x2="1000" y2="${GOLD_MID}" stroke="#273247" stroke-width="1" stroke-dasharray="2,3" opacity="0.85" />`;\n  svg += `<line x1="${gxStart}" y1="${GOLD_BOT}" x2="1000" y2="${GOLD_BOT}" stroke="#273247" stroke-width="1.2" />`;\n  svg += `<line x1="${gxStart}" y1="${KILL_BOT}" x2="1000" y2="${KILL_BOT}" stroke="#273247" stroke-width="1.2" />`;\n\n  ov += `<div class="tl-sep-band" style="left:${pxEndPct.toFixed(2)}%;width:${Math.max(0.25, gxStartPct - pxEndPct).toFixed(2)}%"></div>`;\n  ov += `<div class="tl-lbl pick-title" style="left:${(pxEndPct / 2).toFixed(2)}%">PICK PHASE</div>`;\n  ov += `<div class="tl-lbl lane" style="top:26.7%">SWAPS</div>`;\n  ov += `<div class="tl-lbl lane" style="top:51.7%">PICKS</div>`;\n  ov += `<div class="tl-lbl lane" style="top:76.7%">BANS</div>`;\n  ov += `<div class="tl-lbl lane" style="left:${(gxStartPct + 0.5).toFixed(2)}%;top:6px;color:#94a3b8">GOLD</div>`;\n  ov += `<div class="tl-lbl lane" style="left:${(gxStartPct + 0.5).toFixed(2)}%;top:52%;color:#94a3b8">KILLS</div>`;\n  ov += `<div class="tl-lbl lane" style="left:${(gxStartPct + 0.5).toFixed(2)}%;top:77%;color:#94a3b8">OBJECTIVES</div>`;\n\n  const sepIdx = tlGroups.push({\n    title: \'Phase Separator\',\n    items: [\n      { time: hms(PICK_END_SEC), tag: \'End\', label: \'Pick Phase Ends\', color: \'#93c5fd\' },\n      { time: hms(GAME_START_SEC), tag: \'Start\', label: `Game ${D.meta.game} Begins`, color: \'#22c55e\' },\n    ],\n  }) - 1;\n  ov += `<div class="tl-lbl sep" style="left:${(((pxEndPct + gxStartPct) / 2)).toFixed(2)}%" onclick="event.stopPropagation();vid.currentTime=${PICK_END_SEC};render()" onmouseenter="showTlTip(event,${sepIdx})" onmousemove="moveTlTip(event)" onmouseleave="hideTlTip()">PICK → GAME</div>`;\n\n  // 1) GOLD SUB-TIMELINE (50% height): Blue above zero, Red below zero (uses reconciled gold curve directly!)\n  const rawGd = D.gd_curve || [];\n  const gd = rawGd.filter(p => p && p[1] != null && Math.abs(p[1]) <= 30);\n  if (gd.length > 1) {\n    const maxG = Math.max(2, ...gd.map(p => Math.abs(p[1])));\n    const midFrac = (GOLD_MID / H) * 100;\n    svg += `<defs>\n      <linearGradient id="gdLineGrad" x1="0" y1="0" x2="0" y2="${H}" gradientUnits="userSpaceOnUse">\n        <stop offset="0%" stop-color="#3b82f6" />\n        <stop offset="${midFrac.toFixed(2)}%" stop-color="#3b82f6" />\n        <stop offset="${(midFrac + 0.01).toFixed(2)}%" stop-color="#ef4444" />\n        <stop offset="100%" stop-color="#ef4444" />\n      </linearGradient>\n      <linearGradient id="gdFillGrad" x1="0" y1="0" x2="0" y2="${H}" gradientUnits="userSpaceOnUse">\n        <stop offset="0%" stop-color="#3b82f6" stop-opacity="0.30" />\n        <stop offset="${midFrac.toFixed(2)}%" stop-color="#3b82f6" stop-opacity="0.06" />\n        <stop offset="${(midFrac + 0.01).toFixed(2)}%" stop-color="#ef4444" stop-opacity="0.06" />\n        <stop offset="100%" stop-color="#ef4444" stop-opacity="0.30" />\n      </linearGradient>\n    </defs>`;\n    const coords = gd.map(p => [tToX(p[0]), GOLD_MID - (p[1] / maxG) * 48]);\n    const pts = coords.map(c => `${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(\' \');\n    const areaPts = `${coords[0][0].toFixed(1)},${GOLD_MID} ${pts} ${coords[coords.length - 1][0].toFixed(1)},${GOLD_MID}`;\n    svg += `<polygon points="${areaPts}" fill="url(#gdFillGrad)" />`;\n    svg += `<polyline fill="none" stroke="url(#gdLineGrad)" stroke-width="2" points="${pts}" opacity="0.96" />`;\n    ov += `<div class="tl-lbl gd" style="left:${(gxStartPct + 3.4).toFixed(2)}%;top:6px;color:#60a5fa">+${maxG.toFixed(0)}K ${D.meta.blue_team}</div>`;\n    ov += `<div class="tl-lbl gd" style="left:${(gxStartPct + 3.4).toFixed(2)}%;top:42%;color:#f87171">+${maxG.toFixed(0)}K ${D.meta.red_team}</div>`;\n  }\n\n  const pushGroup = (title, g, cls, yPx, innerHtml, styleExtra = \'\') => {\n    const idx = tlGroups.push({ title, items: g.items }) - 1;\n    const seekT = g.items[0].t;\n    const badge = g.items.length > 1 ? `<span class="cnt">${g.items.length}</span>` : \'\';\n    ov += `<div class="tl-mk ${cls}" style="left:${g.pct.toFixed(2)}%;top:${((yPx / H) * 100).toFixed(2)}%;${styleExtra}" onclick="event.stopPropagation();vid.currentTime=${seekT};render()" onmouseenter="showTlTip(event,${idx})" onmousemove="moveTlTip(event)" onmouseleave="hideTlTip()">${innerHtml}${badge}</div>`;\n  };\n\n  // Pick Phase markers (clustered per lane)\n  const draftEvs = (D.draft && D.draft.events) || [];\n  const laneBuckets = { ban_b: [], ban_r: [], pick_b: [], pick_r: [], swap: [] };\n  for (const dev of draftEvs) {\n    const pct = tToPct(dev.t_sec);\n    const side = dev.side === \'red\' ? \'red\' : \'blue\';\n    const team = side === \'blue\' ? D.meta.blue_team : D.meta.red_team;\n    const col = side === \'blue\' ? \'#60a5fa\' : \'#f87171\';\n    if (dev.type === \'ban_locked\') {\n      laneBuckets[side === \'blue\' ? \'ban_b\' : \'ban_r\'].push({ pct, t: dev.t_sec, time: dev.t_hms, tag: team, label: `Ban: ${dev.champion_name || champName(dev.champion_id)}`, color: col, kind: \'ban\', side, cid: dev.champion_id });\n    } else if (dev.type === \'pick_locked\') {\n      laneBuckets[side === \'blue\' ? \'pick_b\' : \'pick_r\'].push({ pct, t: dev.t_sec, time: dev.t_hms, tag: team, label: `Pick: ${dev.champion_name || champName(dev.champion_id)}`, color: col, kind: \'pick\', side, cid: dev.champion_id });\n    } else if (dev.type === \'champion_swapped\') {\n      const fromLbl = dev.from_champion || \'\';\n      const toLbl = dev.champion_name || champName(dev.champion_id);\n      const who = dev.player ? `${dev.player}: ` : \'\';\n      laneBuckets.swap.push({ pct, t: dev.t_sec, time: dev.t_hms, tag: team, label: fromLbl ? `${who}${fromLbl} → ${toLbl}` : `${who}${toLbl}`, color: \'#c084fc\', kind: \'swap\', side, fromCid: fromLbl, cid: dev.champion_id });\n    }\n  }\n  for (const g of clusterMarkers(laneBuckets.ban_b, 1.1)) pushGroup(\'Ban\', g, \'ban blue\', 200, \'✕\');\n  for (const g of clusterMarkers(laneBuckets.ban_r, 1.1)) pushGroup(\'Ban\', g, \'ban red\', 220, \'✕\');\n  for (const g of clusterMarkers(laneBuckets.pick_b, 1.1)) pushGroup(\'Pick\', g, \'pick blue\', 140, \'\');\n  for (const g of clusterMarkers(laneBuckets.pick_r, 1.1)) pushGroup(\'Pick\', g, \'pick red\', 160, \'\');\n  for (const g of clusterMarkers(laneBuckets.swap, 1.8)) pushGroup(\'Swap\', g, \'swap\', 90, \'⇄\');\n\n  // 2) KILLS (blue top-left, red top-right) & 3) OBJECTIVES (per-team clustered: blue top, neutral mid, red bottom)\n  const evs = (D.events || []).filter(matchFilter);\n  const killB = [], killR = [];\n  const objBuckets = {\n    dragon_blue: [], dragon_red: [], dragon_neutral: [],\n    elder_blue: [], elder_red: [], elder_neutral: [],\n    baron_blue: [], baron_red: [], baron_neutral: [],\n    grub_blue: [], grub_red: [], grub_neutral: [],\n    tower_blue: [], tower_red: [], tower_neutral: [],\n  };\n  for (const ev of evs) {\n    const pct = tToPct(ev.t_sec);\n    const side = ev.side === \'blue\' ? \'blue\' : (ev.side === \'red\' ? \'red\' : \'neutral\');\n    const col = side === \'blue\' ? \'#3b82f6\' : (side === \'red\' ? \'#ef4444\' : \'#a855f7\');\n    const rec = { pct, t: Math.max(0, ev.t_sec - 3), time: clkFmt(ev.game_clock_sec), tag: ev.type.toUpperCase(), label: ev.label, color: col, side, team: ev.team, evType: ev.type, killer: ev.killer, killer_champ: ev.killer_champ, killer_name: ev.killer_name, victim: ev.victim, victim_champ: ev.victim_champ, victim_name: ev.victim_name, assists: ev.assists || [], first_blood: Boolean(ev.first_blood), kill_feed_verified: Boolean(ev.kill_feed_verified), game_clock_sec: ev.game_clock_sec, end_t_sec: ev.end_t_sec, end_game_clock_sec: ev.end_game_clock_sec, duration_sec: ev.duration_sec, ended_by_game_end: Boolean(ev.ended_by_game_end), gold_diff_delta_k: ev.gold_diff_delta_k };\n    if (ev.type === \'kill\') (side === \'blue\' ? killB : killR).push(rec);\n    else if (objBuckets[`${ev.type}_${side}`]) objBuckets[`${ev.type}_${side}`].push(rec);\n  }\n  const KILL_SVG = \'<svg viewBox="0 0 24 24" fill="currentColor"><path d="M21 3l-2.5.5-9.8 9.8-2.2-2.2-1.4 1.4 1.8 1.8L3 18.2 5.8 21l3.9-3.9 1.8 1.8 1.4-1.4-2.2-2.2 9.8-9.8L21 3z"/></svg>\';\n  for (const g of clusterMarkers(killB, 1.4)) pushGroup(\'Kill\', g, \'spade blue\', 142, KILL_SVG);\n  for (const g of clusterMarkers(killR, 1.4)) pushGroup(\'Kill\', g, \'spade red\', 164, KILL_SVG);\n  const objY = { blue: 200, neutral: 211, red: 222 };\n  for (const ev of evs) {\n    if ((ev.type === \'baron\' || ev.type === \'elder\') && ev.end_t_sec != null && ev.end_t_sec > ev.t_sec) {\n      const bSide = ev.side === \'blue\' ? \'blue\' : \'red\';\n      const bCol = bSide === \'blue\' ? \'#3b82f6\' : \'#ef4444\';\n      const lPct = tToPct(ev.t_sec);\n      const rPct = tToPct(ev.end_t_sec);\n      const wPct = Math.max(0.35, rPct - lPct);\n      const isEl = ev.type === \'elder\';\n      const spanCls = isEl ? \'tl-elder-span\' : \'tl-baron-span\';\n      const yPos = isEl ? (objY[bSide] + 5) : objY[bSide];\n      const bIdx = tlGroups.push({ title: isEl ? \'Elder Dragon Buff\' : \'Baron Powerplay\', items: [{ t: Math.max(0, ev.t_sec - 3), time: clkFmt(ev.game_clock_sec), tag: isEl ? \'ELDER\' : \'BARON\', label: ev.label, color: bCol, side: bSide, team: ev.team, evType: ev.type, game_clock_sec: ev.game_clock_sec, end_t_sec: ev.end_t_sec, end_game_clock_sec: ev.end_game_clock_sec, duration_sec: ev.duration_sec, ended_by_game_end: Boolean(ev.ended_by_game_end), gold_diff_delta_k: ev.gold_diff_delta_k }] }) - 1;\n      ov += `<div class="${spanCls} ${bSide}" style="left:${lPct.toFixed(2)}%;width:${wPct.toFixed(2)}%;top:${((yPos / H) * 100).toFixed(2)}%" onclick="event.stopPropagation();vid.currentTime=${Math.max(0, ev.t_sec - 3)};render()" onmouseenter="showTlTip(event,${bIdx})" onmousemove="moveTlTip(event)" onmouseleave="hideTlTip()"></div>`;\n    }\n  }\n  const objMeta = [[\'dragon\', \'Dragon\', OBJ_SVGS.dragon, 1.6], [\'elder\', \'Elder\', OBJ_SVGS.dragon, 1.6], [\'baron\', \'Baron\', OBJ_SVGS.baron, 1.6], [\'grub\', \'Voidgrub\', OBJ_SVGS.grub, 1.6], [\'tower\', \'Tower\', OBJ_SVGS.tower, 1.5]];\n  for (const [key, title, svgIco, gap] of objMeta) {\n    for (const side of [\'blue\', \'neutral\', \'red\']) {\n      for (const g of clusterMarkers(objBuckets[`${key}_${side}`], gap)) pushGroup(title, g, `obj ${side}${key === \'baron\' ? \' baron\' : (key === \'elder\' ? \' elder\' : \'\')}`, objY[side], svgIco);\n    }\n  }\n\n  ov += `<div class="tl-playhead" style="left:${tToPct(curT).toFixed(2)}%"></div>`;\n\n  // HUD MODES sub-timeline (merged adjacent intervals)\n  const mergeIv = (arr, gap = 2.0) => {\n    if (!arr || !arr.length) return [];\n    const s = arr.slice().sort((x, y) => x[0] - y[0]);\n    const out = [[s[0][0], s[0][1]]];\n    for (let i = 1; i < s.length; i++) {\n      const last = out[out.length - 1];\n      if (s[i][0] <= last[1] + gap) last[1] = Math.max(last[1], s[i][1]);\n      else out.push([s[i][0], s[i][1]]);\n    }\n    return out;\n  };\n  let sub = \'<span class="tl-sub-lbl">HUD MODES</span>\';\n  sub += `<div class="tl-sub-seg pick" style="left:0;width:${pxEndPct.toFixed(2)}%"></div>`;\n  sub += `<div class="tl-sub-seg sep" style="left:${pxEndPct.toFixed(2)}%;width:${Math.max(0.25, gxStartPct - pxEndPct).toFixed(2)}%"></div>`;\n  for (const [a, b] of mergeIv(D.tf_intervals, 2.0)) {\n    const l = tToX(a) / 10, w = Math.max(0.22, (tToX(b) - tToX(a)) / 10);\n    const idx = tlGroups.push({ title: \'HUD Mode\', items: [{ time: `${hms(a)} → ${hms(b)}`, tag: \'TF\', label: `Teamfight HUD (${Math.round(b - a)}s)`, color: \'#22d3ee\' }] }) - 1;\n    sub += `<div class="tl-sub-seg tf" style="left:${l.toFixed(2)}%;width:${w.toFixed(2)}%" onclick="event.stopPropagation();vid.currentTime=${a};render()" onmouseenter="showTlTip(event,${idx})" onmousemove="moveTlTip(event)" onmouseleave="hideTlTip()"></div>`;\n  }\n  for (const [a, b] of mergeIv(D.meta.replay_intervals_sec, 2.0)) {\n    const l = tToX(a) / 10, w = Math.max(0.22, (tToX(b) - tToX(a)) / 10);\n    const idx = tlGroups.push({ title: \'HUD Mode\', items: [{ time: `${hms(a)} → ${hms(b)}`, tag: \'RP\', label: `Replay (${Math.round(b - a)}s)`, color: \'#94a3b8\' }] }) - 1;\n    sub += `<div class="tl-sub-seg rp" style="left:${l.toFixed(2)}%;width:${w.toFixed(2)}%" onclick="event.stopPropagation();vid.currentTime=${a};render()" onmouseenter="showTlTip(event,${idx})" onmousemove="moveTlTip(event)" onmouseleave="hideTlTip()"></div>`;\n  }\n  sub += `<div class="tl-sub-head" style="left:${tToPct(curT).toFixed(2)}%"></div>`;\n\n  tlSvg.innerHTML = svg;\n  tlLayer.innerHTML = ov;\n  tlSub.innerHTML = sub;\n\n  const sepChip = `<button class="ev-chip neutral ${curT >= PICK_END_SEC && curT < GAME_START_SEC ? \'active\' : \'\'}" data-t="${PICK_END_SEC}" style="border-left-color:var(--gd)"><span class="et">${hms(PICK_END_SEC)} → ${hms(GAME_START_SEC)}</span><span>⚡ Pick End / Game Start</span></button>`;\n  if (curT < GAME_START_SEC && D.draft && D.draft.events) {\n    evFeed.innerHTML = sepChip + D.draft.events.map(ev => {\n      const active = Math.abs(curT - ev.t_sec) <= 3.0 ? \'active\' : \'\';\n      const side = ev.side || \'neutral\';\n      const icon = ev.type === \'ban_locked\' ? \'🚫\' : (ev.type === \'pick_locked\' ? \'✅\' : (ev.type === \'champion_swapped\' ? \'🔄\' : \'🏁\'));\n      const lbl = ev.type === \'draft_complete\' ? \'Draft Complete\'\n        : ev.type === \'ban_locked\' ? `${side === \'blue\' ? D.meta.blue_team : D.meta.red_team} Ban: ${ev.champion_name || champName(ev.champion_id)}`\n        : ev.type === \'pick_locked\' ? `${side === \'blue\' ? D.meta.blue_team : D.meta.red_team} Pick: ${ev.champion_name || champName(ev.champion_id)}`\n        : `${side === \'blue\' ? D.meta.blue_team : D.meta.red_team} Swap`;\n      return `<button class="ev-chip ${side} ${active}" data-t="${ev.t_sec}"><span class="et">${ev.t_hms}</span><span>${icon} ${lbl}</span></button>`;\n    }).join(\'\');\n  } else {\n    evFeed.innerHTML = sepChip + evs.map(ev => {\n      const active = Math.abs(curT - ev.t_sec) <= 4.0 ? \'active\' : \'\';\n      const icon = ev.type === \'dragon\' ? \'🐉\' : (ev.type === \'elder\' ? \'💎\' : (ev.type === \'baron\' ? \'👾\' : (ev.type === \'tower\' ? \'🗼\' : (ev.type === \'grub\' ? \'🟣\' : (ev.first_blood ? \'🩸\' : \'⚔️\')))));\n      let chipLbl = ev.label;\n      let chipTitle = ev.label;\n      if (ev.type === \'kill\' && ev.kill_feed_verified) {\n        chipLbl = `${ev.killer} → ${ev.victim}`;\n        const aNames = (ev.assists || []).map(a => a.player).join(\', \');\n        chipTitle = `${ev.killer} (${ev.killer_name || ev.killer_champ}) killed ${ev.victim} (${ev.victim_name || ev.victim_champ})${aNames ? \' | Assists: \' + aNames : \'\'}${ev.first_blood ? \' [FIRST BLOOD]\' : \'\'}`;\n      } else if ((ev.type === \'baron\' || ev.type === \'elder\') && ev.duration_sec != null) {\n        const gdPart = ev.gold_diff_delta_k != null ? `, ${ev.gold_diff_delta_k>=0?\'+\':\'\'}${ev.gold_diff_delta_k.toFixed(1)}K` : \'\';\n        chipLbl = `${ev.label} (${durShort(ev.duration_sec)}${gdPart})`;\n        chipTitle = `${ev.label} ${clkFmt(ev.game_clock_sec)} → ${clkFmt(ev.end_game_clock_sec)} (${durFmt(ev.duration_sec)})${ev.ended_by_game_end ? \' [Game End]\' : \'\'}${gdPart ? \' | Gold swing: \' + gdPart.slice(2) : \'\'}`;\n      }\n      return `<button class="ev-chip ${ev.side} ${active}" data-t="${Math.max(0, ev.t_sec - 3)}" title="${escHtml(chipTitle)}"><span class="et">${clkFmt(ev.game_clock_sec)}</span><span>${icon} ${escHtml(chipLbl)}</span></button>`;\n    }).join(\'\');\n  }\n  evFeed.querySelectorAll(\'.ev-chip\').forEach(btn => {\n    btn.addEventListener(\'click\', () => { vid.currentTime = Number(btn.dataset.t); render(); });\n  });\n}\n\nphaseBar.addEventListener(\'click\', (e) => {\n  const rect = phaseBar.getBoundingClientRect();\n  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));\n  vid.currentTime = frac * (vid.duration || VID_END_SEC);\n  render();\n});\ntlCanvas.addEventListener(\'click\', (e) => {\n  const rect = tlCanvas.getBoundingClientRect();\n  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));\n  vid.currentTime = frac * VID_END_SEC;\n  render();\n});\ntlCanvas.addEventListener(\'mousemove\', (e) => {\n  if (e.target && e.target.closest && e.target.closest(\'.tl-mk, .tl-lbl.sep, .tl-baron-span, .tl-elder-span\')) return;\n  const rect = tlCanvas.getBoundingClientRect();\n  const relY = e.clientY - rect.top;\n  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));\n  const t = frac * VID_END_SEC;\n  if (relY < 0 || relY > rect.height * 0.5 || t < GAME_START_SEC) { hideTlTip(); return; }\n  const gdArr = (D.gd_curve || []).filter(p => p && p[1] != null && Math.abs(p[1]) <= 30);\n  if (!gdArr.length) return;\n  let best = gdArr[0], bestDist = Math.abs(gdArr[0][0] - t);\n  for (let i = 1; i < gdArr.length; i++) {\n    const dist = Math.abs(gdArr[i][0] - t);\n    if (dist < bestDist) { bestDist = dist; best = gdArr[i]; }\n  }\n  const s = findSample(best[0]);\n  const gVal = best[1];\n  const clk = (s && s.clk != null) ? clkFmt(s.clk) : hms(best[0]);\n  const col = gVal > 0 ? \'#3b82f6\' : (gVal < 0 ? \'#ef4444\' : \'#94a3b8\');\n  const team = gVal > 0 ? D.meta.blue_team : (gVal < 0 ? D.meta.red_team : \'EVEN\');\n  const gdTxt = gVal === 0 ? \'Even (0.0K)\' : `+${Math.abs(gVal).toFixed(1)}K ${team}`;\n  tlTip.innerHTML = `<div class="tl-tip-hdr">Gold Difference</div><div class="tl-tip-row"><span class="tl-tip-dot" style="background:${col}"></span><span class="tl-tip-t">${clk}</span><span class="tl-tip-tag">${team}</span><span class="tl-tip-lbl" style="color:${col}">${gdTxt}</span></div>`;\n  tlTip.classList.add(\'show\');\n  moveTlTip(e);\n});\ntlCanvas.addEventListener(\'mouseleave\', hideTlTip);\ntlSub.addEventListener(\'click\', (e) => {\n  const rect = tlSub.getBoundingClientRect();\n  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));\n  vid.currentTime = frac * VID_END_SEC;\n  render();\n});\ntlFilters.querySelectorAll(\'.fbtn\').forEach(btn => {\n  btn.addEventListener(\'click\', () => {\n    activeFilter = btn.dataset.f;\n    tlFilters.querySelectorAll(\'.fbtn\').forEach(b => b.classList.toggle(\'active\', b === btn));\n    render();\n  });\n});\n\nfunction findSample(t) {\n  const arr = D.samples;\n  if (!arr.length) return null;\n  let lo = 0, hi = arr.length - 1;\n  while (lo < hi) {\n    const mid = (lo + hi + 1) >> 1;\n    if (arr[mid].t <= t + 0.05) lo = mid; else hi = mid - 1;\n  }\n  return arr[lo];\n}\n\nfunction render() {\n  const t = Number.isFinite(vid.currentTime) ? vid.currentTime : 0;\n  const ps = phaseState(t);\n  vTime.textContent = \'Video: \' + hms(t) + \' (\' + t.toFixed(1) + \'s)\';\n  phaseOverlay.className = \'phase-overlay \' + ps.cls;\n  phaseOverlay.textContent = ps.label;\n  phaseBadge.textContent = \'PHASE: \' + ps.label;\n  phaseBadge.style.color = ps.cls === \'sep\' ? \'#f5c451\' : (ps.cls === \'pick\' ? \'#93c5fd\' : \'#86efac\');\n  renderPhaseBar(t);\n\n  const isDraftView = t < GAME_START_SEC;\n  draftCard.classList.toggle(\'hidden\', !isDraftView);\n  topScoreCard.classList.toggle(\'hidden\', isDraftView);\n  mapCard.classList.toggle(\'hidden\', isDraftView);\n  gameDeck.classList.toggle(\'hidden\', isDraftView);\n  if (isDraftView) {\n    applyVideoMapZoom(null, true);\n    lastRenderedSample = null;\n    hideHudTip();\n    modeBadge.textContent = t < PICK_END_SEC ? \'VIEW: PICK PHASE\' : \'VIEW: TRANSITION\';\n    modeBadge.style.color = t < PICK_END_SEC ? \'#93c5fd\' : \'#f5c451\';\n    renderDraft(t);\n    renderTimeline(t);\n    return;\n  }\n\n  const s = findSample(t);\n  if (!s) { applyVideoMapZoom(null, false); lastRenderedSample = null; hideHudTip(); return; }\n  applyVideoMapZoom(s, false);\n  lastRenderedSample = s;\n  modeBadge.textContent = \'HUD: \' + s.m.toUpperCase();\n  modeBadge.style.color = s.m === \'replay\' ? \'#f87171\' : (s.m === \'teamfight\' ? \'#f5c451\' : \'#22c55e\');\n\n  const gdStr = s.gd == null ? \'\' : (s.gd > 0 ? `+${s.gd}K Blue` : (s.gd < 0 ? `+${Math.abs(s.gd)}K Red` : \'Even\'));\n  topHud.innerHTML = `\n    <div class="t-side">\n      <div class="t-tag" style="color:var(--bl)">${escHtml(D.meta.blue_team)}</div>\n      <div class="t-stats">Gold ${s.bg ?? \'?\'}K &bull; Towers ${s.bt ?? \'?\'} &bull; Grubs ${s.bgr ?? \'?\'}</div>\n      <div class="t-stats">Dragons: ${escHtml(s.bd || \'none\')}</div>\n    </div>\n    <div class="t-mid">\n      <div class="score">${s.bk ?? \'-\'} &ndash; ${s.rk ?? \'-\'}</div>\n      <div class="clk">${clkFmt(s.clk)}</div>\n      <div class="t-stats">${gdStr}</div>\n    </div>\n    <div class="t-side r">\n      <div class="t-tag" style="color:var(--rd)">${escHtml(D.meta.red_team)}</div>\n      <div class="t-stats">Gold ${s.rg ?? \'?\'}K &bull; Towers ${s.rt ?? \'?\'} &bull; Grubs ${s.rgr ?? \'?\'}</div>\n      <div class="t-stats">Dragons: ${escHtml(s.rd || \'none\')}</div>\n    </div>`;\n\n  const [ot, oup, otm, dt, dup, dtm] = s.obj || [];\n  const [bAct, eAct, eSec, eStk] = s.buff || [];\n  const capWord = (w) => w ? (w.charAt(0).toUpperCase() + w.slice(1)) : \'—\';\n  const topCls = ot === \'baron\' ? \'baron\' : \'\';\n  const topVal = ot ? (oup ? \'UP\' : (otm != null ? clkFmt(otm) : \'—\')) : \'—\';\n  const topDotCol = ot === \'baron\' ? \'#c084fc\' : (ot === \'herald\' ? \'#a855f7\' : \'#818cf8\');\n  const dragColors = { elder:\'#22d3ee\', ocean:\'#14b8a6\', chemtech:\'#84cc16\', hextech:\'#38bdf8\', cloud:\'#cbd5e1\', mountain:\'#d97706\', infernal:\'#ef4444\' };\n  const dragVal = dt ? (dup ? \'UP\' : (dtm != null ? clkFmt(dtm) : \'—\')) : \'—\';\n  const dragDotCol = dragColors[dt] || \'#64748b\';\n  let activeBuffHtml = \'\';\n  if (bAct === \'blue\' || bAct === \'red\') {\n    const bTeam = bAct === \'blue\' ? D.meta.blue_team : D.meta.red_team;\n    activeBuffHtml += `<span class="obj-pill active-baron ${escHtml(bAct)}"><span class="obj-dot" style="background:#c084fc"></span>${escHtml(bTeam)} BARON ACTIVE</span>`;\n  }\n  if (eAct === \'blue\' || eAct === \'red\') {\n    const eTeam = eAct === \'blue\' ? D.meta.blue_team : D.meta.red_team;\n    const eTm = eSec != null ? clkFmt(eSec) : \'--\';\n    const eTag = eStk ? \' (stacked)\' : \'\';\n    activeBuffHtml += `<span class="obj-pill active-elder ${escHtml(eAct)}"><span class="obj-dot" style="background:#22d3ee"></span>${escHtml(eTeam)} ELDER BUFF <b>${escHtml(eTm)}</b>${escHtml(eTag)}</span>`;\n  }\n  objStrip.innerHTML = `\n    <div class="obj-pills">\n      <span class="obj-pill ${escHtml(topCls)} ${oup ? \'up\' : \'\'}"><span class="obj-dot" style="background:${topDotCol}"></span>Top Pit: <b>${escHtml(capWord(ot))}</b> (${escHtml(topVal)})</span>\n      <span class="obj-pill ${escHtml(dt || \'\')} ${dup ? \'up\' : \'\'}"><span class="obj-dot" style="background:${dragDotCol}"></span>Dragon Pit: <b>${escHtml(capWord(dt))}</b> (${escHtml(dragVal)})</span>\n      ${activeBuffHtml}\n    </div>\n    <span style="font-size:10px;color:#64748b">Click a player to inspect minimap distances</span>`;\n\n  let rh = \'\';\n  const resFillCls = (rt, rc) => {\n    if (rt === \'energy\') return \'energy\';\n    if (rt === \'rage\') return rc === \'red\' ? \'rage-red\' : (rc === \'yellow\' ? \'rage-yellow\' : \'rage-white\');\n    if (rt === \'flow\') return \'flow\';\n    if (rt === \'none\' || rt === \'other\') return \'none\';\n    return \'mana\';\n  };\n  const resLabel = (rt, pct) => {\n    if (rt === \'none\') return \'No Resource\';\n    if (rt === \'other\') return \'Resource N/A\';\n    const lbl = rt === \'energy\' ? \'EN\' : (rt === \'rage\' ? \'RAGE\' : (rt === \'flow\' ? \'FLOW\' : \'MP\'));\n    return `${lbl} ${pct}%`;\n  };\n  const summTile = (sid, ready, cd) => {\n    const src = (sid && D.summ_icons && D.summ_icons[sid]) || \'\';\n    const cdTxt = (!ready && cd != null && cd > 0) ? Math.round(cd) : \'\';\n    const ttl = `${sid || \'?\'} (${ready ? \'UP\' : (cdTxt ? cdTxt + \'s CD\' : \'CD\')})`;\n    const inner = src ? `<img src="${src}" alt="${escHtml(sid || \'\')}" />` : escHtml((sid || \'?\').slice(0, 1));\n    return `<div class="p-summ ${ready ? \'\' : \'cd\'}" title="${escHtml(ttl)}">${inner}${cdTxt ? `<span class="scd">${escHtml(cdTxt)}</span>` : \'\'}</div>`;\n  };\n  const sockHtml = (iid, extraCls = \'\') => {\n    if (!iid) return `<div class="p-sock ${extraCls}"></div>`;\n    const src = (D.item_icons && D.item_icons[iid]) || \'\';\n    const nm = (D.item_names && D.item_names[iid]) || iid;\n    const slotKind = extraCls === \'quest\' ? \'quest\' : (extraCls === \'tr\' ? \'trinket\' : \'item\');\n    return `<div class="p-sock ${extraCls}" data-item-id="${escHtml(iid)}" data-item-slot="${slotKind}">${src ? `<img src="${src}" alt="${escHtml(nm)}" />` : \'\'}</div>`;\n  };\n  for (let i = 0; i < 5; i++) {\n    const bp = s.p[i], rp = s.p[i + 5];\n    const br = D.meta.roster[i], rr = D.meta.roster[i + 5];\n    const lgd = s.lgd[i];\n    const lgdSide = lgd > 0 ? \'blue\' : (lgd < 0 ? \'red\' : \'even\');\n    const lgdTxt = lgd == null ? \'—\' : (Math.abs(lgd) >= 1000 ? (Math.abs(lgd)/1000).toFixed(1)+\'K\' : Math.abs(lgd));\n    const lgdHtml = lgdSide === \'blue\'\n      ? `<div class="lgd-box blue" title="${escHtml(D.meta.blue_team)} +${escHtml(lgdTxt)}"><span class="lgd-tri blue"></span><span>${escHtml(lgdTxt)}</span></div>`\n      : (lgdSide === \'red\'\n        ? `<div class="lgd-box red" title="${escHtml(D.meta.red_team)} +${escHtml(lgdTxt)}"><span>${escHtml(lgdTxt)}</span><span class="lgd-tri red"></span></div>`\n        : `<div class="lgd-box even">${escHtml(lgdTxt)}</div>`);\n    const cell = (cls, p, r, idx) => {\n      const xpPct = Math.max(0, Math.min(100, Math.round((p.xp ?? 0) * 100)));\n      const hpPct = Math.max(0, Math.min(100, Math.round((p.hp ?? 0) * 100)));\n      const rt = p.rt || \'mana\';\n      const rc = p.rc || \'blue\';\n      const mpPct = (rt === \'none\' || rt === \'other\') ? 0 : Math.max(0, Math.min(100, Math.round((p.mp ?? 0) * 100)));\n      const rfCls = resFillCls(rt, rc);\n      const ultSrc = (D.ult_icons && D.ult_icons[r.champion_id]) || D.icons[r.champion_id] || \'\';\n      const ultTtl = p.u ? `Ult UP` : (p.lv != null && p.lv < 6 ? `Ult unlearned` : `Ult CD`);\n      const rawItems = Array.isArray(p.it) ? p.it : [null,null,null,null,null,null];\n      const orderedItems = cls === \'b\' ? rawItems.slice().reverse() : rawItems;\n      const itemsHtml = orderedItems.map(iid => sockHtml(iid)).join(\'\');\n      const rkSrc = (p.rk && D.rune_icons && D.rune_icons[p.rk]) || \'\';\n      const rsSrc = (p.rs && D.rune_icons && D.rune_icons[p.rs]) || \'\';\n      const rkNm = (p.rk && D.rune_names && D.rune_names[p.rk]) || \'Keystone\';\n      const rsNm = (p.rs && D.rune_names && D.rune_names[p.rs]) || \'Secondary\';\n      const questHtml = p.qd ? sockHtml(p.qi, \'quest\') : \'\';\n      const kdaStr = `${p.kda[0]??\'-\'}/${p.kda[1]??\'-\'}/${p.kda[2]??\'-\'}`;\n      return `\n      <div class="pbox ${cls} ${focusIdx===idx?\'focus\':\'\'}" onclick="focusIdx=${idx};render()">\n        <div class="p-top">\n          <div class="p-summs">${summTile(p.s1, p.s1r, p.s1c)}${summTile(p.s2, p.s2r, p.s2c)}</div>\n          <div class="p-port-wrap" title="${escHtml(champName(r.champion_id))}"><img src="${D.icons[r.champion_id]||\'\'}" alt="${escHtml(r.champion_id)}" /><span class="p-lv">${escHtml(p.lv??\'?\')}</span></div>\n          <div class="p-ult ${p.u?\'up\':\'cd\'}" title="${escHtml(ultTtl)}">${ultSrc?`<img src="${ultSrc}" alt="R" />`:\'\'}</div>\n          <div class="p-name">${escHtml(r.name)}</div>\n          <div class="p-stats"><span class="p-cs" title="CS">${escHtml(p.cs??\'-\')}</span><span class="p-kda" title="K/D/A">${escHtml(kdaStr)}</span></div>\n        </div>\n        <div class="p-bars">\n          <div class="btrack xp" data-bar-idx="${idx}" data-bar-kind="xp"><div class="bfill xp" style="width:${xpPct}%"></div></div>\n          <div class="btrack hp" data-bar-idx="${idx}" data-bar-kind="hp"><div class="bfill hp" style="width:${hpPct}%"></div></div>\n          <div class="btrack mp ${(rt===\'none\'||rt===\'other\')?\'mp-empty\':\'\'}" data-bar-idx="${idx}" data-bar-kind="mp"><div class="bfill ${escHtml(rfCls)}" style="width:${mpPct}%"></div></div>\n        </div>\n        <div class="p-gear">\n          <div class="p-gear-grp">\n            <span class="p-vis" title="Vision Score">V${escHtml(p.vis??\'-\')}</span>\n            ${sockHtml(p.tr, \'tr\')}\n          </div>\n          <div class="p-gear-grp">${itemsHtml}</div>\n          <div class="p-gear-grp">\n            <div class="p-runes">\n              <div class="p-rune" title="${escHtml(rkNm)}">${rkSrc?`<img src="${rkSrc}" alt="${escHtml(rkNm)}" />`:\'\'}</div>\n              <div class="p-rune sec" title="${escHtml(rsNm)}">${rsSrc?`<img src="${rsSrc}" alt="${escHtml(rsNm)}" />`:\'\'}</div>\n            </div>\n            ${questHtml}\n            <span class="p-dist" title="Nearest enemy minimap distance">d=${escHtml(p.ne??\'-\')}</span>\n          </div>\n        </div>\n      </div>`;\n    };\n    rh += `<div class="lane-row">${cell(\'b\', bp, br, i)}${lgdHtml}${cell(\'r\', rp, rr, i+5)}</div>`;\n  }\n  rosterBox.innerHTML = rh;\n\n  const sel = s.sel;\n  if (sel && sel.c) {\n    const hpCur = sel.hp[0], hpMax = sel.hp[1], hpPct = sel.hp[2] ?? 0;\n    const hpTxt = (hpCur != null && hpMax != null) ? `${hpCur} / ${hpMax} (${Math.round(hpPct * 100)}%)` : `${Math.round(hpPct * 100)}%`;\n    const resT = sel.res[0] || \'other\', resCur = sel.res[1], resMax = sel.res[2], resPct = sel.res[3] ?? 0, resCol = sel.res[4] || \'blue\';\n    let resHtml = `<div class="sel-bar-other">No Resource</div>`;\n    if (resT === \'mana\' || resT === \'energy\' || resT === \'rage\' || resT === \'flow\') {\n      const rLbl = resT === \'energy\' ? \'EN\' : (resT === \'rage\' ? \'RAGE\' : (resT === \'flow\' ? \'FLOW\' : \'MP\'));\n      const rCls = resFillCls(resT, resCol);\n      const rTxt = (resCur != null && resMax != null) ? `${rLbl} ${resCur} / ${resMax} (${Math.round(resPct * 100)}%)` : `${rLbl} ${Math.round(resPct * 100)}%`;\n      resHtml = `<div class="sel-bar"><div class="sel-bar-fill ${escHtml(rCls)}" style="width:${Math.max(0, Math.min(100, Math.round(resPct * 100)))}%"></div><div class="sel-bar-txt">${escHtml(rTxt)}</div></div>`;\n    } else if (resT === \'other\') {\n      resHtml = `<div class="sel-bar-other">Resource: N/A</div>`;\n    }\n    const xpPct = sel.xp ?? 0;\n    const xpHtml = `<div class="sel-bar xp" title="XP ${Math.round(xpPct * 100)}%"><div class="sel-bar-fill xp" style="width:${Math.max(0, Math.min(100, Math.round(xpPct * 100)))}%"></div><div class="sel-bar-txt" style="font-size:8px">XP ${Math.round(xpPct * 100)}%</div></div>`;\n    const pas = sel.pas || [false, null, null];\n    const pCls = pas[0] ? \'cd\' : \'\';\n    const pSt = pas[0] ? (pas[1] != null ? `${pas[1]}s` : \'CD\') : \'UP\';\n    const pStk = pas[2] != null ? `<span class="stk">×${escHtml(pas[2])}</span>` : \'\';\n    let tilesHtml = `<div class="sel-tile ${pCls}">${pStk}<span class="k">P</span><span class="st">${escHtml(pSt)}</span><span class="rk">PAS</span></div>`;\n    const spKeys = [\'Q\',\'W\',\'E\',\'R\'];\n    for (let idx = 0; idx < 4; idx++) {\n      const [rk, onCd, cdS, stk] = sel.sp[idx] || [null, false, null, null];\n      const unl = rk === 0;\n      const tCls = unl ? \'unl\' : (onCd ? \'cd\' : \'\');\n      const stTxt = unl ? \'UNL\' : (onCd ? (cdS != null ? `${cdS}s` : \'CD\') : \'UP\');\n      const stkHtml = stk != null ? `<span class="stk">×${escHtml(stk)}</span>` : \'\';\n      tilesHtml += `<div class="sel-tile ${tCls}">${stkHtml}<span class="k">${spKeys[idx]}</span><span class="st">${escHtml(stTxt)}</span><span class="rk">R${escHtml(rk ?? \'?\')}</span></div>`;\n    }\n    let summsHtml = \'\';\n    for (let idx = 0; idx < 2; idx++) {\n      const [sid, onCd, cdS, stk] = sel.sm[idx] || [null, false, null, null];\n      const tCls = onCd ? \'cd\' : \'\';\n      const stTxt = onCd ? (cdS != null ? `${cdS}s` : \'CD\') : \'UP\';\n      const stkHtml = stk != null ? `<span class="stk">×${escHtml(stk)}</span>` : \'\';\n      summsHtml += `<div class="sel-tile ${tCls}">${stkHtml}<span class="k">S${idx + 1} ${escHtml(sid || \'?\')}</span><span class="st">${escHtml(stTxt)}</span></div>`;\n    }\n    selBox.innerHTML = `\n      <div class="sel-head">\n        <img src="${D.icons[sel.c]||\'\'}" alt="${escHtml(sel.c)}" />\n        <div style="flex:1;min-width:0">\n          <div style="font-size:13px;font-weight:800;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${escHtml(champName(sel.c))}<span class="sel-lv">Lv ${escHtml(sel.lv ?? \'?\')}</span></div>\n          <div style="font-size:10px;color:var(--mu);margin-top:1px">${escHtml(resT.toUpperCase())} focus &bull; ${escHtml(s.m.toUpperCase())}</div>\n        </div>\n      </div>\n      <div class="sel-bars">\n        <div class="sel-bar"><div class="sel-bar-fill hp" style="width:${Math.max(0, Math.min(100, Math.round(hpPct * 100)))}%"></div><div class="sel-bar-txt">HP ${escHtml(hpTxt)}</div></div>\n        ${resHtml}\n        ${xpHtml}\n      </div>\n      <div class="sel-grid">\n        <span>AD <b>${escHtml(sel.st[0]??\'?\')}</b></span><span>AP <b>${escHtml(sel.st[1]??\'?\')}</b></span><span>AS <b>${escHtml(sel.st[4]??\'?\')}</b></span>\n        <span>AR <b>${escHtml(sel.st[2]??\'?\')}</b></span><span>MR <b>${escHtml(sel.st[3]??\'?\')}</b></span><span>MS <b>${escHtml(sel.st[5]??\'?\')}</b></span>\n      </div>\n      <div class="sel-tiles">${tilesHtml}</div>\n      <div class="sel-summs">${summsHtml}</div>`;\n  } else {\n    selBox.innerHTML = `<div style="color:var(--mu);padding:8px 0">Selected Champion: unavailable / hidden (${escHtml(s.m)})</div>`;\n  }\n\n  if (mapFocusLbl) {\n    const fr = D.meta.roster && D.meta.roster[focusIdx];\n    mapFocusLbl.textContent = fr ? `Focus: ${fr.name} (${champName(fr.champion_id)})` : \'Focus: —\';\n  }\n  let svgDefs = \'\';\n  let svg = \'\';\n  const polyPt = (lane, p) => {\n    const pts = (D.lane_polylines && D.lane_polylines[lane]) || [];\n    if (pts.length < 2 || p == null) return null;\n    const lens = [];\n    let tot = 0;\n    for (let k = 0; k < pts.length - 1; k++) { const d = Math.hypot(pts[k+1][0]-pts[k][0], pts[k+1][1]-pts[k][1]); lens.push(d); tot += d; }\n    let target = Math.max(0, Math.min(1, p)) * tot;\n    for (let k = 0; k < lens.length; k++) {\n      if (target <= lens[k] || k === lens.length - 1) {\n        const t = lens[k] > 1e-6 ? Math.max(0, Math.min(1, target / lens[k])) : 0;\n        return [(pts[k][0] + t * (pts[k+1][0] - pts[k][0])) * 270, (pts[k][1] + t * (pts[k+1][1] - pts[k][1])) * 270];\n      }\n      target -= lens[k];\n    }\n    return null;\n  };\n  if (mapLayers.camps) {\n    for (const [cid, cpos] of Object.entries(D.camps)) {\n      const st = s.cp[cid];\n      if (st === \'up\' || st === \'respawning\') {\n        const col = st === \'up\' ? \'#f59e0b\' : \'#cbd5e1\';\n        svg += `<circle cx="${(cpos.x*270).toFixed(1)}" cy="${(cpos.y*270).toFixed(1)}" r="3.4" fill="${col}" stroke="#0a0d13" stroke-width="0.6" opacity="0.92"><title>${escHtml(cid)}: ${escHtml(st)}</title></circle>`;\n      }\n    }\n  }\n  if (mapLayers.waves && s.wv) {\n    for (const lane of [\'top\', \'mid\', \'bot\']) {\n      const [bf, rf, cl, bs, rs, wst] = s.wv[lane] || [null, null, null, 0, 0, \'empty\'];\n      if (cl != null) {\n        const pt = polyPt(lane, cl);\n        if (pt) svg += `<circle cx="${pt[0].toFixed(1)}" cy="${pt[1].toFixed(1)}" r="4.6" fill="#f5c451" fill-opacity="0.88" stroke="#0a0d13" stroke-width="0.9"><title>${lane.toUpperCase()} wave clash (${Math.round(cl*100)}%, B${bs}/R${rs})</title></circle>`;\n      } else {\n        if (bf != null) { const pt = polyPt(lane, bf); if (pt) svg += `<circle cx="${pt[0].toFixed(1)}" cy="${pt[1].toFixed(1)}" r="3.3" fill="#38bdf8" stroke="#0a0d13" stroke-width="0.7"><title>${lane.toUpperCase()} Blue wave (${Math.round(bf*100)}%, n=${bs})</title></circle>`; }\n        if (rf != null) { const pt = polyPt(lane, rf); if (pt) svg += `<circle cx="${pt[0].toFixed(1)}" cy="${pt[1].toFixed(1)}" r="3.3" fill="#f87171" stroke="#0a0d13" stroke-width="0.7"><title>${lane.toUpperCase()} Red wave (${Math.round(rf*100)}%, n=${rs})</title></circle>`; }\n      }\n    }\n  }\n  if (mapLayers.wards && s.wd && Array.isArray(s.wd[0]) && D.wards) {\n    for (const wid of s.wd[0]) {\n      const w = D.wards[wid];\n      if (!w) continue;\n      const x = w.x * 270, y = w.y * 270;\n      const col = w.s === \'b\' ? \'#38bdf8\' : \'#fb7185\';\n      const tNm = w.ty === \'c\' ? \'Control\' : (w.ty === \'f\' ? \'Farsight\' : \'Stealth\');\n      const fvTag = w.fv ? \' \\u2022 fog-verified\' : \'\';\n      const ttl = `${wid} \\u2022 ${w.s===\'b\'?\'Blue\':\'Red\'} ${tNm} Ward (${w.dur}s${fvTag})`;\n      if (w.ty === \'c\') {\n        svg += `<rect x="${(x-3.5).toFixed(1)}" y="${(y-3.5).toFixed(1)}" width="7" height="7" transform="rotate(45 ${x.toFixed(1)} ${y.toFixed(1)})" fill="${col}" stroke="#fff" stroke-width="0.9"><title>${escHtml(ttl)}</title></rect>`;\n      } else if (w.ty === \'f\') {\n        svg += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.6" fill="${col}" stroke="#fff" stroke-width="0.9" opacity="0.95"><title>${escHtml(ttl)}</title></circle>`;\n      } else {\n        svg += `<polygon points="${x.toFixed(1)},${(y-4.5).toFixed(1)} ${(x+4).toFixed(1)},${(y+2).toFixed(1)} ${x.toFixed(1)},${(y+4.2).toFixed(1)} ${(x-4).toFixed(1)},${(y+2).toFixed(1)}" fill="${col}" fill-opacity="0.9" stroke="#0b0e14" stroke-width="0.8"><title>${escHtml(ttl)}</title></polygon>`;\n      }\n    }\n  }\n  if (mapLayers.towers) {\n    if (D.inhibitors && s.inh) {\n      for (const [iid, ipos] of Object.entries(D.inhibitors)) {\n        const [alive, rsec] = s.inh[iid] || [true, null];\n        const x = ipos.x * 270, y = ipos.y * 270;\n        const col = ipos.side === \'blue\' ? \'#38bdf8\' : \'#f87171\';\n        if (alive) {\n          svg += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="5" fill="#0b0e14" fill-opacity="0.55" stroke="${col}" stroke-width="1.8"><title>${escHtml(iid)} (alive)</title></circle>`;\n        } else {\n          const frac = rsec != null ? Math.max(0, Math.min(1, rsec / 300)) : 0;\n          const circ = 2 * Math.PI * 5.4;\n          svg += `<g><circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="5.4" fill="#0f172a" stroke="#475569" stroke-width="1.2" /><circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="5.4" fill="none" stroke="#e2e8f0" stroke-width="1.5" stroke-dasharray="${(circ*frac).toFixed(1)} ${circ.toFixed(1)}" transform="rotate(-90 ${x.toFixed(1)} ${y.toFixed(1)})" /><text x="${x.toFixed(1)}" y="${(y+2.2).toFixed(1)}" font-size="5.6" font-weight="800" text-anchor="middle" fill="#fff">${rsec!=null?rsec:\'\'}</text><title>${escHtml(iid)} (respawn ${rsec??\'?\'}s)</title></g>`;\n        }\n      }\n    }\n    for (const [tid, tpos] of Object.entries(D.towers)) {\n      const [alive, pl] = s.tw[tid] || [false, 0];\n      if (alive) {\n        const col = tpos.side === \'blue\' ? \'#60a5fa\' : \'#f87171\';\n        const x = tpos.x*270, y = tpos.y*270;\n        svg += `<rect x="${(x-4.2).toFixed(1)}" y="${(y-4.2).toFixed(1)}" width="8.4" height="8.4" rx="1.6" fill="${col}" stroke="#0a0d13" stroke-width="1"><title>${escHtml(tid)} plates=${escHtml(pl)}</title></rect>`;\n        if (pl > 0) svg += `<text x="${x.toFixed(1)}" y="${(y+2.5).toFixed(1)}" font-size="6.4" font-weight="900" text-anchor="middle" fill="#0a0d13">${pl}</text>`;\n      }\n    }\n  }\n  if (mapLayers.dist) {\n    const fp = s.p[focusIdx];\n    if (fp && fp.x != null) {\n      for (let j = 0; j < 10; j++) {\n        if ((focusIdx < 5) === (j < 5)) continue;\n        const op = s.p[j];\n        if (op && op.x != null) {\n          const dist = Math.round(Math.hypot((fp.x - op.x)*15000, (fp.y - op.y)*15000));\n          const fx = fp.x*270, fy = fp.y*270, ox = op.x*270, oy = op.y*270;\n          const mx = (fx+ox)/2, my = (fy+oy)/2;\n          svg += `<line x1="${fx.toFixed(1)}" y1="${fy.toFixed(1)}" x2="${ox.toFixed(1)}" y2="${oy.toFixed(1)}" stroke="#f5c451" stroke-width="0.9" stroke-dasharray="3,2" opacity="0.72" />`;\n          svg += `<text x="${mx.toFixed(1)}" y="${my.toFixed(1)}" font-size="6.8" font-weight="800" fill="#fde047" paint-order="stroke" stroke="#0a0d13" stroke-width="2.2" text-anchor="middle" dominant-baseline="central">${dist}</text>`;\n        }\n      }\n    }\n  }\n  if (mapLayers.champs) {\n    for (let i = 0; i < 10; i++) {\n      const p = s.p[i], r = D.meta.roster[i];\n      if (p.x == null || p.st === \'d\' || p.st === \'h\') continue;\n      const x = p.x*270, y = p.y*270;\n      const col = i < 5 ? \'#3b82f6\' : \'#ef4444\';\n      const strokeCol = i === focusIdx ? \'#f5c451\' : col;\n      const isInterp = p.st === \'i\';\n      const op = isInterp ? \'0.62\' : (p.st === \'p\' ? \'0.88\' : \'1\');\n      const dash = isInterp ? \' stroke-dasharray="2.5,1.8"\' : \'\';\n      const stLbl = isInterp ? \'occluded (interp)\' : (p.st === \'p\' ? \'partial\' : \'visible\');\n      const src = (D.icons && D.icons[r.champion_id]) || \'\';\n      let inner = \'\';\n      if (src) {\n        svgDefs += `<clipPath id="mm_cp_${i}"><circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="8.2" /></clipPath>`;\n        inner = `<image href="${src}" x="${(x-8.2).toFixed(1)}" y="${(y-8.2).toFixed(1)}" width="16.4" height="16.4" clip-path="url(#mm_cp_${i})" preserveAspectRatio="xMidYMid slice" />`;\n      } else {\n        inner = `<text x="${x.toFixed(1)}" y="${(y+2.6).toFixed(1)}" font-size="6.8" font-weight="700" text-anchor="middle" fill="#fff">${escHtml(r.champion_id.slice(0,3))}</text>`;\n      }\n      svg += `<g opacity="${op}" style="cursor:pointer" onclick="focusIdx=${i};render()"><title>${escHtml(r.name)} (${escHtml(r.champion_id)}) \\u2014 ${stLbl}</title><circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="9.2" fill="#0b0e14" />${inner}<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="9.2" fill="none" stroke="${strokeCol}" stroke-width="${i===focusIdx?\'2.2\':\'1.8\'}"${dash} /></g>`;\n    }\n  }\n  mapSvg.innerHTML = (svgDefs ? `<defs>${svgDefs}</defs>` : \'\') + svg;\n\n  if (waveCols && s.wv) {\n    const wStShort = { blue_pushing:[\'B PUSH\',\'b\'], red_pushing:[\'R PUSH\',\'r\'], blue_crashing:[\'B CRSH\',\'b\'], red_crashing:[\'R CRSH\',\'r\'], even_clash:[\'EVEN\',\'e\'], empty:[\'\\u2014\',\'\'] };\n    let wch = \'<div class="wc-title">WAVES</div><div class="wc-grid">\';\n    for (const lane of [\'top\', \'mid\', \'bot\']) {\n      const [bf, rf, cl, bs, rs, wst] = s.wv[lane] || [null, null, null, 0, 0, \'empty\'];\n      let ticks = \'\';\n      const tList = (D.tower_lane_progress && D.tower_lane_progress[lane]) || [];\n      for (const tk of tList) {\n        const tCls = tk.kind === \'inhib\' ? \'in\' : (tk.side === \'blue\' ? \'b\' : \'r\');\n        const alive = tk.kind === \'inhib\' ? ((s.inh && s.inh[tk.id]) ? s.inh[tk.id][0] : true) : ((s.tw && s.tw[tk.id]) ? s.tw[tk.id][0] : true);\n        if (alive) ticks += `<div class="wc-tick ${tCls}" style="bottom:${(tk.p*100).toFixed(1)}%"></div>`;\n      }\n      let dots = \'\';\n      if (cl != null) {\n        dots = `<div class="wc-clash" style="bottom:${(cl*100).toFixed(1)}%" title="${lane.toUpperCase()} clash ${Math.round(cl*100)}%"></div>`;\n      } else {\n        if (bf != null) dots += `<div class="wc-dot b" style="bottom:${(bf*100).toFixed(1)}%" title="Blue ${Math.round(bf*100)}% (n=${bs})"></div>`;\n        if (rf != null) dots += `<div class="wc-dot r" style="bottom:${(rf*100).toFixed(1)}%" title="Red ${Math.round(rf*100)}% (n=${rs})"></div>`;\n      }\n      const [stTxt, stCls] = wStShort[wst] || [\'\\u2014\',\'\'];\n      wch += `<div class="wc-col"><div class="wc-lbl">${lane.toUpperCase()}</div><div class="wc-track"><div class="wc-mid"></div>${ticks}${dots}</div><div class="wc-st ${stCls}">${stTxt}</div></div>`;\n    }\n    wch += \'</div>\';\n    const wc = (s.wd && s.wd[1]) || [0,0,0,0,0,0];\n    wch += `<div class="wc-wards"><div class="wc-wrow"><span style="color:#60a5fa">B Wards</span><span>S${wc[0]} P${wc[1]} F${wc[2]}</span></div><div class="wc-wrow"><span style="color:#f87171">R Wards</span><span>S${wc[3]} P${wc[4]} F${wc[5]}</span></div></div>`;\n    waveCols.innerHTML = wch;\n  }\n\n  const mn = s.mn;\n  minionsTxt.innerHTML = `Wave Front \\u2014 Top: B${mn.top_b[0]}/R${mn.top_r[0]} &bull; Mid: B${mn.mid_b[0]}/R${mn.mid_r[0]} &bull; Bot: B${mn.bot_b[0]}/R${mn.bot_r[0]}`;\n  if (hudHover) {\n    renderHudTipContent();\n    positionHudTip(hudLastPos.x, hudLastPos.y);\n  }\n  renderTimeline(t);\n}\n\nconst spdRow = document.getElementById(\'spdRow\');\nfunction syncSpeedBtns() {\n  const r = vid.playbackRate;\n  spdRow.querySelectorAll(\'.sbtn\').forEach(b => b.classList.toggle(\'active\', Math.abs(Number(b.dataset.r) - r) < 0.001));\n}\nspdRow.querySelectorAll(\'.sbtn\').forEach(b => {\n  b.addEventListener(\'click\', () => { vid.playbackRate = Number(b.dataset.r); syncSpeedBtns(); });\n});\nvid.addEventListener(\'ratechange\', syncSpeedBtns);\nmapLayerBtns.forEach(b => {\n  b.addEventListener(\'click\', () => {\n    const k = b.dataset.layer;\n    mapLayers[k] = !mapLayers[k];\n    b.classList.toggle(\'active\', mapLayers[k]);\n    render();\n  });\n});\nfunction setMapXl(isXl) {\n  stageGrid.classList.toggle(\'map-xl\', isXl);\n  mapSzM.classList.toggle(\'active\', !isXl);\n  mapSzL.classList.toggle(\'active\', isXl);\n}\nif (mapSzM && mapSzL) {\n  mapSzM.addEventListener(\'click\', () => setMapXl(false));\n  mapSzL.addEventListener(\'click\', () => setMapXl(true));\n}\nfunction syncPlayBtn() {\n  if (!vidPlayBtn) return;\n  vidPlayBtn.textContent = vid.paused ? \'▶ Play\' : \'⏸ Pause\';\n  vidPlayBtn.classList.toggle(\'active\', !vid.paused);\n}\nvid.addEventListener(\'play\', syncPlayBtn);\nvid.addEventListener(\'pause\', syncPlayBtn);\nif (vidPlayBtn) {\n  vidPlayBtn.addEventListener(\'click\', () => { if (vid.paused) vid.play(); else vid.pause(); });\n}\nfunction toggleMapZoom(val) {\n  mapZoomOn = typeof val === \'boolean\' ? val : !mapZoomOn;\n  render();\n}\nif (vidZoomBtn) vidZoomBtn.addEventListener(\'click\', () => toggleMapZoom());\nif (mapCompareBtn) mapCompareBtn.addEventListener(\'click\', () => toggleMapZoom());\nif (exitZoomBtn) exitZoomBtn.addEventListener(\'click\', () => toggleMapZoom(false));\nif (xhairBtn) {\n  xhairBtn.addEventListener(\'click\', () => {\n    xhairOn = !xhairOn;\n    xhairBtn.classList.toggle(\'active\', xhairOn);\n    if (!xhairOn) hideXhairs();\n  });\n}\ndocument.querySelectorAll(\'[data-step]\').forEach(b => {\n  b.addEventListener(\'click\', () => {\n    const d = Number(b.dataset.step);\n    const mx = Number.isFinite(vid.duration) && vid.duration > 0 ? vid.duration : VID_END_SEC;\n    vid.currentTime = Math.max(0, Math.min(mx, (vid.currentTime || 0) + d));\n    render();\n  });\n});\nfunction bindXhairSurface(el) {\n  if (!el) return;\n  el.addEventListener(\'mousemove\', (e) => {\n    if (!xhairOn || !vidWrap || !vidWrap.classList.contains(\'map-zoom\')) return;\n    const r = el.getBoundingClientRect();\n    if (!r.width || !r.height) return;\n    const u = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));\n    const v = Math.max(0, Math.min(1, (e.clientY - r.top) / r.height));\n    showXhairs(u, v);\n  });\n  el.addEventListener(\'mouseleave\', hideXhairs);\n}\nbindXhairSurface(vidWrap);\nbindXhairSurface(mapWrap);\nif (vidWrap) {\n  vidWrap.addEventListener(\'click\', () => {\n    if (!vidWrap.classList.contains(\'map-zoom\')) return;\n    if (vid.paused) vid.play(); else vid.pause();\n  });\n}\ndocument.getElementById(\'jumpStart\').addEventListener(\'click\', () => { vid.currentTime = D.meta.window_start_sec; render(); });\nvid.addEventListener(\'timeupdate\', render);\nvid.addEventListener(\'seeked\', render);\ndocument.getElementById(\'fp\').addEventListener(\'change\', (e) => { const f=e.target.files[0]; if(f){ vid.src=URL.createObjectURL(f); render(); } });\n\nconst pinTlBtn = document.getElementById(\'pinTlBtn\');\nconst hideTlBtn = document.getElementById(\'hideTlBtn\');\nconst showTlTab = document.getElementById(\'showTlTab\');\nconst tlCard = document.querySelector(\'.tl-card\');\nlet tlPinned = true;\nlet tlHidden = false;\nfunction applyTlDockState() {\n  tlCard.classList.toggle(\'pinned\', tlPinned && !tlHidden);\n  tlCard.classList.toggle(\'is-hidden\', tlHidden);\n  document.body.classList.toggle(\'tl-pinned-pad\', tlPinned && !tlHidden);\n  showTlTab.classList.toggle(\'show\', tlHidden);\n  pinTlBtn.textContent = tlPinned ? \'Unpin ⤒\' : \'Pin bottom ⤓\';\n  pinTlBtn.title = tlPinned ? \'Return timeline to normal position at bottom of page\' : \'Pin timeline as a persistent bar at the bottom of the screen\';\n}\npinTlBtn.addEventListener(\'click\', () => { tlPinned = !tlPinned; tlHidden = false; applyTlDockState(); render(); });\nhideTlBtn.addEventListener(\'click\', () => { tlHidden = true; hideTlTip(); applyTlDockState(); });\nshowTlTab.addEventListener(\'click\', () => { tlHidden = false; applyTlDockState(); render(); });\napplyTlDockState();\n\nvid.addEventListener(\'loadedmetadata\', () => { render(); });\nrender();\n</script>\n</body>\n</html>'
        .replace("__TITLE__", title)
        .replace("__GAME__", str(meta["game"]))
        .replace("__BLUE__", html.escape(str(meta["blue_team"])))
        .replace("__RED__", html.escape(str(meta["red_team"])))
        .replace("__FPS__", f"{meta['hud_fps']:g}")
        .replace("__ROWS__", f"{meta['rows_10fps']:,}")
        .replace("__VIDEO__", html.escape(rel_video))
        .replace("__PAYLOAD__", payload)
    )
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Worlds 2026 In-Game HUD Telemetry Extractor (10 fps + GPU hwaccel).")
    parser.add_argument("video", type=Path, help="Path to trimmed MP4 video")
    parser.add_argument("--segments", type=Path, default=None, help="Path to .segments.json")
    parser.add_argument("--draft-feed", type=Path, default=None, help="Path to .draft_feed.json")
    parser.add_argument("--game", type=int, default=1, help="Game number to analyze (0 = all games)")
    parser.add_argument("--window", type=str, default=None, help="Optional START:END seconds on trimmed timeline")
    parser.add_argument("--fps", type=float, default=10.0, help="Sampling rate in frames/sec (default: 10.0)")
    parser.add_argument("--hwaccel", type=str, default="auto", help="ffmpeg hwaccel (auto|d3d12va|cuda|d3d11va|none)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel chunk workers (default: 8)")
    parser.add_argument("--ddragon", type=str, default=DEFAULT_DDRAGON_VERSION, help="Data Dragon version")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to video folder)")
    parser.add_argument("--tag", type=str, default="", help="Optional filename suffix")
    parser.add_argument("--rebuild-viewer", action="store_true", help="Rebuild HTML viewer & events from existing Parquet without re-decoding video")
    args = parser.parse_args()

    video = args.video.resolve()
    seg_path = args.segments or video.with_suffix(".segments.json")
    draft_path = args.draft_feed or video.with_suffix(".draft_feed.json")
    if not seg_path.exists():
        raise SystemExit(f"Segments JSON not found: {seg_path}")
    if not draft_path.exists():
        raise SystemExit(f"Draft feed JSON not found: {draft_path}. Run analyze_draft.py first.")

    seg_data = json.loads(seg_path.read_text(encoding="utf-8"))
    draft_feed = json.loads(draft_path.read_text(encoding="utf-8"))
    game_ranges = map_segments_to_trimmed_timeline(seg_data)
    probe = run_ffprobe_info(video)
    out_dir = (args.out_dir or video.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dd_dir = ROOT_DIR / "data" / "ddragon" / args.ddragon

    hwaccel = probe_hwaccel(video, args.hwaccel)
    print(f"Video: {video.name} ({probe['width']}x{probe['height']} @ {probe['fps']}fps) | hwaccel={hwaccel}", flush=True)

    games_to_run = game_ranges if args.game == 0 else [g for g in game_ranges if g["game"] == args.game]
    if not games_to_run:
        raise SystemExit(f"Game {args.game} not found in {seg_path}")

    for g_info in games_to_run:
        gnum = g_info["game"]
        g_draft = next((g for g in draft_feed["games"] if g["game"] == gnum), None)
        if g_draft is None:
            raise SystemExit(f"Game {gnum} missing in {draft_path}")

        roster = []
        for side_k, side_lbl in (("blue_side", "blue"), ("red_side", "red")):
            for p in g_draft[side_k]["players"]:
                roster.append({
                    "side": side_lbl,
                    "slot": p["slot"],
                    "role": p["role"],
                    "name": p["name"],
                    "champion_id": p["champion_id"],
                    "champion_name": p["champion_name"],
                })
        roster_champ_ids = [p["champion_id"] for p in roster]
        roster_names = [p["name"] for p in roster]

        ig_start = float(g_info["in_game_start_sec"])
        ig_end = min(probe["duration_sec"] - 0.5, float(g_info["game_end_sec"]))
        if args.window:
            w0, w1 = [float(x) for x in args.window.split(":")]
            ig_start, ig_end = w0, w1

        suffix = f".g{gnum}{args.tag}"
        hud_path = out_dir / f"{video.stem}{suffix}.hud_10fps.parquet"
        wards_path = out_dir / f"{video.stem}{suffix}.wards.parquet"
        meta_path = out_dir / f"{video.stem}{suffix}.ingame_meta.json"
        sheet_path = out_dir / f"{video.stem}{suffix}.ingame_summary.png"
        html_path = out_dir / f"{video.stem}{suffix}.ingame_viewer.html"

        if args.rebuild_viewer:
            if not hud_path.exists() or not meta_path.exists():
                raise SystemExit(f"Existing Parquet/meta not found for --rebuild-viewer: {hud_path}")
            df_10 = pd.read_parquet(str(hud_path))
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "wards" not in meta and wards_path.exists():
                meta["wards"] = pd.read_parquet(str(wards_path)).to_dict(orient="records")
            if not meta.get("events"):
                evs_rebuilt, _kf_s = extract_timeline_events(df_10, meta["blue_team"], meta["red_team"], roster=meta.get("roster"))
                meta["events"] = evs_rebuilt
                meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            generate_ingame_html_viewer(meta, df_10, video, dd_dir, html_path)
            print(f"Rebuilt HTML viewer with {len(meta.get('events') or [])} timeline events (preserved existing meta events) -> {html_path}", flush=True)
            continue

        t_all = time.time()
        print(
            f"\n=== [Game {gnum}] {g_draft['blue_side']['team']} vs {g_draft['red_side']['team']} | "
            f"Window {fmt_hms(ig_start)}..{fmt_hms(ig_end)} ({ig_end - ig_start:.1f}s) | {args.fps:.0f}fps single-pass ===",
            flush=True,
        )

        need_scale = (int(probe["width"]) != BASE_W or int(probe["height"]) != BASE_H)
        hud_rows, captured, gold_qa, towers_qa, kills_qa, baron_qa, elder_qa, obj_timers_qa, focus_qa, z3_qa, kf_events, map_qa, wards_list, map_events = run_parallel_10fps_extraction(
            video, ig_start, ig_end, args.fps, hwaccel, args.workers, roster_champ_ids, dd_dir,
            need_scale=need_scale,
            blue_team=g_draft["blue_side"]["team"],
            red_team=g_draft["red_side"]["team"],
        )

        df_10 = save_hud_parquet(hud_rows, hud_path)
        if wards_list:
            pd.DataFrame(wards_list).to_parquet(str(wards_path), index=False, compression="zstd")
        else:
            pd.DataFrame(columns=[
                "ward_id", "side", "ward_type", "map_x", "map_y", "sr_x", "sr_y",
                "placed_t_sec", "placed_clock_sec", "ended_t_sec", "ended_clock_sec",
                "duration_sec", "obs_frames", "fog_verified", "conf",
            ]).to_parquet(str(wards_path), index=False, compression="zstd")

        mode_counts = df_10["hud_mode"].value_counts().to_dict() if len(df_10) else {}
        replay_intervals: list[list[float]] = []
        if len(df_10):
            in_rep = False
            rep_s = 0.0
            for _, r in df_10.iterrows():
                is_r = r["hud_mode"] == HUD_MODE_REPLAY
                if is_r and not in_rep:
                    rep_s = float(r["t_sec"])
                    in_rep = True
                elif not is_r and in_rep:
                    if float(r["t_sec"]) - rep_s >= 1.5:
                        replay_intervals.append([round(rep_s, 1), round(float(r["t_sec"]), 1)])
                    in_rep = False
            if in_rep:
                replay_intervals.append([round(rep_s, 1), round(float(df_10.iloc[-1]["t_sec"]), 1)])

        timeline_events, kf_stats = extract_timeline_events(
            df_10, g_draft["blue_side"]["team"], g_draft["red_side"]["team"],
            roster=roster, kill_feed_events=kf_events,
        )
        # Enrich tower timeline events with exact minimap tower_id & append inhibitor events
        tw_map_by_key = {(e["side"], e.get("value")): e for e in map_events if e.get("type") == "tower"}
        for ev in timeline_events:
            if ev.get("type") == "tower":
                me = tw_map_by_key.get((ev.get("side"), ev.get("value")))
                if me:
                    ev["tower_id"] = me["tower_id"]
                    ev["lane"] = me["lane"]
                    ev["tier"] = me["tier"]
                    ev["label"] = f"{me['label']} (#{ev['value']})"
        timeline_events.extend(e for e in map_events if e.get("type") == "inhibitor")
        timeline_events.sort(key=lambda e: e["t_sec"])
        kills_qa.update(kf_stats)

        meta = {
            "schema_version": "1.0",
            "source_video": str(video),
            "game": gnum,
            "blue_team": g_draft["blue_side"]["team"],
            "red_team": g_draft["red_side"]["team"],
            "patch": g_draft.get("patch"),
            "bo_format": g_draft.get("bo_format"),
            "series_score": g_draft.get("series_score"),
            "window_start_sec": round(ig_start, 2),
            "window_end_sec": round(ig_end, 2),
            "native_fps": probe["fps"],
            "hud_fps": args.fps,
            "hwaccel": hwaccel,
            "workers": args.workers,
            "rows_10fps": len(df_10),
            "columns_10fps": len(df_10.columns),
            "hud_mode_frames": mode_counts,
            "replay_intervals_sec": replay_intervals,
            "gold_qa": gold_qa,
            "towers_qa": towers_qa,
            "kills_qa": kills_qa,
            "baron_qa": baron_qa,
            "elder_qa": elder_qa,
            "obj_timers_qa": obj_timers_qa,
            "focus_qa": focus_qa,
            "z3_qa": z3_qa,
            "map_qa": map_qa,
            "wards": wards_list,
            "events": timeline_events,
            "roster": roster,
            "files": {
                "hud_10fps_parquet": hud_path.name,
                "wards_parquet": wards_path.name,
                "summary_sheet": sheet_path.name,
                "html_viewer": html_path.name,
            },
            "runtime_sec": round(time.time() - t_all, 1),
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        save_ingame_summary_sheet(captured, roster_names, roster_champ_ids, sheet_path)
        generate_ingame_html_viewer(meta, df_10, video, dd_dir, html_path)

        print(f"\n  Completed Game {gnum} in {meta['runtime_sec']:.1f}s!", flush=True)
        print(f"    10fps Parquet : {hud_path.name} ({len(df_10):,} rows, {len(df_10.columns)} cols, {hud_path.stat().st_size / 1e6:.2f} MB)", flush=True)
        print(f"    Metadata JSON : {meta_path.name}", flush=True)
        print(f"    Summary Sheet : {sheet_path.name}", flush=True)
        print(f"    HTML Viewer   : {html_path.name}", flush=True)
        print(f"    HUD modes     : {mode_counts}", flush=True)
        print(f"    Replays found : {len(replay_intervals)} {replay_intervals[:6]}", flush=True)
        print(
            f"    Gold QA       : ok={gold_qa.get('gold_check_ok_pct')}% | "
            f"occ={gold_qa.get('occluded_frames')} (cf={gold_qa.get('occluded_carry_forward_frames')}, null={gold_qa.get('occluded_prestart_null_frames')}) | "
            f"2nd_attempt={gold_qa.get('second_attempt_frames')} | win_ocr={gold_qa.get('windows_ocr_resolved_frames')}/{gold_qa.get('windows_ocr_queried_frames')} | "
            f"drops={gold_qa.get('monotonic_violations_remaining')} pill_err={gold_qa.get('pill_mismatches_remaining')} absent_err={gold_qa.get('pill_absent_large_diff_remaining')}",
            flush=True,
        )
        print(
            f"    Towers QA     : ok={towers_qa.get('towers_check_ok_pct')}% | "
            f"final={towers_qa.get('final_blue_towers')}-{towers_qa.get('final_red_towers')} | "
            f"occ={towers_qa.get('occluded_frames')} (cf={towers_qa.get('occluded_carry_forward_frames')}, null={towers_qa.get('occluded_prestart_null_frames')}) | "
            f"2nd_attempt={towers_qa.get('second_attempt_frames')} | stage2={towers_qa.get('stage2_resolved_frames')}/{towers_qa.get('stage2_verified_frames')} | "
            f"drops={towers_qa.get('monotonic_violations_remaining')} oor={towers_qa.get('out_of_range_remaining')}",
            flush=True,
        )
        print(
            f"    Kills QA      : ok={kills_qa.get('kills_check_ok_pct')}% | "
            f"final={kills_qa.get('final_blue_kills')}-{kills_qa.get('final_red_kills')} | "
            f"occ={kills_qa.get('occluded_frames')} (cf={kills_qa.get('occluded_carry_forward_frames')}, null={kills_qa.get('occluded_prestart_null_frames')}) | "
            f"2nd_attempt={kills_qa.get('second_attempt_frames')} | stage2={kills_qa.get('stage2_resolved_frames')}/{kills_qa.get('stage2_verified_frames')} | "
            f"drops={kills_qa.get('monotonic_violations_remaining')} oor={kills_qa.get('out_of_range_remaining')} | "
            f"feed={kills_qa.get('kill_events_matched_to_feed')}/{kills_qa.get('kill_events_total')} (replay={kills_qa.get('kill_events_unmatched_replay')}, unused={kills_qa.get('kill_feed_events_unused')})",
            flush=True,
        )
        print(
            f"    Baron QA      : ok={baron_qa.get('baron_check_ok_pct')}% | "
            f"events={baron_qa.get('baron_events_blue')}B/{baron_qa.get('baron_events_red')}R | "
            f"active={baron_qa.get('baron_active_frames_blue')}B/{baron_qa.get('baron_active_frames_red')}R | "
            f"stage2={baron_qa.get('stage2_resolved_frames')}/{baron_qa.get('stage2_verified_frames')} | "
            f"peeks={baron_qa.get('peek_backtracked_onsets')} bridged={baron_qa.get('replays_bridged')}",
            flush=True,
        )
        print(
            f"    Elder Buff QA : ok={elder_qa.get('elder_check_ok_pct')}% | "
            f"events={elder_qa.get('elder_events_blue')}B/{elder_qa.get('elder_events_red')}R | "
            f"active={elder_qa.get('elder_active_frames_blue')}B/{elder_qa.get('elder_active_frames_red')}R stk={elder_qa.get('elder_stacked_frames')} | "
            f"stage2={elder_qa.get('stage2_resolved_frames')}/{elder_qa.get('stage2_verified_frames')} | "
            f"peeks={elder_qa.get('peek_backtracked_onsets')} bridged={elder_qa.get('replays_bridged')} tmr_rec={elder_qa.get('timer_reconciled_frames')}",
            flush=True,
        )
        print(
            f"    Obj Timers QA : ok={obj_timers_qa.get('obj_timers_check_ok_pct')}% | "
            f"obs={obj_timers_qa.get('observed_frames')}/{obj_timers_qa.get('live_frames')} occ={obj_timers_qa.get('occluded_frames')} | "
            f"baron_resp={obj_timers_qa.get('baron_respawn_frames')} elder_resp={obj_timers_qa.get('elder_respawn_frames')} | "
            f"flicker={obj_timers_qa.get('flickers_fixed')} cd_rep={obj_timers_qa.get('countdown_repaired_frames')} viol={obj_timers_qa.get('countdown_violations_remaining')}",
            flush=True,
        )
        print(
            f"    Focus QA      : ok={focus_qa.get('focus_check_ok_pct')}% | "
            f"vis={focus_qa.get('focus_visible_frames')}/{focus_qa.get('live_rows')} occ={focus_qa.get('occluded_or_hidden_frames')} | "
            f"champs={focus_qa.get('unique_champions_count')} segs={focus_qa.get('focus_segments')} | "
            f"2nd={focus_qa.get('stage2_resolved_frames')}/{focus_qa.get('second_attempt_frames')} | "
            f"lv_drop={focus_qa.get('level_monotonic_violations_remaining')} rk_drop={focus_qa.get('rank_monotonic_violations_remaining')}",
            flush=True,
        )
        print(
            f"    Zone 3 QA     : ok={z3_qa.get('z3_check_ok_pct')}% | "
            f"live={z3_qa.get('live_frames')} (std={z3_qa.get('standard_frames')}, tf={z3_qa.get('teamfight_frames')}) | "
            f"summ_fix={z3_qa.get('summoner_flips_fixed')} ks={z3_qa.get('keystones_locked')}/10 rs={z3_qa.get('secondaries_locked')}/10 | "
            f"it_fix={z3_qa.get('item_flickers_fixed')} lv_fix={z3_qa.get('level_monotonic_fixes')} "
            f"s2={z3_qa.get('stage2_resolved_frames')}/{z3_qa.get('stage2_verified_frames')}",
            flush=True,
        )
        print(
            f"    Map QA        : ok={map_qa.get('map_check_ok_pct')}% | "
            f"tw_agree={map_qa.get('tower_top_hud_agreement_pct')}% pl_viol={map_qa.get('plate_monotonic_violations')} "
            f"inh_down={map_qa.get('inhibitors_destroyed')} | "
            f"champs meas={map_qa.get('champ_measured_pct')}% interp={map_qa.get('champ_interp_pct')}% dead={map_qa.get('champ_dead_pct')}% tp_anom={map_qa.get('champ_teleport_anomalies')} | "
            f"wards={map_qa.get('wards_total')} {map_qa.get('wards_by_type')} fog={map_qa.get('wards_fog_verified_pct')}% | "
            f"waves={map_qa.get('wave_coverage_pct')}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
