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
import concurrent.futures
import html
import json
import multiprocessing
import os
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
    JUNGLE_CAMP_COORDS,
    TOWER_COORDS,
    classify_hud_mode,
    detect_minimap_rect,
)
from ingame.ocr_digits import DigitReader  # noqa: E402
from ingame.zone_bottom_center import BottomCenterZoneExtractor, extract_bars_60fps  # noqa: E402
from ingame.zone_bottom_left import BottomLeftZoneExtractor  # noqa: E402
from ingame.zone_minimap import MinimapZoneExtractor  # noqa: E402
from ingame.zone_top import TopZoneExtractor  # noqa: E402


# ---------------------------------------------------------------------------
# Hardware Acceleration Auto-Probe
# ---------------------------------------------------------------------------

def probe_hwaccel(video: Path, preferred: str = "auto") -> str:
    """Verify which ffmpeg hardware decoder works cleanly on this video (fallback to CPU if none)."""
    if preferred == "none":
        return "none"
    order = ["d3d12va", "cuda", "d3d11va"] if preferred == "auto" else [preferred, "d3d12va", "d3d11va", "cuda"]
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

def _process_chunk_worker(args_tuple: tuple) -> tuple[int, list[dict[str, Any]], list[tuple[str, float, bytes, dict[str, Any]]]]:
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
    ) = args_tuple

    video = Path(video_str)
    dd_dir = Path(dd_dir_str)
    dur = max(0.2, end_sec - start_sec)
    frame_bytes = BASE_W * BASE_H * 3

    cmd = ["ffmpeg", "-v", "error"]
    if hwaccel and hwaccel != "none":
        cmd += ["-hwaccel", hwaccel]
    cmd += [
        "-ss", f"{max(0.0, start_sec):.3f}",
        "-t", f"{dur:.3f}",
        "-i", str(video),
        "-vf", f"fps={fps:.4f},scale={BASE_W}:{BASE_H}",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1",
    ]

    reader = DigitReader()
    top_ex = TopZoneExtractor(reader)
    bl_ex = BottomLeftZoneExtractor(reader, dd_dir, roster_champ_ids)
    bc_ex = BottomCenterZoneExtractor(reader, dd_dir)
    mm_ex = MinimapZoneExtractor(reader, dd_dir, roster_champ_ids)

    bx0, by0, bx1, by1 = BOT_CENTER_CROP
    rows: list[dict[str, Any]] = []
    captured: dict[str, tuple[str, float, bytes, dict[str, Any]]] = {}

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    idx = 0
    reported = 0
    REPORT_BATCH = 20

    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((BASE_H, BASE_W, 3)).copy()
            t_sec = round(start_sec + idx / fps, 3)

            hud_mode = classify_hud_mode(frame)
            row: dict[str, Any] = {
                "t_sec": t_sec,
                "t_hms": fmt_hms(t_sec),
                "hud_mode": hud_mode,
            }

            if hud_mode in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
                # 10x HP / Mana / XP bars directly from bottom-center crop!
                hp, mp, xp = extract_bars_60fps(frame[by0:by1, bx0:bx1], hud_mode)
                for i in range(10):
                    row[f"p{i}_hp_pct"] = None if np.isnan(hp[i]) else float(hp[i])
                    row[f"p{i}_mana_pct"] = None if np.isnan(mp[i]) else float(mp[i])
                    row[f"p{i}_xp_pct"] = None if np.isnan(xp[i]) else float(xp[i])

                # All 4 HUD zones!
                row.update(top_ex.extract(frame))
                row.update(bl_ex.extract(frame))
                row.update(bc_ex.extract(frame, hud_mode))
                row.update(mm_ex.extract(frame, t_sec))
            else:
                row["minimap_mode"] = detect_minimap_rect(frame)[0]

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

    return chunk_id, rows, list(captured.values())


def run_parallel_10fps_extraction(
    video: Path,
    start_sec: float,
    end_sec: float,
    fps: float,
    hwaccel: str,
    workers: int,
    roster_champ_ids: list[str],
    dd_dir: Path,
) -> tuple[list[dict[str, Any]], list[tuple[str, float, np.ndarray, dict[str, Any]]]]:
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

    if n_workers == 1:
        # Run inline without ProcessPool overhead when 1 worker
        q_local: queue.Queue = queue.Queue()
        # Stream with inline live progress
        chunk_id, rows, caps = _run_single_worker_with_progress(
            video, start_sec, end_sec, fps, hwaccel, roster_champ_ids, dd_dir, all_targets, total_frames_est
        )
        all_rows_by_chunk[chunk_id] = rows
        all_caps_raw.extend(caps)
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
                roster_champ_ids, str(dd_dir), prog_q, c_targets,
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
                cid, rows, caps = f.result()
                all_rows_by_chunk[cid] = rows
                all_caps_raw.extend(caps)

        print("  " + render_progress_bar(done_frames, max(done_frames, total_frames_est), time.time() - t0), flush=True)
        manager.shutdown()

    # Merge chunks chronologically & assign sequential sample_idx
    merged_rows: list[dict[str, Any]] = []
    for cid in sorted(all_rows_by_chunk.keys()):
        merged_rows.extend(all_rows_by_chunk[cid])
    merged_rows.sort(key=lambda r: r["t_sec"])
    for idx, r in enumerate(merged_rows):
        r["sample_idx"] = idx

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

    return merged_rows, decoded_caps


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
) -> tuple[int, list[dict[str, Any]], list[tuple[str, float, bytes, dict[str, Any]]]]:
    """Single-worker path with direct inline progress bar + ETA."""
    dur = max(0.2, end_sec - start_sec)
    frame_bytes = BASE_W * BASE_H * 3
    cmd = ["ffmpeg", "-v", "error"]
    if hwaccel and hwaccel != "none":
        cmd += ["-hwaccel", hwaccel]
    cmd += [
        "-ss", f"{max(0.0, start_sec):.3f}",
        "-t", f"{dur:.3f}",
        "-i", str(video),
        "-vf", f"fps={fps:.4f},scale={BASE_W}:{BASE_H}",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1",
    ]
    reader = DigitReader()
    top_ex = TopZoneExtractor(reader)
    bl_ex = BottomLeftZoneExtractor(reader, dd_dir, roster_champ_ids)
    bc_ex = BottomCenterZoneExtractor(reader, dd_dir)
    mm_ex = MinimapZoneExtractor(reader, dd_dir, roster_champ_ids)
    bx0, by0, bx1, by1 = BOT_CENTER_CROP

    rows: list[dict[str, Any]] = []
    captured: dict[str, tuple[str, float, bytes, dict[str, Any]]] = {}
    t0 = time.time()
    last_print = 0.0

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    idx = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((BASE_H, BASE_W, 3)).copy()
            t_sec = round(start_sec + idx / fps, 3)
            hud_mode = classify_hud_mode(frame)
            row: dict[str, Any] = {"t_sec": t_sec, "t_hms": fmt_hms(t_sec), "hud_mode": hud_mode}

            if hud_mode in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
                hp, mp, xp = extract_bars_60fps(frame[by0:by1, bx0:bx1], hud_mode)
                for i in range(10):
                    row[f"p{i}_hp_pct"] = None if np.isnan(hp[i]) else float(hp[i])
                    row[f"p{i}_mana_pct"] = None if np.isnan(mp[i]) else float(mp[i])
                    row[f"p{i}_xp_pct"] = None if np.isnan(xp[i]) else float(xp[i])
                row.update(top_ex.extract(frame))
                row.update(bl_ex.extract(frame))
                row.update(bc_ex.extract(frame, hud_mode))
                row.update(mm_ex.extract(frame, t_sec))
            else:
                row["minimap_mode"] = detect_minimap_rect(frame)[0]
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
    return 0, rows, list(captured.values())


# ---------------------------------------------------------------------------
# Parquet Writer, Verification Contact Sheet & Interactive HTML Viewer
# ---------------------------------------------------------------------------

def save_hud_parquet(hud_rows: list[dict[str, Any]], hud_path: Path) -> pd.DataFrame:
    flat_rows = []
    for r in hud_rows:
        fr = dict(r)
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
            f"Taken B={row.get('blue_dragons')} R={row.get('red_dragons')} | "
            f"Map: {row.get('minimap_mode')} Towers={row.get('map_blue_towers_alive')}/{row.get('map_red_towers_alive')} "
            f"Plates={row.get('map_blue_plates_total')}/{row.get('map_red_plates_total')} CampsUp={row.get('map_camps_up_count')}"
        )
        cv2.putText(hdr, obj_line, (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (150, 225, 255), 1, cv2.LINE_AA)

        sel_line = (
            f"SELECTED: {row.get('selected_champ')} Lv{row.get('selected_level')} "
            f"HP={row.get('selected_hp_cur')}/{row.get('selected_hp_max')} ({row.get('selected_hp_pct')}) "
            f"Res={row.get('selected_res_type')}:{row.get('selected_res_cur')}/{row.get('selected_res_max')} "
            f"AD={row.get('selected_ad')} AP={row.get('selected_ap')} AR={row.get('selected_armor')} "
            f"MR={row.get('selected_mr')} AS={row.get('selected_as')} MS={row.get('selected_ms')} "
            f"Ranks=({row.get('selected_q_rank')},{row.get('selected_w_rank')},{row.get('selected_e_rank')},{row.get('selected_r_rank')}) "
            f"Summs=({row.get('selected_summ1_id')},{row.get('selected_summ2_id')})"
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


def extract_timeline_events(df_10: pd.DataFrame, blue_team: str, red_team: str) -> list[dict[str, Any]]:
    """Extract clean debounced Kill, Tower, Drake, Voidgrub, and Baron events from the 10fps Parquet."""
    if df_10.empty:
        return []
    live = df_10[df_10["hud_mode"].isin([HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT])].reset_index(drop=True)
    if live.empty:
        return []

    events: list[dict[str, Any]] = []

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

    scan_monotonic("blue_kills", "kill", "blue", max_step=5, max_val=99)
    scan_monotonic("red_kills", "kill", "red", max_step=5, max_val=99)
    scan_monotonic("blue_towers", "tower", "blue", max_step=3, max_val=11)
    scan_monotonic("red_towers", "tower", "red", max_step=3, max_val=11)
    scan_monotonic("blue_grubs", "grub", "blue", max_step=2, max_val=3, max_clk=15 * 60)
    scan_monotonic("red_grubs", "grub", "red", max_step=2, max_val=3, max_clk=15 * 60)
    scan_monotonic("blue_dragon_count", "dragon", "blue", max_step=1, max_val=4)
    scan_monotonic("red_dragon_count", "dragon", "red", max_step=1, max_val=4)

    # Baron kill detection: top_obj_type == "baron" and timer resets to >= 300s (5:00..6:00) after being UP!
    if "top_obj_type" in live.columns and "top_obj_timer_sec" in live.columns:
        was_up = False
        last_baron_t = -999.0
        streak = 0
        for idx, r in live.iterrows():
            ot = r.get("top_obj_type")
            oup = bool(r.get("top_obj_up", False))
            otm = r.get("top_obj_timer_sec")
            t_s = float(r["t_sec"])
            if ot == "baron" and oup:
                was_up = True
                streak = 0
            elif ot == "baron" and pd.notna(otm) and 300 <= float(otm) <= 365 and (t_s - last_baron_t) > 180:
                streak += 1
                if streak >= 15 and was_up:
                    r0 = live.iloc[max(0, idx - 14)]
                    t0 = round(float(r0["t_sec"]), 1)
                    clk0 = int(r0["game_clock_sec"]) if pd.notna(r0.get("game_clock_sec")) else None
                    events.append({
                        "t_sec": t0,
                        "t_hms": fmt_hms(t0),
                        "game_clock_sec": clk0,
                        "type": "baron",
                        "side": "neutral",
                        "team": "BARON",
                        "value": 1,
                        "detail": "baron",
                        "label": "Baron Nashor Slain",
                    })
                    last_baron_t = t0
                    was_up = False
                    streak = 0
            else:
                streak = 0

    events.sort(key=lambda e: e["t_sec"])
    return events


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
    events = meta.get("events") or extract_timeline_events(df_10, meta["blue_team"], meta["red_team"])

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
                bool(r.get("top_obj_up", False)),
                None if pd.isna(r.get("top_obj_timer_sec")) else int(r["top_obj_timer_sec"]),
                None if pd.isna(r.get("dragon_next_type")) else str(r["dragon_next_type"]),
                bool(r.get("dragon_up", False)),
                None if pd.isna(r.get("dragon_timer_sec")) else int(r["dragon_timer_sec"]),
            ],
            "sel": {
                "c": None if pd.isna(r.get("selected_champ")) else str(r["selected_champ"]),
                "lv": None if pd.isna(r.get("selected_level")) else int(r["selected_level"]),
                "hp": [
                    None if pd.isna(r.get("selected_hp_cur")) else int(r["selected_hp_cur"]),
                    None if pd.isna(r.get("selected_hp_max")) else int(r["selected_hp_max"]),
                    None if pd.isna(r.get("selected_hp_pct")) else round(float(r["selected_hp_pct"]), 3),
                ],
                "res": [
                    None if pd.isna(r.get("selected_res_type")) else str(r["selected_res_type"]),
                    None if pd.isna(r.get("selected_res_cur")) else int(r["selected_res_cur"]),
                    None if pd.isna(r.get("selected_res_max")) else int(r["selected_res_max"]),
                ],
                "st": [
                    None if pd.isna(r.get("selected_ad")) else int(r["selected_ad"]),
                    None if pd.isna(r.get("selected_ap")) else int(r["selected_ap"]),
                    None if pd.isna(r.get("selected_armor")) else int(r["selected_armor"]),
                    None if pd.isna(r.get("selected_mr")) else int(r["selected_mr"]),
                    None if pd.isna(r.get("selected_as")) else round(float(r["selected_as"]), 2),
                    None if pd.isna(r.get("selected_ms")) else int(r["selected_ms"]),
                ],
                "sp": [
                    [None if pd.isna(r.get(f"selected_{k}_rank")) else int(r[f"selected_{k}_rank"]),
                     bool(r.get(f"selected_{k}_on_cd", False)),
                     None if pd.isna(r.get(f"selected_{k}_cd_sec")) else round(float(r[f"selected_{k}_cd_sec"]), 1)]
                    for k in ("q", "w", "e", "r")
                ],
                "sm": [
                    [None if pd.isna(r.get("selected_summ1_id")) else str(r["selected_summ1_id"]),
                     bool(r.get("selected_summ1_on_cd", False)),
                     None if pd.isna(r.get("selected_summ1_cd_sec")) else round(float(r["selected_summ1_cd_sec"]), 1)],
                    [None if pd.isna(r.get("selected_summ2_id")) else str(r["selected_summ2_id"]),
                     bool(r.get("selected_summ2_on_cd", False)),
                     None if pd.isna(r.get("selected_summ2_cd_sec")) else round(float(r["selected_summ2_cd_sec"]), 1)],
                ],
            },
            "lgd": [None if pd.isna(r.get(f"lane_gd_{k}")) else int(r[f"lane_gd_{k}"]) for k in ("top", "jng", "mid", "bot", "sup")],
        }

        players = []
        for i in range(10):
            players.append({
                "hp": None if pd.isna(r.get(f"p{i}_hp_pct")) else round(float(r[f"p{i}_hp_pct"]), 3),
                "mp": None if pd.isna(r.get(f"p{i}_mana_pct")) else round(float(r[f"p{i}_mana_pct"]), 3),
                "xp": None if pd.isna(r.get(f"p{i}_xp_pct")) else round(float(r[f"p{i}_xp_pct"]), 3),
                "lv": None if pd.isna(r.get(f"p{i}_level")) else int(r[f"p{i}_level"]),
                "u": bool(r.get(f"p{i}_ult_ready", False)),
                "s1": None if pd.isna(r.get(f"p{i}_summ1_id")) else str(r[f"p{i}_summ1_id"]),
                "s1r": bool(r.get(f"p{i}_summ1_ready", True)),
                "s2": None if pd.isna(r.get(f"p{i}_summ2_id")) else str(r[f"p{i}_summ2_id"]),
                "s2r": bool(r.get(f"p{i}_summ2_ready", True)),
                "cs": None if pd.isna(r.get(f"p{i}_cs")) else int(r[f"p{i}_cs"]),
                "kda": [
                    None if pd.isna(r.get(f"p{i}_kills")) else int(r[f"p{i}_kills"]),
                    None if pd.isna(r.get(f"p{i}_deaths")) else int(r[f"p{i}_deaths"]),
                    None if pd.isna(r.get(f"p{i}_assists")) else int(r[f"p{i}_assists"]),
                ],
                "vis": None if pd.isna(r.get(f"p{i}_vision")) else int(r[f"p{i}_vision"]),
                "x": None if pd.isna(r.get(f"p{i}_map_x")) else round(float(r[f"p{i}_map_x"]), 3),
                "y": None if pd.isna(r.get(f"p{i}_map_y")) else round(float(r[f"p{i}_map_y"]), 3),
                "mv": bool(r.get(f"p{i}_map_vis", False)),
                "ne": None if pd.isna(r.get(f"p{i}_nearest_enemy_dist")) else int(round(float(r[f"p{i}_nearest_enemy_dist"]))),
            })
        obj["p"] = players
        obj["tw"] = {
            tid: [bool(r.get(f"tower_{tid}_alive", False)), None if pd.isna(r.get(f"plate_{tid}")) else int(r[f"plate_{tid}"])]
            for tid in TOWER_COORDS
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

    try:
        rel_video = os.path.relpath(video_path, out_path.parent).replace("\\", "/")
    except ValueError:
        rel_video = video_path.name

    payload = json.dumps(
        {
            "meta": meta,
            "icons": icon_map,
            "map_bg": med_map_uri,
            "towers": {k: {"side": v[0], "tier": v[2], "x": v[3], "y": v[4]} for k, v in TOWER_COORDS.items()},
            "camps": {k: {"x": v[0], "y": v[1]} for k, v in JUNGLE_CAMP_COORDS.items()},
            "events": events,
            "tf_intervals": tf_intervals,
            "gd_curve": gd_curve,
            "samples": samples,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    title = html.escape(f"In-Game HUD Telemetry POC — Game {meta['game']} ({meta['blue_team']} vs {meta['red_team']})")

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>
  :root {{ --bg:#0a0d13; --p1:#121722; --p2:#192131; --bd:#273247; --tx:#edf2f8; --mu:#8ea0ba; --bl:#3b82f6; --rd:#ef4444; --gd:#f5c451; --gr:#22c55e; --pr:#a855f7; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--tx); }}
  header {{ display:flex; align-items:center; justify-content:space-between; padding:10px 16px; background:var(--p1); border-bottom:1px solid var(--bd); font-size:13px; }}
  .brand {{ font-weight:800; color:var(--gd); letter-spacing:.04em; }}
  .badge {{ padding:3px 8px; border-radius:4px; background:var(--p2); border:1px solid var(--bd); font-size:11px; color:var(--mu); }}
  main {{ display:grid; grid-template-columns:minmax(0,1.25fr) minmax(440px,1fr); gap:12px; padding:12px; align-items:start; }}
  @media (max-width:1200px) {{ main {{ grid-template-columns:1fr; }} }}
  .card {{ background:var(--p1); border:1px solid var(--bd); border-radius:10px; overflow:hidden; margin-bottom:12px; }}
  video {{ width:100%; display:block; background:#000; max-height:56vh; }}
  .bar-row {{ display:flex; justify-content:space-between; align-items:center; padding:8px 12px; border-top:1px solid var(--bd); font-size:12px; color:var(--mu); }}
  .top-hud {{ display:grid; grid-template-columns:1fr auto 1fr; gap:10px; align-items:center; padding:12px 14px; border-bottom:1px solid var(--bd); }}
  .t-side {{ display:flex; flex-direction:column; gap:4px; }}
  .t-side.r {{ align-items:flex-end; text-align:right; }}
  .t-tag {{ font-size:20px; font-weight:800; }}
  .t-stats {{ font-size:12px; color:var(--mu); }}
  .t-mid {{ text-align:center; }}
  .score {{ font-size:24px; font-weight:800; font-variant-numeric:tabular-nums; }}
  .clk {{ font-size:13px; color:var(--gd); font-weight:700; font-variant-numeric:tabular-nums; }}
  .obj-strip {{ display:flex; justify-content:space-between; padding:7px 14px; background:var(--p2); font-size:11px; color:var(--mu); border-bottom:1px solid var(--bd); flex-wrap:wrap; gap:8px; }}
  .roster {{ padding:10px 12px; display:flex; flex-direction:column; gap:6px; }}
  .lane-row {{ display:grid; grid-template-columns:1fr 56px 1fr; gap:6px; align-items:center; }}
  .pbox {{ display:grid; grid-template-columns:34px 1fr; gap:7px; align-items:center; padding:5px 7px; background:var(--p2); border-radius:6px; border:1px solid var(--bd); }}
  .pbox.b {{ border-left:3px solid var(--bl); }}
  .pbox.r {{ border-right:3px solid var(--rd); grid-template-columns:1fr 34px; text-align:right; }}
  .pbox.r img {{ order:2; }}
  .pbox img {{ width:34px; height:34px; border-radius:5px; }}
  .pname {{ font-size:11px; font-weight:700; display:flex; justify-content:space-between; gap:4px; }}
  .pbox.r .pname {{ flex-direction:row-reverse; }}
  .bars {{ display:flex; flex-direction:column; gap:2px; margin-top:3px; }}
  .btrack {{ height:4px; background:#0b0f17; border-radius:2px; overflow:hidden; }}
  .bfill {{ height:100%; }}
  .bfill.xp {{ background:var(--pr); }}
  .bfill.hp {{ background:var(--gr); }}
  .bfill.mp {{ background:#38bdf8; }}
  .pmeta {{ font-size:10px; color:var(--mu); margin-top:2px; font-variant-numeric:tabular-nums; }}
  .lgd {{ text-align:center; font-size:11px; font-weight:700; font-variant-numeric:tabular-nums; }}
  .lower-grid {{ display:grid; grid-template-columns:1fr 276px; gap:12px; padding:12px; border-top:1px solid var(--bd); }}
  @media (max-width:720px) {{ .lower-grid {{ grid-template-columns:1fr; }} }}
  .sel-box {{ background:var(--p2); border:1px solid var(--bd); border-radius:8px; padding:10px; font-size:12px; }}
  .sel-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:4px 10px; margin-top:6px; font-size:11px; color:var(--mu); }}
  .map-wrap {{ position:relative; width:270px; height:270px; border:1px solid var(--bd); border-radius:6px; overflow:hidden; background:#000; }}
  .map-wrap svg {{ position:absolute; inset:0; width:100%; height:100%; }}
  .btn {{ background:var(--p2); color:var(--tx); border:1px solid var(--bd); padding:5px 10px; border-radius:6px; cursor:pointer; font-size:12px; }}
  .tl-card {{ margin:0 12px 12px; }}
  .tl-head {{ display:flex; align-items:center; justify-content:space-between; gap:10px; padding:9px 14px; border-bottom:1px solid var(--bd); flex-wrap:wrap; }}
  .tl-filters {{ display:flex; gap:5px; flex-wrap:wrap; }}
  .fbtn {{ background:var(--p2); color:var(--mu); border:1px solid var(--bd); padding:3px 9px; border-radius:999px; font-size:11px; cursor:pointer; font-weight:600; }}
  .fbtn.active {{ color:#fff; border-color:var(--gd); background:#252d40; }}
  .tl-svg-wrap {{ padding:10px 14px 6px; position:relative; }}
  .tl-svg {{ width:100%; height:92px; display:block; cursor:pointer; background:#0c1018; border-radius:6px; border:1px solid var(--bd); }}
  .ev-feed {{ display:flex; gap:6px; flex-wrap:wrap; padding:8px 14px 12px; max-height:140px; overflow-y:auto; }}
  .ev-chip {{ display:inline-flex; align-items:center; gap:5px; padding:4px 9px; border-radius:999px; background:var(--p2); border:1px solid var(--bd); color:var(--tx); font-size:11px; cursor:pointer; }}
  .ev-chip:hover {{ border-color:var(--gd); }}
  .ev-chip.blue {{ border-left:3px solid var(--bl); }}
  .ev-chip.red {{ border-left:3px solid var(--rd); }}
  .ev-chip.neutral {{ border-left:3px solid var(--pr); }}
  .ev-chip.active {{ background:#26324a; border-color:var(--gd); }}
  .ev-chip .et {{ color:var(--mu); font-variant-numeric:tabular-nums; font-size:10px; }}
</style>
</head>
<body>
<header>
  <div class="brand">WORLDS 2026 IN-GAME TELEMETRY POC &bull; GAME {meta['game']} ({html.escape(meta['blue_team'])} vs {html.escape(meta['red_team'])})</div>
  <div style="display:flex;gap:8px;align-items:center">
    <span class="badge">10fps Full 4-Zone HUD &bull; {meta['rows_10fps']:,} samples</span>
    <button class="btn" id="jumpStart">Jump to Game Start</button>
    <label class="btn">Load MP4 <input id="fp" type="file" accept="video/*" hidden /></label>
  </div>
</header>
<main>
  <div>
    <div class="card">
      <video id="vid" controls preload="metadata" src="{html.escape(rel_video)}"></video>
      <div class="bar-row">
        <span id="vTime">Video: 0:00:00</span>
        <span id="modeBadge" class="badge">MODE: —</span>
      </div>
    </div>
    <div class="card">
      <div class="lower-grid">
        <div class="sel-box" id="selBox">Selected Champion: —</div>
        <div>
          <div class="map-wrap">
            <img id="mapBg" style="width:270px;height:270px;opacity:.62;display:block" />
            <svg id="mapSvg" viewBox="0 0 270 270"></svg>
          </div>
          <div id="minionsTxt" style="font-size:10px;color:var(--mu);margin-top:6px"></div>
        </div>
      </div>
    </div>
  </div>
  <div class="card">
    <div class="top-hud" id="topHud"></div>
    <div class="obj-strip" id="objStrip"></div>
    <div class="roster" id="rosterBox"></div>
  </div>
</main>
<div class="card tl-card">
  <div class="tl-head">
    <span style="font-size:12px;font-weight:700;letter-spacing:.04em;color:var(--gd)">INTERACTIVE GAME TIMELINE &bull; GOLD DIFF + EVENTS (click bar or event to seek)</span>
    <div class="tl-filters" id="tlFilters">
      <button class="fbtn active" data-f="all">All</button>
      <button class="fbtn" data-f="kill">Kills</button>
      <button class="fbtn" data-f="tower">Towers</button>
      <button class="fbtn" data-f="dragon">Drakes</button>
      <button class="fbtn" data-f="baron">Baron / Grubs</button>
    </div>
  </div>
  <div class="tl-svg-wrap">
    <svg id="tlSvg" class="tl-svg" viewBox="0 0 1000 92" preserveAspectRatio="none"></svg>
  </div>
  <div class="ev-feed" id="evFeed"></div>
</div>
<script>
const D = {payload};
const vid = document.getElementById('vid');
const mapBg = document.getElementById('mapBg');
const mapSvg = document.getElementById('mapSvg');
const topHud = document.getElementById('topHud');
const objStrip = document.getElementById('objStrip');
const rosterBox = document.getElementById('rosterBox');
const selBox = document.getElementById('selBox');
const minionsTxt = document.getElementById('minionsTxt');
const vTime = document.getElementById('vTime');
const modeBadge = document.getElementById('modeBadge');
const tlSvg = document.getElementById('tlSvg');
const evFeed = document.getElementById('evFeed');
const tlFilters = document.getElementById('tlFilters');
mapBg.src = D.map_bg || '';

let focusIdx = 0;
let activeFilter = 'all';

function tToX(t) {{
  const t0 = D.meta.window_start_sec, t1 = D.meta.window_end_sec;
  return Math.max(0, Math.min(1000, ((t - t0) / Math.max(1, t1 - t0)) * 1000));
}}

function matchFilter(ev) {{
  if (activeFilter === 'all') return true;
  if (activeFilter === 'baron') return ev.type === 'baron' || ev.type === 'grub';
  return ev.type === activeFilter;
}}

function renderTimeline(curT) {{
  const t0 = D.meta.window_start_sec, t1 = D.meta.window_end_sec;
  let svg = '';
  // Teamfight & replay background bands
  for (const [a, b] of (D.tf_intervals || [])) {{
    const x0 = tToX(a), x1 = tToX(b);
    svg += `<rect x="${{x0}}" y="0" width="${{Math.max(2, x1-x0)}}" height="92" fill="#f5c451" opacity="0.12"><title>Teamfight HUD</title></rect>`;
  }}
  for (const [a, b] of (D.meta.replay_intervals_sec || [])) {{
    const x0 = tToX(a), x1 = tToX(b);
    svg += `<rect x="${{x0}}" y="0" width="${{Math.max(2, x1-x0)}}" height="92" fill="#94a3b8" opacity="0.14"><title>Replay</title></rect>`;
  }}
  // Zero baseline for gold diff
  svg += `<line x1="0" y1="46" x2="1000" y2="46" stroke="#273247" stroke-width="1" />`;
  // Gold diff curve
  const gd = D.gd_curve || [];
  if (gd.length > 1) {{
    const maxG = Math.max(3, ...gd.map(p => Math.abs(p[1])));
    const pts = gd.map(p => `${{tToX(p[0]).toFixed(1)}},${{(46 - (p[1]/maxG)*34).toFixed(1)}}`).join(' ');
    svg += `<polyline fill="none" stroke="#60a5fa" stroke-width="1.6" points="${{pts}}" opacity="0.9" />`;
    svg += `<text x="6" y="13" font-size="9" fill="#60a5fa">+${{maxG.toFixed(0)}}K ${{D.meta.blue_team}}</text>`;
    svg += `<text x="6" y="86" font-size="9" fill="#f87171">+${{maxG.toFixed(0)}}K ${{D.meta.red_team}}</text>`;
  }}
  // Event markers
  const evs = (D.events || []).filter(matchFilter);
  for (const ev of evs) {{
    const x = tToX(ev.t_sec);
    const col = ev.type === 'baron' ? '#c084fc' : (ev.type === 'dragon' ? '#2dd4bf' : (ev.side === 'blue' ? '#3b82f6' : '#ef4444'));
    const y = ev.type === 'kill' ? (ev.side === 'blue' ? 24 : 68) : (ev.type === 'tower' ? (ev.side === 'blue' ? 35 : 57) : 46);
    const r = ev.type === 'baron' || ev.type === 'dragon' ? 5 : 3.2;
    svg += `<circle cx="${{x}}" cy="${{y}}" r="${{r}}" fill="${{col}}" stroke="#0a0d13" stroke-width="1" onclick="event.stopPropagation();vid.currentTime=${{Math.max(t0, ev.t_sec - 3)}};render()"><title>${{clkFmt(ev.game_clock_sec)}} — ${{ev.label}}</title></circle>`;
  }}
  // Live playhead cursor
  const px = tToX(curT);
  svg += `<line x1="${{px}}" y1="0" x2="${{px}}" y2="92" stroke="#f5c451" stroke-width="2" />`;
  tlSvg.innerHTML = svg;

  // Clickable event chips
  evFeed.innerHTML = evs.map(ev => {{
    const active = Math.abs(curT - ev.t_sec) <= 4.0 ? 'active' : '';
    const icon = ev.type === 'dragon' ? '🐉' : (ev.type === 'baron' ? '👾' : (ev.type === 'tower' ? '🗼' : (ev.type === 'grub' ? '🟣' : '⚔️')));
    return `<button class="ev-chip ${{ev.side}} ${{active}}" data-t="${{Math.max(t0, ev.t_sec - 3)}}"><span class="et">${{clkFmt(ev.game_clock_sec)}}</span><span>${{icon}} ${{ev.label}}</span></button>`;
  }}).join('');
  evFeed.querySelectorAll('.ev-chip').forEach(btn => {{
    btn.addEventListener('click', () => {{ vid.currentTime = Number(btn.dataset.t); render(); }});
  }});
}}

tlSvg.addEventListener('click', (e) => {{
  const rect = tlSvg.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  vid.currentTime = D.meta.window_start_sec + frac * (D.meta.window_end_sec - D.meta.window_start_sec);
  render();
}});
tlFilters.querySelectorAll('.fbtn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    activeFilter = btn.dataset.f;
    tlFilters.querySelectorAll('.fbtn').forEach(b => b.classList.toggle('active', b === btn));
    render();
  }});
}});

function hms(s) {{ s = Math.max(0, Math.round(s)); const h=Math.floor(s/3600), m=Math.floor((s%3600)/60), sc=s%60; return h+':'+String(m).padStart(2,'0')+':'+String(sc).padStart(2,'0'); }}
function clkFmt(s) {{ if (s==null) return '--:--'; return String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0'); }}

function findSample(t) {{
  const arr = D.samples;
  if (!arr.length) return null;
  let lo = 0, hi = arr.length - 1;
  while (lo < hi) {{
    const mid = (lo + hi + 1) >> 1;
    if (arr[mid].t <= t + 0.05) lo = mid; else hi = mid - 1;
  }}
  return arr[lo];
}}

function render() {{
  const t = vid.currentTime || D.meta.window_start_sec;
  vTime.textContent = 'Video: ' + hms(t) + ' (' + t.toFixed(1) + 's)';
  const s = findSample(t);
  if (!s) return;
  modeBadge.textContent = 'HUD: ' + s.m.toUpperCase();
  modeBadge.style.color = s.m === 'replay' ? '#f87171' : (s.m === 'teamfight' ? '#f5c451' : '#22c55e');

  const gdStr = s.gd == null ? '' : (s.gd > 0 ? `+${{s.gd}}K Blue` : (s.gd < 0 ? `+${{Math.abs(s.gd)}}K Red` : 'Even'));
  topHud.innerHTML = `
    <div class="t-side">
      <div class="t-tag" style="color:var(--bl)">${{D.meta.blue_team}}</div>
      <div class="t-stats">Gold ${{s.bg ?? '?'}}K &bull; Towers ${{s.bt ?? '?'}} &bull; Grubs ${{s.bgr ?? '?'}}</div>
      <div class="t-stats">Dragons: ${{s.bd || 'none'}}</div>
    </div>
    <div class="t-mid">
      <div class="score">${{s.bk ?? '-'}} &ndash; ${{s.rk ?? '-'}}</div>
      <div class="clk">${{clkFmt(s.clk)}}</div>
      <div class="t-stats">${{gdStr}}</div>
    </div>
    <div class="t-side r">
      <div class="t-tag" style="color:var(--rd)">${{D.meta.red_team}}</div>
      <div class="t-stats">Gold ${{s.rg ?? '?'}}K &bull; Towers ${{s.rt ?? '?'}} &bull; Grubs ${{s.rgr ?? '?'}}</div>
      <div class="t-stats">Dragons: ${{s.rd || 'none'}}</div>
    </div>`;

  const [ot, oup, otm, dt, dup, dtm] = s.obj || [];
  objStrip.innerHTML = `
    <span>Top Pit: <b>${{ot || '—'}}</b> (${{oup ? 'UP' : (otm != null ? clkFmt(otm) : '—')}})</span>
    <span>Dragon Pit: <b>${{dt || '—'}}</b> (${{dup ? 'UP' : (dtm != null ? clkFmt(dtm) : '—')}})</span>
    <span>Click a player to inspect minimap distances</span>`;

  let rh = '';
  for (let i = 0; i < 5; i++) {{
    const bp = s.p[i], rp = s.p[i + 5];
    const br = D.meta.roster[i], rr = D.meta.roster[i + 5];
    const lgd = s.lgd[i];
    const lgdCol = lgd > 0 ? 'var(--bl)' : (lgd < 0 ? 'var(--rd)' : 'var(--mu)');
    const lgdTxt = lgd == null ? '—' : (Math.abs(lgd) >= 1000 ? (Math.abs(lgd)/1000).toFixed(1)+'K' : Math.abs(lgd));
    const cell = (cls, p, r, idx) => `
      <div class="pbox ${{cls}}" style="cursor:pointer;${{focusIdx===idx?'outline:1px solid var(--gd)':''}}" onclick="focusIdx=${{idx}};render()">
        <img src="${{D.icons[r.champion_id]||''}}" />
        <div>
          <div class="pname"><span>${{r.name}} <span style="color:var(--mu);font-weight:400">Lv${{p.lv??'?'}}</span></span><span style="color:${{p.u?'var(--gd)':'var(--mu)'}}">${{p.u?'ULT UP':'ULT CD'}}</span></div>
          <div class="bars">
            <div class="btrack"><div class="bfill xp" style="width:${{Math.round((p.xp??0)*100)}}%"></div></div>
            <div class="btrack"><div class="bfill hp" style="width:${{Math.round((p.hp??0)*100)}}%"></div></div>
            <div class="btrack"><div class="bfill mp" style="width:${{Math.round((p.mp??0)*100)}}%"></div></div>
          </div>
          <div class="pmeta">CS ${{p.cs??'-'}} &bull; ${{p.kda[0]??'-'}}/${{p.kda[1]??'-'}}/${{p.kda[2]??'-'}} &bull; V${{p.vis??'-'}} &bull; ${{(p.s1||'?')[0]}}/${{(p.s2||'?')[0]}} &bull; d=${{p.ne??'-'}}</div>
        </div>
      </div>`;
    rh += `<div class="lane-row">${{cell('b', bp, br, i)}}<div class="lgd" style="color:${{lgdCol}}">${{lgdTxt}}</div>${{cell('r', rp, rr, i+5)}}</div>`;
  }}
  rosterBox.innerHTML = rh;

  const sel = s.sel;
  if (sel && sel.c) {{
    const spLbl = ['Q','W','E','R'].map((k, idx) => `${{k}}:${{sel.sp[idx][0]??'?'}}${{sel.sp[idx][1]?' (CD'+(sel.sp[idx][2]??'')+')':''}}`).join(' &bull; ');
    selBox.innerHTML = `
      <div style="display:flex;align-items:center;gap:8px">
        <img src="${{D.icons[sel.c]||''}}" style="width:36px;height:36px;border-radius:5px" />
        <div><b>${{sel.c}}</b> Lv ${{sel.lv??'?'}}<div style="font-size:11px;color:var(--gr)">HP: ${{sel.hp[0]??'?'}} / ${{sel.hp[1]??'?'}} (${{Math.round((sel.hp[2]??0)*100)}}%)</div><div style="font-size:11px;color:#38bdf8">${{sel.res[0]||'Res'}}: ${{sel.res[1]??'?'}} / ${{sel.res[2]??'?'}}</div></div>
      </div>
      <div class="sel-grid">
        <span>AD: <b>${{sel.st[0]??'?'}}</b></span><span>AP: <b>${{sel.st[1]??'?'}}</b></span>
        <span>Armor: <b>${{sel.st[2]??'?'}}</b></span><span>MR: <b>${{sel.st[3]??'?'}}</b></span>
        <span>AS: <b>${{sel.st[4]??'?'}}</b></span><span>MS: <b>${{sel.st[5]??'?'}}</b></span>
      </div>
      <div style="margin-top:6px;font-size:11px;color:var(--gd)">${{spLbl}}</div>
      <div style="margin-top:4px;font-size:11px;color:var(--mu)">Summs: ${{sel.sm[0][0]||'?'}} (${{sel.sm[0][1]?'CD '+(sel.sm[0][2]??''):'UP'}}) &bull; ${{sel.sm[1][0]||'?'}} (${{sel.sm[1][1]?'CD '+(sel.sm[1][2]??''):'UP'}})</div>`;
  }} else {{
    selBox.innerHTML = `<div style="color:var(--mu)">Selected Champion: unavailable (${{s.m}})</div>`;
  }}

  let svg = '';
  for (const [cid, cpos] of Object.entries(D.camps)) {{
    const st = s.cp[cid];
    if (st === 'up' || st === 'respawning') {{
      const col = st === 'up' ? '#f59e0b' : '#cbd5e1';
      svg += `<circle cx="${{cpos.x*270}}" cy="${{cpos.y*270}}" r="3.5" fill="${{col}}" opacity="0.9"><title>${{cid}}: ${{st}}</title></circle>`;
    }}
  }}
  for (const [tid, tpos] of Object.entries(D.towers)) {{
    const [alive, pl] = s.tw[tid] || [false, 0];
    if (alive) {{
      const col = tpos.side === 'blue' ? '#60a5fa' : '#f87171';
      const x = tpos.x*270, y = tpos.y*270;
      svg += `<rect x="${{x-4}}" y="${{y-4}}" width="8" height="8" rx="1.5" fill="${{col}}" stroke="#000" stroke-width="1"><title>${{tid}} plates=${{pl}}</title></rect>`;
      if (pl > 0) svg += `<text x="${{x}}" y="${{y+3}}" font-size="7" font-weight="700" text-anchor="middle" fill="#000">${{pl}}</text>`;
    }}
  }}
  const fp = s.p[focusIdx];
  if (fp && fp.x != null) {{
    for (let j = 0; j < 10; j++) {{
      if ((focusIdx < 5) === (j < 5)) continue;
      const op = s.p[j];
      if (op && op.x != null) {{
        const dist = Math.round(Math.hypot((fp.x - op.x)*15000, (fp.y - op.y)*15000));
        svg += `<line x1="${{fp.x*270}}" y1="${{fp.y*270}}" x2="${{op.x*270}}" y2="${{op.y*270}}" stroke="#f5c451" stroke-width="1" stroke-dasharray="3,2" opacity="0.7" />`;
        svg += `<text x="${{(fp.x+op.x)*135}}" y="${{(fp.y+op.y)*135}}" font-size="8" fill="#fde047" text-anchor="middle">${{dist}}</text>`;
      }}
    }}
  }}
  for (let i = 0; i < 10; i++) {{
    const p = s.p[i], r = D.meta.roster[i];
    if (p.x == null) continue;
    const x = p.x*270, y = p.y*270;
    const col = i < 5 ? '#3b82f6' : '#ef4444';
    const op = p.mv ? '1' : '0.45';
    svg += `<g opacity="${{op}}" style="cursor:pointer" onclick="focusIdx=${{i}};render()"><circle cx="${{x}}" cy="${{y}}" r="9" fill="#0b0e14" stroke="${{i===focusIdx?'#f5c451':col}}" stroke-width="2" /><text x="${{x}}" y="${{y+3}}" font-size="7" font-weight="700" text-anchor="middle" fill="#fff">${{r.champion_id.slice(0,3)}}</text></g>`;
  }}
  mapSvg.innerHTML = svg;

  const mn = s.mn;
  minionsTxt.innerHTML = `Minions — Top: B${{mn.top_b[0]}}/R${{mn.top_r[0]}} &bull; Mid: B${{mn.mid_b[0]}}/R${{mn.mid_r[0]}} &bull; Bot: B${{mn.bot_b[0]}}/R${{mn.bot_r[0]}}`;
  renderTimeline(t);
}}

document.getElementById('jumpStart').addEventListener('click', () => {{ vid.currentTime = D.meta.window_start_sec; render(); }});
vid.addEventListener('timeupdate', render);
vid.addEventListener('seeked', render);
document.getElementById('fp').addEventListener('change', (e) => {{ const f=e.target.files[0]; if(f){{ vid.src=URL.createObjectURL(f); render(); }} }});
vid.addEventListener('loadedmetadata', () => {{ if (vid.currentTime < D.meta.window_start_sec) vid.currentTime = D.meta.window_start_sec; render(); }});
render();
</script>
</body>
</html>
"""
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
    parser.add_argument("--workers", type=int, default=4, help="Parallel chunk workers (default: 4)")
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
        meta_path = out_dir / f"{video.stem}{suffix}.ingame_meta.json"
        sheet_path = out_dir / f"{video.stem}{suffix}.ingame_summary.png"
        html_path = out_dir / f"{video.stem}{suffix}.ingame_viewer.html"

        if args.rebuild_viewer:
            if not hud_path.exists() or not meta_path.exists():
                raise SystemExit(f"Existing Parquet/meta not found for --rebuild-viewer: {hud_path}")
            df_10 = pd.read_parquet(str(hud_path))
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["events"] = extract_timeline_events(df_10, meta["blue_team"], meta["red_team"])
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            generate_ingame_html_viewer(meta, df_10, video, dd_dir, html_path)
            print(f"Rebuilt HTML viewer with {len(meta['events'])} timeline events -> {html_path}", flush=True)
            continue

        t_all = time.time()
        print(
            f"\n=== [Game {gnum}] {g_draft['blue_side']['team']} vs {g_draft['red_side']['team']} | "
            f"Window {fmt_hms(ig_start)}..{fmt_hms(ig_end)} ({ig_end - ig_start:.1f}s) | {args.fps:.0f}fps single-pass ===",
            flush=True,
        )

        hud_rows, captured = run_parallel_10fps_extraction(
            video, ig_start, ig_end, args.fps, hwaccel, args.workers, roster_champ_ids, dd_dir
        )

        df_10 = save_hud_parquet(hud_rows, hud_path)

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
            "events": extract_timeline_events(df_10, g_draft["blue_side"]["team"], g_draft["red_side"]["team"]),
            "roster": roster,
            "files": {
                "hud_10fps_parquet": hud_path.name,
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


if __name__ == "__main__":
    main()
