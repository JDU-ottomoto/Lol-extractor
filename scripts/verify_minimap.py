#!/usr/bin/env python3
"""Verify Zone 4 Minimap Stage-1 + Stage-2 telemetry, wards.parquet, HTML viewer, and Games 1-4."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from analyze_draft import DEFAULT_DDRAGON_VERSION, map_segments_to_trimmed_timeline  # noqa: E402
from ingame.layout import (  # noqa: E402
    HUD_MODE_REPLAY,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    INHIBITOR_COORDS,
    JUNGLE_CAMP_COORDS,
    LANE_POLYLINES,
    TOWER_COORDS,
    classify_hud_mode,
    detect_minimap_rect,
)
from ingame.ocr_digits import DigitReader  # noqa: E402
from ingame.zone_minimap import CANON_MAP_SZ, MinimapZoneExtractor  # noqa: E402


def grab_frame(video: Path, t_sec: float) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{t_sec:.3f}", "-i", str(video),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, np.uint8).reshape((1080, 1920, 3))


def draw_overlay_from_row(mm_bgr: np.ndarray, row: dict[str, Any], roster: list[dict[str, Any]], wards_by_id: dict[str, dict[str, Any]]) -> np.ndarray:
    """Draw extracted Zone 4 telemetry onto a 270x270 minimap copy."""
    vis = cv2.resize(mm_bgr, (CANON_MAP_SZ, CANON_MAP_SZ), interpolation=cv2.INTER_AREA).copy()

    # Lane wave fronts
    for lane, pts in LANE_POLYLINES.items():
        seg_lens = [math.hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:])]
        tot = sum(seg_lens) + 1e-6

        def _pt(p: float) -> tuple[int, int]:
            tgt = max(0.0, min(1.0, p)) * tot
            for (x0, y0), (x1, y1), sl in zip(pts[:-1], pts[1:], seg_lens):
                if tgt <= sl:
                    t = tgt / max(sl, 1e-6)
                    return int(round((x0 + t * (x1 - x0)) * CANON_MAP_SZ)), int(round((y0 + t * (y1 - y0)) * CANON_MAP_SZ))
                tgt -= sl
            return int(round(pts[-1][0] * CANON_MAP_SZ)), int(round(pts[-1][1] * CANON_MAP_SZ))

        cl = row.get(f"wave_{lane}_clash_pos")
        if cl is not None and not (isinstance(cl, float) and math.isnan(cl)):
            px, py = _pt(float(cl))
            cv2.circle(vis, (px, py), 5, (81, 196, 245), -1)
        else:
            for side, col in (("blue", (248, 189, 56)), ("red", (113, 113, 248))):
                fp = row.get(f"wave_{lane}_{side}_front")
                if fp is not None and not (isinstance(fp, float) and math.isnan(fp)):
                    px, py = _pt(float(fp))
                    cv2.circle(vis, (px, py), 3, col, -1)

    # Towers & plates
    for tid, (side, _lane, tier, nx, ny) in TOWER_COORDS.items():
        if row.get(f"tower_{tid}_alive"):
            tx, ty = int(round(nx * CANON_MAP_SZ)), int(round(ny * CANON_MAP_SZ))
            col = (250, 165, 96) if side == "blue" else (113, 113, 248)
            cv2.rectangle(vis, (tx - 5, ty - 5), (tx + 5, ty + 5), col, 1)
            pl = row.get(f"plate_{tid}")
            if tier in (1, 2, 3) and pl is not None and not (isinstance(pl, float) and math.isnan(pl)) and int(pl) > 0:
                cv2.putText(vis, str(int(pl)), (tx - 3, ty + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 1, cv2.LINE_AA)

    # Inhibitors
    for iid, (side, _lane, nx, ny) in INHIBITOR_COORDS.items():
        ix, iy = int(round(nx * CANON_MAP_SZ)), int(round(ny * CANON_MAP_SZ))
        if row.get(f"inhib_{iid}_alive"):
            col = (255, 200, 50) if side == "blue" else (80, 80, 255)
            cv2.circle(vis, (ix, iy), 6, col, 1)
        else:
            cv2.circle(vis, (ix, iy), 6, (255, 255, 255), 2)
            rsec = row.get(f"inhib_{iid}_respawn_sec")
            if rsec is not None and not (isinstance(rsec, float) and math.isnan(rsec)):
                cv2.putText(vis, str(int(rsec)), (ix - 8, iy + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 255, 255), 1, cv2.LINE_AA)

    # Wards
    aw_raw = str(row.get("active_ward_ids") or "") if pd.notna(row.get("active_ward_ids")) else ""
    for wid in [x for x in aw_raw.split(",") if x]:
        w = wards_by_id.get(wid)
        if not w:
            continue
        wx, wy = int(round(float(w["map_x"]) * CANON_MAP_SZ)), int(round(float(w["map_y"]) * CANON_MAP_SZ))
        col = (255, 230, 60) if w["side"] == "blue" else (120, 80, 255)
        wt = w["ward_type"]
        if wt == "control":
            pts = np.array([[wx, wy - 4], [wx + 4, wy], [wx, wy + 4], [wx - 4, wy]], np.int32)
            cv2.polylines(vis, [pts], True, col, 1)
        elif wt == "farsight":
            cv2.circle(vis, (wx, wy), 4, (255, 255, 255), 1)
            cv2.circle(vis, (wx, wy), 2, col, -1)
        else:
            cv2.drawMarker(vis, (wx, wy), col, cv2.MARKER_DIAMOND, 6, 1)

    # Champions
    for i in range(10):
        st = str(row.get(f"p{i}_map_state") or "hidden")
        nx, ny = row.get(f"p{i}_map_x"), row.get(f"p{i}_map_y")
        if nx is None or ny is None or (isinstance(nx, float) and math.isnan(nx)):
            continue
        cx, cy = int(round(float(nx) * CANON_MAP_SZ)), int(round(float(ny) * CANON_MAP_SZ))
        col = (255, 200, 0) if i < 5 else (0, 80, 255)
        if st == "occluded_interp":
            col = (0, 220, 255)
        elif st == "partial":
            col = (140, 255, 140) if i < 5 else (140, 140, 255)
        cv2.circle(vis, (cx, cy), 10, col, 1 if st == "occluded_interp" else 2)
        tag = roster[i]["champion_id"][:3] + ("" if st == "visible" else f"({st[0]})")
        cv2.putText(vis, tag, (max(2, cx - 12), max(10, cy - 11)), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 1, cv2.LINE_AA)

    return vis


def check_html_viewer(html_path: Path, expected_video_name: str) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not html_path.exists():
        return False, [f"Missing HTML viewer: {html_path}"]
    txt = html_path.read_text(encoding="utf-8")
    print(f"HTML Viewer: {html_path.name} ({html_path.stat().st_size / 1e6:.2f} MB)")
    m_vid = re.search(r'<video[^>]*src="([^"]+)"', txt)
    if not m_vid:
        errs.append("No <video src=...> tag found")
    elif m_vid.group(1) != expected_video_name:
        errs.append(f"Unexpected video src={m_vid.group(1)!r}, expected {expected_video_name!r}")
    else:
        print(f"  video src OK: {m_vid.group(1)}")

    for tok in ("waveCols", "tower_lane_progress", "inhibitors", "wards", "occluded (interp)", "wc-track"):
        if tok not in txt:
            errs.append(f"Missing expected viewer token: {tok}")

    m_js = re.search(r"<script>([\s\S]*?)</script>", txt)
    if not m_js:
        errs.append("No <script> block found")
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(m_js.group(1))
            tmp_js = Path(tf.name)
        try:
            res = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True)
            if res.returncode != 0:
                errs.append(f"node --check failed: {res.stderr.strip()}")
            else:
                print("  node --check OK (exit 0)")
        finally:
            tmp_js.unlink(missing_ok=True)
    return len(errs) == 0, errs


def render_g1_verify_sheet(
    df: pd.DataFrame,
    meta: dict[str, Any],
    wards_by_id: dict[str, dict[str, Any]],
    video_g1: Path,
    out_path: Path,
) -> None:
    roster = meta["roster"]
    panels = []
    for t_target in (650.0, 776.5, 1900.0, 2200.0, 2400.0, 2835.0):
        idx = int((df["t_sec"] - t_target).abs().idxmin())
        row = df.iloc[idx].to_dict()
        t_s = float(row["t_sec"])
        fr = grab_frame(video_g1, t_s)
        mm_mode, (x0, y0, x1, y1) = detect_minimap_rect(fr)
        mm_raw = cv2.resize(fr[y0:y1, x0:x1], (CANON_MAP_SZ, CANON_MAP_SZ), interpolation=cv2.INTER_AREA)
        mm_ov = draw_overlay_from_row(mm_raw, row, roster, wards_by_id)
        pair = np.hstack([mm_raw, mm_ov])
        hdr = np.full((34, pair.shape[1], 3), (18, 22, 30), dtype=np.uint8)
        tw_b, tw_r = row.get("map_blue_towers_alive"), row.get("map_red_towers_alive")
        wb, wr = row.get("wards_blue_total"), row.get("wards_red_total")
        in_r = row.get("map_red_inhibs_alive")
        cv2.putText(
            hdr,
            f"t={t_s:.1f}s ({mm_mode}) | Tw B{tw_b}/R{tw_r} InhR{in_r} | Wd B{wb}/R{wr}",
            (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 235, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            hdr,
            f"Wv top={row.get('wave_top_state')} mid={row.get('wave_mid_state')} bot={row.get('wave_bot_state')}",
            (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (210, 220, 240), 1, cv2.LINE_AA,
        )
        panels.append(np.vstack([hdr, pair]))
    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:4]), np.hstack(panels[4:6])])
    cv2.imwrite(str(out_path), grid)
    print(f"Saved {out_path}")


def run_cross_game_checks(
    bo5_video: Path,
    seg_path: Path,
    draft_path: Path,
    dd_dir: Path,
    out_path: Path,
) -> tuple[bool, list[str]]:
    errs: list[str] = []
    seg_data = json.loads(seg_path.read_text(encoding="utf-8"))
    draft_data = json.loads(draft_path.read_text(encoding="utf-8"))
    gr = {g["game"]: g for g in map_segments_to_trimmed_timeline(seg_data)}
    games = {g["game"]: g for g in draft_data["games"]}
    reader = DigitReader()

    print("\n=== Cross-Game Minimap Checks (Games 1-4) ===")
    tiles = []
    for gnum in (1, 2, 3, 4):
        g_d = games[gnum]
        roster = [
            {"champion_id": p["champion_id"], "name": p["name"]}
            for p in (g_d["blue_side"]["players"] + g_d["red_side"]["players"])
        ]
        r_ids = [r["champion_id"] for r in roster]
        mm_ex = MinimapZoneExtractor(reader, dd_dir, r_ids)
        gs, ge = float(gr[gnum]["in_game_start_sec"]), float(gr[gnum]["game_end_sec"])
        t_pick = gs + (ge - gs) * 0.55
        fr = grab_frame(bo5_video, t_pick)
        mode = classify_hud_mode(fr)
        if mode not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
            t_pick = gs + (ge - gs) * 0.48
            fr = grab_frame(bo5_video, t_pick)
        res = mm_ex.extract(fr, t_pick)
        mm_mode, (x0, y0, x1, y1) = detect_minimap_rect(fr)
        mm_raw = cv2.resize(fr[y0:y1, x0:x1], (CANON_MAP_SZ, CANON_MAP_SZ), interpolation=cv2.INTER_AREA)
        vis = mm_raw.copy()
        n_det = sum(1 for i in range(10) if res.get(f"p{i}_map_meas"))
        n_peel = sum(1 for i in range(10) if res.get(f"p{i}_map_state") == "partial")
        n_ward = len(res.get("_mm_ward_obs") or [])
        n_tw = sum(1 for tid in TOWER_COORDS if res.get(f"tower_{tid}_alive"))
        for i in range(10):
            if res.get(f"p{i}_map_meas") and res.get(f"p{i}_map_x") is not None:
                cx, cy = int(round(res[f"p{i}_map_x"] * CANON_MAP_SZ)), int(round(res[f"p{i}_map_y"] * CANON_MAP_SZ))
                col = (255, 200, 0) if i < 5 else (0, 80, 255)
                cv2.circle(vis, (cx, cy), 10, col, 2)
                cv2.putText(vis, r_ids[i][:3], (max(2, cx - 10), max(10, cy - 11)), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 1, cv2.LINE_AA)
        for wx, wy, si, ti, _sc, _fl, _iso in (res.get("_mm_ward_obs") or []):
            col = (255, 230, 60) if si == 0 else (120, 80, 255)
            cv2.drawMarker(vis, (int(wx), int(wy)), col, cv2.MARKER_DIAMOND, 6, 1)
        print(f"  G{gnum} t={t_pick:.0f}s ({mm_mode}): champs={n_det}/10 (peeled={n_peel}) tw_alive={n_tw}/22 wards={n_ward}")
        if n_det < 5:
            errs.append(f"G{gnum} detected only {n_det}/10 champs at t={t_pick:.0f}s")
        pair = np.hstack([mm_raw, vis])
        hdr = np.full((26, pair.shape[1], 3), (18, 22, 30), dtype=np.uint8)
        cv2.putText(hdr, f"G{gnum} t={t_pick:.0f}s ({mm_mode}) | champs={n_det}/10 peel={n_peel} tw={n_tw}/22 wards={n_ward}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 160), 1, cv2.LINE_AA)
        tiles.append(np.vstack([hdr, pair]))
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
    cv2.imwrite(str(out_path), grid)
    print(f"Saved {out_path}")
    return len(errs) == 0, errs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--wards", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--bo5-video", type=Path, required=True)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--draft-feed", type=Path, required=True)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ddragon", type=str, default=DEFAULT_DDRAGON_VERSION)
    args = parser.parse_args()

    dd_dir = ROOT_DIR / "data" / "ddragon" / args.ddragon
    df = pd.read_parquet(str(args.parquet))
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    wdf = pd.read_parquet(str(args.wards))
    wards_by_id = {str(r["ward_id"]): r for r in wdf.to_dict(orient="records")}

    errors: list[str] = []
    print(f"=== Game 1 Zone 4 Minimap Verification ({len(df):,} rows x {len(df.columns)} cols, {len(wdf)} wards) ===")

    # 1) Zero internal '_' columns
    internal_cols = [c for c in df.columns if c.startswith("_")]
    if internal_cols:
        errors.append(f"Internal columns leaked: {internal_cols[:10]}")
    else:
        print("  OK: 0 internal '_' columns in Parquet")

    # 2) Zero replay / hidden-minimap null leaks (keep Zone 4 live on unknown promo-banner frames when minimap is visible)
    non_live = df[(df["hud_mode"] == HUD_MODE_REPLAY) | (df["minimap_mode"] == "hidden")]
    chk_cols = ["map_blue_towers_alive", "map_red_towers_alive", "map_blue_inhibs_alive", "map_red_inhibs_alive", "wards_blue_total", "wards_red_total", "wave_mid_state"]
    chk_cols += [f"p{i}_map_x" for i in range(10)]
    leaks = {c: int(non_live[c].notna().sum()) for c in chk_cols if c in non_live.columns and non_live[c].notna().sum() > 0}
    if leaks:
        errors.append(f"Non-live/hidden null leaks ({len(non_live)} rows): {leaks}")
    else:
        print(f"  OK: 0 non-live/hidden null leaks ({len(non_live)} rows)")

    # 3) Infrastructure consistency vs top-HUD
    live = df[(df["hud_mode"] != HUD_MODE_REPLAY) & (df["minimap_mode"] != "hidden")]
    cmp = live[live["blue_towers"].notna() & live["red_towers"].notna() & live["map_blue_towers_alive"].notna()]
    agree_b = ((11 - cmp["map_red_towers_alive"].astype(int)) == cmp["blue_towers"].astype(int)).mean() * 100.0
    agree_r = ((11 - cmp["map_blue_towers_alive"].astype(int)) == cmp["red_towers"].astype(int)).mean() * 100.0
    print(f"  Tower Top-HUD Agreement: blue_kills={agree_b:.2f}% red_kills={agree_r:.2f}%")
    if min(agree_b, agree_r) < 99.0:
        errors.append(f"Tower top-HUD agreement too low: {agree_b:.2f}%/{agree_r:.2f}%")

    final_b_alive = int(live["map_blue_towers_alive"].iloc[-1])
    final_r_alive = int(live["map_red_towers_alive"].iloc[-1])
    print(f"  Final Towers Alive: Blue={final_b_alive}/11, Red={final_r_alive}/11")
    if final_b_alive != 8 or final_r_alive != 2:
        errors.append(f"Expected G1 final towers alive Blue=8, Red=2; got Blue={final_b_alive}, Red={final_r_alive}")

    # Monotonic plates check + prerequisite-tier invulnerability check
    plate_inc = 0
    invuln_plate_drops = 0
    for tid, (side, lane, tier, _nx, _ny) in TOWER_COORDS.items():
        if tier in (1, 2, 3):
            vals = live[f"plate_{tid}"].dropna().astype(int).to_list()
            plate_inc += sum(1 for a, b in zip(vals, vals[1:]) if b > a)
            if tier in (2, 3):
                prereq_col = f"tower_{side}_{lane}_t{tier - 1}_alive"
                bad_mask = (live[prereq_col] == True) & (live[f"plate_{tid}"].fillna(5).astype(int) < 5)
                invuln_plate_drops += int(bad_mask.sum())
    print(f"  Plate monotonic increases: {plate_inc} | invulnerable T2/T3 drops: {invuln_plate_drops}")
    if plate_inc > 0:
        errors.append(f"Found {plate_inc} monotonic plate increases")
    if invuln_plate_drops > 0:
        errors.append(f"Found {invuln_plate_drops} T2/T3 plate<5 frames while outer turret alive")

    inh_dead_end = [iid for iid in INHIBITOR_COORDS if not bool(live[f"inhib_{iid}_alive"].iloc[-1])]
    print(f"  Inhibitors destroyed at G1 end: {inh_dead_end}")

    # 4) Champions: state breakdown & dead null enforcement
    tot_vis = tot_par = tot_int = tot_dead = tot_hid = 0
    dead_coord_leaks = 0
    for i in range(10):
        vc = live[f"p{i}_map_state"].value_counts().to_dict()
        tot_vis += vc.get("visible", 0)
        tot_par += vc.get("partial", 0)
        tot_int += vc.get("occluded_interp", 0)
        tot_dead += vc.get("dead", 0)
        tot_hid += vc.get("hidden", 0)
        drows = live[live[f"p{i}_map_state"] == "dead"]
        dead_coord_leaks += int(drows[f"p{i}_map_x"].notna().sum())
    denom_alive = max(1, tot_vis + tot_par + tot_int + tot_hid)
    cov_pct = 100.0 * (tot_vis + tot_par + tot_int) / denom_alive
    print(
        f"  Champions: vis={tot_vis} partial={tot_par} interp={tot_int} dead={tot_dead} hidden={tot_hid} "
        f"| alive_cov={cov_pct:.2f}% dead_leaks={dead_coord_leaks}"
    )
    tp_anoms_meta = int((meta.get("map_qa") or {}).get("champ_teleport_anomalies", 0))
    print(f"  Champion unexplained teleport anomalies (map_qa, unmasked): {tp_anoms_meta}")
    if tp_anoms_meta > 20:
        errors.append(f"Too many unexplained champion teleport anomalies: {tp_anoms_meta} > 20")
    if dead_coord_leaks > 0:
        errors.append(f"Dead champions have non-null coords: {dead_coord_leaks}")
    if cov_pct < 80.0:
        errors.append(f"Alive champion coverage below 80%: {cov_pct:.2f}%")

    # Independent static-terrain magnet check (non-fountain bin <= 1200 frames across >= 5 runs of >= 5s)
    magnet_hits = []
    for i in range(10):
        sub_c = live[live[f"p{i}_map_x"].notna() & live[f"p{i}_map_y"].notna()][["t_sec", f"p{i}_map_x", f"p{i}_map_y"]].copy()
        if sub_c.empty:
            continue
        sub_c["bx"] = (sub_c[f"p{i}_map_x"] / 0.012).astype(int)
        sub_c["by"] = (sub_c[f"p{i}_map_y"] / 0.012).astype(int)
        for (bx, by), grp in sub_c.groupby(["bx", "by"]):
            if len(grp) <= 1200:
                continue
            cx_n, cy_n = (bx + 0.5) * 0.012, (by + 0.5) * 0.012
            if math.hypot(cx_n - 0.03, cy_n - 0.97) < 0.09 or math.hypot(cx_n - 0.97, cy_n - 0.03) < 0.09:
                continue
            ts_g = grp["t_sec"].sort_values().to_numpy()
            runs_5s = 0
            rs = 0
            for idx_g in range(1, len(ts_g)):
                if ts_g[idx_g] - ts_g[idx_g - 1] > 1.0:
                    if ts_g[idx_g - 1] - ts_g[rs] >= 5.0:
                        runs_5s += 1
                    rs = idx_g
            if ts_g[-1] - ts_g[rs] >= 5.0:
                runs_5s += 1
            if runs_5s >= 5:
                magnet_hits.append((f"p{i}", round(cx_n, 3), round(cy_n, 3), len(grp), runs_5s))
    print(f"  Static-terrain magnet check: {len(magnet_hits)} hits {magnet_hits[:5]}")
    if magnet_hits:
        errors.append(f"Static-terrain champion magnets detected: {magnet_hits}")

    # 5) Wards linkage, type, count, and control-ward <= 5 rule check
    w_types = wdf["ward_type"].value_counts().to_dict() if len(wdf) else {}
    w_fog = float(wdf["fog_verified"].mean() * 100.0) if len(wdf) else 0.0
    bad_ids = 0
    for s_raw in live["active_ward_ids"].dropna().unique():
        for wid in [x for x in str(s_raw).split(",") if x]:
            if wid not in wards_by_id:
                bad_ids += 1
    max_bc = int(live["wards_blue_control"].max()) if len(live) else 0
    max_rc = int(live["wards_red_control"].max()) if len(live) else 0
    print(
        f"  Wards: total={len(wdf)} types={w_types} fog_verified={w_fog:.1f}% "
        f"max_ctrl=B{max_bc}/R{max_rc} bad_id_refs={bad_ids}"
    )
    if bad_ids > 0:
        errors.append(f"active_ward_ids references missing wards: {bad_ids}")
    if not (15 <= len(wdf) <= 350):
        errors.append(f"Unexpected G1 ward count (expected 15..350): {len(wdf)}")
    if max_bc > 5 or max_rc > 5:
        errors.append(f"Simultaneous control wards exceeded 5: B={max_bc}, R={max_rc}")

    # 6) Minion waves check
    for lane in ("top", "mid", "bot"):
        st_vc = live[f"wave_{lane}_state"].value_counts().to_dict()
        cl_cnt = int(live[f"wave_{lane}_clash_pos"].notna().sum())
        print(f"  Waves {lane:3s}: clash_frames={cl_cnt:,} states={st_vc}")

    # 7) HTML viewer check
    html_ok, html_errs = check_html_viewer(args.html, args.video.name)
    errors.extend(html_errs)

    # 8) Render sheets
    render_g1_verify_sheet(df, meta, wards_by_id, args.video, args.out_dir / "minimap_verify_sheet.png")
    cg_ok, cg_errs = run_cross_game_checks(
        args.bo5_video, args.segments, args.draft_feed, dd_dir, args.out_dir / "minimap_cross_game_sheet.png"
    )
    errors.extend(cg_errs)

    if errors:
        print("\nVERIFY_MINIMAP: FAIL")
        for e in errors:
            print("  FAIL:", e)
        raise SystemExit(1)
    print("\nVERIFY_MINIMAP: PASS")


if __name__ == "__main__":
    main()
