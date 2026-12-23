#!/usr/bin/env python3
"""Verify Phase 6 Top-Left Objective Respawn Timers & Active Elder Dragon Buff extraction."""

from __future__ import annotations

import argparse
import json
import re
import shutil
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

from ingame.layout import BASE_H, BASE_W  # noqa: E402
from ingame.ocr_digits import DigitReader  # noqa: E402
from ingame.zone_top import TopZoneExtractor  # noqa: E402

DEFAULT_VIDEO = ROOT_DIR / "outputs" / "c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.mp4"
DEFAULT_G1_DIR = ROOT_DIR / "outputs" / "worlds_2026_finale_g1"
DEFAULT_ARTIFACTS_DIR = Path(r"C:\Users\jeand\.gemini\antigravity\brain\338fee22-263a-4f0c-9983-01a3b33af524")


def _grab_frame(video: Path, t_sec: float) -> np.ndarray | None:
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, t_sec):.3f}",
        "-i", str(video), "-frames:v", "1",
        "-vf", f"scale={BASE_W}:{BASE_H}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=15)
    expected = BASE_W * BASE_H * 3
    if res.returncode != 0 or len(res.stdout) < expected:
        return None
    return np.frombuffer(res.stdout[:expected], dtype=np.uint8).reshape((BASE_H, BASE_W, 3)).copy()


def _fmt_mss(sec: Any) -> str:
    if sec is None or (isinstance(sec, float) and np.isnan(sec)):
        return "UP"
    s = max(0, int(round(float(sec))))
    return f"{s // 60}:{s % 60:02d}"


def _make_g1_tile(frame: np.ndarray, title: str, row: pd.Series, elder_side: str | None) -> np.ndarray:
    tl = frame[0:72, 0:236].copy()
    if elder_side == "blue":
        eb = frame[0:112, 330:520].copy()
    elif elder_side == "red":
        eb = frame[0:112, 1400:1590].copy()
    else:
        eb = frame[0:112, 330:520].copy()
    # Resize tl to height 112 (keep aspect)
    tw = int(round(tl.shape[1] * (112 / tl.shape[0])))
    tl_r = cv2.resize(tl, (tw, 112), interpolation=cv2.INTER_AREA)
    body = np.hstack([tl_r, eb])
    hdr = np.full((42, body.shape[1], 3), (18, 22, 30), dtype=np.uint8)
    cv2.putText(hdr, title, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 225, 110), 1, cv2.LINE_AA)
    top_t = "UP" if (pd.notna(row.get("top_obj_up")) and bool(row.get("top_obj_up"))) else _fmt_mss(row.get("top_obj_timer_sec"))
    dr_t = "UP" if (pd.notna(row.get("dragon_up")) and bool(row.get("dragon_up"))) else _fmt_mss(row.get("dragon_timer_sec"))
    es = None if pd.isna(row.get("elder_active_side")) else str(row.get("elder_active_side"))
    et = _fmt_mss(row.get("elder_buff_sec")) if es else "-"
    estk = "stk" if (pd.notna(row.get("elder_buff_stacked")) and bool(row.get("elder_buff_stacked"))) else "nrm"
    line2 = f"pq: {row.get('top_obj_type')}={top_t} | {row.get('dragon_next_type')}={dr_t} | E={es}({et},{estk})"
    cv2.putText(hdr, line2, (6, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (130, 240, 190), 1, cv2.LINE_AA)
    return np.vstack([hdr, body])


def build_g1_sheet(df: pd.DataFrame, video: Path, out_path: Path) -> None:
    targets = [
        ("G1 Grub+Ocean t=600s", 600.0, None),
        ("G1 Herald+Hex t=1400s", 1400.0, None),
        ("G1 BaronUP+Hex t=1760s", 1760.0, None),
        ("G1 PreElder Trap t=2255s", 2255.0, "red"),
        ("G1 Red Elder t=2265s", 2265.0, "red"),
        ("G1 Both+RedE t=2400s", 2400.0, "red"),
        ("G1 ElderUP t=2665s", 2665.0, "blue"),
        ("G1 Blue Elder t=2682s", 2682.0, "blue"),
        ("G1 ElderDead t=2725s", 2725.0, "blue"),
        ("G1 BlueStacked t=2770s", 2770.0, "blue"),
        ("G1 BlueStkEnd t=2820s", 2820.0, "blue"),
        ("G1 Baron+Elder t=2745s", 2745.0, "blue"),
    ]
    tiles = []
    for title, ts, eside in targets:
        fr = _grab_frame(video, ts)
        near = df.iloc[(df["t_sec"] - ts).abs().argsort().iloc[0]]
        if fr is None:
            continue
        tiles.append(_make_g1_tile(fr, title, near, eside))
    # Pad to equal widths
    max_w = max(t.shape[1] for t in tiles)
    tiles_p = [
        cv2.copyMakeBorder(t, 0, 0, 0, max_w - t.shape[1], cv2.BORDER_CONSTANT, value=(18, 22, 30))
        for t in tiles
    ]
    rows_img = []
    for i in range(0, len(tiles_p), 2):
        pair = tiles_p[i:i + 2]
        while len(pair) < 2:
            pair.append(np.zeros_like(tiles_p[0]))
        rows_img.append(np.hstack(pair))
    sheet = np.vstack(rows_img)
    hdr = np.full((30, sheet.shape[1], 3), (22, 26, 38), dtype=np.uint8)
    cv2.putText(
        hdr, "GAME 1 OBJECTIVES & ACTIVE ELDER BUFF VERIFICATION SHEET",
        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 225, 110), 1, cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([hdr, sheet]))
    print(f"Saved Game 1 objectives sheet -> {out_path}")


def build_cross_game_sheet(video: Path, top_ex: TopZoneExtractor, out_path: Path) -> tuple[int, int]:
    # (label, t_sec, exp_top, exp_top_up, exp_drag, exp_drag_up, exp_elder_side, exp_elder_stk, view_side)
    checks = [
        ("G1_grubs_ocean", 600.0, "voidgrubs", False, "ocean", False, None, False, "blue"),
        ("G1_herald_hex", 1400.0, "herald", False, "hextech", False, None, False, "blue"),
        ("G1_baron_up", 1760.0, "baron", True, "hextech", False, None, False, "blue"),
        ("G1_trap_2255", 2255.0, "baron", False, "elder", True, None, False, "red"),
        ("G1_red_elder", 2400.0, "baron", False, "elder", False, "red", False, "red"),
        ("G1_blue_elder", 2682.0, "baron", True, "elder", False, "blue", False, "blue"),
        ("G1_blue_stk", 2770.0, "baron", False, "elder", False, "blue", True, "blue"),
        ("G2_chem_wide", 3500.0, "voidgrubs", False, "chemtech", False, None, False, "blue"),
        ("G2_cloud_up", 4800.0, "baron", True, "cloud", False, None, False, "blue"),
        ("G2_elder_124", 6150.0, "baron", False, "elder", False, None, False, "blue"),
        ("G2_trap_6290", 6290.0, "baron", False, "elder", True, None, False, "blue"),
        ("G2_blue_elder", 6350.0, "baron", True, "elder", False, "blue", False, "blue"),
        ("G3_chem_wide", 8800.0, "baron", False, "chemtech", False, None, False, "blue"),
        ("G4_chem_up", 10950.0, "baron", False, "chemtech", True, None, False, "blue"),
        ("G4_knight_trap", 12100.0, "baron", False, "chemtech", False, None, False, "blue"),
        ("G2_mtn_check", 4200.0, "herald", False, "mountain", False, None, False, "blue"),
    ]
    tiles = []
    passed = 0
    for lbl, ts, etop, etup, edrag, edup, ees, eestk, vside in checks:
        fr = _grab_frame(video, ts)
        if fr is None:
            continue
        obj = top_ex._parse_top_left_objectives(fr, None, kl_vis=True)
        eb = top_ex.detect_elder_buff(fr)
        ok = (
            obj["top_obj_type"] == etop
            and bool(obj["top_obj_up"]) == etup
            and obj["dragon_next_type"] == edrag
            and bool(obj["dragon_up"]) == edup
            and eb["elder_active_side"] == ees
            and bool(eb["elder_buff_stacked"]) == eestk
        )
        if ok:
            passed += 1
        tl = fr[0:68, 0:236].copy()
        eb_crop = fr[0:108, 332:518].copy() if vside == "blue" else fr[0:108, 1402:1588].copy()
        tl_r = cv2.resize(tl, (int(round(tl.shape[1] * (108 / tl.shape[0]))), 108), interpolation=cv2.INTER_AREA)
        body = np.hstack([tl_r, eb_crop])
        hdr = np.full((38, body.shape[1], 3), (18, 22, 30), dtype=np.uint8)
        col = (80, 235, 130) if ok else (70, 70, 255)
        cv2.putText(hdr, f"{lbl} [{'PASS' if ok else 'FAIL'}]", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.39, col, 1, cv2.LINE_AA)
        got_s = f"{obj['top_obj_type']}({'UP' if obj['top_obj_up'] else _fmt_mss(obj['top_obj_timer_sec'])}) {obj['dragon_next_type']}({'UP' if obj['dragon_up'] else _fmt_mss(obj['dragon_timer_sec'])}) E={eb['elder_active_side']}{'(stk)' if eb['elder_buff_stacked'] else ''}"
        cv2.putText(hdr, got_s, (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (220, 230, 240), 1, cv2.LINE_AA)
        tile = np.vstack([hdr, body])
        cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), col, 2)
        tiles.append(tile)
        if not ok:
            print(f"  FAIL {lbl}: got top=({obj['top_obj_type']},{obj['top_obj_up']}) drag=({obj['dragon_next_type']},{obj['dragon_up']}) E=({eb['elder_active_side']},{eb['elder_buff_stacked']})")

    max_w = max(t.shape[1] for t in tiles)
    tiles_p = [
        cv2.copyMakeBorder(t, 0, 0, 0, max_w - t.shape[1], cv2.BORDER_CONSTANT, value=(18, 22, 30))
        for t in tiles
    ]
    rows_img = []
    for i in range(0, len(tiles_p), 2):
        pair = tiles_p[i:i + 2]
        while len(pair) < 2:
            pair.append(np.zeros_like(tiles_p[0]))
        rows_img.append(np.hstack(pair))
    sheet = np.vstack(rows_img)
    hdr = np.full((30, sheet.shape[1], 3), (22, 26, 38), dtype=np.uint8)
    cv2.putText(
        hdr, f"CROSS-GAME OBJECTIVES & ELDER BUFF SPOT-CHECKS (Games 1-4): {passed}/{len(checks)} EXACT",
        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 240, 150) if passed == len(checks) else (80, 120, 255), 1, cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([hdr, sheet]))
    print(f"Saved cross-game objectives sheet -> {out_path} ({passed}/{len(checks)})")
    return passed, len(checks)


def check_viewer_js(html_path: Path) -> tuple[bool, str]:
    txt = html_path.read_text(encoding="utf-8")
    m = re.search(r"<script>([\s\S]*)</script>", txt)
    if not m:
        return False, "No <script> tag found"
    vid_m = re.search(r'<video[^>]+src="([^"]+)"', txt)
    if not vid_m or not vid_m.group(1).endswith(".g1.mp4"):
        return False, f"Unexpected video src: {vid_m.group(1) if vid_m else None}"
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(m.group(1))
        tmp_js = Path(tf.name)
    try:
        res = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True, timeout=10)
        if res.returncode != 0:
            return False, f"node --check failed: {res.stderr.strip()}"
        for needle in ("tl-elder-span", "ELDER BUFF", "Elder Duration", "obj-pill"):
            if needle not in txt:
                return False, f"Missing expected viewer token: {needle}"
        return True, f"node --check OK, src={vid_m.group(1)}"
    finally:
        tmp_js.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase 6 Objectives & Elder Buff extraction.")
    parser.add_argument("parquet", nargs="?", type=Path, default=DEFAULT_G1_DIR / "c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.g1.hud_10fps.parquet")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--meta", type=Path, default=DEFAULT_G1_DIR / "c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.g1.ingame_meta.json")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_G1_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    args = parser.parse_args()

    df = pd.read_parquet(str(args.parquet))
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    obj_qa = meta.get("obj_timers_qa", {})
    el_qa = meta.get("elder_qa", {})
    elder_evs = [e for e in meta.get("events", []) if e.get("type") == "elder"]

    errors: list[str] = []
    # 1. QA metrics
    if float(obj_qa.get("obj_timers_check_ok_pct", 0.0)) < 99.9:
        errors.append(f"obj_timers_check_ok_pct={obj_qa.get('obj_timers_check_ok_pct')} < 99.9")
    if int(obj_qa.get("countdown_violations_remaining", 99)) > 10:
        errors.append(f"countdown_violations_remaining={obj_qa.get('countdown_violations_remaining')} > 10")
    if float(el_qa.get("elder_check_ok_pct", 0.0)) < 100.0:
        errors.append(f"elder_check_ok_pct={el_qa.get('elder_check_ok_pct')} < 100.0")

    # 2. No leaked internal helper cols
    leaked = [c for c in df.columns if c.startswith("_")]
    if leaked:
        errors.append(f"Leaked internal columns in Parquet: {leaked}")

    # 3. Non-live strict nulls (ALL Phase 6 string, numeric, and boolean columns!)
    non_live = df[~df["hud_mode"].isin(["standard", "teamfight"])]
    for col in (
        "top_obj_type", "top_obj_up", "top_obj_timer_sec",
        "dragon_next_type", "dragon_up", "dragon_timer_sec",
        "baron_up", "baron_respawn_sec", "elder_up", "elder_respawn_sec",
        "obj_timers_occluded", "obj_timers_second_attempt", "obj_timers_check_ok",
        "elder_active_side", "elder_buff_sec", "elder_buff_stacked",
        "elder_occluded", "elder_second_attempt", "elder_check_ok",
    ):
        if col in non_live.columns and int(non_live[col].notna().sum()) > 0:
            errors.append(f"Non-live leak in {col}: {int(non_live[col].notna().sum())}")

    # 4. Zero post-soul 'ocean' misclassifications (G1 4th drake Hextech Soul taken at t=1859.3s; use t_sec to avoid known game_clock_sec glitch at 1744.6s)
    live = df[df["hud_mode"].isin(["standard", "teamfight"]) & (~df["obj_timers_occluded"].fillna(True).astype(bool))]
    post_soul = live[live["t_sec"] >= 1860.0]
    bad_ocean = post_soul[post_soul["dragon_next_type"] != "elder"]
    if not bad_ocean.empty:
        errors.append(f"Post-soul dragon_next_type != 'elder': {bad_ocean['dragon_next_type'].value_counts().to_dict()}")

    # 5. Elder events check (Game 1: BLG Elder #1 red ~2257.5->2407.6, GEN Elder #1 blue ~2675.4->2824.6)
    if len(elder_evs) != 2:
        errors.append(f"Expected 2 Elder events in G1, got {len(elder_evs)}: {elder_evs}")
    else:
        e_red, e_blue = elder_evs[0], elder_evs[1]
        if e_red["side"] != "red" or not (2257.4 <= e_red["t_sec"] <= 2257.6) or not (2406.5 <= e_red["end_t_sec"] <= 2408.5) or not (148.5 <= e_red["duration_sec"] <= 150.5):
            errors.append(f"Unexpected G1 Red Elder event: {e_red}")
        if e_blue["side"] != "blue" or not (2675.2 <= e_blue["t_sec"] <= 2675.6) or not (2823.5 <= e_blue["end_t_sec"] <= 2825.5) or not (148.5 <= e_blue["duration_sec"] <= 150.5):
            errors.append(f"Unexpected G1 Blue Elder event: {e_blue}")

    # 6. Exact spot-checks in Parquet
    def _near(ts: float) -> pd.Series:
        return df.iloc[(df["t_sec"] - ts).abs().argsort().iloc[0]]

    r2400 = _near(2400.0)
    if (r2400["top_obj_type"] != "baron" or abs((r2400["top_obj_timer_sec"] or -1) - 280) > 1
        or r2400["dragon_next_type"] != "elder" or abs((r2400["dragon_timer_sec"] or -1) - 217) > 1
        or r2400["elder_active_side"] != "red" or abs((r2400["elder_buff_sec"] or -1) - 6) > 1):
        errors.append(f"t=2400.0 mismatch: {r2400[['top_obj_type','top_obj_timer_sec','dragon_next_type','dragon_timer_sec','elder_active_side','elder_buff_sec','elder_buff_stacked']].to_dict()}")

    r2682 = _near(2682.0)
    if (r2682["top_obj_type"] != "baron" or not bool(r2682["top_obj_up"])
        or r2682["dragon_next_type"] != "elder" or abs((r2682["dragon_timer_sec"] or -1) - 353) > 1
        or r2682["elder_active_side"] != "blue" or abs((r2682["elder_buff_sec"] or -1) - 143) > 2):
        errors.append(f"t=2682.0 mismatch: {r2682[['top_obj_type','top_obj_up','dragon_next_type','dragon_timer_sec','elder_active_side','elder_buff_sec','elder_buff_stacked']].to_dict()}")

    r2770 = _near(2770.0)
    if (r2770["top_obj_type"] != "baron" or abs((r2770["top_obj_timer_sec"] or -1) - 331) > 1
        or r2770["dragon_next_type"] != "elder" or abs((r2770["dragon_timer_sec"] or -1) - 265) > 1
        or r2770["elder_active_side"] != "blue" or not bool(r2770["elder_buff_stacked"])
        or abs((r2770["elder_buff_sec"] or -1) - 55) > 2):
        errors.append(f"t=2770.0 mismatch: {r2770[['top_obj_type','top_obj_timer_sec','dragon_next_type','dragon_timer_sec','elder_active_side','elder_buff_sec','elder_buff_stacked']].to_dict()}")

    # 7. Viewer check
    html_path = args.out_dir / meta["files"]["html_viewer"]
    v_ok, v_msg = check_viewer_js(html_path)
    if not v_ok:
        errors.append(f"Viewer check failed: {v_msg}")

    # 8. Contact sheets
    g1_sheet = args.out_dir / "objectives_verify_sheet.png"
    cg_sheet = args.out_dir / "objectives_cross_game_sheet.png"
    build_g1_sheet(df, args.video, g1_sheet)
    top_ex = TopZoneExtractor(DigitReader())
    cg_pass, cg_total = build_cross_game_sheet(args.video, top_ex, cg_sheet)
    if args.artifacts_dir.exists():
        shutil.copy2(g1_sheet, args.artifacts_dir / g1_sheet.name)
        shutil.copy2(cg_sheet, args.artifacts_dir / cg_sheet.name)

    print("\n=== OBJECTIVES & ELDER BUFF VERIFICATION SUMMARY ===")
    print(f"  obj_timers_qa : {obj_qa}")
    print(f"  elder_qa      : {el_qa}")
    print(f"  elder_events  : {len(elder_evs)}")
    for ev in elder_evs:
        print(f"    - {ev['label']} [{ev['side']}] t={ev['t_sec']:.1f}->{ev['end_t_sec']:.1f}s (dur={ev['duration_sec']:.1f}s, clk={ev['game_clock_sec']}->{ev['end_game_clock_sec']}, gd={ev.get('gold_diff_delta_k')})")
    print(f"  post_soul_ok  : {len(post_soul) - len(bad_ocean)}/{len(post_soul)} rows == 'elder'")
    print(f"  viewer_check  : {v_msg}")
    print(f"  cross_game    : {cg_pass}/{cg_total}")
    if cg_pass < cg_total:
        errors.append(f"Cross-game checks: {cg_pass}/{cg_total}")
    if errors:
        print("  STATUS        : FAIL")
        for err in errors:
            print(f"    ! {err}")
        sys.exit(1)
    print("  STATUS        : PASS")


if __name__ == "__main__":
    main()
