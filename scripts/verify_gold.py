#!/usr/bin/env python3
"""Comprehensive invariant audit, ground-truth check & pill-WinOCR visual verification for global team gold."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from analyze_draft import run_windows_ocr_batch  # noqa: E402
from ingame.gold_reconcile import (  # noqa: E402
    _crop_rel,
    _is_strip_visible,
    _load_anchor_vecs,
    _prep_gold_ocr_crop,
    parse_winocr_pill,
)
from ingame.layout import BASE_H, BASE_W, HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT, TOP_GOLD_STRIP, TOP_ROIS  # noqa: E402
from ingame.ocr_digits import DigitReader  # noqa: E402
from ingame.zone_top import TopZoneExtractor, _detect_pill_side  # noqa: E402

# Visually verified Game 1 ground truth from gold_debug_sheet.png & pill_threshold_sheet.png
# Format: t_sec -> (blue_gold_k, red_gold_k) or None if occluded/replay
VERIFIED_G1_GROUND_TRUTH: dict[float, tuple[float, float] | None] = {
    541.0: None,      # AWS Global Power Rankings banner (pre-start -> null)
    570.0: (2.5, 2.5),
    731.3: (6.2, 6.3),
    820.0: (8.6, 8.6),
    860.0: (9.6, 9.7),
    900.0: (10.5, 10.5),
    960.0: (12.2, 12.3),
    1020.0: (13.6, 13.8),
    1040.0: (14.0, 14.9),
    1050.0: (15.1, 15.6),
    1096.4: None,     # Mid-game broadcast banner (carried forward)
    1110.0: (16.3, 16.9),
    1270.0: (21.0, 21.4),
    1300.0: (22.2, 23.1),
    1340.0: (23.8, 24.0),
    1430.15: (26.3, 27.2),
    1950.3: None,     # Replay / transition
    2039.9: (45.6, 45.0),
    2054.3: (46.5, 45.3),
    2450.0: (61.2, 56.2),
    2688.25: (70.2, 62.3),
    2827.75: (76.4, 65.4),
}


def grab_frame(video: Path, t_sec: float) -> np.ndarray | None:
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, t_sec):.3f}", "-i", str(video),
        "-frames:v", "1", "-vf", f"scale={BASE_W}:{BASE_H}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=20)
    expected = BASE_W * BASE_H * 3
    if res.returncode != 0 or len(res.stdout) < expected:
        return None
    return np.frombuffer(res.stdout[:expected], dtype=np.uint8).reshape((BASE_H, BASE_W, 3)).copy()


def audit_parquet(df: pd.DataFrame) -> tuple[bool, dict[str, Any]]:
    live = df[df["hud_mode"].isin([HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT])].copy().reset_index(drop=True)
    bg = live["blue_gold_k"]
    rg = live["red_gold_k"]
    gd = live["gold_diff_k"]
    pill = live["gold_diff_pill_k"]
    occ = live["gold_occluded"].fillna(False).astype(bool) if "gold_occluded" in live.columns else pd.Series(False, index=live.index)
    sec2 = live["gold_second_attempt"].fillna(False).astype(bool) if "gold_second_attempt" in live.columns else pd.Series(False, index=live.index)
    chk = live["gold_check_ok"].fillna(False).astype(bool) if "gold_check_ok" in live.columns else pd.Series(False, index=live.index)

    valid = bg.notna() & rg.notna()
    bg_diff = bg[valid].diff()
    rg_diff = rg[valid].diff()
    mono_b = int((bg_diff < -1e-6).sum())
    mono_r = int((rg_diff < -1e-6).sum())
    jump_b = int((bg_diff > 2.5).sum())
    jump_r = int((rg_diff > 2.5).sum())
    max_jump = float(max(bg_diff.abs().max() if len(bg_diff) else 0.0, rg_diff.abs().max() if len(rg_diff) else 0.0))

    alg_err = int(((bg - rg - gd).abs() > 0.015)[valid].sum())
    pill_mask = valid & (~occ) & pill.notna()
    pill_err = int(((gd - pill).abs() > 0.155)[pill_mask].sum())
    abs_mask = valid & (~occ) & pill.isna()
    absent_err = int((gd.abs() > 0.555)[abs_mask].sum())
    bad_chk = int((~chk).sum())

    lgd_cols = [c for c in live.columns if c.startswith("lane_gd_")]
    lgd_agree_pct = None
    if lgd_cols:
        std_m = live["hud_mode"] == HUD_MODE_STANDARD
        sum_lgd = live[lgd_cols].sum(axis=1, min_count=5) / 1000.0
        comp = std_m & valid & (~occ) & sum_lgd.notna()
        if int(comp.sum()) > 0:
            lgd_agree_pct = round(100.0 * float(((gd - sum_lgd).abs() <= 0.35)[comp].mean()), 2)

    stats = {
        "total_rows": len(df),
        "live_rows": len(live),
        "occluded_rows": int(occ.sum()),
        "second_attempt_rows": int(sec2.sum()),
        "mono_drops_blue": mono_b,
        "mono_drops_red": mono_r,
        "jumps_gt_2_5k_blue": jump_b,
        "jumps_gt_2_5k_red": jump_r,
        "max_1frame_jump_k": round(max_jump, 2),
        "algebraic_errors": alg_err,
        "active_pill_mismatches": pill_err,
        "absent_pill_large_diff": absent_err,
        "gold_check_ok_false": bad_chk,
        "lane_gd_sum_agree_pct": lgd_agree_pct,
    }
    passed = (mono_b == 0 and mono_r == 0 and jump_b == 0 and jump_r == 0 and alg_err == 0 and pill_err == 0 and absent_err == 0 and bad_chk == 0)
    print("\n=== PARQUET INVARIANT AUDIT ===")
    for k, v in stats.items():
        print(f"  {k:30s}: {v}")
    print(f"  AUDIT RESULT                  : {'PASS' if passed else 'FAIL'}")
    return passed, stats


def run_pill_winocr_on_frames(
    frames: list[tuple[str, np.ndarray]], anchor_vecs: dict[str, np.ndarray]
) -> dict[str, dict[str, Any]]:
    """Check coin-anchor visibility and run independent Windows OCR strictly on active gold_pill crops."""
    ocr_items: list[tuple[str, np.ndarray]] = []
    meta: dict[str, tuple[bool, str]] = {}
    x0, y0, x1, y1 = TOP_GOLD_STRIP
    for key, fr in frames:
        strip = fr[y0:y1, x0:x1]
        if not _is_strip_visible(strip, anchor_vecs):
            meta[key] = (False, "occluded")
            continue
        bp_c = _crop_rel(strip, TOP_ROIS["blue_gold_diff"])
        rp_c = _crop_rel(strip, TOP_ROIS["red_gold_diff"])
        pside = _detect_pill_side(bp_c, rp_c)
        meta[key] = (True, pside)
        if pside == "blue":
            ocr_items.append((f"{key}_pill", _prep_gold_ocr_crop(bp_c, is_pill=True)))
        elif pside == "red":
            ocr_items.append((f"{key}_pill", _prep_gold_ocr_crop(rp_c, is_pill=True)))

    ocr_out: dict[str, str] = {}
    for i in range(0, len(ocr_items), 36):
        ocr_out.update(run_windows_ocr_batch(ocr_items[i:i + 36]))

    parsed: dict[str, dict[str, Any]] = {}
    for key, (vis, pside) in meta.items():
        if not vis:
            parsed[key] = {"visible": False, "pill_side": "occluded", "pill": None}
            continue
        raw_p = parse_winocr_pill(ocr_out.get(f"{key}_pill", "")) if pside in ("blue", "red") else None
        sign = 1.0 if pside == "blue" else (-1.0 if pside == "red" else 0.0)
        pill = round(sign * raw_p, 2) if raw_p is not None else None
        parsed[key] = {"visible": True, "pill_side": pside, "pill": pill}
    return parsed


def verify_g1_ground_truth(df: pd.DataFrame) -> tuple[bool, int, int]:
    print(f"\n=== GAME 1 VISUALLY VERIFIED GROUND TRUTH ({len(VERIFIED_G1_GROUND_TRUTH)} frames) ===")
    matched = 0
    total = 0
    for t, expected in sorted(VERIFIED_G1_GROUND_TRUTH.items()):
        idx = int((df["t_sec"] - t).abs().idxmin())
        row = df.iloc[idx]
        mode = str(row.get("hud_mode"))
        p_bg = None if pd.isna(row.get("blue_gold_k")) else float(row["blue_gold_k"])
        p_rg = None if pd.isna(row.get("red_gold_k")) else float(row["red_gold_k"])
        p_gd = None if pd.isna(row.get("gold_diff_k")) else float(row["gold_diff_k"])
        p_occ = bool(row.get("gold_occluded", False)) if pd.notna(row.get("gold_occluded")) else False
        total += 1
        if expected is None:
            ok = p_occ or (mode not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT))
            if t == 541.0:
                ok = ok and (p_bg is None and p_rg is None)
            status = "OCC_OK" if ok else "OCC_FAIL"
        else:
            eb, er = expected
            ok = (p_bg is not None and p_rg is not None and abs(p_bg - eb) <= 0.15 and abs(p_rg - er) <= 0.15)
            status = "GT_OK" if ok else "GT_FAIL"
        if ok:
            matched += 1
        print(f"  t={t:7.2f}s [{mode:9s}] | PQ=({p_bg}, {p_rg}, d={p_gd}, occ={p_occ}) | GT={expected} -> {status}")
    print(f"  GROUND-TRUTH ACCURACY: {matched}/{total} ({100.0 * matched / max(1, total):.1f}%)")
    return matched == total, matched, total


def pick_extra_g1_timestamps(df: pd.DataFrame) -> list[float]:
    live = df[df["hud_mode"].isin([HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT]) & (~df["gold_occluded"].fillna(False))]
    ts: list[float] = []
    # Include all hard timestamps for visual sheet + 12 uniform/high-risk frames
    ts.extend(sorted(VERIFIED_G1_GROUND_TRUTH.keys()))
    if len(live) >= 10:
        for i in np.linspace(0, len(live) - 1, 10, dtype=int):
            ts.append(round(float(live.iloc[int(i)]["t_sec"]), 2))
    risk = live[
        live["blue_gold_k"].apply(lambda x: pd.notna(x) and any(d in f"{x:.1f}" for d in ("6", "8", "9")))
        | live["red_gold_k"].apply(lambda x: pd.notna(x) and any(d in f"{x:.1f}" for d in ("6", "8", "9")))
    ]
    if len(risk) >= 8:
        for i in np.linspace(0, len(risk) - 1, 8, dtype=int):
            ts.append(round(float(risk.iloc[int(i)]["t_sec"]), 2))
    kept: list[float] = []
    for t in ts:
        if all(abs(t - kt) >= 1.5 for kt in kept):
            kept.append(t)
    return sorted(kept)


def verify_g1_spotcheck(
    df: pd.DataFrame, video: Path, anchor_vecs: dict[str, np.ndarray], out_sheet: Path | None
) -> tuple[bool, int, int]:
    ts_list = pick_extra_g1_timestamps(df)
    print(f"\n=== GAME 1 VISUAL + PILL-WINOCR SPOT-CHECK ({len(ts_list)} frames) ===")
    frames: list[tuple[str, np.ndarray]] = []
    t_map: dict[str, float] = {}
    for i, t in enumerate(ts_list):
        fr = grab_frame(video, t)
        if fr is not None:
            key = f"g1_{i}"
            frames.append((key, fr))
            t_map[key] = t

    pill_gt = run_pill_winocr_on_frames(frames, anchor_vecs)
    sheet_rows: list[np.ndarray] = []
    checked = 0
    matched = 0

    for key, fr in frames:
        t = t_map[key]
        gt = pill_gt[key]
        idx = int((df["t_sec"] - t).abs().idxmin())
        row = df.iloc[idx]
        p_bg = None if pd.isna(row.get("blue_gold_k")) else float(row["blue_gold_k"])
        p_rg = None if pd.isna(row.get("red_gold_k")) else float(row["red_gold_k"])
        p_gd = None if pd.isna(row.get("gold_diff_k")) else float(row["gold_diff_k"])
        p_occ = bool(row.get("gold_occluded", False)) if pd.notna(row.get("gold_occluded")) else False
        mode = str(row.get("hud_mode"))

        checked += 1
        if not gt["visible"]:
            ok = p_occ or (mode not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT))
            status = "OCC_OK" if ok else "OCC_MISS"
        elif gt["pill_side"] in ("blue", "red") and gt["pill"] is not None:
            ok = (p_gd is not None and abs(p_gd - gt["pill"]) <= 0.155)
            status = "PILL_OK" if ok else "PILL_ERR"
        elif gt["pill_side"] == "none":
            ok = (p_gd is not None and abs(p_gd) <= 0.555)
            status = "EVEN_OK" if ok else "EVEN_ERR"
        else:
            ok = (p_bg is not None and p_rg is not None)
            status = "NO_OCR_P"

        if ok:
            matched += 1
        print(
            f"  t={t:7.2f}s [{mode:9s}] | PQ=({p_bg}, {p_rg}, d={p_gd}, occ={p_occ}) | "
            f"PILL_OCR=({gt['pill_side']}, {gt['pill']}, vis={gt['visible']}) -> {status}"
        )

        if out_sheet is not None:
            tc = fr[8:106, 720:1200]
            vis_im = cv2.resize(tc, (960, 196), interpolation=cv2.INTER_NEAREST)
            col = (80, 230, 80) if ok else (60, 60, 255)
            lbl = f"t={t:.1f}s [{status}] PQ:{p_bg}/{p_rg} (d={p_gd}) occ={p_occ} | PILL_OCR:{gt['pill_side']}={gt['pill']}"
            cv2.rectangle(vis_im, (0, 166), (960, 196), (16, 18, 24), -1)
            cv2.putText(vis_im, lbl, (8, 187), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)
            sheet_rows.append(vis_im)

    if out_sheet is not None and sheet_rows:
        out_sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_sheet), np.vstack(sheet_rows))
        print(f"  Saved visual spot-check sheet -> {out_sheet}")

    print(f"  PILL SPOT-CHECK ACCURACY: {matched}/{checked} ({100.0 * matched / max(1, checked):.1f}%)")
    return matched == checked, matched, checked


def verify_cross_game(
    video: Path, reader: DigitReader, anchor_vecs: dict[str, np.ndarray], cg_sheet: Path | None
) -> tuple[bool, int, int]:
    seg_path = video.with_suffix(".segments.json")
    if not seg_path.exists():
        print("\n=== CROSS-GAME CHECK SKIPPED (segments.json not found) ===")
        return True, 0, 0
    seg_data = json.loads(seg_path.read_text(encoding="utf-8"))
    frames: list[tuple[str, np.ndarray]] = []
    meta_t: dict[str, tuple[int, float]] = {}

    offset = 0.0
    for s in seg_data["segments"]:
        cs, ce = float(s["clip_start"]), float(s["clip_end"])
        gnum = int(s["game"])
        if gnum >= 2:
            g_s = offset + (float(s["in_game_start"]) - cs) + 180.0
            g_e = offset + (float(s["game_end"]) - cs) - 120.0
            for j, t in enumerate(np.linspace(g_s, g_e, 4)):
                fr = grab_frame(video, float(t))
                if fr is not None:
                    key = f"g{gnum}_{j}"
                    frames.append((key, fr))
                    meta_t[key] = (gnum, float(t))
        offset += ce - cs

    if not frames:
        return True, 0, 0

    pill_gt = run_pill_winocr_on_frames(frames, anchor_vecs)
    print(f"\n=== CROSS-GAME SPOT-CHECK (Games 2-4, {len(frames)} frames) ===")
    sheet_rows: list[np.ndarray] = []
    checked = 0
    matched = 0
    for key, fr in frames:
        gnum, t = meta_t[key]
        gt = pill_gt[key]
        top_ex = TopZoneExtractor(reader)
        res = top_ex.extract(fr)
        ex_bg = res.get("blue_gold_k")
        ex_rg = res.get("red_gold_k")
        ex_gd = res.get("gold_diff_k")
        ex_occ = bool(res.get("gold_occluded", False))

        checked += 1
        if not gt["visible"]:
            ok = ex_occ
            status = "OCC_OK" if ok else "OCC_MISS"
        elif gt["pill_side"] in ("blue", "red") and gt["pill"] is not None:
            ok = (ex_gd is not None and abs(ex_gd - gt["pill"]) <= 0.155)
            status = "PILL_OK" if ok else "PILL_ERR"
        elif gt["pill_side"] == "none":
            ok = (ex_gd is not None and abs(ex_gd) <= 0.555)
            status = "EVEN_OK" if ok else "EVEN_ERR"
        else:
            ok = (ex_bg is not None and ex_rg is not None)
            status = "NO_OCR_P"

        if ok:
            matched += 1
        print(
            f"  G{gnum} t={t:7.1f}s | EX=({ex_bg}, {ex_rg}, d={ex_gd}, occ={ex_occ}) | "
            f"PILL_OCR=({gt['pill_side']}, {gt['pill']}, vis={gt['visible']}) -> {status}"
        )

        if cg_sheet is not None:
            tc = fr[8:106, 720:1200]
            vis_im = cv2.resize(tc, (960, 196), interpolation=cv2.INTER_NEAREST)
            col = (80, 230, 80) if ok else (60, 60, 255)
            lbl = f"G{gnum} t={t:.1f}s [{status}] EX:{ex_bg}/{ex_rg} (d={ex_gd}) occ={ex_occ} | PILL_OCR:{gt['pill_side']}={gt['pill']}"
            cv2.rectangle(vis_im, (0, 166), (960, 196), (16, 18, 24), -1)
            cv2.putText(vis_im, lbl, (8, 187), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)
            sheet_rows.append(vis_im)

    if cg_sheet is not None and sheet_rows:
        cg_sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cg_sheet), np.vstack(sheet_rows))
        print(f"  Saved cross-game visual sheet -> {cg_sheet}")

    print(f"  CROSS-GAME ACCURACY: {matched}/{checked} ({100.0 * matched / max(1, checked):.1f}%)")
    return matched == checked, matched, checked


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify global team gold extraction quality.")
    parser.add_argument("parquet", type=Path, help="Path to .hud_10fps.parquet")
    parser.add_argument("--video", type=Path, required=True, help="Path to source MP4")
    parser.add_argument("--cross-game-check", action="store_true", help="Also spot-check Games 2-4")
    parser.add_argument("--out-sheet", type=Path, default=None, help="Output path for gold_verify_sheet.png")
    args = parser.parse_args()

    df = pd.read_parquet(str(args.parquet))
    reader = DigitReader()
    anchor_vecs = _load_anchor_vecs(reader.profile_dir)

    ok_audit, _ = audit_parquet(df)
    ok_gt, _, _ = verify_g1_ground_truth(df)
    ok_g1, _, _ = verify_g1_spotcheck(df, args.video.resolve(), anchor_vecs, args.out_sheet)
    ok_cg = True
    if args.cross_game_check:
        cg_sheet = (args.out_sheet.parent / "cross_game_verify_sheet.png") if args.out_sheet else None
        ok_cg, _, _ = verify_cross_game(args.video.resolve(), reader, anchor_vecs, cg_sheet)

    sys.exit(0 if (ok_audit and ok_gt and ok_g1 and ok_cg) else 1)


if __name__ == "__main__":
    main()
