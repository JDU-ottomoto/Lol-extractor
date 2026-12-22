#!/usr/bin/env python3
"""Verify Phase 4 Baron Powerplay detection invariants & render visual verification contact sheets."""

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

from analyze_draft import map_segments_to_trimmed_timeline  # noqa: E402
from ingame.layout import BASE_H, BASE_W  # noqa: E402
from ingame.ocr_digits import DigitReader  # noqa: E402
from ingame.zone_top import TopZoneExtractor  # noqa: E402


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


def _annotate_tile(
    frame: np.ndarray,
    side: str,
    title: str,
    det: dict[str, Any],
    row_side: str | None = None,
) -> np.ndarray:
    x0, x1 = (320, 540) if side == "blue" else (1380, 1600)
    crop = frame[0:116, x0:x1].copy()
    det_side = det.get("baron_active_side")
    ok_col = (80, 230, 120) if det_side == side else (190, 190, 200)
    if row_side is not None and det_side != row_side:
        ok_col = (60, 180, 255)
    # Draw matched box if hit
    pos = det.get("baron_pos")
    if pos is not None and det_side == side:
        px, py = pos
        if x0 <= px < x1 and 0 <= py < 116:
            cv2.rectangle(crop, (px - x0, py), (px - x0 + 26, py + 26), (0, 255, 180), 1)
    hdr = np.full((34, crop.shape[1], 3), (18, 22, 30), dtype=np.uint8)
    cv2.putText(hdr, title, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 225, 120), 1, cv2.LINE_AA)
    ncc = det.get("baron_ncc")
    bar_p = det.get("baron_blue_bar_p" if side == "blue" else "baron_red_bar_p")
    ncc_s = f"{ncc:.3f}" if isinstance(ncc, (int, float)) else "-"
    bp_s = f"{bar_p:.2f}" if isinstance(bar_p, (int, float)) else "-"
    lbl = f"det={det_side} ncc={ncc_s} bar={bp_s}"
    if row_side is not None:
        lbl = f"pq={row_side} {lbl}"
    cv2.putText(hdr, lbl, (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.31, ok_col, 1, cv2.LINE_AA)
    return np.vstack([hdr, crop])


def build_g1_sheet(
    df: pd.DataFrame,
    baron_events: list[dict[str, Any]],
    video: Path,
    top_ex: TopZoneExtractor,
    out_path: Path,
) -> None:
    rows_img: list[np.ndarray] = []
    for ev in baron_events:
        side = ev["side"]
        t0 = float(ev["t_sec"])
        t1 = float(ev["end_t_sec"])
        t_mid = 0.5 * (t0 + t1)
        offsets = [
            (f"B{ev['value']} pre {t0 - 0.1:.1f}s", t0 - 0.1),
            (f"B{ev['value']} onset {t0:.1f}s", t0),
            (f"B{ev['value']} +0.2s {t0 + 0.2:.1f}s", t0 + 0.2),
            (f"B{ev['value']} mid {t_mid:.1f}s", t_mid),
            (f"B{ev['value']} end {t1:.1f}s", t1),
            (f"B{ev['value']} +0.5s {t1 + 0.5:.1f}s", t1 + 0.5),
        ]
        tiles = []
        for lbl, ts in offsets:
            fr = _grab_frame(video, ts)
            if fr is None:
                tiles.append(np.zeros((150, 220, 3), dtype=np.uint8))
                continue
            det = top_ex.detect_baron_powerplay(fr)
            near = df.iloc[(df["t_sec"] - ts).abs().argsort().iloc[0]]
            pq_s = None if pd.isna(near.get("baron_active_side")) else str(near.get("baron_active_side"))
            tiles.append(_annotate_tile(fr, side, lbl, det, row_side=pq_s))
        strip = np.hstack(tiles)
        bar = np.full((26, strip.shape[1], 3), (26, 30, 44), dtype=np.uint8)
        gd = ev.get("gold_diff_delta_k")
        gd_s = f"{gd:+.1f}K" if gd is not None else "n/a"
        cv2.putText(
            bar,
            f"{ev['label']} ({side.upper()}) | t={t0:.1f}s -> {t1:.1f}s | dur={ev['duration_sec']:.1f}s | gold_swing={gd_s} | game_end={ev.get('ended_by_game_end')}",
            (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 250), 1, cv2.LINE_AA,
        )
        rows_img.append(np.vstack([bar, strip]))

    if rows_img:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), np.vstack(rows_img))
        print(f"Saved Game 1 Baron verification sheet -> {out_path}")


def build_cross_game_sheet(
    video: Path,
    top_ex: TopZoneExtractor,
    out_path: Path,
) -> tuple[int, int]:
    checks = [
        ("G2_R1_pre", 5176.2, "red", None),
        ("G2_R1_on", 5176.5, "red", "red"),
        ("G2_R1_mid", 5237.0, "red", "red"),
        ("G2_B1_mid", 6047.0, "blue", "blue"),
        ("G3_R1_mid", 8756.0, "red", "red"),
        ("G3_trap_pit", 9071.0, "red", None),
        ("G4_trap_pit1", 11194.0, "blue", None),
        ("G4_trap_pit2", 11419.0, "blue", None),
        ("G4_R1_mid", 11959.0, "red", "red"),
        ("G4_B_mid", 12499.0, "blue", "blue"),
        ("G1_elder_R", 2320.5, "red", None),
        ("G1_elder_B", 2741.0, "blue", None),
    ]
    tiles = []
    passed = 0
    for lbl, ts, side, expect in checks:
        fr = _grab_frame(video, ts)
        if fr is None:
            tiles.append(np.zeros((150, 220, 3), dtype=np.uint8))
            continue
        det = top_ex.detect_baron_powerplay(fr)
        got = det["baron_active_side"]
        ok = (got == expect)
        if ok:
            passed += 1
        tile = _annotate_tile(fr, side, f"{lbl} exp={expect}", det)
        col = (60, 220, 100) if ok else (60, 60, 255)
        cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), col, 2)
        tiles.append(tile)

    grid_rows = []
    for i in range(0, len(tiles), 4):
        row = tiles[i:i + 4]
        while len(row) < 4:
            row.append(np.zeros_like(tiles[0]))
        grid_rows.append(np.hstack(row))
    sheet = np.vstack(grid_rows)
    hdr = np.full((30, sheet.shape[1], 3), (22, 26, 36), dtype=np.uint8)
    cv2.putText(
        hdr,
        f"CROSS-GAME BARON POWERPLAY SPOT-CHECKS (Games 1-4 + Elder + Terrain Traps): {passed}/{len(checks)} EXACT",
        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 240, 150) if passed == len(checks) else (80, 120, 255), 1, cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([hdr, sheet]))
    print(f"Saved cross-game Baron verification sheet -> {out_path} ({passed}/{len(checks)})")
    return passed, len(checks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase 4 Baron Powerplay extraction.")
    parser.add_argument("parquet", type=Path, help="Game 1 hud_10fps.parquet")
    parser.add_argument("--video", type=Path, required=True, help="BO5 trimmed MP4 video")
    parser.add_argument("--meta", type=Path, required=True, help="Game 1 ingame_meta.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for PNG verification sheets")
    args = parser.parse_args()

    df = pd.read_parquet(str(args.parquet))
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    bqa = meta.get("baron_qa", {})
    baron_events = [e for e in meta.get("events", []) if e.get("type") == "baron"]

    errors: list[str] = []
    if float(bqa.get("baron_check_ok_pct", 0.0)) < 100.0:
        errors.append(f"baron_check_ok_pct={bqa.get('baron_check_ok_pct')} < 100.0")
    if not baron_events:
        errors.append("No baron events found in meta['events']")
    for ev in baron_events:
        if ev.get("side") not in ("blue", "red"):
            errors.append(f"Invalid baron side: {ev}")
        if ev.get("end_t_sec") is None or float(ev["end_t_sec"]) <= float(ev["t_sec"]):
            errors.append(f"Invalid baron span: {ev}")
        dur = float(ev.get("duration_sec", 0.0))
        if dur > 205.0 or (dur < 5.0 and not ev.get("ended_by_game_end")):
            errors.append(f"Out-of-range baron duration: {ev}")
    # Verify per-team numbering monotonic
    for side in ("blue", "red"):
        vals = [e["value"] for e in baron_events if e.get("side") == side]
        if vals != list(range(1, len(vals) + 1)):
            errors.append(f"Non-sequential {side} baron numbering: {vals}")
    # Verify no internal helper columns leaked into Parquet
    leaked = [c for c in ("_baron_changed", "_baron_blue_bar_p", "_baron_red_bar_p") if c in df.columns]
    if leaked:
        errors.append(f"Internal helper columns leaked to Parquet: {leaked}")
    # Verify non-live rows are strictly null
    non_live = df[~df["hud_mode"].isin(["standard", "teamfight"])]
    non_live_active = int(non_live["baron_active_side"].notna().sum()) if "baron_active_side" in df.columns else 0
    if non_live_active > 0:
        errors.append(f"Non-live rows with baron_active_side set: {non_live_active}")

    reader = DigitReader()
    top_ex = TopZoneExtractor(reader)
    build_g1_sheet(df, baron_events, args.video, top_ex, args.out_dir / "baron_verify_sheet.png")
    cg_pass, cg_total = build_cross_game_sheet(args.video, top_ex, args.out_dir / "baron_cross_game_sheet.png")
    if cg_pass != cg_total:
        errors.append(f"Cross-game spot-checks failed: {cg_pass}/{cg_total}")

    print("\n=== BARON VERIFICATION SUMMARY ===")
    print(f"  baron_qa       : {bqa}")
    print(f"  baron_events   : {len(baron_events)}")
    for ev in baron_events:
        print(
            f"    - {ev['label']} [{ev['side']}] t={ev['t_sec']:.1f}s->{ev['end_t_sec']:.1f}s "
            f"(dur={ev['duration_sec']:.1f}s, clk={ev['game_clock_sec']}->{ev['end_game_clock_sec']}, "
            f"gd={ev.get('gold_diff_delta_k')}, game_end={ev.get('ended_by_game_end')})"
        )
    print(f"  cross_game     : {cg_pass}/{cg_total}")
    if errors:
        print("  STATUS         : FAIL")
        for err in errors:
            print(f"    ! {err}")
        sys.exit(1)
    print("  STATUS         : PASS")


if __name__ == "__main__":
    main()
