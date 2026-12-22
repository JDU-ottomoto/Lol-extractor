#!/usr/bin/env python3
"""Invariant audit & visual contact-sheet verification for top-HUD team tower counts (0..11)."""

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

from ingame.layout import BASE_H, BASE_W, HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT  # noqa: E402
from ingame.ocr_digits import DigitReader  # noqa: E402
from ingame.zone_top import TopZoneExtractor  # noqa: E402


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


def _render_tower_row(frame: np.ndarray, label: str, ok: bool) -> np.ndarray:
    l_c = frame[14:60, 705:808]
    r_c = frame[14:60, 1112:1215]
    pair = np.hstack([l_c, np.full((46, 16, 3), 30, dtype=np.uint8), r_c])
    vis = cv2.resize(pair, (900, 186), interpolation=cv2.INTER_NEAREST)
    bar = np.full((34, 900, 3), (18, 22, 30), dtype=np.uint8)
    col = (80, 235, 80) if ok else (60, 60, 255)
    cv2.putText(bar, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
    return np.vstack([vis, bar])


def audit_parquet_and_events(df: pd.DataFrame, meta: dict[str, Any]) -> tuple[bool, list[float]]:
    live = df[df["hud_mode"].isin([HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT])].copy().reset_index(drop=True)
    bt = live["blue_towers"]
    rt = live["red_towers"]
    occ = live["towers_occluded"].fillna(False).astype(bool) if "towers_occluded" in live.columns else pd.Series(False, index=live.index)
    sec2 = live["towers_second_attempt"].fillna(False).astype(bool) if "towers_second_attempt" in live.columns else pd.Series(False, index=live.index)
    chk = live["towers_check_ok"].fillna(False).astype(bool) if "towers_check_ok" in live.columns else pd.Series(False, index=live.index)

    valid = bt.notna() & rt.notna()
    bt_v = bt[valid].astype(int)
    rt_v = rt[valid].astype(int)
    drops_b = int((bt_v.diff() < 0).sum())
    drops_r = int((rt_v.diff() < 0).sum())
    oor_b = int(((bt_v < 0) | (bt_v > 11)).sum())
    oor_r = int(((rt_v < 0) | (rt_v > 11)).sum())
    bad_chk = int((~chk).sum())

    final_b = int(bt_v.iloc[-1]) if len(bt_v) else 0
    final_r = int(rt_v.iloc[-1]) if len(rt_v) else 0

    tw_evs = [e for e in meta.get("events", []) if e.get("type") == "tower"]
    b_evs = [e for e in tw_evs if e.get("side") == "blue"]
    r_evs = [e for e in tw_evs if e.get("side") == "red"]
    b_vals = [int(e["value"]) for e in b_evs]
    r_vals = [int(e["value"]) for e in r_evs]
    ev_b_ok = (b_vals == list(range(1, final_b + 1)))
    ev_r_ok = (r_vals == list(range(1, final_r + 1)))

    # Collect transition timestamps
    trans_ts: list[float] = []
    chg = live[valid & ((bt != bt.shift(1)) | (rt != rt.shift(1)))]
    for _, row in chg.iterrows():
        trans_ts.append(round(float(row["t_sec"]), 2))

    passed = (drops_b == 0 and drops_r == 0 and oor_b == 0 and oor_r == 0 and bad_chk == 0 and ev_b_ok and ev_r_ok)
    print("\n=== TOWER PARQUET & EVENTS AUDIT ===")
    print(f"  live_rows               : {len(live)}")
    print(f"  occluded_rows           : {int(occ.sum())}")
    print(f"  second_attempt_rows     : {int(sec2.sum())}")
    print(f"  mono_drops (B / R)      : {drops_b} / {drops_r}")
    print(f"  out_of_range (B / R)    : {oor_b} / {oor_r}")
    print(f"  towers_check_ok_false   : {bad_chk}")
    print(f"  final_towers (B / R)    : {final_b} / {final_r}")
    print(f"  blue_tower_events       : {b_vals} (ok={ev_b_ok})")
    print(f"  red_tower_events        : {r_vals} (ok={ev_r_ok})")
    print(f"  AUDIT RESULT            : {'PASS' if passed else 'FAIL'}")

    print("\n=== ALL EMITTED TOWER EVENTS ===")
    for e in tw_evs:
        print(f"  t={e['t_sec']:7.1f}s ({e['t_hms']}) clk={e['game_clock_sec']}s | {e['label']} {e.get('detail', '')}")
    return passed, trans_ts


def build_g1_transition_sheet(df: pd.DataFrame, video: Path, trans_ts: list[float], out_sheet: Path | None) -> None:
    if out_sheet is None:
        return
    probe_ts: list[float] = [541.0, 1068.9, 1096.4, 1950.5, 2334.4]
    for t in trans_ts:
        probe_ts.append(max(541.0, round(t - 0.5, 2)))
        probe_ts.append(round(t + 0.5, 2))
    # Deduplicate within 0.4s
    kept: list[float] = []
    for t in sorted(set(probe_ts)):
        if all(abs(t - kt) >= 0.4 for kt in kept):
            kept.append(t)

    rows: list[np.ndarray] = []
    for t in kept:
        fr = grab_frame(video, t)
        if fr is None:
            continue
        idx = int((df["t_sec"] - t).abs().idxmin())
        r = df.iloc[idx]
        bt = None if pd.isna(r.get("blue_towers")) else int(r["blue_towers"])
        rt = None if pd.isna(r.get("red_towers")) else int(r["red_towers"])
        occ = bool(r.get("towers_occluded", False)) if pd.notna(r.get("towers_occluded")) else False
        mode = str(r.get("hud_mode"))
        lbl = f"t={t:.1f}s [{mode}] PQ: B={bt} R={rt} occ={occ}"
        rows.append(_render_tower_row(fr, lbl, ok=True))
    if rows:
        out_sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_sheet), np.vstack(rows))
        print(f"\nSaved Game 1 tower transition sheet ({len(rows)} frames) -> {out_sheet}")


def verify_cross_game(video: Path, reader: DigitReader, cg_sheet: Path | None) -> tuple[bool, int, int]:
    seg_path = video.with_suffix(".segments.json")
    if not seg_path.exists():
        print("\n=== CROSS-GAME CHECK SKIPPED (segments.json not found) ===")
        return True, 0, 0
    seg_data = json.loads(seg_path.read_text(encoding="utf-8"))
    print("\n=== CROSS-GAME TOWER SPOT-CHECK (Games 2-4) ===")
    rows: list[np.ndarray] = []
    checked = 0
    ok_cnt = 0
    offset = 0.0
    for s in seg_data["segments"]:
        cs, ce = float(s["clip_start"]), float(s["clip_end"])
        gnum = int(s["game"])
        if gnum >= 2:
            g_s = offset + (float(s["in_game_start"]) - cs) + 180.0
            g_e = offset + (float(s["game_end"]) - cs) - 5.0
            ts = list(np.linspace(g_s, g_e, 5))
            for t in ts:
                fr = grab_frame(video, float(t))
                if fr is None:
                    continue
                top_ex = TopZoneExtractor(reader)
                res = top_ex.extract(fr)
                bt = res.get("blue_towers")
                rt = res.get("red_towers")
                occ = bool(res.get("towers_occluded", False))
                ok = occ or (bt is not None and rt is not None and 0 <= bt <= 11 and 0 <= rt <= 11)
                checked += 1
                if ok:
                    ok_cnt += 1
                print(f"  G{gnum} t={t:7.1f}s | EX: B={bt} R={rt} occ={occ} -> {'OK' if ok else 'FAIL'}")
                if cg_sheet is not None:
                    lbl = f"G{gnum} t={t:.1f}s EX: B={bt} R={rt} occ={occ}"
                    rows.append(_render_tower_row(fr, lbl, ok))
        offset += ce - cs
    if cg_sheet is not None and rows:
        cg_sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cg_sheet), np.vstack(rows))
        print(f"  Saved cross-game tower sheet -> {cg_sheet}")
    print(f"  CROSS-GAME RESULT: {ok_cnt}/{checked} valid")
    return ok_cnt == checked, ok_cnt, checked


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify top-HUD team tower count extraction.")
    parser.add_argument("parquet", type=Path, help="Path to .hud_10fps.parquet")
    parser.add_argument("--meta", type=Path, required=True, help="Path to .ingame_meta.json")
    parser.add_argument("--video", type=Path, required=True, help="Path to source MP4")
    parser.add_argument("--cross-game-check", action="store_true", help="Spot-check Games 2-4 including end-of-game")
    parser.add_argument("--out-sheet", type=Path, default=None, help="Output path for towers_verify_sheet.png")
    args = parser.parse_args()

    df = pd.read_parquet(str(args.parquet))
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    reader = DigitReader()

    ok_audit, trans_ts = audit_parquet_and_events(df, meta)
    build_g1_transition_sheet(df, args.video.resolve(), trans_ts, args.out_sheet)
    ok_cg = True
    if args.cross_game_check:
        cg_sheet = (args.out_sheet.parent / "towers_cross_game_sheet.png") if args.out_sheet else None
        ok_cg, _, _ = verify_cross_game(args.video.resolve(), reader, cg_sheet)

    sys.exit(0 if (ok_audit and ok_cg) else 1)


if __name__ == "__main__":
    main()
