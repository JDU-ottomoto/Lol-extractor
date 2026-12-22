#!/usr/bin/env python3
"""Invariant audit & visual contact-sheet verification for top-HUD kills and top-right kill-feed enrichment."""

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

from analyze_draft import DEFAULT_DDRAGON_VERSION  # noqa: E402
from ingame.kill_feed import KillFeedExtractor  # noqa: E402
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


def audit_parquet_and_events(df: pd.DataFrame, meta: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    live = df[df["hud_mode"].isin([HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT])].copy().reset_index(drop=True)
    bk = live["blue_kills"]
    rk = live["red_kills"]
    occ = live["kills_occluded"].fillna(False).astype(bool) if "kills_occluded" in live.columns else pd.Series(False, index=live.index)
    sec2 = live["kills_second_attempt"].fillna(False).astype(bool) if "kills_second_attempt" in live.columns else pd.Series(False, index=live.index)
    chk = live["kills_check_ok"].fillna(False).astype(bool) if "kills_check_ok" in live.columns else pd.Series(False, index=live.index)

    valid = bk.notna() & rk.notna()
    bk_v = bk[valid].astype(int)
    rk_v = rk[valid].astype(int)
    drops_b = int((bk_v.diff() < 0).sum())
    drops_r = int((rk_v.diff() < 0).sum())
    oor_b = int(((bk_v < 0) | (bk_v > 99)).sum())
    oor_r = int(((rk_v < 0) | (rk_v > 99)).sum())
    bad_chk = int((~chk).sum())

    # Check non-live rows are strictly null
    nonlive = df[~df["hud_mode"].isin([HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT])]
    nonlive_bad = int((nonlive["blue_kills"].notna() | nonlive["red_kills"].notna()).sum()) if len(nonlive) else 0

    final_b = int(bk_v.iloc[-1]) if len(bk_v) else 0
    final_r = int(rk_v.iloc[-1]) if len(rk_v) else 0

    kl_evs = [e for e in meta.get("events", []) if e.get("type") == "kill"]
    b_evs = [e for e in kl_evs if e.get("side") == "blue"]
    r_evs = [e for e in kl_evs if e.get("side") == "red"]
    b_vals = [int(e["value"]) for e in b_evs]
    r_vals = [int(e["value"]) for e in r_evs]
    ev_b_ok = (b_vals == list(range(1, final_b + 1)))
    ev_r_ok = (r_vals == list(range(1, final_r + 1)))
    fb_count = sum(1 for e in kl_evs if e.get("first_blood"))
    fb_ok = (fb_count == 1) if kl_evs else True
    matched = sum(1 for e in kl_evs if e.get("kill_feed_verified"))
    replay_unm = sum(1 for e in kl_evs if not e.get("kill_feed_verified"))

    passed = (
        drops_b == 0 and drops_r == 0
        and oor_b == 0 and oor_r == 0
        and bad_chk == 0 and nonlive_bad == 0
        and ev_b_ok and ev_r_ok and fb_ok
    )

    print("\n=== KILLS PARQUET & EVENTS AUDIT ===")
    print(f"  live_rows               : {len(live)}")
    print(f"  occluded_rows           : {int(occ.sum())}")
    print(f"  second_attempt_rows     : {int(sec2.sum())}")
    print(f"  mono_drops (B / R)      : {drops_b} / {drops_r}")
    print(f"  out_of_range (B / R)    : {oor_b} / {oor_r}")
    print(f"  kills_check_ok_false    : {bad_chk}")
    print(f"  nonlive_non_null        : {nonlive_bad}")
    print(f"  final_kills (B / R)     : {final_b} / {final_r}")
    print(f"  blue_kill_events        : {b_vals} (ok={ev_b_ok})")
    print(f"  red_kill_events         : {r_vals} (ok={ev_r_ok})")
    print(f"  first_blood_count       : {fb_count} (ok={fb_ok})")
    print(f"  feed_matched / replay   : {matched} / {replay_unm}")
    print(f"  kills_qa                : {meta.get('kills_qa')}")
    print(f"  AUDIT RESULT            : {'PASS' if passed else 'FAIL'}")

    print("\n=== ALL EMITTED KILL EVENTS ===")
    for e in kl_evs:
        asst = ",".join(a["player"] for a in e.get("assists", []))
        fb_tag = " [FB]" if e.get("first_blood") else ""
        if e.get("kill_feed_verified"):
            print(
                f"  t={e['t_sec']:7.1f}s ({e['t_hms']}) clk={str(e.get('game_clock_sec')):>4s}s "
                f"[{e['side']:4s} #{e['value']:2d}]{fb_tag:5s} "
                f"{e['killer']} ({e['killer_name']}) > {e['victim']} ({e['victim_name']}) "
                f"| A=[{asst}]"
            )
        else:
            print(
                f"  t={e['t_sec']:7.1f}s ({e['t_hms']}) clk={str(e.get('game_clock_sec')):>4s}s "
                f"[{e['side']:4s} #{e['value']:2d}]{fb_tag:5s} UNVERIFIED ({e.get('detail')})"
            )
    return passed, kl_evs


def build_g1_kills_sheet(df: pd.DataFrame, video: Path, kl_evs: list[dict[str, Any]], out_sheet: Path) -> None:
    """Render every Game 1 kill event with top-center score crop (-0.5s, +1.0s) and top-right kill-feed crop."""
    panels: list[np.ndarray] = []
    W = 1280
    for e in kl_evs:
        t_ev = float(e["t_sec"])
        fr_pre = grab_frame(video, max(541.0, t_ev - 0.5))
        fr_post = grab_frame(video, t_ev + 1.0)
        if fr_post is None:
            continue
        tc_pre = fr_pre[12:62, 886:1034] if fr_pre is not None else np.zeros((50, 148, 3), dtype=np.uint8)
        tc_post = fr_post[12:62, 886:1034]
        tc_pair = np.vstack([
            cv2.resize(tc_pre, (280, 95), interpolation=cv2.INTER_NEAREST),
            cv2.resize(tc_post, (280, 95), interpolation=cv2.INTER_NEAREST),
        ])
        cv2.putText(tc_pair, f"-0.5s ({t_ev-0.5:.1f})", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        cv2.putText(tc_pair, f"+1.0s ({t_ev+1.0:.1f})", (4, 111), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

        kf_crop = fr_post[134:346, 1580:1920]
        kf_vis = cv2.resize(kf_crop, (620, 190), interpolation=cv2.INTER_AREA)

        idx = int((df["t_sec"] - (t_ev + 1.0)).abs().idxmin())
        pq_r = df.iloc[idx]
        pq_b = pq_r.get("blue_kills")
        pq_red = pq_r.get("red_kills")
        pq_s = f"{int(pq_b) if pd.notna(pq_b) else 'N'}-{int(pq_red) if pd.notna(pq_red) else 'N'}"

        info = np.full((190, W - 280 - 620, 3), (18, 22, 30), dtype=np.uint8)
        col = (90, 235, 90) if e.get("kill_feed_verified") else (80, 200, 255)
        fb_tag = " [FIRST BLOOD]" if e.get("first_blood") else ""
        cv2.putText(info, f"{e['side'].upper()} #{e['value']}  t={t_ev:.1f}s  PQ={pq_s}{fb_tag}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col, 1, cv2.LINE_AA)
        if e.get("kill_feed_verified"):
            cv2.putText(info, f"K: {e['killer']} ({e['killer_name']})", (12, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(info, f"V: {e['victim']} ({e['victim_name']})", (12, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 200, 200), 1, cv2.LINE_AA)
            asst = ", ".join(a["player"] for a in e.get("assists", [])) or "(solo)"
            cv2.putText(info, f"A: {asst}", (12, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 225, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(info, f"UNVERIFIED: {e.get('detail')}", (12, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 200, 255), 1, cv2.LINE_AA)

        row_img = np.hstack([tc_pair, info, kf_vis])
        sep = np.full((3, W, 3), (50, 58, 72), dtype=np.uint8)
        panels.append(np.vstack([row_img, sep]))

    if panels:
        out_sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_sheet), np.vstack(panels))
        print(f"Saved G1 kills verification sheet -> {out_sheet} ({len(panels)} kills)")


def build_cross_game_sheet(video_full: Path, draft_path: Path, dd_dir: Path, out_sheet: Path) -> None:
    """Spot-check Games 2, 3, and 4 fresh frames (kills, multi-kills, non-champion objective bands, occluded)."""
    draft_data = json.loads(draft_path.read_text(encoding="utf-8"))
    reader = DigitReader()
    top_ex = TopZoneExtractor(reader)

    # Known moments across Games 2-4 + Game 1 occluded banner
    probes: list[tuple[int, float, str]] = [
        (1, 1946.0, "G1 occluded banner"),
        (2, 4594.0, "G2 feed check"),
        (2, 4636.0, "G2 non-champ objective band"),
        (2, 4940.0, "G2 kill"),
        (2, 5048.0, "G2 shutdown kill"),
        (2, 5190.0, "G2 kill"),
        (2, 5244.0, "G2 turret band (filter!)"),
        (2, 5384.0, "G2 objective band (filter!)"),
        (2, 5594.0, "G2 herald/dragon band (filter!)"),
        (2, 5686.0, "G2 turret band (filter!)"),
        (2, 6590.0, "G2 late 14-17 (11 towers)"),
        (3, 9500.0, "G3 check/occluded"),
        (4, 12450.0, "G4 late 17-11"),
    ]
    # Also quickly scan G3 [7500..9400] and G4 [11200..12400] at 0.2fps to find 2+ real kill-feed hits each!
    for gn, s0, dur in ((3, 7500.0, 1400.0), (4, 11200.0, 1200.0)):
        cmd = [
            "ffmpeg", "-v", "error", "-ss", str(s0), "-t", str(dur), "-i", str(video_full),
            "-vf", "fps=0.1,scale=1920:1080", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        g_draft = next(g for g in draft_data["games"] if g["game"] == gn)
        r_ids = [pl["champion_id"] for pl in g_draft["blue_side"]["players"] + g_draft["red_side"]["players"]]
        kf = KillFeedExtractor(dd_dir, r_ids)
        found = 0
        idx = 0
        fb = BASE_W * BASE_H * 3
        while found < 3:
            buf = p.stdout.read(fb)
            if not buf or len(buf) < fb:
                break
            t_cur = s0 + idx * 10.0
            idx += 1
            fr = np.frombuffer(buf, dtype=np.uint8).reshape((BASE_H, BASE_W, 3))
            hits = kf.extract(fr, t_cur)
            if hits:
                probes.append((gn, t_cur, f"G{gn} auto-hit ({len(hits)} bands)"))
                found += 1
        p.stdout.close()
        p.terminate()
        p.wait()

    print("\n=== CROSS-GAME SPOT CHECKS (G1 occ + G2-G4) ===")
    panels: list[np.ndarray] = []
    W = 1280
    for gn, t_s, note in probes:
        fr = grab_frame(video_full, t_s)
        if fr is None:
            continue
        g_draft = next(g for g in draft_data["games"] if g["game"] == gn)
        r_ids = [pl["champion_id"] for pl in g_draft["blue_side"]["players"] + g_draft["red_side"]["players"]]
        kf = KillFeedExtractor(dd_dir, r_ids)
        top_ex._cache.clear()
        top_ex._sigs.clear()
        t_out = top_ex.extract(fr)
        hits = kf.extract(fr, t_s)
        bk_s = t_out.get("blue_kills")
        rk_s = t_out.get("red_kills")
        occ = t_out.get("kills_occluded")
        print(f"  G{gn} t={t_s:7.1f}s ({note:28s}) | kills={bk_s}-{rk_s} occ={str(occ):5s} | feed_hits={len(hits)}")
        for h in hits:
            ac = ",".join(x[1] for x in h["assists"])
            print(f"      r{h['row']} [{h['side']:4s}] {h['killer']}({h['k_score']}) > {h['victim']}({h['v_score']}) A=[{ac}]")

        tc = cv2.resize(fr[12:62, 886:1034], (260, 88), interpolation=cv2.INTER_NEAREST)
        kfc = cv2.resize(fr[134:320, 1580:1920], (520, 150), interpolation=cv2.INTER_AREA)
        tc_pad = np.vstack([tc, np.full((62, 260, 3), (18, 22, 30), dtype=np.uint8)])
        cv2.putText(tc_pad, f"G{gn} t={t_s:.1f}s", (6, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(tc_pad, f"K={bk_s}-{rk_s} occ={occ}", (6, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 235, 150), 1)

        info = np.full((150, W - 260 - 520, 3), (18, 22, 30), dtype=np.uint8)
        cv2.putText(info, note, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 225, 140), 1, cv2.LINE_AA)
        for li, h in enumerate(hits[:4]):
            ac = ",".join(x[1] for x in h["assists"]) or "solo"
            cv2.putText(info, f"r{h['row']} [{h['side']}] {h['killer']}>{h['victim']} A:{ac}", (10, 58 + li * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 240, 255), 1, cv2.LINE_AA)
        if not hits:
            cv2.putText(info, "(0 champion kill-feed hits)", (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 160, 180), 1, cv2.LINE_AA)

        row_im = np.hstack([tc_pad, info, kfc])
        panels.append(np.vstack([row_im, np.full((3, W, 3), (50, 58, 72), dtype=np.uint8)]))

    if panels:
        out_sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_sheet), np.vstack(panels))
        print(f"Saved cross-game kills sheet -> {out_sheet} ({len(panels)} frames)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--g1-dir", type=Path, default=ROOT_DIR / "outputs" / "worlds_2026_finale_g1")
    parser.add_argument("--video-full", type=Path, default=ROOT_DIR / "outputs" / "c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.mp4")
    parser.add_argument("--draft", type=Path, default=ROOT_DIR / "outputs" / "c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.draft_feed.json")
    parser.add_argument("--artifact-dir", type=Path, default=Path(r"C:\Users\jeand\.gemini\antigravity\brain\338fee22-263a-4f0c-9983-01a3b33af524"))
    args = parser.parse_args()

    pq_p = sorted(args.g1_dir.glob("*.hud_10fps.parquet"))[0]
    meta_p = sorted(args.g1_dir.glob("*.ingame_meta.json"))[0]
    vid_g1 = sorted(args.g1_dir.glob("*.g1.mp4"))
    vid_for_g1 = vid_g1[0] if vid_g1 else args.video_full

    df = pd.read_parquet(pq_p)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    passed, kl_evs = audit_parquet_and_events(df, meta)
    build_g1_kills_sheet(df, vid_for_g1, kl_evs, args.artifact_dir / "kills_verify_sheet.png")
    build_cross_game_sheet(args.video_full, args.draft, ROOT_DIR / "data" / "ddragon" / DEFAULT_DDRAGON_VERSION, args.artifact_dir / "kills_cross_game_sheet.png")

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
