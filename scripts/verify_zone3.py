#!/usr/bin/env python3
"""Verify Phase 7 Zone 3 rework, Energy/Rage/Flow/None bars (G1-G4), and redesigned HTML viewer."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from analyze_draft import DEFAULT_DDRAGON_VERSION, map_segments_to_trimmed_timeline  # noqa: E402
from ingame.gear_matcher import GearMatcher  # noqa: E402
from ingame.layout import (  # noqa: E402
    BOT_CENTER_CROP,
    BOT_LEFT_ROIS,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    classify_hud_mode,
    get_std_player_boxes,
)
from ingame.ocr_digits import DigitReader  # noqa: E402
from ingame.zone_bottom_center import BottomCenterZoneExtractor, _resource_bar_fill, extract_bars_60fps  # noqa: E402
from ingame.zone_bottom_left import BottomLeftZoneExtractor, load_champ_resource_types  # noqa: E402


def grab_frame(video: Path, t_sec: float) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{t_sec:.3f}", "-i", str(video),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, np.uint8).reshape((1080, 1920, 3))


def check_html_viewer(html_path: Path, expected_video_name: str) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not html_path.exists():
        return False, [f"Missing HTML viewer: {html_path}"]
    txt = html_path.read_text(encoding="utf-8")
    size_mb = html_path.stat().st_size / 1e6
    print(f"HTML Viewer: {html_path.name} ({size_mb:.2f} MB)")

    m_vid = re.search(r'<video[^>]*src="([^"]+)"', txt)
    if not m_vid:
        errs.append("No <video src=...> tag found")
    elif m_vid.group(1) != expected_video_name:
        errs.append(f"Unexpected video src={m_vid.group(1)!r}, expected {expected_video_name!r}")
    else:
        print(f"  video src OK: {m_vid.group(1)}")

    for needle in ("summ_icons", "ult_icons", "item_icons", "rune_icons", "p-bars", "lgd-tri", "rage-red"):
        if needle not in txt:
            errs.append(f"Missing expected viewer token: {needle}")

    # Extract JS block and run node --check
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
    meta: dict,
    video_g1: Path,
    gm: GearMatcher,
    out_path: Path,
) -> None:
    roster = meta["roster"]
    panels = []
    for t_target in (600.0, 1500.0, 2400.0):
        idx = int((df["t_sec"] - t_target).abs().idxmin())
        row = df.iloc[idx]
        t_s = float(row["t_sec"])
        fr = grab_frame(video_g1, t_s)
        crop = fr[818:1080, 455:1465].copy()
        hdr = np.full((148, crop.shape[1], 3), (18, 22, 30), dtype=np.uint8)
        cv2.putText(
            hdr,
            f"G1 t={t_s:.1f}s ({row['hud_mode']}) | clk={row.get('game_clock_sec')} | z3_ok={row.get('z3_check_ok')}",
            (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 255), 1, cv2.LINE_AA,
        )
        for p_idx in range(10):
            r_info = roster[p_idx]
            col_x = 12 if p_idx < 5 else 512
            row_y = 42 + (p_idx % 5) * 21
            rt = row.get(f"p{p_idx}_res_type")
            rc = row.get(f"p{p_idx}_res_color")
            mp = row.get(f"p{p_idx}_mana_pct")
            mp_s = f"{int(round(float(mp)*100))}%" if pd.notna(mp) else "-"
            lv = row.get(f"p{p_idx}_level")
            lv_s = int(lv) if pd.notna(lv) else "?"
            s1 = str(row.get(f"p{p_idx}_summ1_id") or "?")[:1]
            s2 = str(row.get(f"p{p_idx}_summ2_id") or "?")[:1]
            ks = gm.rune_names.get(str(row.get(f"p{p_idx}_rune_keystone") or ""), "?")[:10]
            rs = gm.rune_names.get(str(row.get(f"p{p_idx}_rune_secondary") or ""), "?")[:5]
            qd = bool(row.get(f"p{p_idx}_quest_done")) if pd.notna(row.get(f"p{p_idx}_quest_done")) else False
            qi = gm.item_names.get(str(row.get(f"p{p_idx}_quest_item") or ""), "")[:8] if qd else ""
            tr = gm.item_names.get(str(row.get(f"p{p_idx}_trinket") or ""), "-")[:6]
            n_it = sum(1 for k in range(6) if pd.notna(row.get(f"p{p_idx}_item{k}")))
            line = f"{r_info['name']:6s} L{lv_s} {s1}/{s2} {rt[:2]}:{rc[:2]}({mp_s}) tr={tr} it={n_it} {ks}/{rs}"
            if qd:
                line += f" Q:{qi}"
            col_bgr = (255, 205, 135) if p_idx < 5 else (155, 180, 255)
            if rt == "energy":
                col_bgr = (90, 235, 255)
            cv2.putText(hdr, line, (col_x, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, col_bgr, 1, cv2.LINE_AA)
        panels.append(np.vstack([hdr, crop]))
    cv2.imwrite(str(out_path), np.vstack(panels))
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
    gm = GearMatcher(dd_dir)

    print("\n=== Cross-Game Resource & Gear Checks (Games 1-4) ===")
    panels = []

    def _get_roster(gnum: int) -> list[str]:
        g = games[gnum]
        return [p["champion_id"] for p in g["blue_side"]["players"]] + [p["champion_id"] for p in g["red_side"]["players"]]

    # Helper to draw a labeled tile
    def _tile(img: np.ndarray, title: str, detail: str, color=(120, 255, 160)) -> np.ndarray:
        w = max(560, img.shape[1])
        hdr = np.full((42, w, 3), (18, 22, 30), dtype=np.uint8)
        cv2.putText(hdr, title, (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        cv2.putText(hdr, detail, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 240, 248), 1, cv2.LINE_AA)
        pad = np.zeros((img.shape[0], w, 3), dtype=np.uint8)
        pad[:, :img.shape[1]] = img
        return np.vstack([hdr, pad])

    bx0, by0, bx1, by1 = BOT_CENTER_CROP

    # 1) G1 Lee Sin (blue slot 1, Energy yellow)
    g1_roster = _get_roster(1)
    g1_res = [load_champ_resource_types(dd_dir, g1_roster)[c] for c in g1_roster]
    ls_hit = None
    for dt_ls in (90.0, 150.0, 210.0, 300.0, 420.0):
        t_cand = gr[1]["in_game_start_sec"] + dt_ls
        fr_c = grab_frame(bo5_video, t_cand)
        if classify_hud_mode(fr_c) != HUD_MODE_STANDARD:
            continue
        hp_c, mp_c, xp_c, cols_c = extract_bars_60fps(fr_c[by0:by1, bx0:bx1], HUD_MODE_STANDARD, res_types=g1_res)
        if hp_c[1] > 0.2 and mp_c[1] > 0.2:
            ls_hit = (t_cand, fr_c, hp_c, mp_c, cols_c)
            break
    if ls_hit is None:
        errs.append("G1 Lee Sin: no live standard HUD frame with energy > 20% found")
    else:
        t_g1, fr, hp, mp, cols = ls_hit
        if g1_res[1] != "energy" or cols[1] != "yellow":
            errs.append(f"G1 Lee Sin expected energy/yellow, got {g1_res[1]}/{cols[1]}")
        b_ls = get_std_player_boxes("blue", 1)
        crop_ls = cv2.resize(fr[b_ls.portrait[1]-4:b_ls.portrait[3]+4, 675:840], (495, 159), interpolation=cv2.INTER_NEAREST)
        print(f"  G1 LeeSin (t={t_g1:.0f}s): rt={g1_res[1]} rc={cols[1]} fill={mp[1]:.2f} hp={hp[1]:.2f}")
        panels.append(_tile(crop_ls, f"G1 Lee Sin (blue slot 1) t={t_g1:.0f}s", f"res_type={g1_res[1]} res_color={cols[1]} fill={mp[1]*100:.0f}% hp={hp[1]*100:.0f}%"))

    # 2) G2 Gnar (red slot 0, Rage white/yellow/red in Z3 + Z2 0/100 check)
    g2_roster = _get_roster(2)
    g2_rt_map = load_champ_resource_types(dd_dir, g2_roster)
    g2_res = [g2_rt_map[c] for c in g2_roster]
    gnar_idx = g2_roster.index("Gnar")
    g_side = "blue" if gnar_idx < 5 else "red"
    g_slot = gnar_idx if gnar_idx < 5 else gnar_idx - 5
    gnar_states: dict[str, tuple[float, float, np.ndarray]] = {}
    bl_g2 = BottomLeftZoneExtractor(reader, dd_dir, g2_roster)
    z2_gnar_hit = None
    g2_s = gr[2]["in_game_start_sec"]
    for dt in (120, 240, 300, 360, 480, 540, 660, 720, 840, 1080, 1155, 1260):
        t = g2_s + dt
        if t >= gr[2]["game_end_sec"]:
            continue
        fr = grab_frame(bo5_video, t)
        if classify_hud_mode(fr) != HUD_MODE_STANDARD:
            continue
        b_g = get_std_player_boxes(g_side, g_slot)
        hp_g, mp_g, _xp_g, cols_g = extract_bars_60fps(fr[by0:by1, bx0:bx1], HUD_MODE_STANDARD, res_types=g2_res)
        if np.isnan(hp_g[gnar_idx]) or float(hp_g[gnar_idx]) < 0.05:
            continue
        mp_pct, mp_col = float(mp_g[gnar_idx]), str(cols_g[gnar_idx])
        if mp_col not in gnar_states:
            c_g = cv2.resize(fr[b_g.portrait[1]-4:b_g.portrait[3]+4, 1075:1245], (510, 159), interpolation=cv2.INTER_NEAREST)
            gnar_states[mp_col] = (t, mp_pct, c_g)
        if z2_gnar_hit is None:
            ex2 = bl_g2.extract(fr)
            if ex2.get("selected_champ") == "Gnar":
                c_z2 = cv2.resize(fr[862:928, 10:175], (330, 132), interpolation=cv2.INTER_NEAREST)
                z2_gnar_hit = (t, ex2, c_z2)
    print(f"  G2 Gnar (idx={gnar_idx} {g_side} slot {g_slot}) rt={g2_res[gnar_idx]} states seen={ {k: round(v[1], 2) for k, v in gnar_states.items()} }")
    if g2_res[gnar_idx] != "rage":
        errs.append(f"G2 Gnar expected res_type='rage', got {g2_res[gnar_idx]}")
    if not any(k in gnar_states for k in ("white", "yellow", "red")):
        errs.append(f"G2 Gnar never detected non-empty rage state: {list(gnar_states.keys())}")
    if "none" not in gnar_states:
        errs.append(f"G2 Gnar never detected empty ('none') rage state (check dark-navy trap!): {list(gnar_states.keys())}")
    for st_col, (ts, pct, img_g) in sorted(gnar_states.items()):
        panels.append(_tile(img_g, f"G2 Gnar Z3 Rage [{st_col}] t={ts:.0f}s", f"res_type=rage res_color={st_col} fill={pct*100:.0f}%", color=(255, 255, 255) if st_col == "white" else (90, 235, 255)))
    if z2_gnar_hit is not None:
        tz2, ex2, img_z2 = z2_gnar_hit
        print(f"  G2 Gnar Z2 focus (t={tz2:.0f}s): rt={ex2.get('selected_res_type')} rc={ex2.get('selected_res_color')} {ex2.get('selected_res_cur')}/{ex2.get('selected_res_max')} pct={ex2.get('selected_res_pct')}")
        panels.append(_tile(img_z2, f"G2 Gnar Z2 Focus t={tz2:.0f}s", f"rt={ex2.get('selected_res_type')} rc={ex2.get('selected_res_color')} {ex2.get('selected_res_cur')}/{ex2.get('selected_res_max')} ({ex2.get('selected_res_pct')})"))
    else:
        print("  G2 Gnar Z2 focus: not hit in sampled timestamps (non-fatal)")

    # 3) G3 Ambessa (Energy yellow) & 4) G4 Akali (Energy yellow)
    for gnum, target_cid in ((3, "Ambessa"), (4, "Akali")):
        r_ids = _get_roster(gnum)
        rt_map = load_champ_resource_types(dd_dir, r_ids)
        r_types = [rt_map[c] for c in r_ids]
        t_idx = r_ids.index(target_cid)
        side = "blue" if t_idx < 5 else "red"
        slot = t_idx if t_idx < 5 else t_idx - 5
        found = None
        for dt in (180, 420, 720, 1080):
            t = gr[gnum]["in_game_start_sec"] + dt
            fr = grab_frame(bo5_video, t)
            if classify_hud_mode(fr) != HUD_MODE_STANDARD:
                continue
            hp, mp, xp, cols = extract_bars_60fps(fr[by0:by1, bx0:bx1], HUD_MODE_STANDARD, res_types=r_types)
            b_t = get_std_player_boxes(side, slot)
            tr, _ = gm.match_trinket(fr[b_t.trinket[1]:b_t.trinket[3], b_t.trinket[0]:b_t.trinket[2]], allow_fiddle=False)
            ks, _ = gm.match_keystone(fr[b_t.rune_keystone[1]:b_t.rune_keystone[3], b_t.rune_keystone[0]:b_t.rune_keystone[2]])
            n_it = sum(1 for ib in b_t.items if gm.match_item(fr[ib[1]:ib[3], ib[0]:ib[2]])[0] is not None)
            x0c = 675 if side == "blue" else 1075
            crop_t = cv2.resize(fr[b_t.portrait[1]-4:b_t.portrait[3]+4, x0c:x0c+165], (495, 159), interpolation=cv2.INTER_NEAREST)
            found = (t, r_types[t_idx], cols[t_idx], float(mp[t_idx]), tr, ks, n_it, crop_t)
            break
        if found is None:
            errs.append(f"G{gnum} {target_cid}: no standard HUD frame found")
            continue
        t, rt, rc, mpv, tr, ks, n_it, crop_t = found
        print(f"  G{gnum} {target_cid} ({side} {slot}, t={t:.0f}s): rt={rt} rc={rc} fill={mpv:.2f} tr={tr} ks={gm.rune_names.get(str(ks), ks)} items={n_it}")
        if rt != "energy" or rc != "yellow":
            errs.append(f"G{gnum} {target_cid}: expected energy/yellow, got {rt}/{rc}")
        panels.append(_tile(crop_t, f"G{gnum} {target_cid} ({side} slot {slot}) t={t:.0f}s", f"rt={rt} rc={rc} fill={mpv*100:.0f}% tr={tr} ks={gm.rune_names.get(str(ks), ks)} items={n_it}", color=(90, 235, 255)))

    if panels:
        cv2.imwrite(str(out_path), np.vstack(panels))
        print(f"Saved {out_path}")
    return len(errs) == 0, errs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True, help="Game 1 trimmed MP4")
    parser.add_argument("--bo5-video", type=Path, required=True, help="Full BO5 MP4 for cross-game checks")
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--draft-feed", type=Path, required=True)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ddragon", type=str, default=DEFAULT_DDRAGON_VERSION)
    args = parser.parse_args()

    dd_dir = ROOT_DIR / "data" / "ddragon" / args.ddragon
    df = pd.read_parquet(str(args.parquet))
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    gm = GearMatcher(dd_dir)

    errors: list[str] = []
    print(f"=== Game 1 Zone 3 Verification ({len(df):,} rows x {len(df.columns)} cols) ===")

    # 1) Zero internal '_' columns
    internal_cols = [c for c in df.columns if c.startswith("_")]
    if internal_cols:
        errors.append(f"Internal columns leaked into Parquet: {internal_cols[:10]}")
    else:
        print("  OK: 0 internal '_' columns in Parquet")

    # 2) Strict None on ALL non-live rows for ALL new Zone 3 & Zone 2 columns
    non_live = df[~df["hud_mode"].isin([HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT])]
    new_cols = ["z3_occluded", "z3_second_attempt", "z3_check_ok", "selected_res_color"]
    for i in range(10):
        new_cols += [
            f"p{i}_res_type", f"p{i}_res_color", f"p{i}_trinket",
            f"p{i}_rune_keystone", f"p{i}_rune_secondary", f"p{i}_quest_done", f"p{i}_quest_item",
        ] + [f"p{i}_item{k}" for k in range(6)]
    leaks = {c: int(non_live[c].notna().sum()) for c in new_cols if c in non_live.columns and non_live[c].notna().sum() > 0}
    if leaks:
        errors.append(f"Non-live null leaks ({len(non_live)} rows): {leaks}")
    else:
        print(f"  OK: 0 non-live null leaks across all {len(new_cols)} new columns ({len(non_live)} non-live rows)")

    # 3) Live checks: summoners, runes, levels, resource types/colors, quests
    live = df[df["hud_mode"].isin([HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT])]
    roster = meta["roster"]
    for i in range(10):
        r_info = roster[i]
        s1_u = list(live[f"p{i}_summ1_id"].dropna().unique())
        s2_u = list(live[f"p{i}_summ2_id"].dropna().unique())
        ks_u = list(live[f"p{i}_rune_keystone"].dropna().unique())
        rs_u = list(live[f"p{i}_rune_secondary"].dropna().unique())
        rt_u = list(live[f"p{i}_res_type"].dropna().unique())
        rc_u = list(live[f"p{i}_res_color"].dropna().unique())
        lvs = live[f"p{i}_level"].dropna().astype(int).to_list()
        drops = sum(1 for a, b in zip(lvs, lvs[1:]) if b < a)
        mp_s = live[f"p{i}_mana_pct"].dropna()
        print(
            f"  p{i} {r_info['name']:6s} ({r_info['champion_id']:9s}): "
            f"rt={rt_u} rc={rc_u} mp=[{mp_s.min():.2f}, med={mp_s.median():.2f}, max={mp_s.max():.2f}] | "
            f"summ={s1_u}/{s2_u} | ks={ks_u} rs={rs_u} | lv={min(lvs) if lvs else '?'}..{max(lvs) if lvs else '?'} drops={drops}"
        )
        if len(s1_u) != 1 or len(s2_u) != 1:
            errors.append(f"p{i} summoner flip/missing: s1={s1_u} s2={s2_u}")
        if len(ks_u) != 1 or len(rs_u) != 1:
            errors.append(f"p{i} rune lock missing/unstable: ks={ks_u} rs={rs_u}")
        if drops > 0:
            errors.append(f"p{i} level monotonic drops={drops}")
        if lvs and (min(lvs) < 1 or max(lvs) > 20):
            errors.append(f"p{i} level out of [1..20]: {min(lvs)}..{max(lvs)}")
        if r_info["champion_id"] == "LeeSin":
            if rt_u != ["energy"] or rc_u != ["yellow"]:
                errors.append(f"p{i} LeeSin expected energy/yellow, got {rt_u}/{rc_u}")
        else:
            if rt_u != ["mana"] or rc_u != ["blue"]:
                errors.append(f"p{i} {r_info['champion_id']} expected mana/blue, got {rt_u}/{rc_u}")

    # 4) Role Quest completion check at t=600s vs t=2400s
    r600 = df.iloc[int((df["t_sec"] - 600.0).abs().idxmin())]
    r2400 = df.iloc[int((df["t_sec"] - 2400.0).abs().idxmin())]
    q600 = [bool(r600[f"p{i}_quest_done"]) for i in range(10) if pd.notna(r600[f"p{i}_quest_done"])]
    q2400 = [bool(r2400[f"p{i}_quest_done"]) for i in range(10) if pd.notna(r2400[f"p{i}_quest_done"])]
    print(f"  Quest done @ t={r600['t_sec']:.1f}s: {sum(q600)}/10 | @ t={r2400['t_sec']:.1f}s: {sum(q2400)}/10")
    if sum(q600) != 0:
        errors.append(f"Expected 0/10 quest_done at t=600s, got {sum(q600)}/10")
    if sum(q2400) < 8:
        errors.append(f"Expected >=8/10 quest_done at t=2400s, got {sum(q2400)}/10")

    # 5) Spot check z3_qa
    z3_qa = meta.get("z3_qa") or {}
    print(f"  z3_qa: { {k: v for k, v in z3_qa.items() if k not in ('locked_summoners', 'locked_runes')} }")
    if z3_qa.get("z3_check_ok_pct", 0.0) < 99.0:
        errors.append(f"z3_check_ok_pct too low: {z3_qa.get('z3_check_ok_pct')}")

    # 6) HTML viewer verification
    html_ok, html_errs = check_html_viewer(args.html, args.video.name)
    errors.extend(html_errs)

    # 7) Render G1 verification sheet
    render_g1_verify_sheet(df, meta, args.video, gm, args.out_dir / "zone3_verify_sheet.png")

    # 8) Cross-game checks (G1-G4)
    cg_ok, cg_errs = run_cross_game_checks(
        args.bo5_video, args.segments, args.draft_feed, dd_dir, args.out_dir / "zone3_cross_game_sheet.png"
    )
    errors.extend(cg_errs)

    if errors:
        print("\nVERIFY_ZONE3: FAIL")
        for e in errors:
            print("  FAIL:", e)
        raise SystemExit(1)
    print("\nVERIFY_ZONE3: PASS")


if __name__ == "__main__":
    main()
