#!/usr/bin/env python3
"""Verification suite and contact-sheet renderer for Phase 5 Bottom-Left Champion Focus HUD rework."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from ingame.layout import BASE_H, BASE_W, BOT_LEFT_PANEL  # noqa: E402
from ingame.ocr_digits import DigitReader  # noqa: E402
from ingame.zone_bottom_left import BottomLeftZoneExtractor  # noqa: E402

VIDEO = ROOT_DIR / "outputs" / "c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.mp4"
DRAFT_FEED = ROOT_DIR / "outputs" / "c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.draft_feed.json"
G1_DIR = ROOT_DIR / "outputs" / "worlds_2026_finale_g1"
DD_DIR = ROOT_DIR / "data" / "ddragon" / "16.20.1"
ARTIFACT_DIR = Path(r"C:\Users\jeand\.gemini\antigravity\brain\338fee22-263a-4f0c-9983-01a3b33af524")


def _grab_full(t_sec: float) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, t_sec):.2f}", "-i", str(VIDEO),
        "-frames:v", "1", "-vf", f"scale={BASE_W}:{BASE_H}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=25)
    expected = BASE_W * BASE_H * 3
    if r.returncode != 0 or len(r.stdout) < expected:
        raise RuntimeError(f"ffmpeg failed at t={t_sec}")
    return np.frombuffer(r.stdout[:expected], dtype=np.uint8).reshape((BASE_H, BASE_W, 3)).copy()


def _render_card(title: str, frame: np.ndarray, lines: list[str], ok: bool = True) -> np.ndarray:
    x0, y0, x1, y1 = BOT_LEFT_PANEL
    crop = frame[y0:y1, x0:x1]
    crop_up = cv2.resize(crop, (548, 224), interpolation=cv2.INTER_NEAREST)
    panel = np.full((224, 548 + 460, 3), (18, 22, 30), dtype=np.uint8)
    panel[:, :548] = crop_up
    col = (90, 230, 120) if ok else (90, 100, 255)
    cv2.putText(panel, title, (558, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
    y = 46
    for ln in lines:
        cv2.putText(panel, ln, (558, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 230, 242), 1, cv2.LINE_AA)
        y += 22
    cv2.rectangle(panel, (0, 0), (panel.shape[1] - 1, panel.shape[0] - 1), (50, 62, 82), 1)
    return panel


def _row_lines(r: dict[str, Any]) -> list[str]:
    if not r.get("focus_visible") or r.get("selected_champ") is None or (isinstance(r.get("selected_champ"), float) and np.isnan(r.get("selected_champ"))):
        return [
            f"focus_visible={r.get('focus_visible')} occ={r.get('focus_occluded')}",
            "selected_champ=None (cleanly rejected/hidden)",
            f"hud_mode={r.get('hud_mode')}",
        ]
    def _iv(k: str) -> str:
        v = r.get(k)
        return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else str(int(v))
    def _fv(k: str, d: int = 2) -> str:
        v = r.get(k)
        return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.{d}f}"
    def _sv(k: str) -> str:
        v = r.get(k)
        return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)

    p_cd = f"CD({_fv('selected_passive_cd_sec',1)})" if r.get("selected_passive_on_cd") else "UP"
    sp_parts = []
    for sk in ("q", "w", "e", "r"):
        rk = _iv(f"selected_{sk}_rank")
        cd = f"cd{_fv(f'selected_{sk}_cd_sec',1)}" if r.get(f"selected_{sk}_on_cd") else "UP"
        st = r.get(f"selected_{sk}_stacks")
        st_s = f"x{int(st)}" if st is not None and not (isinstance(st, float) and np.isnan(st)) else ""
        sp_parts.append(f"{sk.upper()}:{rk}/{cd}{st_s}")
    p_st = r.get("selected_passive_stacks")
    p_st_s = f" x{int(p_st)}" if p_st is not None and not (isinstance(p_st, float) and np.isnan(p_st)) else ""
    s1_st = r.get("selected_summ1_stacks")
    s2_st = r.get("selected_summ2_stacks")
    s1 = f"{_sv('selected_summ1_id')}[{'cd'+_fv('selected_summ1_cd_sec',0) if r.get('selected_summ1_on_cd') else 'UP'}{'' if s1_st is None or (isinstance(s1_st,float) and np.isnan(s1_st)) else ' x'+str(int(s1_st))}]"
    s2 = f"{_sv('selected_summ2_id')}[{'cd'+_fv('selected_summ2_cd_sec',0) if r.get('selected_summ2_on_cd') else 'UP'}{'' if s2_st is None or (isinstance(s2_st,float) and np.isnan(s2_st)) else ' x'+str(int(s2_st))}]"

    return [
        f"Champ: {_sv('selected_champ')} Lv{_iv('selected_level')} (conf={_fv('selected_champ_conf',3)})",
        f"HP: {_iv('selected_hp_cur')}/{_iv('selected_hp_max')} ({_fv('selected_hp_pct',3)})",
        f"Res[{_sv('selected_res_type')}]: {_iv('selected_res_cur')}/{_iv('selected_res_max')} ({_fv('selected_res_pct',3)})",
        f"XP: {_fv('selected_xp_pct',3)}",
        f"AD={_iv('selected_ad')} AP={_iv('selected_ap')} AR={_iv('selected_armor')} MR={_iv('selected_mr')} AS={_fv('selected_as',2)} MS={_iv('selected_ms')}",
        f"P: {p_cd}{p_st_s}",
        f"Spells: {' '.join(sp_parts)}",
        f"Summs: {s1} | {s2}",
    ]


def main() -> None:
    pq_path = G1_DIR / f"{VIDEO.stem}.g1.hud_10fps.parquet"
    meta_path = G1_DIR / f"{VIDEO.stem}.g1.ingame_meta.json"
    df = pd.read_parquet(str(pq_path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fqa = meta.get("focus_qa", {})

    print("=== GAME 1 FOCUS PARQUET VERIFICATION ===")
    print(f"Rows: {len(df):,} | focus_visible: {int(df['focus_visible'].sum()):,} | occluded: {int(df['focus_occluded'].sum()):,}")
    print(f"focus_qa: {json.dumps(fqa, indent=2)}")

    checks: list[tuple[str, bool, str]] = []

    # 1. Zero non-null selected_* on replay/unknown or focus_visible==False
    sel_cols = [c for c in df.columns if c.startswith("selected_")]
    hidden = df[(~df["hud_mode"].isin(["standard", "teamfight"])) | (~df["focus_visible"])]
    bad_hidden = int(hidden[sel_cols].notna().any(axis=1).sum())
    checks.append(("Zero selected_* on replay/unknown/hidden", bad_hidden == 0, f"bad_rows={bad_hidden}"))

    # 2. Helper columns stripped
    helper_cols = [c for c in df.columns if c.startswith("_focus_")]
    checks.append(("Helper _focus_* cols stripped", len(helper_cols) == 0, f"found={helper_cols}"))

    vis = df[df["focus_visible"] & df["selected_champ"].notna()].copy()
    champs = sorted(vis["selected_champ"].unique().tolist())
    expected_g1 = {"Corki", "LeeSin", "Syndra", "JarvanIV", "Kalista", "Locke", "Olaf", "Nami", "KSante"}
    missing_g1 = sorted(expected_g1 - set(champs))
    checks.append(("G1 champion coverage (incl. Corki)", len(missing_g1) == 0, f"found={champs} missing={missing_g1}"))

    # 3. Resource type contract (LeeSin=energy, all others=mana, 0 other in G1)
    lee_res = vis[vis["selected_champ"] == "LeeSin"]["selected_res_type"].unique().tolist()
    non_lee_res = vis[vis["selected_champ"] != "LeeSin"]["selected_res_type"].unique().tolist()
    res_ok = (lee_res == ["energy"] and non_lee_res == ["mana"])
    checks.append(("G1 partype contract (LeeSin=energy, others=mana)", res_ok, f"lee={lee_res} others={non_lee_res}"))

    # 4. Monotonic level & spell ranks per champion + rank==0 not on_cd
    lv_viols = 0
    rk_viols = 0
    unl_cd = 0
    for cid, grp in vis.sort_values("t_sec").groupby("selected_champ"):
        lvs = grp["selected_level"].dropna().astype(int).tolist()
        lv_viols += sum(1 for a, b in zip(lvs, lvs[1:]) if b < a)
        for rk in ("q", "w", "e", "r"):
            vals = grp[f"selected_{rk}_rank"].dropna().astype(int).tolist()
            rk_viols += sum(1 for a, b in zip(vals, vals[1:]) if b < a)
            unl_cd += int(((grp[f"selected_{rk}_rank"] == 0) & (grp[f"selected_{rk}_on_cd"] == True)).sum())
    checks.append(("Level monotonic per champion (0 drops)", lv_viols == 0, f"drops={lv_viols}"))
    checks.append(("Spell ranks monotonic per champion (0 drops)", rk_viols == 0, f"drops={rk_viols}"))
    checks.append(("Unlearned (rank==0) never on_cd", unl_cd == 0, f"bad={unl_cd}"))

    # 5. Coverage thresholds
    def _cov(col: str) -> float:
        return round(100.0 * float(vis[col].notna().mean()), 2) if len(vis) else 0.0

    cov_checks = [
        ("Level coverage >= 99%", _cov("selected_level") >= 99.0, f"{_cov('selected_level')}%"),
        ("HP cur/max coverage >= 95%", _cov("selected_hp_cur") >= 95.0 and _cov("selected_hp_max") >= 95.0, f"cur={_cov('selected_hp_cur')}% max={_cov('selected_hp_max')}%"),
        ("Res cur/max coverage >= 95%", _cov("selected_res_cur") >= 95.0 and _cov("selected_res_max") >= 95.0, f"cur={_cov('selected_res_cur')}% max={_cov('selected_res_max')}%"),
        ("XP bar populated (mean > 0.15)", float(vis["selected_xp_pct"].mean()) > 0.15, f"mean={float(vis['selected_xp_pct'].mean()):.3f}"),
        ("6 stats coverage >= 98%", all(_cov(f"selected_{s}") >= 98.0 for s in ("ad", "ap", "armor", "mr", "as", "ms")),
         ", ".join(f"{s}={_cov(f'selected_{s}')}%" for s in ("ad", "ap", "armor", "mr", "as", "ms"))),
        ("Summ1/2 ID coverage >= 99%", _cov("selected_summ1_id") >= 99.0 and _cov("selected_summ2_id") >= 99.0, f"s1={_cov('selected_summ1_id')}% s2={_cov('selected_summ2_id')}%"),
        ("focus_check_ok_pct >= 98%", float(df.loc[vis.index, "focus_check_ok"].mean() * 100.0) >= 98.0, f"{float(df.loc[vis.index, 'focus_check_ok'].mean() * 100.0):.2f}%"),
    ]
    checks.extend(cov_checks)

    all_pass = True
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            all_pass = False

    # Render Game 1 verification sheet (12 key frames from Parquet)
    g1_ts = [610.0, 680.0, 800.0, 1050.0, 1300.0, 1600.0, 1950.0, 2200.0, 2500.0, 2650.0, 2760.0, 2850.0]
    g1_cards = []
    for t in g1_ts:
        idx = int((df["t_sec"] - t).abs().idxmin())
        row = df.iloc[idx].to_dict()
        fr = _grab_full(float(row["t_sec"]))
        title = f"G1 t={row['t_sec']:.1f}s ({row['hud_mode']}) | ok={row['focus_check_ok']}"
        g1_cards.append(_render_card(title, fr, _row_lines(row), ok=bool(row["focus_check_ok"])))
    sheet1_rows = [np.hstack(g1_cards[i:i + 2]) for i in range(0, len(g1_cards), 2)]
    sheet1_path = G1_DIR / "focus_verify_sheet.png"
    cv2.imwrite(str(sheet1_path), np.vstack(sheet1_rows))
    shutil.copy2(sheet1_path, ARTIFACT_DIR / "focus_verify_sheet.png")
    print(f"Saved {sheet1_path}")

    # Cross-game spot-check sheet (fresh Stage-1 extractor across Games 1-4!)
    draft = json.loads(DRAFT_FEED.read_text(encoding="utf-8"))
    reader = DigitReader()
    extractors: dict[int, BottomLeftZoneExtractor] = {}
    for g in draft["games"]:
        gnum = int(g["game"])
        r_ids = [p["champion_id"] for side in ("blue_side", "red_side") for p in g[side]["players"]]
        extractors[gnum] = BottomLeftZoneExtractor(reader, DD_DIR, r_ids)

    cross_specs = [
        (1, 610.0, "G1 Corki Lv1 Mana", lambda r: r.get("selected_champ") == "Corki" and r.get("selected_level") == 1 and r.get("selected_res_type") == "mana"),
        (1, 800.0, "G1 J4 Smite x1", lambda r: r.get("selected_champ") == "JarvanIV" and r.get("selected_summ2_id") == "Smite" and r.get("selected_summ2_stacks") == 1),
        (1, 1050.0, "G1 Syndra Stacks46+CDs", lambda r: r.get("selected_champ") == "Syndra" and r.get("selected_level") == 8 and r.get("selected_passive_stacks") == 46),
        (1, 2200.0, "G1 LeeSin Energy", lambda r: r.get("selected_champ") == "LeeSin" and r.get("selected_res_type") == "energy" and r.get("selected_level") == 15),
        (1, 2760.0, "G1 Locke Lv18+FlashCD", lambda r: r.get("selected_champ") == "Locke" and r.get("selected_level") == 18),
        (2, 3600.0, "G2 Naafiri Stacks2+CD", lambda r: r.get("selected_champ") == "Naafiri" and r.get("selected_res_type") == "mana" and r.get("selected_passive_stacks") == 2),
        (2, 4850.0, "G2 Gnar Lv15 Rage 0/100", lambda r: r.get("selected_champ") == "Gnar" and r.get("selected_level") == 15 and r.get("selected_res_type") == "rage" and r.get("selected_res_cur") == 0 and r.get("selected_res_max") == 100),
        (2, 5600.0, "G2 GEN Popup Reject", lambda r: not r.get("focus_visible") and r.get("selected_champ") is None),
        (3, 7900.0, "G3 Ambessa Energy", lambda r: r.get("selected_champ") == "Ambessa" and r.get("selected_res_type") == "energy" and r.get("selected_level") == 10),
        (3, 8400.0, "G3 Vi E2+Smite1", lambda r: r.get("selected_champ") == "Vi" and r.get("selected_level") == 13 and r.get("selected_e_stacks") == 2 and r.get("selected_summ2_stacks") == 1),
        (3, 9000.0, "G3 Rakan Dead 0/2344", lambda r: r.get("selected_champ") == "Rakan" and r.get("selected_hp_cur") == 0 and r.get("selected_res_cur") == 0),
        (4, 10340.0, "G4 Akali Energy", lambda r: r.get("selected_champ") == "Akali" and r.get("selected_res_type") == "energy" and r.get("selected_res_max") == 200),
        (4, 11400.0, "G4 TF Stacks1011", lambda r: r.get("selected_champ") == "TwistedFate" and r.get("selected_level") == 15 and r.get("selected_passive_stacks") == 1011),
        (4, 12100.0, "G4 GEN Popup Reject", lambda r: not r.get("focus_visible") and r.get("selected_champ") is None),
    ]
    print("\n=== CROSS-GAME SPOT-CHECKS (GAMES 1-4) ===")
    cg_cards = []
    cg_pass = 0
    for gnum, t, lbl, pred in cross_specs:
        fr = _grab_full(t)
        res = extractors[gnum].extract(fr)
        ok = bool(pred(res))
        if ok:
            cg_pass += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {lbl:26s} -> champ={res.get('selected_champ')} lv={res.get('selected_level')} hp={res.get('selected_hp_cur')}/{res.get('selected_hp_max')} res={res.get('selected_res_type')}:{res.get('selected_res_cur')}/{res.get('selected_res_max')} p_stk={res.get('selected_passive_stacks')} e_stk={res.get('selected_e_stacks')}")
        cg_cards.append(_render_card(f"{lbl} (t={t:.0f}s) [{'PASS' if ok else 'FAIL'}]", fr, _row_lines(res), ok=ok))
    sheet2_rows = [np.hstack(cg_cards[i:i + 2]) for i in range(0, len(cg_cards), 2)]
    sheet2_path = G1_DIR / "focus_cross_game_sheet.png"
    cv2.imwrite(str(sheet2_path), np.vstack(sheet2_rows))
    shutil.copy2(sheet2_path, ARTIFACT_DIR / "focus_cross_game_sheet.png")
    print(f"Cross-game: {cg_pass}/{len(cross_specs)} PASS | Saved {sheet2_path}")

    if not all_pass or cg_pass < len(cross_specs):
        print("\nOVERALL: FAIL")
        sys.exit(1)
    print("\nOVERALL: PASS")


if __name__ == "__main__":
    main()
