#!/usr/bin/env python3
"""Golden-frame accuracy & latency test across all 4 Worlds 2026 in-game HUD zones."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from ingame.layout import BOT_CENTER_CROP, classify_hud_mode  # noqa: E402
from ingame.ocr_digits import PROFILES_DIR, DigitReader  # noqa: E402
from ingame.zone_bottom_center import BottomCenterZoneExtractor, extract_bars_60fps  # noqa: E402
from ingame.zone_bottom_left import BottomLeftZoneExtractor  # noqa: E402
from ingame.zone_minimap import MinimapZoneExtractor  # noqa: E402
from ingame.zone_top import TopZoneExtractor  # noqa: E402


def patch_missing_symbols() -> None:
    """Ensure hud_small has '.'/'K', stat_tiny has '.', and plate_micro has crisp '5'."""
    npz_p = PROFILES_DIR / "glyphs.npz"
    meta_p = PROFILES_DIR / "glyphs_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    arrs = {k: np.load(str(npz_p))[k] for k in meta}

    def copy_char(src_bank: str, dst_bank: str, ch: str, replace: bool = False) -> None:
        if ch not in meta[src_bank]["chars"]:
            return
        si = meta[src_bank]["chars"].index(ch)
        if ch in meta[dst_bank]["chars"]:
            if not replace:
                return
            di = meta[dst_bank]["chars"].index(ch)
            arrs[dst_bank][di] = arrs[src_bank][si]
            meta[dst_bank]["aspects"][di] = meta[src_bank]["aspects"][si]
            meta[dst_bank]["rel_hs"][di] = meta[src_bank]["rel_hs"][si]
        else:
            meta[dst_bank]["chars"].append(ch)
            meta[dst_bank]["aspects"].append(meta[src_bank]["aspects"][si])
            meta[dst_bank]["rel_hs"].append(meta[src_bank]["rel_hs"][si])
            arrs[dst_bank] = np.concatenate([arrs[dst_bank], arrs[src_bank][si:si + 1]], axis=0)

    copy_char("top_bold", "hud_small", ".")
    copy_char("top_bold", "hud_small", "K")
    copy_char("top_bold", "stat_tiny", ".")
    copy_char("hud_small", "plate_micro", "5", replace=True)

    np.savez_compressed(str(npz_p), **arrs)
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    patch_missing_symbols()
    dd_dir = ROOT_DIR / "data" / "ddragon" / "16.20.1"
    default_feed = ROOT_DIR / "worlds_2026_finals" / "trimmed" / "c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.draft_feed.json"
    if not default_feed.exists():
        default_feed = Path(r"D:\LOL e-sports\worlds_2026_finals\trimmed\c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.draft_feed.json")
    feed_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_feed
    feed = json.loads(feed_path.read_text(encoding="utf-8"))
    g1 = feed["games"][0]
    g2 = feed["games"][1]
    roster_g1 = [p["champion_id"] for p in g1["blue_side"]["players"]] + [p["champion_id"] for p in g1["red_side"]["players"]]
    roster_g2 = [p["champion_id"] for p in g2["blue_side"]["players"]] + [p["champion_id"] for p in g2["red_side"]["players"]]

    reader = DigitReader()
    fdir = Path(r"C:\Users\jeand\.gemini\antigravity\brain\c3e8d5ed-7ff3-45f2-b8fa-f5eb0bb7cb64\scratch\ingame_frames")

    tests = [
        ("g1_early_04m", roster_g1, 780.0),
        ("g1_grubs_08m", roster_g1, 1020.0),
        ("g1_mid_18m", roster_g1, 1620.0),
        ("g1_late_28m", roster_g1, 2220.0),
        ("g1_end_36m", roster_g1, 2700.0),
        ("g2_mid_20m", roster_g2, 4620.0),
    ]

    for name, roster, t_sec in tests:
        fr = cv2.imread(str(fdir / f"{name}.jpg"))
        top_ex = TopZoneExtractor(reader)
        bl_ex = BottomLeftZoneExtractor(reader, dd_dir, roster)
        bc_ex = BottomCenterZoneExtractor(reader, dd_dir)
        mm_ex = MinimapZoneExtractor(reader, dd_dir, roster)

        t0 = time.perf_counter()
        mode = classify_hud_mode(fr)
        x0, y0, x1, y1 = BOT_CENTER_CROP
        hp, mp, xp = extract_bars_60fps(fr[y0:y1, x0:x1], mode)
        t_fast = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        z1 = top_ex.extract(fr) if mode != "replay" else {}
        z2 = bl_ex.extract(fr) if mode != "replay" else {}
        z3 = bc_ex.extract(fr, mode) if mode != "replay" else {}
        z4 = mm_ex.extract(fr, t_sec)
        t_full = (time.perf_counter() - t1) * 1000.0

        print(f"\n================ {name} [mode={mode}] fast={t_fast:.2f}ms full={t_full:.2f}ms ================")
        if z1:
            print("  Z1 TOP :", {k: z1[k] for k in (
                "game_clock_sec", "blue_kills", "red_kills", "blue_towers", "red_towers",
                "blue_gold_k", "red_gold_k", "gold_diff_k", "blue_grubs", "red_grubs",
                "blue_dragons", "red_dragons", "top_obj_type", "top_obj_up", "top_obj_timer_sec",
                "dragon_next_type", "dragon_up", "dragon_timer_sec",
            )})
        if z2 and z2.get("selected_champ"):
            print("  Z2 BOTL:", {k: z2[k] for k in (
                "selected_champ", "selected_level", "selected_hp_cur", "selected_hp_max",
                "selected_res_type", "selected_res_cur", "selected_res_max", "selected_xp_pct",
                "selected_ad", "selected_ap", "selected_armor", "selected_mr", "selected_as", "selected_ms",
                "selected_q_rank", "selected_w_rank", "selected_e_rank", "selected_r_rank",
                "selected_q_on_cd", "selected_q_cd_sec", "selected_e_on_cd", "selected_e_cd_sec",
                "selected_summ1_id", "selected_summ1_on_cd", "selected_summ1_cd_sec",
                "selected_summ2_id", "selected_summ2_on_cd",
            )})
        print("  Z3 BARS: hp=", [round(float(v), 2) if not np.isnan(v) else None for v in hp])
        print("           mp=", [round(float(v), 2) if not np.isnan(v) else None for v in mp])
        print("           xp=", [round(float(v), 2) if not np.isnan(v) else None for v in xp])
        if z3:
            print("  Z3 10P : lvls=", [z3.get(f"p{i}_level") for i in range(10)],
                  "ults=", [z3.get(f"p{i}_ult_ready") for i in range(10)])
            print("           cs  =", [z3.get(f"p{i}_cs") for i in range(10)])
            print("           kda =", [(z3.get(f"p{i}_kills"), z3.get(f"p{i}_deaths"), z3.get(f"p{i}_assists")) for i in range(10)])
            print("           vis =", [z3.get(f"p{i}_vision") for i in range(10)],
                  "lgd=", [z3.get(f"lane_gd_{r}") for r in ("top", "jng", "mid", "bot", "sup")])
            print("           sum1=", [z3.get(f"p{i}_summ1_id") for i in range(10)])
            print("           sum2=", [z3.get(f"p{i}_summ2_id") for i in range(10)])
        print("  Z4 MAP : mode=", z4.get("minimap_mode"),
              "towers_alive=", (z4.get("map_blue_towers_alive"), z4.get("map_red_towers_alive")),
              "plates=", (z4.get("map_blue_plates_total"), z4.get("map_red_plates_total")),
              "b_mid_t1_plate=", z4.get("plate_blue_mid_t1"), "b_bot_t1_plate=", z4.get("plate_blue_bot_t1"),
              "camps_up=", z4.get("map_camps_up_count"))
        vis_champs = [(roster[i], z4.get(f"p{i}_map_x"), z4.get(f"p{i}_map_y"), z4.get(f"p{i}_map_conf")) for i in range(10) if z4.get(f"p{i}_map_vis")]
        print(f"           tracked champs ({len(vis_champs)}/10):", vis_champs)
        print("           minions:", {f"{l}_{s[0]}": (z4.get(f"minions_{l}_{s}_count"), z4.get(f"minions_{l}_{s}_front")) for l in ("top", "mid", "bot") for s in ("blue", "red")})


if __name__ == "__main__":
    main()
