#!/usr/bin/env python3
"""One-time calibration script for Worlds 2026 in-game HUD font glyphs, objective/dragon icons, and minimap terrain.

Samples diverse frames across a trimmed Worlds 2026 VOD, auto-labels clean HUD digit glyphs
using batched Windows OCR (once!), builds averaged OpenCV templates in:
    scripts/profiles/worlds_2026_ingame/
and generates calibration_sheet.png for visual verification.

Usage:
    python scripts/calibrate_ingame_hud.py <trimmed.mp4> [--game 1]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from analyze_draft import map_segments_to_trimmed_timeline, run_windows_ocr_batch  # noqa: E402
from ingame.layout import (  # noqa: E402
    BARON_ICON_TEMPLATE_ROIS,
    BARON_PROG_BAR_ROIS,
    BASE_H,
    BASE_W,
    BLUE_DRAGON_SLOTS,
    BOT_LEFT_ROIS,
    BOT_LEFT_SPELLS,
    BOT_LEFT_SPELL_CD_TEXT,
    BOT_LEFT_SPELL_RANKS,
    BOT_LEFT_SPELL_STACKS,
    BOT_LEFT_SPELL_STACK_OVERHANG_Y,
    BOT_LEFT_STAT_ICON_ANCHORS,
    ELDER_ICON_TEMPLATE_ROIS,
    ELDER_STACKED_ICON_ROIS,
    HUD_MODE_STANDARD,
    INHIBITOR_COORDS,
    MINIMAP_STD_RECT,
    RED_DRAGON_SLOTS,
    TOP_GOLD_ANCHOR_ROIS,
    TOP_OBJ_SLOT0_ICON,
    TOP_OBJ_SLOT1_ICON_COMPACT,
    TOP_OBJ_SLOT1_ICON_WIDE,
    TOP_ROIS,
    TOP_TOWER_ANCHOR_ROIS,
    TOWER_COORDS,
    classify_hud_mode,
    detect_minimap_rect,
    get_std_lane_gold_diff_box,
    get_std_player_boxes,
)
from ingame.ocr_digits import (  # noqa: E402
    GLYPH_H,
    GLYPH_W,
    PROFILES_DIR,
    disambiguate_bold_0689,
    extract_fg_mask,
    normalize_glyph,
    segment_glyph_boxes,
)


def extract_frame_bgr(video: Path, t_sec: float) -> np.ndarray | None:
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, t_sec):.2f}", "-i", str(video),
        "-frames:v", "1", "-vf", f"scale={BASE_W}:{BASE_H}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    expected = BASE_W * BASE_H * 3
    if res.returncode != 0 or len(res.stdout) < expected:
        return None
    return np.frombuffer(res.stdout[:expected], dtype=np.uint8).reshape((BASE_H, BASE_W, 3)).copy()


def crop_box(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return frame[y0:y1, x0:x1]


def _ncc_gray(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32).ravel()
    bf = b.astype(np.float32).ravel()
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < 1e-6:
        return 0.0
    return float((af * bf).sum() / denom)


def build_top_gold_anchors(frames: list[np.ndarray], out_dir: Path) -> dict[str, np.ndarray]:
    """Compute clean median grayscale anchor templates for blue_coin, red_coin, and center_logo."""
    anchors: dict[str, np.ndarray] = {}
    if not frames:
        return anchors
    for name, box in TOP_GOLD_ANCHOR_ROIS.items():
        patches = [cv2.cvtColor(crop_box(fr, box), cv2.COLOR_BGR2GRAY) for fr in frames]
        init_med = np.median(np.stack(patches, axis=0), axis=0).astype(np.uint8)
        clean = [p for p in patches if _ncc_gray(p, init_med) >= 0.85]
        if len(clean) >= 3:
            refined = np.median(np.stack(clean, axis=0), axis=0).astype(np.uint8)
        else:
            refined = init_med
        anchors[name] = refined
        print(f"  [anchor:{name}] kept {len(clean)}/{len(patches)} clean frames", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_dir / "top_gold_anchors.npz"), **anchors)
    print(f"  Saved top gold anchors -> {out_dir / 'top_gold_anchors.npz'}", flush=True)
    return anchors


def build_top_tower_anchors(frames: list[np.ndarray], out_dir: Path) -> dict[str, np.ndarray]:
    """Compute clean median grayscale anchor templates for blue_tower_icon and red_tower_icon."""
    anchors: dict[str, np.ndarray] = {}
    if not frames:
        return anchors
    for name, box in TOP_TOWER_ANCHOR_ROIS.items():
        patches = [cv2.cvtColor(crop_box(fr, box), cv2.COLOR_BGR2GRAY) for fr in frames]
        init_med = np.median(np.stack(patches, axis=0), axis=0).astype(np.uint8)
        clean = [p for p in patches if _ncc_gray(p, init_med) >= 0.85]
        refined = np.median(np.stack(clean, axis=0), axis=0).astype(np.uint8) if len(clean) >= 3 else init_med
        anchors[name] = refined
        print(f"  [anchor:{name}] kept {len(clean)}/{len(patches)} clean frames", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_dir / "top_tower_anchors.npz"), **anchors)
    print(f"  Saved top tower anchors -> {out_dir / 'top_tower_anchors.npz'}", flush=True)
    return anchors


def build_top_baron_anchors(video: Path, seg_data: dict[str, Any], out_dir: Path) -> dict[str, np.ndarray]:
    """Build clean median 26x26 Baron head template from both Blue and Red Baron frames across all games."""
    from concurrent.futures import ThreadPoolExecutor

    game_ranges = map_segments_to_trimmed_timeline(seg_data)
    tasks: list[tuple[int, float]] = []
    for g_info in game_ranges:
        gnum = int(g_info["game"])
        s0 = float(g_info["in_game_start_sec"])
        s1 = float(g_info["game_end_sec"])
        t = s0 + 1140.0
        while t < s1 - 2.0:
            tasks.append((gnum, t))
            t += 45.0

    def _probe_one(item: tuple[int, float]) -> tuple[int, float, str, np.ndarray] | None:
        gnum, t_sec = item
        fr = extract_frame_bgr(video, t_sec)
        if fr is None:
            return None
        tc_gray = cv2.cvtColor(fr[12:66, 540:1380], cv2.COLOR_BGR2GRAY)
        if float((tc_gray < 42).mean()) < 0.50:
            return None
        for side in ("blue", "red"):
            ix0, iy0, ix1, iy1 = BARON_ICON_TEMPLATE_ROIS[side]
            bx0, by0, bx1, by1 = BARON_PROG_BAR_ROIS[side]
            patch = fr[iy0:iy1, ix0:ix1]
            phsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            purp = float(((phsv[:, :, 0] >= 122) & (phsv[:, :, 0] <= 154) & (phsv[:, :, 1] > 55) & (phsv[:, :, 2] > 45)).mean())
            if purp < 0.85:
                continue
            bhsv = cv2.cvtColor(fr[by0:by1, bx0:bx1], cv2.COLOR_BGR2HSV)
            bar_p = float(((bhsv[:, :, 0] >= 122) & (bhsv[:, :, 0] <= 154) & (bhsv[:, :, 1] > 65) & (bhsv[:, :, 2] > 120)).mean())
            if bar_p < 0.15:
                continue
            return (gnum, t_sec, side, patch.copy())
        return None

    print(f"Probing {len(tasks)} frames across {len(game_ranges)} game(s) for Baron Powerplay icon...", flush=True)
    hits: list[tuple[int, float, str, np.ndarray]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_probe_one, tasks):
            if res is not None:
                hits.append(res)

    if not hits:
        print("  WARNING: No Baron Powerplay frames found during calibration!", flush=True)
        return {}

    grays = [cv2.cvtColor(h[3], cv2.COLOR_BGR2GRAY) for h in hits]
    init_med = np.median(np.stack(grays, axis=0), axis=0).astype(np.uint8)
    clean_hits: list[tuple[int, float, str, np.ndarray, float]] = []
    for (gnum, t_sec, side, bgr), g_patch in zip(hits, grays):
        sc = _ncc_gray(g_patch, init_med)
        if sc >= 0.90:
            clean_hits.append((gnum, t_sec, side, bgr, sc))

    if len(clean_hits) < 3:
        chosen_bgr = [h[3] for h in hits]
        chosen_gray = grays
        ncc_vals = [_ncc_gray(g_patch, init_med) for g_patch in grays]
        n_blue = sum(1 for h in hits if h[2] == "blue")
        n_red = sum(1 for h in hits if h[2] == "red")
    else:
        chosen_bgr = [h[3] for h in clean_hits]
        chosen_gray = [cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) for b in chosen_bgr]
        ncc_vals = [h[4] for h in clean_hits]
        n_blue = sum(1 for h in clean_hits if h[2] == "blue")
        n_red = sum(1 for h in clean_hits if h[2] == "red")

    refined_gray = np.median(np.stack(chosen_gray, axis=0), axis=0).astype(np.uint8)
    refined_bgr = np.median(np.stack(chosen_bgr, axis=0), axis=0).astype(np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "top_baron_anchors.npz"
    np.savez_compressed(str(out_path), baron_icon_gray=refined_gray, baron_icon_bgr=refined_bgr)
    min_ncc = min(_ncc_gray(g_patch, refined_gray) for g_patch in chosen_gray)
    med_ncc = float(np.median([_ncc_gray(g_patch, refined_gray) for g_patch in chosen_gray]))
    print(
        f"  [anchor:baron_icon] kept {len(chosen_bgr)}/{len(hits)} clean frames "
        f"(blue={n_blue}, red={n_red}) | refined NCC min={min_ncc:.4f} median={med_ncc:.4f} -> {out_path}",
        flush=True,
    )
    return {"baron_icon_gray": refined_gray, "baron_icon_bgr": refined_bgr}


def build_top_objective_anchors(video: Path, seg_data: dict[str, Any], out_dir: Path) -> dict[str, np.ndarray]:
    """Build clean median templates for top-left objectives (grubs/herald/baron + drakes + elder) and Elder buff cards."""
    from concurrent.futures import ThreadPoolExecutor

    # Curated verified timestamps across Games 1-4 (wide or compact slot explicitly tagged!)
    top_specs: dict[str, list[float]] = {
        "top_voidgrubs": [600.0, 900.0, 3500.0, 7250.0, 10050.0],
        "top_herald": [1300.0, 1400.0, 3950.0, 7700.0, 10500.0],
        "top_baron": [1700.0, 1920.0, 2400.0, 4350.0, 5800.0, 8100.0, 8800.0, 10950.0, 11800.0],
    }
    drag_specs: dict[str, list[tuple[float, str]]] = {
        "drag_ocean": [(600.0, "wide"), (10500.0, "wide")],
        "drag_chemtech": [(950.0, "wide"), (3500.0, "wide"), (8100.0, "wide"), (8800.0, "wide"), (10950.0, "compact"), (11400.0, "compact"), (11800.0, "wide")],
        "drag_hextech": [(1300.0, "wide"), (1700.0, "wide"), (7700.0, "wide")],
        "drag_cloud": [(4350.0, "wide"), (4800.0, "compact"), (5800.0, "wide"), (7250.0, "wide"), (10050.0, "wide")],
        "drag_elder": [
            (1920.0, "wide"), (2210.0, "wide"), (2400.0, "wide"), (2610.0, "wide"),
            (2725.0, "compact"), (2770.0, "wide"), (6150.0, "wide"), (6225.0, "wide"),
            (6350.0, "compact"), (6450.0, "wide"),
        ],
    }
    elder_buff_blue_ts = [2680.0, 2682.0, 2720.0, 6300.0, 6350.0, 6400.0]
    elder_buff_red_ts = [2260.0, 2265.0, 2320.0, 2380.0, 2400.0]
    elder_stk_blue_ts = [2745.0, 2760.0, 2770.0, 2790.0, 2810.0, 2820.0]
    mountain_probe_ts = [4050.0, 4100.0, 4150.0, 4200.0, 4250.0, 4300.0]

    all_ts = sorted(
        {t for lst in top_specs.values() for t in lst}
        | {t for lst in drag_specs.values() for t, _ in lst}
        | set(elder_buff_blue_ts)
        | set(elder_buff_red_ts)
        | set(elder_stk_blue_ts)
        | set(mountain_probe_ts)
    )
    print(f"Sampling {len(all_ts)} curated frames across Games 1-4 for Top-Left Objectives & Elder Buff icons...", flush=True)

    def _grab_one(t_sec: float) -> tuple[float, np.ndarray | None]:
        return t_sec, extract_frame_bgr(video, t_sec)

    frame_map: dict[float, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for t_sec, fr in ex.map(_grab_one, all_ts):
            if fr is not None:
                frame_map[t_sec] = fr

    def _refine_patches(name: str, patches: list[np.ndarray], ncc_min: float = 0.90) -> tuple[np.ndarray, np.ndarray, int, float, float]:
        grays = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in patches]
        init_med = np.median(np.stack(grays, axis=0), axis=0).astype(np.uint8)
        clean_idx = [i for i, gp in enumerate(grays) if _ncc_gray(gp, init_med) >= ncc_min]
        if len(clean_idx) < max(2, min(3, len(patches))):
            clean_idx = list(range(len(patches)))
        c_bgr = [patches[i] for i in clean_idx]
        c_gry = [grays[i] for i in clean_idx]
        med_bgr = np.median(np.stack(c_bgr, axis=0), axis=0).astype(np.uint8)
        med_gry = np.median(np.stack(c_gry, axis=0), axis=0).astype(np.uint8)
        nccs = [_ncc_gray(gp, med_gry) for gp in c_gry]
        print(
            f"  [obj:{name:18s}] kept {len(clean_idx)}/{len(patches)} | NCC min={min(nccs):.4f} med={float(np.median(nccs)):.4f}",
            flush=True,
        )
        return med_gry, med_bgr, len(clean_idx), min(nccs), float(np.median(nccs))

    out_arrays: dict[str, np.ndarray] = {}
    sheet_items: list[tuple[str, np.ndarray, float]] = []

    # 1) Top Pit slot0 icons (36x40)
    for name, ts_list in top_specs.items():
        patches = []
        for t in ts_list:
            fr = frame_map.get(t)
            if fr is None:
                continue
            tc_g = cv2.cvtColor(fr[12:66, 540:1380], cv2.COLOR_BGR2GRAY)
            if float((tc_g < 42).mean()) < 0.50:
                continue
            patches.append(crop_box(fr, TOP_OBJ_SLOT0_ICON))
        if patches:
            mg, mb, _, mn, _ = _refine_patches(name, patches)
            out_arrays[f"{name}_gray"] = mg
            out_arrays[f"{name}_bgr"] = mb
            sheet_items.append((name, mb, mn))

    # 2) Dragon Pit slot1 icons (36x40)
    for name, ts_list in drag_specs.items():
        patches = []
        for t, mode_pos in ts_list:
            fr = frame_map.get(t)
            if fr is None:
                continue
            tc_g = cv2.cvtColor(fr[12:66, 540:1380], cv2.COLOR_BGR2GRAY)
            if float((tc_g < 42).mean()) < 0.50:
                continue
            box = TOP_OBJ_SLOT1_ICON_WIDE if mode_pos == "wide" else TOP_OBJ_SLOT1_ICON_COMPACT
            patches.append(crop_box(fr, box))
        if patches:
            mg, mb, _, mn, _ = _refine_patches(name, patches)
            out_arrays[f"{name}_gray"] = mg
            out_arrays[f"{name}_bgr"] = mb
            sheet_items.append((name, mb, mn))

    # Optional probe for mountain dragon in G2 4050..4300
    mtn_patches = []
    for t in mountain_probe_ts:
        fr = frame_map.get(t)
        if fr is None:
            continue
        tc_g = cv2.cvtColor(fr[12:66, 540:1380], cv2.COLOR_BGR2GRAY)
        if float((tc_g < 42).mean()) < 0.50:
            continue
        for box in (TOP_OBJ_SLOT1_ICON_WIDE, TOP_OBJ_SLOT1_ICON_COMPACT):
            patch = crop_box(fr, box)
            hsv = cv2.cvtColor(patch[4:-4, 4:-4], cv2.COLOR_BGR2HSV)
            fg = (hsv[:, :, 2] > 90) & (hsv[:, :, 1] > 70)
            if float(fg.mean()) >= 0.25:
                mh = float(np.median(hsv[:, :, 0][fg]))
                if 10.0 <= mh <= 28.0:
                    mtn_patches.append(patch)
                    break
    if mtn_patches:
        mg, mb, _, mn, _ = _refine_patches("drag_mountain", mtn_patches, ncc_min=0.88)
        out_arrays["drag_mountain_gray"] = mg
        out_arrays["drag_mountain_bgr"] = mb
        sheet_items.append(("drag_mountain", mb, mn))
    else:
        print("  [obj:drag_mountain     ] not observed in G2 4050..4300 probe (skipped)", flush=True)

    # 3) Active Elder Buff normal 40x44 icon (check Blue/Red cross-NCC)
    eb_blue = []
    for t in elder_buff_blue_ts:
        fr = frame_map.get(t)
        if fr is not None:
            p = crop_box(fr, ELDER_ICON_TEMPLATE_ROIS["blue"])
            hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
            if float(((hsv[:, :, 0] >= 78) & (hsv[:, :, 0] <= 105) & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 50)).mean()) >= 0.65:
                eb_blue.append(p)
    eb_red = []
    for t in elder_buff_red_ts:
        fr = frame_map.get(t)
        if fr is not None:
            p = crop_box(fr, ELDER_ICON_TEMPLATE_ROIS["red"])
            hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
            if float(((hsv[:, :, 0] >= 78) & (hsv[:, :, 0] <= 105) & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 50)).mean()) >= 0.65:
                eb_red.append(p)
    if eb_blue and eb_red:
        b_med_g = np.median(np.stack([cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in eb_blue], axis=0), axis=0).astype(np.uint8)
        r_med_g = np.median(np.stack([cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in eb_red], axis=0), axis=0).astype(np.uint8)
        cross_ncc = _ncc_gray(b_med_g, r_med_g)
        print(f"  [obj:elder_buff_cross] Blue({len(eb_blue)}) vs Red({len(eb_red)}) median NCC = {cross_ncc:.4f}", flush=True)
    eb_all = eb_blue + eb_red
    if eb_all:
        mg, mb, _, mn, _ = _refine_patches("elder_buff_icon", eb_all)
        out_arrays["elder_buff_icon_gray"] = mg
        out_arrays["elder_buff_icon_bgr"] = mb
        sheet_items.append(("elder_buff_icon", mb, mn))

    # 4) Stacked compact Elder 29x29 icon
    es_patches = []
    for t in elder_stk_blue_ts:
        fr = frame_map.get(t)
        if fr is not None:
            p = crop_box(fr, ELDER_STACKED_ICON_ROIS["blue"])
            hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
            if float(((hsv[:, :, 0] >= 78) & (hsv[:, :, 0] <= 105) & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 50)).mean()) >= 0.65:
                es_patches.append(p)
    if es_patches:
        mg, mb, _, mn, _ = _refine_patches("elder_stacked_icon", es_patches)
        out_arrays["elder_stacked_icon_gray"] = mg
        out_arrays["elder_stacked_icon_bgr"] = mb
        sheet_items.append(("elder_stacked_icon", mb, mn))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "top_obj_anchors.npz"
    np.savez_compressed(str(out_path), **out_arrays)
    print(f"  Saved top objective & Elder anchors -> {out_path} ({len(out_arrays) // 2} templates)", flush=True)

    # Render calibration sheet
    if sheet_items:
        tile_w, tile_h = 150, 140
        tiles = []
        for nm, bgr, min_ncc in sheet_items:
            tile = np.full((tile_h, tile_w, 3), (20, 24, 34), dtype=np.uint8)
            h, w = bgr.shape[:2]
            sc = min(90 / max(w, 1), 84 / max(h, 1))
            vis = cv2.resize(bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_NEAREST)
            ox = (tile_w - vis.shape[1]) // 2
            oy = 26 + (86 - vis.shape[0]) // 2
            tile[oy:oy + vis.shape[0], ox:ox + vis.shape[1]] = vis
            cv2.putText(tile, nm, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 225, 110), 1, cv2.LINE_AA)
            col = (100, 240, 130) if min_ncc >= 0.92 else (80, 180, 255)
            cv2.putText(tile, f"minNCC={min_ncc:.4f}", (6, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.37, col, 1, cv2.LINE_AA)
            tiles.append(tile)
        cols = 5
        rows_s = []
        for i in range(0, len(tiles), cols):
            r = tiles[i:i + cols]
            while len(r) < cols:
                r.append(np.full((tile_h, tile_w, 3), (20, 24, 34), dtype=np.uint8))
            rows_s.append(np.hstack(r))
        sheet = np.vstack(rows_s)
        hdr = np.full((30, sheet.shape[1], 3), (15, 18, 26), dtype=np.uint8)
        cv2.putText(
            hdr, f"TOP-LEFT OBJECTIVE & ELDER BUFF ANCHORS ({len(sheet_items)} templates)",
            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 255), 1, cv2.LINE_AA,
        )
        sheet_path = out_dir / "objectives_calibration_sheet.png"
        cv2.imwrite(str(sheet_path), np.vstack([hdr, sheet]))
        print(f"  Saved objectives calibration sheet -> {sheet_path}", flush=True)
    return out_arrays


def extract_focus_stat_icon_strip(frame: np.ndarray) -> np.ndarray:
    """Concatenate left (15x55) and right (16x55) static stat-icon columns into a 31x55 BGR strip."""
    l_box, r_box = BOT_LEFT_STAT_ICON_ANCHORS
    return np.hstack([crop_box(frame, l_box), crop_box(frame, r_box)])


def _ocr_focus_crops(
    ocr_items: list[tuple[str, np.ndarray]],
    chunk_size: int = 36,
) -> dict[str, str]:
    """Run batched Windows OCR on prepared focus crops."""
    out: dict[str, str] = {}
    for i in range(0, len(ocr_items), chunk_size):
        res = run_windows_ocr_batch(ocr_items[i:i + chunk_size])
        out.update(res)
    return out


def _collect_focus_glyph_bank(
    frames: list[np.ndarray],
    bank_name: str,
    crop_specs: list[tuple[str, tuple[int, int, int, int], str, int, str, bool]],
    min_h: int = 8,
    max_aspect_split: float = 1.08,
    ocr_pad: int = 8,
    ocr_extra_scale: float = 2.0,
) -> dict[str, list[tuple[np.ndarray, float, float]]]:
    """Collect 2x-upscaled bottom-left glyph samples via batched Windows OCR.

    Each crop_spec is (tag, box, fg_mode, thresh, valid_regex, use_min_ch).
    """
    ocr_items: list[tuple[str, np.ndarray]] = []
    pending: dict[str, tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]], str, str]] = {}

    for fi, fr in enumerate(frames):
        for tag, box, fg_mode, thresh, regex, use_min_ch in crop_specs:
            raw_crop = crop_box(fr, box)
            if raw_crop.size == 0:
                continue
            up = cv2.resize(raw_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            if use_min_ch:
                min_ch = up.min(axis=2)
                gray = min_ch
                mask = (min_ch >= thresh).astype(np.uint8) * 255
            else:
                gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
                mask = extract_fg_mask(up, mode=fg_mode, thresh=thresh)
            boxes = segment_glyph_boxes(mask, min_h=min_h, max_aspect_split=max_aspect_split)
            if not boxes:
                continue
            # Clean white-on-black padded crop for Windows OCR
            clean = np.where(cv2.dilate(mask, np.ones((2, 2), np.uint8)) > 0, gray, 0)
            ocr_up = cv2.resize(clean, None, fx=ocr_extra_scale, fy=ocr_extra_scale, interpolation=cv2.INTER_CUBIC)
            ocr_up = cv2.copyMakeBorder(ocr_up, ocr_pad, ocr_pad, ocr_pad, ocr_pad, cv2.BORDER_CONSTANT, value=0)
            key = f"{fi}_{tag}"
            ocr_items.append((key, ocr_up))
            pending[key] = (mask, gray, boxes, regex, tag)

    ocr_results = _ocr_focus_crops(ocr_items)
    collected: dict[str, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    matched = 0
    for key, (mask, gray, boxes, regex, tag) in pending.items():
        raw_txt = ocr_results.get(key, "")
        txt = re.sub(r"\s+", "", raw_txt).replace(",", ".")
        if not txt or not re.fullmatch(regex, txt):
            continue
        if bank_name == "focus_bar":
            parts = txt.split("/")
            if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
                continue
            cur_v, max_v = int(parts[0]), int(parts[1])
            if max_v < 50 or cur_v > max_v:
                continue
        if len(boxes) != len(txt):
            continue
        matched += 1
        tall_hs = [b[3] for b in boxes if b[3] >= min_h]
        ref_h = float(np.median(tall_hs)) if tall_hs else float(max(b[3] for b in boxes))
        for (x, y, w, h), ch in zip(boxes, txt):
            sub_m = mask[y:y + h, x:x + w]
            sub_g = gray[y:y + h, x:x + w]
            src = np.where(sub_m > 0, sub_g, 0)
            collected[ch].append((normalize_glyph(src), float(w) / max(float(h), 1.0), float(h) / max(ref_h, 1.0)))

    print(
        f"  [{bank_name}] {matched}/{len(pending)} exact-match crops -> chars: "
        + ", ".join(f"'{c}':{len(v)}" for c, v in sorted(collected.items())),
        flush=True,
    )
    return collected


def _collect_focus_cd_and_stack_bank(frames: list[np.ndarray]) -> dict[str, list[tuple[np.ndarray, float, float]]]:
    """Collect 2x-upscaled focus_cd glyph samples from dimmed center CD timers & overhang stack badges."""
    ocr_items: list[tuple[str, np.ndarray]] = []
    pending: dict[str, tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]], str]] = {}
    oh_y0, oh_y1 = BOT_LEFT_SPELL_STACK_OVERHANG_Y

    for fi, fr in enumerate(frames):
        for sk, (sx0, sy0, sx1, sy1) in BOT_LEFT_SPELLS.items():
            # 1) Corner stack/charge badge if overhang strip has bright white pixels
            oh = fr[oh_y0:oh_y1, sx0:sx1 + 2]
            oh_hsv = cv2.cvtColor(oh, cv2.COLOR_BGR2HSV)
            if int(((oh_hsv[:, :, 2] >= 145) & (oh_hsv[:, :, 1] <= 75)).sum()) >= 2:
                st_crop = crop_box(fr, BOT_LEFT_SPELL_STACKS[sk])
                up = cv2.resize(st_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                mask = extract_fg_mask(up, mode="white_strict", thresh=165)
                boxes = segment_glyph_boxes(mask, min_h=8, max_aspect_split=1.05)
                if boxes:
                    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
                    clean = np.where(cv2.dilate(mask, np.ones((2, 2), np.uint8)) > 0, gray, 0)
                    ocr_up = cv2.resize(clean, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                    ocr_up = cv2.copyMakeBorder(ocr_up, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=0)
                    key = f"{fi}_{sk}_st"
                    ocr_items.append((key, ocr_up))
                    pending[key] = (mask, gray, boxes, r"\d{1,4}")

            # 2) Center cooldown text on dimmed slots
            inner = fr[940:958, sx0 + 3:sx1 - 3]
            ihsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
            if float(ihsv[:, :, 2].mean()) < 118.0:
                cd_crop = crop_box(fr, BOT_LEFT_SPELL_CD_TEXT[sk])
                up = cv2.resize(cd_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                mask = extract_fg_mask(up, mode="white_strict", thresh=175)
                boxes = segment_glyph_boxes(mask, min_h=9, max_aspect_split=1.05)
                if boxes:
                    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
                    clean = np.where(cv2.dilate(mask, np.ones((2, 2), np.uint8)) > 0, gray, 0)
                    ocr_up = cv2.resize(clean, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                    ocr_up = cv2.copyMakeBorder(ocr_up, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=0)
                    key = f"{fi}_{sk}_cd"
                    ocr_items.append((key, ocr_up))
                    pending[key] = (mask, gray, boxes, r"\d{1,3}(?:\.\d)?")

    ocr_results = _ocr_focus_crops(ocr_items)
    collected: dict[str, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    matched = 0
    for key, (mask, gray, boxes, regex) in pending.items():
        raw_txt = ocr_results.get(key, "")
        txt = re.sub(r"\s+", "", raw_txt).replace(",", ".")
        if not txt or not re.fullmatch(regex, txt):
            continue
        if len(boxes) != len(txt):
            continue
        matched += 1
        tall_hs = [b[3] for b in boxes if b[3] >= 8]
        ref_h = float(np.median(tall_hs)) if tall_hs else float(max(b[3] for b in boxes))
        for (x, y, w, h), ch in zip(boxes, txt):
            sub_m = mask[y:y + h, x:x + w]
            sub_g = gray[y:y + h, x:x + w]
            src = np.where(sub_m > 0, sub_g, 0)
            collected[ch].append((normalize_glyph(src), float(w) / max(float(h), 1.0), float(h) / max(ref_h, 1.0)))

    print(
        f"  [focus_cd] {matched}/{len(pending)} exact-match crops -> chars: "
        + ", ".join(f"'{c}':{len(v)}" for c, v in sorted(collected.items())),
        flush=True,
    )
    return collected


def build_focus_anchors_and_banks(
    video: Path,
    seg_data: dict[str, Any],
    out_dir: Path,
    anchors_only: bool = False,
) -> dict[str, np.ndarray]:
    """Build focus_anchors.npz and merge 5 dedicated 2x focus_* glyph banks into glyphs.npz/meta."""
    from concurrent.futures import ThreadPoolExecutor

    game_ranges = map_segments_to_trimmed_timeline(seg_data)
    # Seed curated timestamps covering Lv1, Lv18, Lv20, Mana, Energy, CDs, stacks/charges, dead champ
    ts_set: set[float] = {
        610.0, 680.0, 800.0, 920.0, 1050.0, 1180.0, 1300.0, 1450.0,
        1800.0, 2050.0, 2200.0, 2350.0, 2500.0, 2650.0, 2760.0,
        3600.0, 4000.0, 4500.0, 5000.0, 5800.0, 6200.0,
        7400.0, 7900.0, 8400.0, 9000.0,
        10200.0, 10800.0, 11400.0, 11800.0,
    }
    for g_info in game_ranges:
        s0 = float(g_info["in_game_start_sec"]) + 45.0
        s1 = float(g_info["game_end_sec"]) - 20.0
        if s1 <= s0:
            continue
        n_g = 32 if int(g_info["game"]) == 1 else 24
        for t in np.linspace(s0, s1, n_g):
            ts_set.add(round(float(t), 1))

    ts_list = sorted(ts_set)
    print(f"Sampling {len(ts_list)} frames across {len(game_ranges)} game(s) for Bottom-Left Focus calibration...", flush=True)

    def _grab(t_sec: float) -> tuple[float, np.ndarray | None]:
        fr = extract_frame_bgr(video, t_sec)
        if fr is None:
            return t_sec, None
        if classify_hud_mode(fr) not in (HUD_MODE_STANDARD, "teamfight"):
            return t_sec, None
        return t_sec, fr

    raw_frames: list[tuple[float, np.ndarray]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for t_sec, fr in ex.map(_grab, ts_list):
            if fr is not None:
                raw_frames.append((t_sec, fr))
    print(f"  Collected {len(raw_frames)} live HUD frames.", flush=True)

    # Seed anchor cluster from dark-bg static stat-icon strips matching the dense majority cluster
    strips_bgr = [extract_focus_stat_icon_strip(fr) for _, fr in raw_frames]
    strips_gray = [cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in strips_bgr]
    # Pre-filter: real stat-icon strips have dark background (<40) on >45% of pixels and modest bright icon share
    cand_idxs = [
        i for i, sg in enumerate(strips_gray)
        if float((sg < 45).mean()) > 0.45 and 0.08 < float((sg > 70).mean()) < 0.55
    ]
    if not cand_idxs:
        cand_idxs = list(range(len(strips_gray)))

    # Pick medoid of candidate cluster via fast pairwise NCC sampling
    sample_idxs = cand_idxs[::max(1, len(cand_idxs) // 40)]
    best_medoid = sample_idxs[0]
    best_inliers = -1
    for i in sample_idxs:
        inliers = sum(1 for j in sample_idxs if _ncc_gray(strips_gray[i], strips_gray[j]) >= 0.85)
        if inliers > best_inliers:
            best_inliers = inliers
            best_medoid = i

    seed_gray = strips_gray[best_medoid]
    init_inliers = [i for i in range(len(strips_gray)) if _ncc_gray(strips_gray[i], seed_gray) >= 0.85]
    init_med_gray = np.median(np.stack([strips_gray[i] for i in init_inliers], axis=0), axis=0).astype(np.uint8)
    clean_idxs = [i for i in init_inliers if _ncc_gray(strips_gray[i], init_med_gray) >= 0.90]
    if len(clean_idxs) < 5:
        clean_idxs = init_inliers

    refined_bgr = np.median(np.stack([strips_bgr[i] for i in clean_idxs], axis=0), axis=0).astype(np.uint8)
    refined_gray = np.median(np.stack([strips_gray[i] for i in clean_idxs], axis=0), axis=0).astype(np.uint8)
    nccs = [_ncc_gray(strips_gray[i], refined_gray) for i in clean_idxs]

    out_dir.mkdir(parents=True, exist_ok=True)
    anc_path = out_dir / "focus_anchors.npz"
    np.savez_compressed(str(anc_path), stat_icons_bgr=refined_bgr, stat_icons_gray=refined_gray)
    print(
        f"  [anchor:focus_stat_icons] kept {len(clean_idxs)}/{len(raw_frames)} clean frames | "
        f"refined NCC min={min(nccs):.4f} median={float(np.median(nccs)):.4f} -> {anc_path}",
        flush=True,
    )

    if anchors_only:
        return {"stat_icons_bgr": refined_bgr, "stat_icons_gray": refined_gray}

    vis_frames = [raw_frames[i][1] for i in range(len(raw_frames)) if _ncc_gray(strips_gray[i], refined_gray) >= 0.88]
    print(f"  Using {len(vis_frames)} verified focus-visible frames for glyph calibration.", flush=True)

    # 1) focus_stat: 6 stats (AD, AP, Armor, MR, AS, MS)
    stat_specs = [
        ("ad", BOT_LEFT_ROIS["ad"], "white", 130, r"\d{1,4}", False),
        ("ap", BOT_LEFT_ROIS["ap"], "white", 130, r"\d{1,4}", False),
        ("ar", BOT_LEFT_ROIS["armor"], "white", 130, r"\d{1,4}", False),
        ("mr", BOT_LEFT_ROIS["mr"], "white", 130, r"\d{1,4}", False),
        ("as", BOT_LEFT_ROIS["attack_speed"], "white", 130, r"\d\.\d{2}", False),
        ("ms", BOT_LEFT_ROIS["move_speed"], "white", 130, r"\d{2,4}", False),
    ]
    focus_stat_bank = _collect_focus_glyph_bank(
        vis_frames, "focus_stat", stat_specs, min_h=8, max_aspect_split=1.08, ocr_extra_scale=2.0
    )

    # 2) focus_bar: HP & Mana/Energy bars via min-channel isolation
    bar_specs = [
        ("hp", BOT_LEFT_ROIS["hp_bar"], "bright", 150, r"\d{1,4}/\d{2,4}", True),
        ("res", BOT_LEFT_ROIS["resource_bar"], "bright", 150, r"\d{1,4}/\d{2,4}", True),
    ]
    focus_bar_bank = _collect_focus_glyph_bank(
        vis_frames, "focus_bar", bar_specs, min_h=10, max_aspect_split=0.95, ocr_extra_scale=2.0
    )

    # 3) focus_lvl: Level badge (1..20)
    lvl_specs = [
        ("lvl", BOT_LEFT_ROIS["level"], "white_strict", 170, r"(?:[1-9]|1\d|20)", False),
    ]
    focus_lvl_bank = _collect_focus_glyph_bank(
        vis_frames, "focus_lvl", lvl_specs, min_h=10, max_aspect_split=1.05, ocr_extra_scale=2.5
    )

    # 4) focus_rank: Q/W/E/R rank digits (0..5)
    rank_specs = [
        (f"rk_{sk}", box, "white_strict", 165, r"[0-5]", False)
        for sk, box in BOT_LEFT_SPELL_RANKS.items()
    ]
    focus_rank_bank = _collect_focus_glyph_bank(
        vis_frames, "focus_rank", rank_specs, min_h=10, max_aspect_split=1.10, ocr_extra_scale=2.5
    )

    # 5) focus_cd: Center CD timers & corner stack/charge badges
    focus_cd_bank = _collect_focus_cd_and_stack_bank(vis_frames)

    new_banks = {
        "focus_stat": focus_stat_bank,
        "focus_bar": focus_bar_bank,
        "focus_lvl": focus_lvl_bank,
        "focus_rank": focus_rank_bank,
        "focus_cd": focus_cd_bank,
    }
    needed_map = {
        "focus_stat": "0123456789.",
        "focus_bar": "0123456789/",
        "focus_lvl": "0123456789",
        "focus_rank": "012345",
        "focus_cd": "0123456789.",
    }
    sib_order = ["focus_stat", "focus_bar", "focus_cd", "focus_lvl", "focus_rank"]
    for bname, cmap in new_banks.items():
        for ch in needed_map[bname]:
            if ch not in cmap or len(cmap[ch]) == 0:
                for sib in sib_order:
                    if sib != bname and ch in new_banks[sib] and len(new_banks[sib][ch]) > 0:
                        cmap[ch] = list(new_banks[sib][ch])
                        print(f"  [fallback] Borrowed '{ch}' for {bname} from {sib}", flush=True)
                        break

    # Load existing glyphs.npz & glyphs_meta.json strictly preserving ALL Phases 1-4 banks!
    npz_path = out_dir / "glyphs.npz"
    meta_path = out_dir / "glyphs_meta.json"
    npz_data: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    if npz_path.exists():
        with np.load(str(npz_path)) as old_arrs:
            for k in old_arrs.files:
                npz_data[k] = old_arrs[k].copy()
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    sheet_rows: list[np.ndarray] = []
    for bname, cmap in new_banks.items():
        chars = sorted(cmap.keys())
        if not chars:
            raise RuntimeError(f"Focus calibration bank {bname} ended up empty!")
        missing = [c for c in needed_map[bname] if c not in chars]
        if missing:
            print(f"  WARNING: bank {bname} still missing chars: {missing}", flush=True)
        tmpls, aspects, rel_hs = [], [], []
        for ch in chars:
            samples = cmap[ch]
            mean_g = np.mean([s[0] for s in samples], axis=0).astype(np.float32)
            mx = float(mean_g.max())
            if mx > 1.0:
                mean_g = mean_g * (255.0 / mx)
            tmpls.append(mean_g)
            aspects.append(round(float(np.median([s[1] for s in samples])), 3))
            rel_hs.append(round(float(np.median([s[2] for s in samples])), 3))
        npz_data[bname] = np.stack(tmpls, axis=0).astype(np.uint8)
        meta[bname] = {"chars": chars, "aspects": aspects, "rel_hs": rel_hs}

        cell_w, cell_h = 44, 62
        row = np.full((cell_h + 26, max(640, cell_w * len(chars) + 20), 3), 24, dtype=np.uint8)
        cv2.putText(row, f"BANK: {bname} ({len(chars)} glyphs)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 100), 1, cv2.LINE_AA)
        for idx, (ch, tmpl) in enumerate(zip(chars, tmpls)):
            x = 10 + idx * cell_w
            vis = cv2.resize(tmpl.astype(np.uint8), (32, 46), interpolation=cv2.INTER_NEAREST)
            row[24:70, x:x + 32] = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
            cv2.putText(row, f"{ch}({len(cmap[ch])})", (x, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 230, 255), 1, cv2.LINE_AA)
        sheet_rows.append(row)

    np.savez_compressed(str(npz_path), **npz_data)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if sheet_rows:
        max_w = max(r.shape[1] for r in sheet_rows)
        padded = [
            cv2.copyMakeBorder(r, 0, 4, 0, max_w - r.shape[1], cv2.BORDER_CONSTANT, value=(24, 24, 24))
            for r in sheet_rows
        ]
        cv2.imwrite(str(out_dir / "focus_calibration_sheet.png"), np.vstack(padded))
        print(f"  Saved focus calibration sheet -> {out_dir / 'focus_calibration_sheet.png'}", flush=True)

    print(f"  Merged banks saved -> {npz_path} (total banks: {list(meta.keys())})", flush=True)
    return {"stat_icons_bgr": refined_bgr, "stat_icons_gray": refined_gray}


def filter_unoccluded_gold_frames(frames: list[np.ndarray], anchors: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Keep only frames where both blue_coin and red_coin match the clean anchor templates."""
    if "blue_coin" not in anchors or "red_coin" not in anchors:
        return frames
    b_ref = anchors["blue_coin"]
    r_ref = anchors["red_coin"]
    kept: list[np.ndarray] = []
    for fr in frames:
        bc = cv2.cvtColor(crop_box(fr, TOP_GOLD_ANCHOR_ROIS["blue_coin"]), cv2.COLOR_BGR2GRAY)
        rc = cv2.cvtColor(crop_box(fr, TOP_GOLD_ANCHOR_ROIS["red_coin"]), cv2.COLOR_BGR2GRAY)
        if min(_ncc_gray(bc, b_ref), _ncc_gray(rc, r_ref)) >= 0.72:
            kept.append(fr)
    print(f"  Unoccluded top gold frames: {len(kept)}/{len(frames)}", flush=True)
    return kept


def collect_bank_samples(
    frames: list[np.ndarray],
    bank_name: str,
    crop_specs: list[tuple[str, tuple[int, int, int, int], str, int, str]],
    min_h: int = 5,
    max_aspect_split: float = 1.15,
    upscale_before_mask: float = 1.0,
) -> dict[str, list[tuple[np.ndarray, float, float]]]:
    """Extract & auto-label glyph bitmaps via batched Windows OCR on clean frames.

    crop_specs: list of (tag, box, fg_mode, thresh, valid_regex)
    Returns: dict[char -> list of (norm_glyph_26x18, aspect_ratio, rel_height)]
    """
    ocr_items: list[tuple[str, np.ndarray]] = []
    # Store segmented glyph boxes alongside each OCR key
    pending: dict[str, tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]], str, str]] = {}

    for fi, fr in enumerate(frames):
        for tag, box, fg_mode, thresh, regex in crop_specs:
            crop = crop_box(fr, box)
            if upscale_before_mask > 1.0:
                crop = cv2.resize(crop, None, fx=upscale_before_mask, fy=upscale_before_mask, interpolation=cv2.INTER_CUBIC)
            mask = extract_fg_mask(crop, mode=fg_mode, thresh=thresh)
            boxes = segment_glyph_boxes(mask, min_h=min_h, max_aspect_split=max_aspect_split)
            if not boxes:
                continue
            key = f"{fi}_{tag}"
            # Prepare upscaled white-on-black grayscale image for Windows OCR
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            # Clean background using mask dilated slightly for crisp anti-aliased strokes
            clean = np.where(cv2.dilate(mask, np.ones((2, 2), np.uint8)) > 0, gray, 0)
            ocr_scale = 3.0 / upscale_before_mask if upscale_before_mask > 1.0 else 3.0
            ocr_scale = max(2.0, ocr_scale)
            up = cv2.resize(clean, None, fx=ocr_scale, fy=ocr_scale, interpolation=cv2.INTER_CUBIC)
            ocr_items.append((key, up))
            pending[key] = (mask, gray, boxes, regex, tag)

    # Run Windows OCR in chunks of 36 lines to stay fast & reliable
    ocr_results: dict[str, str] = {}
    CHUNK = 36
    for i in range(0, len(ocr_items), CHUNK):
        res = run_windows_ocr_batch(ocr_items[i:i + CHUNK])
        ocr_results.update(res)

    collected: dict[str, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    matched_crops = 0
    for key, (mask, gray, boxes, regex, tag) in pending.items():
        raw_txt = ocr_results.get(key, "")
        txt = re.sub(r"\s+", "", raw_txt).upper().replace(",", ".")
        is_gold_crop = (bank_name == "gold_top") or (tag in ("bgold", "rgold"))
        if is_gold_crop and txt.endswith("K"):
            body = (
                txt[:-1]
                .replace("B", "8")
                .replace("O", "0")
                .replace("Q", "0")
                .replace("D", "0")
                .replace("I", "1")
                .replace("L", "1")
                .replace("S", "5")
            )
            txt = body + "K"
        if not txt or not re.fullmatch(regex, txt):
            continue
        # Only accept crops where exact segmented box count == exact OCR char count!
        if len(boxes) != len(txt):
            continue
        matched_crops += 1
        tall_hs = [b[3] for b in boxes if b[3] >= min_h]
        ref_h = float(np.median(tall_hs)) if tall_hs else float(max(b[3] for b in boxes))
        for (x, y, w, h), ch in zip(boxes, txt):
            if is_gold_crop and ch in ("0", "6", "8", "9") and h >= 14:
                ch = disambiguate_bold_0689(gray[y:y + h, x:x + w])
            sub_m = mask[y:y + h, x:x + w]
            sub_g = gray[y:y + h, x:x + w]
            src = np.where(sub_m > 0, sub_g, 0)
            g_norm = normalize_glyph(src)
            aspect = float(w) / max(float(h), 1.0)
            rel_h = float(h) / max(ref_h, 1.0)
            collected[ch].append((g_norm, aspect, rel_h))

    print(
        f"  [{bank_name}] {matched_crops}/{len(pending)} exact-match crops -> chars: "
        + ", ".join(f"'{c}':{len(v)}" for c, v in sorted(collected.items())),
        flush=True,
    )
    return collected


def collect_gold_pill_samples(frames: list[np.ndarray]) -> dict[str, list[tuple[np.ndarray, float, float]]]:
    """Collect 2x-upscaled glyph samples strictly from active blue/red gold-diff pills."""
    ocr_items: list[tuple[str, np.ndarray]] = []
    pending: dict[str, tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]] = {}

    for fi, fr in enumerate(frames):
        for side, box_key in (("blue", "blue_gold_diff"), ("red", "red_gold_diff")):
            crop = crop_box(fr, TOP_ROIS[box_key])
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            if side == "blue":
                on = float(((hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 110)).mean()) > 0.22
            else:
                on = float((((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168)) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 110)).mean()) > 0.22
            if not on:
                continue
            up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            mask = extract_fg_mask(up, mode="white_pill", thresh=145)
            boxes = segment_glyph_boxes(mask, min_h=10, max_aspect_split=1.05)
            if not boxes:
                continue
            gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
            clean = np.where(cv2.dilate(mask, np.ones((2, 2), np.uint8)) > 0, gray, 0)
            ocr_up = cv2.resize(clean, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            key = f"{fi}_{side}_pill"
            ocr_items.append((key, ocr_up))
            pending[key] = (mask, gray, boxes)

    ocr_results: dict[str, str] = {}
    CHUNK = 36
    for i in range(0, len(ocr_items), CHUNK):
        ocr_results.update(run_windows_ocr_batch(ocr_items[i:i + CHUNK]))

    collected: dict[str, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    matched = 0
    for key, (mask, gray, boxes) in pending.items():
        raw_txt = ocr_results.get(key, "")
        txt = re.sub(r"\s+", "", raw_txt).upper().replace(",", ".")
        if not txt or not re.fullmatch(r"\+\d{1,2}\.\dK", txt):
            continue
        if len(boxes) != len(txt):
            continue
        matched += 1
        tall_hs = [b[3] for b in boxes if b[3] >= 10]
        ref_h = float(np.median(tall_hs)) if tall_hs else float(max(b[3] for b in boxes))
        for (x, y, w, h), ch in zip(boxes, txt):
            sub_m = mask[y:y + h, x:x + w]
            sub_g = gray[y:y + h, x:x + w]
            src = np.where(sub_m > 0, sub_g, 0)
            collected[ch].append((normalize_glyph(src), float(w) / max(float(h), 1.0), float(h) / max(ref_h, 1.0)))

    print(
        f"  [gold_pill] {matched}/{len(pending)} exact-match crops -> chars: "
        + ", ".join(f"'{c}':{len(v)}" for c, v in sorted(collected.items())),
        flush=True,
    )
    return collected


def build_plate_micro_bank(frames: list[np.ndarray]) -> dict[str, list[tuple[np.ndarray, float, float]]]:
    """Extract tiny turret plate digits ('5' and '4' from early game minimap shields!)."""
    # Early game (<14:00) turrets start at 5 plates. We sample turret centers across frames and collect
    # crisp '5', '4', '3', '2', '1' digit bitmaps (using Windows OCR + known early-game 5-plate prior).
    collected: dict[str, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    ocr_items: list[tuple[str, np.ndarray]] = []
    pending: dict[str, tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]] = {}

    x0, y0, x1, y1 = MINIMAP_STD_RECT
    mw, mh = x1 - x0, y1 - y0
    plate_towers = [tid for tid, (_, _, tier, _, _) in TOWER_COORDS.items() if tier in (1, 2, 3)]

    for fi, fr in enumerate(frames[:12]):
        m_mode, rect = detect_minimap_rect(fr)
        if m_mode != "standard":
            continue
        mm = fr[y0:y1, x0:x1]
        for tid in plate_towers:
            _, _, _, nx, ny = TOWER_COORDS[tid]
            cx, cy = int(round(nx * mw)), int(round(ny * mh))
            patch = mm[max(0, cy - 8):min(mh, cy + 8), max(0, cx - 8):min(mw, cx + 8)]
            mask = extract_fg_mask(patch, mode="plate")
            boxes = segment_glyph_boxes(mask, min_h=4, min_w=2)
            # Keep single centered digit inside the shield
            cand = [b for b in boxes if 4 <= b[3] <= 10 and 2 <= b[2] <= 8]
            if len(cand) != 1:
                continue
            bx, by, bw, bh = cand[0]
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            # In first 3 minutes (first 2 sampled frames), all outer/inner/inhib turrets have 5 plates!
            if fi < 2:
                src = np.where(mask[by:by + bh, bx:bx + bw] > 0, gray[by:by + bh, bx:bx + bw], 0)
                collected["5"].append((normalize_glyph(src), bw / max(bh, 1.0), 1.0))
            else:
                key = f"{fi}_{tid}"
                src = np.where(mask[by:by + bh, bx:bx + bw] > 0, gray[by:by + bh, bx:bx + bw], 0)
                up = cv2.resize(src, None, fx=6.0, fy=6.0, interpolation=cv2.INTER_CUBIC)
                ocr_items.append((key, up))
                pending[key] = (mask, gray, (bx, by, bw, bh))

    # OCR remaining turret digits across frames to capture 4, 3, 2, 1!
    for i in range(0, min(len(ocr_items), 144), 36):
        res = run_windows_ocr_batch(ocr_items[i:i + 36])
        for key, raw_txt in res.items():
            ch = re.sub(r"\s+", "", raw_txt)
            if ch in ("1", "2", "3", "4", "5") and key in pending:
                mask, gray, (bx, by, bw, bh) = pending[key]
                src = np.where(mask[by:by + bh, bx:bx + bw] > 0, gray[by:by + bh, bx:bx + bw], 0)
                collected[ch].append((normalize_glyph(src), bw / max(bh, 1.0), 1.0))

    print(
        "  [plate_micro] chars: " + ", ".join(f"'{c}':{len(v)}" for c, v in sorted(collected.items())),
        flush=True,
    )
    return collected


def build_minimap_terrain_reference(frames: list[np.ndarray], out_dir: Path) -> None:
    """Median composite of standard minimap frames yields clean static Summoner's Rift terrain."""
    x0, y0, x1, y1 = MINIMAP_STD_RECT
    std_maps = []
    for fr in frames:
        m_mode, _ = detect_minimap_rect(fr)
        if m_mode == "standard":
            std_maps.append(fr[y0:y1, x0:x1])
    if len(std_maps) >= 5:
        median_map = np.median(np.stack(std_maps, axis=0), axis=0).astype(np.uint8)
        cv2.imwrite(str(out_dir / "minimap_terrain_median.png"), median_map)
        print(f"  Saved minimap terrain median from {len(std_maps)} frames.", flush=True)


def _extract_centered_ward_patch(
    mm: np.ndarray,
    cx_hint: int,
    cy_hint: int,
    side: str,
    ph: int,
    pw: int,
    teal: bool = False,
    radius: int = 8,
) -> tuple[np.ndarray, int, int] | None:
    """Refine (cx, cy) around a hint to the centroid of the dominant ward-colored blob and extract (ph, pw)."""
    h_img, w_img = mm.shape[:2]
    x0, y0 = max(0, cx_hint - radius), max(0, cy_hint - radius)
    x1, y1 = min(w_img, cx_hint + radius + 1), min(h_img, cy_hint + radius + 1)
    hsv = cv2.cvtColor(mm[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if teal:
        mask = (hh >= 65) & (hh <= 98) & (ss >= 55) & (vv >= 65)
    elif side == "blue":
        mask = (hh >= 95) & (hh <= 130) & (ss >= 65) & (vv >= 65)
    else:
        mask = ((hh <= 14) | (hh >= 164)) & (ss >= 75) & (vv >= 60)
    num, _, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8) * 255, connectivity=8)
    best_c = None
    best_score = -1.0
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 8 or area > 140:
            continue
        cx_l, cy_l = float(cents[i][0]) + x0, float(cents[i][1]) + y0
        d = float(np.hypot(cx_l - cx_hint, cy_l - cy_hint))
        sc = area - 4.0 * d
        if sc > best_score:
            best_score = sc
            best_c = (int(round(cx_l)), int(round(cy_l)))
    cx, cy = best_c if best_c is not None else (cx_hint, cy_hint)
    hx, hy = pw // 2, ph // 2
    if cx - hx < 0 or cy - hy < 0 or cx - hx + pw > w_img or cy - hy + ph > h_img:
        return None
    return mm[cy - hy:cy - hy + ph, cx - hx:cx - hx + pw].copy(), cx, cy


def _hue_shift_blue_to_red(bgr: np.ndarray) -> np.ndarray:
    """Shift a blue/cyan ward template cleanly into crimson/red for symmetric Red Farsight matching."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
    h, s = hsv[:, :, 0], hsv[:, :, 1]
    blue_m = (h >= 85) & (h <= 135) & (s >= 60)
    hsv[:, :, 0] = np.where(blue_m, 178, h)
    hsv[:, :, 0] = np.clip(hsv[:, :, 0], 0, 179)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _hue_shift_red_to_blue(bgr: np.ndarray) -> np.ndarray:
    """Shift a red ward template cleanly into royal blue when needed."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
    h, s = hsv[:, :, 0], hsv[:, :, 1]
    red_m = ((h <= 18) | (h >= 160)) & (s >= 60)
    hsv[:, :, 0] = np.where(red_m, 110, h)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def build_minimap_anchors(video: Path, seg_data: dict[str, Any], out_dir: Path) -> dict[str, np.ndarray]:
    """Build dark-fog baseline + tower/plate/inhibitor/ward minimap templates at 270x270 scale."""
    from concurrent.futures import ThreadPoolExecutor

    out_dir.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = MINIMAP_STD_RECT
    game_ranges = map_segments_to_trimmed_timeline(seg_data)

    # 1. Sample ~120 live minimap frames across Games 1-4 for dark-fog baseline & tower/inhib templates
    ts_all: list[float] = []
    for g in game_ranges:
        gs, ge = float(g["in_game_start_sec"]) + 45.0, float(g["game_end_sec"]) - 15.0
        if ge > gs:
            ts_all.extend(float(t) for t in np.linspace(gs, ge, 30))

    def _grab_mm(t_sec: float) -> tuple[float, np.ndarray] | None:
        fr = extract_frame_bgr(video, t_sec)
        if fr is None or classify_hud_mode(fr) not in ("standard", "teamfight"):
            return None
        return (t_sec, fr[y0:y1, x0:x1].copy())

    print(f"Sampling {len(ts_all)} minimap frames across Games 1-{len(game_ranges)} for dark-fog baseline...", flush=True)
    mm_samples: list[tuple[float, np.ndarray]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_grab_mm, ts_all):
            if res is not None:
                mm_samples.append(res)
    print(f"  Kept {len(mm_samples)} live minimap frames", flush=True)

    stack = np.stack([m for _, m in mm_samples], axis=0)
    fog_dark_bgr = np.percentile(stack, 12, axis=0).astype(np.uint8)
    fog_dark_v = cv2.cvtColor(fog_dark_bgr, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.uint8)
    cv2.imwrite(str(out_dir / "minimap_fog_dark.png"), fog_dark_bgr)
    print(f"  Saved minimap_fog_dark.png (mean V={float(fog_dark_v.mean()):.1f})", flush=True)

    anchors: dict[str, np.ndarray] = {"fog_dark_v": fog_dark_v}

    # 2. Tower & Nexus tower templates (15x15) from early clean frames of each game
    early_mms: list[np.ndarray] = []
    for g in game_ranges:
        gs = float(g["in_game_start_sec"])
        for dt in (70.0, 120.0, 180.0):
            r = _grab_mm(gs + dt)
            if r is not None:
                early_mms.append(r[1])

    def _median_patch_list(patches: list[np.ndarray]) -> np.ndarray | None:
        if not patches:
            return None
        arr = np.stack(patches, axis=0)
        return np.median(arr, axis=0).astype(np.uint8)

    for side in ("blue", "red"):
        lane_patches: list[np.ndarray] = []
        nex_patches: list[np.ndarray] = []
        for m in early_mms:
            hsv = cv2.cvtColor(m, cv2.COLOR_BGR2HSV)
            for tid, (tside, _lane, tier, nx, ny) in TOWER_COORDS.items():
                if tside != side:
                    continue
                cx, cy = int(round(nx * 270)), int(round(ny * 270))
                if cx - 7 < 0 or cy - 7 < 0 or cx + 8 > 270 or cy + 8 > 270:
                    continue
                sub = hsv[cy - 7:cy + 8, cx - 7:cx + 8]
                # Reject frames where a bright white camera box or saturated champ icon covers tower
                hh, ss, vv = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
                white_f = float(((ss < 30) & (vv > 225)).mean())
                if white_f > 0.08:
                    continue
                if side == "blue":
                    col_f = float(((hh >= 85) & (hh <= 125) & (ss >= 65) & (vv >= 70)).mean())
                else:
                    col_f = float((((hh <= 12) | (hh >= 165)) & (ss >= 75) & (vv >= 65)).mean())
                if col_f < 0.25 or col_f > 0.85:
                    continue
                p = m[cy - 7:cy + 8, cx - 7:cx + 8].copy()
                if tier in (1, 2, 3):
                    lane_patches.append(p)
                else:
                    nex_patches.append(p)
        tp = _median_patch_list(lane_patches)
        if tp is not None:
            anchors[f"tower_{side}_alive"] = tp
        np_t = _median_patch_list(nex_patches)
        if np_t is not None:
            anchors[f"tower_nexus_{side}"] = np_t
        print(f"  [anchor:tower_{side}] lane={len(lane_patches)} nexus={len(nex_patches)}", flush=True)

    # 3. Clean multi-prototype 7x7 digit-only plate templates + aligned 11x11 visual anchors (plate_{blue,red}_{1..5})
    # Covers BOTH compact 5px (pre-11:32) and taller 6px (post-11:32) observer rendering styles.
    # No noisy DigitReader auto-supplement and no hue-shift overrides for blue_2 / red_5!
    def _plate_team_channel(bgr: np.ndarray, side: str) -> np.ndarray:
        if side == "blue":
            return np.clip(0.6 * bgr[:, :, 0].astype(np.float32) + 0.4 * bgr[:, :, 1].astype(np.float32), 0.0, 255.0).astype(np.uint8)
        return bgr[:, :, 2].copy()

    plate_bins: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    proto_bins: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    g1_known_plates = [
        # Blue 5 (compact + tall)
        (650.0, "blue", "blue_top_t1", 5),
        (650.0, "blue", "blue_mid_t1", 5),
        (1400.0, "blue", "blue_mid_t2", 5),
        (1400.0, "blue", "blue_top_t2", 5),
        # Blue 4 (compact + tall)
        (1000.0, "blue", "blue_bot_t1", 4),
        (1210.0, "blue", "blue_mid_t1", 4),
        (1223.35, "blue", "blue_bot_t1", 4),
        (1350.0, "blue", "blue_top_t1", 4),
        (1400.0, "blue", "blue_top_t1", 4),
        # Blue 3 (tall)
        (1300.0, "blue", "blue_bot_t1", 3),
        (2400.0, "blue", "blue_mid_t2", 3),
        (2835.0, "blue", "blue_mid_t2", 3),
        # Blue 2 (real blue 2s)
        (1500.0, "blue", "blue_bot_t1", 2),
        (1550.0, "blue", "blue_bot_t1", 2),
        (1420.0, "blue", "blue_mid_t1", 2),
        (1550.0, "blue", "blue_mid_t1", 2),
        # Blue 1
        (1600.0, "blue", "blue_top_t1", 1),
        (1650.0, "blue", "blue_bot_t1", 1),
        (1900.0, "blue", "blue_mid_t1", 1),
        # Red 5 (compact + tall)
        (650.0, "red", "red_mid_t1", 5),
        (1000.0, "red", "red_mid_t1", 5),
        (1223.35, "red", "red_mid_t1", 5),
        (1300.0, "red", "red_mid_t1", 5),
        # Red 4 (compact + tall)
        (1000.0, "red", "red_top_t1", 4),
        (1150.0, "red", "red_top_t1", 4),
        (1223.35, "red", "red_top_t1", 4),
        (1300.0, "red", "red_bot_t1", 4),
        (1400.0, "red", "red_mid_t1", 4),
        # Red 3
        (1400.0, "red", "red_bot_t1", 3),
        (1500.0, "red", "red_bot_t1", 3),
        # Red 2
        (1400.0, "red", "red_top_t1", 2),
        (1800.0, "red", "red_top_t1", 2),
        (2200.0, "red", "red_top_t1", 2),
        # Red 1
        (1600.0, "red", "red_bot_t1", 1),
        (2400.0, "red", "red_top_t1", 1),
        (2420.0, "red", "red_top_t1", 1),
    ]
    for ts, side, tid, pv in g1_known_plates:
        r = _grab_mm(ts)
        if r is None:
            continue
        m = r[1]
        _, _, _, nx, ny = TOWER_COORDS[tid]
        cx, cy = int(round(nx * 270)), int(round(ny * 270))
        if cx - 6 < 0 or cy - 6 < 0 or cx + 7 > 270 or cy + 7 > 270:
            continue
        p13 = m[cy - 6:cy + 7, cx - 6:cx + 7].copy()
        p11 = m[cy - 5:cy + 6, cx - 5:cx + 6].copy()
        ch13 = _plate_team_channel(p13, side)
        # With TOWER_COORDS aligned identically to shield borders (rim=r2, trench=r3),
        # the pure digit ALWAYS occupies rows 4..10, cols 3..10 (6x7, zero rim pixels!).
        proto67 = ch13[4:10, 3:10].copy()
        proto_bins[(side, pv)].append(proto67)
        plate_bins[(side, pv)].append(p11)
    for side in ("blue", "red"):
        got = []
        for pv in range(1, 6):
            ps = plate_bins[(side, pv)]
            prs = proto_bins[(side, pv)]
            if ps:
                anchors[f"plate_{side}_{pv}"] = np.median(np.stack(ps, axis=0), axis=0).astype(np.uint8)
                got.append(f"{pv}:{len(ps)}")
            if prs:
                anchors[f"plate_protos_{side}_{pv}"] = np.stack(prs, axis=0).astype(np.uint8)
        print(f"  [anchor:plate_{side}] {', '.join(got)}", flush=True)

    # 4. Inhibitor templates (15x15): blue alive, red alive, dead clock-gauge
    for side in ("blue", "red"):
        inh_ps: list[np.ndarray] = []
        for m in early_mms:
            for iid, (iside, _lane, nx, ny) in INHIBITOR_COORDS.items():
                if iside != side:
                    continue
                cx, cy = int(round(nx * 270)), int(round(ny * 270))
                inh_ps.append(m[cy - 7:cy + 8, cx - 7:cx + 8].copy())
        if inh_ps:
            anchors[f"inhib_{side}_alive"] = np.median(np.stack(inh_ps, axis=0), axis=0).astype(np.uint8)
            print(f"  [anchor:inhib_{side}_alive] n={len(inh_ps)}", flush=True)

    dead_inhib_specs = [
        (2835.0, "red_top_inhib"),
        (2842.0, "red_top_inhib"),
        (6590.0, "blue_bot_inhib"),
        (11335.0, "red_mid_inhib"),
    ]
    dead_ps: list[np.ndarray] = []
    for ts, iid in dead_inhib_specs:
        r = _grab_mm(ts)
        if r is None:
            continue
        _, _, nx, ny = INHIBITOR_COORDS[iid]
        cx, cy = int(round(nx * 270)), int(round(ny * 270))
        dead_ps.append(r[1][cy - 7:cy + 8, cx - 7:cx + 8].copy())
    if dead_ps:
        anchors["inhib_dead"] = np.median(np.stack(dead_ps, axis=0), axis=0).astype(np.uint8)
        print(f"  [anchor:inhib_dead] n={len(dead_ps)}", flush=True)

    # 5. Ward templates from exact visually verified G1 positions (aligned via NCC to primary sample!)
    # Coordinates come straight from ward_icons_8x.png & minimap_grid_wards.png (270x270).
    ward_specs: dict[str, tuple[str, int, int, bool, list[tuple[float, int, int]]]] = {
        "ward_blue_stealth": ("blue", 13, 13, False, [(2400.0, 121, 181), (1900.0, 111, 108), (1900.0, 181, 156)]),
        "ward_blue_stealth_teal": ("blue", 13, 13, True, [(1900.0, 87, 111)]),
        "ward_red_stealth": ("red", 13, 13, False, [(2400.0, 138, 171), (1900.0, 146, 160), (1900.0, 183, 186)]),
        "ward_blue_control": ("blue", 11, 13, False, [(2400.0, 49, 174), (2835.0, 218, 90), (2835.0, 126, 56)]),
        "ward_blue_farsight": ("blue", 11, 11, False, [(2200.0, 205, 141)]),
    }
    cached_mm: dict[float, np.ndarray] = {}
    for wname, (side, ph, pw, is_teal, pts) in ward_specs.items():
        # Primary sample is extracted directly at verified center (with exact odd-dim bounds)
        ts0, cx0, cy0 = pts[0]
        if ts0 not in cached_mm:
            r0 = _grab_mm(ts0)
            if r0 is not None:
                cached_mm[ts0] = r0[1]
        m0 = cached_mm.get(ts0)
        if m0 is None:
            continue
        hx, hy = pw // 2, ph // 2
        ref = m0[cy0 - hy:cy0 - hy + ph, cx0 - hx:cx0 - hx + pw].copy()
        wpatches: list[np.ndarray] = [ref]
        # Align secondary samples to primary ref via local matchTemplate so medians stay razor-sharp!
        for ts, cx_h, cy_h in pts[1:]:
            if ts not in cached_mm:
                r = _grab_mm(ts)
                if r is not None:
                    cached_mm[ts] = r[1]
            m = cached_mm.get(ts)
            if m is None:
                continue
            rx0, ry0 = max(0, cx_h - hx - 4), max(0, cy_h - hy - 4)
            rx1, ry1 = min(270, cx_h + (pw - hx) + 4), min(270, cy_h + (ph - hy) + 4)
            if rx1 - rx0 < pw or ry1 - ry0 < ph:
                continue
            res = cv2.matchTemplate(m[ry0:ry1, rx0:rx1], ref, cv2.TM_CCOEFF_NORMED)
            _, mx, _, mloc = cv2.minMaxLoc(res)
            if float(mx) >= 0.45:
                wpatches.append(m[ry0 + mloc[1]:ry0 + mloc[1] + ph, rx0 + mloc[0]:rx0 + mloc[0] + pw].copy())
        anchors[wname] = np.median(np.stack(wpatches, axis=0), axis=0).astype(np.uint8)
        print(f"  [anchor:{wname}] aligned={len(wpatches)}/{len(pts)}", flush=True)

    # Symmetric Red Farsight & crisp Red Control templates (hue-shifted from clean Blue geometry)
    if "ward_blue_farsight" in anchors and "ward_red_farsight" not in anchors:
        anchors["ward_red_farsight"] = _hue_shift_blue_to_red(anchors["ward_blue_farsight"])
        print("  [anchor:ward_red_farsight] built via hue-shift from ward_blue_farsight", flush=True)
    if "ward_blue_control" in anchors and "ward_red_control" not in anchors:
        anchors["ward_red_control"] = _hue_shift_blue_to_red(anchors["ward_blue_control"])
        print("  [anchor:ward_red_control] built via hue-shift from ward_blue_control", flush=True)

    # Fallback symmetry for any missing plate templates
    for pv in range(1, 6):
        bk, rk = f"plate_blue_{pv}", f"plate_red_{pv}"
        if bk in anchors and rk not in anchors:
            anchors[rk] = _hue_shift_blue_to_red(anchors[bk])
        elif rk in anchors and bk not in anchors:
            anchors[bk] = _hue_shift_red_to_blue(anchors[rk])

    npz_path = out_dir / "minimap_anchors.npz"
    np.savez_compressed(str(npz_path), **anchors)
    print(f"  Saved {len(anchors)} minimap anchors -> {npz_path}", flush=True)

    # 6. Render visual calibration QA sheet
    keys_vis = [k for k in sorted(anchors.keys()) if k != "fog_dark_v" and not k.startswith("plate_protos_")]
    cols = 6
    cell_w, cell_h = 120, 128
    nrows = max(1, (len(keys_vis) + cols - 1) // cols)
    sheet = np.full((nrows * cell_h + 290, cols * cell_w, 3), (20, 24, 32), dtype=np.uint8)
    for i, k in enumerate(keys_vis):
        rr, cc = divmod(i, cols)
        tpl = anchors[k]
        big = cv2.resize(tpl, (84, 84), interpolation=cv2.INTER_NEAREST)
        ox, oy = cc * cell_w + 18, rr * cell_h + 28
        sheet[oy:oy + 84, ox:ox + 84] = big
        cv2.rectangle(sheet, (ox - 1, oy - 1), (ox + 85, oy + 85), (70, 90, 120), 1)
        cv2.putText(sheet, k.replace("ward_", "w_").replace("plate_", "pl_").replace("tower_", "tw_"), (cc * cell_w + 6, rr * cell_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 235, 255), 1, cv2.LINE_AA)
    # Place fog_dark preview at bottom
    y_bot = nrows * cell_h + 10
    sheet[y_bot:y_bot + 270, 10:280] = fog_dark_bgr
    cv2.putText(sheet, "minimap_fog_dark (12th pct)", (295, y_bot + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 100), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / "minimap_calibration_sheet.png"), sheet)
    print(f"  Saved minimap_calibration_sheet.png -> {out_dir / 'minimap_calibration_sheet.png'}", flush=True)
    return anchors


def save_banks_and_sheet(
    all_banks: dict[str, dict[str, list[tuple[np.ndarray, float, float]]]],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_data: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}

    # Fill any missing rare digits/symbols across banks by borrowing from closest sibling bank!
    sibling_order = ["hud_small", "top_bold", "gold_top", "stat_tiny", "plate_micro"]
    gold_top_order = ["top_bold", "hud_small", "stat_tiny"]
    needed_map = {
        "gold_top": "0123456789.K",
        "gold_pill": "+0123456789.K",
        "top_bold": "0123456789.:K",
        "hud_small": "0123456789/.K",
        "stat_tiny": "0123456789/.",
        "plate_micro": "12345",
    }
    for bname, cmap in all_banks.items():
        needed = needed_map.get(bname, "0123456789")
        order = gold_top_order if bname == "gold_top" else sibling_order
        for ch in needed:
            if ch not in cmap or len(cmap[ch]) == 0 or (bname == "plate_micro" and ch == "5"):
                if ch == "+":
                    continue
                for sib in order:
                    if sib != bname and sib in all_banks and ch in all_banks[sib] and len(all_banks[sib][ch]) > 0:
                        cmap[ch] = list(all_banks[sib][ch])
                        print(f"  [fallback] Borrowed '{ch}' for {bname} from {sib}", flush=True)
                        break

    sheet_rows: list[np.ndarray] = []
    for bname, cmap in all_banks.items():
        chars = sorted(cmap.keys())
        if not chars:
            continue
        tmpls = []
        aspects = []
        rel_hs = []
        for ch in chars:
            samples = cmap[ch]
            mean_g = np.mean([s[0] for s in samples], axis=0).astype(np.float32)
            # Stretch contrast to 0..255
            mx = float(mean_g.max())
            if mx > 1.0:
                mean_g = mean_g * (255.0 / mx)
            tmpls.append(mean_g)
            aspects.append(round(float(np.median([s[1] for s in samples])), 3))
            rel_hs.append(round(float(np.median([s[2] for s in samples])), 3))
        npz_data[bname] = np.stack(tmpls, axis=0).astype(np.uint8)
        meta[bname] = {"chars": chars, "aspects": aspects, "rel_hs": rel_hs}

        # Render visual verification strip for this bank
        cell_w, cell_h = 44, 62
        row = np.full((cell_h + 26, max(640, cell_w * len(chars) + 20), 3), 24, dtype=np.uint8)
        cv2.putText(row, f"BANK: {bname} ({len(chars)} glyphs)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 100), 1, cv2.LINE_AA)
        for idx, (ch, tmpl) in enumerate(zip(chars, tmpls)):
            x = 10 + idx * cell_w
            vis = cv2.resize(tmpl.astype(np.uint8), (32, 46), interpolation=cv2.INTER_NEAREST)
            row[24:70, x:x + 32] = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
            cv2.putText(row, f"{ch}({len(cmap[ch])})", (x, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 230, 255), 1, cv2.LINE_AA)
        sheet_rows.append(row)

    np.savez_compressed(str(out_dir / "glyphs.npz"), **npz_data)
    (out_dir / "glyphs_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if sheet_rows:
        max_w = max(r.shape[1] for r in sheet_rows)
        padded = [
            cv2.copyMakeBorder(r, 0, 4, 0, max_w - r.shape[1], cv2.BORDER_CONSTANT, value=(24, 24, 24))
            for r in sheet_rows
        ]
        sheet = np.vstack(padded)
        cv2.imwrite(str(out_dir / "calibration_sheet.png"), sheet)
        print(f"Saved calibration sheet -> {out_dir / 'calibration_sheet.png'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Worlds 2026 in-game HUD font & minimap templates.")
    parser.add_argument("video", type=Path, help="Path to trimmed Worlds 2026 MP4 video")
    parser.add_argument("--segments", type=Path, default=None, help="Path to .segments.json")
    parser.add_argument("--game", type=int, default=1, help="Game number to sample (default: 1)")
    parser.add_argument("--samples", type=int, default=38, help="Number of evenly spaced in-game frames to sample")
    parser.add_argument("--anchors-only", action="store_true", help="Only build top gold/tower/baron/focus/objectives anchors without touching glyph banks")
    parser.add_argument("--baron-only", action="store_true", help="Only build top Baron Powerplay icon anchor across all games")
    parser.add_argument("--objectives-only", action="store_true", help="Only build top-left objective & Elder buff icon anchors across Games 1-4")
    parser.add_argument("--focus-only", action="store_true", help="Only build bottom-left focus stat-icon anchor and 5 focus_* glyph banks across all games")
    parser.add_argument("--only-minimap", action="store_true", help="Only build minimap fog-dark baseline, ward/tower/plate/inhibitor anchors & QA sheet")
    args = parser.parse_args()

    video = args.video.resolve()
    seg_path = args.segments or video.with_suffix(".segments.json")
    seg_data = json.loads(seg_path.read_text(encoding="utf-8"))

    if args.only_minimap:
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        build_minimap_anchors(video, seg_data, PROFILES_DIR)
        print("Minimap-only calibration complete!")
        return

    if args.baron_only:
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        build_top_baron_anchors(video, seg_data, PROFILES_DIR)
        print("Baron-only calibration complete!")
        return

    if args.objectives_only:
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        build_top_objective_anchors(video, seg_data, PROFILES_DIR)
        print("Objectives-only calibration complete!")
        return

    if args.focus_only:
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        build_focus_anchors_and_banks(video, seg_data, PROFILES_DIR, anchors_only=False)
        print("Focus-only calibration complete!")
        return

    # Map game in-game window(s) on trimmed timeline (--game 0 samples across ALL games!)
    offset = 0.0
    game_windows: list[tuple[int, float, float]] = []
    for s in seg_data["segments"]:
        cs, ce = float(s["clip_start"]), float(s["clip_end"])
        g_s = offset + (float(s["in_game_start"]) - cs) + 75.0
        g_e = offset + (float(s["game_end"]) - cs) - 35.0
        if args.game == 0 or int(s["game"]) == args.game:
            game_windows.append((int(s["game"]), g_s, g_e))
        offset += ce - cs

    if not game_windows:
        game_windows = [(args.game or 1, 541.0, 2850.0)]

    per_game_n = max(6, int(np.ceil(args.samples / len(game_windows))))
    ts_list: list[float] = []
    for gnum, g_s, g_e in game_windows:
        if g_e <= g_s:
            continue
        ts_list.extend(float(t) for t in np.linspace(g_s, g_e, per_game_n))
    ts = np.array(ts_list[:args.samples] if len(ts_list) > args.samples else ts_list)
    print(
        f"Sampling {len(ts)} frames across game(s) {[g[0] for g in game_windows]}...",
        flush=True,
    )
    std_frames: list[np.ndarray] = []
    all_live_frames: list[np.ndarray] = []
    for t in ts:
        fr = extract_frame_bgr(video, float(t))
        if fr is None:
            continue
        mode = classify_hud_mode(fr)
        if mode == HUD_MODE_STANDARD:
            std_frames.append(fr)
            all_live_frames.append(fr)
        elif mode != "replay":
            all_live_frames.append(fr)

    print(f"Collected {len(std_frames)} standard-HUD frames ({len(all_live_frames)} total live).", flush=True)

    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    # 0. Build clean coin/logo, turret-icon & Baron Powerplay anchors and reject banner-occluded frames
    anchors = build_top_gold_anchors(std_frames, PROFILES_DIR)
    build_top_tower_anchors(std_frames, PROFILES_DIR)
    build_top_baron_anchors(video, seg_data, PROFILES_DIR)
    build_top_objective_anchors(video, seg_data, PROFILES_DIR)
    build_focus_anchors_and_banks(video, seg_data, PROFILES_DIR, anchors_only=True)
    if args.anchors_only:
        print("Anchors-only calibration complete!")
        return
    unoccluded_frames = filter_unoccluded_gold_frames(std_frames, anchors)

    # 1. Dedicated gold_top bank (blue_gold & red_gold ONLY -> zero cross-font contamination!)
    gold_top_specs = [
        ("bgold", TOP_ROIS["blue_gold"], "white", 165, r"\d{1,3}\.\dK"),
        ("rgold", TOP_ROIS["red_gold"], "white", 165, r"\d{1,3}\.\dK"),
    ]
    gold_top_bank = collect_bank_samples(
        unoccluded_frames, "gold_top", gold_top_specs, min_h=8, max_aspect_split=1.10
    )

    # 2. Dedicated gold_pill bank (2x-upscaled active '+X.XK' diff pills)
    gold_pill_bank = collect_gold_pill_samples(unoccluded_frames)

    # 3. top_bold bank (game clock, kills, towers, grubs — keep unoccluded stride)
    stride_top = max(1, len(unoccluded_frames) // 28)
    top_frames = unoccluded_frames[::stride_top][:28]
    top_specs = [
        ("clock", TOP_ROIS["game_clock"], "white", 150, r"\d{1,2}:\d{2}"),
        ("bgold", TOP_ROIS["blue_gold"], "white", 150, r"\d+\.\dK"),
        ("rgold", TOP_ROIS["red_gold"], "white", 150, r"\d+\.\dK"),
        ("bkills", TOP_ROIS["blue_kills"], "white", 150, r"\d{1,2}"),
        ("rkills", TOP_ROIS["red_kills"], "white", 150, r"\d{1,2}"),
        ("btow", TOP_ROIS["blue_towers"], "white", 150, r"\d{1,2}"),
        ("rtow", TOP_ROIS["red_towers"], "white", 150, r"\d{1,2}"),
        ("bgrub", TOP_ROIS["blue_grubs"], "white", 150, r"\d"),
        ("rgrub", TOP_ROIS["red_grubs"], "white", 150, r"\d"),
    ]
    top_bank = collect_bank_samples(top_frames, "top_bold", top_specs)

    # 4. hud_small bank (bottom-center CS, KDA, lane gold diff, vision score, level)
    stride_hud = max(1, len(unoccluded_frames) // 16)
    hud_frames = unoccluded_frames[::stride_hud][:16]
    hud_specs = []
    for slot in range(5):
        bp = get_std_player_boxes("blue", slot)
        rp = get_std_player_boxes("red", slot)
        hud_specs.append((f"b{slot}_cs", bp.cs, "bright", 125, r"\d{1,3}"))
        hud_specs.append((f"r{slot}_cs", rp.cs, "bright", 125, r"\d{1,3}"))
        hud_specs.append((f"b{slot}_kda", bp.kda, "white", 145, r"\d{1,2}/\d{1,2}/\d{1,2}"))
        hud_specs.append((f"r{slot}_kda", rp.kda, "white", 145, r"\d{1,2}/\d{1,2}/\d{1,2}"))
        hud_specs.append((f"b{slot}_vis", bp.vision, "white", 145, r"\d{1,3}"))
        hud_specs.append((f"r{slot}_vis", rp.vision, "white", 145, r"\d{1,3}"))
        gx0, gy0, gx1, gy1 = get_std_lane_gold_diff_box(slot)
        hud_specs.append((f"lgd_{slot}", (gx0 + 10, gy0, gx1 - 10, gy1), "white", 145, r"\d+(?:\.\d)?K?"))
    hud_bank = collect_bank_samples(hud_frames, "hud_small", hud_specs)

    # 5. stat_tiny bank (bottom-left selected champ HP/Mana fractions, 6 stats, spell ranks)
    stat_specs = [
        ("hp", BOT_LEFT_ROIS["hp_bar"], "white_strict", 175, r"\d{2,4}/\d{2,4}"),
        ("mp", BOT_LEFT_ROIS["resource_bar"], "white_strict", 175, r"\d{1,4}/\d{2,4}"),
        ("ad", BOT_LEFT_ROIS["ad"], "bright", 130, r"\d{1,3}"),
        ("ap", BOT_LEFT_ROIS["ap"], "bright", 130, r"\d{1,3}"),
        ("arm", BOT_LEFT_ROIS["armor"], "bright", 130, r"\d{1,3}"),
        ("mr", BOT_LEFT_ROIS["mr"], "bright", 130, r"\d{1,3}"),
        ("as", BOT_LEFT_ROIS["attack_speed"], "bright", 130, r"\d\.\d{2}"),
        ("ms", BOT_LEFT_ROIS["move_speed"], "bright", 130, r"\d{3}"),
    ]
    for sk, sbox in BOT_LEFT_SPELL_RANKS.items():
        stat_specs.append((f"rk_{sk}", sbox, "white", 150, r"[0-5]"))
    stat_bank = collect_bank_samples(top_frames, "stat_tiny", stat_specs)

    # 6. plate_micro bank (tiny turret plate numbers on minimap)
    plate_bank = build_plate_micro_bank(unoccluded_frames)

    # 7. Minimap terrain median reference
    build_minimap_terrain_reference(all_live_frames, PROFILES_DIR)

    save_banks_and_sheet(
        {
            "gold_top": gold_top_bank,
            "gold_pill": gold_pill_bank,
            "top_bold": top_bank,
            "hud_small": hud_bank,
            "stat_tiny": stat_bank,
            "plate_micro": plate_bank,
        },
        PROFILES_DIR,
    )
    print("Calibration complete!")


if __name__ == "__main__":
    main()
