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
    BOT_LEFT_SPELL_RANKS,
    HUD_MODE_STANDARD,
    MINIMAP_STD_RECT,
    RED_DRAGON_SLOTS,
    TOP_GOLD_ANCHOR_ROIS,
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
    parser.add_argument("--anchors-only", action="store_true", help="Only build top gold/tower/baron anchors without touching glyph banks")
    parser.add_argument("--baron-only", action="store_true", help="Only build top Baron Powerplay icon anchor across all games")
    args = parser.parse_args()

    video = args.video.resolve()
    seg_path = args.segments or video.with_suffix(".segments.json")
    seg_data = json.loads(seg_path.read_text(encoding="utf-8"))

    if args.baron_only:
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        build_top_baron_anchors(video, seg_data, PROFILES_DIR)
        print("Baron-only calibration complete!")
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
