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

from analyze_draft import run_windows_ocr_batch  # noqa: E402
from ingame.layout import (  # noqa: E402
    BASE_H,
    BASE_W,
    BLUE_DRAGON_SLOTS,
    BOT_LEFT_ROIS,
    BOT_LEFT_SPELL_RANKS,
    HUD_MODE_STANDARD,
    MINIMAP_STD_RECT,
    RED_DRAGON_SLOTS,
    TOP_ROIS,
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


def collect_bank_samples(
    frames: list[np.ndarray],
    bank_name: str,
    crop_specs: list[tuple[str, tuple[int, int, int, int], str, int, str]],
) -> dict[str, list[tuple[np.ndarray, float, float]]]:
    """Extract & auto-label glyph bitmaps via batched Windows OCR on clean frames.

    crop_specs: list of (tag, box, fg_mode, thresh, valid_regex)
    Returns: dict[char -> list of (norm_glyph_26x18, aspect_ratio, rel_height)]
    """
    ocr_items: list[tuple[str, np.ndarray]] = []
    # Store segmented glyph boxes alongside each OCR key
    pending: dict[str, tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]], str]] = {}

    for fi, fr in enumerate(frames):
        for tag, box, fg_mode, thresh, regex in crop_specs:
            crop = crop_box(fr, box)
            mask = extract_fg_mask(crop, mode=fg_mode, thresh=thresh)
            boxes = segment_glyph_boxes(mask, min_h=5)
            if not boxes:
                continue
            key = f"{fi}_{tag}"
            # Prepare upscaled white-on-black grayscale image for Windows OCR
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            # Clean background using mask dilated slightly for crisp anti-aliased strokes
            clean = np.where(cv2.dilate(mask, np.ones((2, 2), np.uint8)) > 0, gray, 0)
            up = cv2.resize(clean, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
            ocr_items.append((key, up))
            pending[key] = (mask, gray, boxes, regex)

    # Run Windows OCR in chunks of 40 lines to stay fast & reliable
    ocr_results: dict[str, str] = {}
    CHUNK = 36
    for i in range(0, len(ocr_items), CHUNK):
        res = run_windows_ocr_batch(ocr_items[i:i + CHUNK])
        ocr_results.update(res)

    collected: dict[str, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    matched_crops = 0
    for key, (mask, gray, boxes, regex) in pending.items():
        raw_txt = ocr_results.get(key, "")
        txt = re.sub(r"\s+", "", raw_txt).upper()
        if not txt or not re.fullmatch(regex, txt):
            continue
        # Only accept crops where exact segmented box count == exact OCR char count!
        if len(boxes) != len(txt):
            continue
        matched_crops += 1
        tall_hs = [b[3] for b in boxes if b[3] >= 5]
        ref_h = float(np.median(tall_hs)) if tall_hs else float(max(b[3] for b in boxes))
        for (x, y, w, h), ch in zip(boxes, txt):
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
    sibling_order = ["hud_small", "top_bold", "stat_tiny", "plate_micro"]
    needed_map = {
        "top_bold": "0123456789.:K",
        "hud_small": "0123456789/.K",
        "stat_tiny": "0123456789/.",
        "plate_micro": "12345",
    }
    for bname, cmap in all_banks.items():
        needed = needed_map.get(bname, "0123456789")
        for ch in needed:
            if ch not in cmap or len(cmap[ch]) == 0 or (bname == "plate_micro" and ch == "5"):
                # Use razor-sharp hud_small templates for plate_micro 1..5 so tiny noisy shields never blur the glyph!
                for sib in sibling_order:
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
    args = parser.parse_args()

    video = args.video.resolve()
    seg_path = args.segments or video.with_suffix(".segments.json")
    seg_data = json.loads(seg_path.read_text(encoding="utf-8"))

    # Map game in-game window on trimmed timeline
    offset = 0.0
    ig_start, ig_end = 541.0, 2850.0
    for s in seg_data["segments"]:
        cs, ce = float(s["clip_start"]), float(s["clip_end"])
        if int(s["game"]) == args.game:
            ig_start = offset + (float(s["in_game_start"]) - cs) + 90.0
            ig_end = offset + (float(s["game_end"]) - cs) - 45.0
            break
        offset += ce - cs

    ts = np.linspace(ig_start, ig_end, args.samples)
    print(f"Sampling {len(ts)} frames from Game {args.game} ({ig_start:.0f}s..{ig_end:.0f}s)...", flush=True)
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

    # 1. top_bold bank (game clock, team gold, kills, towers, grubs)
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
    top_bank = collect_bank_samples(std_frames[:24], "top_bold", top_specs)

    # 2. hud_small bank (bottom-center CS, KDA, lane gold diff, vision score, level)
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
        # Lane gold diff inner area
        gx0, gy0, gx1, gy1 = get_std_lane_gold_diff_box(slot)
        hud_specs.append((f"lgd_{slot}", (gx0 + 10, gy0, gx1 - 10, gy1), "white", 145, r"\d+(?:\.\d)?K?"))
    hud_bank = collect_bank_samples(std_frames[:14], "hud_small", hud_specs)

    # 3. stat_tiny bank (bottom-left selected champ HP/Mana fractions, 6 stats, spell ranks)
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
    stat_bank = collect_bank_samples(std_frames[:24], "stat_tiny", stat_specs)

    # 4. plate_micro bank (tiny turret plate numbers on minimap)
    plate_bank = build_plate_micro_bank(std_frames)

    # 5. Minimap terrain median reference
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    build_minimap_terrain_reference(all_live_frames, PROFILES_DIR)

    save_banks_and_sheet(
        {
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
