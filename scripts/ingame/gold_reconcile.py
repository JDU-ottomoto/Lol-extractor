"""Stage-2 batched Windows OCR verification & full-game monotonic gold reconciliation."""

from __future__ import annotations

import concurrent.futures
import re
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from analyze_draft import run_windows_ocr_batch
from ingame.layout import (
    BASE_H,
    BASE_W,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    TOP_GOLD_ANCHOR_ROIS,
    TOP_GOLD_STRIP,
    TOP_ROIS,
)
from ingame.ocr_digits import DigitReader, extract_fg_mask
from ingame.zone_top import _detect_pill_side, _ncc_unit


def _rel_box(box: tuple[int, int, int, int], origin: tuple[int, int] = (TOP_GOLD_STRIP[0], TOP_GOLD_STRIP[1])) -> tuple[int, int, int, int]:
    ox, oy = origin
    return (box[0] - ox, box[1] - oy, box[2] - ox, box[3] - oy)


def _crop_rel(strip: np.ndarray, abs_box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = _rel_box(abs_box)
    return strip[y0:y1, x0:x1]


def _load_anchor_vecs(profile_dir: Path) -> dict[str, np.ndarray]:
    vecs: dict[str, np.ndarray] = {}
    ap = profile_dir / "top_gold_anchors.npz"
    if not ap.exists():
        return vecs
    arrs = np.load(str(ap))
    for k in ("blue_coin", "red_coin", "center_logo"):
        if k in arrs:
            v = arrs[k].astype(np.float32).ravel()
            v = v - v.mean()
            norm = float(np.linalg.norm(v))
            if norm > 1e-6:
                vecs[k] = v / norm
    return vecs


def _is_strip_visible(strip: np.ndarray, anchor_vecs: dict[str, np.ndarray]) -> bool:
    if "blue_coin" not in anchor_vecs or "red_coin" not in anchor_vecs:
        return True
    b_ncc = _ncc_unit(anchor_vecs["blue_coin"], _crop_rel(strip, TOP_GOLD_ANCHOR_ROIS["blue_coin"]))
    r_ncc = _ncc_unit(anchor_vecs["red_coin"], _crop_rel(strip, TOP_GOLD_ANCHOR_ROIS["red_coin"]))
    return min(b_ncc, r_ncc) >= 0.72


def _grab_strip_ffmpeg(video_path: Path, t_sec: float) -> np.ndarray | None:
    x0, y0, x1, y1 = TOP_GOLD_STRIP
    w, h = x1 - x0, y1 - y0
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, t_sec):.3f}",
        "-i", str(video_path), "-frames:v", "1",
        "-vf", f"scale={BASE_W}:{BASE_H},crop={w}:{h}:{x0}:{y0}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=15)
        expected = w * h * 3
        if res.returncode != 0 or len(res.stdout) < expected:
            return None
        return np.frombuffer(res.stdout[:expected], dtype=np.uint8).reshape((h, w, 3)).copy()
    except Exception:
        return None


def _prep_gold_ocr_crop(bgr: np.ndarray, is_pill: bool = False) -> np.ndarray:
    """Prepare clean high-contrast white-on-black upscaled grayscale crop for Windows OCR."""
    if is_pill:
        up2 = cv2.resize(bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        mask = extract_fg_mask(up2, mode="white_pill", thresh=140)
        gray = cv2.cvtColor(up2, cv2.COLOR_BGR2GRAY)
        clean = np.where(cv2.dilate(mask, np.ones((2, 2), np.uint8)) > 0, gray, 0)
        return cv2.resize(clean, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    mask = extract_fg_mask(bgr, mode="white", thresh=155)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clean = np.where(cv2.dilate(mask, np.ones((2, 2), np.uint8)) > 0, gray, 0)
    return cv2.resize(clean, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)


def _normalize_ocr_digits(raw: str) -> str:
    t = re.sub(r"\s+", "", str(raw or "")).upper()
    t = t.replace(",", ".")
    # Apply lookalike fixes only if the string looks numeric-ish
    t = t.replace("O", "0").replace("Q", "0").replace("D", "0")
    t = t.replace("I", "1").replace("L", "1").replace("|", "1")
    t = t.replace("S", "5").replace("B", "8")
    return t


def parse_winocr_team_gold(raw: str) -> float | None:
    t = _normalize_ocr_digits(raw).replace("+", "")
    m = re.search(r"(\d{1,3})\.(\d)K?", t)
    if m:
        val = round(float(f"{m.group(1)}.{m.group(2)}"), 1)
        return val if 2.0 <= val <= 150.0 else None
    m2 = re.fullmatch(r"(\d{2,4})K", t)
    if m2:
        val = round(int(m2.group(1)) / 10.0, 1)
        return val if 2.0 <= val <= 150.0 else None
    return None


def parse_winocr_pill(raw: str) -> float | None:
    t = _normalize_ocr_digits(raw)
    m = re.search(r"\+?(\d{1,2})\.(\d)K?", t)
    if m:
        val = round(float(f"{m.group(1)}.{m.group(2)}"), 1)
        return val if 0.1 <= val <= 45.0 else None
    m2 = re.fullmatch(r"\+?(\d{2,3})K?", t)
    if m2 and "." not in t:
        val = round(int(m2.group(1)) / 10.0, 1)
        return val if 0.1 <= val <= 45.0 else None
    return None


def _group_spans(indices: list[int], max_gap: int = 3) -> list[list[int]]:
    if not indices:
        return []
    spans: list[list[int]] = [[indices[0]]]
    for idx in indices[1:]:
        if idx - spans[-1][-1] <= max_gap:
            spans[-1].append(idx)
        else:
            spans.append([idx])
    return spans


def scan_gold_anomalies(
    rows: list[dict[str, Any]],
    chunk_start_indices: list[int],
) -> tuple[list[int], list[list[int]]]:
    """Identify anomalous live-observed gold indices & spans plus audit anchors."""
    live_obs = [
        i for i, r in enumerate(rows)
        if r.get("hud_mode") in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)
        and not r.get("gold_occluded", False)
    ]
    flagged_set: set[int] = set()
    prev_i: int | None = None
    for i in live_obs:
        r = rows[i]
        bg = r.get("blue_gold_k")
        rg = r.get("red_gold_k")
        pill = r.get("gold_diff_pill_k")
        pside = r.get("_gold_pill_side")
        bad = False

        if r.get("_gold_needs_recheck"):
            bad = True
        if bg is None or rg is None:
            bad = True
        else:
            if prev_i is not None:
                pr = rows[prev_i]
                pbg, prg = pr.get("blue_gold_k"), pr.get("red_gold_k")
                if pbg is not None and prg is not None:
                    dt = max(0.1, float(r["t_sec"]) - float(pr["t_sec"]))
                    if bg < pbg - 1e-6 or rg < prg - 1e-6:
                        bad = True
                    max_allowed = min(8.0, max(1.5, 0.35 * dt + 1.5))
                    if (bg - pbg) > max_allowed or (rg - prg) > max_allowed:
                        bad = True
            diff = bg - rg
            if pside == "blue":
                if pill is None or pill <= 0 or abs(diff - pill) > 0.15:
                    bad = True
            elif pside == "red":
                if pill is None or pill >= 0 or abs(diff - pill) > 0.15:
                    bad = True
            elif pside == "none":
                if abs(diff) > 0.55:
                    bad = True
            elif pill is not None and abs(diff - pill) > 0.15:
                bad = True

        if bad:
            flagged_set.add(i)
        if bg is not None and rg is not None:
            prev_i = i

    spans = _group_spans(sorted(flagged_set), max_gap=4)
    targets: set[int] = set()
    for sp in spans:
        targets.add(sp[0])
        targets.add(sp[-1])
        targets.add(sp[len(sp) // 2])
        if len(sp) > 10:
            for j in range(10, len(sp) - 1, 10):
                targets.add(sp[j])

    # Add first valid live observation of each worker chunk (seam check)
    for cs in chunk_start_indices:
        for i in live_obs:
            if i >= cs:
                targets.add(i)
                break

    # Periodic audit anchors (~every 120s) to catch any silent multi-chunk drift
    if live_obs:
        last_t = float(rows[live_obs[0]]["t_sec"]) - 200.0
        for i in live_obs:
            t = float(rows[i]["t_sec"])
            if t - last_t >= 120.0:
                targets.add(i)
                last_t = t

    return sorted(targets), spans


def _consensus_team_gold(reader: DigitReader, crop: np.ndarray) -> tuple[float | None, list[float]]:
    """Channel 1: multi-threshold + notch-verified consensus read for bold condensed gold_top."""
    votes: dict[float, int] = {}
    exact_votes: dict[float, int] = {}
    cands: list[float] = []
    for th in (155, 165, 175, 190):
        gr = reader.parse_team_gold_k(crop, thresh=th)
        if gr.val is not None:
            votes[gr.val] = votes.get(gr.val, 0) + 1
            if gr.exact_format and gr.conf >= 0.78:
                exact_votes[gr.val] = exact_votes.get(gr.val, 0) + 1
        for c in gr.candidates:
            if c not in cands:
                cands.append(c)

    best_val: float | None = None
    if exact_votes:
        top_v, top_cnt = max(exact_votes.items(), key=lambda kv: kv[1])
        if top_cnt >= 2:
            best_val = top_v
    if best_val is None and votes:
        top_v, top_cnt = max(votes.items(), key=lambda kv: kv[1])
        if top_cnt >= 2:
            best_val = top_v
    if best_val is not None and best_val not in cands:
        cands.insert(0, best_val)
    return best_val, cands


def _run_ocr_for_indices(
    rows: list[dict[str, Any]],
    video_path: Path,
    target_indices: list[int],
    crop_cache: dict[int, bytes],
    anchor_vecs: dict[str, np.ndarray],
    reader: DigitReader,
) -> tuple[int, dict[int, tuple[float, float, float | None, str]]]:
    """Channel 1 (multi-threshold notch-verified gold_top) + Channel 2 (independent WinOCR on gold_pill)."""
    pill_ocr_items: list[tuple[str, np.ndarray]] = []
    ch1_data: dict[int, tuple[str, float | None, list[float], float | None, list[float], float | None]] = {}
    queried = 0

    # Prefetch any uncached strips in parallel (keeps NVDEC/CPU contention modest)
    missing_idxs = [idx for idx in target_indices if idx not in crop_cache]
    prefetched: dict[int, np.ndarray | None] = {}
    if len(missing_idxs) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_grab_strip_ffmpeg, video_path, float(rows[i]["t_sec"])): i for i in missing_idxs}
            for fut, i in futs.items():
                prefetched[i] = fut.result()
    elif len(missing_idxs) == 1:
        i = missing_idxs[0]
        prefetched[i] = _grab_strip_ffmpeg(video_path, float(rows[i]["t_sec"]))

    for idx in target_indices:
        if idx in crop_cache:
            arr = np.frombuffer(crop_cache[idx], dtype=np.uint8)
            strip = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        else:
            strip = prefetched.get(idx)
        if strip is None or strip.size == 0:
            continue

        if not _is_strip_visible(strip, anchor_vecs):
            rows[idx]["gold_occluded"] = True
            rows[idx]["_gold_pill_side"] = "occluded"
            rows[idx]["_gold_needs_recheck"] = False
            continue

        bg_c = _crop_rel(strip, TOP_ROIS["blue_gold"])
        rg_c = _crop_rel(strip, TOP_ROIS["red_gold"])
        bp_c = _crop_rel(strip, TOP_ROIS["blue_gold_diff"])
        rp_c = _crop_rel(strip, TOP_ROIS["red_gold_diff"])
        pside = _detect_pill_side(bp_c, rp_c)

        bg_val, bg_cands = _consensus_team_gold(reader, bg_c)
        rg_val, rg_cands = _consensus_team_gold(reader, rg_c)
        backup_pill: float | None = None
        if pside in ("blue", "red"):
            pc = bp_c if pside == "blue" else rp_c
            pill_ocr_items.append((f"{idx}_pill", _prep_gold_ocr_crop(pc, is_pill=True)))
            pr = reader.parse_gold_pill_k(pc, thresh=145)
            backup_pill = pr.val
        ch1_data[idx] = (pside, bg_val, bg_cands, rg_val, rg_cands, backup_pill)
        queried += 1

    pill_ocr_out: dict[str, str] = {}
    CHUNK = 36
    for i in range(0, len(pill_ocr_items), CHUNK):
        pill_ocr_out.update(run_windows_ocr_batch(pill_ocr_items[i:i + CHUNK]))

    verified: dict[int, tuple[float, float, float | None, str]] = {}
    for idx, (pside, bg_cons, bg_cands, rg_cons, rg_cands, backup_pill) in ch1_data.items():
        raw_p = parse_winocr_pill(pill_ocr_out.get(f"{idx}_pill", "")) if pside in ("blue", "red") else None
        if raw_p is None and pside in ("blue", "red"):
            raw_p = backup_pill
        sign = 1.0 if pside == "blue" else (-1.0 if pside == "red" else 0.0)
        pill = round(sign * raw_p, 2) if raw_p is not None else None

        bg, rg = bg_cons, rg_cons
        ok = False
        if bg is not None and rg is not None:
            diff = bg - rg
            if pside == "blue":
                if pill is not None and abs(diff - pill) <= 0.15:
                    ok = True
                elif pill is None and 0.25 <= diff <= 45.0:
                    pill = round(diff, 1)
                    ok = True
            elif pside == "red":
                if pill is not None and abs(diff - pill) <= 0.15:
                    ok = True
                elif pill is None and -45.0 <= diff <= -0.25:
                    pill = round(diff, 1)
                    ok = True
            elif pside == "none" and abs(diff) <= 0.55:
                pill = None
                ok = True

        # If consensus disagreed with independent WinOCR pill, search pooled Channel-1 candidates
        if not ok and pill is not None and bg_cands and rg_cands:
            best_pair: tuple[float, float] | None = None
            best_err = 1e9
            for cb in bg_cands:
                for cr in rg_cands:
                    err = abs((cb - cr) - pill)
                    if err <= 0.15 and err < best_err:
                        best_err = err
                        best_pair = (cb, cr)
            if best_pair is not None:
                bg, rg = best_pair
                ok = True

        # Algebraic recovery if one team gold failed while the other + independent WinOCR pill succeeded
        if not ok and pill is not None:
            if bg is not None and rg is None:
                cand_rg = round(bg - pill, 1)
                if 2.0 <= cand_rg <= 150.0:
                    rg = cand_rg
                    ok = True
            elif rg is not None and bg is None:
                cand_bg = round(rg + pill, 1)
                if 2.0 <= cand_bg <= 150.0:
                    bg = cand_bg
                    ok = True

        if ok and bg is not None and rg is not None:
            verified[idx] = (bg, rg, pill, pside)

    return queried, verified


def reconcile_and_verify_gold(
    rows: list[dict[str, Any]],
    video_path: Path,
    chunk_start_indices: list[int],
    crop_cache: dict[int, bytes],
    reader: DigitReader | None = None,
) -> dict[str, Any]:
    """Run Stage-2 anomaly scan, batched Windows OCR second attempt, monotonic reconciliation & QA."""
    if not rows:
        return {}
    if reader is None:
        reader = DigitReader()
    anchor_vecs = _load_anchor_vecs(reader.profile_dir)

    # Phase A: Scan anomalies & audit anchors
    target_indices, spans = scan_gold_anomalies(rows, chunk_start_indices)

    # Phase B: Batched Channel-1 consensus + independent WinOCR pill verification
    queried, verified = _run_ocr_for_indices(rows, video_path, target_indices, crop_cache, anchor_vecs, reader)

    # Detect systematic drift between verified audit anchors (e.g. a 4-minute 6->8 run across clean-looking frames)
    extra_check: set[int] = set()
    ver_sorted = sorted(verified.keys())
    for k in range(len(ver_sorted)):
        vi = ver_sorted[k]
        vbg, vrg, vpill, vps = verified[vi]
        r = rows[vi]
        if (
            r.get("blue_gold_k") is None
            or r.get("red_gold_k") is None
            or abs(float(r["blue_gold_k"]) - vbg) > 0.25
            or abs(float(r["red_gold_k"]) - vrg) > 0.25
        ):
            # Probe nearby rows to locate exact drift span boundaries
            lo = ver_sorted[k - 1] if k > 0 else max(0, vi - 1200)
            hi = ver_sorted[k + 1] if k + 1 < len(ver_sorted) else min(len(rows) - 1, vi + 1200)
            for j in range(lo, hi + 1, 200):
                if j not in verified and rows[j].get("hud_mode") in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT) and not rows[j].get("gold_occluded", False):
                    extra_check.add(j)

    if extra_check:
        q2, v2 = _run_ocr_for_indices(rows, video_path, sorted(extra_check), crop_cache, anchor_vecs, reader)
        queried += q2
        verified.update(v2)

    # Apply verified Windows OCR values
    resolved = 0
    for idx, (bg, rg, pill, pside) in verified.items():
        r = rows[idx]
        old_bg, old_rg, old_p = r.get("blue_gold_k"), r.get("red_gold_k"), r.get("gold_diff_pill_k")
        changed = (
            old_bg is None
            or old_rg is None
            or abs(float(old_bg) - bg) > 0.05
            or abs(float(old_rg) - rg) > 0.05
            or (old_p is None) != (pill is None)
            or (old_p is not None and pill is not None and abs(float(old_p) - pill) > 0.05)
        )
        r["blue_gold_k"] = bg
        r["red_gold_k"] = rg
        r["gold_diff_pill_k"] = pill
        r["_gold_pill_side"] = pside
        r["gold_diff_k"] = round(bg - rg, 2)
        if changed or r.get("_gold_needs_recheck"):
            r["gold_second_attempt"] = True
            resolved += 1
        r["_gold_needs_recheck"] = False

    # Span propagation: repair intermediate rows inside flagged spans using verified anchors
    for sp in spans:
        anchors_in = [i for i in sp if i in verified]
        if not anchors_in:
            continue
        for idx in sp:
            if idx in verified:
                continue
            r = rows[idx]
            if r.get("gold_occluded", False) or r.get("hud_mode") not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
                continue
            # Find bracketing verified anchors (or nearest single anchor)
            left = [a for a in anchors_in if a <= idx]
            right = [a for a in anchors_in if a >= idx]
            if left and right:
                a0, a1 = left[-1], right[0]
                t0, t1 = float(rows[a0]["t_sec"]), float(rows[a1]["t_sec"])
                frac = (float(r["t_sec"]) - t0) / max(t1 - t0, 1e-3)
                bg0, rg0, _, _ = verified[a0]
                bg1, rg1, _, _ = verified[a1]
                r["blue_gold_k"] = round(bg0 + frac * (bg1 - bg0), 1)
                r["red_gold_k"] = round(rg0 + frac * (rg1 - rg0), 1)
                if r.get("_gold_pill_side") == "none":
                    r["gold_diff_pill_k"] = None
                else:
                    diff = r["blue_gold_k"] - r["red_gold_k"]
                    if r.get("_gold_pill_side") == "blue" and diff > 0:
                        r["gold_diff_pill_k"] = round(diff, 1)
                    elif r.get("_gold_pill_side") == "red" and diff < 0:
                        r["gold_diff_pill_k"] = round(diff, 1)
                r["gold_second_attempt"] = True
                r["_gold_needs_recheck"] = False
            else:
                anc = left[-1] if left else right[0]
                bg_a, rg_a, p_a, _ = verified[anc]
                r["blue_gold_k"] = bg_a
                r["red_gold_k"] = rg_a
                r["gold_diff_pill_k"] = p_a
                r["gold_second_attempt"] = True
                r["_gold_needs_recheck"] = False

    # Also repair systematic drift between consecutive verified points where Stage 1 disagrees strongly with anchor interpolation
    ver_sorted = sorted(verified.keys())
    for a0, a1 in zip(ver_sorted[:-1], ver_sorted[1:]):
        bg0, rg0, _, _ = verified[a0]
        bg1, rg1, _, _ = verified[a1]
        if bg1 < bg0:
            bg1 = bg0
        if rg1 < rg0:
            rg1 = rg0
        t0, t1 = float(rows[a0]["t_sec"]), float(rows[a1]["t_sec"])
        for idx in range(a0 + 1, a1):
            r = rows[idx]
            if r.get("gold_occluded", False) or r.get("hud_mode") not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
                continue
            bg, rg = r.get("blue_gold_k"), r.get("red_gold_k")
            # A true monotonic reading between verified anchors MUST stay within [anchor0 - 0.05, anchor1 + 0.05]!
            repaired = False
            if bg is None or bg < bg0 - 0.05 or bg > bg1 + 0.05:
                frac = (float(r["t_sec"]) - t0) / max(t1 - t0, 1e-3)
                r["blue_gold_k"] = round(bg0 + frac * (bg1 - bg0), 1)
                repaired = True
            if rg is None or rg < rg0 - 0.05 or rg > rg1 + 0.05:
                frac = (float(r["t_sec"]) - t0) / max(t1 - t0, 1e-3)
                r["red_gold_k"] = round(rg0 + frac * (rg1 - rg0), 1)
                repaired = True
            if repaired:
                r["gold_second_attempt"] = True
                r["_gold_needs_recheck"] = False

    # Phase C: Outlier-safe full-game monotonic reconciliation
    live_obs = [
        i for i, r in enumerate(rows)
        if r.get("hud_mode") in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)
        and not r.get("gold_occluded", False)
    ]

    for col, partner_col, sign_for_add in (("blue_gold_k", "red_gold_k", 1.0), ("red_gold_k", "blue_gold_k", -1.0)):
        vals = [rows[i].get(col) for i in live_obs]
        n = len(vals)
        # 1. Early spurious high readings contradicted by first sustained clean run
        for pos in range(min(20, n)):
            if live_obs[pos] in verified or vals[pos] is None:
                continue
            fut = [float(vals[j]) for j in range(pos + 1, min(n, pos + 16)) if vals[j] is not None]
            if len(fut) >= 4 and float(vals[pos]) > float(np.median(fut)) + 0.35:
                clean_next = next((float(vals[j]) for j in range(pos + 1, min(n, pos + 16)) if vals[j] is not None and float(vals[j]) <= float(np.median(fut)) + 0.15), None)
                if clean_next is not None:
                    vals[pos] = clean_next
                    rows[live_obs[pos]][col] = clean_next
                    rows[live_obs[pos]]["gold_second_attempt"] = True

        # 2. Sustained-future upward spike rejection (NO blind cummax!)
        last_clean: float | None = None
        for pos in range(n):
            v = vals[pos]
            if v is None:
                continue
            fv = float(v)
            if last_clean is not None and fv > last_clean + 0.15 and live_obs[pos] not in verified:
                fut = [float(vals[j]) for j in range(pos + 1, min(n, pos + 16)) if vals[j] is not None]
                if len(fut) >= 5:
                    fmed = float(np.median(fut))
                    if fv > fmed + 0.15:
                        # Transient upward spike! Try partner + pill first if consistent, else hold last_clean
                        r = rows[live_obs[pos]]
                        pv = r.get(partner_col)
                        pl = r.get("gold_diff_pill_k")
                        rep = last_clean
                        if pv is not None and pl is not None:
                            cand = round(float(pv) + sign_for_add * float(pl), 1)
                            if last_clean - 0.05 <= cand <= fmed + 0.15:
                                rep = max(last_clean, cand)
                        vals[pos] = rep
                        r[col] = rep
                        r["gold_second_attempt"] = True
                        fv = rep
            if last_clean is None or fv <= last_clean + 5.0:
                last_clean = fv

        # 3. Strict monotonic non-decreasing pass
        prev_v: float | None = None
        for pos in range(n):
            v = vals[pos]
            if v is None:
                if prev_v is not None:
                    vals[pos] = prev_v
                    rows[live_obs[pos]][col] = prev_v
                    rows[live_obs[pos]]["gold_second_attempt"] = True
                continue
            fv = float(v)
            if prev_v is not None and fv < prev_v:
                if prev_v - fv >= 0.05:
                    rows[live_obs[pos]]["gold_second_attempt"] = True
                vals[pos] = prev_v
                rows[live_obs[pos]][col] = prev_v
            else:
                prev_v = fv

    # Short-overlay carry-forward & non-live nulling
    last_valid: tuple[float, float, float | None] | None = None
    live_frames = 0
    observed_frames = 0
    occluded_frames = 0
    occluded_cf = 0
    occluded_prestart = 0

    for r in rows:
        mode = r.get("hud_mode")
        if mode in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
            live_frames += 1
            if r.get("gold_occluded", False):
                occluded_frames += 1
                if last_valid is not None:
                    r["blue_gold_k"], r["red_gold_k"], r["gold_diff_pill_k"] = last_valid
                    r["gold_diff_k"] = round(last_valid[0] - last_valid[1], 2)
                    occluded_cf += 1
                else:
                    r["blue_gold_k"] = None
                    r["red_gold_k"] = None
                    r["gold_diff_k"] = None
                    r["gold_diff_pill_k"] = None
                    occluded_prestart += 1
            else:
                observed_frames += 1
                bg, rg = r.get("blue_gold_k"), r.get("red_gold_k")
                pside = r.get("_gold_pill_side")
                if pside == "none":
                    r["gold_diff_pill_k"] = None
                if bg is not None and rg is not None:
                    diff = round(float(bg) - float(rg), 2)
                    r["gold_diff_k"] = diff
                    pill = r.get("gold_diff_pill_k")
                    # Reconcile lone pill misread when bg/rg are strictly verified & monotonic
                    if pside == "blue" and (pill is None or pill <= 0 or abs(diff - float(pill)) > 0.15):
                        if diff >= 0.25:
                            r["gold_diff_pill_k"] = round(diff, 1)
                            r["gold_second_attempt"] = True
                    elif pside == "red" and (pill is None or pill >= 0 or abs(diff - float(pill)) > 0.15):
                        if diff <= -0.25:
                            r["gold_diff_pill_k"] = round(diff, 1)
                            r["gold_second_attempt"] = True
                    last_valid = (float(bg), float(rg), r.get("gold_diff_pill_k"))
                else:
                    r["gold_diff_k"] = None
        else:
            r["blue_gold_k"] = None
            r["red_gold_k"] = None
            r["gold_diff_k"] = None
            r["gold_diff_pill_k"] = None
            r["gold_occluded"] = None
            r["gold_second_attempt"] = None
            r["gold_check_ok"] = None

    # Final invariant audit & audit flag assignment
    mono_viol = 0
    pill_mismatch = 0
    absent_large = 0
    max_jump = 0.0
    check_ok_count = 0
    second_attempt_count = 0
    prev_bg: float | None = None
    prev_rg: float | None = None

    for r in rows:
        mode = r.get("hud_mode")
        if mode not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
            r.pop("_gold_needs_recheck", None)
            r.pop("_gold_pill_side", None)
            continue

        bg, rg = r.get("blue_gold_k"), r.get("red_gold_k")
        gd, pill = r.get("gold_diff_k"), r.get("gold_diff_pill_k")
        occ = bool(r.get("gold_occluded", False))
        pside = r.get("_gold_pill_side")
        ok = True

        if bg is not None and rg is not None:
            if prev_bg is not None and prev_rg is not None:
                if bg < prev_bg - 1e-6 or rg < prev_rg - 1e-6:
                    mono_viol += 1
                    ok = False
                max_jump = max(max_jump, abs(bg - prev_bg), abs(rg - prev_rg))
            if gd is None or abs((bg - rg) - gd) > 0.015:
                ok = False
            if not occ:
                if pill is not None and abs(gd - pill) > 0.155:
                    pill_mismatch += 1
                    ok = False
                elif pill is None and pside == "none" and abs(gd) > 0.555:
                    absent_large += 1
                    ok = False
            prev_bg, prev_rg = float(bg), float(rg)
        elif not occ:
            ok = False

        r["gold_check_ok"] = ok
        if ok:
            check_ok_count += 1
        if r.get("gold_second_attempt"):
            second_attempt_count += 1
        r.pop("_gold_needs_recheck", None)
        r.pop("_gold_pill_side", None)

    return {
        "live_frames": live_frames,
        "observed_frames": observed_frames,
        "occluded_frames": occluded_frames,
        "occluded_carry_forward_frames": occluded_cf,
        "occluded_prestart_null_frames": occluded_prestart,
        "second_attempt_frames": second_attempt_count,
        "windows_ocr_queried_frames": queried,
        "windows_ocr_resolved_frames": resolved,
        "monotonic_violations_remaining": mono_viol,
        "pill_mismatches_remaining": pill_mismatch,
        "pill_absent_large_diff_remaining": absent_large,
        "max_1frame_jump_k": round(max_jump, 2),
        "gold_check_ok_pct": round(100.0 * check_ok_count / max(1, live_frames), 2),
    }
