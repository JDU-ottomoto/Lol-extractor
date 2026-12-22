"""Stage-2 transition verification & full-game monotonic reconciliation for top-HUD tower counts (0..11)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ingame.layout import (
    BASE_H,
    BASE_W,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    TOP_ROIS,
    TOP_TOWER_ANCHOR_ROIS,
    TOP_TOWER_LEFT_STRIP,
    TOP_TOWER_RIGHT_STRIP,
)
from ingame.ocr_digits import DigitReader
from ingame.zone_top import _ncc_unit


def encode_tower_strip_png(frame: np.ndarray) -> bytes | None:
    """Encode 132x44 side-by-side (left_icon+blue_towers | red_towers+right_icon) strip as PNG."""
    lx0, ly0, lx1, ly1 = TOP_TOWER_LEFT_STRIP
    rx0, ry0, rx1, ry1 = TOP_TOWER_RIGHT_STRIP
    strip = np.hstack([frame[ly0:ly1, lx0:lx1], frame[ry0:ry1, rx0:rx1]])
    ok, enc = cv2.imencode(".png", strip)
    return enc.tobytes() if ok else None


def _load_tower_anchor_vecs(profile_dir: Path) -> dict[str, np.ndarray]:
    vecs: dict[str, np.ndarray] = {}
    ap = profile_dir / "top_tower_anchors.npz"
    if not ap.exists():
        return vecs
    arrs = np.load(str(ap))
    for k in ("blue_tower_icon", "red_tower_icon"):
        if k in arrs:
            v = arrs[k].astype(np.float32).ravel()
            v = v - v.mean()
            norm = float(np.linalg.norm(v))
            if norm > 1e-6:
                vecs[k] = v / norm
    return vecs


def _slice_left(strip: np.ndarray, abs_box: tuple[int, int, int, int]) -> np.ndarray:
    ox, oy = TOP_TOWER_LEFT_STRIP[0], TOP_TOWER_LEFT_STRIP[1]
    x0, y0, x1, y1 = abs_box
    return strip[y0 - oy:y1 - oy, x0 - ox:x1 - ox]


def _slice_right(strip: np.ndarray, abs_box: tuple[int, int, int, int]) -> np.ndarray:
    ox, oy = TOP_TOWER_RIGHT_STRIP[0], TOP_TOWER_RIGHT_STRIP[1]
    lw = TOP_TOWER_LEFT_STRIP[2] - TOP_TOWER_LEFT_STRIP[0]
    x0, y0, x1, y1 = abs_box
    return strip[y0 - oy:y1 - oy, lw + (x0 - ox):lw + (x1 - ox)]


def _is_tower_strip_visible(strip: np.ndarray, anchor_vecs: dict[str, np.ndarray]) -> bool:
    if "blue_tower_icon" not in anchor_vecs or "red_tower_icon" not in anchor_vecs:
        return True
    b_ncc = _ncc_unit(anchor_vecs["blue_tower_icon"], _slice_left(strip, TOP_TOWER_ANCHOR_ROIS["blue_tower_icon"]))
    r_ncc = _ncc_unit(anchor_vecs["red_tower_icon"], _slice_right(strip, TOP_TOWER_ANCHOR_ROIS["red_tower_icon"]))
    return min(b_ncc, r_ncc) >= 0.72


def _grab_tower_strip_ffmpeg(video_path: Path, t_sec: float) -> np.ndarray | None:
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, t_sec):.3f}",
        "-i", str(video_path), "-frames:v", "1",
        "-vf", f"scale={BASE_W}:{BASE_H}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=15)
        expected = BASE_W * BASE_H * 3
        if res.returncode != 0 or len(res.stdout) < expected:
            return None
        frame = np.frombuffer(res.stdout[:expected], dtype=np.uint8).reshape((BASE_H, BASE_W, 3))
        lx0, ly0, lx1, ly1 = TOP_TOWER_LEFT_STRIP
        rx0, ry0, rx1, ry1 = TOP_TOWER_RIGHT_STRIP
        return np.hstack([frame[ly0:ly1, lx0:lx1], frame[ry0:ry1, rx0:rx1]]).copy()
    except Exception:
        return None


def _consensus_tower_count(reader: DigitReader, crop: np.ndarray) -> int | None:
    votes: dict[int, int] = {}
    hq_votes: dict[int, int] = {}
    for th in (150, 165, 180, 195):
        tr = reader.parse_top_tower_count(crop, thresh=th)
        if tr.val is not None and 0 <= tr.val <= 11:
            votes[tr.val] = votes.get(tr.val, 0) + 1
            if tr.conf >= 0.78:
                hq_votes[tr.val] = hq_votes.get(tr.val, 0) + 1
    if hq_votes:
        top_v, top_c = max(hq_votes.items(), key=lambda kv: kv[1])
        if top_c >= 2:
            return top_v
    if votes:
        top_v, top_c = max(votes.items(), key=lambda kv: kv[1])
        if top_c >= 3:
            return top_v
    return None


def _group_spans(indices: list[int], max_gap: int = 4) -> list[list[int]]:
    if not indices:
        return []
    spans: list[list[int]] = [[indices[0]]]
    for idx in indices[1:]:
        if idx - spans[-1][-1] <= max_gap:
            spans[-1].append(idx)
        else:
            spans.append([idx])
    return spans


def scan_tower_targets(
    rows: list[dict[str, Any]],
    chunk_start_indices: list[int],
) -> tuple[list[int], list[list[int]]]:
    """Select every tower transition (before/at/+0.5s after), anomalies, chunk seams & ~120s anchors."""
    live_obs = [
        i for i, r in enumerate(rows)
        if r.get("hud_mode") in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)
        and not r.get("towers_occluded", False)
    ]
    flagged: set[int] = set()
    targets: set[int] = set()
    prev_k: int | None = None

    for k, i in enumerate(live_obs):
        r = rows[i]
        bt, rt = r.get("blue_towers"), r.get("red_towers")
        bad = bool(r.get("_towers_needs_recheck", False))
        if bt is None or rt is None:
            bad = True
        else:
            if not (0 <= int(bt) <= 11) or not (0 <= int(rt) <= 11):
                bad = True
            if prev_k is not None:
                pr = rows[live_obs[prev_k]]
                pbt, prt = pr.get("blue_towers"), pr.get("red_towers")
                if pbt is not None and prt is not None:
                    ibt, irt, ipbt, iprt = int(bt), int(rt), int(pbt), int(prt)
                    if ibt < ipbt or irt < iprt or (ibt - ipbt) > 1 or (irt - iprt) > 1:
                        bad = True
                    # Audit 100% of transitions (before, at, and +0.5s after)!
                    if ibt != ipbt or irt != iprt:
                        targets.add(live_obs[prev_k])
                        targets.add(i)
                        targets.add(live_obs[min(len(live_obs) - 1, k + 5)])
        if bad:
            flagged.add(i)
        if bt is not None and rt is not None:
            prev_k = k

    spans = _group_spans(sorted(flagged), max_gap=4)
    for sp in spans:
        targets.add(sp[0])
        targets.add(sp[-1])
        targets.add(sp[len(sp) // 2])
        if len(sp) > 10:
            for j in range(10, len(sp) - 1, 10):
                targets.add(sp[j])

    for cs in chunk_start_indices:
        for i in live_obs:
            if i >= cs:
                targets.add(i)
                break

    if live_obs:
        last_t = float(rows[live_obs[0]]["t_sec"]) - 200.0
        for i in live_obs:
            t = float(rows[i]["t_sec"])
            if t - last_t >= 120.0:
                targets.add(i)
                last_t = t

    return sorted(targets), spans


def _verify_tower_indices(
    rows: list[dict[str, Any]],
    video_path: Path,
    target_indices: list[int],
    crop_cache: dict[int, bytes],
    anchor_vecs: dict[str, np.ndarray],
    reader: DigitReader,
) -> tuple[int, dict[int, tuple[int, int]]]:
    verified: dict[int, tuple[int, int]] = {}
    queried = 0
    for idx in target_indices:
        if idx in crop_cache:
            arr = np.frombuffer(crop_cache[idx], dtype=np.uint8)
            strip = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        else:
            strip = _grab_tower_strip_ffmpeg(video_path, float(rows[idx]["t_sec"]))
        if strip is None or strip.size == 0:
            continue
        queried += 1
        if not _is_tower_strip_visible(strip, anchor_vecs):
            rows[idx]["towers_occluded"] = True
            rows[idx]["_towers_needs_recheck"] = False
            continue
        bt_c = _slice_left(strip, TOP_ROIS["blue_towers"])
        rt_c = _slice_right(strip, TOP_ROIS["red_towers"])
        bt_v = _consensus_tower_count(reader, bt_c)
        rt_v = _consensus_tower_count(reader, rt_c)
        if bt_v is not None and rt_v is not None:
            verified[idx] = (bt_v, rt_v)
    return queried, verified


def reconcile_and_verify_towers(
    rows: list[dict[str, Any]],
    video_path: Path,
    chunk_start_indices: list[int],
    crop_cache: dict[int, bytes],
    reader: DigitReader | None = None,
) -> dict[str, Any]:
    """Run Stage-2 transition verification, anchor-bounded monotonic reconciliation & QA for towers."""
    if not rows:
        return {}
    if reader is None:
        reader = DigitReader()
    anchor_vecs = _load_tower_anchor_vecs(reader.profile_dir)

    target_indices, _spans = scan_tower_targets(rows, chunk_start_indices)
    queried, verified = _verify_tower_indices(rows, video_path, target_indices, crop_cache, anchor_vecs, reader)

    # Probe between anchors if any verified value disagrees with Stage 1
    extra: set[int] = set()
    ver_sorted = sorted(verified.keys())
    for k, vi in enumerate(ver_sorted):
        vbt, vrt = verified[vi]
        r = rows[vi]
        if r.get("blue_towers") != vbt or r.get("red_towers") != vrt:
            lo = ver_sorted[k - 1] if k > 0 else max(0, vi - 600)
            hi = ver_sorted[k + 1] if k + 1 < len(ver_sorted) else min(len(rows) - 1, vi + 600)
            for j in range(lo, hi + 1, 200):
                if j not in verified and rows[j].get("hud_mode") in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT) and not rows[j].get("towers_occluded", False):
                    extra.add(j)
    if extra:
        q2, v2 = _verify_tower_indices(rows, video_path, sorted(extra), crop_cache, anchor_vecs, reader)
        queried += q2
        verified.update(v2)

    # Apply verified values
    resolved = 0
    for idx, (vbt, vrt) in verified.items():
        r = rows[idx]
        changed = (r.get("blue_towers") != vbt) or (r.get("red_towers") != vrt)
        r["blue_towers"] = vbt
        r["red_towers"] = vrt
        if changed or r.get("_towers_needs_recheck"):
            r["towers_second_attempt"] = True
            resolved += 1
        r["_towers_needs_recheck"] = False

    # Anchor-bounded monotonic lock across verified anchor intervals
    ver_sorted = sorted(verified.keys())
    for a0, a1 in zip(ver_sorted[:-1], ver_sorted[1:]):
        b0, r0 = verified[a0]
        b1, r1 = verified[a1]
        if b1 < b0:
            b1 = b0
        if r1 < r0:
            r1 = r0
        for idx in range(a0 + 1, a1):
            r = rows[idx]
            if r.get("towers_occluded", False) or r.get("hud_mode") not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
                continue
            repaired = False
            bt = r.get("blue_towers")
            if b0 == b1:
                if bt != b0:
                    r["blue_towers"] = b0
                    repaired = True
            elif bt is None or bt < b0 or bt > b1:
                r["blue_towers"] = b0 if (bt is None or bt < b0) else b1
                repaired = True
            rt = r.get("red_towers")
            if r0 == r1:
                if rt != r0:
                    r["red_towers"] = r0
                    repaired = True
            elif rt is None or rt < r0 or rt > r1:
                r["red_towers"] = r0 if (rt is None or rt < r0) else r1
                repaired = True
            if repaired:
                r["towers_second_attempt"] = True
                r["_towers_needs_recheck"] = False

    # Outlier-safe full-game monotonic reconciliation (NO blind cummax!)
    live_obs = [
        i for i, r in enumerate(rows)
        if r.get("hud_mode") in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)
        and not r.get("towers_occluded", False)
    ]
    for col in ("blue_towers", "red_towers"):
        vals = [rows[i].get(col) for i in live_obs]
        n = len(vals)
        # 1. Early spurious high values contradicted by first sustained run
        for pos in range(min(20, n)):
            if live_obs[pos] in verified or vals[pos] is None:
                continue
            fut = [int(vals[j]) for j in range(pos + 1, min(n, pos + 16)) if vals[j] is not None]
            if len(fut) >= 4 and int(vals[pos]) > float(np.median(fut)):
                rep = int(round(float(np.median(fut))))
                vals[pos] = rep
                rows[live_obs[pos]][col] = rep
                rows[live_obs[pos]]["towers_second_attempt"] = True
        # 2. Sustained-future upward spike rejection
        last_clean: int | None = None
        for pos in range(n):
            v = vals[pos]
            if v is None:
                continue
            iv = int(v)
            if last_clean is not None and iv > last_clean and live_obs[pos] not in verified:
                fut = [int(vals[j]) for j in range(pos + 1, min(n, pos + 16)) if vals[j] is not None]
                if len(fut) >= 5 and iv > float(np.median(fut)):
                    vals[pos] = last_clean
                    rows[live_obs[pos]][col] = last_clean
                    rows[live_obs[pos]]["towers_second_attempt"] = True
                    iv = last_clean
            if 0 <= iv <= 11 and (last_clean is None or iv - last_clean <= 3):
                last_clean = iv
        # 3. Strict monotonic non-decreasing pass (0..11)
        prev_v: int | None = None
        for pos in range(n):
            v = vals[pos]
            if v is None:
                if prev_v is not None:
                    vals[pos] = prev_v
                    rows[live_obs[pos]][col] = prev_v
                    rows[live_obs[pos]]["towers_second_attempt"] = True
                continue
            iv = max(0, min(11, int(v)))
            if prev_v is not None and iv < prev_v:
                iv = prev_v
                rows[live_obs[pos]]["towers_second_attempt"] = True
            vals[pos] = iv
            rows[live_obs[pos]][col] = iv
            prev_v = iv

    # Short-overlay carry-forward & non-live nulling
    last_valid: tuple[int, int] | None = None
    live_frames = 0
    observed_frames = 0
    occluded_frames = 0
    occluded_cf = 0
    occluded_prestart = 0

    for r in rows:
        mode = r.get("hud_mode")
        if mode in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
            live_frames += 1
            if r.get("towers_occluded", False):
                occluded_frames += 1
                if last_valid is not None:
                    r["blue_towers"], r["red_towers"] = last_valid
                    occluded_cf += 1
                else:
                    r["blue_towers"] = None
                    r["red_towers"] = None
                    occluded_prestart += 1
            else:
                observed_frames += 1
                bt, rt = r.get("blue_towers"), r.get("red_towers")
                if bt is not None and rt is not None:
                    last_valid = (int(bt), int(rt))
        else:
            r["blue_towers"] = None
            r["red_towers"] = None
            r["towers_occluded"] = None
            r["towers_second_attempt"] = None
            r["towers_check_ok"] = None

    # Final invariant audit & QA stats
    mono_viol = 0
    out_of_range = 0
    check_ok_count = 0
    second_attempt_count = 0
    trans_b = 0
    trans_r = 0
    prev_bt: int | None = None
    prev_rt: int | None = None

    for r in rows:
        mode = r.get("hud_mode")
        if mode not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
            r.pop("_towers_needs_recheck", None)
            r.pop("_towers_changed", None)
            continue
        bt, rt = r.get("blue_towers"), r.get("red_towers")
        occ = bool(r.get("towers_occluded", False))
        ok = True
        if bt is not None and rt is not None:
            ibt, irt = int(bt), int(rt)
            if not (0 <= ibt <= 11) or not (0 <= irt <= 11):
                out_of_range += 1
                ok = False
            if prev_bt is not None and prev_rt is not None:
                if ibt < prev_bt or irt < prev_rt:
                    mono_viol += 1
                    ok = False
                if ibt > prev_bt:
                    trans_b += 1
                if irt > prev_rt:
                    trans_r += 1
            prev_bt, prev_rt = ibt, irt
        elif not occ:
            ok = False

        r["towers_check_ok"] = ok
        if ok:
            check_ok_count += 1
        if r.get("towers_second_attempt"):
            second_attempt_count += 1
        r.pop("_towers_needs_recheck", None)
        r.pop("_towers_changed", None)

    return {
        "live_frames": live_frames,
        "observed_frames": observed_frames,
        "occluded_frames": occluded_frames,
        "occluded_carry_forward_frames": occluded_cf,
        "occluded_prestart_null_frames": occluded_prestart,
        "second_attempt_frames": second_attempt_count,
        "stage2_verified_frames": queried,
        "stage2_resolved_frames": resolved,
        "transitions_blue": trans_b,
        "transitions_red": trans_r,
        "final_blue_towers": prev_bt,
        "final_red_towers": prev_rt,
        "monotonic_violations_remaining": mono_viol,
        "out_of_range_remaining": out_of_range,
        "towers_check_ok_pct": round(100.0 * check_ok_count / max(1, live_frames), 2),
    }
