"""Stage-2 verification, flicker suppression, and linear countdown reconciliation for Top-Left Objectives."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ingame.layout import (
    BASE_H,
    BASE_W,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    TOP_LEFT_STRIP,
    TOP_OBJ_SLOT0_ICON,
    TOP_OBJ_SLOT0_TIMER,
    TOP_OBJ_SLOT1_ICON_COMPACT,
    TOP_OBJ_SLOT1_ICON_WIDE,
    TOP_OBJ_SLOT1_TIMER_COMPACT,
    TOP_OBJ_SLOT1_TIMER_WIDE,
)
from ingame.ocr_digits import DigitReader, PROFILES_DIR
from ingame.zone_top import _classify_dragon_element, _dragon_hsv_compatible

LIVE_MODES = (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)


def extract_top_left_strip_bgr(frame: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = TOP_LEFT_STRIP
    return frame[y0:y1, x0:x1].copy()


def encode_top_left_strip_png(frame_or_strip: np.ndarray) -> bytes | None:
    if frame_or_strip.shape[0] == BASE_H and frame_or_strip.shape[1] == BASE_W:
        strip = extract_top_left_strip_bgr(frame_or_strip)
    else:
        strip = frame_or_strip
    ok, enc = cv2.imencode(".png", strip)
    return enc.tobytes() if ok else None


def _ncc_unit_vec(vec: np.ndarray, patch_bgr: np.ndarray) -> float:
    g = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    g = g - g.mean()
    denom = float(np.linalg.norm(g))
    if denom < 1e-6:
        return 0.0
    return float((g / denom) @ vec)


def _crop_rel(strip: np.ndarray, abs_box: tuple[int, int, int, int]) -> np.ndarray:
    ox, oy = TOP_LEFT_STRIP[0], TOP_LEFT_STRIP[1]
    x0, y0, x1, y1 = abs_box
    return strip[y0 - oy:y1 - oy, x0 - ox:x1 - ox]


def _load_obj_tmpls(profile_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    top_t: dict[str, np.ndarray] = {}
    drag_t: dict[str, np.ndarray] = {}
    ap = profile_dir / "top_obj_anchors.npz"
    if not ap.exists():
        return top_t, drag_t
    arrs = np.load(str(ap))
    for k in arrs.files:
        if k.startswith("top_") and k.endswith("_gray"):
            nm = k[len("top_"):-len("_gray")]
            v = arrs[k].astype(np.float32).ravel()
            v = v - v.mean()
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                top_t[nm] = v / n
        elif k.startswith("drag_") and k.endswith("_gray"):
            nm = k[len("drag_"):-len("_gray")]
            v = arrs[k].astype(np.float32).ravel()
            v = v - v.mean()
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                drag_t[nm] = v / n
    return top_t, drag_t


def _recheck_strip(
    strip: np.ndarray,
    top_tmpls: dict[str, np.ndarray],
    drag_tmpls: dict[str, np.ndarray],
    reader: DigitReader,
) -> dict[str, Any] | None:
    """Re-evaluate a cached 230x54 TOP_LEFT_STRIP PNG across multiple thresholds."""
    if not top_tmpls:
        return None
    s0_crop = _crop_rel(strip, TOP_OBJ_SLOT0_ICON)
    s0_hsv = cv2.cvtColor(s0_crop, cv2.COLOR_BGR2HSV)
    s0_purp = float(((s0_hsv[:, :, 0] >= 118) & (s0_hsv[:, :, 0] <= 156) & (s0_hsv[:, :, 1] > 45) & (s0_hsv[:, :, 2] > 45)).mean())
    best_s0, best_s0_ncc = "", -1.0
    for nm, vec in top_tmpls.items():
        sc = _ncc_unit_vec(vec, s0_crop)
        if sc > best_s0_ncc:
            best_s0_ncc = sc
            best_s0 = nm
    if best_s0_ncc < 0.60 or (best_s0_ncc < 0.65 and s0_purp < 0.35):
        return None

    def _score_slot(crop: np.ndarray) -> tuple[str | None, float]:
        bel, bsc = None, -1.0
        for el, vec in drag_tmpls.items():
            sc = _ncc_unit_vec(vec, crop)
            if sc > bsc and _dragon_hsv_compatible(el, crop):
                bsc = sc
                bel = el
        return bel, bsc

    def _read_timer(crop: np.ndarray, max_sec: int) -> tuple[int | None, float]:
        best_s, best_c = None, 0.0
        for th in (170, 155, 185, 145):
            r = reader.parse_obj_timer_sec(crop, max_sec=max_sec, thresh=th)
            if r.sec is not None and r.conf > best_c:
                best_s, best_c = r.sec, r.conf
        return best_s, best_c

    def _has_w(crop: np.ndarray) -> bool:
        inner = crop[4:30, 4:47]
        if inner.size == 0:
            return False
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        return float(((hsv[:, :, 2] >= 170) & (hsv[:, :, 1] <= 55)).mean()) >= 0.04

    s1c = _crop_rel(strip, TOP_OBJ_SLOT1_ICON_COMPACT)
    s1w = _crop_rel(strip, TOP_OBJ_SLOT1_ICON_WIDE)
    c_el, c_ncc = _score_slot(s1c)
    w_el, w_ncc = _score_slot(s1w)
    s0_t = _crop_rel(strip, TOP_OBJ_SLOT0_TIMER)
    s0_sec, s0_cf = _read_timer(s0_t, 485) if _has_w(s0_t) else (None, 0.0)
    s0_valid = s0_sec is not None and s0_cf >= 0.70

    if c_ncc >= 0.66 and c_ncc > w_ncc + 0.10 and not s0_valid:
        slot1_mode = "compact"
        drag_el = c_el
    elif w_ncc >= 0.66 and w_ncc > c_ncc + 0.10:
        slot1_mode = "wide"
        drag_el = w_el
    elif s0_valid:
        slot1_mode = "wide"
        drag_el = w_el if w_ncc >= 0.58 else _classify_dragon_element(s1w)
    else:
        slot1_mode = "compact"
        drag_el = c_el if c_ncc >= 0.58 else _classify_dragon_element(s1c)

    if slot1_mode == "compact":
        top_up, top_sec = True, None
        s1_t = _crop_rel(strip, TOP_OBJ_SLOT1_TIMER_COMPACT)
    else:
        top_up, top_sec = False, s0_sec if s0_valid else None
        s1_t = _crop_rel(strip, TOP_OBJ_SLOT1_TIMER_WIDE)

    if drag_el is None:
        drag_up, drag_sec = False, None
    elif not _has_w(s1_t):
        drag_up, drag_sec = True, None
    else:
        d_sec, d_cf = _read_timer(s1_t, 420)
        if d_sec is not None and d_cf >= 0.70:
            drag_up, drag_sec = False, d_sec
        else:
            inner_g = cv2.cvtColor(s1_t[3:31, 3:48], cv2.COLOR_BGR2GRAY)
            if float((inner_g < 70).mean()) < 0.42:
                drag_up, drag_sec = True, None
            else:
                drag_up, drag_sec = False, None

    return {
        "top_obj_type": best_s0,
        "top_obj_up": bool(top_up),
        "top_obj_timer_sec": top_sec,
        "dragon_next_type": drag_el,
        "dragon_up": bool(drag_up),
        "dragon_timer_sec": drag_sec,
    }


def _suppress_short_flickers(
    rows: list[dict[str, Any]],
    indices: list[int],
    key: str,
    max_len: int = 2,
) -> int:
    """Replace 1..max_len frame runs flanked on both sides by the exact same non-None value."""
    n = len(indices)
    fixes = 0
    k = 0
    while k < n:
        v = rows[indices[k]].get(key)
        k1 = k + 1
        while k1 < n and rows[indices[k1]].get(key) == v:
            k1 += 1
        run_len = k1 - k
        if run_len <= max_len and k > 0 and k1 < n:
            vl = rows[indices[k - 1]].get(key)
            vr = rows[indices[k1]].get(key)
            if vl is not None and vl == vr and vl != v:
                dt = float(rows[indices[k1]]["t_sec"]) - float(rows[indices[k - 1]]["t_sec"])
                if dt <= 1.2:
                    for kk in range(k, k1):
                        rows[indices[kk]][key] = vl
                        rows[indices[kk]]["obj_timers_second_attempt"] = True
                        fixes += 1
        k = k1
    return fixes


def _reconcile_countdown(
    rows: list[dict[str, Any]],
    live_indices: list[int],
    type_key: str,
    up_key: str,
    timer_key: str,
    max_sec: int,
) -> tuple[int, int]:
    """Fit linear spawn_t = median(t_i + timer_i) per unbroken countdown segment and repair glitches.

    Returns (repaired_frames, remaining_violations).
    """
    repaired = 0
    # Split live_indices into segments where same type and NOT up (allowing brief occluded gaps <= 5s)
    segments: list[list[int]] = []
    cur_seg: list[int] = []
    cur_type: Any = None
    last_obs_t: float | None = None
    last_obs_val: int | None = None

    for idx in live_indices:
        r = rows[idx]
        t_s = float(r["t_sec"])
        occ = bool(r.get("obj_timers_occluded", False))
        tp = r.get(type_key)
        is_up = bool(r.get(up_key, False))
        raw_v = r.get(timer_key)
        v = int(raw_v) if raw_v is not None and not (isinstance(raw_v, float) and np.isnan(raw_v)) else None

        if occ:
            if cur_seg and last_obs_t is not None and (t_s - last_obs_t) <= 5.0:
                cur_seg.append(idx)
            else:
                if cur_seg:
                    segments.append(cur_seg)
                    cur_seg = []
                    cur_type = None
                    last_obs_t = None
                    last_obs_val = None
            continue

        if tp is None or is_up:
            if cur_seg:
                segments.append(cur_seg)
                cur_seg = []
                cur_type = None
                last_obs_t = None
                last_obs_val = None
            continue

        # Break segment on type change or upward jump > 15s (objective killed & new respawn timer started!)
        if cur_seg and (
            tp != cur_type
            or (last_obs_val is not None and v is not None and (v - last_obs_val) > 15)
            or (last_obs_t is not None and (t_s - last_obs_t) > 90.0)
        ):
            segments.append(cur_seg)
            cur_seg = []

        if not cur_seg:
            cur_type = tp
        cur_seg.append(idx)
        last_obs_t = t_s
        if v is not None:
            last_obs_val = v

    if cur_seg:
        segments.append(cur_seg)

    # Also bridge two adjacent same-type non-occluded segments separated by a replay/non-live gap <= 90s
    # where the expected spawn_t matches within +-2.5s!
    def _seg_anchor(seg: list[int]) -> tuple[float | None, int]:
        vals = []
        for idx in seg:
            r = rows[idx]
            if r.get("obj_timers_occluded", False):
                continue
            rv = r.get(timer_key)
            if rv is not None and not (isinstance(rv, float) and np.isnan(rv)):
                iv = int(rv)
                if 0 <= iv <= max_sec:
                    vals.append(float(r["t_sec"]) + iv)
        if not vals:
            return None, 0
        return float(np.median(vals)), len(vals)

    for seg in segments:
        spawn_t, n_obs = _seg_anchor(seg)
        if spawn_t is None or n_obs < 5:
            continue
        for idx in seg:
            r = rows[idx]
            t_s = float(r["t_sec"])
            pred = int(round(spawn_t - t_s))
            if pred < 0:
                pred = 0
            elif pred > max_sec:
                pred = max_sec
            raw_v = r.get(timer_key)
            cur_v = int(raw_v) if raw_v is not None and not (isinstance(raw_v, float) and np.isnan(raw_v)) else None
            if r.get("obj_timers_occluded", False):
                # Fill short occluded gap inside an unbroken countdown
                r[type_key] = rows[seg[0]].get(type_key) if rows[seg[0]].get(type_key) is not None else r.get(type_key)
                r[up_key] = False
                r[timer_key] = pred
                r["obj_timers_second_attempt"] = True
                r["obj_timers_check_ok"] = True
                repaired += 1
            elif cur_v is None or abs(cur_v - pred) >= 1:
                r[timer_key] = pred
                r["obj_timers_second_attempt"] = True
                r["obj_timers_check_ok"] = True
                repaired += 1
            else:
                r["obj_timers_check_ok"] = True

    # Count remaining upward violations inside continuous observed same-type countdowns
    violations = 0
    prev_t: float | None = None
    prev_v: int | None = None
    prev_tp: Any = None
    for idx in live_indices:
        r = rows[idx]
        if r.get("obj_timers_occluded", False) or bool(r.get(up_key, False)):
            prev_t, prev_v, prev_tp = None, None, None
            continue
        tp = r.get(type_key)
        rv = r.get(timer_key)
        v = int(rv) if rv is not None and not (isinstance(rv, float) and np.isnan(rv)) else None
        t_s = float(r["t_sec"])
        if v is None or not (0 <= v <= max_sec):
            violations += 1
            prev_t, prev_v, prev_tp = None, None, None
            continue
        if prev_t is not None and prev_v is not None and tp == prev_tp and (t_s - prev_t) <= 0.5:
            # Allow large upward reset (> 15s) representing a new objective death cycle
            if 1 <= (v - prev_v) <= 15:
                violations += 1
                r["obj_timers_check_ok"] = False
        prev_t, prev_v, prev_tp = t_s, v, tp

    return repaired, violations


def _sync_convenience_fields(r: dict[str, Any]) -> None:
    tp = r.get("top_obj_type")
    t_up = bool(r.get("top_obj_up", False))
    t_sec = r.get("top_obj_timer_sec")
    t_sec_i = int(t_sec) if t_sec is not None and not (isinstance(t_sec, float) and np.isnan(t_sec)) else None

    dt = r.get("dragon_next_type")
    d_up = bool(r.get("dragon_up", False))
    d_sec = r.get("dragon_timer_sec")
    d_sec_i = int(d_sec) if d_sec is not None and not (isinstance(d_sec, float) and np.isnan(d_sec)) else None

    r["baron_up"] = bool(tp == "baron" and t_up)
    r["baron_respawn_sec"] = t_sec_i if (tp == "baron" and not t_up) else None
    r["elder_up"] = bool(dt == "elder" and d_up)
    r["elder_respawn_sec"] = d_sec_i if (dt == "elder" and not d_up) else None


def reconcile_and_verify_objectives(
    rows: list[dict[str, Any]],
    top_left_crop_cache: dict[float, bytes],
    reader: DigitReader,
    profile_dir: Path = PROFILES_DIR,
) -> dict[str, Any]:
    """Reconcile top-left objective icons & respawn timers with Stage-2 crop checks + linear fits."""
    top_tmpls, drag_tmpls = _load_obj_tmpls(profile_dir)
    live_indices = [i for i, r in enumerate(rows) if r.get("hud_mode") in LIVE_MODES]

    # 1. Strict null enforcement on non-live rows
    for r in rows:
        if r.get("hud_mode") not in LIVE_MODES:
            r["top_obj_type"] = None
            r["top_obj_up"] = None
            r["top_obj_timer_sec"] = None
            r["dragon_next_type"] = None
            r["dragon_up"] = None
            r["dragon_timer_sec"] = None
            r["baron_up"] = None
            r["baron_respawn_sec"] = None
            r["elder_up"] = None
            r["elder_respawn_sec"] = None
            r["obj_timers_occluded"] = None
            r["obj_timers_second_attempt"] = None
            r["obj_timers_check_ok"] = None

    if not live_indices:
        return {
            "live_frames": 0,
            "observed_frames": 0,
            "occluded_frames": 0,
            "stage2_rechecked_crops": 0,
            "stage2_resolved_frames": 0,
            "flickers_fixed": 0,
            "countdown_repaired_frames": 0,
            "countdown_violations_remaining": 0,
            "baron_respawn_frames": 0,
            "elder_respawn_frames": 0,
            "obj_timers_check_ok_pct": 100.0,
        }

    # 2. Re-check cached TOP_LEFT_STRIP crops on flagged rows
    t_to_idx = {round(float(rows[i]["t_sec"]), 3): i for i in live_indices}
    rechecked = 0
    resolved_crops = 0
    for ts_key, png_b in top_left_crop_cache.items():
        idx = t_to_idx.get(round(float(ts_key), 3))
        if idx is None:
            continue
        r = rows[idx]
        if not r.get("_obj_needs_recheck") and not r.get("obj_timers_occluded"):
            continue
        arr = np.frombuffer(png_b, dtype=np.uint8)
        strip = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if strip is None:
            continue
        rechecked += 1
        res = _recheck_strip(strip, top_tmpls, drag_tmpls, reader)
        if res is not None:
            r.update(res)
            r["obj_timers_occluded"] = False
            r["obj_timers_second_attempt"] = True
            r["obj_timers_check_ok"] = True
            resolved_crops += 1

    # 3. Suppress 1-2 frame flickers on observed frames
    obs_indices = [i for i in live_indices if not bool(rows[i].get("obj_timers_occluded", False))]
    flickers = 0
    flickers += _suppress_short_flickers(rows, obs_indices, "top_obj_type", max_len=2)
    flickers += _suppress_short_flickers(rows, obs_indices, "dragon_next_type", max_len=2)
    flickers += _suppress_short_flickers(rows, obs_indices, "top_obj_up", max_len=3)
    flickers += _suppress_short_flickers(rows, obs_indices, "dragon_up", max_len=3)

    # Clear bogus timer when up=True after flicker suppression
    for i in obs_indices:
        if rows[i].get("top_obj_up"):
            rows[i]["top_obj_timer_sec"] = None
        if rows[i].get("dragon_up"):
            rows[i]["dragon_timer_sec"] = None

    # 4. Linear countdown reconciliation on both Top Pit & Dragon Pit
    rep_top, viol_top = _reconcile_countdown(rows, live_indices, "top_obj_type", "top_obj_up", "top_obj_timer_sec", max_sec=485)
    rep_drag, viol_drag = _reconcile_countdown(rows, live_indices, "dragon_next_type", "dragon_up", "dragon_timer_sec", max_sec=420)

    # 5. Re-sync convenience columns & final check_ok
    bad_rows = 0
    obs_after = 0
    occ_after = 0
    baron_resp_f = 0
    elder_resp_f = 0
    for i in live_indices:
        r = rows[i]
        _sync_convenience_fields(r)
        if r.get("obj_timers_occluded", False):
            occ_after += 1
            r["obj_timers_check_ok"] = True
            continue
        obs_after += 1
        # Check consistency: non-None types, and if not up then valid timer
        ok = (
            r.get("top_obj_type") is not None
            and r.get("dragon_next_type") is not None
            and (bool(r.get("top_obj_up")) or r.get("top_obj_timer_sec") is not None)
            and (bool(r.get("dragon_up")) or r.get("dragon_timer_sec") is not None)
            and r.get("obj_timers_check_ok", True) is not False
        )
        r["obj_timers_check_ok"] = bool(ok)
        if not ok:
            bad_rows += 1
        if r.get("baron_respawn_sec") is not None:
            baron_resp_f += 1
        if r.get("elder_respawn_sec") is not None:
            elder_resp_f += 1

    ok_pct = round(100.0 * (len(live_indices) - bad_rows) / max(1, len(live_indices)), 2)
    return {
        "live_frames": len(live_indices),
        "observed_frames": obs_after,
        "occluded_frames": occ_after,
        "stage2_rechecked_crops": rechecked,
        "stage2_resolved_frames": resolved_crops,
        "flickers_fixed": flickers,
        "countdown_repaired_frames": rep_top + rep_drag,
        "countdown_violations_remaining": viol_top + viol_drag,
        "baron_respawn_frames": baron_resp_f,
        "elder_respawn_frames": elder_resp_f,
        "obj_timers_check_ok_pct": ok_pct,
    }
