"""Stage-2 verification, normal->stacked bridging, countdown reconciliation & event builder for Active Elder Buff."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from analyze_draft import fmt_hms
from ingame.baron_reconcile import _compute_clock_offset, _nearest_game_clock, _norm_side
from ingame.layout import (
    BASE_H,
    BASE_W,
    ELDER_PROG_BAR_ROIS,
    ELDER_SEARCH_ROIS,
    ELDER_STACKED_BAR_ROIS,
    ELDER_STACKED_SEARCH_ROIS,
    ELDER_TIMER_ROIS,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    TOP_ELDER_LEFT_STRIP,
    TOP_ELDER_RIGHT_STRIP,
)
from ingame.ocr_digits import DigitReader, PROFILES_DIR

ELDER_NORM_NCC_THRESH = 0.78
ELDER_STK_NCC_THRESH = 0.80
ELDER_CYAN_THRESH = 0.55
ELDER_PEEK_BAR_THRESH = 0.02
ELDER_PEEK_EDGE_THRESH = 0.40
ELDER_MAX_BUFF_SEC = 150


def extract_elder_strip_bgr(frame: np.ndarray) -> np.ndarray:
    """Extract 360x100 side-by-side (left_elder | right_elder) BGR strip covering normal + stacked cards."""
    lx0, ly0, lx1, ly1 = TOP_ELDER_LEFT_STRIP
    rx0, ry0, rx1, ry1 = TOP_ELDER_RIGHT_STRIP
    return np.hstack([frame[ly0:ly1, lx0:lx1], frame[ry0:ry1, rx0:rx1]]).copy()


def encode_elder_strip_png(frame_or_strip: np.ndarray) -> bytes | None:
    if frame_or_strip.shape[0] == BASE_H and frame_or_strip.shape[1] == BASE_W:
        strip = extract_elder_strip_bgr(frame_or_strip)
    else:
        strip = frame_or_strip
    ok, enc = cv2.imencode(".png", strip)
    return enc.tobytes() if ok else None


def _load_elder_tmpls(profile_dir: Path = PROFILES_DIR) -> tuple[np.ndarray | None, np.ndarray | None]:
    ap = profile_dir / "top_obj_anchors.npz"
    if not ap.exists():
        return None, None
    arrs = np.load(str(ap))
    norm = arrs["elder_buff_icon_gray"].astype(np.uint8) if "elder_buff_icon_gray" in arrs else None
    stk = arrs["elder_stacked_icon_gray"].astype(np.uint8) if "elder_stacked_icon_gray" in arrs else None
    return norm, stk


def _grab_elder_strip_ffmpeg(video_path: Path, t_sec: float) -> np.ndarray | None:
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
        return extract_elder_strip_bgr(frame)
    except Exception:
        return None


def eval_elder_strip(
    strip_bgr: np.ndarray,
    tmpl_norm: np.ndarray | None,
    tmpl_stk: np.ndarray | None,
    reader: DigitReader,
) -> tuple[str | None, bool, int | None, float, float, float, float, float]:
    """Evaluate a 360x100 Elder strip -> (active_side, is_stacked, buff_sec, best_ncc, blue_bar_c, red_bar_c, blue_edge, red_edge)."""
    lw = TOP_ELDER_LEFT_STRIP[2] - TOP_ELDER_LEFT_STRIP[0]

    def _eval_half(side: str, x_off: int, ox: int, oy: int) -> tuple[bool, bool, float, float, float, np.ndarray | None]:
        best_bar = 0.0
        edge_c = 0.0
        norm_mx = 0.0
        if tmpl_norm is not None:
            sx0, sy0, sx1, sy1 = ELDER_SEARCH_ROIS[side]
            roi = strip_bgr[sy0 - oy:sy1 - oy, x_off + (sx0 - ox):x_off + (sx1 - ox)]
            roi_g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            th, tw = tmpl_norm.shape[:2]
            res = cv2.matchTemplate(roi_g, tmpl_norm, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            lx, ly = int(loc[0]), int(loc[1])
            patch = roi[ly:ly + th, lx:lx + tw]
            phsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            cyan = float(((phsv[:, :, 0] >= 78) & (phsv[:, :, 0] <= 105) & (phsv[:, :, 1] > 70) & (phsv[:, :, 2] > 50)).mean())
            bx0, by0, bx1, by1 = ELDER_PROG_BAR_ROIS[side]
            bhsv = cv2.cvtColor(strip_bgr[by0 - oy:by1 - oy, x_off + (bx0 - ox):x_off + (bx1 - ox)], cv2.COLOR_BGR2HSV)
            cmask = (bhsv[:, :, 0] >= 80) & (bhsv[:, :, 0] <= 102) & (bhsv[:, :, 1] > 110) & (bhsv[:, :, 2] > 130)
            bar_c = float((cmask.sum(axis=0) >= 2).mean())
            solid_cm = (bhsv[:, :, 0] >= 82) & (bhsv[:, :, 0] <= 98) & (bhsv[:, :, 1] > 180) & (bhsv[:, :, 2] > 190)
            edge_sub = solid_cm[:, -10:] if side == "blue" else solid_cm[:, :10]
            edge_c = float((edge_sub.sum(axis=0) >= 5).mean())
            best_bar = max(best_bar, bar_c)
            norm_mx = float(mx)
            if float(mx) >= ELDER_NORM_NCC_THRESH and cyan >= ELDER_CYAN_THRESH:
                tx0, ty0, tx1, ty1 = ELDER_TIMER_ROIS[side]
                tcrop = strip_bgr[ty0 - oy:ty1 - oy, x_off + (tx0 - ox):x_off + (tx1 - ox)]
                return True, False, float(mx), bar_c, edge_c, tcrop
        if tmpl_stk is not None:
            sx0, sy0, sx1, sy1 = ELDER_STACKED_SEARCH_ROIS[side]
            roi = strip_bgr[sy0 - oy:sy1 - oy, x_off + (sx0 - ox):x_off + (sx1 - ox)]
            roi_g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            th, tw = tmpl_stk.shape[:2]
            res = cv2.matchTemplate(roi_g, tmpl_stk, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            lx, ly = int(loc[0]), int(loc[1])
            patch = roi[ly:ly + th, lx:lx + tw]
            phsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            cyan = float(((phsv[:, :, 0] >= 78) & (phsv[:, :, 0] <= 105) & (phsv[:, :, 1] > 70) & (phsv[:, :, 2] > 50)).mean())
            bx0, by0, bx1, by1 = ELDER_STACKED_BAR_ROIS[side]
            bhsv = cv2.cvtColor(strip_bgr[by0 - oy:by1 - oy, x_off + (bx0 - ox):x_off + (bx1 - ox)], cv2.COLOR_BGR2HSV)
            cmask = (bhsv[:, :, 0] >= 80) & (bhsv[:, :, 0] <= 102) & (bhsv[:, :, 1] > 110) & (bhsv[:, :, 2] > 130)
            bar_c = float((cmask.sum(axis=0) >= 2).mean())
            best_bar = max(best_bar, bar_c)
            if float(mx) >= ELDER_STK_NCC_THRESH and cyan >= ELDER_CYAN_THRESH:
                return True, True, float(mx), bar_c, edge_c, None
            return False, False, max(norm_mx, float(mx)), best_bar, edge_c, None
        return False, False, norm_mx, best_bar, edge_c, None

    b_hit, b_stk, b_ncc, b_bar, b_edge, b_tc = _eval_half("blue", 0, TOP_ELDER_LEFT_STRIP[0], TOP_ELDER_LEFT_STRIP[1])
    r_hit, r_stk, r_ncc, r_bar, r_edge, r_tc = _eval_half("red", lw, TOP_ELDER_RIGHT_STRIP[0], TOP_ELDER_RIGHT_STRIP[1])

    if b_hit and r_hit:
        active = "blue" if b_ncc >= r_ncc else "red"
    elif b_hit:
        active = "blue"
    elif r_hit:
        active = "red"
    else:
        active = None

    if active == "blue":
        is_stk, best_ncc, tcrop = b_stk, b_ncc, b_tc
    elif active == "red":
        is_stk, best_ncc, tcrop = r_stk, r_ncc, r_tc
    else:
        is_stk, best_ncc, tcrop = False, max(b_ncc, r_ncc), None

    buff_sec: int | None = None
    if active is not None and not is_stk and tcrop is not None:
        for th in (170, 155, 185):
            tr = reader.parse_obj_timer_sec(tcrop, max_sec=155, thresh=th)
            if tr.sec is not None and tr.conf >= 0.72:
                buff_sec = tr.sec
                break

    return active, bool(active is not None and is_stk), buff_sec, round(best_ncc, 4), round(b_bar, 4), round(r_bar, 4), round(b_edge, 4), round(r_edge, 4)


def _r_is_occ(row: dict[str, Any]) -> bool:
    return bool(row.get("elder_occluded", False))


def reconcile_and_verify_elder(
    rows: list[dict[str, Any]],
    video_path: Path,
    chunk_start_indices: list[int],
    elder_crop_cache: dict[int, bytes],
    reader: DigitReader,
    profile_dir: Path = PROFILES_DIR,
) -> dict[str, Any]:
    """Verify transitions, debounce, bridge replays & normal->stacked, reconcile Elder buff timer."""
    live_modes = (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)
    live_indices = [i for i, r in enumerate(rows) if r.get("hud_mode") in live_modes]
    live_obs = [i for i in live_indices if not _r_is_occ(rows[i])]
    occ_indices = [i for i in live_indices if _r_is_occ(rows[i])]

    tmpl_norm, tmpl_stk = _load_elder_tmpls(profile_dir)
    if (tmpl_norm is None and tmpl_stk is None) or not live_obs:
        return {
            "live_frames": len(live_indices),
            "observed_frames": len(live_obs),
            "occluded_frames": len(occ_indices),
            "elder_active_frames_blue": 0,
            "elder_active_frames_red": 0,
            "elder_stacked_frames": 0,
            "stage2_verified_frames": 0,
            "stage2_resolved_frames": 0,
            "peek_backtracked_onsets": 0,
            "replays_bridged": 0,
            "timer_reconciled_frames": 0,
            "elder_events_blue": 0,
            "elder_events_red": 0,
            "elder_check_ok_pct": 100.0,
        }

    # 1. Stage-2 verification on 100% of transitions + chunk seams
    targets: set[int] = set()
    live_obs_pos = {idx: k for k, idx in enumerate(live_obs)}
    prev_side = _norm_side(rows[live_obs[0]].get("elder_active_side"))
    prev_stk = bool(rows[live_obs[0]].get("elder_buff_stacked", False))
    for k in range(1, len(live_obs)):
        i = live_obs[k]
        cs = _norm_side(rows[i].get("elder_active_side"))
        cst = bool(rows[i].get("elder_buff_stacked", False))
        if cs != prev_side or cst != prev_stk:
            for dk in (-2, -1, 0, 1, 2, 5):
                kk = k + dk
                if 0 <= kk < len(live_obs):
                    targets.add(live_obs[kk])
        prev_side, prev_stk = cs, cst

    for c_start in chunk_start_indices:
        if c_start in live_obs_pos:
            k = live_obs_pos[c_start]
            for dk in (-1, 0, 1):
                kk = k + dk
                if 0 <= kk < len(live_obs):
                    targets.add(live_obs[kk])

    verified_set: set[int] = set()
    stage2_resolved = 0

    def _verify_one(row_idx: int) -> None:
        nonlocal stage2_resolved
        if row_idx in verified_set:
            return
        r = rows[row_idx]
        strip: np.ndarray | None = None
        png_b = elder_crop_cache.get(row_idx)
        if png_b is not None:
            arr = np.frombuffer(png_b, dtype=np.uint8)
            strip = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        elif r.get("elder_ncc") is not None and (
            r.get("_elder_blue_bar_c") is not None or r.get("_elder_red_bar_c") is not None
        ):
            verified_set.add(row_idx)
            return
        if strip is None:
            strip = _grab_elder_strip_ffmpeg(video_path, float(r["t_sec"]))
        if strip is None:
            return
        verified_set.add(row_idx)
        s_side, s_stk, s_sec, s_ncc, b_bar, r_bar, b_edge, r_edge = eval_elder_strip(strip, tmpl_norm, tmpl_stk, reader)
        old_side = _norm_side(r.get("elder_active_side"))
        if s_side != old_side:
            r["elder_active_side"] = s_side
            r["elder_second_attempt"] = True
            stage2_resolved += 1
        r["elder_buff_stacked"] = bool(s_stk)
        if s_sec is not None:
            r["elder_buff_sec"] = s_sec
        r["elder_ncc"] = s_ncc
        r["_elder_blue_bar_c"] = b_bar
        r["_elder_red_bar_c"] = r_bar
        r["_elder_blue_bar_edge"] = b_edge
        r["_elder_red_bar_edge"] = r_edge
        if s_side == "blue":
            r["elder_bar_cyan_frac"] = b_bar
        elif s_side == "red":
            r["elder_bar_cyan_frac"] = r_bar
        else:
            r["elder_bar_cyan_frac"] = max(b_bar, r_bar)

    for ti in sorted(targets):
        _verify_one(ti)

    # 2. Extract raw active runs on live_obs, bridging 1-2 frame dropouts (including normal->stacked!)
    obs_sides: list[str | None] = [_norm_side(rows[i].get("elder_active_side")) for i in live_obs]
    runs: list[dict[str, Any]] = []
    k = 0
    n_obs = len(live_obs)
    while k < n_obs:
        s = obs_sides[k]
        if s is None:
            k += 1
            continue
        k0 = k
        k1 = k
        k += 1
        while (
            k < n_obs
            and obs_sides[k] == s
            and (float(rows[live_obs[k]]["t_sec"]) - float(rows[live_obs[k - 1]]["t_sec"])) <= 0.35
        ):
            k1 = k
            k += 1
        runs.append({"side": s, "k0": k0, "k1": k1})

    bridged_micro: list[dict[str, Any]] = []
    for rn in runs:
        if bridged_micro and bridged_micro[-1]["side"] == rn["side"]:
            prev = bridged_micro[-1]
            dk = rn["k0"] - prev["k1"] - 1
            dt = float(rows[live_obs[rn["k0"]]]["t_sec"]) - float(rows[live_obs[prev["k1"]]]["t_sec"])
            if 1 <= dk <= 2 and dt <= 0.35:
                prev["k1"] = rn["k1"]
                continue
        bridged_micro.append(dict(rn))

    # 3. Filter glitch runs (<3 obs frames, <2 at end)
    confirmed: list[dict[str, Any]] = []
    for rn in bridged_micro:
        length = rn["k1"] - rn["k0"] + 1
        at_end = (rn["k1"] >= n_obs - 2)
        if length >= 3 or (at_end and length >= 2):
            confirmed.append(rn)
        else:
            for kk in range(rn["k0"], rn["k1"] + 1):
                rows[live_obs[kk]]["elder_active_side"] = None
                rows[live_obs[kk]]["elder_buff_sec"] = None
                rows[live_obs[kk]]["elder_buff_stacked"] = False
                rows[live_obs[kk]]["elder_second_attempt"] = True

    # 4. Replay / occlusion bridging across same-side runs (Elder buff duration = 150s, cap 165s)
    episodes: list[dict[str, Any]] = []
    replays_bridged = 0
    for rn in confirmed:
        if episodes and episodes[-1]["side"] == rn["side"]:
            prev = episodes[-1]
            i_prev_end = live_obs[prev["k1"]]
            i_cur_start = live_obs[rn["k0"]]
            t_prev_start = float(rows[live_obs[prev["k0"]]]["t_sec"])
            t_prev_end = float(rows[i_prev_end]["t_sec"])
            t_cur_start = float(rows[i_cur_start]["t_sec"])
            t_cur_end = float(rows[live_obs[rn["k1"]]]["t_sec"])
            gap_sec = t_cur_start - t_prev_end
            merged_span = t_cur_end - t_prev_start
            if gap_sec <= 90.0 and merged_span <= 165.0:
                mid_rows = rows[i_prev_end + 1:i_cur_start]
                if mid_rows:
                    non_live_or_occ = sum(
                        1 for mr in mid_rows
                        if mr.get("hud_mode") not in live_modes or _r_is_occ(mr)
                    )
                    occ_frac = non_live_or_occ / len(mid_rows)
                else:
                    occ_frac = 1.0
                if gap_sec <= 5.0 or occ_frac >= 0.50:
                    prev["k1"] = rn["k1"]
                    replays_bridged += 1
                    continue
        episodes.append(dict(rn))

    # 5. Earliest-onset peek backtrack (up to 2 observed frames <= 0.25s prior where bar_c >= 0.02)
    peek_backtracked = 0
    for ep in episodes:
        side = ep["side"]
        k0 = ep["k0"]
        t0 = float(rows[live_obs[k0]]["t_sec"])
        bar_key = "_elder_blue_bar_c" if side == "blue" else "_elder_red_bar_c"
        edge_key = "_elder_blue_bar_edge" if side == "blue" else "_elder_red_bar_edge"
        new_k0 = k0
        for step_back in (1, 2):
            kp = k0 - step_back
            if kp < 0:
                break
            ip = live_obs[kp]
            tp = float(rows[ip]["t_sec"])
            if (t0 - tp) > 0.25:
                break
            if any(other is not ep and other["k0"] <= kp <= other["k1"] for other in episodes):
                break
            _verify_one(ip)
            bc_val = float(rows[ip].get(bar_key) or 0.0)
            edge_val = float(rows[ip].get(edge_key) or 0.0)
            # Require BOTH cyan bar presence AND solid bright-cyan sliver at the scoreboard edge
            # (rejects glowing cyan Elder pit terrain behind the bar ROI!).
            if bc_val >= ELDER_PEEK_BAR_THRESH and edge_val >= ELDER_PEEK_EDGE_THRESH:
                new_k0 = kp
            else:
                break
        if new_k0 < k0:
            ep["k0"] = new_k0
            peek_backtracked += 1
            for kk in range(new_k0, k0):
                ip = live_obs[kk]
                rows[ip]["elder_active_side"] = side
                rows[ip]["elder_bar_cyan_frac"] = round(float(rows[ip].get(bar_key) or 0.0), 4)
                rows[ip]["elder_second_attempt"] = True

    # 6. Write exact episode spans & reconcile elder_buff_sec countdown across EVERY episode
    live_ep_map: list[tuple[str, float, float]] = [
        (
            ep["side"],
            float(rows[live_obs[ep["k0"]]]["t_sec"]),
            float(rows[live_obs[ep["k1"]]]["t_sec"]),
        )
        for ep in episodes
    ]

    # Fit robust end_t_anchor = median(t_i + obs_sec_i) per episode
    ep_anchors: list[float] = []
    for side, ts, te in live_ep_map:
        anchors_sec: list[float] = []
        bar_anchors: list[float] = []
        for i in live_obs:
            t_s = float(rows[i]["t_sec"])
            if ts <= t_s <= te and not bool(rows[i].get("elder_buff_stacked", False)):
                sec = rows[i].get("elder_buff_sec")
                if sec is not None and not (isinstance(sec, float) and np.isnan(sec)):
                    iv = int(sec)
                    if 0 <= iv <= 155:
                        anchors_sec.append(t_s + iv)
                bc = rows[i].get("elder_bar_cyan_frac")
                if bc is not None and 0.15 <= float(bc) <= 0.95:
                    bar_anchors.append(t_s + ELDER_MAX_BUFF_SEC * float(bc))
        if anchors_sec:
            ep_anchors.append(float(np.median(anchors_sec)))
        elif bar_anchors:
            ep_anchors.append(float(np.median(bar_anchors)))
        else:
            ep_anchors.append(te)

    timer_reconciled = 0
    for i in live_indices:
        r = rows[i]
        t_s = float(r["t_sec"])
        matched_idx: int | None = None
        for ei, (side, ts, te) in enumerate(live_ep_map):
            if ts <= t_s <= te:
                matched_idx = ei
                break
        if matched_idx is None:
            r["elder_active_side"] = None
            r["elder_buff_sec"] = None
            r["elder_buff_stacked"] = False
        else:
            side, ts, te = live_ep_map[matched_idx]
            r["elder_active_side"] = side
            pred = max(0, min(ELDER_MAX_BUFF_SEC, int(round(ep_anchors[matched_idx] - t_s))))
            raw_sec = r.get("elder_buff_sec")
            cur_sec = int(raw_sec) if raw_sec is not None and not (isinstance(raw_sec, float) and np.isnan(raw_sec)) else None
            if cur_sec is None or abs(cur_sec - pred) > 1 or bool(r.get("elder_buff_stacked", False)) or _r_is_occ(r):
                r["elder_buff_sec"] = pred
                if cur_sec is None or abs(cur_sec - pred) > 1:
                    timer_reconciled += 1
                    r["elder_second_attempt"] = True

    # Non-live rows strictly null
    for r in rows:
        if r.get("hud_mode") not in live_modes:
            r["elder_active_side"] = None
            r["elder_buff_sec"] = None
            r["elder_buff_stacked"] = None
            r["elder_occluded"] = None
            r["elder_second_attempt"] = None
            r["elder_check_ok"] = None

    # 7. QA checks
    max_t = float(rows[-1]["t_sec"]) if rows else 0.0
    bad_rows = 0
    for side, ts, te in live_ep_map:
        dur = te - ts
        ended_at_game_end = (max_t - te) <= 2.0
        if dur > 165.0 or (dur < 5.0 and not ended_at_game_end):
            for i in live_indices:
                t_s = float(rows[i]["t_sec"])
                if ts <= t_s <= te:
                    rows[i]["elder_check_ok"] = False
                    bad_rows += 1

    for i in live_indices:
        if "elder_check_ok" not in rows[i] or rows[i]["elder_check_ok"] is not False:
            rows[i]["elder_check_ok"] = True

    active_b = sum(1 for i in live_indices if rows[i].get("elder_active_side") == "blue")
    active_r = sum(1 for i in live_indices if rows[i].get("elder_active_side") == "red")
    stk_cnt = sum(1 for i in live_indices if rows[i].get("elder_active_side") is not None and bool(rows[i].get("elder_buff_stacked", False)))
    n_ev_b = sum(1 for s, _, _ in live_ep_map if s == "blue")
    n_ev_r = sum(1 for s, _, _ in live_ep_map if s == "red")
    ok_pct = round(100.0 * (len(live_indices) - bad_rows) / max(1, len(live_indices)), 2)

    return {
        "live_frames": len(live_indices),
        "observed_frames": len(live_obs),
        "occluded_frames": len(occ_indices),
        "elder_active_frames_blue": active_b,
        "elder_active_frames_red": active_r,
        "elder_stacked_frames": stk_cnt,
        "stage2_verified_frames": len(verified_set),
        "stage2_resolved_frames": stage2_resolved,
        "peek_backtracked_onsets": peek_backtracked,
        "replays_bridged": replays_bridged,
        "timer_reconciled_frames": timer_reconciled,
        "elder_events_blue": n_ev_b,
        "elder_events_red": n_ev_r,
        "elder_check_ok_pct": ok_pct,
    }


def build_elder_events(
    df_or_rows: pd.DataFrame | list[dict[str, Any]],
    blue_team: str,
    red_team: str,
) -> list[dict[str, Any]]:
    """Build sequential Elder Dragon Buff events matching build_baron_events schema."""
    df = df_or_rows if isinstance(df_or_rows, pd.DataFrame) else pd.DataFrame(df_or_rows)
    if df.empty or "elder_active_side" not in df.columns:
        return []

    live = df[df["hud_mode"].isin((HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT))].sort_values("t_sec").reset_index(drop=True)
    if live.empty:
        return []

    max_t = float(live["t_sec"].max())
    med_offset = _compute_clock_offset(live)
    clk_valid = live[live["game_clock_sec"].notna()] if "game_clock_sec" in live.columns else pd.DataFrame()
    ts_clk = clk_valid["t_sec"].astype(float).values if not clk_valid.empty else np.array([], dtype=np.float64)
    val_clk = clk_valid["game_clock_sec"].astype(float).values if not clk_valid.empty else np.array([], dtype=np.float64)
    has_gd = "gold_diff_k" in live.columns

    def _gd_median(t0: float, t1: float) -> float | None:
        if not has_gd:
            return None
        s = live[(live["t_sec"] >= t0) & (live["t_sec"] <= t1)]["gold_diff_k"].dropna()
        return None if s.empty else float(s.median())

    raw_spans: list[tuple[str, float, float]] = []
    cur_side: str | None = None
    cur_t0 = 0.0
    cur_t1 = 0.0
    for _, r in live.iterrows():
        s = _norm_side(r.get("elder_active_side"))
        t_s = float(r["t_sec"])
        if s == cur_side and s is not None:
            cur_t1 = t_s
        else:
            if cur_side is not None:
                raw_spans.append((cur_side, cur_t0, cur_t1))
            if s is not None:
                cur_side, cur_t0, cur_t1 = s, t_s, t_s
            else:
                cur_side = None
    if cur_side is not None:
        raw_spans.append((cur_side, cur_t0, cur_t1))

    merged: list[tuple[str, float, float]] = []
    for side, t0, t1 in raw_spans:
        if merged and merged[-1][0] == side:
            ps, pt0, pt1 = merged[-1]
            if (t0 - pt1) <= 90.0 and (t1 - pt0) <= 165.0:
                merged[-1] = (ps, pt0, t1)
                continue
        merged.append((side, t0, t1))

    events: list[dict[str, Any]] = []
    counts = {"blue": 0, "red": 0}
    for side, t0, t1 in merged:
        dur = round(t1 - t0, 1)
        ended_by_game_end = bool((max_t - t1) <= 2.0)
        if dur < 1.0 and not ended_by_game_end:
            continue
        counts[side] += 1
        num = counts[side]
        team = blue_team if side == "blue" else red_team
        t0_r, t1_r = round(t0, 1), round(t1, 1)
        clk0 = _nearest_game_clock(t0, ts_clk, val_clk, med_offset)
        clk1 = _nearest_game_clock(t1, ts_clk, val_clk, med_offset)

        gd_pre = _gd_median(t0 - 3.5, t0 - 2.5)
        if gd_pre is None:
            gd_pre = _gd_median(t0 - 5.0, t0)
        gd_end = _gd_median(t1 - 0.5, t1 + 0.5)
        if gd_pre is not None and gd_end is not None:
            raw_delta = gd_end - gd_pre
            gold_delta_k: float | None = round(raw_delta if side == "blue" else -raw_delta, 1)
        else:
            gold_delta_k = None

        events.append({
            "t_sec": t0_r,
            "t_hms": fmt_hms(t0_r),
            "game_clock_sec": clk0,
            "end_t_sec": t1_r,
            "end_t_hms": fmt_hms(t1_r),
            "end_game_clock_sec": clk1,
            "duration_sec": dur,
            "ended_by_game_end": ended_by_game_end,
            "gold_diff_delta_k": gold_delta_k,
            "type": "elder",
            "side": side,
            "team": team,
            "value": num,
            "detail": "elder_buff",
            "label": f"{team} Elder #{num}",
        })
    return events
