"""Stage-2 verification, earliest-onset peek backtracking, replay bridging & event builder for Baron Powerplay."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from analyze_draft import fmt_hms
from ingame.layout import (
    BARON_PROG_BAR_ROIS,
    BARON_SEARCH_ROIS,
    BASE_H,
    BASE_W,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    TOP_BARON_LEFT_STRIP,
    TOP_BARON_RIGHT_STRIP,
)
from ingame.ocr_digits import PROFILES_DIR

BARON_NCC_THRESH = 0.75
BARON_PURP_THRESH = 0.60
BARON_PEEK_BAR_THRESH = 0.02


def extract_baron_strip_bgr(frame: np.ndarray) -> np.ndarray:
    """Extract 348x60 side-by-side (left_baron | right_baron) BGR strip."""
    lx0, ly0, lx1, ly1 = TOP_BARON_LEFT_STRIP
    rx0, ry0, rx1, ry1 = TOP_BARON_RIGHT_STRIP
    return np.hstack([frame[ly0:ly1, lx0:lx1], frame[ry0:ry1, rx0:rx1]]).copy()


def encode_baron_strip_png(frame_or_strip: np.ndarray) -> bytes | None:
    """Encode 348x60 Baron side strip (or full 1080p frame) as PNG bytes."""
    if frame_or_strip.shape[0] == BASE_H and frame_or_strip.shape[1] == BASE_W:
        strip = extract_baron_strip_bgr(frame_or_strip)
    else:
        strip = frame_or_strip
    ok, enc = cv2.imencode(".png", strip)
    return enc.tobytes() if ok else None


def _load_baron_tmpl_gray(profile_dir: Path = PROFILES_DIR) -> np.ndarray | None:
    ap = profile_dir / "top_baron_anchors.npz"
    if not ap.exists():
        return None
    arrs = np.load(str(ap))
    if "baron_icon_gray" not in arrs:
        return None
    return arrs["baron_icon_gray"].astype(np.uint8)


def _grab_baron_strip_ffmpeg(video_path: Path, t_sec: float) -> np.ndarray | None:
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
        return extract_baron_strip_bgr(frame)
    except Exception:
        return None


def eval_baron_strip(
    strip_bgr: np.ndarray,
    tmpl_gray: np.ndarray,
) -> tuple[str | None, float, float, float]:
    """Evaluate a 348x60 Baron strip -> (active_side, best_ncc, blue_bar_p, red_bar_p)."""
    lw = TOP_BARON_LEFT_STRIP[2] - TOP_BARON_LEFT_STRIP[0]
    th, tw = tmpl_gray.shape[:2]

    def _eval_half(side: str, x_off_strip: int, ox: int, oy: int) -> tuple[bool, float, float]:
        sx0, sy0, sx1, sy1 = BARON_SEARCH_ROIS[side]
        rx0 = x_off_strip + (sx0 - ox)
        rx1 = x_off_strip + (sx1 - ox)
        ry0 = sy0 - oy
        ry1 = sy1 - oy
        roi = strip_bgr[ry0:ry1, rx0:rx1]
        roi_g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(roi_g, tmpl_gray, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        lx, ly = int(loc[0]), int(loc[1])
        patch = roi[ly:ly + th, lx:lx + tw]
        phsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        purp = float(((phsv[:, :, 0] >= 122) & (phsv[:, :, 0] <= 154) & (phsv[:, :, 1] > 55) & (phsv[:, :, 2] > 45)).mean())

        bx0, by0, bx1, by1 = BARON_PROG_BAR_ROIS[side]
        pb_x0 = x_off_strip + (bx0 - ox)
        pb_x1 = x_off_strip + (bx1 - ox)
        pb_y0 = by0 - oy
        pb_y1 = by1 - oy
        bhsv = cv2.cvtColor(strip_bgr[pb_y0:pb_y1, pb_x0:pb_x1], cv2.COLOR_BGR2HSV)
        bar_p = float(((bhsv[:, :, 0] >= 122) & (bhsv[:, :, 0] <= 154) & (bhsv[:, :, 1] > 65) & (bhsv[:, :, 2] > 120)).mean())
        hit = (float(mx) >= BARON_NCC_THRESH) and (purp >= BARON_PURP_THRESH)
        return hit, float(mx), bar_p

    b_hit, b_ncc, b_bar = _eval_half("blue", 0, TOP_BARON_LEFT_STRIP[0], TOP_BARON_LEFT_STRIP[1])
    r_hit, r_ncc, r_bar = _eval_half("red", lw, TOP_BARON_RIGHT_STRIP[0], TOP_BARON_RIGHT_STRIP[1])

    if b_hit and r_hit:
        active = "blue" if b_ncc >= r_ncc else "red"
    elif b_hit:
        active = "blue"
    elif r_hit:
        active = "red"
    else:
        active = None
    best_ncc = b_ncc if active == "blue" else (r_ncc if active == "red" else max(b_ncc, r_ncc))
    return active, round(best_ncc, 4), round(b_bar, 4), round(r_bar, 4)


def _norm_side(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip().lower()
    if s in ("blue", "red"):
        return s
    return None


def _compute_clock_offset(df_or_rows: pd.DataFrame | list[dict[str, Any]]) -> float | None:
    diffs: list[float] = []
    if isinstance(df_or_rows, pd.DataFrame):
        if "game_clock_sec" not in df_or_rows.columns or "t_sec" not in df_or_rows.columns:
            return None
        sub = df_or_rows[df_or_rows["hud_mode"].isin([HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT])] if "hud_mode" in df_or_rows.columns else df_or_rows
        valid = sub[sub["game_clock_sec"].notna()]
        if valid.empty:
            return None
        d = (valid["t_sec"].astype(float) - valid["game_clock_sec"].astype(float)).values
        return float(np.median(d))
    for r in df_or_rows:
        if r.get("hud_mode") not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
            continue
        clk = r.get("game_clock_sec")
        ts = r.get("t_sec")
        if clk is not None and not (isinstance(clk, float) and np.isnan(clk)) and ts is not None:
            diffs.append(float(ts) - float(clk))
    return float(np.median(diffs)) if diffs else None


def _nearest_game_clock(
    t_sec: float,
    ts_arr: np.ndarray,
    clk_arr: np.ndarray,
    med_offset: float | None,
) -> int | None:
    if len(ts_arr) == 0:
        return None
    idx = int(np.argmin(np.abs(ts_arr - t_sec)))
    if abs(float(ts_arr[idx]) - t_sec) <= 5.0:
        raw_clk = float(clk_arr[idx])
        if med_offset is None or abs((float(ts_arr[idx]) - raw_clk) - med_offset) <= 10.0:
            return int(round(raw_clk))
    if med_offset is not None:
        return max(0, int(round(t_sec - med_offset)))
    return None


def reconcile_and_verify_baron(
    rows: list[dict[str, Any]],
    video_path: Path,
    chunk_start_indices: list[int],
    baron_crop_cache: dict[int, bytes],
    profile_dir: Path = PROFILES_DIR,
) -> dict[str, Any]:
    """Verify transitions, debounce, bridge mid-Baron replays, and backtrack earliest peek frame."""
    live_modes = (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)
    live_indices = [i for i, r in enumerate(rows) if r.get("hud_mode") in live_modes]
    live_obs = [i for i in live_indices if not r_is_occ(rows[i])]
    occ_indices = [i for i in live_indices if r_is_occ(rows[i])]

    tmpl_gray = _load_baron_tmpl_gray(profile_dir)
    if tmpl_gray is None or not live_obs:
        return {
            "live_frames": len(live_indices),
            "observed_frames": len(live_obs),
            "occluded_frames": len(occ_indices),
            "baron_active_frames_blue": 0,
            "baron_active_frames_red": 0,
            "stage2_verified_frames": 0,
            "stage2_resolved_frames": 0,
            "peek_backtracked_onsets": 0,
            "replays_bridged": 0,
            "baron_events_blue": 0,
            "baron_events_red": 0,
            "baron_check_ok_pct": 100.0,
        }

    # 1. Identify Stage-2 verification targets: 100% of transitions + chunk seams
    targets: set[int] = set()
    live_obs_pos = {idx: k for k, idx in enumerate(live_obs)}
    prev_side = _norm_side(rows[live_obs[0]].get("baron_active_side"))
    for k in range(1, len(live_obs)):
        i = live_obs[k]
        cur_side = _norm_side(rows[i].get("baron_active_side"))
        if cur_side != prev_side:
            for dk in (-2, -1, 0, 1, 2, 5):
                kk = k + dk
                if 0 <= kk < len(live_obs):
                    targets.add(live_obs[kk])
        prev_side = cur_side

    for cs in chunk_start_indices:
        if cs in live_obs_pos:
            k = live_obs_pos[cs]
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
        png_b = baron_crop_cache.get(row_idx)
        if png_b is not None:
            arr = np.frombuffer(png_b, dtype=np.uint8)
            strip = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        elif r.get("baron_ncc") is not None and (
            r.get("_baron_blue_bar_p") is not None or r.get("_baron_red_bar_p") is not None
        ):
            # Already measured sequentially in Stage 1; avoid 1-frame ffmpeg -ss seek drift
            verified_set.add(row_idx)
            return
        if strip is None:
            strip = _grab_baron_strip_ffmpeg(video_path, float(r["t_sec"]))
        if strip is None:
            return
        verified_set.add(row_idx)
        s_side, s_ncc, b_bar, r_bar = eval_baron_strip(strip, tmpl_gray)
        old_side = _norm_side(r.get("baron_active_side"))
        if s_side != old_side:
            r["baron_active_side"] = s_side
            r["baron_second_attempt"] = True
            stage2_resolved += 1
        r["baron_ncc"] = s_ncc
        r["_baron_blue_bar_p"] = b_bar
        r["_baron_red_bar_p"] = r_bar
        if s_side == "blue":
            r["baron_bar_purple_frac"] = b_bar
        elif s_side == "red":
            r["baron_bar_purple_frac"] = r_bar
        else:
            r["baron_bar_purple_frac"] = max(b_bar, r_bar)

    for ti in sorted(targets):
        _verify_one(ti)

    # 2. Extract raw active runs on live_obs, bridging tiny 1-2 frame observed dropouts (<= 0.3s)
    obs_sides: list[str | None] = [_norm_side(rows[i].get("baron_active_side")) for i in live_obs]
    runs: list[dict[str, Any]] = []  # {side, k0, k1}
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

    # Bridge tiny 1-2 frame same-side dropouts (<= 0.35s)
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

    # 3. Filter glitch runs (< 3 observed frames, or < 2 at end of game)
    confirmed: list[dict[str, Any]] = []
    for rn in bridged_micro:
        length = rn["k1"] - rn["k0"] + 1
        at_end = (rn["k1"] >= n_obs - 2)
        if length >= 3 or (at_end and length >= 2):
            confirmed.append(rn)
        else:
            for kk in range(rn["k0"], rn["k1"] + 1):
                rows[live_obs[kk]]["baron_active_side"] = None
                rows[live_obs[kk]]["baron_second_attempt"] = True

    # 4. Replay / occlusion bridging across same-side runs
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
            if gap_sec <= 90.0 and merged_span <= 205.0:
                mid_rows = rows[i_prev_end + 1:i_cur_start]
                if mid_rows:
                    non_live_or_occ = sum(
                        1 for mr in mid_rows
                        if mr.get("hud_mode") not in live_modes or r_is_occ(mr)
                    )
                    occ_frac = non_live_or_occ / len(mid_rows)
                else:
                    occ_frac = 1.0
                if gap_sec <= 5.0 or occ_frac >= 0.50:
                    prev["k1"] = rn["k1"]
                    replays_bridged += 1
                    continue
        episodes.append(dict(rn))

    # 5. Earliest-onset peek backtrack (up to 2 observed frames <= 0.25s prior where lavender bar peeks out)
    peek_backtracked = 0
    for ep in episodes:
        side = ep["side"]
        k0 = ep["k0"]
        t0 = float(rows[live_obs[k0]]["t_sec"])
        bar_key = "_baron_blue_bar_p" if side == "blue" else "_baron_red_bar_p"
        new_k0 = k0
        for step_back in (1, 2):
            kp = k0 - step_back
            if kp < 0:
                break
            ip = live_obs[kp]
            tp = float(rows[ip]["t_sec"])
            if (t0 - tp) > 0.25:
                break
            # Don't collide with another episode
            if any(other is not ep and other["k0"] <= kp <= other["k1"] for other in episodes):
                break
            _verify_one(ip)
            bp_val = float(rows[ip].get(bar_key) or 0.0)
            if bp_val >= BARON_PEEK_BAR_THRESH:
                new_k0 = kp
            else:
                break
        if new_k0 < k0:
            ep["k0"] = new_k0
            peek_backtracked += 1
            for kk in range(new_k0, k0):
                ip = live_obs[kk]
                rows[ip]["baron_active_side"] = side
                rows[ip]["baron_bar_purple_frac"] = round(float(rows[ip].get(bar_key) or 0.0), 4)
                rows[ip]["baron_second_attempt"] = True

    # 6. Clear live_obs outside confirmed episodes & write exact episode spans
    live_ep_map: list[tuple[str, float, float]] = [
        (
            ep["side"],
            float(rows[live_obs[ep["k0"]]]["t_sec"]),
            float(rows[live_obs[ep["k1"]]]["t_sec"]),
        )
        for ep in episodes
    ]

    for i in live_obs:
        t_s = float(rows[i]["t_sec"])
        assigned: str | None = None
        for side, ts, te in live_ep_map:
            if ts <= t_s <= te:
                assigned = side
                break
        rows[i]["baron_active_side"] = assigned

    # Occluded carry-forward on live frames strictly inside a confirmed episode span
    for i in occ_indices:
        t_s = float(rows[i]["t_sec"])
        assigned = None
        for side, ts, te in live_ep_map:
            if ts <= t_s <= te:
                assigned = side
                break
        rows[i]["baron_active_side"] = assigned

    # Clean non-live frames (replay / unknown)
    for r in rows:
        if r.get("hud_mode") not in live_modes:
            r["baron_active_side"] = None

    # 7. QA validation checks
    max_t = float(rows[-1]["t_sec"]) if rows else 0.0
    bad_rows = 0
    for side, ts, te in live_ep_map:
        dur = te - ts
        ended_at_game_end = (max_t - te) <= 2.0
        if dur > 205.0 or (dur < 5.0 and not ended_at_game_end):
            for i in live_indices:
                t_s = float(rows[i]["t_sec"])
                if ts <= t_s <= te:
                    rows[i]["baron_check_ok"] = False
                    bad_rows += 1

    for i in live_indices:
        if "baron_check_ok" not in rows[i] or rows[i]["baron_check_ok"] is not False:
            rows[i]["baron_check_ok"] = True

    active_b = sum(1 for i in live_indices if rows[i].get("baron_active_side") == "blue")
    active_r = sum(1 for i in live_indices if rows[i].get("baron_active_side") == "red")
    n_ev_b = sum(1 for s, _, _ in live_ep_map if s == "blue")
    n_ev_r = sum(1 for s, _, _ in live_ep_map if s == "red")
    ok_pct = round(100.0 * (len(live_indices) - bad_rows) / max(1, len(live_indices)), 2)

    return {
        "live_frames": len(live_indices),
        "observed_frames": len(live_obs),
        "occluded_frames": len(occ_indices),
        "baron_active_frames_blue": active_b,
        "baron_active_frames_red": active_r,
        "stage2_verified_frames": len(verified_set),
        "stage2_resolved_frames": stage2_resolved,
        "peek_backtracked_onsets": peek_backtracked,
        "replays_bridged": replays_bridged,
        "baron_events_blue": n_ev_b,
        "baron_events_red": n_ev_r,
        "baron_check_ok_pct": ok_pct,
    }


def r_is_occ(row: dict[str, Any]) -> bool:
    return bool(row.get("baron_occluded", False))


def build_baron_events(
    df_or_rows: pd.DataFrame | list[dict[str, Any]],
    blue_team: str,
    red_team: str,
) -> list[dict[str, Any]]:
    """Build sequential Baron Powerplay events with duration & reconciled gold swing."""
    if isinstance(df_or_rows, pd.DataFrame):
        df = df_or_rows
    else:
        df = pd.DataFrame(df_or_rows)

    if df.empty or "baron_active_side" not in df.columns:
        return []

    live_modes = (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)
    live = df[df["hud_mode"].isin(live_modes)].sort_values("t_sec").reset_index(drop=True)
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
        if s.empty:
            return None
        return float(s.median())

    # Group contiguous active runs of the same side on live frames
    raw_spans: list[tuple[str, float, float]] = []
    cur_side: str | None = None
    cur_t0 = 0.0
    cur_t1 = 0.0
    for _, r in live.iterrows():
        s = _norm_side(r.get("baron_active_side"))
        t_s = float(r["t_sec"])
        if s == cur_side and s is not None:
            cur_t1 = t_s
        else:
            if cur_side is not None:
                raw_spans.append((cur_side, cur_t0, cur_t1))
            if s is not None:
                cur_side = s
                cur_t0 = t_s
                cur_t1 = t_s
            else:
                cur_side = None
    if cur_side is not None:
        raw_spans.append((cur_side, cur_t0, cur_t1))

    # Merge any same-side spans separated by replay/unknown gaps <= 90s (total span <= 205s)
    merged: list[tuple[str, float, float]] = []
    for side, t0, t1 in raw_spans:
        if merged and merged[-1][0] == side:
            ps, pt0, pt1 = merged[-1]
            if (t0 - pt1) <= 90.0 and (t1 - pt0) <= 205.0:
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
        t0_r = round(t0, 1)
        t1_r = round(t1, 1)
        clk0 = _nearest_game_clock(t0, ts_clk, val_clk, med_offset)
        clk1 = _nearest_game_clock(t1, ts_clk, val_clk, med_offset)

        gd_pre = _gd_median(t0 - 3.5, t0 - 2.5)
        if gd_pre is None:
            gd_pre = _gd_median(t0 - 5.0, t0)
        gd_end = _gd_median(t1 - 0.5, t1 + 0.5)
        if gd_pre is not None and gd_end is not None:
            raw_delta = gd_end - gd_pre
            signed_delta = raw_delta if side == "blue" else -raw_delta
            gold_delta_k: float | None = round(signed_delta, 1)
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
            "type": "baron",
            "side": side,
            "team": team,
            "value": num,
            "detail": "baron_powerplay",
            "label": f"{team} Baron #{num}",
        })

    return events
