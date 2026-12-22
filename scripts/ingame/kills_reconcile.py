"""Stage-2 transition verification, full-game monotonic reconciliation, kill-feed tracking & fusion for kills."""

from __future__ import annotations

import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from analyze_draft import fmt_hms
from ingame.layout import (
    BASE_H,
    BASE_W,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    TOP_GOLD_ANCHOR_ROIS,
    TOP_KILLS_STRIP,
    TOP_ROIS,
)
from ingame.ocr_digits import DigitReader
from ingame.zone_top import _ncc_unit


def encode_kills_strip_png(frame: np.ndarray) -> bytes | None:
    """Encode 128x44 TOP_KILLS_STRIP (blue_kills | center_logo | red_kills) as PNG."""
    x0, y0, x1, y1 = TOP_KILLS_STRIP
    ok, enc = cv2.imencode(".png", frame[y0:y1, x0:x1])
    return enc.tobytes() if ok else None


def _load_center_logo_vec(profile_dir: Path) -> np.ndarray | None:
    ap = profile_dir / "top_gold_anchors.npz"
    if not ap.exists():
        return None
    arrs = np.load(str(ap))
    if "center_logo" not in arrs:
        return None
    v = arrs["center_logo"].astype(np.float32).ravel()
    v = v - v.mean()
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return None
    return v / norm


def _slice_kills_strip(strip: np.ndarray, abs_box: tuple[int, int, int, int]) -> np.ndarray:
    ox, oy = TOP_KILLS_STRIP[0], TOP_KILLS_STRIP[1]
    x0, y0, x1, y1 = abs_box
    return strip[y0 - oy:y1 - oy, x0 - ox:x1 - ox]


def _is_kills_strip_visible(strip: np.ndarray, center_vec: np.ndarray | None) -> bool:
    if center_vec is None:
        return True
    c_ncc = _ncc_unit(center_vec, _slice_kills_strip(strip, TOP_GOLD_ANCHOR_ROIS["center_logo"]))
    return c_ncc >= 0.72


def _grab_kills_strip_ffmpeg(video_path: Path, t_sec: float) -> np.ndarray | None:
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
        x0, y0, x1, y1 = TOP_KILLS_STRIP
        return frame[y0:y1, x0:x1].copy()
    except Exception:
        return None


def _consensus_kill_count(reader: DigitReader, crop: np.ndarray) -> int | None:
    votes: dict[int, int] = {}
    hq_votes: dict[int, int] = {}
    for th in (150, 165, 180, 195):
        kr = reader.parse_top_kill_count(crop, thresh=th)
        if kr.val is not None and 0 <= kr.val <= 99:
            votes[kr.val] = votes.get(kr.val, 0) + 1
            if kr.conf >= 0.78:
                hq_votes[kr.val] = hq_votes.get(kr.val, 0) + 1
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


def scan_kill_targets(
    rows: list[dict[str, Any]],
    chunk_start_indices: list[int],
) -> tuple[list[int], list[list[int]]]:
    """Select every kill transition (before/at/+0.5s after), anomalies, chunk seams & ~120s anchors."""
    live_obs = [
        i for i, r in enumerate(rows)
        if r.get("hud_mode") in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)
        and not r.get("kills_occluded", False)
    ]
    flagged: set[int] = set()
    targets: set[int] = set()
    prev_k: int | None = None

    for k, i in enumerate(live_obs):
        r = rows[i]
        bk, rk = r.get("blue_kills"), r.get("red_kills")
        bad = bool(r.get("_kills_needs_recheck", False))
        if bk is None or rk is None:
            bad = True
        else:
            if not (0 <= int(bk) <= 99) or not (0 <= int(rk) <= 99):
                bad = True
            if prev_k is not None:
                pr = rows[live_obs[prev_k]]
                pbk, prk = pr.get("blue_kills"), pr.get("red_kills")
                if pbk is not None and prk is not None:
                    ibk, irk, ipbk, iprk = int(bk), int(rk), int(pbk), int(prk)
                    if ibk < ipbk or irk < iprk or (ibk - ipbk) > 2 or (irk - iprk) > 2:
                        bad = True
                    # Audit 100% of transitions (before, at, and +0.5s after)
                    if ibk != ipbk or irk != iprk:
                        targets.add(live_obs[prev_k])
                        targets.add(i)
                        targets.add(live_obs[min(len(live_obs) - 1, k + 5)])
        if bad:
            flagged.add(i)
        if bk is not None and rk is not None:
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


def _verify_kill_indices(
    rows: list[dict[str, Any]],
    video_path: Path,
    target_indices: list[int],
    crop_cache: dict[int, bytes],
    center_vec: np.ndarray | None,
    reader: DigitReader,
) -> tuple[int, dict[int, tuple[int, int]]]:
    verified: dict[int, tuple[int, int]] = {}
    queried = 0
    for idx in target_indices:
        if idx in crop_cache:
            arr = np.frombuffer(crop_cache[idx], dtype=np.uint8)
            strip = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        else:
            strip = _grab_kills_strip_ffmpeg(video_path, float(rows[idx]["t_sec"]))
        if strip is None or strip.size == 0:
            continue
        queried += 1
        if not _is_kills_strip_visible(strip, center_vec):
            rows[idx]["kills_occluded"] = True
            rows[idx]["_kills_needs_recheck"] = False
            continue
        bk_c = _slice_kills_strip(strip, TOP_ROIS["blue_kills"])
        rk_c = _slice_kills_strip(strip, TOP_ROIS["red_kills"])
        bk_v = _consensus_kill_count(reader, bk_c)
        rk_v = _consensus_kill_count(reader, rk_c)
        if bk_v is not None and rk_v is not None:
            verified[idx] = (bk_v, rk_v)
    return queried, verified


def reconcile_and_verify_kills(
    rows: list[dict[str, Any]],
    video_path: Path,
    chunk_start_indices: list[int],
    crop_cache: dict[int, bytes],
    reader: DigitReader | None = None,
) -> dict[str, Any]:
    """Run Stage-2 transition verification, anchor-bounded monotonic reconciliation & QA for kills."""
    if not rows:
        return {}
    if reader is None:
        reader = DigitReader()
    center_vec = _load_center_logo_vec(reader.profile_dir)

    target_indices, _spans = scan_kill_targets(rows, chunk_start_indices)
    queried, verified = _verify_kill_indices(rows, video_path, target_indices, crop_cache, center_vec, reader)

    # Probe between anchors if any verified value disagrees with Stage 1
    extra: set[int] = set()
    ver_sorted = sorted(verified.keys())
    for k, vi in enumerate(ver_sorted):
        vbk, vrk = verified[vi]
        r = rows[vi]
        if r.get("blue_kills") != vbk or r.get("red_kills") != vrk:
            lo = ver_sorted[k - 1] if k > 0 else max(0, vi - 600)
            hi = ver_sorted[k + 1] if k + 1 < len(ver_sorted) else min(len(rows) - 1, vi + 600)
            for j in range(lo, hi + 1, 200):
                if j not in verified and rows[j].get("hud_mode") in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT) and not rows[j].get("kills_occluded", False):
                    extra.add(j)
    if extra:
        q2, v2 = _verify_kill_indices(rows, video_path, sorted(extra), crop_cache, center_vec, reader)
        queried += q2
        verified.update(v2)

    # Apply verified values
    resolved = 0
    for idx, (vbk, vrk) in verified.items():
        r = rows[idx]
        changed = (r.get("blue_kills") != vbk) or (r.get("red_kills") != vrk)
        r["blue_kills"] = vbk
        r["red_kills"] = vrk
        if changed or r.get("_kills_needs_recheck"):
            r["kills_second_attempt"] = True
            resolved += 1
        r["_kills_needs_recheck"] = False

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
            if r.get("kills_occluded", False) or r.get("hud_mode") not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
                continue
            repaired = False
            bk = r.get("blue_kills")
            if b0 == b1:
                if bk != b0:
                    r["blue_kills"] = b0
                    repaired = True
            elif bk is None or bk < b0 or bk > b1:
                r["blue_kills"] = b0 if (bk is None or bk < b0) else b1
                repaired = True
            rk = r.get("red_kills")
            if r0 == r1:
                if rk != r0:
                    r["red_kills"] = r0
                    repaired = True
            elif rk is None or rk < r0 or rk > r1:
                r["red_kills"] = r0 if (rk is None or rk < r0) else r1
                repaired = True
            if repaired:
                r["kills_second_attempt"] = True
                r["_kills_needs_recheck"] = False

    # Outlier-safe full-game monotonic reconciliation (NO blind cummax!)
    live_obs = [
        i for i, r in enumerate(rows)
        if r.get("hud_mode") in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)
        and not r.get("kills_occluded", False)
    ]
    for col in ("blue_kills", "red_kills"):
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
                rows[live_obs[pos]]["kills_second_attempt"] = True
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
                    rows[live_obs[pos]]["kills_second_attempt"] = True
                    iv = last_clean
            if 0 <= iv <= 99 and (last_clean is None or iv - last_clean <= 5):
                last_clean = iv
        # 3. Strict monotonic non-decreasing pass (0..99)
        prev_v: int | None = None
        for pos in range(n):
            v = vals[pos]
            if v is None:
                if prev_v is not None:
                    vals[pos] = prev_v
                    rows[live_obs[pos]][col] = prev_v
                    rows[live_obs[pos]]["kills_second_attempt"] = True
                continue
            iv = max(0, min(99, int(v)))
            if prev_v is not None and iv < prev_v:
                iv = prev_v
                rows[live_obs[pos]]["kills_second_attempt"] = True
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
            if r.get("kills_occluded", False):
                occluded_frames += 1
                if last_valid is not None:
                    r["blue_kills"], r["red_kills"] = last_valid
                    occluded_cf += 1
                else:
                    r["blue_kills"] = None
                    r["red_kills"] = None
                    occluded_prestart += 1
            else:
                observed_frames += 1
                bk, rk = r.get("blue_kills"), r.get("red_kills")
                if bk is not None and rk is not None:
                    last_valid = (int(bk), int(rk))
        else:
            r["blue_kills"] = None
            r["red_kills"] = None
            r["kills_occluded"] = None
            r["kills_second_attempt"] = None
            r["kills_check_ok"] = None

    # Final invariant audit & QA stats
    mono_viol = 0
    out_of_range = 0
    check_ok_count = 0
    second_attempt_count = 0
    trans_b = 0
    trans_r = 0
    prev_bk: int | None = None
    prev_rk: int | None = None

    for r in rows:
        mode = r.get("hud_mode")
        if mode not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
            r.pop("_kills_needs_recheck", None)
            r.pop("_kills_changed", None)
            continue
        bk, rk = r.get("blue_kills"), r.get("red_kills")
        occ = bool(r.get("kills_occluded", False))
        ok = True
        if bk is not None and rk is not None:
            ibk, irk = int(bk), int(rk)
            if not (0 <= ibk <= 99) or not (0 <= irk <= 99):
                out_of_range += 1
                ok = False
            if prev_bk is not None and prev_rk is not None:
                if ibk < prev_bk or irk < prev_rk:
                    mono_viol += 1
                    ok = False
                if ibk > prev_bk:
                    trans_b += 1
                if irk > prev_rk:
                    trans_r += 1
            prev_bk, prev_rk = ibk, irk
        elif not occ:
            ok = False

        r["kills_check_ok"] = ok
        if ok:
            check_ok_count += 1
        if r.get("kills_second_attempt"):
            second_attempt_count += 1
        r.pop("_kills_needs_recheck", None)
        r.pop("_kills_changed", None)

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
        "final_blue_kills": prev_bk,
        "final_red_kills": prev_rk,
        "monotonic_violations_remaining": mono_viol,
        "out_of_range_remaining": out_of_range,
        "kills_check_ok_pct": round(100.0 * check_ok_count / max(1, live_frames), 2),
    }


def aggregate_kill_feed_events(
    raw_obs: list[dict[str, Any]],
    game_end_sec: float | None = None,
) -> list[dict[str, Any]]:
    """Group per-frame top-right kill-feed hits into deduplicated events with multi-frame assist consensus."""
    if not raw_obs:
        return []
    obs = sorted(raw_obs, key=lambda o: (float(o["t_sec"]), int(o.get("row", 0))))
    open_tracks: dict[tuple[str, str, str], dict[str, Any]] = {}
    closed_tracks: list[dict[str, Any]] = []

    for o in obs:
        t_s = float(o["t_sec"])
        key = (str(o["side"]), str(o["killer"]), str(o["victim"]))
        # Flush stale open tracks
        stale = [k for k, tr in open_tracks.items() if t_s - tr["t_last"] > 2.5]
        for k in stale:
            closed_tracks.append(open_tracks.pop(k))

        tr = open_tracks.get(key)
        if tr is not None and (t_s - tr["t_last"]) <= 2.5:
            tr["t_last"] = t_s
            tr["obs"].append(o)
        else:
            if tr is not None:
                closed_tracks.append(tr)
            open_tracks[key] = {
                "side": key[0],
                "killer": key[1],
                "victim": key[2],
                "t_first": t_s,
                "t_last": t_s,
                "obs": [o],
            }

    closed_tracks.extend(open_tracks.values())

    events: list[dict[str, Any]] = []
    for tr in closed_tracks:
        tr_obs = tr["obs"]
        # Deduplicate multiple hits on exact same timestamp (safety against seam dupes)
        seen_t: set[float] = set()
        uniq_obs: list[dict[str, Any]] = []
        for o in tr_obs:
            ts_r = round(float(o["t_sec"]), 3)
            if ts_r not in seen_t:
                seen_t.add(ts_r)
                uniq_obs.append(o)
        n_frames = len(uniq_obs)
        is_end_kill = game_end_sec is not None and tr["t_last"] >= (game_end_sec - 2.0)
        min_req = 2 if is_end_kill else 3
        if n_frames < min_req:
            continue

        killer_id = tr["killer"]
        victim_id = tr["victim"]
        k_med = float(np.median([float(o["k_score"]) for o in uniq_obs]))
        v_med = float(np.median([float(o["v_score"]) for o in uniq_obs]))

        # Multi-frame contiguous right-to-left assist consensus
        assist_champs: list[str] = []
        assigned = {killer_id}
        for slot in (0, 1, 2, 3):
            slot_votes: Counter[str] = Counter()
            slot_scores: dict[str, list[float]] = {}
            for o in uniq_obs:
                for entry in o.get("assists", ()):
                    s_idx, ac, a_sc = int(entry[0]), str(entry[1]), float(entry[2])
                    if s_idx == slot and ac not in assigned:
                        slot_votes[ac] += 1
                        slot_scores.setdefault(ac, []).append(a_sc)
            if not slot_votes:
                break
            top_c, top_n = slot_votes.most_common(1)[0]
            med_sc = float(np.median(slot_scores[top_c]))
            frac = top_n / max(1, n_frames)
            if slot == 3:
                ok = frac >= 0.50 and med_sc >= 0.65
            else:
                ok = frac >= 0.45 and med_sc >= 0.62
            if not ok:
                break
            assist_champs.append(top_c)
            assigned.add(top_c)

        events.append({
            "t_first": round(float(tr["t_first"]), 2),
            "t_last": round(float(tr["t_last"]), 2),
            "n_frames": n_frames,
            "side": tr["side"],
            "killer_champ": killer_id,
            "victim_champ": victim_id,
            "assist_champs": assist_champs,
            "k_med": round(k_med, 3),
            "v_med": round(v_med, 3),
        })

    events.sort(key=lambda e: (e["t_first"], e["side"], e["killer_champ"], e["victim_champ"]))
    return events


def _nearest_game_clock(df_obs: pd.DataFrame, t_sec: float) -> int | None:
    if df_obs.empty or "game_clock_sec" not in df_obs.columns:
        return None
    ts = df_obs["t_sec"].to_numpy(dtype=np.float64)
    idx = int(np.argmin(np.abs(ts - t_sec)))
    raw_v = df_obs.iloc[idx].get("game_clock_sec")
    raw_clk = int(raw_v) if pd.notna(raw_v) else None
    # Guard against transient single-second game_clock OCR glitches using median game-time offset
    gc_valid = df_obs["game_clock_sec"].notna()
    if int(gc_valid.sum()) >= 20:
        offsets = (
            df_obs.loc[gc_valid, "t_sec"].to_numpy(dtype=np.float64)
            - df_obs.loc[gc_valid, "game_clock_sec"].to_numpy(dtype=np.float64)
        )
        med_off = float(np.median(offsets))
        est_clk = max(0, int(round(t_sec - med_off)))
        if raw_clk is None or abs(raw_clk - est_clk) > 10:
            return est_clk
    return raw_clk


def build_kill_events(
    df_live: pd.DataFrame,
    kill_feed_events: list[dict[str, Any]],
    roster: list[dict[str, Any]],
    blue_team: str,
    red_team: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Fuse top-HUD kill score increments 1-to-1 with aggregated top-right kill-feed events."""
    roster_map: dict[tuple[str, str], dict[str, Any]] = {}
    for p in roster:
        roster_map[(str(p["side"]), str(p["champion_id"]))] = {
            "name": str(p["name"]),
            "champion_id": str(p["champion_id"]),
            "champion_name": str(p.get("champion_name") or p["champion_id"]),
            "role": str(p.get("role", "")),
        }

    kf_list = list(kill_feed_events or [])
    kf_used = [False] * len(kf_list)
    kill_events: list[dict[str, Any]] = []
    matched_count = 0
    unmatched_count = 0

    for col, side, opp_side, team in (
        ("blue_kills", "blue", "red", blue_team),
        ("red_kills", "red", "blue", red_team),
    ):
        if col not in df_live.columns:
            continue
        if "kills_occluded" in df_live.columns:
            obs = df_live[~df_live["kills_occluded"].fillna(False).astype(bool)].reset_index(drop=True)
        else:
            obs = df_live.reset_index(drop=True)
        if obs.empty:
            continue

        cur: int | None = None
        cand: int | None = None
        streak = 0
        n_obs = len(obs)

        for idx, r in obs.iterrows():
            v = r[col]
            if pd.isna(v):
                continue
            iv = int(v)
            if iv < 0 or iv > 99:
                continue
            if cur is None:
                cur = iv
                continue
            if iv > cur:
                if cand == iv:
                    streak += 1
                else:
                    cand = iv
                    streak = 1
                is_end_hold = (idx == n_obs - 1 and streak >= 2)
                if streak >= 4 or is_end_hold:
                    r0 = obs.iloc[max(0, idx - streak + 1)]
                    t_trans = float(r0["t_sec"])
                    delta = iv - cur

                    # Find up to `delta` unmatched kill-feed events on `side` within [-5.0s, +3.0s]
                    cands_kf: list[int] = []
                    for ki, kf in enumerate(kf_list):
                        if kf_used[ki] or kf["side"] != side:
                            continue
                        if (t_trans - 5.0) <= float(kf["t_first"]) <= (t_trans + 3.0):
                            cands_kf.append(ki)
                    cands_kf.sort(key=lambda ki: float(kf_list[ki]["t_first"]))
                    chosen_kf = cands_kf[:delta]

                    for k_off in range(delta):
                        val_k = cur + 1 + k_off
                        if k_off < len(chosen_kf):
                            ki = chosen_kf[k_off]
                            kf_used[ki] = True
                            kf = kf_list[ki]
                            matched_count += 1
                            t_ev = round(float(kf["t_first"]), 1)
                            clk_ev = _nearest_game_clock(obs, t_ev)
                            k_info = roster_map.get((side, kf["killer_champ"]), {
                                "name": kf["killer_champ"],
                                "champion_id": kf["killer_champ"],
                                "champion_name": kf["killer_champ"],
                            })
                            v_info = roster_map.get((opp_side, kf["victim_champ"]), {
                                "name": kf["victim_champ"],
                                "champion_id": kf["victim_champ"],
                                "champion_name": kf["victim_champ"],
                            })
                            assists_out = []
                            for ac in kf.get("assist_champs", []):
                                a_info = roster_map.get((side, ac), {
                                    "name": ac,
                                    "champion_id": ac,
                                    "champion_name": ac,
                                })
                                assists_out.append({
                                    "player": a_info["name"],
                                    "champion_id": a_info["champion_id"],
                                    "champion_name": a_info["champion_name"],
                                })
                            kill_events.append({
                                "t_sec": t_ev,
                                "t_hms": fmt_hms(t_ev),
                                "game_clock_sec": clk_ev,
                                "type": "kill",
                                "side": side,
                                "team": team,
                                "value": val_k,
                                "killer": k_info["name"],
                                "killer_champ": k_info["champion_id"],
                                "killer_name": k_info["champion_name"],
                                "victim": v_info["name"],
                                "victim_champ": v_info["champion_id"],
                                "victim_name": v_info["champion_name"],
                                "assists": assists_out,
                                "first_blood": False,
                                "kill_feed_verified": True,
                                "detail": "",
                                "label": f"{k_info['name']} ({k_info['champion_name']}) killed {v_info['name']} ({v_info['champion_name']})",
                            })
                        else:
                            unmatched_count += 1
                            t_ev = round(t_trans, 1)
                            clk_ev = int(r0["game_clock_sec"]) if pd.notna(r0.get("game_clock_sec")) else None
                            kill_events.append({
                                "t_sec": t_ev,
                                "t_hms": fmt_hms(t_ev),
                                "game_clock_sec": clk_ev,
                                "type": "kill",
                                "side": side,
                                "team": team,
                                "value": val_k,
                                "killer": None,
                                "killer_champ": None,
                                "killer_name": None,
                                "victim": None,
                                "victim_champ": None,
                                "victim_name": None,
                                "assists": [],
                                "first_blood": False,
                                "kill_feed_verified": False,
                                "detail": "during_replay",
                                "label": f"{team} Kill #{val_k} (during replay)",
                            })
                    cur = iv
                    cand = None
                    streak = 0
            else:
                cand = None
                streak = 0

    kill_events.sort(key=lambda e: (e["t_sec"], e["value"]))
    if kill_events:
        fb = kill_events[0]
        fb["first_blood"] = True
        if fb["detail"] != "during_replay":
            fb["detail"] = "first_blood"

    stats = {
        "kill_feed_events_detected": len(kf_list),
        "kill_events_total": len(kill_events),
        "kill_events_matched_to_feed": matched_count,
        "kill_events_unmatched_replay": unmatched_count,
        "kill_feed_events_unused": sum(1 for u in kf_used if not u),
    }
    return kill_events, stats
