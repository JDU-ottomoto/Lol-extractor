#!/usr/bin/env python3
"""Proof-of-concept Pick Phase (Draft) analyzer for LoL Esports VODs (Worlds 2026 layout).

Extracts a time-synchronized parallel data feed from Champ Select:
  - Teams (blue side / red side tri-codes, coaches, 1st/2nd pick order)
  - Patch version (e.g. "26.20")
  - BO format & live series score (BO1 -> null score, BO3 / BO5 -> "L-R" from HUD pips)
  - Blue & red bans (5 slots each, square icon NCC matching with diagonal slash mask)
  - Blue & red players (5 slots each: name via batched Windows OCR, role via icon NCC,
    champion via SIFT matching against Data Dragon loading + splash art with flip check)
  - Timestamped timeline snapshots & event deltas (ban_locked, pick_locked, champion_swapped)

Outputs alongside the video (or in --out-dir):
  - <stem>.draft_feed.json     Structured parallel data feed
  - <stem>.draft_summary.png   Annotated visual verification contact sheet
  - <stem>.draft_viewer.html   Interactive video + live synchronized draft panel

Usage:
    python scripts/analyze_draft.py <video.mp4> [--step 2.0] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import pickle
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DDRAGON_ROOT = ROOT_DIR / "data" / "ddragon"
ROLES_DIR = Path(__file__).resolve().parent / "profiles" / "worlds_2026_roles"
ROLE_NAMES = ("top", "jungle", "mid", "bot", "support")

# Base layout coordinates for 1920x1080 Worlds 2026 broadcast draft overlay.
BASE_W = 1920
BASE_H = 1080
CARD_Y0, CARD_Y1 = 790, 1080
CARD_W = 160
LEFT_CARD_X0 = [0, 160, 320, 480, 640]
RIGHT_CARD_X0 = [1120, 1280, 1440, 1600, 1760]

BAN_Y0, BAN_Y1 = 710, 778
LEFT_BAN_X0 = [3, 75, 147, 219, 291]
RIGHT_BAN_X0 = [1562, 1634, 1706, 1778, 1850]
BAN_W = 68

COACH_Y0, COACH_Y1 = 672, 702
LEFT_COACH_X = (0, 380)
RIGHT_COACH_X = (1540, 1920)

CENTER_X = (799, 1120)
PIPS_Y = (835, 862)
LEFT_PIPS_X = (805, 920)
RIGHT_PIPS_X = (1000, 1115)

PICK_ORDER_Y = (862, 892)
PICK_ORDER_L_X = (805, 940)
PICK_ORDER_R_X = (980, 1115)
PICK_ARROW_BOX = (946, 865, 974, 890)  # x0, y0, x1, y1

TEAM_Y = (990, 1052)
TEAM_L_X = (800, 935)
TEAM_R_X = (985, 1120)
PATCH_Y = (1048, 1079)
PATCH_X = (855, 1065)

BAN_TEMPLATE_SIZE = 64
PICK_MATCH_Y1 = 225  # Relative to CARD_Y0 (avoids player name & role icon corner)
DEFAULT_DDRAGON_VERSION = "16.20.1"


def fmt_hms(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def run_ffprobe_info(path: Path) -> dict[str, Any]:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,duration:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(res.stdout)
    st = info["streams"][0]
    dur = float(st.get("duration") or info.get("format", {}).get("duration") or 0.0)
    num, den = st.get("r_frame_rate", "60/1").split("/")
    fps = float(num) / float(den) if float(den) else 60.0
    return {
        "width": int(st["width"]),
        "height": int(st["height"]),
        "fps": round(fps, 3),
        "duration_sec": round(dur, 2),
    }


def extract_frame_bgr(video: Path, t_sec: float, w: int = BASE_W, h: int = BASE_H) -> np.ndarray | None:
    """Fast seek + single-frame decode via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, t_sec):.2f}",
        "-i",
        str(video),
        "-frames:v",
        "1",
        "-vf",
        f"scale={w}:{h}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    expected = w * h * 3
    if res.returncode != 0 or len(res.stdout) < expected:
        return None
    return np.frombuffer(res.stdout[:expected], dtype=np.uint8).reshape((h, w, 3)).copy()


def stream_draft_frames(
    video: Path, start_sec: float, end_sec: float, step_sec: float, w: int = BASE_W, h: int = BASE_H
):
    """Stream frames at 1/step_sec fps from [start_sec, end_sec] in a single ffmpeg pass."""
    dur = max(0.5, end_sec - start_sec)
    fps_expr = f"1/{step_sec:.4f}"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_sec):.2f}",
        "-t",
        f"{dur:.2f}",
        "-i",
        str(video),
        "-vf",
        f"fps={fps_expr},scale={w}:{h}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = w * h * 3
    idx = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()
            t_sec = start_sec + idx * step_sec
            idx += 1
            yield t_sec, frame
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def is_draft_frame(frame: np.ndarray) -> bool:
    """Quick check that the Worlds 2026 draft overlay is present on screen."""
    # Center panel is pure black with bright white bottom text & logos.
    center = frame[790:1080, 800:1120]
    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
    dark_frac = float((gray < 20).mean())
    bright_frac = float((gray > 180).mean())
    # Coach strips are solid dark bars above the ban icons.
    l_coach = frame[COACH_Y0:COACH_Y1, 20:360]
    r_coach = frame[COACH_Y0:COACH_Y1, 1560:1900]
    coach_dark = float((l_coach.mean() < 75) and (r_coach.mean() < 75))
    # Bottom card divider lines around y=820..1060 stay bright/distinct.
    return dark_frac > 0.65 and 0.06 < bright_frac < 0.35 and coach_dark > 0.5


def is_ban_slot_empty(crop: np.ndarray) -> bool:
    """Empty ban slots are uniform solid blue (left) or solid red (right) with a diagonal slash."""
    inner = crop[8:-8, 8:-8]
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    # Remove the bright white diagonal slash before measuring color uniformity.
    non_white = hsv[:, :, 1] > 45
    if non_white.mean() < 0.55:
        return False
    hue = hsv[:, :, 0][non_white]
    sat = hsv[:, :, 1][non_white]
    val = hsv[:, :, 2][non_white]
    # Solid blue/red empty slot has very low std in saturation & value!
    blue_red = ((hue >= 95) & (hue <= 125)) | (hue <= 12) | (hue >= 168)
    if blue_red.mean() > 0.90 and float(val.std()) < 22.0 and float(sat.std()) < 28.0:
        return True
    # Also handle completely black/unfilled transition slots.
    if float(inner.mean()) < 18.0:
        return True
    return False


def is_pick_card_empty(card: np.ndarray) -> bool:
    """Empty pick cards show a dark subtle checkerboard pattern."""
    roi = card[10:PICK_MATCH_Y1, 12:CARD_W - 12]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Empty cards have low contrast & low brightness (hover flash turns them bright briefly).
    if float(gray.std()) < 14.0 and float(gray.mean()) < 65.0:
        return True
    # Dark blue/black textured empty slot (check color saturation & vertical edge energy).
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    if float(hsv[:, :, 1].mean()) < 38.0 and float(gray.mean()) < 58.0 and float(gray.std()) < 20.0:
        return True
    return False


def card_signature(card: np.ndarray) -> np.ndarray:
    """Compact downscaled BGR signature of pick portrait area for change detection."""
    roi = card[4:PICK_MATCH_Y1, 8:CARD_W - 8]
    return cv2.resize(roi, (24, 34), interpolation=cv2.INTER_AREA).astype(np.float32)


def ban_signature(crop: np.ndarray) -> np.ndarray:
    return cv2.resize(crop[4:-4, 4:-4], (20, 20), interpolation=cv2.INTER_AREA).astype(np.float32)


def crop_card(frame: np.ndarray, side: str, slot_idx: int) -> np.ndarray:
    x0 = LEFT_CARD_X0[slot_idx] if side == "blue" else RIGHT_CARD_X0[slot_idx]
    return frame[CARD_Y0:CARD_Y1, x0:x0 + CARD_W]


def crop_ban(frame: np.ndarray, side: str, slot_idx: int) -> np.ndarray:
    x0 = LEFT_BAN_X0[slot_idx] if side == "blue" else RIGHT_BAN_X0[slot_idx]
    return frame[BAN_Y0:BAN_Y1, x0:x0 + BAN_W]


# ---------------------------------------------------------------------------
# Batched Windows OCR (zero external dependencies)
# ---------------------------------------------------------------------------

def run_windows_ocr_batch(items: list[tuple[str, np.ndarray]]) -> dict[str, str]:
    """OCR multiple grayscale white-text-on-dark crops in ONE PowerShell call."""
    if not items:
        return {}

    max_w = max(im.shape[1] for _, im in items) + 120
    pad_y = 38
    total_h = sum(im.shape[0] + pad_y for _, im in items) + pad_y
    canvas = np.full((total_h, max_w), 255, dtype=np.uint8)
    bands: list[tuple[str, int, int]] = []
    y = pad_y
    for lbl, im in items:
        h, w = im.shape[:2]
        inv = 255 - im
        canvas[y:y + h, 60:60 + w] = inv
        bands.append((lbl, y - 10, y + h + 10))
        y += h + pad_y

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        cv2.imwrite(str(tmp_path), canvas)
        escaped = str(tmp_path).replace("'", "''")
        ps_script = f"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' }})[0]
function Await($WinRtTask, $ResultType) {{
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}}
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
$ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$fs = [System.IO.File]::OpenRead('{escaped}')
$stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bmp = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$res = Await ($ocr.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
$out = @()
foreach ($line in $res.Lines) {{
    $y0 = ($line.Words | ForEach-Object {{ $_.BoundingRect.Y }} | Measure-Object -Minimum).Minimum
    $y1 = ($line.Words | ForEach-Object {{ $_.BoundingRect.Y + $_.BoundingRect.Height }} | Measure-Object -Maximum).Maximum
    $out += @{{ y0 = [double]$y0; y1 = [double]$y1; text = [string]$line.Text }}
}}
$stream.Dispose()
$fs.Dispose()
ConvertTo-Json -InputObject $out -Compress
"""
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=30,
        )
        raw = proc.stdout.strip()
        if proc.returncode != 0 or not raw:
            return {}
        lines = json.loads(raw)
        if isinstance(lines, dict):
            lines = [lines]
    finally:
        tmp_path.unlink(missing_ok=True)

    result: dict[str, str] = {}
    for entry in lines:
        yc = 0.5 * (entry["y0"] + entry["y1"])
        txt = str(entry["text"]).strip()
        for lbl, y0, y1 in bands:
            if y0 <= yc <= y1:
                result[lbl] = (result.get(lbl, "") + " " + txt).strip()
                break
    return result


def clean_team_tag(text: str) -> str:
    t = re.sub(r"[^A-Z0-9]", "", text.upper())
    # Common condensed-font OCR fixups
    return t


def clean_patch(text: str) -> str | None:
    m = re.search(r"(\d{2}\.\d{1,2})", text)
    return m.group(1) if m else None


def clean_coach(text: str) -> str | None:
    t = text.upper().strip()
    m = re.search(r"COACH\s*[:;.]?\s*(.+)", t)
    val = m.group(1).strip() if m else t
    val = re.sub(r"[^A-Z0-9_\- ]", "", val).strip()
    return val or None


def clean_player_name(text: str) -> str:
    return re.sub(r"[^A-Z0-9_\-\.]", "", text.upper()).strip()


def extract_team_tags(frame: np.ndarray) -> tuple[str, str]:
    """Read the two large condensed bold team tags in a dedicated OCR call."""
    # Widening ~2.1:1 horizontally converts Worlds condensed font to standard OCR proportions.
    l_crop = cv2.cvtColor(frame[TEAM_Y[0]:TEAM_Y[1], TEAM_L_X[0]:TEAM_L_X[1]], cv2.COLOR_BGR2GRAY)
    r_crop = cv2.cvtColor(frame[TEAM_Y[0]:TEAM_Y[1], TEAM_R_X[0]:TEAM_R_X[1]], cv2.COLOR_BGR2GRAY)
    res_l = ""
    res_r = ""
    for sx, sy in ((1.5, 0.7), (1.8, 0.8), (1.2, 0.6)):
        items = []
        if not res_l:
            items.append(("L_team", cv2.resize(l_crop, (int(l_crop.shape[1] * sx), int(l_crop.shape[0] * sy)), interpolation=cv2.INTER_AREA)))
        if not res_r:
            items.append(("R_team", cv2.resize(r_crop, (int(r_crop.shape[1] * sx), int(r_crop.shape[0] * sy)), interpolation=cv2.INTER_AREA)))
        if not items:
            break
        out = run_windows_ocr_batch(items)
        if not res_l and out.get("L_team"):
            res_l = clean_team_tag(out["L_team"])
        if not res_r and out.get("R_team"):
            res_r = clean_team_tag(out["R_team"])
    return res_l, res_r


def _extract_white_text_gray(bgr_strip: np.ndarray) -> np.ndarray:
    """Isolate crisp white text pixels on dark/colorful champion art to eliminate glow artifacts."""
    hsv = cv2.cvtColor(bgr_strip, cv2.COLOR_BGR2HSV)
    # Keep high-value, low-saturation pixels (white text), fade colorful splash armor/glow to black!
    v = hsv[:, :, 2].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    # Smoothly attenuate saturated pixels so anti-aliased white text edges remain intact.
    weight = np.clip((90.0 - s) / 55.0, 0.0, 1.0)
    out = np.clip(v * weight, 0, 255).astype(np.uint8)
    # Suppress dim background grays below 130.
    out = np.where(out > 130, out, 0).astype(np.uint8)
    return out


def extract_game_text_fields(final_frame: np.ndarray, clean_names_frame: np.ndarray | None = None) -> dict[str, Any]:
    """Read team tags, patch, coaches, and all 10 player names."""
    blue_team, red_team = extract_team_tags(final_frame)

    items: list[tuple[str, np.ndarray]] = []
    # Patch text
    p = cv2.cvtColor(final_frame[PATCH_Y[0]:PATCH_Y[1], PATCH_X[0]:PATCH_X[1]], cv2.COLOR_BGR2GRAY)
    p = cv2.resize(p, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    items.append(("patch", p))

    # Coaches
    for lbl, (x0, x1) in (("L_coach", LEFT_COACH_X), ("R_coach", RIGHT_COACH_X)):
        c = cv2.cvtColor(final_frame[COACH_Y0:COACH_Y1, x0:x1], cv2.COLOR_BGR2GRAY)
        c = cv2.resize(c, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        items.append((lbl, c))

    # Player names: prefer early blank draft frame (pure dark background behind white text!).
    names_src = clean_names_frame if clean_names_frame is not None else final_frame
    for i, x0 in enumerate(LEFT_CARD_X0):
        strip = names_src[830:1072, x0 + 10:x0 + 48]
        s = _extract_white_text_gray(strip)
        s = cv2.rotate(s, cv2.ROTATE_90_CLOCKWISE)
        s = cv2.resize(s, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        items.append((f"L_p{i}", s))
    for i, x0 in enumerate(RIGHT_CARD_X0):
        strip = names_src[830:1072, x0 + 112:x0 + 150]
        s = _extract_white_text_gray(strip)
        s = cv2.rotate(s, cv2.ROTATE_90_CLOCKWISE)
        s = cv2.resize(s, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        items.append((f"R_p{i}", s))

    # 1st/2nd pick labels
    for lbl, (x0, x1) in (("L_order", PICK_ORDER_L_X), ("R_order", PICK_ORDER_R_X)):
        c = cv2.cvtColor(final_frame[PICK_ORDER_Y[0]:PICK_ORDER_Y[1], x0:x1], cv2.COLOR_BGR2GRAY)
        c = cv2.resize(c, (int(c.shape[1] * 1.6), int(c.shape[0] * 1.2)), interpolation=cv2.INTER_CUBIC)
        items.append((lbl, c))

    raw = run_windows_ocr_batch(items)
    blue_players = [clean_player_name(raw.get(f"L_p{i}", "")) for i in range(5)]
    red_players = [clean_player_name(raw.get(f"R_p{i}", "")) for i in range(5)]

    # Per-slot fallback to unmasked grayscale on final_frame if any player name came back blank.
    fb_items: list[tuple[str, np.ndarray]] = []
    for i, x0 in enumerate(LEFT_CARD_X0):
        if not blue_players[i]:
            s = cv2.cvtColor(final_frame[830:1072, x0 + 10:x0 + 48], cv2.COLOR_BGR2GRAY)
            s = cv2.rotate(s, cv2.ROTATE_90_CLOCKWISE)
            fb_items.append((f"L_p{i}", cv2.resize(s, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)))
    for i, x0 in enumerate(RIGHT_CARD_X0):
        if not red_players[i]:
            s = cv2.cvtColor(final_frame[830:1072, x0 + 112:x0 + 150], cv2.COLOR_BGR2GRAY)
            s = cv2.rotate(s, cv2.ROTATE_90_CLOCKWISE)
            fb_items.append((f"R_p{i}", cv2.resize(s, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)))
    if fb_items:
        fb_raw = run_windows_ocr_batch(fb_items)
        for i in range(5):
            if not blue_players[i] and fb_raw.get(f"L_p{i}"):
                blue_players[i] = clean_player_name(fb_raw[f"L_p{i}"])
            if not red_players[i] and fb_raw.get(f"R_p{i}"):
                red_players[i] = clean_player_name(fb_raw[f"R_p{i}"])

    raw["L_team"] = blue_team
    raw["R_team"] = red_team
    return {
        "blue_team": blue_team,
        "red_team": red_team,
        "patch": clean_patch(raw.get("patch", "")),
        "blue_coach": clean_coach(raw.get("L_coach", "")),
        "red_coach": clean_coach(raw.get("R_coach", "")),
        "blue_players": blue_players,
        "red_players": red_players,
        "raw": raw,
    }


def detect_series_pips(frame: np.ndarray, catalog_format: str | None = None) -> dict[str, Any]:
    """Detect BO format and current series score from center panel white pip boxes."""
    def count_side(x0: int, x1: int) -> tuple[int, int]:
        crop = cv2.cvtColor(frame[PIPS_Y[0]:PIPS_Y[1], x0:x1], cv2.COLOR_BGR2GRAY)
        mask = (crop > 120).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[int, int, int, int]] = []
        for cnt in cnts:
            x, y, w, h = cv2.boundingRect(cnt)
            if 18 <= w <= 36 and 10 <= h <= 22:
                boxes.append((x, y, w, h))
        boxes.sort()
        wins = 0
        for x, y, w, h in boxes:
            inner = crop[y + 3:max(y + 4, y + h - 3), x + 3:max(x + 4, x + w - 3)]
            if inner.size > 0 and float(inner.mean()) > 120.0:
                wins += 1
        return len(boxes), wins

    l_total, l_wins = count_side(*LEFT_PIPS_X)
    r_total, r_wins = count_side(*RIGHT_PIPS_X)
    pips_per_team = max(l_total, r_total)

    if pips_per_team == 3:
        bo_format = "BO5"
    elif pips_per_team == 2:
        bo_format = "BO3"
    elif pips_per_team == 0:
        bo_format = "BO1"
    else:
        bo_format = catalog_format or f"BO{pips_per_team * 2 - 1}"

    # If format is explicitly BO1, there is no series score.
    if bo_format == "BO1" or (catalog_format == "BO1" and pips_per_team == 0):
        return {"bo_format": "BO1", "pips_per_team": 0, "score": None}

    return {
        "bo_format": bo_format,
        "pips_per_team": pips_per_team,
        "score": {"blue": l_wins, "red": r_wins, "label": f"{l_wins}-{r_wins}"},
    }


def detect_first_pick_side(frame: np.ndarray) -> str:
    """Center arrow points left (blue 1st pick) or right (red 1st pick)."""
    x0, y0, x1, y1 = PICK_ARROW_BOX
    g = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    mask = (g > 150).astype(np.uint8)
    if mask.sum() < 20:
        return "unknown"
    mid = mask.shape[1] // 2
    left_mass = int(mask[:, :mid].sum())
    right_mass = int(mask[:, mid:].sum())
    # Triangle pointing left has wider base on the RIGHT side (wait: double-check!).
    # On g1_end (blue 2nd pick, red 1st pick): arrow points LEFT towards blue side -> actually
    # triangle points towards blue side? Let's verify visually:
    # g1_end: left='BLUE SIDE', right='2ND PICK', arrow points LEFT (base on right!).
    # g2_end: left='BLUE SIDE', right='1ST PICK', arrow points RIGHT (base on left!).
    return "red" if left_mass > right_mass else "blue"


# ---------------------------------------------------------------------------
# Champion & Role Visual Matchers
# ---------------------------------------------------------------------------

@dataclass
class MatchResult:
    champ_id: str | None
    score: float
    margin: float
    second_id: str | None = None


class DraftMatcher:
    def __init__(self, ddragon_version: str = DEFAULT_DDRAGON_VERSION) -> None:
        self.dd_dir = DDRAGON_ROOT / ddragon_version
        if not (self.dd_dir / "champion.json").exists():
            raise FileNotFoundError(
                f"Data Dragon {ddragon_version} not found at {self.dd_dir}. "
                f"Run: python scripts/fetch_ddragon.py {ddragon_version}"
            )
        self.ddragon_version = ddragon_version
        raw = json.loads((self.dd_dir / "champion.json").read_text(encoding="utf-8"))
        self.champ_names: dict[str, str] = {cid: info["name"] for cid, info in raw["data"].items()}
        self.champ_ids = sorted(self.champ_names.keys())

        # Ban diagonal-slash mask (64x64)
        mask = np.ones((BAN_TEMPLATE_SIZE, BAN_TEMPLATE_SIZE), dtype=np.uint8)
        cv2.line(mask, (4, 4), (BAN_TEMPLATE_SIZE - 5, BAN_TEMPLATE_SIZE - 5), 0, thickness=8)
        self.ban_mask = mask[4:-4, 4:-4].astype(bool)

        # Load ban icon templates (vectorized matrix for ultra-fast dot products)
        ban_vecs = []
        self.ban_ids = []
        for cid in self.champ_ids:
            im = cv2.imread(str(self.dd_dir / "icons" / f"{cid}.png"))
            if im is None:
                continue
            im = cv2.resize(im, (BAN_TEMPLATE_SIZE, BAN_TEMPLATE_SIZE), interpolation=cv2.INTER_AREA)
            v = im[4:-4, 4:-4][self.ban_mask].astype(np.float32).ravel()
            v -= v.mean()
            v /= np.linalg.norm(v) + 1e-6
            ban_vecs.append(v)
            self.ban_ids.append(cid)
        self.ban_matrix = np.stack(ban_vecs, axis=0)  # (N, D)

        # Load role icon templates (grayscale 38x38)
        self.role_tmpls: dict[str, np.ndarray] = {}
        for role in ROLE_NAMES:
            rp = ROLES_DIR / f"{role}.png"
            if rp.exists():
                self.role_tmpls[role] = cv2.imread(str(rp), cv2.IMREAD_GRAYSCALE)

        # Load / build cached SIFT index for loading + splash portraits
        self.sift = cv2.SIFT_create(nfeatures=650)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.pick_index: dict[str, dict[str, np.ndarray]] = self._load_or_build_sift_index()

    def _load_or_build_sift_index(self) -> dict[str, dict[str, np.ndarray]]:
        cache_path = self.dd_dir / "sift_cache_v1.pkl"
        if cache_path.exists():
            with cache_path.open("rb") as f:
                return pickle.load(f)

        print(f"Building SIFT champion index for Data Dragon {self.ddragon_version} (one-time cache)...")
        t0 = time.time()
        idx: dict[str, dict[str, np.ndarray]] = {}
        for cid in self.champ_ids:
            entry: dict[str, np.ndarray] = {}
            ld = cv2.imread(str(self.dd_dir / "loading" / f"{cid}_0.jpg"), cv2.IMREAD_GRAYSCALE)
            if ld is not None:
                ld_c = self.clahe.apply(ld)
                _, d_ld = self.sift.detectAndCompute(ld_c, None)
                if d_ld is not None and len(d_ld) >= 5:
                    entry["loading"] = d_ld.astype(np.float32)
            sp = cv2.imread(str(self.dd_dir / "splash" / f"{cid}_0.jpg"), cv2.IMREAD_GRAYSCALE)
            if sp is not None:
                sp_r = cv2.resize(sp, (800, int(sp.shape[0] * 800 / sp.shape[1])), interpolation=cv2.INTER_AREA)
                sp_c = self.clahe.apply(sp_r)
                _, d_sp = self.sift.detectAndCompute(sp_c, None)
                if d_sp is not None and len(d_sp) >= 5:
                    entry["splash"] = d_sp.astype(np.float32)
            if entry:
                idx[cid] = entry

        with cache_path.open("wb") as f:
            pickle.dump(idx, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Indexed {len(idx)} champions in {time.time() - t0:.2f}s -> {cache_path.name}")
        return idx

    def name_of(self, champ_id: str | None) -> str | None:
        if not champ_id:
            return None
        return self.champ_names.get(champ_id, champ_id)

    def match_role(self, card: np.ndarray) -> tuple[str, float]:
        """Match the white Riot role icon at card-relative (x=59..101, y=230..272)."""
        if not self.role_tmpls:
            return "unknown", 0.0
        # Card is 290x160 (y=790..1080), role icon center sits around x=61..99, y=1022-790=232..270.
        roi = cv2.cvtColor(card[228:274, 57:103], cv2.COLOR_BGR2GRAY)
        best_role = "unknown"
        best_score = -1.0
        for role, tmpl in self.role_tmpls.items():
            res = cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED)
            s = float(res.max())
            if s > best_score:
                best_score = s
                best_role = role
        return best_role, round(best_score, 3)

    def match_ban(self, crop: np.ndarray, forbidden: set[str] | None = None) -> MatchResult:
        if is_ban_slot_empty(crop):
            return MatchResult(None, 0.0, 0.0)
        c = cv2.resize(crop, (BAN_TEMPLATE_SIZE, BAN_TEMPLATE_SIZE), interpolation=cv2.INTER_AREA)
        v = c[4:-4, 4:-4][self.ban_mask].astype(np.float32).ravel()
        v -= v.mean()
        v /= np.linalg.norm(v) + 1e-6
        sims = self.ban_matrix @ v
        order = np.argsort(-sims)
        if forbidden:
            filtered = [i for i in order if self.ban_ids[i] not in forbidden]
            if filtered:
                order = filtered
        best_i = int(order[0])
        sec_i = int(order[1]) if len(order) > 1 else best_i
        s1 = float(sims[best_i])
        s2 = float(sims[sec_i])
        if s1 < 0.50:
            return MatchResult(None, round(s1, 3), round(s1 - s2, 3))
        return MatchResult(self.ban_ids[best_i], round(s1, 3), round(s1 - s2, 3), self.ban_ids[sec_i])

    def _sift_good(self, des_q: np.ndarray, des_t: np.ndarray, ratio: float = 0.74) -> int:
        matches = self.bf.knnMatch(des_q, des_t, k=2)
        good = 0
        for pair in matches:
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                good += 1
        return good

    def match_pick(
        self,
        card: np.ndarray,
        forbidden: set[str] | None = None,
        allow_flip: bool = True,
    ) -> MatchResult:
        if is_pick_card_empty(card):
            return MatchResult(None, 0.0, 0.0)

        roi = cv2.cvtColor(card[0:PICK_MATCH_Y1, 2:CARD_W - 2], cv2.COLOR_BGR2GRAY)
        roi_u = cv2.resize(roi, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        roi_c = self.clahe.apply(roi_u)
        _, des_norm = self.sift.detectAndCompute(roi_c, None)
        if des_norm is None or len(des_norm) < 6:
            return MatchResult(None, 0.0, 0.0)
        des_norm = des_norm.astype(np.float32)

        # Pass 1: score unflipped loading + splash (takes max of the two).
        scores: list[tuple[int, str]] = []
        for cid, entry in self.pick_index.items():
            if forbidden and cid in forbidden:
                continue
            sc = 0
            if "loading" in entry:
                sc = max(sc, self._sift_good(des_norm, entry["loading"]))
            if "splash" in entry:
                sc = max(sc, self._sift_good(des_norm, entry["splash"]))
            scores.append((sc, cid))
        scores.sort(reverse=True)
        best_s, best_id = scores[0]
        sec_s, sec_id = scores[1] if len(scores) > 1 else (0, best_id)

        # Pass 2: if allowed and score isn't an overwhelming match (or could be mirrored duo art like Rakan/Xayah),
        # check horizontally flipped card against the top-20 unflipped or full index!
        if allow_flip and best_s < 80:
            roi_f = cv2.flip(roi_c, 1)
            _, des_flip = self.sift.detectAndCompute(roi_f, None)
            if des_flip is not None and len(des_flip) >= 6:
                des_flip = des_flip.astype(np.float32)
                # Always test Rakan/Xayah duo splash + full scan if best_s < 55
                check_all = best_s < 55
                candidates = self.pick_index.keys() if check_all else [c for _, c in scores[:12]] + ["Rakan", "Xayah"]
                seen = set()
                fscores = list(scores)
                for cid in candidates:
                    if cid in seen or cid not in self.pick_index or (forbidden and cid in forbidden):
                        continue
                    seen.add(cid)
                    entry = self.pick_index[cid]
                    sc = 0
                    if "loading" in entry:
                        sc = max(sc, self._sift_good(des_flip, entry["loading"]))
                    if "splash" in entry:
                        sc = max(sc, self._sift_good(des_flip, entry["splash"]))
                    fscores.append((sc, cid))
                # Keep best score per champion
                best_per_champ: dict[str, int] = {}
                for sc, cid in fscores:
                    if sc > best_per_champ.get(cid, -1):
                        best_per_champ[cid] = sc
                scores = sorted(((sc, cid) for cid, sc in best_per_champ.items()), reverse=True)
                best_s, best_id = scores[0]
                sec_s, sec_id = scores[1] if len(scores) > 1 else (0, best_id)

        if best_s < 10:
            return MatchResult(None, float(best_s), 0.0)
        return MatchResult(best_id, float(best_s), float(best_s - sec_s), sec_id)


# ---------------------------------------------------------------------------
# Draft Timeline Analyzer
# ---------------------------------------------------------------------------

def map_segments_to_trimmed_timeline(seg_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert source timestamps in .segments.json to concatenated trimmed video timestamps."""
    out: list[dict[str, Any]] = []
    offset = 0.0
    for s in seg_data.get("segments", []):
        cs = float(s["clip_start"])
        ce = float(s["clip_end"])
        dur = ce - cs
        out.append({
            "game": int(s["game"]),
            "draft_start_sec": round(offset + max(0.0, float(s["draft_start"]) - cs), 2),
            "draft_end_sec": round(offset + max(0.0, float(s["draft_end"]) - cs), 2),
            "in_game_start_sec": round(offset + max(0.0, float(s["in_game_start"]) - cs), 2),
            "game_end_sec": round(offset + max(0.0, float(s["game_end"]) - cs), 2),
        })
        offset += dur
    return out


def find_clean_final_frame(video: Path, draft_end_sec: float, draft_start_sec: float) -> tuple[float, np.ndarray]:
    """Scan backward from draft_end_sec to grab the last crisp draft overlay frame (post-swap)."""
    candidates = [draft_end_sec - d for d in (8, 12, 16, 20, 26, 32, 40, 50, 65)]
    best_t = max(draft_start_sec, draft_end_sec - 15.0)
    best_frame: np.ndarray | None = None
    for t in candidates:
        if t < draft_start_sec:
            continue
        fr = extract_frame_bgr(video, t)
        if fr is not None and is_draft_frame(fr):
            return t, fr
        if fr is not None and best_frame is None:
            best_frame = fr
            best_t = t
    if best_frame is None:
        fr = extract_frame_bgr(video, max(draft_start_sec, draft_end_sec - 20.0))
        if fr is None:
            raise RuntimeError(f"Could not decode draft frame near {draft_end_sec:.1f}s")
        return max(draft_start_sec, draft_end_sec - 20.0), fr
    return best_t, best_frame


def _card_ncc_sig(card: np.ndarray) -> np.ndarray:
    """Normalized zero-mean portrait signature (28x40 BGR) for ultra-fast swap/lock matching."""
    roi = card[6:PICK_MATCH_Y1 - 20, 8:CARD_W - 8]
    small = cv2.resize(roi, (28, 40), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    small -= small.mean()
    norm = float(np.linalg.norm(small))
    return small / (norm + 1e-6)


def _match_card_against_roster(card: np.ndarray, roster_sigs: dict[str, np.ndarray]) -> tuple[str | None, float]:
    """Match a pick card against a team's 5 confirmed final pick card crops via NCC."""
    if is_pick_card_empty(card):
        return None, 0.0
    v = _card_ncc_sig(card)
    scores: list[tuple[float, str]] = []
    for cid, ref in roster_sigs.items():
        scores.append((float(np.dot(v, ref)), cid))
    if not scores:
        return None, 0.0
    scores.sort(reverse=True)
    best_s, best_cid = scores[0]
    sec_s = scores[1][0] if len(scores) > 1 else 0.0
    if best_s >= 0.58 and (best_s - sec_s) >= 0.10:
        return best_cid, best_s
    return None, best_s


def analyze_game_draft(
    video: Path,
    game_info: dict[str, Any],
    matcher: DraftMatcher,
    step_sec: float = 2.0,
    catalog_format: str | None = None,
    video_duration: float = 0.0,
) -> tuple[dict[str, Any], np.ndarray]:
    gnum = game_info["game"]
    d_start = max(0.0, float(game_info["draft_start_sec"]))
    d_end = min(video_duration - 1.0 if video_duration > 1 else float("inf"), float(game_info["draft_end_sec"]) + 10.0)
    t0 = time.time()
    print(f"\n[Game {gnum}] Analyzing draft {fmt_hms(d_start)} .. {fmt_hms(d_end)} (step={step_sec:.1f}s)", flush=True)

    # Stage 1: Grab the cleanest final draft frame (post-swaps!) & early blank frame (dark bg for player OCR).
    final_t, final_frame = find_clean_final_frame(video, game_info["draft_end_sec"], d_start)
    early_frame = extract_frame_bgr(video, d_start + 5.0)
    names_frame = early_frame if (early_frame is not None and is_draft_frame(early_frame)) else None
    text_info = extract_game_text_fields(final_frame, clean_names_frame=names_frame)
    pip_info = detect_series_pips(final_frame, catalog_format=catalog_format)
    first_pick_side = detect_first_pick_side(final_frame)

    # Disambiguate bans & picks globally (no duplicate bans or picks within the same game).
    used_bans: set[str] = set()
    final_blue_bans = []
    final_red_bans = []
    for side, out_list in (("blue", final_blue_bans), ("red", final_red_bans)):
        for i in range(5):
            crop = crop_ban(final_frame, side, i)
            res = matcher.match_ban(crop, forbidden=used_bans)
            if res.champ_id:
                used_bans.add(res.champ_id)
            out_list.append({
                "slot": i + 1,
                "champion_id": res.champ_id,
                "champion_name": matcher.name_of(res.champ_id),
                "confidence": round(res.score, 3),
                "locked_at_sec": None,
            })

    used_champs = set(used_bans)
    final_blue_players = []
    final_red_players = []
    blue_card_sigs: dict[str, np.ndarray] = {}
    red_card_sigs: dict[str, np.ndarray] = {}
    for side, names, out_list, sig_map in (
        ("blue", text_info["blue_players"], final_blue_players, blue_card_sigs),
        ("red", text_info["red_players"], final_red_players, red_card_sigs),
    ):
        for i in range(5):
            card = crop_card(final_frame, side, i)
            role, role_conf = matcher.match_role(card)
            res = matcher.match_pick(card, forbidden=used_champs, allow_flip=True)
            if res.champ_id:
                used_champs.add(res.champ_id)
                sig_map[res.champ_id] = _card_ncc_sig(card)
            out_list.append({
                "slot": i + 1,
                "name": names[i] if i < len(names) else "",
                "role": role,
                "role_confidence": role_conf,
                "champion_id": res.champ_id,
                "champion_name": matcher.name_of(res.champ_id),
                "confidence": round(res.score, 1),
            })

    # Stage 2: Fast timeline scan across the entire draft using cached final ban & card signatures!
    allowed_blue_bans = {b["champion_id"] for b in final_blue_bans if b["champion_id"]}
    allowed_red_bans = {b["champion_id"] for b in final_red_bans if b["champion_id"]}
    # Pre-cache ban icon signatures directly from the final frame too (handles any icon quirk!)
    blue_ban_sigs = {b["champion_id"]: ban_signature(crop_ban(final_frame, "blue", b["slot"] - 1)) for b in final_blue_bans if b["champion_id"]}
    red_ban_sigs = {b["champion_id"]: ban_signature(crop_ban(final_frame, "red", b["slot"] - 1)) for b in final_red_bans if b["champion_id"]}

    def fast_ban_match(crop: np.ndarray, ref_sigs: dict[str, np.ndarray], allowed: set[str]) -> str | None:
        if is_ban_slot_empty(crop):
            return None
        sig = ban_signature(crop)
        best_cid = None
        best_err = 1e9
        for cid, ref in ref_sigs.items():
            err = float(np.abs(sig - ref).mean())
            if err < best_err:
                best_err = err
                best_cid = cid
        if best_err < 28.0:
            return best_cid
        # Fallback to DDragon icon dot-product restricted to this team's bans
        res = matcher.match_ban(crop)
        return res.champ_id if res.champ_id in allowed and res.score >= 0.60 else None

    timeline: list[dict[str, Any]] = []
    first_draft_t: float | None = None
    last_draft_t: float | None = None

    for t_sec, frame in stream_draft_frames(video, d_start, d_end, step_sec):
        if not is_draft_frame(frame):
            continue
        if first_draft_t is None:
            first_draft_t = t_sec
        last_draft_t = t_sec

        blue_bans = [fast_ban_match(crop_ban(frame, "blue", i), blue_ban_sigs, allowed_blue_bans) for i in range(5)]
        red_bans = [fast_ban_match(crop_ban(frame, "red", i), red_ban_sigs, allowed_red_bans) for i in range(5)]
        blue_picks = [_match_card_against_roster(crop_card(frame, "blue", i), blue_card_sigs)[0] for i in range(5)]
        red_picks = [_match_card_against_roster(crop_card(frame, "red", i), red_card_sigs)[0] for i in range(5)]

        # Also update final frame if this frame is actually later and still a clean draft frame
        if t_sec > final_t:
            final_t = t_sec

        n_bans = sum(1 for x in blue_bans + red_bans if x)
        n_picks = sum(1 for x in blue_picks + red_picks if x)
        phase = "complete" if (n_bans >= 10 and n_picks >= 10) else ("pick" if n_picks > 0 else "ban")

        timeline.append({
            "t_sec": round(t_sec, 1),
            "t_hms": fmt_hms(t_sec),
            "phase": phase,
            "blue_bans": blue_bans,
            "red_bans": red_bans,
            "blue_picks": blue_picks,
            "red_picks": red_picks,
        })

    # Clean, debounced lock & swap timeline events relative to confirmed final roster!
    clean_events = _build_clean_events(timeline, final_blue_bans, final_red_bans, final_blue_players, final_red_players, matcher)
    # Populate locked_at_sec on ban entries
    for ev in clean_events:
        if ev["type"] == "ban_locked":
            target = final_blue_bans if ev["side"] == "blue" else final_red_bans
            for b in target:
                if b["champion_id"] == ev["champion_id"] and b["locked_at_sec"] is None:
                    b["locked_at_sec"] = ev["t_sec"]
    if last_draft_t is not None:
        clean_events.append({
            "t_sec": round(last_draft_t, 1),
            "t_hms": fmt_hms(last_draft_t),
            "type": "draft_complete",
            "side": None,
            "summary": f"{text_info['blue_team']} vs {text_info['red_team']} draft complete",
        })

    blue_order = "1ST PICK" if first_pick_side == "blue" else ("2ND PICK" if first_pick_side == "red" else None)
    red_order = "2ND PICK" if first_pick_side == "blue" else ("1ST PICK" if first_pick_side == "red" else None)

    result = {
        "game": gnum,
        "draft_start_sec": round(first_draft_t or d_start, 2),
        "draft_end_sec": round(last_draft_t or final_t, 2),
        "in_game_start_sec": game_info.get("in_game_start_sec"),
        "game_end_sec": game_info.get("game_end_sec"),
        "bo_format": pip_info["bo_format"],
        "series_score": pip_info["score"],
        "patch": text_info["patch"],
        "blue_side": {
            "team": text_info["blue_team"],
            "coach": text_info["blue_coach"],
            "pick_order": blue_order,
            "bans": final_blue_bans,
            "players": final_blue_players,
        },
        "red_side": {
            "team": text_info["red_team"],
            "coach": text_info["red_coach"],
            "pick_order": red_order,
            "bans": final_red_bans,
            "players": final_red_players,
        },
        "events": clean_events,
        "timeline": timeline,
    }

    elapsed = time.time() - t0
    score_str = pip_info["score"]["label"] if pip_info["score"] else "N/A"
    print(
        f"  [{elapsed:.1f}s] {result['blue_side']['team']} vs {result['red_side']['team']} | "
        f"{result['bo_format']} ({score_str}) | Patch {result['patch']} | {len(timeline)} snapshots, {len(clean_events)} events",
        flush=True,
    )
    print("  Blue bans :", [b["champion_name"] for b in final_blue_bans], flush=True)
    print("  Red  bans :", [b["champion_name"] for b in final_red_bans], flush=True)
    print("  Blue picks:", [(p["role"], p["name"], p["champion_name"]) for p in final_blue_players], flush=True)
    print("  Red  picks:", [(p["role"], p["name"], p["champion_name"]) for p in final_red_players], flush=True)

    return result, final_frame


def _build_clean_events(
    timeline: list[dict[str, Any]],
    final_blue_bans: list[dict[str, Any]],
    final_red_bans: list[dict[str, Any]],
    final_blue_players: list[dict[str, Any]],
    final_red_players: list[dict[str, Any]],
    matcher: DraftMatcher,
) -> list[dict[str, Any]]:
    """Build noise-free ban_locked / pick_locked / champion_swapped events with 2-frame debounce."""
    events: list[dict[str, Any]] = []
    valid_bans_b = {b["champion_id"] for b in final_blue_bans if b["champion_id"]}
    valid_bans_r = {b["champion_id"] for b in final_red_bans if b["champion_id"]}
    valid_picks_b = {p["champion_id"] for p in final_blue_players if p["champion_id"]}
    valid_picks_r = {p["champion_id"] for p in final_red_players if p["champion_id"]}
    names_b = [p["name"] or f"P{p['slot']}" for p in final_blue_players]
    names_r = [p["name"] or f"P{p['slot']}" for p in final_red_players]

    # Stabilize per-slot sequences: keep a pick/ban only once it holds for >=2 consecutive samples.
    def stabilize(seq: list[str | None]) -> list[str | None]:
        out: list[str | None] = []
        last_stable: str | None = None
        for i, v in enumerate(seq):
            if v is None:
                out.append(None)
                continue
            nxt = seq[i + 1] if i + 1 < len(seq) else v
            prv = seq[i - 1] if i - 1 >= 0 else None
            if v == nxt or v == prv:
                last_stable = v
            out.append(last_stable if v != last_stable and v != nxt else v)
        return out

    n = len(timeline)
    if n == 0:
        return events

    stab_bb = [stabilize([s["blue_bans"][i] for s in timeline]) for i in range(5)]
    stab_rb = [stabilize([s["red_bans"][i] for s in timeline]) for i in range(5)]
    stab_bp = [stabilize([s["blue_picks"][i] for s in timeline]) for i in range(5)]
    stab_rp = [stabilize([s["red_picks"][i] for s in timeline]) for i in range(5)]

    seen_bans: set[tuple[str, str]] = set()
    seen_picks: set[tuple[str, str]] = set()
    confirmed_slot_champ: dict[tuple[str, int], str | None] = {}

    for ti, snap in enumerate(timeline):
        t_sec = snap["t_sec"]
        t_hms = snap["t_hms"]
        for side, mat, valid in (("blue", stab_bb, valid_bans_b), ("red", stab_rb, valid_bans_r)):
            for i in range(5):
                cid = mat[i][ti]
                if cid and cid in valid and (side, cid) not in seen_bans:
                    seen_bans.add((side, cid))
                    events.append({
                        "t_sec": t_sec,
                        "t_hms": t_hms,
                        "type": "ban_locked",
                        "side": side,
                        "slot": i + 1,
                        "champion_id": cid,
                        "champion_name": matcher.name_of(cid),
                    })
        for side, mat, valid, pnames in (
            ("blue", stab_bp, valid_picks_b, names_b),
            ("red", stab_rp, valid_picks_r, names_r),
        ):
            for i in range(5):
                cid = mat[i][ti]
                if not cid or cid not in valid:
                    continue
                key = (side, i)
                prev_c = confirmed_slot_champ.get(key)
                if (side, cid) not in seen_picks:
                    seen_picks.add((side, cid))
                    events.append({
                        "t_sec": t_sec,
                        "t_hms": t_hms,
                        "type": "pick_locked",
                        "side": side,
                        "slot": i + 1,
                        "player": pnames[i],
                        "champion_id": cid,
                        "champion_name": matcher.name_of(cid),
                    })
                    confirmed_slot_champ[key] = cid
                elif prev_c and prev_c != cid:
                    events.append({
                        "t_sec": t_sec,
                        "t_hms": t_hms,
                        "type": "champion_swapped",
                        "side": side,
                        "slot": i + 1,
                        "player": pnames[i],
                        "from_champion": matcher.name_of(prev_c),
                        "champion_id": cid,
                        "champion_name": matcher.name_of(cid),
                    })
                    confirmed_slot_champ[key] = cid
                elif prev_c is None:
                    confirmed_slot_champ[key] = cid

    events.sort(key=lambda e: e["t_sec"])
    return events


# ---------------------------------------------------------------------------
# Annotated Contact Sheet & Interactive HTML Viewer
# ---------------------------------------------------------------------------

def save_summary_sheet(game_results: list[tuple[dict[str, Any], np.ndarray]], out_path: Path) -> None:
    """Create a crisp visual verification sheet showing every game's final draft & extracted labels."""
    panels: list[np.ndarray] = []
    pw, ph = 1280, 420
    for g, frame in game_results:
        # Take bottom portion of real broadcast draft overlay (bans + cards + center panel).
        crop = frame[655:1080, :]
        panel = cv2.resize(crop, (pw, 283), interpolation=cv2.INTER_AREA)
        header = np.zeros((ph - 283, pw, 3), dtype=np.uint8)
        header[:] = (22, 24, 30)

        bs = g["blue_side"]
        rs = g["red_side"]
        sc = g["series_score"]["label"] if g["series_score"] else "BO1"
        title = (
            f"GAME {g['game']}  |  {bs['team']} vs {rs['team']}  |  {g['bo_format']}  Score: {sc}  |  "
            f"Patch {g['patch'] or '?'}  |  Draft {fmt_hms(g['draft_start_sec'])} - {fmt_hms(g['draft_end_sec'])}"
        )
        cv2.putText(header, title, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

        bb = ", ".join(b["champion_name"] or "-" for b in bs["bans"])
        rb = ", ".join(b["champion_name"] or "-" for b in rs["bans"])
        cv2.putText(header, f"BLUE BANS: {bb}", (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 195, 255), 1, cv2.LINE_AA)
        cv2.putText(header, f"RED  BANS: {rb}", (650, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 130, 130), 1, cv2.LINE_AA)

        bp = "  |  ".join(f"{p['role'][:3].upper()} {p['name']}: {p['champion_name'] or '-'}" for p in bs["players"])
        rp = "  |  ".join(f"{p['role'][:3].upper()} {p['name']}: {p['champion_name'] or '-'}" for p in rs["players"])
        cv2.putText(header, f"BLUE: {bp}", (20, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 230, 255), 1, cv2.LINE_AA)
        cv2.putText(header, f"RED : {rp}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 215, 215), 1, cv2.LINE_AA)

        panels.append(np.vstack([header, panel]))

    if panels:
        sheet = np.vstack(panels)
        cv2.imwrite(str(out_path), sheet)


def _img_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def generate_html_viewer(feed: dict[str, Any], video_path: Path, dd_dir: Path, out_path: Path) -> None:
    """Generate a self-contained HTML POC viewer synced with the local video."""
    # Collect only champions referenced in this feed so the standalone HTML stays lightweight!
    referenced: set[str] = set()
    for g in feed["games"]:
        for side_key in ("blue_side", "red_side"):
            for b in g[side_key]["bans"]:
                if b["champion_id"]:
                    referenced.add(b["champion_id"])
            for p in g[side_key]["players"]:
                if p["champion_id"]:
                    referenced.add(p["champion_id"])
        for snap in g["timeline"]:
            for arr in (snap["blue_bans"], snap["red_bans"], snap["blue_picks"], snap["red_picks"]):
                for cid in arr:
                    if cid:
                        referenced.add(cid)

    icon_map: dict[str, str] = {}
    name_map: dict[str, str] = {}
    dd_meta = json.loads((dd_dir / "champion.json").read_text(encoding="utf-8"))["data"]
    for cid in sorted(referenced):
        icon_map[cid] = _img_data_uri(dd_dir / "icons" / f"{cid}.png")
        name_map[cid] = dd_meta.get(cid, {}).get("name", cid)

    role_svg = {
        "top": '<svg viewBox="0 0 24 24" class="role-ico"><path fill="currentColor" d="M4 4h14l-3 3H7v8l-3 3V4zm4 4h8v8H8V8zm12-1v13H7l3-3h7V10l3-3z" opacity=".35"/><path fill="currentColor" d="M4 4h14l-3 3H7v8l-3 3V4z"/></svg>',
        "jungle": '<svg viewBox="0 0 24 24" class="role-ico"><path fill="currentColor" d="M6 4c2.8 3.2 4.5 7.4 4.8 11.4-.9 1.6-2 3.1-3.3 4.6-.4-3.7-1.6-7.3-3.5-10.5.7 1 1.3 2.1 1.8 3.3C5.8 9.6 5.9 6.8 6 4zm12 0c.1 2.8.2 5.6.2 8.8.5-1.2 1.1-2.3 1.8-3.3-1.9 3.2-3.1 6.8-3.5 10.5-1.3-1.5-2.4-3-3.3-4.6C13.5 11.4 15.2 7.2 18 4zm-6 1c1.1 2.6 1.7 5.4 1.8 8.2-.6 1.5-1.2 2.8-1.8 4-.6-1.2-1.2-2.5-1.8-4 .1-2.8.7-5.6 1.8-8.2z"/></svg>',
        "mid": '<svg viewBox="0 0 24 24" class="role-ico"><path fill="currentColor" d="M4 4h11l-3 3H7v5l-3 3V4zm16 16H9l3-3h5v-5l3-3v11z" opacity=".3"/><path fill="currentColor" d="M19 4h-3L4 16v4h4L20 8V4h-1z"/></svg>',
        "bot": '<svg viewBox="0 0 24 24" class="role-ico"><path fill="currentColor" d="M4 4h13l-3 3H7v7l-3 3V4zm4 4h8v8H8V8z" opacity=".3"/><path fill="currentColor" d="M20 20H6l3-3h8V9l3-3v14z"/></svg>',
        "support": '<svg viewBox="0 0 24 24" class="role-ico"><path fill="currentColor" d="M12 3l2.5 3.5L12 10 9.5 6.5 12 3zm-8 4h5l1.5 2.5L7.5 12 4 9.5V7zm16 0v2.5L16.5 12l-3-2.5L15 7h5zm-8 4l2.5 2-1.5 8h-2l-1.5-8L12 11z"/></svg>',
    }

    try:
        rel_video = os.path.relpath(video_path, out_path.parent).replace("\\", "/")
    except ValueError:
        rel_video = video_path.name

    payload_json = json.dumps(
        {"feed": feed, "icons": icon_map, "names": name_map, "role_svg": role_svg},
        ensure_ascii=False,
    ).replace("</", "<\\/")

    title_text = html.escape(f"Pick Phase POC — {video_path.stem}")

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{title_text}</title>
<style>
  :root {{
    --bg: #0b0e14;
    --panel: #131823;
    --panel-2: #19202e;
    --border: #273142;
    --text: #eef2f7;
    --muted: #93a1b8;
    --blue: #3b82f6;
    --red: #ef4444;
    --gold: #f5c451;
    --ok: #22c55e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); min-height: 100vh;
    display: flex; flex-direction: column;
  }}
  header {{
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    padding: 12px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
  }}
  .brand {{ font-weight: 700; letter-spacing: .04em; font-size: 14px; color: var(--gold); }}
  .game-tabs {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .tab {{
    background: var(--panel-2); color: var(--muted); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600;
  }}
  .tab.active {{ color: #fff; border-color: var(--gold); background: #262b38; }}
  .file-btn {{
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    padding: 6px 10px; border-radius: 6px; font-size: 12px; cursor: pointer;
  }}
  main {{
    flex: 1; display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(380px, 1fr);
    gap: 14px; padding: 14px; align-items: start;
  }}
  @media (max-width: 1120px) {{ main {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
  }}
  video {{ width: 100%; display: block; background: #000; max-height: 62vh; }}
  .controls-bar {{
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 10px 12px; border-top: 1px solid var(--border); font-size: 12px; color: var(--muted);
  }}
  .events-wrap {{ padding: 12px; max-height: 220px; overflow-y: auto; }}
  .events-title {{ font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); margin-bottom: 8px; }}
  .event-list {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .ev {{
    display: inline-flex; align-items: center; gap: 5px; font-size: 11px;
    padding: 4px 8px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--text); cursor: pointer;
  }}
  .ev:hover {{ border-color: var(--gold); }}
  .ev.blue {{ border-left: 3px solid var(--blue); }}
  .ev.red {{ border-left: 3px solid var(--red); }}
  .ev.active {{ background: #263147; border-color: var(--gold); }}
  .ev .t {{ color: var(--muted); font-variant-numeric: tabular-nums; }}
  .feed-head {{
    padding: 14px 16px; border-bottom: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 10px;
  }}
  .match-row {{
    display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 10px;
  }}
  .team-box {{ display: flex; flex-direction: column; gap: 4px; }}
  .team-box.right {{ align-items: flex-end; text-align: right; }}
  .team-name {{ font-size: 26px; font-weight: 800; letter-spacing: .03em; line-height: 1; }}
  .team-sub {{ font-size: 11px; color: var(--muted); }}
  .pips {{ display: flex; gap: 4px; margin-top: 2px; }}
  .pip {{ width: 18px; height: 9px; border: 1.5px solid #cbd5e1; border-radius: 1px; }}
  .pip.won {{ background: #f8fafc; }}
  .center-meta {{ text-align: center; }}
  .bo-badge {{
    display: inline-block; font-size: 11px; font-weight: 700; padding: 2px 8px;
    border-radius: 4px; background: var(--panel-2); border: 1px solid var(--border); color: var(--gold);
  }}
  .score-txt {{ font-size: 20px; font-weight: 800; font-variant-numeric: tabular-nums; margin-top: 3px; }}
  .patch-txt {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .phase-bar {{
    display: flex; align-items: center; justify-content: space-between; font-size: 11px;
    padding: 6px 10px; background: var(--panel-2); border-radius: 6px;
  }}
  .phase-pill {{ font-weight: 700; text-transform: uppercase; letter-spacing: .06em; color: var(--ok); }}
  .bans-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding: 12px 16px;
    border-bottom: 1px solid var(--border);
  }}
  .ban-label {{ font-size: 10px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); margin-bottom: 6px; }}
  .ban-row {{ display: flex; gap: 6px; }}
  .ban-slot {{
    width: 42px; height: 42px; border-radius: 5px; overflow: hidden; position: relative;
    background: #1d2432; border: 1px solid var(--border); display: flex; align-items: center; justify-content: center;
  }}
  .ban-slot.blue {{ border-color: rgba(59,130,246,.55); }}
  .ban-slot.red {{ border-color: rgba(239,68,68,.55); }}
  .ban-slot img {{ width: 100%; height: 100%; object-fit: cover; filter: grayscale(.25) brightness(.85); }}
  .ban-slot::after {{
    content: ""; position: absolute; inset: 0;
    background: linear-gradient(45deg, transparent 46%, rgba(255,255,255,.78) 49%, rgba(255,255,255,.78) 51%, transparent 54%);
    pointer-events: none;
  }}
  .roster-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding: 12px 16px;
  }}
  .player-row {{
    display: grid; grid-template-columns: 44px 1fr; gap: 9px; align-items: center;
    padding: 7px; border-radius: 8px; background: var(--panel-2); border: 1px solid var(--border);
    margin-bottom: 7px;
  }}
  .player-row.blue {{ border-left: 3px solid var(--blue); }}
  .player-row.red {{ border-right: 3px solid var(--red); grid-template-columns: 1fr 44px; text-align: right; }}
  .player-row.red .champ-ico {{ order: 2; }}
  .player-row.red .p-info {{ order: 1; }}
  .player-row.red .p-meta {{ justify-content: flex-end; }}
  .champ-ico {{
    width: 44px; height: 44px; border-radius: 6px; overflow: hidden; background: #0d111a;
    border: 1px solid var(--border); display: flex; align-items: center; justify-content: center;
    color: var(--muted); font-size: 11px;
  }}
  .champ-ico img {{ width: 100%; height: 100%; object-fit: cover; }}
  .p-name {{ font-weight: 700; font-size: 13px; letter-spacing: .02em; }}
  .p-champ {{ font-size: 12px; color: var(--gold); }}
  .p-meta {{ display: flex; align-items: center; gap: 5px; font-size: 10px; color: var(--muted); text-transform: uppercase; }}
  .role-ico {{ width: 13px; height: 13px; display: inline-block; vertical-align: middle; }}
  .hint {{ font-size: 11px; color: var(--muted); padding: 0 16px 12px; }}
</style>
</head>
<body>
<header>
  <div class="brand">LOL PICK PHASE POC &bull; PARALLEL DATA FEED</div>
  <div class="game-tabs" id="gameTabs"></div>
  <label class="file-btn">Load Video File <input id="filePick" type="file" accept="video/*" hidden /></label>
</header>
<main>
  <div>
    <div class="card">
      <video id="vid" controls preload="metadata" src="{html.escape(rel_video)}"></video>
      <div class="controls-bar">
        <span id="timeTxt">Video: 0:00:00</span>
        <span id="syncTxt">Jump to a game tab or event chip to sync</span>
      </div>
    </div>
    <div class="card" style="margin-top:12px">
      <div class="events-wrap">
        <div class="events-title">Detected Draft Events (click to seek video)</div>
        <div class="event-list" id="eventList"></div>
      </div>
    </div>
  </div>
  <div class="card">
    <div class="feed-head" id="feedHead"></div>
    <div class="bans-grid" id="bansGrid"></div>
    <div class="roster-grid" id="rosterGrid"></div>
    <div class="hint" id="hintTxt"></div>
  </div>
</main>
<script>
const DATA = {payload_json};
const feed = DATA.feed;
const vid = document.getElementById('vid');
const gameTabs = document.getElementById('gameTabs');
const feedHead = document.getElementById('feedHead');
const bansGrid = document.getElementById('bansGrid');
const rosterGrid = document.getElementById('rosterGrid');
const eventList = document.getElementById('eventList');
const timeTxt = document.getElementById('timeTxt');
const syncTxt = document.getElementById('syncTxt');
const hintTxt = document.getElementById('hintTxt');

let selectedGameIdx = 0;

function hms(sec) {{
  sec = Math.max(0, Math.round(sec));
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  return h + ':' + String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0');
}}

function champImg(cid) {{
  if (!cid || !DATA.icons[cid]) return '<span>?</span>';
  const nm = DATA.names[cid] || cid;
  return `<img src="${{DATA.icons[cid]}}" alt="${{nm}}" title="${{nm}}" />`;
}}

function findGameForTime(t) {{
  for (let i = 0; i < feed.games.length; i++) {{
    const g = feed.games[i];
    const end = g.game_end_sec || g.draft_end_sec + 3000;
    if (t >= g.draft_start_sec - 5 && t <= end + 15) return i;
  }}
  return selectedGameIdx;
}}

function findSnapshot(g, t) {{
  if (!g.timeline || !g.timeline.length) return null;
  if (t >= g.draft_end_sec - 2) return null; // Show final consensus post-swap state after draft ends
  let best = g.timeline[0];
  for (const s of g.timeline) {{
    if (s.t_sec <= t + 0.5) best = s;
    else break;
  }}
  return best;
}}

function renderTabs() {{
  gameTabs.innerHTML = feed.games.map((g, idx) => {{
    const sc = g.series_score ? ` (${{g.series_score.label}})` : '';
    return `<button class="tab ${{idx === selectedGameIdx ? 'active' : ''}}" data-idx="${{idx}}">G${{g.game}}: ${{g.blue_side.team}} vs ${{g.red_side.team}}${{sc}}</button>`;
  }}).join('');
  gameTabs.querySelectorAll('.tab').forEach(btn => {{
    btn.addEventListener('click', () => {{
      selectedGameIdx = Number(btn.dataset.idx);
      const g = feed.games[selectedGameIdx];
      vid.currentTime = Math.max(0, g.draft_start_sec);
      renderAll();
    }});
  }});
}}

function renderPips(total, won) {{
  if (!total) return '';
  let s = '<div class="pips">';
  for (let i = 0; i < total; i++) s += `<div class="pip ${{i < won ? 'won' : ''}}"></div>`;
  return s + '</div>';
}}

function renderAll() {{
  const t = vid.currentTime || 0;
  timeTxt.textContent = 'Video: ' + hms(t);
  const g = feed.games[selectedGameIdx];
  if (!g) return;
  const inDraft = t >= g.draft_start_sec - 2 && t <= g.draft_end_sec + 2;
  const snap = inDraft ? findSnapshot(g, t) : null;
  const pipsTotal = g.bo_format === 'BO5' ? 3 : (g.bo_format === 'BO3' ? 2 : 0);
  const scoreLabel = g.series_score ? g.series_score.label : '—';
  const blueWins = g.series_score ? g.series_score.blue : 0;
  const redWins = g.series_score ? g.series_score.red : 0;

  feedHead.innerHTML = `
    <div class="match-row">
      <div class="team-box">
        <div class="team-name" style="color:var(--blue)">${{g.blue_side.team || 'BLUE'}}</div>
        <div class="team-sub">BLUE SIDE &bull; ${{g.blue_side.pick_order || ''}} &bull; COACH: ${{g.blue_side.coach || '?'}}</div>
        ${{renderPips(pipsTotal, blueWins)}}
      </div>
      <div class="center-meta">
        <div class="bo-badge">${{g.bo_format}}</div>
        <div class="score-txt">${{g.series_score ? scoreLabel : 'BO1'}}</div>
        <div class="patch-txt">PATCH ${{g.patch || '?'}}</div>
      </div>
      <div class="team-box right">
        <div class="team-name" style="color:var(--red)">${{g.red_side.team || 'RED'}}</div>
        <div class="team-sub">${{g.red_side.pick_order || ''}} &bull; COACH: ${{g.red_side.coach || '?'}} &bull; RED SIDE</div>
        ${{renderPips(pipsTotal, redWins)}}
      </div>
    </div>
    <div class="phase-bar">
      <span>Game ${{g.game}} &bull; Draft ${{hms(g.draft_start_sec)}} – ${{hms(g.draft_end_sec)}}</span>
      <span class="phase-pill">${{snap ? 'LIVE: ' + snap.phase : 'FINAL DRAFT (POST-SWAP)'}}</span>
    </div>
  `;

  const bBans = snap ? snap.blue_bans : g.blue_side.bans.map(b => b.champion_id);
  const rBans = snap ? snap.red_bans : g.red_side.bans.map(b => b.champion_id);
  bansGrid.innerHTML = `
    <div>
      <div class="ban-label">${{g.blue_side.team}} Bans</div>
      <div class="ban-row">${{bBans.map(c => `<div class="ban-slot blue" title="${{DATA.names[c] || 'Empty'}}">${{c ? champImg(c) : ''}}</div>`).join('')}}</div>
    </div>
    <div>
      <div class="ban-label" style="text-align:right">${{g.red_side.team}} Bans</div>
      <div class="ban-row" style="justify-content:flex-end">${{rBans.map(c => `<div class="ban-slot red" title="${{DATA.names[c] || 'Empty'}}">${{c ? champImg(c) : ''}}</div>`).join('')}}</div>
    </div>
  `;

  const bPicks = snap ? snap.blue_picks : g.blue_side.players.map(p => p.champion_id);
  const rPicks = snap ? snap.red_picks : g.red_side.players.map(p => p.champion_id);
  const renderRoster = (side, players, picks) => players.map((p, i) => {{
    const cid = picks[i];
    const cname = cid ? (DATA.names[cid] || cid) : '—';
    const ico = DATA.role_svg[p.role] || '';
    return `
      <div class="player-row ${{side}}">
        <div class="champ-ico">${{cid ? champImg(cid) : '—'}}</div>
        <div class="p-info">
          <div class="p-meta">${{ico}} <span>${{p.role}}</span></div>
          <div class="p-name">${{p.name || 'Player ' + p.slot}}</div>
          <div class="p-champ">${{cname}}</div>
        </div>
      </div>`;
  }}).join('');
  rosterGrid.innerHTML = `
    <div>${{renderRoster('blue', g.blue_side.players, bPicks)}}</div>
    <div>${{renderRoster('red', g.red_side.players, rPicks)}}</div>
  `;

  eventList.innerHTML = (g.events || []).map(ev => {{
    const active = Math.abs(t - ev.t_sec) <= 2.5 ? 'active' : '';
    let label = ev.type;
    if (ev.type === 'ban_locked') label = `BAN ${{ev.champion_name}}`;
    else if (ev.type === 'pick_locked') label = `PICK ${{ev.champion_name}}`;
    else if (ev.type === 'champion_swapped') label = `SWAP ${{ev.from_champion}} → ${{ev.champion_name}}`;
    else if (ev.type === 'draft_complete') label = `DRAFT COMPLETE`;
    return `<button class="ev ${{ev.side || ''}} ${{active}}" data-t="${{ev.t_sec}}"><span class="t">${{ev.t_hms}}</span><span>${{label}}</span></button>`;
  }}).join('');
  eventList.querySelectorAll('.ev').forEach(btn => {{
    btn.addEventListener('click', () => {{
      vid.currentTime = Number(btn.dataset.t);
      renderAll();
    }});
  }});

  syncTxt.textContent = snap ? `Live snapshot @ ${{snap.t_hms}}` : `Showing final draft state for Game ${{g.game}}`;
  hintTxt.textContent = `Data Dragon ${{feed.ddragon_version}} • ${{g.timeline.length}} timeline snapshots • ${{g.events.length}} events`;
  renderTabs();
}}

vid.addEventListener('timeupdate', () => {{
  const idx = findGameForTime(vid.currentTime || 0);
  if (idx !== selectedGameIdx) selectedGameIdx = idx;
  renderAll();
}});
vid.addEventListener('seeked', () => {{
  selectedGameIdx = findGameForTime(vid.currentTime || 0);
  renderAll();
}});
document.getElementById('filePick').addEventListener('change', (e) => {{
  const f = e.target.files[0];
  if (f) {{ vid.src = URL.createObjectURL(f); renderAll(); }}
}});
renderAll();
</script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze LoL Esports Worlds 2026 pick phase (draft).")
    parser.add_argument("video", type=Path, help="Path to trimmed MP4 video")
    parser.add_argument("--segments", type=Path, default=None, help="Path to .segments.json (auto-detected if omitted)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to video's folder)")
    parser.add_argument("--step", type=float, default=2.0, help="Seconds between timeline samples (default: 2.0)")
    parser.add_argument("--ddragon", type=str, default=DEFAULT_DDRAGON_VERSION, help="Data Dragon version cache")
    parser.add_argument("--games", type=str, default=None, help="Optional comma-separated game numbers to run (e.g. 1,2)")
    args = parser.parse_args()

    video = args.video.resolve()
    if not video.exists():
        raise SystemExit(f"Video not found: {video}")

    seg_path = args.segments or video.with_suffix(".segments.json")
    if not seg_path.exists():
        raise SystemExit(f"Segments JSON not found: {seg_path}. Pass --segments <path>.")

    seg_data = json.loads(seg_path.read_text(encoding="utf-8"))
    catalog_format = (seg_data.get("catalog") or {}).get("format")
    game_ranges = map_segments_to_trimmed_timeline(seg_data)

    if args.games:
        want = {int(x.strip()) for x in args.games.split(",") if x.strip()}
        game_ranges = [g for g in game_ranges if g["game"] in want]

    out_dir = (args.out_dir or video.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    probe = run_ffprobe_info(video)
    print(f"Video: {video.name} ({probe['width']}x{probe['height']} @ {probe['fps']}fps, {fmt_hms(probe['duration_sec'])})")
    print(f"Games to analyze: {[g['game'] for g in game_ranges]} | Catalog format: {catalog_format or 'unknown'}")

    matcher = DraftMatcher(args.ddragon)

    analyzed: list[tuple[dict[str, Any], np.ndarray]] = []
    for g_info in game_ranges:
        res, final_frame = analyze_game_draft(
            video,
            g_info,
            matcher,
            step_sec=args.step,
            catalog_format=catalog_format,
            video_duration=probe["duration_sec"],
        )
        analyzed.append((res, final_frame))

    feed = {
        "schema_version": "1.0",
        "source_video": str(video),
        "video_width": probe["width"],
        "video_height": probe["height"],
        "fps": probe["fps"],
        "duration_sec": probe["duration_sec"],
        "ddragon_version": args.ddragon,
        "profile": "worlds_2026",
        "catalog": seg_data.get("catalog"),
        "games": [g for g, _ in analyzed],
    }

    stem = video.stem
    json_path = out_dir / f"{stem}.draft_feed.json"
    sheet_path = out_dir / f"{stem}.draft_summary.png"
    html_path = out_dir / f"{stem}.draft_viewer.html"

    json_path.write_text(json.dumps(feed, indent=2, ensure_ascii=False), encoding="utf-8")
    save_summary_sheet(analyzed, sheet_path)
    generate_html_viewer(feed, video, matcher.dd_dir, html_path)

    print("\nOutputs:")
    print(f"  JSON feed     : {json_path}")
    print(f"  Summary sheet : {sheet_path}")
    print(f"  HTML viewer   : {html_path}")


if __name__ == "__main__":
    main()
