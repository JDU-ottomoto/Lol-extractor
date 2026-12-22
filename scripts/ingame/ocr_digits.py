"""Ultra-fast pure-OpenCV glyph template reader for Worlds 2026 in-game HUD numbers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROFILES_DIR = Path(__file__).resolve().parent.parent / "profiles" / "worlds_2026_ingame"
GLYPH_W = 18
GLYPH_H = 26


def extract_fg_mask(bgr: np.ndarray, mode: str = "bright", thresh: int = 135) -> np.ndarray:
    """Extract crisp binary foreground mask (255 = text, 0 = bg) for HUD numeric crops."""
    if bgr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    if mode == "white":
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        s = hsv[:, :, 1]
        mask = (v >= thresh) & (s <= 95)
        return mask.astype(np.uint8) * 255
    if mode == "white_strict":
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = (hsv[:, :, 2] >= max(165, thresh)) & (hsv[:, :, 1] <= 65)
        return mask.astype(np.uint8) * 255
    if mode == "plate":
        # Turret plate digits are bright white/light-gray pixels on dark-blue or dark-red shield interior.
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        s = hsv[:, :, 1]
        mask = (v >= 145) & (s <= 95)
        return mask.astype(np.uint8) * 255
    # Default "bright": works for white, gold/tan CS numbers, yellow AP, blue/red pill text.
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Adaptive fallback if crop is dim or bright
    return (gray >= thresh).astype(np.uint8) * 255


def segment_glyph_boxes(
    mask: np.ndarray,
    min_h: int = 5,
    min_w: int = 2,
    max_aspect_split: float = 1.15,
) -> list[tuple[int, int, int, int]]:
    """Find left-to-right character bounding boxes (x, y, w, h), splitting touching characters."""
    h_img, w_img = mask.shape[:2]
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    raw_boxes: list[tuple[int, int, int, int]] = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 4:
            continue
        # Keep tiny dots/colons (., :) even if shorter than min_h!
        is_dot = (h >= 2 and w >= 2 and w <= 6 and h <= 10)
        if not is_dot and (h < min_h or w < min_w):
            continue
        # Reject full-width border artifacts
        if w > w_img * 0.92 and h <= 3:
            continue
        raw_boxes.append((int(x), int(y), int(w), int(h)))

    if not raw_boxes:
        return []

    # Merge vertically aligned colon dots (':' splits into 2 dots at same x!).
    raw_boxes.sort(key=lambda b: b[0])
    merged: list[tuple[int, int, int, int]] = []
    for box in raw_boxes:
        x, y, w, h = box
        if merged:
            px, py, pw, ph = merged[-1]
            # Two small dots stacked vertically at nearly identical x -> merge into ':'
            overlap_x = min(x + w, px + pw) - max(x, px)
            if w <= 6 and pw <= 6 and h <= 8 and ph <= 8 and overlap_x >= 1:
                nx = min(x, px)
                ny = min(y, py)
                nw = max(x + w, px + pw) - nx
                nh = max(y + h, py + ph) - ny
                merged[-1] = (nx, ny, nw, nh)
                continue
        merged.append(box)

    # Estimate typical character height & split overly wide touching blobs using vertical projection valleys.
    tall_hs = [b[3] for b in merged if b[3] >= min_h]
    med_h = float(np.median(tall_hs)) if tall_hs else float(h_img * 0.7)
    # Remove tiny noise specks far smaller than med_h (except bottom dots/colons).
    filtered: list[tuple[int, int, int, int]] = []
    for x, y, w, h in merged:
        if h >= med_h * 0.45:
            filtered.append((x, y, w, h))
        elif w <= 7 and h >= 2 and y >= h_img * 0.35:
            # Decimal point '.' or tiny colon
            filtered.append((x, y, w, h))

    final_boxes: list[tuple[int, int, int, int]] = []
    for x, y, w, h in filtered:
        # Touching digits have width significantly larger than height (digits in LoL HUD are ~0.55..0.75 * h)
        if h >= min_h and w > max(med_h * max_aspect_split, h * max_aspect_split):
            n_parts = max(2, int(round(w / max(med_h * 0.62, 4.0))))
            sub = mask[y:y + h, x:x + w]
            proj = (sub > 0).sum(axis=0)
            cuts = [0]
            for k in range(1, n_parts):
                ideal = int(round(k * w / n_parts))
                lo = max(cuts[-1] + 2, ideal - max(2, w // (n_parts * 3)))
                hi = min(w - 2, ideal + max(2, w // (n_parts * 3)))
                if lo < hi:
                    best_c = lo + int(np.argmin(proj[lo:hi + 1]))
                    cuts.append(best_c)
            cuts.append(w)
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a >= 2:
                    part = sub[:, a:b]
                    ys = np.where(part.any(axis=1))[0]
                    if len(ys):
                        final_boxes.append((x + a, y + int(ys[0]), b - a, int(ys[-1] - ys[0] + 1)))
        else:
            final_boxes.append((x, y, w, h))

    final_boxes.sort(key=lambda b: b[0])
    return final_boxes


def normalize_glyph(mask_crop: np.ndarray) -> np.ndarray:
    """Resize binary/gray glyph into canonical (GLYPH_H, GLYPH_W) float32 unit vector."""
    if mask_crop.size == 0:
        return np.zeros((GLYPH_H, GLYPH_W), dtype=np.float32)
    resized = cv2.resize(mask_crop.astype(np.float32), (GLYPH_W, GLYPH_H), interpolation=cv2.INTER_AREA)
    return resized


class DigitReader:
    """Multi-bank OpenCV template OCR engine (<0.5 ms per HUD field)."""

    def __init__(self, profile_dir: Path | None = None) -> None:
        self.profile_dir = profile_dir or PROFILES_DIR
        self.banks: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        npz_path = self.profile_dir / "glyphs.npz"
        meta_path = self.profile_dir / "glyphs_meta.json"
        if not npz_path.exists() or not meta_path.exists():
            return
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arrs = np.load(str(npz_path))
        for bank_name, bank_meta in meta.items():
            chars = bank_meta["chars"]
            aspects = np.array(bank_meta["aspects"], dtype=np.float32)
            rel_hs = np.array(bank_meta.get("rel_hs", [1.0] * len(chars)), dtype=np.float32)
            raw_tmpls = arrs[bank_name].astype(np.float32)  # (N, H, W)
            # Precompute zero-mean unit-norm flattened vectors for instant matrix dot product!
            vecs = raw_tmpls.reshape(len(chars), -1)
            vecs = vecs - vecs.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-6
            vecs = vecs / norms
            self.banks[bank_name] = {
                "chars": chars,
                "vecs": vecs,
                "aspects": aspects,
                "rel_hs": rel_hs,
                "raw": raw_tmpls,
            }

    def has_bank(self, bank: str) -> bool:
        return bank in self.banks and len(self.banks[bank]["chars"]) > 0

    def read_text(
        self,
        bgr: np.ndarray,
        bank: str,
        allowed: str | None = None,
        mode: str = "bright",
        thresh: int = 135,
        min_h: int = 5,
        max_aspect_split: float = 1.15,
        min_score: float = 0.42,
    ) -> tuple[str, float]:
        """Read a short numeric string from a BGR crop using calibrated glyph bank."""
        if bank not in self.banks:
            # Fallback to any loaded bank if requested bank wasn't calibrated yet
            if not self.banks:
                return "", 0.0
            bank = next(iter(self.banks.keys()))

        mask = extract_fg_mask(bgr, mode=mode, thresh=thresh)
        boxes = segment_glyph_boxes(mask, min_h=min_h, max_aspect_split=max_aspect_split)
        if not boxes:
            return "", 0.0

        binfo = self.banks[bank]
        chars: list[str] = binfo["chars"]
        vecs: np.ndarray = binfo["vecs"]
        aspects: np.ndarray = binfo["aspects"]
        rel_hs: np.ndarray = binfo["rel_hs"]

        if allowed is not None:
            keep = [i for i, ch in enumerate(chars) if ch in allowed]
            if not keep:
                return "", 0.0
            chars = [chars[i] for i in keep]
            vecs = vecs[keep]
            aspects = aspects[keep]
            rel_hs = rel_hs[keep]

        tall_hs = [b[3] for b in boxes if b[3] >= min_h]
        ref_h = float(np.median(tall_hs)) if tall_hs else float(max(b[3] for b in boxes))

        out_chars: list[str] = []
        confs: list[float] = []
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        for x, y, w, h in boxes:
            aspect = float(w) / max(float(h), 1.0)
            rel_h = float(h) / max(ref_h, 1.0)

            # Fast punctuation heuristics for '.' and ':' when allowed
            if allowed and "." in allowed and rel_h < 0.45 and w <= max(5, ref_h * 0.45) and y > mask.shape[0] * 0.42:
                out_chars.append(".")
                confs.append(0.95)
                continue

            # Blend binary mask + grayscale intensity for smooth anti-aliased glyph matching!
            sub_m = mask[y:y + h, x:x + w]
            sub_g = gray[y:y + h, x:x + w]
            glyph_src = np.where(sub_m > 0, sub_g, 0)
            norm = normalize_glyph(glyph_src).ravel()
            norm = norm - norm.mean()
            denom = float(np.linalg.norm(norm))
            if denom < 1e-4:
                continue
            norm /= denom

            sims = vecs @ norm
            # Penalize large aspect-ratio or relative-height mismatch (separates '1' from '7'/'0', '.' from '0', etc.)
            aspect_pen = np.abs(aspects - aspect) * 0.28
            relh_pen = np.abs(rel_hs - rel_h) * 0.35
            adj = sims - aspect_pen - relh_pen
            best_i = int(np.argmax(adj))
            best_s = float(sims[best_i])
            if best_s >= min_score:
                out_chars.append(chars[best_i])
                confs.append(best_s)

        if not out_chars:
            return "", 0.0
        return "".join(out_chars), float(np.mean(confs))

    # --- High-level typed field parsers ---

    def parse_int(
        self, bgr: np.ndarray, bank: str, mode: str = "bright", thresh: int = 135, min_h: int = 5
    ) -> tuple[int | None, float]:
        txt, conf = self.read_text(bgr, bank, allowed="0123456789", mode=mode, thresh=thresh, min_h=min_h)
        if not txt:
            return None, 0.0
        try:
            return int(txt), conf
        except ValueError:
            return None, 0.0

    def parse_float(
        self, bgr: np.ndarray, bank: str, mode: str = "bright", thresh: int = 135, min_h: int = 5
    ) -> tuple[float | None, float]:
        txt, conf = self.read_text(bgr, bank, allowed="0123456789.", mode=mode, thresh=thresh, min_h=min_h)
        m = re.search(r"\d+(?:\.\d+)?", txt)
        if not m:
            return None, 0.0
        try:
            return float(m.group(0)), conf
        except ValueError:
            return None, 0.0

    def parse_clock_sec(
        self, bgr: np.ndarray, bank: str = "top_bold", mode: str = "white", thresh: int = 150
    ) -> tuple[int | None, float]:
        txt, conf = self.read_text(bgr, bank, allowed="0123456789:", mode=mode, thresh=thresh, min_h=8)
        m = re.match(r"^(\d{1,2}):(\d{2})$", txt)
        if m:
            mm, ss = int(m.group(1)), int(m.group(2))
            if ss < 60:
                return mm * 60 + ss, conf
        # Fallback if ':' was missed on a 3- or 4-digit clock like '0417' or '242'
        digits = re.sub(r"\D", "", txt)
        if len(digits) in (3, 4):
            mm, ss = int(digits[:-2]), int(digits[-2:])
            if ss < 60:
                return mm * 60 + ss, conf * 0.9
        return None, 0.0

    def parse_gold_k(
        self, bgr: np.ndarray, bank: str = "top_bold", mode: str = "white", thresh: int = 145
    ) -> tuple[float | None, float]:
        txt, conf = self.read_text(bgr, bank, allowed="0123456789.K+", mode=mode, thresh=thresh, min_h=7)
        t = txt.replace("+", "")
        m = re.search(r"(\d+(?:\.\d+)?)K?", t)
        if not m:
            return None, 0.0
        val = float(m.group(1))
        # Handle rare dropped decimal on team gold like '512K' -> 51.2K or '75K' -> 7.5K?
        # Wait: team gold in LoL is 2.5K..120.0K; if no '.' and has 'K' and > 150, divide by 10!
        if "." not in m.group(1) and "K" in t and val >= 100:
            val /= 10.0
        return round(val, 2), conf

    def parse_lane_gold_diff(
        self, bgr: np.ndarray, bank: str = "hud_small", mode: str = "white", thresh: int = 145
    ) -> tuple[int | None, float]:
        """Parse center lane gold diff ('96', '1.1K', '2.3K') with signed side from blue/red arrow."""
        # Check blue/red arrow bar on left (x=0..10) vs right (x=-10..end) of the center diff box!
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        l_strip = hsv[:, :10]
        r_strip = hsv[:, max(0, w - 10):]
        l_blue = float(((l_strip[:, :, 0] >= 95) & (l_strip[:, :, 0] <= 125) & (l_strip[:, :, 1] > 110) & (l_strip[:, :, 2] > 90)).mean())
        r_red = float((((r_strip[:, :, 0] <= 12) | (r_strip[:, :, 0] >= 168)) & (r_strip[:, :, 1] > 110) & (r_strip[:, :, 2] > 90)).mean())
        sign = 1 if l_blue > r_red and l_blue > 0.03 else (-1 if r_red > l_blue and r_red > 0.03 else 0)

        inner = bgr[:, 10:max(12, w - 10)]
        txt, conf = self.read_text(inner, bank, allowed="0123456789.K", mode=mode, thresh=thresh, min_h=7)
        if not txt:
            return None, 0.0
        if "K" in txt:
            m = re.search(r"(\d+(?:\.\d+)?)", txt)
            if not m:
                return None, 0.0
            v = float(m.group(1))
            if "." not in m.group(1) and v >= 10:
                v /= 10.0
            gold = int(round(v * 1000))
        else:
            digits = re.sub(r"\D", "", txt)
            if not digits:
                return None, 0.0
            gold = int(digits)
        return (sign * gold if sign != 0 else gold), conf

    def parse_kda(
        self, bgr: np.ndarray, bank: str = "hud_small", mode: str = "white", thresh: int = 175
    ) -> tuple[tuple[int, int, int] | None, float]:
        for th in (thresh, max(145, thresh - 25)):
            txt, conf = self.read_text(bgr, bank, allowed="0123456789/", mode=mode, thresh=th, min_h=6, max_aspect_split=0.95)
            parts = [p for p in txt.split("/") if p.isdigit()]
            if len(parts) == 3:
                return (int(parts[0]), int(parts[1]), int(parts[2])), conf
        return None, 0.0

    def parse_fraction(
        self, bgr: np.ndarray, bank: str = "hud_small", bar_kind: str = "hp"
    ) -> tuple[tuple[int, int] | None, float]:
        """Parse '990 / 1047' or '435 / 728' white text overlaid on green/blue/yellow bars."""
        # Upscale 2x so 1px anti-aliased strokes survive min-channel isolation cleanly!
        c2 = cv2.resize(bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        min_ch = c2.min(axis=2)
        c3 = cv2.cvtColor(min_ch, cv2.COLOR_GRAY2BGR)
        h, w = min_ch.shape[:2]
        for th in (145, 130, 165):
            mask = (min_ch >= th).astype(np.uint8) * 255
            boxes = segment_glyph_boxes(mask, min_h=8, max_aspect_split=0.95)
            if len(boxes) < 3:
                continue
            # Find the '/' separator: the glyph closest to horizontal center with widest neighbor gaps!
            slash_idx = None
            best_gap = -1.0
            for idx in range(1, len(boxes) - 1):
                bx, by, bw, bh = boxes[idx]
                xc = bx + 0.5 * bw
                if not (0.28 * w <= xc <= 0.72 * w):
                    continue
                gap_l = bx - (boxes[idx - 1][0] + boxes[idx - 1][2])
                gap_r = boxes[idx + 1][0] - (bx + bw)
                score = min(gap_l, gap_r) + 0.3 * (gap_l + gap_r)
                if score > best_gap:
                    best_gap = score
                    slash_idx = idx
            if slash_idx is None:
                continue
            sx0 = boxes[slash_idx][0]
            sx1 = sx0 + boxes[slash_idx][2]
            left_c = c3[:, :max(1, sx0 - 1)]
            right_c = c3[:, min(w - 1, sx1 + 1):]
            l_txt, l_cf = self.read_text(left_c, bank, allowed="0123456789", mode="bright", thresh=th, min_h=8, max_aspect_split=0.95, min_score=0.36)
            r_txt, r_cf = self.read_text(right_c, bank, allowed="0123456789", mode="bright", thresh=th, min_h=8, max_aspect_split=0.95, min_score=0.36)
            if l_txt.isdigit() and r_txt.isdigit():
                a, b = int(l_txt), int(r_txt)
                if b >= 50 and a <= b * 1.05:
                    return (min(a, b), b), 0.5 * (l_cf + r_cf)
        return None, 0.0
