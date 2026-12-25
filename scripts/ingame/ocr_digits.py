"""Ultra-fast pure-OpenCV glyph template reader for Worlds 2026 in-game HUD numbers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import product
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
    if mode == "white_pill":
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = (hsv[:, :, 2] >= thresh) & (hsv[:, :, 1] <= 115)
        return mask.astype(np.uint8) * 255
    if mode == "plate":
        # Turret plate digits are bright team-colored pixels (cyan on blue, coral-red on red) on a dark shield interior.
        is_blue = float(bgr[:, :, 0].mean()) >= float(bgr[:, :, 2].mean())
        ch = (0.6 * bgr[:, :, 0].astype(np.float32) + 0.4 * bgr[:, :, 1].astype(np.float32)) if is_blue else bgr[:, :, 2].astype(np.float32)
        thr = max(95.0, float(np.percentile(ch, 65)) + 18.0)
        hsv_v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
        mask = (ch >= thr) & (hsv_v >= 100)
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


@dataclass(frozen=True)
class GoldRead:
    val: float | None
    conf: float
    min_margin: float
    raw_txt: str
    candidates: tuple[float, ...]
    exact_format: bool


@dataclass(frozen=True)
class TowerRead:
    val: int | None
    conf: float
    min_margin: float
    raw_txt: str
    candidates: tuple[int, ...]


@dataclass(frozen=True)
class KillRead:
    val: int | None
    conf: float
    min_margin: float
    raw_txt: str
    candidates: tuple[int, ...]


@dataclass(frozen=True)
class FocusIntRead:
    val: int | None
    conf: float
    min_margin: float
    raw_txt: str
    candidates: tuple[int, ...]


@dataclass(frozen=True)
class FocusFracRead:
    cur: int | None
    mx: int | None
    conf: float
    min_margin: float
    raw_txt: str
    cur_cands: tuple[int, ...]
    mx_cands: tuple[int, ...]


@dataclass(frozen=True)
class ObjTimerRead:
    sec: int | None
    conf: float
    min_margin: float
    raw_txt: str
    candidates: tuple[int, ...]


def _parse_tower_str(s: str) -> int | None:
    """Strictly parse top-HUD tower count ('0'..'11')."""
    t = s.strip()
    if re.fullmatch(r"(?:[0-9]|1[01])", t):
        return int(t)
    return None


def _parse_kill_str(s: str) -> int | None:
    """Strictly parse top-HUD kill count ('0'..'99')."""
    t = s.strip()
    if re.fullmatch(r"\d{1,2}", t):
        return int(t)
    return None


def disambiguate_bold_0689(gray_crop: np.ndarray) -> str:
    """Deterministically separate Worlds 2026 ultra-bold '0', '6', '8', '9' via native notch/crossbar intensity."""
    sub = cv2.resize(gray_crop, (12, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    n6 = float(sub[9:10, 8:12].mean())     # '6' upper-right cutout (~70..95 vs ~224..248)
    n9 = float(sub[14:16, 0:4].mean())     # '9' lower-left cutout (~119..140 vs ~225..247)
    mid = float(sub[10:14, 4:8].mean())    # '0' hollow center (~183..192 vs ~239..246)
    wl = float(sub[10:13, 0:2].mean())     # '8' left waist indent (~110..172 vs ~226..245)
    if n6 < 160.0:
        return "6"
    if n9 < 182.0:
        return "9"
    if mid < 215.0 and wl > 195.0:
        return "0"
    return "8"


def _parse_gold_str(s: str) -> tuple[float | None, bool]:
    """Strictly parse team gold string like '61.2K' (fallback '612K' -> 61.2)."""
    t = s.strip().upper().replace("+", "")
    m = re.fullmatch(r"(\d{1,3})\.(\d)K", t)
    if m:
        return round(float(f"{m.group(1)}.{m.group(2)}"), 1), True
    m2 = re.fullmatch(r"(\d{2,4})K", t)
    if m2:
        return round(int(m2.group(1)) / 10.0, 1), False
    return None, False


def _parse_pill_str(s: str) -> tuple[float | None, bool]:
    """Strictly parse gold diff pill string like '+1.2K' (fallback '+12K'/'12' -> 1.2)."""
    t = s.strip().upper()
    m = re.fullmatch(r"\+?(\d{1,2})\.(\d)K", t)
    if m:
        return round(float(f"{m.group(1)}.{m.group(2)}"), 1), True
    m2 = re.fullmatch(r"\+?(\d{1,2})\.(\d)", t)
    if m2:
        return round(float(f"{m2.group(1)}.{m2.group(2)}"), 1), False
    m3 = re.fullmatch(r"\+?(\d{2,3})K?", t)
    if m3 and "." not in t:
        return round(int(m3.group(1)) / 10.0, 1), False
    return None, False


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
            # Precompute [0, 1] normalized flattened templates for L1 stroke-notch discrimination
            flat01 = raw_tmpls.reshape(len(chars), -1)
            mx = flat01.max(axis=1, keepdims=True)
            flat01 = np.where(mx > 1.0, flat01 / np.maximum(mx, 1.0), flat01)
            self.banks[bank_name] = {
                "chars": chars,
                "vecs": vecs,
                "norm01": flat01,
                "aspects": aspects,
                "rel_hs": rel_hs,
                "raw": raw_tmpls,
            }

    def has_bank(self, bank: str) -> bool:
        return bank in self.banks and len(self.banks[bank]["chars"]) > 0

    def read_text_with_candidates(
        self,
        bgr: np.ndarray,
        bank: str,
        allowed: str | None = None,
        mode: str = "bright",
        thresh: int = 135,
        min_h: int = 5,
        max_aspect_split: float = 1.15,
        min_score: float = 0.42,
    ) -> tuple[str, float, float, list[list[tuple[str, float]]]]:
        """Read a short numeric string and return (text, mean_conf, min_margin, per_box_top2)."""
        if bank not in self.banks:
            if not self.banks:
                return "", 0.0, 0.0, []
            bank = next(iter(self.banks.keys()))

        mask = extract_fg_mask(bgr, mode=mode, thresh=thresh)
        boxes = segment_glyph_boxes(mask, min_h=min_h, max_aspect_split=max_aspect_split)
        if not boxes:
            return "", 0.0, 0.0, []

        binfo = self.banks[bank]
        chars: list[str] = binfo["chars"]
        vecs: np.ndarray = binfo["vecs"]
        norm01: np.ndarray = binfo["norm01"]
        aspects: np.ndarray = binfo["aspects"]
        rel_hs: np.ndarray = binfo["rel_hs"]

        if allowed is not None:
            keep = [i for i, ch in enumerate(chars) if ch in allowed]
            if not keep:
                return "", 0.0, 0.0, []
            chars = [chars[i] for i in keep]
            vecs = vecs[keep]
            norm01 = norm01[keep]
            aspects = aspects[keep]
            rel_hs = rel_hs[keep]

        tall_hs = [b[3] for b in boxes if b[3] >= min_h]
        ref_h = float(np.median(tall_hs)) if tall_hs else float(max(b[3] for b in boxes))

        out_chars: list[str] = []
        confs: list[float] = []
        margins: list[float] = []
        per_box_top2: list[list[tuple[str, float]]] = []
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        for x, y, w, h in boxes:
            aspect = float(w) / max(float(h), 1.0)
            rel_h = float(h) / max(ref_h, 1.0)

            # Strict bottom-aligned punctuation fast-path for '.' (never swallows vertically-centered '+')
            if allowed and "." in allowed and rel_h < 0.38 and w <= max(6, ref_h * 0.45) and y > mask.shape[0] * 0.50:
                out_chars.append(".")
                confs.append(0.95)
                margins.append(1.0)
                per_box_top2.append([(".", 0.95)])
                continue

            sub_m = mask[y:y + h, x:x + w]
            sub_g = gray[y:y + h, x:x + w]
            glyph_src = np.where(sub_m > 0, sub_g, 0)
            norm_img = normalize_glyph(glyph_src).ravel()
            norm_vec = norm_img - norm_img.mean()
            denom = float(np.linalg.norm(norm_vec))
            if denom < 1e-4:
                continue
            norm_vec /= denom

            g01 = norm_img / max(float(norm_img.max()), 1.0)
            sims = vecs @ norm_vec
            l1_pen = np.abs(norm01 - g01[None, :]).mean(axis=1) * 0.45
            aspect_pen = np.abs(aspects - aspect) * 0.28
            relh_pen = np.abs(rel_hs - rel_h) * 0.35
            adj = sims - l1_pen - aspect_pen - relh_pen

            order = np.argsort(adj)[::-1]
            best_i = int(order[0])
            best_s = float(sims[best_i])
            if bank in ("gold_top", "top_bold") and chars[best_i] in ("0", "6", "8", "9") and h >= 14:
                true_ch = disambiguate_bold_0689(gray[y:y + h, x:x + w])
                if true_ch in chars:
                    adj[chars.index(true_ch)] += 0.35
                    order = np.argsort(adj)[::-1]
                    best_i = int(order[0])
                    best_s = float(max(sims[best_i], 0.85))
            if best_s >= min_score:
                top2 = [(chars[int(i)], float(adj[int(i)])) for i in order[:2]]
                box_margin = (top2[0][1] - top2[1][1]) if len(top2) >= 2 else 1.0
                out_chars.append(chars[best_i])
                confs.append(best_s)
                margins.append(box_margin)
                per_box_top2.append(top2)

        if not out_chars:
            return "", 0.0, 0.0, []
        return "".join(out_chars), float(np.mean(confs)), float(min(margins)), per_box_top2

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
        txt, conf, _margin, _top2 = self.read_text_with_candidates(
            bgr, bank, allowed=allowed, mode=mode, thresh=thresh,
            min_h=min_h, max_aspect_split=max_aspect_split, min_score=min_score,
        )
        return txt, conf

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

    def _expand_candidates(
        self,
        per_box_top2: list[list[tuple[str, float]]],
        parser_fn,
        lo: float,
        hi: float,
        primary_val: float | None,
        max_candidates: int = 6,
    ) -> tuple[float, ...]:
        """Generate deduplicated candidate floats by substituting top-2 ambiguous positions."""
        out: list[float] = []
        if primary_val is not None and lo <= primary_val <= hi:
            out.append(primary_val)
        if not per_box_top2:
            return tuple(out)

        # Rank positions by smallest margin (most ambiguous first)
        amb: list[tuple[float, int]] = []
        for idx, top2 in enumerate(per_box_top2):
            if len(top2) >= 2:
                margin = top2[0][1] - top2[1][1]
                both_digits = top2[0][0].isdigit() and top2[1][0].isdigit()
                if margin < 0.12 or (both_digits and margin < 0.18):
                    amb.append((margin, idx))
        amb.sort()
        use_pos = {idx for _, idx in amb[:2]}
        choices = [
            [ch for ch, _ in top2[:2]] if idx in use_pos else [top2[0][0]]
            for idx, top2 in enumerate(per_box_top2)
        ]
        for combo in product(*choices):
            val, _ = parser_fn("".join(combo))
            if val is not None and lo <= val <= hi and val not in out:
                out.append(val)
                if len(out) >= max_candidates:
                    break
        return tuple(out)

    def parse_team_gold_k(
        self, bgr: np.ndarray, bank: str = "gold_top", mode: str = "white", thresh: int = 165
    ) -> GoldRead:
        """Strictly parse team gold ('2.5K', '61.2K', '104.3K') with top-2 digit candidates."""
        use_bank = bank if self.has_bank(bank) else "top_bold"
        txt, conf, min_margin, per_box_top2 = self.read_text_with_candidates(
            bgr, use_bank, allowed="0123456789.K", mode=mode, thresh=thresh,
            min_h=8, max_aspect_split=1.10,
        )
        val, exact = _parse_gold_str(txt)
        if val is not None and not (2.0 <= val <= 150.0):
            val, exact = None, False
        cands = self._expand_candidates(per_box_top2, _parse_gold_str, 2.0, 150.0, val)
        return GoldRead(
            val=val, conf=conf, min_margin=min_margin, raw_txt=txt,
            candidates=cands, exact_format=exact,
        )

    def parse_top_tower_count(
        self, bgr: np.ndarray, bank: str = "gold_top", mode: str = "white", thresh: int = 165
    ) -> TowerRead:
        """Strictly parse top-HUD team tower count (0..11) using clean 24px bold condensed bank."""
        use_bank = bank if self.has_bank(bank) else "top_bold"
        txt, conf, min_margin, per_box_top2 = self.read_text_with_candidates(
            bgr, use_bank, allowed="0123456789", mode=mode, thresh=thresh,
            min_h=10, max_aspect_split=1.10,
        )
        val = _parse_tower_str(txt)
        cands: list[int] = []
        if val is not None:
            cands.append(val)
        if per_box_top2:
            amb: list[tuple[float, int]] = []
            for idx, top2 in enumerate(per_box_top2):
                if len(top2) >= 2 and (top2[0][1] - top2[1][1]) < 0.14:
                    amb.append((top2[0][1] - top2[1][1], idx))
            amb.sort()
            use_pos = {idx for _, idx in amb[:2]}
            choices = [
                [ch for ch, _ in top2[:2]] if idx in use_pos else [top2[0][0]]
                for idx, top2 in enumerate(per_box_top2)
            ]
            for combo in product(*choices):
                cv = _parse_tower_str("".join(combo))
                if cv is not None and cv not in cands:
                    cands.append(cv)
                    if len(cands) >= 6:
                        break
        return TowerRead(
            val=val, conf=conf, min_margin=min_margin, raw_txt=txt, candidates=tuple(cands),
        )

    def parse_gold_pill_k(
        self, bgr: np.ndarray, bank: str = "gold_pill", mode: str = "white_pill", thresh: int = 145
    ) -> GoldRead:
        """Strictly parse upscaled gold-diff pill ('+0.4K', '+1.2K', '+11.0K') with candidates."""
        if bgr.size == 0:
            return GoldRead(val=None, conf=0.0, min_margin=0.0, raw_txt="", candidates=(), exact_format=False)
        up = cv2.resize(bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        use_bank = bank if self.has_bank(bank) else "hud_small"
        txt, conf, min_margin, per_box_top2 = self.read_text_with_candidates(
            up, use_bank, allowed="+0123456789.K", mode=mode, thresh=thresh,
            min_h=10, max_aspect_split=1.05, min_score=0.38,
        )
        val, exact = _parse_pill_str(txt)
        if val is not None and not (0.1 <= val <= 45.0):
            val, exact = None, False
        cands = self._expand_candidates(per_box_top2, _parse_pill_str, 0.1, 45.0, val)
        return GoldRead(
            val=val, conf=conf, min_margin=min_margin, raw_txt=txt,
            candidates=cands, exact_format=exact,
        )

    def parse_top_kill_count(
        self, bgr: np.ndarray, bank: str = "gold_top", mode: str = "white", thresh: int = 165
    ) -> KillRead:
        """Strictly parse top-HUD team kill count (0..99) using clean 31px bold condensed bank."""
        use_bank = bank if self.has_bank(bank) else "top_bold"
        txt, conf, min_margin, per_box_top2 = self.read_text_with_candidates(
            bgr, use_bank, allowed="0123456789", mode=mode, thresh=thresh,
            min_h=14, max_aspect_split=1.10,
        )
        val = _parse_kill_str(txt)
        cands: list[int] = []
        if val is not None:
            cands.append(val)
        if per_box_top2:
            amb: list[tuple[float, int]] = []
            for idx, top2 in enumerate(per_box_top2):
                if len(top2) >= 2 and (top2[0][1] - top2[1][1]) < 0.14:
                    amb.append((top2[0][1] - top2[1][1], idx))
            amb.sort()
            use_pos = {idx for _, idx in amb[:2]}
            choices = [
                [ch for ch, _ in top2[:2]] if idx in use_pos else [top2[0][0]]
                for idx, top2 in enumerate(per_box_top2)
            ]
            for combo in product(*choices):
                cv = _parse_kill_str("".join(combo))
                if cv is not None and cv not in cands:
                    cands.append(cv)
                    if len(cands) >= 6:
                        break
        return KillRead(
            val=val, conf=conf, min_margin=min_margin, raw_txt=txt, candidates=tuple(cands),
        )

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

    # --- Zone 2 (Bottom-Left Focus Panel) strictly-typed 2x parsers ---

    def _expand_int_candidates(
        self,
        per_box_top2: list[list[tuple[str, float]]],
        lo: int,
        hi: int,
        primary_val: int | None,
        max_candidates: int = 6,
    ) -> tuple[int, ...]:
        out: list[int] = []
        if primary_val is not None and lo <= primary_val <= hi:
            out.append(primary_val)
        if not per_box_top2:
            return tuple(out)
        amb: list[tuple[float, int]] = []
        for idx, top2 in enumerate(per_box_top2):
            if len(top2) >= 2:
                margin = top2[0][1] - top2[1][1]
                if margin < 0.16:
                    amb.append((margin, idx))
        amb.sort()
        use_pos = {idx for _, idx in amb[:2]}
        choices = [
            [ch for ch, _ in top2[:2]] if idx in use_pos else [top2[0][0]]
            for idx, top2 in enumerate(per_box_top2)
        ]
        for combo in product(*choices):
            s = "".join(combo)
            if s.isdigit():
                v = int(s)
                if lo <= v <= hi and v not in out:
                    out.append(v)
                    if len(out) >= max_candidates:
                        break
        return tuple(out)

    def parse_focus_stat_int(
        self,
        bgr: np.ndarray,
        lo: int = 0,
        hi: int = 2500,
        bank: str = "focus_stat",
        thresh: int = 130,
    ) -> FocusIntRead:
        if bgr.size == 0:
            return FocusIntRead(None, 0.0, 0.0, "", ())
        up = cv2.resize(bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        use_bank = bank if self.has_bank(bank) else "stat_tiny"
        best = FocusIntRead(None, 0.0, 0.0, "", ())
        best_score = -1.0
        for th in (thresh, 110, 95, 150):
            txt, conf, min_margin, per_box_top2 = self.read_text_with_candidates(
                up, use_bank, allowed="0123456789", mode="white", thresh=th,
                min_h=8, max_aspect_split=1.08, min_score=0.32,
            )
            val: int | None = None
            if re.fullmatch(r"\d{1,4}", txt):
                iv = int(txt)
                if lo <= iv <= hi:
                    val = iv
            cands = self._expand_int_candidates(per_box_top2, lo, hi, val)
            rd = FocusIntRead(val=val, conf=conf, min_margin=min_margin, raw_txt=txt, candidates=cands)
            if val is not None:
                # Strongly prefer complete multi-digit reads over dropped-digit shorter reads (fixes 767->67, 106->16)
                score = conf + min(0.16, min_margin * 0.5) + (0.26 * len(txt)) + (0.03 if th == 130 else 0.0)
                if best.val is None or score > best_score:
                    best = rd
                    best_score = score
                if th == 130 and conf >= 0.85 and min_margin >= 0.20 and len(txt) >= 3:
                    return best
        return best

    def parse_focus_as(
        self,
        bgr: np.ndarray,
        bank: str = "focus_stat",
        thresh: int = 150,
    ) -> tuple[float | None, float, float]:
        if bgr.size == 0:
            return None, 0.0, 0.0
        up = cv2.resize(bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        use_bank = bank if self.has_bank(bank) else "stat_tiny"
        best_res: tuple[float | None, float, float] = (None, 0.0, 0.0)
        best_score = -1.0
        for th in (thresh, 170, 130):
            txt, conf, min_margin, _ = self.read_text_with_candidates(
                up, use_bank, allowed="0123456789.", mode="white", thresh=th,
                min_h=8, max_aspect_split=1.08, min_score=0.40,
            )
            val: float | None = None
            bonus = 0.0
            m = re.fullmatch(r"(\d)\.(\d{2})", txt)
            if m:
                v = round(float(f"{m.group(1)}.{m.group(2)}"), 2)
                if 0.30 <= v <= 3.50:
                    val = v
                    bonus = 0.08
            elif re.fullmatch(r"\d{3}", txt):
                v = round(int(txt) / 100.0, 2)
                if 0.30 <= v <= 3.50:
                    val = v
            if val is not None:
                sc = conf + min(0.15, min_margin * 0.5) + bonus + (0.04 if th == 150 else 0.0)
                if sc > best_score:
                    best_score = sc
                    best_res = (val, conf, min_margin)
                if conf >= 0.78 and min_margin >= 0.14 and m:
                    return best_res
        return best_res

    def parse_focus_level(
        self,
        bgr: np.ndarray,
        bank: str = "focus_lvl",
    ) -> FocusIntRead:
        if bgr.size == 0:
            return FocusIntRead(None, 0.0, 0.0, "", ())
        # Trim 2px on left edge (avoids bright champion portrait pixels like Locke's collar/hair!)
        inner = bgr[:, 2:] if bgr.shape[1] > 14 else bgr
        up = cv2.resize(inner, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        use_bank = bank if self.has_bank(bank) else "stat_tiny"
        best: FocusIntRead = FocusIntRead(None, 0.0, 0.0, "", ())
        for th in (175, 160):
            txt, conf, min_margin, per_box_top2 = self.read_text_with_candidates(
                up, use_bank, allowed="0123456789", mode="white_strict", thresh=th,
                min_h=10, max_aspect_split=1.05, min_score=0.40,
            )
            val: int | None = None
            if re.fullmatch(r"\d{1,2}", txt):
                iv = int(txt)
                if 1 <= iv <= 20:
                    val = iv
            elif len(txt) == 3 and re.fullmatch(r"\d{3}", txt):
                # Rare bright portrait speck on left edge -> keep right-aligned 2-digit level if valid
                iv2 = int(txt[-2:])
                if 10 <= iv2 <= 20:
                    val = iv2
                    conf *= 0.90
            cands = self._expand_int_candidates(per_box_top2, 1, 20, val)
            cand_rd = FocusIntRead(val=val, conf=conf, min_margin=min_margin, raw_txt=txt, candidates=cands)
            if val is not None and conf >= best.conf:
                best = cand_rd
                if conf >= 0.80:
                    return best
        return best

    def parse_focus_rank(
        self,
        bgr: np.ndarray,
        max_rank: int = 5,
        bank: str = "focus_lvl",
    ) -> FocusIntRead:
        if bgr.size == 0:
            return FocusIntRead(None, 0.0, 0.0, "", ())
        up = cv2.resize(bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        use_bank = bank if self.has_bank(bank) else ("focus_stat" if self.has_bank("focus_stat") else "stat_tiny")
        allowed = "".join(str(d) for d in range(max_rank + 1))
        txt, conf, min_margin, per_box_top2 = self.read_text_with_candidates(
            up, use_bank, allowed=allowed, mode="white_strict", thresh=165,
            min_h=10, max_aspect_split=1.10, min_score=0.42,
        )
        val = int(txt) if (len(txt) == 1 and txt in allowed) else None
        cands = self._expand_int_candidates(per_box_top2, 0, max_rank, val) if len(per_box_top2) == 1 else ((val,) if val is not None else ())
        return FocusIntRead(val=val, conf=conf, min_margin=min_margin, raw_txt=txt, candidates=cands)

    def _get_bar_sliding_templates(
        self,
        bank: str,
        target_h: int,
    ) -> list[tuple[str, np.ndarray, int, int]]:
        cache = getattr(self, "_bar_tmpl_cache", None)
        if cache is None:
            cache = {}
            self._bar_tmpl_cache = cache
        key = (bank, target_h)
        if key in cache:
            return cache[key]
        binfo = self.banks.get(bank)
        if not binfo:
            return []
        tmpls: list[tuple[str, np.ndarray, int, int]] = []
        pad_x, pad_y = 1, 1
        for ch, raw, asp in zip(binfo["chars"], binfo["raw"], binfo["aspects"]):
            tw = max(4, int(round(target_h * float(asp))))
            t = cv2.resize(raw.astype(np.float32), (tw, target_h), interpolation=cv2.INTER_AREA)
            tp = cv2.copyMakeBorder(t, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
            tmpls.append((ch, tp, tw + 2 * pad_x, target_h + 2 * pad_y))
        cache[key] = tmpls
        return tmpls

    def parse_focus_fraction(
        self,
        bgr: np.ndarray,
        lo_max: int = 50,
        hi_max: int = 12000,
        bank: str = "focus_bar",
        is_hp: bool = False,
    ) -> FocusFracRead:
        """Zero-segmentation sliding-window template OCR on 2x min-channel HP / Mana / Energy / Dead bars."""
        if bgr.size == 0 or bgr.shape[1] < 16:
            return FocusFracRead(None, None, 0.0, 0.0, "", (), ())
        use_bank = bank if self.has_bank(bank) else "hud_small"
        th_h = 12 if is_hp else 18
        tmpls = self._get_bar_sliding_templates(use_bank, th_h)
        if not tmpls:
            return FocusFracRead(None, None, 0.0, 0.0, "", (), ())

        inner = bgr[:, 2:-2]
        c2 = cv2.resize(inner, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        mc = c2.min(axis=2).astype(np.float32)
        mc_pad = cv2.copyMakeBorder(mc, 2, 2, 3, 3, cv2.BORDER_CONSTANT, value=0.0)
        # Saturation map (for filtering colored red-damage vertical bar edges against '1'/'/')
        hsv2 = cv2.cvtColor(c2, cv2.COLOR_BGR2HSV)
        sat_pad = cv2.copyMakeBorder(hsv2[:, :, 1].astype(np.float32), 2, 2, 3, 3, cv2.BORDER_CONSTANT, value=255.0)

        # Lock onto the single best vertical row y_best using wide digits (0,2..9)
        y_scores = np.zeros(mc_pad.shape[0], dtype=np.float32)
        for ch, tp, pw, ph in tmpls:
            if ch in ("1", "/") or mc_pad.shape[0] < ph or mc_pad.shape[1] < pw:
                continue
            res = cv2.matchTemplate(mc_pad, tp, cv2.TM_CCOEFF_NORMED)
            y_scores[:res.shape[0]] = np.maximum(y_scores[:res.shape[0]], res.max(axis=1))
        y_lo, y_hi = (5, 16) if is_hp else (4, 14)
        y_end = min(y_hi, len(y_scores))
        if y_end <= y_lo:
            return FocusFracRead(None, None, 0.0, 0.0, "", (), ())
        y_best = y_lo + int(np.argmax(y_scores[y_lo:y_end]))
        ph0 = th_h + 2
        by0 = max(0, y_best - 1)
        by1 = min(mc_pad.shape[0], y_best + ph0 + 1)
        band = mc_pad[by0:by1, :]
        sat_band = sat_pad[by0:by1, :]

        # Store per-match (eff, sc, ch, x0, x1)
        cands: list[tuple[float, float, str, int, int]] = []
        raw_maps: dict[str, np.ndarray] = {}
        bw_total = band.shape[1]
        for ch, tp, pw, ph in tmpls:
            if band.shape[0] < ph or band.shape[1] < pw:
                continue
            res = cv2.matchTemplate(band, tp, cv2.TM_CCOEFF_NORMED)
            col_max = res.max(axis=0)
            raw_maps[ch] = col_max
            if ch == "/":
                min_sc = 0.62 if is_hp else 0.56
            elif ch == "1":
                min_sc = 0.72
            else:
                min_sc = 0.60 if is_hp else 0.62
            for x in range(len(col_max)):
                sc = float(col_max[x])
                if sc < min_sc:
                    continue
                if ch == "/":
                    cx_sl = x + 0.5 * pw
                    if not (0.26 * bw_total <= cx_sl <= 0.74 * bw_total):
                        continue
                p = band[:, x:x + pw]
                p_max = float(p.max())
                p_rng = float(p_max - p.min())
                if p_rng < (55.0 if is_hp else 75.0):
                    continue
                if p_max < (105.0 if is_hp else 135.0):
                    continue
                # Reject colored vertical bar edges (green->black / yellow->black edges have high saturation!)
                sp = sat_band[:, x:x + pw]
                bright_m = p >= (p.min() + 0.60 * p_rng)
                if not bright_m.any():
                    continue
                med_sat = float(np.median(sp[bright_m]))
                if ch in ("1", "/"):
                    max_sat = 145.0 if ch == "1" else (165.0 if is_hp else 185.0)
                    if med_sat > max_sat:
                        continue
                elif med_sat > (185.0 if is_hp else 195.0):
                    continue
                # Priority bonus: digits 0-9 outrank '/' by +0.08 so '7' is never hijacked by '/'
                if ch == "/":
                    eff = sc - 0.04
                elif ch == "1":
                    eff = sc + 0.02
                else:
                    eff = sc + 0.04
                cands.append((eff, sc, ch, x, x + pw))

        cands.sort(reverse=True)
        picked: list[tuple[float, float, str, int, int]] = []
        for eff, sc, ch, x0, x1 in cands:
            cx = 0.5 * (x0 + x1)
            conflict = False
            for _, _, _, px0, px1 in picked:
                pcx = 0.5 * (px0 + px1)
                ov = min(x1, px1) - max(x0, px0)
                min_w = min(x1 - x0, px1 - px0)
                if ov > 0.28 * min_w or abs(cx - pcx) < max(5.0, 0.50 * min_w):
                    conflict = True
                    break
            if not conflict:
                picked.append((eff, sc, ch, x0, x1))

        picked.sort(key=lambda z: z[3])
        if not picked:
            return FocusFracRead(None, None, 0.0, 0.0, "", (), ())

        w_mid = 0.5 * bw_total
        sl_positions = [i for i, z in enumerate(picked) if z[2] == "/"]
        max_digit_gap = 7 if is_hp else 10
        max_sl_gap = 16 if is_hp else 22

        if sl_positions:
            # Prefer the '/' with balanced widest neighbor gap near center (prevents '7' in '1767/1/67' hijacking '/')
            def _sl_rank(idx: int) -> tuple[float, float]:
                gl = (picked[idx][3] - picked[idx - 1][4]) if idx > 0 else -10.0
                gr = (picked[idx + 1][3] - picked[idx][4]) if idx + 1 < len(picked) else -10.0
                dist_c = abs(0.5 * (picked[idx][3] + picked[idx][4]) - w_mid)
                return (min(gl, gr) + 0.25 * (gl + gr) - dist_c * 0.15, -dist_c)
            sl_i = max(sl_positions, key=_sl_rank)
            lo_i = sl_i
            while lo_i > 0:
                allowed_g = max_sl_gap if lo_i == sl_i else max_digit_gap
                if (picked[lo_i][3] - picked[lo_i - 1][4]) <= allowed_g:
                    lo_i -= 1
                else:
                    break
            hi_i = sl_i
            while hi_i < len(picked) - 1:
                allowed_g = max_sl_gap if hi_i == sl_i else max_digit_gap
                if (picked[hi_i + 1][3] - picked[hi_i][4]) <= allowed_g:
                    hi_i += 1
                else:
                    break
            kept = picked[lo_i:hi_i + 1]
            rel_sl = sl_i - lo_i
            left_items = kept[:rel_sl]
            right_items = kept[rel_sl + 1:]
        else:
            # Gap fallback (fixes yellow Energy bars like '200200', '160200', '153200' when '/' is faint!)
            min_split_gap = 6 if is_hp else 9
            best_split = None
            best_gap = -1.0
            for i in range(len(picked) - 1):
                gap = picked[i + 1][3] - picked[i][4]
                g_mid = 0.5 * (picked[i][4] + picked[i + 1][3])
                if gap >= min_split_gap and (0.28 * bw_total <= g_mid <= 0.72 * bw_total):
                    if gap > best_gap:
                        best_gap = gap
                        best_split = i
            if best_split is not None:
                lo_i = best_split
                while lo_i > 0 and (picked[lo_i][3] - picked[lo_i - 1][4]) <= max_digit_gap:
                    lo_i -= 1
                hi_i = best_split + 1
                while hi_i < len(picked) - 1 and (picked[hi_i + 1][3] - picked[hi_i][4]) <= max_digit_gap:
                    hi_i += 1
                left_items = picked[lo_i:best_split + 1]
                right_items = picked[best_split + 1:hi_i + 1]
                kept = left_items + right_items
            else:
                # Fallback when '/' itself was misread as '7' or '1' (e.g. Olaf '120573651' -> '1205/3651'!)
                sub_i = None
                best_sub_sc = -999.0
                for i in range(1, len(picked) - 1):
                    if picked[i][2] not in ("7", "1"):
                        continue
                    cx_i = 0.5 * (picked[i][3] + picked[i][4])
                    if not (0.26 * bw_total <= cx_i <= 0.74 * bw_total):
                        continue
                    gl = picked[i][3] - picked[i - 1][4]
                    gr = picked[i + 1][3] - picked[i][4]
                    sc_i = min(gl, gr) + 0.3 * (gl + gr) - abs(cx_i - w_mid) * 0.1
                    if sc_i > best_sub_sc:
                        best_sub_sc = sc_i
                        sub_i = i
                if sub_i is None:
                    txt = "".join(z[2] for z in picked)
                    return FocusFracRead(None, None, float(np.mean([z[1] for z in picked])), 0.0, txt, (), ())
                lo_i = sub_i
                while lo_i > 0:
                    allowed_g = max_sl_gap if lo_i == sub_i else max_digit_gap
                    if (picked[lo_i][3] - picked[lo_i - 1][4]) <= allowed_g:
                        lo_i -= 1
                    else:
                        break
                hi_i = sub_i
                while hi_i < len(picked) - 1:
                    allowed_g = max_sl_gap if hi_i == sub_i else max_digit_gap
                    if (picked[hi_i + 1][3] - picked[hi_i][4]) <= allowed_g:
                        hi_i += 1
                    else:
                        break
                left_items = picked[lo_i:sub_i]
                right_items = picked[sub_i + 1:hi_i + 1]
                kept = left_items + right_items

        def _build_side_cands(side_items: list[tuple[float, float, str, int, int]]) -> tuple[int | None, tuple[int, ...], float]:
            if not side_items:
                return None, (), 0.0
            chars_adj: list[str] = []
            alt_choices: list[list[str]] = []
            margins: list[float] = []
            for _, sc, ch, x0, x1 in side_items:
                # Any extra non-separator '/' inside left/right operands is a '7' on 12px HP bars (e.g. 1767/1/67 -> 1767/1767)
                eff_ch = "7" if ch == "/" else ch
                best_alt = None
                best_alt_sc = -1.0
                for ach, cmap in raw_maps.items():
                    if ach in (eff_ch, "/") or x0 >= len(cmap):
                        continue
                    w_slice = cmap[max(0, x0 - 2):min(len(cmap), x0 + 3)]
                    asc = float(w_slice.max()) if len(w_slice) else -1.0
                    if asc > best_alt_sc:
                        best_alt_sc = asc
                        best_alt = ach
                chars_adj.append(eff_ch)
                mg = sc - best_alt_sc if best_alt is not None else 1.0
                margins.append(mg)
                if best_alt is not None and mg < 0.15:
                    alt_choices.append([eff_ch, best_alt])
                else:
                    alt_choices.append([eff_ch])
            s_str = "".join(chars_adj)
            if not s_str.isdigit():
                return None, (), 0.0
            primary = int(s_str)
            amb_cnt = sum(1 for c in alt_choices if len(c) > 1)
            if amb_cnt > 2:
                tight = sorted(range(len(margins)), key=lambda idx: margins[idx])[:2]
                alt_choices = [alt_choices[i] if i in tight else [alt_choices[i][0]] for i in range(len(alt_choices))]
            cands_out: list[int] = [primary]
            for combo in product(*alt_choices):
                cs = "".join(combo)
                if cs.isdigit():
                    iv = int(cs)
                    if iv not in cands_out:
                        cands_out.append(iv)
                        if len(cands_out) >= 6:
                            break
            return primary, tuple(cands_out), float(min(margins)) if margins else 0.0

        l_val, l_cands, l_mg = _build_side_cands(left_items)
        r_val, r_cands, r_mg = _build_side_cands(right_items)
        raw_txt = "".join(z[2] for z in left_items) + "/" + "".join(z[2] for z in right_items)
        avg_cf = float(np.mean([z[1] for z in kept]))
        l_cands = tuple(v for v in l_cands if 0 <= v <= hi_max)
        r_cands = tuple(v for v in r_cands if lo_max <= v <= hi_max)
        if l_val is not None and r_val is not None and lo_max <= r_val <= hi_max and 0 <= l_val <= r_val:
            return FocusFracRead(l_val, r_val, avg_cf, min(l_mg, r_mg), raw_txt, l_cands, r_cands)
        return FocusFracRead(None, None, avg_cf, min(l_mg, r_mg), raw_txt, l_cands, r_cands)

    def parse_focus_cd(
        self,
        bgr: np.ndarray,
        bank: str = "focus_cd",
    ) -> tuple[float | None, float, float]:
        if bgr.size == 0:
            return None, 0.0, 0.0
        up = cv2.resize(bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        use_bank = bank if self.has_bank(bank) else "stat_tiny"
        best_val: float | None = None
        best_cf = 0.0
        best_mg = 0.0
        for th in (185, 165):
            mask = extract_fg_mask(up, mode="white_strict", thresh=th)
            raw_boxes = segment_glyph_boxes(mask, min_h=4, min_w=2, max_aspect_split=1.05)
            # Strict upper-band CD digit filter: y in [2..9], h in [11..17], w >= 3
            # Rejects BOTH vertical radial-sweep lines (y=0, h=19..20) AND lower sweep slivers (y>=18, h<=9)!
            digit_boxes = sorted(
                [b for b in raw_boxes if 2 <= b[1] <= 9 and 11 <= b[3] <= 17 and b[2] >= 3],
                key=lambda b: b[0],
            )
            if not digit_boxes:
                continue
            # Build clean mask containing ONLY digit_boxes (never passes stray dots into OCR!)
            d_mask = np.zeros_like(mask)
            for bx, by, bw, bh in digit_boxes:
                d_mask[by:by + bh, bx:bx + bw] = mask[by:by + bh, bx:bx + bw]
            bx0 = max(0, digit_boxes[0][0] - 1)
            by0 = max(0, min(b[1] for b in digit_boxes) - 1)
            bx1 = min(up.shape[1], max(b[0] + b[2] for b in digit_boxes) + 1)
            by1 = min(up.shape[0], max(b[1] + b[3] for b in digit_boxes) + 1)
            # Render digits cleanly on black bg (so removed vertical sweep lines can't re-enter OCR!)
            sub_g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
            sub_clean = np.where(d_mask > 0, sub_g, 0)[by0:by1, bx0:bx1]
            sub = cv2.cvtColor(sub_clean, cv2.COLOR_GRAY2BGR)
            txt, conf, min_margin, _ = self.read_text_with_candidates(
                sub, use_bank, allowed="0123456789", mode="white_strict", thresh=th,
                min_h=9, max_aspect_split=1.05, min_score=0.42,
            )
            if not re.fullmatch(r"\d{1,3}", txt):
                continue
            # LoL ONLY shows a decimal below 1.0s ('0.1'..'0.9') — never for multi-digit integer CDs!
            if len(txt) == 2 and txt[0] == "0" and txt[1] != "0":
                val = round(float(f"0.{txt[1]}"), 1)
            elif len(txt) == 2 and txt[0] == "0" and txt[1] == "0":
                continue
            else:
                iv = int(txt)
                if not (1 <= iv <= 360):
                    continue
                val = float(iv)
            if 0.1 <= val <= 360.0 and conf > best_cf:
                best_val, best_cf, best_mg = val, conf, min_margin
                if conf >= 0.80:
                    return best_val, best_cf, best_mg
        return best_val, best_cf, best_mg

    def parse_focus_stack(
        self,
        bgr: np.ndarray,
        bank: str = "focus_cd",
    ) -> FocusIntRead:
        if bgr.size == 0:
            return FocusIntRead(None, 0.0, 0.0, "", ())
        # Trim 2px on right edge to avoid outer white icon border matching trailing '1' (e.g. Corki R 3->31)
        inner = bgr[:, :-2] if bgr.shape[1] > 16 else bgr
        up = cv2.resize(inner, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        use_bank = bank if self.has_bank(bank) else "stat_tiny"
        mask = extract_fg_mask(up, mode="white_strict", thresh=160)
        raw_boxes = segment_glyph_boxes(mask, min_h=12, max_aspect_split=1.05)
        # Keep only crisp overhang-aligned stack/charge digits (y <= 5, height 13..17, width >= 4)
        valid_boxes = [
            b for b in raw_boxes
            if 0 <= b[1] <= 5 and 13 <= b[3] <= 17 and b[2] >= 4
        ]
        if not valid_boxes:
            return FocusIntRead(None, 0.0, 0.0, "", ())
        valid_boxes.sort(key=lambda b: b[0])
        # Real corner badges are strictly right-aligned inside the icon box (rightmost edge >= 40 in trimmed 60px crop)
        if valid_boxes[-1][0] + valid_boxes[-1][2] < 40:
            return FocusIntRead(None, 0.0, 0.0, "", ())
        kept = [valid_boxes[-1]]
        for b in reversed(valid_boxes[:-1]):
            if kept[0][0] - (b[0] + b[2]) <= 12:
                kept.insert(0, b)
            else:
                break
        bx0 = max(0, kept[0][0] - 1)
        bx1 = min(up.shape[1], kept[-1][0] + kept[-1][2] + 1)
        by0 = max(0, min(b[1] for b in kept) - 1)
        by1 = min(up.shape[0], max(b[1] + b[3] for b in kept) + 1)
        sub = up[by0:by1, bx0:bx1]
        txt, conf, min_margin, per_box_top2 = self.read_text_with_candidates(
            sub, use_bank, allowed="0123456789", mode="white_strict", thresh=160,
            min_h=12, max_aspect_split=1.05, min_score=0.45,
        )
        val: int | None = None
        if re.fullmatch(r"\d{1,4}", txt):
            iv = int(txt)
            if 1 <= iv <= 9999:
                val = iv
        cands = self._expand_int_candidates(per_box_top2, 1, 9999, val)
        return FocusIntRead(val=val, conf=conf, min_margin=min_margin, raw_txt=txt, candidates=cands)

    def parse_obj_timer_sec(
        self,
        bgr: np.ndarray,
        max_sec: int = 485,
        thresh: int = 170,
        bank: str = "top_bold",
    ) -> ObjTimerRead:
        """Strictly parse top-left objective or Elder buff 'M:SS' timer with vertical-band anti-nametag filter."""
        if bgr.size == 0:
            return ObjTimerRead(None, 0.0, 0.0, "", ())
        use_bank = bank if self.has_bank(bank) else "top_bold"
        mask = extract_fg_mask(bgr, mode="white_strict", thresh=thresh)
        raw_boxes = segment_glyph_boxes(mask, min_h=12, max_aspect_split=1.08)
        # Actual digits are h=20, colon h=14..16 centered vertically inside 34px-tall ROI.
        # Filter strictly to 3 <= y <= 17 and 11 <= h <= 26 to reject tiny nametag/healthbar noise.
        kept = sorted(
            [b for b in raw_boxes if 3 <= b[1] <= 17 and 11 <= b[3] <= 26 and b[2] >= 2],
            key=lambda b: b[0],
        )
        if not kept:
            return ObjTimerRead(None, 0.0, 0.0, "", ())
        d_mask = np.zeros_like(mask)
        for bx, by, bw, bh in kept:
            d_mask[by:by + bh, bx:bx + bw] = mask[by:by + bh, bx:bx + bw]
        bx0 = max(0, kept[0][0] - 1)
        by0 = max(0, min(b[1] for b in kept) - 1)
        bx1 = min(bgr.shape[1], max(b[0] + b[2] for b in kept) + 1)
        by1 = min(bgr.shape[0], max(b[1] + b[3] for b in kept) + 1)
        sub_g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        sub_clean = np.where(d_mask > 0, sub_g, 0)[by0:by1, bx0:bx1]
        sub = cv2.cvtColor(sub_clean, cv2.COLOR_GRAY2BGR)
        txt, conf, min_margin, per_box_top2 = self.read_text_with_candidates(
            sub, use_bank, allowed="0123456789:", mode="white_strict", thresh=thresh,
            min_h=12, max_aspect_split=1.08, min_score=0.45,
        )

        def _parse_mss(s: str, mean_conf: float = 1.0, all_tall: bool = False) -> int | None:
            t = s.strip()
            m = re.fullmatch(r"(\d):(\d{2})", t)
            if m:
                mm, ss = int(m.group(1)), int(m.group(2))
                if ss < 60:
                    val = mm * 60 + ss
                    if 0 <= val <= max_sec:
                        return val
                return None
            # Strict 3-digit colon-dropped fallback
            m3 = re.fullmatch(r"(\d)(\d{2})", t)
            if m3 and all_tall and mean_conf >= 0.80:
                mm, ss = int(m3.group(1)), int(m3.group(2))
                if ss < 60:
                    val = mm * 60 + ss
                    if 0 <= val <= max_sec:
                        return val
            return None

        digit_heights = [b[3] for b in kept]
        all_tall_3 = (len(kept) == 3 and all(h >= 16 for h in digit_heights))
        primary = _parse_mss(txt, mean_conf=conf, all_tall=all_tall_3)
        cands: list[int] = []
        if primary is not None:
            cands.append(primary)
        if per_box_top2:
            amb: list[tuple[float, int]] = []
            for idx, top2 in enumerate(per_box_top2):
                if len(top2) >= 2 and (top2[0][1] - top2[1][1]) < 0.16:
                    amb.append((top2[0][1] - top2[1][1], idx))
            amb.sort()
            use_pos = {idx for _, idx in amb[:2]}
            choices = [
                [ch for ch, _ in top2[:2]] if idx in use_pos else [top2[0][0]]
                for idx, top2 in enumerate(per_box_top2)
            ]
            for combo in product(*choices):
                cv = _parse_mss("".join(combo), mean_conf=conf, all_tall=all_tall_3)
                if cv is not None and cv not in cands:
                    cands.append(cv)
                    if len(cands) >= 6:
                        break
        return ObjTimerRead(sec=primary, conf=conf, min_margin=min_margin, raw_txt=txt, candidates=tuple(cands))
