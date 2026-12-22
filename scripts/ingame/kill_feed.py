"""Top-right kill-feed band detector & 10-champion shift-tolerant icon matcher."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .layout import (
    KILLFEED_ASSIST_XS,
    KILLFEED_KILLER_X,
    KILLFEED_MAX_ROWS,
    KILLFEED_ROW_PITCH,
    KILLFEED_ROW_Y0,
    KILLFEED_STRIPE_X,
    KILLFEED_SWORDS_X,
    KILLFEED_VICTIM_X,
)


def _load_trimmed_template(path: Path, size: int, trim: int) -> np.ndarray | None:
    if not path.exists():
        return None
    im = cv2.imread(str(path))
    if im is None or im.size == 0:
        return None
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    return im[trim:size - trim, trim:size - trim].copy()


def _match_shift(
    crop: np.ndarray,
    cids: list[str],
    tmpls: dict[str, np.ndarray],
) -> tuple[str | None, float, float]:
    """Shift-tolerant TM_CCOEFF_NORMED template match against candidate champions."""
    if not cids or crop.size == 0:
        return None, 0.0, 0.0
    scores: list[tuple[float, str]] = []
    ch, cw = crop.shape[:2]
    for cid in cids:
        t = tmpls.get(cid)
        if t is None:
            continue
        if ch < t.shape[0] or cw < t.shape[1]:
            continue
        res = cv2.matchTemplate(crop, t, cv2.TM_CCOEFF_NORMED)
        _, mv, _, _ = cv2.minMaxLoc(res)
        scores.append((float(mv), cid))
    if not scores:
        return None, 0.0, 0.0
    scores.sort(key=lambda x: x[0], reverse=True)
    margin = (scores[0][0] - scores[1][0]) if len(scores) > 1 else 1.0
    return scores[0][1], scores[0][0], margin


class KillFeedExtractor:
    """Extracts per-frame top-right kill-feed champion kill observations (killer, victim, assists)."""

    def __init__(self, dd_dir: Path, roster_champ_ids: list[str]) -> None:
        self.dd_dir = dd_dir
        self.blue_ids: list[str] = list(roster_champ_ids[:5])
        self.red_ids: list[str] = list(roster_champ_ids[5:10])
        self.big_tmpls: dict[str, np.ndarray] = {}
        self.sml_tmpls: dict[str, np.ndarray] = {}

        icons_dir = dd_dir / "icons"
        for cid in self.blue_ids + self.red_ids:
            if not cid:
                continue
            p = icons_dir / f"{cid}.png"
            bt = _load_trimmed_template(p, size=34, trim=3)  # 28x28 inner
            st = _load_trimmed_template(p, size=24, trim=3)  # 18x18 inner
            if bt is not None:
                self.big_tmpls[cid] = bt
            if st is not None:
                self.sml_tmpls[cid] = st

    def extract(self, frame: np.ndarray, t_sec: float) -> list[dict[str, Any]]:
        """Scan up to KILLFEED_MAX_ROWS top-right bands and return verified champion-kill hits."""
        h_img, w_img = frame.shape[:2]
        if h_img < 400 or w_img < 1920:
            return []

        sx0, sx1 = KILLFEED_STRIPE_X
        vx0, vx1 = KILLFEED_VICTIM_X
        kx0, kx1 = KILLFEED_KILLER_X
        wx0, wx1 = KILLFEED_SWORDS_X

        hits: list[dict[str, Any]] = []
        for row in range(KILLFEED_MAX_ROWS):
            y0 = KILLFEED_ROW_Y0 + row * KILLFEED_ROW_PITCH
            if y0 + 42 > h_img:
                break

            # 1. Right-edge blue/red team stripe check
            rs = frame[y0 + 2:y0 + 38, sx0:sx1]
            hsv = cv2.cvtColor(rs, cv2.COLOR_BGR2HSV)
            b_on = float(((hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 100)).mean())
            r_on = float((((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168)) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 100)).mean())
            if max(b_on, r_on) < 0.45:
                continue

            side = "blue" if b_on > r_on else "red"
            friendly = self.blue_ids if side == "blue" else self.red_ids
            enemy = self.red_ids if side == "blue" else self.blue_ids

            # 2. Crossed-swords white ratio check
            sw = frame[y0 + 8:y0 + 34, wx0:wx1]
            swhsv = cv2.cvtColor(sw, cv2.COLOR_BGR2HSV)
            sw_w = float(((swhsv[:, :, 2] > 180) & (swhsv[:, :, 1] < 50)).mean())
            if sw_w < 0.08:
                continue

            # 3. Shift-tolerant killer & victim matching (+/- 4..5 px search window)
            k_crop = frame[max(0, y0 - 2):y0 + 42, kx0 - 4:kx1 + 5]
            v_crop = frame[max(0, y0 - 2):y0 + 42, vx0 - 4:vx1 + 5]
            kc, ks, km = _match_shift(k_crop, friendly, self.big_tmpls)
            vc, vs, vm = _match_shift(v_crop, enemy, self.big_tmpls)

            # Reject non-champion objective bands (turrets, grubs, dragons, herald, baron)
            if kc is None or vc is None or ks < 0.62 or km < 0.16 or vs < 0.62 or vm < 0.16:
                continue

            # 4. Contiguous right-to-left assist slots (tight +/-2px search window)
            assist_list: list[tuple[int, str, float, float]] = []
            used = {kc}
            for slot_idx, ax0 in enumerate(KILLFEED_ASSIST_XS):
                rem = [c for c in friendly if c not in used]
                if not rem:
                    break
                acrop = frame[y0 + 9:y0 + 38, ax0 - 2:ax0 + 27]
                ac, as_, am = _match_shift(acrop, rem, self.sml_tmpls)
                min_margin = 0.08 if len(rem) >= 2 else 0.0
                if ac is not None and as_ >= 0.56 and am >= min_margin:
                    assist_list.append((slot_idx, ac, round(as_, 3), round(am, 3)))
                    used.add(ac)
                else:
                    break

            hits.append({
                "t_sec": t_sec,
                "row": row,
                "side": side,
                "killer": kc,
                "k_score": round(ks, 3),
                "victim": vc,
                "v_score": round(vs, 3),
                "assists": assist_list,
            })

        return hits
