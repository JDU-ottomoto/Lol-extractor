"""Vectorized offline template matcher for Zone 3 items, trinkets, runes, and Season 2026 Role Quest slots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

TRINKET_IDS = ("3340", "3363", "3364", "3330")
EXTRA_SR_ITEM_IDS = {
    "1101", "1102", "1103",  # Jungle pets
    "2003", "2010", "2031", "2055",  # Consumables & wards
    "2150", "2151", "2152",  # Triple Tonic elixirs (Inspiration rune)
    "2422",  # Slightly Magical Footwear (Inspiration rune)
    "2530",  # Diadem of Songs (non-purchasable Tear evolution)
    "3040", "3042", "3121",  # Tear upgrades
    "3170", "3171", "3172", "3173", "3174", "3175", "3176",  # Tier-3 boots
    "3330", "3340", "3363", "3364",  # Trinkets
    "3513",  # Eye of the Herald (alt)
    "3865", "3866", "3867", "3869", "3870", "3871", "3876", "3877",  # Support quest items
    "4641",  # Stirring Wardstone
}
# Exclude pure-turret/unowned passive icons from SR matching
EXCLUDED_SR_ITEM_IDS = {"1503", "1509", "1510", "1516", "1517", "1518", "1519", "8001"}


def _alpha_composite_on_dark(rgba: np.ndarray, bg_bgr: tuple[int, int, int] = (20, 15, 13)) -> tuple[np.ndarray, np.ndarray]:
    """Composite RGBA PNG onto dark scoreboard BGR background and return (bgr, alpha_mask)."""
    if rgba.ndim == 2:
        bgr = cv2.cvtColor(rgba, cv2.COLOR_GRAY2BGR)
        return bgr, np.ones(bgr.shape[:2], dtype=np.uint8) * 255
    if rgba.shape[2] == 3:
        return rgba.copy(), np.ones(rgba.shape[:2], dtype=np.uint8) * 255
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    bg = np.array(bg_bgr, dtype=np.float32).reshape(1, 1, 3)
    out = rgba[:, :, :3].astype(np.float32) * alpha[:, :, None] + bg * (1.0 - alpha[:, :, None])
    return np.clip(out, 0, 255).astype(np.uint8), rgba[:, :, 3]


def _tight_crop_rune(bgr: np.ndarray, alpha: np.ndarray, pad_frac: float = 0.04) -> np.ndarray:
    ys, xs = np.where(alpha > 20)
    if len(xs) == 0:
        return bgr
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    h, w = bgr.shape[:2]
    px = max(0, int(round((x1 - x0) * pad_frac)))
    py = max(0, int(round((y1 - y0) * pad_frac)))
    x0, x1 = max(0, x0 - px), min(w, x1 + px)
    y0, y1 = max(0, y0 - py), min(h, y1 + py)
    # Pad to square so aspect ratio stays faithful
    crop = bgr[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    sq = np.full((side, side, 3), (20, 15, 13), dtype=np.uint8)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    sq[oy:oy + ch, ox:ox + cw] = crop
    return sq


def _norm_vec(v: np.ndarray) -> np.ndarray:
    vf = v.astype(np.float32).ravel()
    vf -= vf.mean()
    n = float(np.linalg.norm(vf))
    return vf / (n + 1e-6)


class GearMatcher:
    """Offline matcher for SR items, trinkets, rune keystones, secondary trees, and Role Quest bonus slots."""

    def __init__(self, dd_dir: Path) -> None:
        self.dd_dir = dd_dir
        self.item_names: dict[str, str] = {
            "quest_tp": "Unleashed Teleport",
            "quest_mid_boots": "Empowered Recall (Mid Quest)",
        }
        self.rune_names: dict[str, str] = {}
        self.rune_icon_paths: dict[str, Path] = {}
        mid_q_png = Path(__file__).resolve().parent.parent / "profiles" / "worlds_2026_ingame" / "quest_mid_boots.png"
        self.item_icon_paths: dict[str, Path] = {
            "quest_tp": dd_dir / "summoners" / "SummonerTeleport.png",
            "quest_mid_boots": mid_q_png,
        }

        # Stack-masked 20x20 mask for items & trinkets (excludes bottom-right 8x9 charge/stack digit corner!)
        imask = np.ones((20, 20), dtype=bool)
        imask[12:, 11:] = False
        self._item_mask = imask

        self._item_ids: list[str] = []
        self._item_bgr_mat = np.zeros((0, 1), dtype=np.float32)
        self._item_gray_mat = np.zeros((0, 1), dtype=np.float32)

        self._trinket_ids: list[str] = []
        self._trinket_bgr_mat = np.zeros((0, 1), dtype=np.float32)
        self._trinket_gray_mat = np.zeros((0, 1), dtype=np.float32)

        self._quest_ids: list[str] = []
        self._quest_bgr_mat = np.zeros((0, 1), dtype=np.float32)
        self._quest_gray_mat = np.zeros((0, 1), dtype=np.float32)

        self._ks_ids: list[str] = []
        self._ks_bgrs: list[np.ndarray] = []
        self._ks_grays: list[np.ndarray] = []

        self._sec_ids: list[str] = []
        self._sec_bgrs: list[np.ndarray] = []
        self._sec_grays: list[np.ndarray] = []

        self._load_items()
        self._load_runes()

    def _encode_item_vec(self, img20: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = self._item_mask
        vb = _norm_vec(img20[m])
        g = cv2.cvtColor(img20, cv2.COLOR_BGR2GRAY)
        vg = _norm_vec(g[m])
        return vb, vg

    def _load_items(self) -> None:
        ij = self.dd_dir / "item.json"
        if not ij.exists():
            return
        data = json.loads(ij.read_text(encoding="utf-8")).get("data", {})
        items_dir = self.dd_dir / "items"

        # Build canonical SR item list (deduplicating identical artwork to shortest canonical ID)
        seen_fn: dict[str, str] = {}
        sr_entries: list[tuple[str, dict[str, Any], Path]] = []
        for iid in sorted(data.keys(), key=lambda x: (len(x), int(x) if x.isdigit() else 999999)):
            info = data[iid]
            self.item_names[iid] = str(info.get("name") or iid)
            if iid in EXCLUDED_SR_ITEM_IDS:
                continue
            maps = info.get("maps") or {}
            purch = bool((info.get("gold") or {}).get("purchasable", False))
            is_ornn = info.get("requiredAlly") == "Ornn"
            in_sr = bool(maps.get("11", False)) and (purch or iid in EXTRA_SR_ITEM_IDS or is_ornn)
            if not in_sr:
                continue
            if len(iid) > 4 and iid not in EXTRA_SR_ITEM_IDS and not is_ornn:
                continue
            fn = (info.get("image") or {}).get("full")
            if not fn:
                continue
            p = items_dir / fn
            if not p.exists():
                continue
            self.item_icon_paths[iid] = p
            if fn in seen_fn and iid not in TRINKET_IDS:
                continue
            seen_fn[fn] = iid
            sr_entries.append((iid, info, p))

        item_ids, ib_list, ig_list = [], [], []
        tr_ids, tb_list, tg_list = [], [], []
        q_ids, qb_list, qg_list = [], [], []

        for iid, info, p in sr_entries:
            im = cv2.imread(str(p))
            if im is None:
                continue
            im20 = cv2.resize(im, (20, 20), interpolation=cv2.INTER_AREA)
            vb, vg = self._encode_item_vec(im20)
            if iid in TRINKET_IDS:
                tr_ids.append(iid)
                tb_list.append(vb)
                tg_list.append(vg)
                continue
            item_ids.append(iid)
            ib_list.append(vb)
            ig_list.append(vg)

            tags = set(info.get("tags") or [])
            if (
                iid in ("1101", "1102", "1103", "2055", "3170", "3171", "3172", "3173", "3174", "3175", "3176", "4641")
                or ("Boots" in tags and "Consumable" not in tags)
            ):
                q_ids.append(iid)
                qb_list.append(vb)
                qg_list.append(vg)

        # Add Unleashed Teleport into Role Quest bonus slot bank (Top Lane Quest!)
        tp_p = self.dd_dir / "summoners" / "SummonerTeleport.png"
        if tp_p.exists():
            tp_im = cv2.imread(str(tp_p))
            if tp_im is not None:
                tp20 = cv2.resize(tp_im, (20, 20), interpolation=cv2.INTER_AREA)
                vb, vg = self._encode_item_vec(tp20)
                q_ids.append("quest_tp")
                qb_list.append(vb)
                qg_list.append(vg)

        # Add calibrated Mid-Lane Empowered Recall / Tier-3 Boots quest icon
        q_anc_p = Path(__file__).resolve().parent.parent / "profiles" / "worlds_2026_ingame" / "quest_anchors.npz"
        if q_anc_p.exists():
            with np.load(str(q_anc_p)) as qa:
                if "quest_mid_boots" in qa.files:
                    mb_im = qa["quest_mid_boots"]
                    mb20 = cv2.resize(mb_im, (20, 20), interpolation=cv2.INTER_CUBIC)
                    vb, vg = self._encode_item_vec(mb20)
                    q_ids.append("quest_mid_boots")
                    qb_list.append(vb)
                    qg_list.append(vg)

        if item_ids:
            self._item_ids = item_ids
            self._item_bgr_mat = np.stack(ib_list, axis=0)
            self._item_gray_mat = np.stack(ig_list, axis=0)
        if tr_ids:
            self._trinket_ids = tr_ids
            self._trinket_bgr_mat = np.stack(tb_list, axis=0)
            self._trinket_gray_mat = np.stack(tg_list, axis=0)
        if q_ids:
            self._quest_ids = q_ids
            self._quest_bgr_mat = np.stack(qb_list, axis=0)
            self._quest_gray_mat = np.stack(qg_list, axis=0)

    def _load_runes(self) -> None:
        rj = self.dd_dir / "runesReforged.json"
        if not rj.exists():
            return
        trees = json.loads(rj.read_text(encoding="utf-8"))
        runes_dir = self.dd_dir / "runes"
        for tree in trees:
            tid = str(tree["id"])
            self.rune_names[tid] = str(tree.get("name") or tid)
            t_rel = tree.get("icon")
            if t_rel and (runes_dir / t_rel).exists():
                tp = runes_dir / t_rel
                self.rune_icon_paths[tid] = tp
                raw = cv2.imread(str(tp), cv2.IMREAD_UNCHANGED)
                if raw is not None:
                    bgr, alpha = _alpha_composite_on_dark(raw)
                    sq = _tight_crop_rune(bgr, alpha, pad_frac=0.05)
                    t12 = cv2.resize(sq, (11, 11), interpolation=cv2.INTER_AREA)
                    self._sec_ids.append(tid)
                    self._sec_bgrs.append(t12)
                    self._sec_grays.append(cv2.cvtColor(t12, cv2.COLOR_BGR2GRAY))
            slots = tree.get("slots") or []
            if slots:
                for ro in slots[0].get("runes") or []:
                    rid = str(ro["id"])
                    self.rune_names[rid] = str(ro.get("name") or rid)
                    r_rel = ro.get("icon")
                    if r_rel and (runes_dir / r_rel).exists():
                        rp = runes_dir / r_rel
                        self.rune_icon_paths[rid] = rp
                        raw = cv2.imread(str(rp), cv2.IMREAD_UNCHANGED)
                        if raw is not None:
                            bgr, alpha = _alpha_composite_on_dark(raw)
                            sq = _tight_crop_rune(bgr, alpha, pad_frac=0.02)
                            t15 = cv2.resize(sq, (14, 14), interpolation=cv2.INTER_AREA)
                            self._ks_ids.append(rid)
                            self._ks_bgrs.append(t15)
                            self._ks_grays.append(cv2.cvtColor(t15, cv2.COLOR_BGR2GRAY))

    @staticmethod
    def is_slot_empty(crop: np.ndarray) -> bool:
        """Fast empty-slot detector (flat dark broadcast socket: V_mean~24, V_std~1 vs filled V_std~47-58)."""
        if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
            return True
        inner = crop[3:-3, 3:-3]
        if inner.size == 0:
            return True
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        v_mean = float(v.mean())
        v_std = float(v.std())
        return bool((v_mean < 32.0 and v_std < 14.0) or (v_std < 10.0 and float(np.percentile(v, 90)) < 48.0))

    def _match_mat(
        self,
        crop: np.ndarray,
        ids: list[str],
        bgr_mat: np.ndarray,
        gray_mat: np.ndarray,
        min_score: float,
        shift: bool = False,
    ) -> tuple[str | None, float]:
        if not ids or self.is_slot_empty(crop):
            return None, 0.0
        ch, cw = crop.shape[:2]
        if shift and ch >= 20 and cw >= 20:
            candidates = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    y0 = max(0, 2 + dy)
                    x0 = max(0, 2 + dx)
                    y1 = y0 + 20
                    x1 = x0 + 20
                    if y1 <= ch and x1 <= cw:
                        candidates.append(crop[y0:y1, x0:x1])
            if not candidates:
                candidates = [cv2.resize(crop[2:-2, 2:-2] if ch >= 8 and cw >= 8 else crop, (20, 20), interpolation=cv2.INTER_AREA)]
        else:
            inner = crop[2:-2, 2:-2] if (ch >= 22 and cw >= 22) else crop
            candidates = [cv2.resize(inner, (20, 20), interpolation=cv2.INTER_AREA)]

        best_id: str | None = None
        best_s = -1.0
        for c20 in candidates:
            vb, vg = self._encode_item_vec(c20)
            sb = bgr_mat @ vb
            sg = gray_mat @ vg
            sc = 0.65 * sb + 0.35 * sg
            idx = int(np.argmax(sc))
            val = float(sc[idx])
            if val > best_s:
                best_s = val
                best_id = ids[idx]
        if best_id is None or best_s < min_score:
            return None, round(max(0.0, best_s), 3)
        return best_id, round(best_s, 3)

    def match_item(self, crop: np.ndarray, min_score: float = 0.40, shift: bool = True) -> tuple[str | None, float]:
        return self._match_mat(crop, self._item_ids, self._item_bgr_mat, self._item_gray_mat, min_score=min_score, shift=shift)

    def match_trinket(
        self,
        crop: np.ndarray,
        min_score: float = 0.34,
        shift: bool = True,
        allow_fiddle: bool = False,
    ) -> tuple[str | None, float]:
        if allow_fiddle or "3330" not in self._trinket_ids:
            return self._match_mat(crop, self._trinket_ids, self._trinket_bgr_mat, self._trinket_gray_mat, min_score=min_score, shift=shift)
        keep = [i for i, tid in enumerate(self._trinket_ids) if tid != "3330"]
        if not keep:
            return None, 0.0
        ids = [self._trinket_ids[i] for i in keep]
        return self._match_mat(crop, ids, self._trinket_bgr_mat[keep], self._trinket_gray_mat[keep], min_score=min_score, shift=shift)

    def match_quest_item(self, crop: np.ndarray, min_score: float = 0.36, shift: bool = False) -> tuple[str | None, float]:
        # Quest slot icon (rune_secondary 18x18) has a 1px colored border on all 4 sides -> trim 1px!
        # Strictly match against Role Quest bank (Unleashed TP, Jungle Pets, Boots T1-3, Control Ward, Wardstone).
        inner = crop[1:-1, 1:-1] if (crop.shape[0] >= 16 and crop.shape[1] >= 16) else crop
        return self._match_mat(inner, self._quest_ids, self._quest_bgr_mat, self._quest_gray_mat, min_score=min_score, shift=shift)

    def _match_templates(
        self,
        crop: np.ndarray,
        ids: list[str],
        tbgrs: list[np.ndarray],
        tgrays: list[np.ndarray],
        min_score: float,
    ) -> tuple[str | None, float]:
        if not ids or crop.size == 0:
            return None, 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        if float(hsv[:, :, 2].mean()) < 14.0 and float(hsv[:, :, 2].std()) < 10.0:
            return None, 0.0
        g_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        best_id: str | None = None
        best_s = -1.0
        for rid, tb, tg in zip(ids, tbgrs, tgrays):
            if crop.shape[0] < tb.shape[0] or crop.shape[1] < tb.shape[1]:
                continue
            rb = cv2.matchTemplate(crop, tb, cv2.TM_CCOEFF_NORMED)
            rg = cv2.matchTemplate(g_crop, tg, cv2.TM_CCOEFF_NORMED)
            sb = float(np.where(np.isfinite(rb), rb, -1.0).max()) if rb.size else -1.0
            sg = float(np.where(np.isfinite(rg), rg, -1.0).max()) if rg.size else -1.0
            sc = 0.65 * sb + 0.35 * sg
            if sc > best_s:
                best_s = sc
                best_id = rid
        if best_id is None or best_s < min_score:
            return None, round(max(0.0, best_s), 3)
        return best_id, round(best_s, 3)

    def match_keystone(self, crop: np.ndarray, min_score: float = 0.42) -> tuple[str | None, float]:
        return self._match_templates(crop, self._ks_ids, self._ks_bgrs, self._ks_grays, min_score=min_score)

    def match_secondary_tree(self, crop: np.ndarray, min_score: float = 0.38) -> tuple[str | None, float]:
        return self._match_templates(crop, self._sec_ids, self._sec_bgrs, self._sec_grays, min_score=min_score)

    @staticmethod
    def is_quest_border_gold(quest_crop: np.ndarray) -> bool:
        """Detect Role Quest completion warm-gold perimeter frame (hue-gated) on tight 20x20 box."""
        if quest_crop.size == 0 or quest_crop.shape[0] < 14 or quest_crop.shape[1] < 14:
            return False
        # Trim 24x24 quest_slot down to tight 20x20 perimeter right on the colored border
        qc = quest_crop[2:-2, 2:-2] if (quest_crop.shape[0] >= 24 and quest_crop.shape[1] >= 24) else quest_crop
        hsv = cv2.cvtColor(qc, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        ring = np.zeros(h.shape, dtype=bool)
        ring[:2, :] = True
        ring[-2:, :] = True
        ring[:, :2] = True
        ring[:, -2:] = True
        gold = (h >= 10) & (h <= 42) & (s >= 45) & (v >= 70)
        frame_frac = float(gold[ring].mean())
        ring_v = float(v[ring].mean())
        inner = qc[3:-3, 3:-3]
        ihsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        fill_frac = float((ihsv[:, :, 2] > 35).mean())
        return bool(frame_frac >= 0.20 and ring_v >= 55.0 and fill_frac >= 0.65)
