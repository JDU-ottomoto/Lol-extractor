"""Exact Worlds 2026 (1920x1080) in-game HUD coordinates, mode classifier, and SR map geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

BASE_W = 1920
BASE_H = 1080

HUD_MODE_STANDARD = "standard"
HUD_MODE_TEAMFIGHT = "teamfight"
HUD_MODE_REPLAY = "replay"
HUD_MODE_UNKNOWN = "unknown"

# ---------------------------------------------------------------------------
# Zone 1: Top-Left Objectives & Top-Center Scoreboard
# ---------------------------------------------------------------------------
TOP_LEFT_STRIP = (6, 8, 236, 62)  # x0, y0, x1, y1 (230x54 even dims)
TOP_OBJ_SLOT0_ICON = (15, 15, 51, 55)            # 36x40 Voidgrubs / Herald / Baron
TOP_OBJ_SLOT0_TIMER = (59, 18, 110, 52)          # 51x34 M:SS when Top Pit is respawning
TOP_OBJ_SLOT1_ICON_COMPACT = (63, 15, 99, 55)    # 36x40 Dragon/Elder icon when Top Pit is UP
TOP_OBJ_SLOT1_TIMER_COMPACT = (107, 18, 158, 52) # 51x34
TOP_OBJ_SLOT1_ICON_WIDE = (123, 15, 159, 55)     # 36x40 Dragon/Elder icon when Top Pit has a timer
TOP_OBJ_SLOT1_TIMER_WIDE = (167, 18, 218, 52)    # 51x34
TOP_CENTER_BAR = (515, 8, 1405, 106)

TOP_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue_towers": (740, 16, 780, 56),
    "blue_gold": (806, 16, 890, 55),
    "blue_gold_diff": (804, 54, 876, 74),
    "blue_kills": (896, 14, 944, 58),
    "red_kills": (976, 14, 1024, 58),
    "red_gold": (1028, 16, 1112, 55),
    "red_gold_diff": (1042, 54, 1114, 74),
    "red_towers": (1140, 16, 1180, 56),
    "game_clock": (922, 74, 998, 104),
    "blue_grubs": (740, 74, 770, 102),
    "red_grubs": (1148, 74, 1178, 102),
}

TOP_GOLD_ANCHOR_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue_coin": (782, 31, 805, 51),
    "red_coin": (1114, 31, 1137, 51),
    "center_logo": (944, 18, 976, 54),
}
TOP_GOLD_STRIP = (780, 14, 1140, 76)  # 360x62 strip covering coins, team golds, and pills

TOP_TOWER_ANCHOR_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue_tower_icon": (716, 26, 738, 54),
    "red_tower_icon": (1182, 26, 1204, 54),
}
TOP_TOWER_LEFT_STRIP = (714, 14, 780, 58)   # 66x44 covering blue turret icon + blue_towers
TOP_TOWER_RIGHT_STRIP = (1140, 14, 1206, 58)  # 66x44 covering red_towers + red turret icon

TOP_KILLS_STRIP = (896, 14, 1024, 58)  # 128x44 strip covering blue_kills, center_logo, red_kills

# Top-right kill-feed band stack (verified on Worlds 2026 1920x1080 Games 1-4)
KILLFEED_ROW_Y0 = 144
KILLFEED_ROW_PITCH = 44
KILLFEED_MAX_ROWS = 5
KILLFEED_STRIPE_X = (1914, 1920)
KILLFEED_VICTIM_X = (1874, 1909)   # 35x35 victim icon, dy = +3..+38
KILLFEED_SWORDS_X = (1844, 1868)   # white crossed swords, dy = +8..+34
KILLFEED_KILLER_X = (1802, 1837)   # 35x35 killer icon, dy = +3..+38
KILLFEED_ASSIST_XS = (1767, 1733, 1699, 1665)  # four 25x25 assist slots R-to-L, dy = +11..+36

# Top-HUD Baron Powerplay bubble (Worlds 2026 1920x1080, verified Games 1-4)
BARON_ICON_TEMPLATE_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue": (425, 22, 451, 48),   # 26x26 resting Baron head icon
    "red": (1469, 22, 1495, 48),  # 26x26 resting Baron head icon
}
BARON_SEARCH_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue": (412, 16, 514, 54),   # 102x38 horizontal slide-in corridor
    "red": (1406, 16, 1508, 54),  # 102x38 horizontal slide-in corridor
}
BARON_PROG_BAR_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue": (340, 56, 513, 67),   # lavender progress bar for earliest peek backtrack
    "red": (1407, 56, 1580, 67),
}
TOP_BARON_LEFT_STRIP = (340, 12, 514, 72)    # 174x60
TOP_BARON_RIGHT_STRIP = (1406, 12, 1580, 72)  # 174x60

# Active Elder Dragon Buff card (normal side-of-top-HUD + compact stacked under Baron Powerplay)
ELDER_ICON_TEMPLATE_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue": (466, 14, 506, 58),   # 40x44
    "red": (1414, 14, 1454, 58),  # 40x44
}
ELDER_SEARCH_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue": (450, 10, 514, 62),   # 64x52 slide-in corridor
    "red": (1406, 10, 1470, 62),  # 64x52 slide-in corridor
}
ELDER_TIMER_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue": (392, 18, 462, 52),   # 70x34
    "red": (1458, 18, 1528, 52),  # 70x34
}
ELDER_PROG_BAR_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue": (388, 60, 506, 68),   # 118x8
    "red": (1414, 60, 1532, 68),  # 118x8
}
ELDER_STACKED_ICON_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue": (340, 76, 369, 105),  # 29x29
    "red": (1551, 76, 1580, 105), # 29x29
}
ELDER_STACKED_SEARCH_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue": (334, 70, 514, 110),   # 180x40
    "red": (1406, 70, 1586, 110),  # 180x40
}
ELDER_STACKED_BAR_ROIS: dict[str, tuple[int, int, int, int]] = {
    "blue": (372, 86, 506, 96),   # 134x10
    "red": (1414, 86, 1548, 96),  # 134x10
}
TOP_ELDER_LEFT_STRIP = (334, 10, 514, 110)    # 180x100 even
TOP_ELDER_RIGHT_STRIP = (1406, 10, 1586, 110) # 180x100 even

# Dragon slots along bottom row of top scoreboard (up to 4 per team, y=75..101).
# Blue dragons fill right-to-left from clock; Red dragons fill left-to-right from clock.
BLUE_DRAGON_SLOTS: list[tuple[int, int, int, int]] = [
    (878, 75, 904, 101),
    (850, 75, 876, 101),
    (822, 75, 848, 101),
    (794, 75, 820, 101),
]
RED_DRAGON_SLOTS: list[tuple[int, int, int, int]] = [
    (1015, 75, 1041, 101),
    (1043, 75, 1069, 101),
    (1071, 75, 1097, 101),
    (1099, 75, 1125, 101),
]

# ---------------------------------------------------------------------------
# Zone 2: Bottom-Left Selected Champion Panel (verified Worlds 2026 1080p, Games 1-4)
# ---------------------------------------------------------------------------
BOT_LEFT_PANEL = (10, 862, 284, 974)  # 274x112 compact panel crop for Stage-2 buffering
BOT_LEFT_STAT_ICON_ANCHORS: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] = (
    (171, 865, 186, 920),  # Left icon column: AD sword, Armor shield, AS icon (15x55)
    (218, 865, 234, 920),  # Right icon column: AP wand, MR ring, MS boot (16x55) -> combined 31x55
)
BOT_LEFT_ROIS: dict[str, tuple[int, int, int, int]] = {
    "portrait": (14, 868, 64, 918),       # 50x50 champion portrait
    "level": (46, 906, 69, 923),          # 23x17 level badge (supports Lv 1..20)
    "hp_bar": (71, 870, 164, 886),        # 93x16 green HP bar + 'cur / max'
    "resource_bar": (71, 890, 164, 906),  # 93x16 blue Mana / yellow Energy bar + 'cur / max'
    "xp_bar": (71, 909, 164, 917),        # 93x8 purple XP bar
    "ad": (188, 867, 218, 880),           # icon-free pure black bg
    "ap": (236, 867, 272, 880),
    "armor": (188, 886, 218, 898),
    "mr": (236, 886, 272, 898),
    "attack_speed": (188, 905, 218, 918),
    "move_speed": (236, 905, 272, 918),
}

# Exact 30x30 icon squares (artwork begins y=935; top overhang y=931..934 holds corner stacks/charges)
BOT_LEFT_SPELLS: dict[str, tuple[int, int, int, int]] = {
    "passive": (14, 934, 44, 964),
    "q": (50, 934, 80, 964),
    "w": (86, 934, 116, 964),
    "e": (122, 934, 152, 964),
    "r": (158, 934, 188, 964),
    "summ1": (204, 934, 234, 964),
    "summ2": (238, 934, 268, 964),
}
# Non-overlapping vertical bands for stacks/charges, center CD, and rank digits:
BOT_LEFT_SPELL_STACK_OVERHANG_Y = (931, 935)
BOT_LEFT_SPELL_STACKS: dict[str, tuple[int, int, int, int]] = {
    k: (x0, 931, x1 + 2, 942) for k, (x0, _, x1, _) in BOT_LEFT_SPELLS.items()
}
BOT_LEFT_SPELL_CD_TEXT: dict[str, tuple[int, int, int, int]] = {
    k: (x0, 940, x1, 955) for k, (x0, _, x1, _) in BOT_LEFT_SPELLS.items()
}
BOT_LEFT_SPELL_RANKS: dict[str, tuple[int, int, int, int]] = {
    "q": (58, 956, 72, 968),
    "w": (94, 956, 108, 968),
    "e": (130, 956, 144, 968),
    "r": (166, 956, 180, 968),
}

# ---------------------------------------------------------------------------
# Zone 3: Bottom-Center 10 Players (Standard Scoreboard & Teamfight Strip)
# ---------------------------------------------------------------------------
BOT_CENTER_CROP = (455, 785, 1465, 1080)  # 1010 x 295 (used in 60fps ffmpeg pipe!)

STD_ROW_Y0 = 820
STD_ROW_PITCH = 52


@dataclass(frozen=True)
class StdPlayerBoxes:
    side: str
    slot: int
    vision: tuple[int, int, int, int]
    quest_slot: tuple[int, int, int, int]
    summ1: tuple[int, int, int, int]
    summ2: tuple[int, int, int, int]
    portrait: tuple[int, int, int, int]
    level: tuple[int, int, int, int]
    ult_circle: tuple[int, int, int, int]
    xp_bar: tuple[int, int, int, int]
    hp_bar: tuple[int, int, int, int]
    mana_bar: tuple[int, int, int, int]
    cs: tuple[int, int, int, int]
    kda: tuple[int, int, int, int]


def get_std_player_boxes(side: str, slot: int) -> StdPlayerBoxes:
    y = STD_ROW_Y0 + slot * STD_ROW_PITCH
    if side == "blue":
        return StdPlayerBoxes(
            side="blue",
            slot=slot,
            vision=(460, y + 1, 498, y + 22),
            quest_slot=(648, y + 22, 676, y + 48),
            summ1=(679, y + 2, 704, y + 25),
            summ2=(679, y + 26, 704, y + 49),
            portrait=(709, y + 3, 754, y + 48),
            level=(738, y + 30, 761, y + 49),
            ult_circle=(761, y + 4, 790, y + 33),
            xp_bar=(765, y + 32, 834, y + 36),
            hp_bar=(765, y + 37, 834, y + 43),
            mana_bar=(765, y + 44, 834, y + 49),
            cs=(870, y + 5, 920, y + 25),
            kda=(862, y + 28, 922, y + 49),
        )
    return StdPlayerBoxes(
        side="red",
        slot=slot,
        vision=(1418, y + 1, 1456, y + 22),
        quest_slot=(1242, y + 22, 1270, y + 48),
        summ1=(1214, y + 2, 1239, y + 25),
        summ2=(1214, y + 26, 1239, y + 49),
        portrait=(1164, y + 3, 1209, y + 48),
        level=(1157, y + 30, 1180, y + 49),
        ult_circle=(1128, y + 4, 1157, y + 33),
        xp_bar=(1084, y + 32, 1153, y + 36),
        hp_bar=(1084, y + 37, 1153, y + 43),
        mana_bar=(1084, y + 44, 1153, y + 49),
        cs=(996, y + 5, 1046, y + 25),
        kda=(996, y + 28, 1056, y + 49),
    )


def get_std_lane_gold_diff_box(slot: int) -> tuple[int, int, int, int]:
    y = STD_ROW_Y0 + slot * STD_ROW_PITCH
    return (924, y + 10, 994, y + 42)


# Teamfight horizontal 10-card strip
TF_BLUE_X_CENTERS = [526, 620, 714, 808, 902]
TF_RED_X_CENTERS = [1014, 1108, 1202, 1296, 1390]


@dataclass(frozen=True)
class TfPlayerBoxes:
    side: str
    slot: int
    ult_circle: tuple[int, int, int, int]
    summ1: tuple[int, int, int, int]
    summ2: tuple[int, int, int, int]
    portrait: tuple[int, int, int, int]
    level: tuple[int, int, int, int]
    xp_bar: tuple[int, int, int, int]
    hp_bar: tuple[int, int, int, int]
    mana_bar: tuple[int, int, int, int]


def get_tf_player_boxes(side: str, slot: int) -> TfPlayerBoxes:
    cx = TF_BLUE_X_CENTERS[slot] if side == "blue" else TF_RED_X_CENTERS[slot]
    return TfPlayerBoxes(
        side=side,
        slot=slot,
        ult_circle=(cx - 21, 914, cx + 21, 956),
        summ1=(cx - 28, 956, cx - 1, 982),
        summ2=(cx + 1, 956, cx + 28, 982),
        portrait=(cx - 28, 986, cx + 28, 1034),
        level=(cx - 28, 1036, cx - 4, 1056),
        xp_bar=(cx - 3, 1037, cx + 28, 1040),
        hp_bar=(cx - 3, 1042, cx + 28, 1048),
        mana_bar=(cx - 3, 1050, cx + 28, 1056),
    )


# ---------------------------------------------------------------------------
# Zone 4: Bottom-Right Minimap Geometry (normalized [0, 1] x [0, 1])
# ---------------------------------------------------------------------------
MINIMAP_STD_RECT = (1644, 804, 1914, 1074)  # inner playable map area (270 x 270)
MINIMAP_ENLARGED_RECT = (1395, 558, 1906, 1069)  # enlarged caster minimap (511 x 511)

# 22 Summoner's Rift turrets (normalized x, y within playable minimap rect; y=0 top, y=1 bottom)
# Verified directly against Worlds 2026 minimap grid (z4_minimap_std.png: 1644..1914, 804..1074).
TOWER_COORDS: dict[str, tuple[str, str, int, float, float]] = {
    # id: (side, lane, tier, nx, ny)  tier: 1=outer, 2=inner, 3=inhib, 4=nexus
    "blue_top_t1": ("blue", "top", 1, 0.052, 0.285),
    "blue_top_t2": ("blue", "top", 2, 0.085, 0.548),
    "blue_top_t3": ("blue", "top", 3, 0.063, 0.715),
    "blue_mid_t1": ("blue", "mid", 1, 0.389, 0.567),
    "blue_mid_t2": ("blue", "mid", 2, 0.333, 0.674),
    "blue_mid_t3": ("blue", "mid", 3, 0.237, 0.752),
    "blue_bot_t1": ("blue", "bot", 1, 0.719, 0.937),
    "blue_bot_t2": ("blue", "bot", 2, 0.467, 0.915),
    "blue_bot_t3": ("blue", "bot", 3, 0.281, 0.926),
    "blue_nexus_top": ("blue", "nexus", 4, 0.104, 0.859),
    "blue_nexus_bot": ("blue", "nexus", 4, 0.133, 0.885),
    "red_top_t1": ("red", "top", 1, 0.281, 0.044),
    "red_top_t2": ("red", "top", 2, 0.537, 0.067),
    "red_top_t3": ("red", "top", 3, 0.719, 0.056),
    "red_mid_t1": ("red", "mid", 1, 0.607, 0.415),
    "red_mid_t2": ("red", "mid", 2, 0.663, 0.304),
    "red_mid_t3": ("red", "mid", 3, 0.759, 0.226),
    "red_bot_t1": ("red", "bot", 1, 0.952, 0.704),
    "red_bot_t2": ("red", "bot", 2, 0.915, 0.437),
    "red_bot_t3": ("red", "bot", 3, 0.937, 0.267),
    "red_nexus_top": ("red", "nexus", 4, 0.867, 0.104),
    "red_nexus_bot": ("red", "nexus", 4, 0.896, 0.133),
}

# 12 Jungle camps + 2 scuttles + 2 epic pits (normalized x, y within playable minimap rect)
JUNGLE_CAMP_COORDS: dict[str, tuple[float, float]] = {
    "blue_gromp": (0.141, 0.433),
    "blue_blue": (0.256, 0.467),
    "blue_wolves": (0.256, 0.563),
    "blue_raptors": (0.470, 0.641),
    "blue_red": (0.526, 0.730),
    "blue_krugs": (0.567, 0.819),
    "red_krugs": (0.433, 0.181),
    "red_red": (0.474, 0.270),
    "red_raptors": (0.530, 0.359),
    "red_wolves": (0.744, 0.437),
    "red_blue": (0.744, 0.533),
    "red_gromp": (0.859, 0.567),
    "top_scuttle": (0.296, 0.359),
    "bot_scuttle": (0.704, 0.641),
    "baron_pit": (0.333, 0.296),
    "dragon_pit": (0.667, 0.704),
}

# Normalized lane corridors (polyline waypoints from blue nexus -> red nexus) for minion segmentation
LANE_POLYLINES: dict[str, list[tuple[float, float]]] = {
    "top": [(0.06, 0.78), (0.06, 0.14), (0.14, 0.06), (0.78, 0.06)],
    "mid": [(0.19, 0.81), (0.50, 0.50), (0.81, 0.19)],
    "bot": [(0.22, 0.94), (0.86, 0.94), (0.94, 0.86), (0.94, 0.22)],
}


# ---------------------------------------------------------------------------
# HUD Mode Classifier & Dynamic Minimap Rect Detector
# ---------------------------------------------------------------------------

def classify_hud_mode(frame: np.ndarray) -> str:
    """Classify full 1920x1080 frame into standard / teamfight / replay / unknown (<0.1ms)."""
    # 1. Check top-center scoreboard dark bar presence (absent in replays / cutscenes!).
    tc = frame[12:66, 540:1380]
    tc_gray = cv2.cvtColor(tc, cv2.COLOR_BGR2GRAY)
    if float((tc_gray < 42).mean()) < 0.50:
        # Confirm REPLAY badge or cutscene
        tl = frame[10:64, 0:260]
        if float((cv2.cvtColor(tl, cv2.COLOR_BGR2GRAY) > 190).mean()) > 0.06:
            return HUD_MODE_REPLAY
        return HUD_MODE_UNKNOWN

    return classify_bottom_mode(frame[785:1080, 455:1465])


def classify_bottom_mode(bot_crop: np.ndarray) -> str:
    """Classify cropped bottom-center HUD (1010x295 starting at x=455, y=785) into standard vs teamfight."""
    # Standard scoreboard has a solid dark panel covering the upper half of bot_crop (y_abs=820..920 -> rel 35..135)
    # including BOTH the center gold-diff column (rel x=472..536) AND the blue/red item columns (rel x=40..215).
    # In Teamfight mode, y_abs=820..910 is open Summoner's Rift gameplay terrain!
    upper_center = bot_crop[40:120, 474:534]
    dark_center = float((cv2.cvtColor(upper_center, cv2.COLOR_BGR2GRAY) < 48).mean())
    # Also check dark background strip along upper-left item rows (rel y=36..110, x=45..210)
    upper_items = bot_crop[36:110, 45:210]
    dark_items = float((cv2.cvtColor(upper_items, cv2.COLOR_BGR2GRAY) < 55).mean())

    if dark_center > 0.45 and dark_items > 0.45:
        return HUD_MODE_STANDARD
    if dark_center > 0.58:
        return HUD_MODE_STANDARD

    # Teamfight strip has 10 horizontal card frames along rel y=248..275 (abs 1033..1060)
    # and open terrain above rel y=120!
    tf_strip = bot_crop[248:275, 40:970]
    if float((cv2.cvtColor(tf_strip, cv2.COLOR_BGR2GRAY) < 42).mean()) > 0.45:
        return HUD_MODE_TEAMFIGHT

    return HUD_MODE_UNKNOWN


def detect_minimap_rect(frame: np.ndarray) -> tuple[str, tuple[int, int, int, int]]:
    """Detect whether bottom-right minimap is standard (270x270) or caster-enlarged (511x511)."""
    # In enlarged mode, the top border of the enlarged minimap sits right around y=550..565, x=1390..1915,
    # and the right facecam (x=1465..1625, y=820..1050) is replaced by minimap terrain!
    # Check if the sharp bright red top-right border exists around y=554..562, x=1750..1910!
    enl_top = frame[552:564, 1740:1912]
    hsv_top = cv2.cvtColor(enl_top, cv2.COLOR_BGR2HSV)
    red_top = (((hsv_top[:, :, 0] <= 10) | (hsv_top[:, :, 0] >= 170)) & (hsv_top[:, :, 1] > 140) & (hsv_top[:, :, 2] > 110)).mean()
    if float(red_top) > 0.18:
        return "enlarged", MINIMAP_ENLARGED_RECT

    # Check standard minimap top red border around y=794..804, x=1790..1916
    std_top = frame[794:805, 1790:1916]
    hsv_std = cv2.cvtColor(std_top, cv2.COLOR_BGR2HSV)
    red_std = (((hsv_std[:, :, 0] <= 10) | (hsv_std[:, :, 0] >= 170)) & (hsv_std[:, :, 1] > 140) & (hsv_std[:, :, 2] > 110)).mean()
    if float(red_std) > 0.15:
        return "standard", MINIMAP_STD_RECT

    # Fallback: check if replay minimap is present (replay minimap has black frame at standard rect)
    mm_check = frame[804:1074, 1644:1914]
    if float(mm_check.std()) > 25.0:
        return "standard", MINIMAP_STD_RECT
    return "hidden", MINIMAP_STD_RECT
