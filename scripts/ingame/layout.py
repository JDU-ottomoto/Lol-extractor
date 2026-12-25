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
BOT_CENTER_BLUE_GEAR = (464, 820, 708, 1080)  # 244 x 260 compact Stage-2 gear/summ strip
BOT_CENTER_RED_GEAR = (1212, 820, 1456, 1080)  # 244 x 260 compact Stage-2 gear/summ strip

STD_ROW_Y0 = 820
STD_ROW_PITCH = 52


@dataclass(frozen=True)
class StdPlayerBoxes:
    side: str
    slot: int
    vision: tuple[int, int, int, int]
    trinket: tuple[int, int, int, int]
    items: tuple[tuple[int, int, int, int], ...]  # 6 slots ordered inner -> outer
    rune_keystone: tuple[int, int, int, int]
    rune_secondary: tuple[int, int, int, int]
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
            trinket=(468, y + 15, 492, y + 39),
            items=(
                (624, y + 15, 648, y + 39),
                (598, y + 15, 622, y + 39),
                (572, y + 15, 596, y + 39),
                (546, y + 15, 570, y + 39),
                (520, y + 15, 544, y + 39),
                (494, y + 15, 518, y + 39),
            ),
            rune_keystone=(653, y + 8, 673, y + 28),
            rune_secondary=(654, y + 27, 672, y + 45),
            quest_slot=(651, y + 24, 675, y + 48),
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
        trinket=(1428, y + 15, 1452, y + 39),
        items=(
            (1272, y + 15, 1296, y + 39),
            (1298, y + 15, 1322, y + 39),
            (1324, y + 15, 1348, y + 39),
            (1350, y + 15, 1374, y + 39),
            (1376, y + 15, 1400, y + 39),
            (1402, y + 15, 1426, y + 39),
        ),
        rune_keystone=(1247, y + 8, 1267, y + 28),
        rune_secondary=(1248, y + 27, 1266, y + 45),
        quest_slot=(1245, y + 24, 1269, y + 48),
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
    # T1/T2/T3 centers aligned identically to shield border (rim=r2, trench=r3, pure digit=r4..r9, c3..c9 in 13x13 crop).
    "blue_top_t1": ("blue", "top", 1, 0.0481, 0.2815),
    "blue_top_t2": ("blue", "top", 2, 0.0852, 0.5444),
    "blue_top_t3": ("blue", "top", 3, 0.0593, 0.7148),
    "blue_mid_t1": ("blue", "mid", 1, 0.3889, 0.5667),
    "blue_mid_t2": ("blue", "mid", 2, 0.3333, 0.6778),
    "blue_mid_t3": ("blue", "mid", 3, 0.2333, 0.7556),
    "blue_bot_t1": ("blue", "bot", 1, 0.7148, 0.9407),
    "blue_bot_t2": ("blue", "bot", 2, 0.4630, 0.9111),
    "blue_bot_t3": ("blue", "bot", 3, 0.2778, 0.9259),
    "blue_nexus_top": ("blue", "nexus", 4, 0.104, 0.859),
    "blue_nexus_bot": ("blue", "nexus", 4, 0.133, 0.885),
    "red_top_t1": ("red", "top", 1, 0.2815, 0.0333),
    "red_top_t2": ("red", "top", 2, 0.5333, 0.0667),
    "red_top_t3": ("red", "top", 3, 0.7148, 0.0519),
    "red_mid_t1": ("red", "mid", 1, 0.6074, 0.4111),
    "red_mid_t2": ("red", "mid", 2, 0.6630, 0.3000),
    "red_mid_t3": ("red", "mid", 3, 0.7593, 0.2222),
    "red_bot_t1": ("red", "bot", 1, 0.9519, 0.6926),
    "red_bot_t2": ("red", "bot", 2, 0.9148, 0.4296),
    "red_bot_t3": ("red", "bot", 3, 0.9333, 0.2667),
    "red_nexus_top": ("red", "nexus", 4, 0.867, 0.104),
    "red_nexus_bot": ("red", "nexus", 4, 0.896, 0.133),
}

# 6 Summoner's Rift inhibitors (normalized x, y within playable minimap rect; y=0 top, y=1 bottom)
# Verified directly against Worlds 2026 minimap grid (t=650s alive vs t=2835s destroyed).
INHIBITOR_COORDS: dict[str, tuple[str, str, float, float]] = {
    # id: (side, lane, nx, ny)
    "blue_top_inhib": ("blue", "top", 0.063, 0.763),
    "blue_mid_inhib": ("blue", "mid", 0.207, 0.781),
    "blue_bot_inhib": ("blue", "bot", 0.226, 0.919),
    "red_top_inhib": ("red", "top", 0.770, 0.063),
    "red_mid_inhib": ("red", "mid", 0.793, 0.200),
    "red_bot_inhib": ("red", "bot", 0.937, 0.219),
}

# Team fountains (normalized x, y within playable minimap rect)
FOUNTAIN_COORDS: dict[str, tuple[float, float]] = {
    "blue": (0.030, 0.970),
    "red": (0.970, 0.030),
}

# Fixed Hextech Rift portal pad coordinates (excluded from ward detection to prevent static false positives)
HEXGATE_COORDS: tuple[tuple[float, float], ...] = (
    (0.315, 0.511),
    (0.685, 0.489),
    (0.130, 0.870),
    (0.870, 0.130),
    (0.265, 0.720),
    (0.735, 0.280),
    (0.480, 0.690),
    (0.520, 0.310),
)

# Per-side lane turret prerequisite order (outermost -> innermost -> nexus)
LANE_PREREQ_ORDER: dict[str, dict[str, list[str]]] = {
    "blue": {
        "top": ["blue_top_t1", "blue_top_t2", "blue_top_t3"],
        "mid": ["blue_mid_t1", "blue_mid_t2", "blue_mid_t3"],
        "bot": ["blue_bot_t1", "blue_bot_t2", "blue_bot_t3"],
        "nexus": ["blue_nexus_top", "blue_nexus_bot"],
    },
    "red": {
        "top": ["red_top_t1", "red_top_t2", "red_top_t3"],
        "mid": ["red_mid_t1", "red_mid_t2", "red_mid_t3"],
        "bot": ["red_bot_t1", "red_bot_t2", "red_bot_t3"],
        "nexus": ["red_nexus_top", "red_nexus_bot"],
    },
}

# Global & semi-global mobility champion whitelist (max SR-unit jump distance on ult/ability)
GLOBAL_MOBILITY_CHAMPS: dict[str, float] = {
    # True globals
    "TwistedFate": 15000.0,
    "Shen": 15000.0,
    "Pantheon": 15000.0,
    "Galio": 15000.0,
    "Nocturne": 15000.0,
    "Ryze": 15000.0,
    "Taliyah": 15000.0,
    "Briar": 15000.0,
    "Sion": 15000.0,
    "TahmKench": 15000.0,
    "RekSai": 15000.0,
    "Akshan": 15000.0,
    "Yuumi": 15000.0,
    "Kled": 15000.0,
    "Quinn": 15000.0,
    "Nunu": 15000.0,
    # Semi-globals / long-range dashes / swaps / teleports
    "Kaisa": 4500.0,
    "AurelionSol": 4500.0,
    "Vex": 4500.0,
    "Leblanc": 3500.0,
    "Zed": 3500.0,
    "Ekko": 4500.0,
    "Lissandra": 3500.0,
    "Hecarim": 4500.0,
    "Kayn": 3800.0,
    "Viego": 3500.0,
    "Ambessa": 3500.0,
    "Aurora": 3500.0,
    "Locke": 3800.0,
    "Corki": 3200.0,
    "Ziggs": 3500.0,
    "Kassadin": 3500.0,
    "Zoe": 3200.0,
    "Yone": 3500.0,
    "LeeSin": 3200.0,
    "JarvanIV": 3200.0,
    "Bard": 4000.0,
    "Zac": 3800.0,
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


def _project_polyline_norm(nx: float, ny: float, pts: list[tuple[float, float]]) -> float:
    import math as _math
    seg_lens = [_math.hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:])]
    total = sum(seg_lens) + 1e-6
    best_d, best_p, cum = 1e9, 0.0, 0.0
    for (x0, y0), (x1, y1), sl in zip(pts[:-1], pts[1:], seg_lens):
        dx, dy = x1 - x0, y1 - y0
        t = max(0.0, min(1.0, ((nx - x0) * dx + (ny - y0) * dy) / (sl * sl + 1e-9)))
        d = _math.hypot(nx - (x0 + t * dx), ny - (y0 + t * dy))
        if d < best_d:
            best_d = d
            best_p = (cum + t * sl) / total
        cum += sl
    return round(best_p, 4)


# Normalized [0..1] progress along each lane polyline for T1/T2/T3 towers and inhibitors (for wave column UI)
TOWER_LANE_PROGRESS: dict[str, list[dict[str, Any]]] = {
    lane: sorted(
        [
            {"id": tid, "side": side, "kind": f"t{tier}", "p": _project_polyline_norm(nx, ny, LANE_POLYLINES[lane])}
            for tid, (side, tlane, tier, nx, ny) in TOWER_COORDS.items()
            if tlane == lane and tier in (1, 2, 3)
        ]
        + [
            {"id": iid, "side": side, "kind": "inhib", "p": _project_polyline_norm(nx, ny, LANE_POLYLINES[lane])}
            for iid, (side, ilane, nx, ny) in INHIBITOR_COORDS.items()
            if ilane == lane
        ],
        key=lambda d: d["p"],
    )
    for lane in ("top", "mid", "bot")
}


# ---------------------------------------------------------------------------
# HUD Mode Classifier & Dynamic Minimap Rect Detector
# ---------------------------------------------------------------------------

from pathlib import Path

_CENTER_LOGO_GRAY_CACHE: np.ndarray | None = None
_CENTER_LOGO_LOADED = False


def _get_center_logo_gray() -> np.ndarray | None:
    global _CENTER_LOGO_GRAY_CACHE, _CENTER_LOGO_LOADED
    if not _CENTER_LOGO_LOADED:
        _CENTER_LOGO_LOADED = True
        anc_p = Path(__file__).resolve().parent.parent / "profiles" / "worlds_2026_ingame" / "top_gold_anchors.npz"
        if anc_p.exists():
            try:
                with np.load(str(anc_p)) as data:
                    if "center_logo" in data.files:
                        tpl = data["center_logo"]
                        _CENTER_LOGO_GRAY_CACHE = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY) if tpl.ndim == 3 else tpl.copy()
            except Exception:
                _CENTER_LOGO_GRAY_CACHE = None
    return _CENTER_LOGO_GRAY_CACHE


def count_std_hp_tracks(bot_crop: np.ndarray) -> int:
    """Count how many of the 10 standard scoreboard HP bar tracks are structurally present."""
    bx0, by0 = BOT_CENTER_CROP[0], BOT_CENTER_CROP[1]
    hits = 0
    for side in ("blue", "red"):
        for slot in range(5):
            x0, y0, x1, y1 = get_std_player_boxes(side, slot).hp_bar
            crop = bot_crop[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]
            if crop.size == 0:
                continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            if float(((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 25)).mean()) >= 0.45:
                hits += 1
    return hits


def count_std_xp_tracks(bot_crop: np.ndarray) -> int:
    """Count how many of the 10 standard scoreboard XP bar tracks are structurally present."""
    bx0, by0 = BOT_CENTER_CROP[0], BOT_CENTER_CROP[1]
    hits = 0
    for side in ("blue", "red"):
        for slot in range(5):
            x0, y0, x1, y1 = get_std_player_boxes(side, slot).xp_bar
            crop = bot_crop[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]
            if crop.size == 0:
                continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            if float(((hsv[:, :, 0] >= 120) & (hsv[:, :, 0] <= 172) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 22)).mean()) >= 0.45:
                hits += 1
    return hits


def count_tf_hp_tracks(bot_crop: np.ndarray) -> int:
    """Count how many of the 10 teamfight strip HP bar tracks are structurally present."""
    bx0, by0 = BOT_CENTER_CROP[0], BOT_CENTER_CROP[1]
    hits = 0
    for side in ("blue", "red"):
        for slot in range(5):
            x0, y0, x1, y1 = get_tf_player_boxes(side, slot).hp_bar
            crop = bot_crop[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]
            if crop.size == 0:
                continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            if float(((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 25)).mean()) >= 0.45:
                hits += 1
    return hits


def count_tf_xp_tracks(bot_crop: np.ndarray) -> int:
    """Count how many of the 10 teamfight strip XP bar tracks are structurally present."""
    bx0, by0 = BOT_CENTER_CROP[0], BOT_CENTER_CROP[1]
    hits = 0
    for side in ("blue", "red"):
        for slot in range(5):
            x0, y0, x1, y1 = get_tf_player_boxes(side, slot).xp_bar
            crop = bot_crop[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]
            if crop.size == 0:
                continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            if float(((hsv[:, :, 0] >= 120) & (hsv[:, :, 0] <= 172) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 22)).mean()) >= 0.35:
                hits += 1
    return hits


def is_z3_std_visible(bot_crop: np.ndarray) -> bool:
    """Verify the 10-player standard scoreboard is actually visible (rejects TF strips, replays, damage graph, EOG cams)."""
    if bot_crop.size == 0 or bot_crop.shape[0] < 290 or bot_crop.shape[1] < 1000:
        return False
    # Verified on Worlds 2026 G1-G4: real STD has std_xp=10/10 & std_hp=10/10;
    # ALL non-STD overlays (TF over dark river, replays, banners, AWS dmg graph, EOG cams) have std_xp <= 1!
    return count_std_xp_tracks(bot_crop) >= 4 and count_std_hp_tracks(bot_crop) >= 3


def classify_hud_mode(frame: np.ndarray) -> str:
    """Classify full 1920x1080 frame into standard / teamfight / replay / unknown (<0.3ms)."""
    # 1. Check top-center scoreboard dark bar presence (absent in replays / cutscenes!).
    tc = frame[12:66, 540:1380]
    tc_gray = cv2.cvtColor(tc, cv2.COLOR_BGR2GRAY)
    tl_bright = float((cv2.cvtColor(frame[10:64, 0:260], cv2.COLOR_BGR2GRAY) > 190).mean())
    if float((tc_gray < 42).mean()) < 0.50:
        if tl_bright > 0.06:
            return HUD_MODE_REPLAY
        return HUD_MODE_UNKNOWN

    # 2. Catch replays rendered over dark shadows where tc_dark >= 0.50 but center logo is absent!
    logo_g = _get_center_logo_gray()
    if logo_g is not None:
        lx0, ly0, lx1, ly1 = TOP_GOLD_ANCHOR_ROIS["center_logo"]
        lg = cv2.cvtColor(frame[ly0:ly1, lx0:lx1], cv2.COLOR_BGR2GRAY)
        if lg.shape == logo_g.shape:
            ncc = float(cv2.matchTemplate(lg, logo_g, cv2.TM_CCOEFF_NORMED)[0, 0])
            if np.isfinite(ncc) and ncc < 0.50 and tl_bright > 0.12:
                return HUD_MODE_REPLAY

    return classify_bottom_mode(frame[785:1080, 455:1465])


def classify_bottom_mode(bot_crop: np.ndarray) -> str:
    """Classify cropped bottom-center HUD (1010x295 starting at x=455, y=785) into standard vs teamfight."""
    # Structural track checks first: separates STD (std_xp=10/10), dark-river TF (std_xp<=1, tf>=6), and overlays!
    if bot_crop.shape[0] >= 290 and bot_crop.shape[1] >= 1000:
        std_xp = count_std_xp_tracks(bot_crop)
        std_hp = count_std_hp_tracks(bot_crop)
        if std_xp >= 4 and std_hp >= 3:
            return HUD_MODE_STANDARD
        tf_hp = count_tf_hp_tracks(bot_crop)
        tf_xp = count_tf_xp_tracks(bot_crop)
        if tf_hp >= 4 or (tf_hp + tf_xp) >= 6:
            return HUD_MODE_TEAMFIGHT

    # Fallback keeps Top HUD / Gold / Baron / Kills / Towers / Focus / Minimap live during
    # bottom-center overlays (AWS Damage Graph, End-of-Game 5x cams); Zone 3 checks is_z3_std_visible().
    upper_center = bot_crop[40:120, 474:534]
    dark_center = float((cv2.cvtColor(upper_center, cv2.COLOR_BGR2GRAY) < 48).mean())
    upper_items = bot_crop[36:110, 45:210]
    dark_items = float((cv2.cvtColor(upper_items, cv2.COLOR_BGR2GRAY) < 55).mean())

    if dark_center > 0.45 and dark_items > 0.45:
        return HUD_MODE_STANDARD
    if dark_center > 0.58:
        return HUD_MODE_STANDARD

    tf_strip = bot_crop[248:275, 40:970]
    if float((cv2.cvtColor(tf_strip, cv2.COLOR_BGR2GRAY) < 42).mean()) > 0.45:
        return HUD_MODE_TEAMFIGHT

    return HUD_MODE_UNKNOWN


def detect_minimap_rect(frame: np.ndarray) -> tuple[str, tuple[int, int, int, int]]:
    """Detect whether bottom-right minimap is standard (270x270) or caster-enlarged (511x511)."""
    # In enlarged mode, require BOTH the top-right red border around y=552..564, x=1740..1912
    # AND the bottom-left blue border around x=1388..1540, y=940..1078 so stray red VFX cannot false-trigger!
    enl_top = frame[552:564, 1740:1912]
    hsv_top = cv2.cvtColor(enl_top, cv2.COLOR_BGR2HSV)
    red_top = float((((hsv_top[:, :, 0] <= 10) | (hsv_top[:, :, 0] >= 170)) & (hsv_top[:, :, 1] > 140) & (hsv_top[:, :, 2] > 110)).mean())
    if red_top > 0.18:
        enl_bl_v = frame[940:1070, 1388:1399]
        enl_bl_h = frame[1066:1078, 1392:1540]
        hsv_blv = cv2.cvtColor(enl_bl_v, cv2.COLOR_BGR2HSV)
        hsv_blh = cv2.cvtColor(enl_bl_h, cv2.COLOR_BGR2HSV)
        blue_v = float(((hsv_blv[:, :, 0] >= 88) & (hsv_blv[:, :, 0] <= 128) & (hsv_blv[:, :, 1] > 110) & (hsv_blv[:, :, 2] > 80)).mean())
        blue_h = float(((hsv_blh[:, :, 0] >= 88) & (hsv_blh[:, :, 0] <= 128) & (hsv_blh[:, :, 1] > 110) & (hsv_blh[:, :, 2] > 80)).mean())
        if max(blue_v, blue_h) > 0.16:
            return "enlarged", MINIMAP_ENLARGED_RECT

    # Check standard minimap top red border around y=794..805, x=1790..1916
    std_top = frame[794:805, 1790:1916]
    hsv_std = cv2.cvtColor(std_top, cv2.COLOR_BGR2HSV)
    red_std = float((((hsv_std[:, :, 0] <= 10) | (hsv_std[:, :, 0] >= 170)) & (hsv_std[:, :, 1] > 140) & (hsv_std[:, :, 2] > 110)).mean())
    if red_std > 0.15:
        return "standard", MINIMAP_STD_RECT

    # Fallback: check if standard minimap area has live map texture (not flat black / cutscene fade)
    mm_check = frame[804:1074, 1644:1914]
    if float(mm_check.std()) > 25.0:
        return "standard", MINIMAP_STD_RECT
    return "hidden", MINIMAP_STD_RECT
