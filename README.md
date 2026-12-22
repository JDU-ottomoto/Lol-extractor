# LoL Esports In-Game & Draft Data Extractor

Offline-first computer vision pipeline to extract time-synchronized draft (pick/ban) and in-game HUD telemetry feeds from trimmed 1080p League of Legends esports VODs (calibrated for the Worlds 2026 broadcast layout).

## Project Structure

```
lol-ingame-extractor/
├── data/
│   └── ddragon/                  # Cached Riot Data Dragon assets (icons, spells, championFull.json)
├── outputs/                      # Default output folder for generated feeds, parquets & viewers
├── scripts/
│   ├── fetch_ddragon.py          # Downloads & caches Data Dragon assets for a patch
│   ├── analyze_draft.py          # Pick/Ban phase extractor (teams, patch, BO score, bans, rosters)
│   ├── calibrate_ingame_hud.py   # One-time HUD glyph & minimap terrain calibration
│   ├── analyze_ingame.py         # Single-pass 10 FPS GPU-accelerated in-game HUD extractor + HTML viewer
│   ├── test_ingame_golden.py     # Golden-frame regression benchmark
│   ├── ingame/                   # Modular zone extractors (top, bottom-left, bottom-center, minimap, OCR)
│   └── profiles/                 # Calibrated Worlds 2026 role templates, glyph banks & minimap median
├── requirements.txt
└── README.md
```

## Prerequisites

- Python 3.11+
- `ffmpeg` and `ffprobe` on `PATH` (hardware-accelerated AV1 decode via `d3d12va` auto-probed on Windows)
- Windows OCR (`Windows.Media.Ocr`, used during draft analysis and one-time HUD calibration)

Install Python dependencies:

```powershell
pip install -r requirements.txt
```

## Quick Start

### 1. Cache Data Dragon Assets (one-time per patch)

Patch `26.20` maps to Data Dragon `16.20.1` (already cached in `data/ddragon/16.20.1`):

```powershell
python scripts/fetch_ddragon.py 16.20.1
```

### 2. Extract Pick Phase (Draft)

Generates `.draft_feed.json`, `.draft_summary.png`, and interactive `.draft_viewer.html`:

```powershell
python -u scripts/analyze_draft.py "D:\LOL e-sports\worlds_2026_finals\trimmed\c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.mp4"
```

### 3. Extract In-Game HUD Telemetry (10 FPS, GPU-Accelerated)

Extracts all 4 HUD zones (top scoreboard & objective timers, bottom-left selected champion, bottom-center 10-champion bars/scoreboard, bottom-right minimap towers/plates/jungle/minions/champion positions & 45 pairwise distances) into zstd-compressed Parquet + JSON metadata + summary PNG + interactive HTML timeline viewer:

```powershell
# Single game (e.g., Game 1)
python -u scripts/analyze_ingame.py "D:\LOL e-sports\worlds_2026_finals\trimmed\c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.mp4" --game 1 --fps 10 --hwaccel auto --workers 4

# All games in a BO5 VOD
python -u scripts/analyze_ingame.py "D:\LOL e-sports\worlds_2026_finals\trimmed\c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.mp4" --game 0 --fps 10 --hwaccel auto --workers 4

# Fast HTML viewer rebuild from existing Parquet (no video re-decode)
python -u scripts/analyze_ingame.py "D:\LOL e-sports\worlds_2026_finals\trimmed\c5ZgeZ0QdDI_2026-11-14_worlds_2026_Finale_BO5_GEN-vs-BLG_1-3.mp4" --game 1 --rebuild-viewer
```

## Outputs

- `*.draft_feed.json` / `*.draft_summary.png` / `*.draft_viewer.html` — Pick/ban parallel feed and synchronized viewer
- `*.g{N}.hud_10fps.parquet` — Full 456-column time-series HUD telemetry (zstd-compressed)
- `*.g{N}.ingame_meta.json` — Game metadata, coverage stats, and debounced timeline events (Kills, Towers, Drakes, Voidgrubs, Baron)
- `*.g{N}.ingame_summary.png` — Visual QA summary sheet
- `*.g{N}.ingame_viewer.html` — Synchronized video + HUD telemetry + interactive event timeline viewer
