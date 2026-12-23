#!/usr/bin/env python3
"""Download and cache Riot Data Dragon champion data & art assets for offline draft analysis.

Usage:
    python scripts/fetch_ddragon.py              # defaults to 16.20.1 (Patch 26.20)
    python scripts/fetch_ddragon.py 16.20.1      # explicit DDragon version
    python scripts/fetch_ddragon.py 26.20        # accepts game patch notation (auto-maps 26.x -> 16.x.1)
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DDRAGON_ROOT = ROOT_DIR / "data" / "ddragon"


def resolve_version(raw: str | None) -> str:
    resp = requests.get("https://ddragon.leagueoflegends.com/api/versions.json", timeout=20)
    resp.raise_for_status()
    versions: list[str] = resp.json()
    if not raw:
        return "16.20.1" if "16.20.1" in versions else versions[0]
    raw = raw.strip()
    if raw in versions:
        return raw
    # Map Riot 2025+/2026+ patch format (e.g., 26.20 -> 16.20.1)
    parts = raw.split(".")
    if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) >= 25:
        dd_major = str(int(parts[0]) - 10)
        prefix = f"{dd_major}.{parts[1]}."
        for v in versions:
            if v.startswith(prefix):
                return v
    prefix = raw if raw.endswith(".") else raw + "."
    for v in versions:
        if v.startswith(prefix):
            return v
    raise SystemExit(f"Could not resolve Data Dragon version for '{raw}'. Latest: {versions[:5]}")


def download_file(session: requests.Session, url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 200:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = session.get(url, timeout=30)
    r.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return True


def main() -> None:
    raw_ver = sys.argv[1] if len(sys.argv) > 1 else "16.20.1"
    version = resolve_version(raw_ver)
    base_dir = DDRAGON_ROOT / version
    icons_dir = base_dir / "icons"
    loading_dir = base_dir / "loading"
    splash_dir = base_dir / "splash"
    summoners_dir = base_dir / "summoners"
    spells_dir = base_dir / "spells"
    passives_dir = base_dir / "passives"
    items_dir = base_dir / "items"
    runes_dir = base_dir / "runes"
    for d in (icons_dir, loading_dir, splash_dir, summoners_dir, spells_dir, passives_dir, items_dir, runes_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"Fetching Data Dragon {version} -> {base_dir}")
    champ_json_path = base_dir / "champion.json"
    if not champ_json_path.exists():
        url = f"https://ddragon.leagueoflegends.com/cdn/{version}/data/en_US/champion.json"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        champ_json_path.write_text(r.text, encoding="utf-8")

    champ_full_path = base_dir / "championFull.json"
    if not champ_full_path.exists():
        url = f"https://ddragon.leagueoflegends.com/cdn/{version}/data/en_US/championFull.json"
        r = requests.get(url, timeout=45)
        r.raise_for_status()
        champ_full_path.write_text(r.text, encoding="utf-8")

    summ_json_path = base_dir / "summoner.json"
    if not summ_json_path.exists():
        url = f"https://ddragon.leagueoflegends.com/cdn/{version}/data/en_US/summoner.json"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        summ_json_path.write_text(r.text, encoding="utf-8")

    item_json_path = base_dir / "item.json"
    if not item_json_path.exists():
        url = f"https://ddragon.leagueoflegends.com/cdn/{version}/data/en_US/item.json"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        item_json_path.write_text(r.text, encoding="utf-8")

    runes_json_path = base_dir / "runesReforged.json"
    if not runes_json_path.exists():
        url = f"https://ddragon.leagueoflegends.com/cdn/{version}/data/en_US/runesReforged.json"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        runes_json_path.write_text(r.text, encoding="utf-8")

    data = json.loads(champ_json_path.read_text(encoding="utf-8"))
    champs: dict[str, dict] = data["data"]
    full_champs: dict[str, dict] = json.loads(champ_full_path.read_text(encoding="utf-8"))["data"]
    summoners: dict[str, dict] = json.loads(summ_json_path.read_text(encoding="utf-8"))["data"]
    items_data: dict[str, dict] = json.loads(item_json_path.read_text(encoding="utf-8"))["data"]
    runes_data: list[dict] = json.loads(runes_json_path.read_text(encoding="utf-8"))
    print(f"Champions in {version}: {len(champs)} | Summoners: {len(summoners)} | Items: {len(items_data)} | Rune Trees: {len(runes_data)}")

    tasks: list[tuple[str, Path]] = []
    seen_spells: set[str] = set()
    seen_passives: set[str] = set()
    for cid in champs:
        tasks.append((
            f"https://ddragon.leagueoflegends.com/cdn/{version}/img/champion/{cid}.png",
            icons_dir / f"{cid}.png",
        ))
        tasks.append((
            f"https://ddragon.leagueoflegends.com/cdn/img/champion/loading/{cid}_0.jpg",
            loading_dir / f"{cid}_0.jpg",
        ))
        tasks.append((
            f"https://ddragon.leagueoflegends.com/cdn/img/champion/splash/{cid}_0.jpg",
            splash_dir / f"{cid}_0.jpg",
        ))
        fc = full_champs.get(cid) or {}
        for sp in fc.get("spells", []):
            fn = (sp.get("image") or {}).get("full")
            if fn and fn not in seen_spells:
                seen_spells.add(fn)
                tasks.append((
                    f"https://ddragon.leagueoflegends.com/cdn/{version}/img/spell/{fn}",
                    spells_dir / fn,
                ))
        p_fn = ((fc.get("passive") or {}).get("image") or {}).get("full")
        if p_fn and p_fn not in seen_passives:
            seen_passives.add(p_fn)
            tasks.append((
                f"https://ddragon.leagueoflegends.com/cdn/{version}/img/passive/{p_fn}",
                passives_dir / p_fn,
            ))

    for sid, sinfo in summoners.items():
        fn = (sinfo.get("image") or {}).get("full")
        if fn:
            tasks.append((
                f"https://ddragon.leagueoflegends.com/cdn/{version}/img/spell/{fn}",
                summoners_dir / f"{sid}.png",
            ))

    seen_items: set[str] = set()
    for iid, iinfo in items_data.items():
        fn = (iinfo.get("image") or {}).get("full")
        if fn and fn not in seen_items:
            seen_items.add(fn)
            tasks.append((
                f"https://ddragon.leagueoflegends.com/cdn/{version}/img/item/{fn}",
                items_dir / fn,
            ))

    seen_runes: set[str] = set()
    for tree in runes_data:
        t_icon = tree.get("icon")
        if t_icon and t_icon not in seen_runes:
            seen_runes.add(t_icon)
            tasks.append((
                f"https://ddragon.leagueoflegends.com/cdn/img/{t_icon}",
                runes_dir / t_icon,
            ))
        slots = tree.get("slots") or []
        if slots:
            for r_obj in (slots[0].get("runes") or []):
                r_icon = r_obj.get("icon")
                if r_icon and r_icon not in seen_runes:
                    seen_runes.add(r_icon)
                    tasks.append((
                        f"https://ddragon.leagueoflegends.com/cdn/img/{r_icon}",
                        runes_dir / r_icon,
                    ))

    session = requests.Session()
    downloaded = 0
    errors: list[tuple[str, str]] = []

    def worker(item: tuple[str, Path]) -> tuple[bool, str | None]:
        url, dest = item
        try:
            changed = download_file(session, url, dest)
            return changed, None
        except Exception as exc:
            return False, f"{url}: {exc}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for changed, err in pool.map(worker, tasks):
            if changed:
                downloaded += 1
            if err:
                errors.append(("err", err))

    print(f"Done. Downloaded {downloaded} new files ({len(tasks) - downloaded - len(errors)} already cached).")
    if errors:
        print(f"Warnings ({len(errors)}):")
        for _, e in errors[:10]:
            print(" ", e)


if __name__ == "__main__":
    main()
