#!/usr/bin/env python3
"""Download a small batch of high-skill SC2 replays from Spawning Tool.

Source: https://lotv.spawningtool.com/replays/?pro_only=on  (requires no auth).

Politeness:
  - Single-threaded.
  - >=1.0s sleep between every HTTP request.
  - Custom User-Agent identifying purpose + contact email.
  - Caps at TARGET_COUNT downloads, then stops.

Output: /home/pyesley/sc2-mpc/replays_pro/<replay_id>.SC2Replay
        plus index.json with metadata for each downloaded replay.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT_DIR = Path("/home/pyesley/sc2-mpc/replays_pro")
INDEX_PATH = OUT_DIR / "index.json"
BASE = "https://lotv.spawningtool.com"
LIST_URL = BASE + "/replays/?pro_only=on&p={page}"
USER_AGENT = (
    "sc2-mpc-research/0.1 "
    "(academic SC2 replay analysis; contact pyesley@gmail.com)"
)
SLEEP_SECONDS = 1.1
TARGET_COUNT = 60000      # number of replays to download
MAX_PAGES = 3000          # safety cap (25 replays/page -> 75000 max scanned)
REQUEST_TIMEOUT = 30


def http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        return resp.read()


# Match a full table row containing the replay title, the players' tag
# spans (race + handle), and the /<id>/download/ link in that row.
ROW_RE = re.compile(
    r'<tr>\s*<td><a href="/(?P<rid>\d+)/">(?P<title>[^<]+)</a></td>'
    r'\s*<td>(?P<players>.*?)</td>'
    r'\s*<td>(?P<date>[^<]+)</a></td>'
    r'\s*<td>(?P<length>[^<]+)</td>'
    r'\s*<td><a href="/\d+/download/"',
    re.DOTALL,
)
PLAYER_RE = re.compile(
    r'<a class="tag color-(?P<race>Terran|Zerg|Protoss|Random)"[^>]*>'
    r'(?P<name>[^<]+)</a>'
)


def parse_listing(html: str) -> list[dict]:
    rows: list[dict] = []
    for m in ROW_RE.finditer(html):
        players = [
            {"race": pm.group("race"), "name": pm.group("name")}
            for pm in PLAYER_RE.finditer(m.group("players"))
        ]
        rows.append(
            {
                "id": m.group("rid"),
                "title": m.group("title").strip(),
                "players": players,
                "date": m.group("date").strip(),
                "length": m.group("length").strip(),
            }
        )
    return rows


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index: list[dict] = []
    if INDEX_PATH.exists():
        try:
            index = json.loads(INDEX_PATH.read_text())
        except Exception:
            index = []
    have_ids = {entry["id"] for entry in index}

    downloaded = sum(
        1 for f in OUT_DIR.glob("*.SC2Replay") if f.stat().st_size > 0
    )
    print(f"[start] already have {downloaded} replay file(s); target={TARGET_COUNT}")

    page = 1
    while downloaded < TARGET_COUNT and page <= MAX_PAGES:
        list_url = LIST_URL.format(page=page)
        print(f"[list] page {page}: {list_url}")
        try:
            html = http_get(list_url).decode("utf-8", errors="replace")
        except urllib.error.URLError as e:
            print(f"  ! list fetch failed: {e}; aborting")
            return 1
        time.sleep(SLEEP_SECONDS)

        rows = parse_listing(html)
        if not rows:
            print("  ! no rows parsed; stopping")
            break
        print(f"  parsed {len(rows)} rows")

        for row in rows:
            if downloaded >= TARGET_COUNT:
                break
            rid = row["id"]
            out_path = OUT_DIR / f"{rid}.SC2Replay"
            if out_path.exists() and out_path.stat().st_size > 0:
                continue
            url = f"{BASE}/{rid}/download/"
            try:
                blob = http_get(url)
            except urllib.error.URLError as e:
                print(f"  ! {rid}: download failed: {e}")
                time.sleep(SLEEP_SECONDS)
                continue
            if not blob.startswith(b"MPQ\x1b"):
                print(f"  ! {rid}: bad MPQ magic ({blob[:8]!r}); skipping")
                time.sleep(SLEEP_SECONDS)
                continue
            out_path.write_bytes(blob)
            downloaded += 1
            if rid not in have_ids:
                index.append(row)
                have_ids.add(rid)
            races = "v".join(p["race"][0] for p in row["players"])
            names = " vs ".join(p["name"] for p in row["players"])
            print(
                f"  + {rid}  {len(blob):>7}B  {races:>3}  {names}"
                f"   ({downloaded}/{TARGET_COUNT})"
            )
            time.sleep(SLEEP_SECONDS)

        # persist index after each page
        INDEX_PATH.write_text(json.dumps(index, indent=2))
        page += 1

    print(f"[done] {downloaded} replays in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
