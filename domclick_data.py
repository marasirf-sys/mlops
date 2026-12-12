"""Чтение локального снимка объявлений Домклик."""

import json
import math
import re
from pathlib import Path
from urllib.parse import urlsplit

OREL_SOURCE = "https://oryol.domclick.ru/pokupka/kvartiry/vtorichka"


def input_files(directory: str) -> list[Path]:
    root = Path(directory)
    return sorted([*root.glob("*.xls*"), *root.glob("domclick-*.json"), *root.glob("oryol*.csv")])


def read_snapshot(path: Path) -> list[dict]:
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    if snapshot["source"] != OREL_SOURCE:
        raise ValueError(f"Неизвестный источник данных в {path.name}.")

    rows = []
    for item in snapshot["listings"]:
        listing_id = item["id"]
        listing_url = urlsplit(item["url"])
        address = item["address"].strip()
        area = item["area"]
        if (
            not re.fullmatch(r"\d+", listing_id)
            or listing_url.scheme != "https"
            or listing_url.netloc not in ("oryol.domclick.ru", "domclick.ru")
            or listing_url.path != f"/card/sale__flat__{listing_id}"
            or not re.match(r"^Ор[её]л(?:,|$)", address, re.IGNORECASE)
            or not math.isfinite(area)
            or area <= 0
            or item["rooms"] < 0
            or not 1 <= item["floor"] <= item["total_floors"]
            or item["price"] <= 0
        ):
            raise ValueError(f"Некорректные поля объявления {listing_id} в {path.name}.")
        rows.append({
            "id": listing_id,
            "url": item["url"],
            "rooms": item["rooms"],
            "area": area,
            "floor": item["floor"],
            "total_floors": item["total_floors"],
            "price": item["price"],
            "address": address,
            "metro": "",
            "description": item["description"].strip(),
            "source_file": path.name,
        })
    return rows
