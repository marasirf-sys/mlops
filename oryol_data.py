"""Читает CSV с объявлениями о продаже вторичных квартир в Орле."""

import csv
import hashlib
import json
import re
from pathlib import Path

REQUIRED_FIELDS = {"saJtk", "s6KKu", "s6KKu 2", "s6KKu 3", "sS4xs", "s5oAg", "s7NDB"}
PHONE = re.compile(r"(?<!\w)(?:\+7|8)[ \u00a0()-]*\d{3}(?:[ \u00a0()-]*\d){7}(?!\w)")
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[a-zа-я]{2,}", re.IGNORECASE)


def read_oryol_csv(path: Path) -> list[dict]:
    listings = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_FIELDS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: отсутствуют колонки {', '.join(sorted(missing))}.")
        for row in reader:
            if None in row or any(row[field] is None for field in REQUIRED_FIELDS):
                raise ValueError(f"{path.name}: неполная строка CSV у строки {reader.line_num}.")
            if row["saJtk"].strip():
                continue
            listing = parse_listing(row)
            if listing:
                listings.append({**listing, "source_file": path.name})
    if not listings:
        raise ValueError(f"{path.name}: нет подходящих объявлений о продаже вторичных квартир в Орле.")
    return listings


def parse_listing(row: dict[str, str]) -> dict | None:
    address = " ".join(row["sS4xs"].split())
    city = re.match(r"^(?:Россия,\s*)?Ор[её]л,\s*", address, re.IGNORECASE)
    if not city:
        return None

    kind = row["s6KKu"].strip().casefold()
    rooms = re.fullmatch(r"(\d+)-комн\. квартира", kind)
    area = re.fullmatch(r"(\d+(?:[,.]\d+)?)\s*м²", row["s6KKu 2"].strip())
    floors = re.fullmatch(r"(\d+)\s*/\s*(\d+)\s*эт\.?", row["s6KKu 3"].strip())
    price = re.fullmatch(r"([0-9][0-9\s]*)\s*₽", row["s5oAg"].strip())
    if (not rooms and kind != "студия") or not (area and floors and price):
        return None

    floor, total_floors = map(int, floors.groups())
    area_value = float(area[1].replace(",", "."))
    price_value = int("".join(price[1].split()))
    if not 1 <= floor <= total_floors or area_value <= 0 or price_value <= 0:
        return None

    address = "Орёл, " + address[city.end():]
    description = row["s7NDB"].replace("\r\n", "\n").replace("\r", "\n").strip()
    description = EMAIL.sub("[контакт скрыт]", PHONE.sub("[контакт скрыт]", description))
    values = {
        "rooms": int(rooms[1]) if rooms else 0,
        "area": area_value,
        "floor": floor,
        "total_floors": total_floors,
        "price": price_value,
        "address": address,
        "description": description,
    }
    key = json.dumps(values, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return {"id": hashlib.sha256(key).hexdigest(), "url": None, "metro": "", **values}
