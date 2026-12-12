"""
Загружает объявления из выгрузок и сохраняет описания и их векторы в SQLite.

Каждое объявление становится документом: текст описания + метаданные
(id, адрес, метро, комнаты, площадь, этаж, цена, ссылка).

Запуск:
    python extract_descriptions.py
    python extract_descriptions.py --data-dir data --db features/listings.db
"""

import argparse
import json
import os
import re
import sqlite3
import sys
from datetime import datetime

import pandas as pd

from domclick_data import input_files, read_snapshot
from oryol_data import read_oryol_csv

# Заголовки колонок Instant Data Scraper (одинаковые во всех выгрузках domclick)
ID_HEADER = "sNO6x href"
DESCRIPTION_HEADER = "s7NDB"
ROOMS_HEADER = "s6KKu"
AREA_HEADER = "s6KKu 2"
FLOOR_HEADER = "s6KKu 3"
ADDRESS_HEADER = "sS4xs"
METRO_HEADER = "sgzUn"
PRICE_HEADER = "s5oAg"

DEFAULT_DB_PATH = "features/listings.db"


def find_column_by_header(df: pd.DataFrame, header: str) -> int | None:
    """Ищет индекс колонки по имени заголовка в первой строке."""
    names = [str(v).strip().lower() for v in df.iloc[0].tolist()] if len(df) else []
    for idx, name in enumerate(names):
        if name == header.lower():
            return idx
    return None


def find_description_column(df: pd.DataFrame) -> int | None:
    """Ищет колонку с длинными текстами описаний (запасной вариант, если нет заголовка)."""
    best_idx, best_len = None, 0
    for col_idx in df.columns:
        values = df.iloc[1:, col_idx].dropna().astype(str)
        if values.empty:
            continue
        mean_len = values.str.len().mean()
        # Описания — самый длинный текст в выгрузке, ссылки/цены/площади короче
        if mean_len > best_len and mean_len >= 100 and not values.str.startswith("http").all():
            best_idx, best_len = col_idx, mean_len
    return best_idx


def extract_id_from_url(text: str) -> str | None:
    m = re.search(r"/card/[a-z_]+__(\d+)", text)
    return m.group(1) if m else None


def parse_rooms(text: str) -> int | None:
    text = str(text)
    m = re.search(r"(\d+)\s*-\s*комн", text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    if re.search(r"студи", text, re.IGNORECASE):
        return 0
    return None


def parse_area(text: str) -> float | None:
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*м", str(text))
    return float(m.group(1).replace(",", ".")) if m else None


def parse_floor(text: str) -> tuple[int | None, int | None]:
    m = re.search(r"(\d+)\s*/\s*(\d+)", str(text))
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def parse_price(text: str) -> int | None:
    digits = re.sub(r"[^\d]", "", str(text))
    return int(digits) if digits else None


def clean_description(text: str) -> str:
    """Убирает литералы \\n из ячеек Excel и лишние пробелы."""
    text = str(text).replace("\\n", "\n").replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def resolve_column(df: pd.DataFrame, header: str) -> int | None:
    return find_column_by_header(df, header)


def extract_listings_from_file(path: str) -> list[dict]:
    """Читает один Excel-файл и возвращает объявления с описаниями."""
    df = pd.read_excel(path, header=None, dtype=str).fillna("")
    if df.empty:
        return []

    id_col = resolve_column(df, ID_HEADER)
    desc_col = resolve_column(df, DESCRIPTION_HEADER)
    alternative_desc_col = resolve_column(df, "sufRA")
    if desc_col is None:
        desc_col = alternative_desc_col if alternative_desc_col is not None else find_description_column(df)
    if id_col is None:
        # Запасной вариант: колонка, где встречаются ссылки на card
        for col_idx in df.columns:
            if df.iloc[1:, col_idx].astype(str).str.contains(r"/card/[a-z_]+__\d+").any():
                id_col = col_idx
                break
    if id_col is None or desc_col is None:
        print(f"  ⚠ в {os.path.basename(path)} не найдены колонки id/описания")
        return []

    meta_cols = {
        "rooms": resolve_column(df, ROOMS_HEADER),
        "area": resolve_column(df, AREA_HEADER),
        "floor": resolve_column(df, FLOOR_HEADER),
        "address": resolve_column(df, ADDRESS_HEADER),
        "metro": resolve_column(df, METRO_HEADER),
        "price": resolve_column(df, PRICE_HEADER),
    }

    def cell(row, name: str) -> str:
        idx = meta_cols[name]
        return str(row.iloc[idx]).strip() if idx is not None else ""

    listings = []
    for _, row in df.iloc[1:].iterrows():
        url = str(row.iloc[id_col]).strip()
        listing_id = extract_id_from_url(url)
        description = clean_description(row.iloc[desc_col])
        if not description and alternative_desc_col is not None:
            description = clean_description(row.iloc[alternative_desc_col])
        if listing_id is None or not description:
            continue

        floor, total_floors = parse_floor(cell(row, "floor"))
        listings.append({
            "id": listing_id,
            "url": url,
            "description": description,
            "rooms": parse_rooms(cell(row, "rooms")),
            "area": parse_area(cell(row, "area")),
            "floor": floor,
            "total_floors": total_floors,
            "price": parse_price(cell(row, "price")),
            "address": cell(row, "address"),
            "metro": cell(row, "metro"),
            "source_file": os.path.basename(path),
        })
    return listings


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS listing_descriptions (
            id TEXT PRIMARY KEY,
            url TEXT,
            description TEXT NOT NULL,
            rooms INTEGER,
            area REAL,
            floor INTEGER,
            total_floors INTEGER,
            price INTEGER,
            address TEXT,
            metro TEXT,
            source_file TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS listing_vectors (
            listing_id TEXT PRIMARY KEY REFERENCES listing_descriptions(id),
            model TEXT NOT NULL,
            embedding TEXT NOT NULL
        )
        """
    )
    conn.commit()


def save_listings(
    listings: list[dict], db_path: str, *, record_timestamp: bool = True,
    vector_index: tuple[str, dict[str, list[float]]] | None = None,
) -> int:
    if vector_index is not None:
        model, vectors = vector_index
        if vectors.keys() != {item["id"] for item in listings}:
            raise ValueError("Для каждого объявления нужен вектор.")
        stored_vectors = [(listing_id, model, json.dumps(vector, allow_nan=False))
                          for listing_id, vector in vectors.items()]
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S") if record_timestamp else ""
    with sqlite3.connect(db_path) as conn:
        init_db(conn)
        if vector_index is not None:
            conn.execute("DELETE FROM listing_vectors")
            conn.execute("DELETE FROM listing_descriptions")
        else:
            conn.executemany("DELETE FROM listing_vectors WHERE listing_id = :id", listings)
        conn.executemany(
            """
            INSERT INTO listing_descriptions
                (id, url, description, rooms, area, floor, total_floors, price,
                 address, metro, source_file, updated_at)
            VALUES
                (:id, :url, :description, :rooms, :area, :floor, :total_floors, :price,
                 :address, :metro, :source_file, :updated_at)
            ON CONFLICT(id) DO UPDATE SET
                url = excluded.url,
                description = excluded.description,
                rooms = excluded.rooms,
                area = excluded.area,
                floor = excluded.floor,
                total_floors = excluded.total_floors,
                price = excluded.price,
                address = excluded.address,
                metro = excluded.metro,
                source_file = excluded.source_file,
                updated_at = excluded.updated_at
            """,
            [{**item, "updated_at": now} for item in listings],
        )
        if vector_index is not None:
            conn.executemany("INSERT INTO listing_vectors VALUES (?, ?, ?)", stored_vectors)
    return len(listings)


def main(data_dir: str = "data", db_path: str = DEFAULT_DB_PATH, *, snapshot: bool = False) -> None:
    from dotenv import load_dotenv

    from service.llm_chat import embed_listings

    load_dotenv(".env")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    files = input_files(data_dir)
    if not files:
        raise SystemExit(f"В папке '{data_dir}' нет выгрузок объявлений.")

    # Дубли по id между файлами схлопываем, оставляя самое длинное описание
    unique: dict[str, dict] = {}
    for path in files:
        print(f"Обработка: {path}")
        try:
            if path.suffix == ".csv":
                listings = read_oryol_csv(path)
            elif path.suffix == ".json":
                listings = read_snapshot(path)
            else:
                listings = extract_listings_from_file(path)
        except Exception as exc:
            print(f"  ⚠ ошибка: {exc}")
            continue
        print(f"  → найдено описаний: {len(listings)}")
        for item in listings:
            if not item["description"]:
                continue
            current = unique.get(item["id"])
            if current is None or len(item["description"]) > len(current["description"]):
                unique[item["id"]] = item

    if not unique:
        raise SystemExit("Не удалось извлечь описания.")

    listings = list(unique.values())
    print(f"Построение векторов для {len(listings)} объявлений.", flush=True)
    try:
        index = embed_listings(listings)
    except Exception as error:
        raise SystemExit(f"Не удалось построить индекс объявлений через Ollama. {error}") from error
    saved = save_listings(listings, db_path, record_timestamp=not snapshot, vector_index=index)
    print(f"\nВ '{db_path}' сохранено {saved} объявлений с векторами модели {index[0]}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Извлечение описаний объявлений в SQLite")
    parser.add_argument("--data-dir", default="data", help="Папка с выгрузками объявлений")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Путь к SQLite-базе с описаниями")
    parser.add_argument("--snapshot", action="store_true", help="Не записывать время импорта в снимок DVC")
    args = parser.parse_args()
    main(data_dir=args.data_dir, db_path=args.db, snapshot=args.snapshot)
