"""Создаёт воспроизводимую синтетическую выгрузку формата Instant Data Scraper."""

import io
import random
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from openpyxl import Workbook

HEADERS = ("sNO6x href", "s6KKu", "s6KKu 2", "s6KKu 3", "sS4xs", "sgzUn", "s7NDB", "s5oAg")
DESCRIPTIONS = (
    "Рядом парк и детская площадка. В квартире свежий ремонт и окна во двор.",
    "До метро пять минут пешком. В квартире есть мебель и отдельная кухня.",
    "Квартира с балконом и видом на реку. Рядом пешеходная набережная.",
    "Возле дома школа и супермаркет. В квартире две изолированные спальни.",
    "Квартира на высоком этаже, в доме лифт и подземная парковка.",
    "Квартира требует ремонта. В тихом дворе организованы парковочные места.",
)


def generate(path: Path) -> None:
    rng = random.Random(42)
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(HEADERS)
    for listing in range(1, 181):
        rooms = rng.randrange(5)
        area = round(24 + rooms * 16 + rng.uniform(-5, 15), 1)
        floors = rng.choice((5, 9, 12, 17, 25))
        floor = rng.randint(1, floors)
        price = int(2_900_000 + 148_000 * area + 68_000 * floors + rng.gauss(0, 330_000))
        description = f"Учебное объявление. {DESCRIPTIONS[(listing - 1) % len(DESCRIPTIONS)]}"
        sheet.append((
            f"https://example.invalid/card/sale__flat__{listing}",
            f"{rooms}-комн. квартира" if rooms else "Студия",
            f"{area:.1f} м²",
            f"{floor}/{floors} эт.",
            f"Демо, Учебная улица, {listing}",
            f"Демо-станция {1 + listing % 3}",
            description if listing <= 18 else "",
            f"{price:,} ₽".replace(",", " "),
        ))

    buffer = io.BytesIO()
    workbook.save(buffer)
    buffer.seek(0)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Фиксируем даты в контейнере Excel, чтобы DVC получал одинаковый хэш.
    with ZipFile(buffer) as source, ZipFile(path, "w") as target:
        for name in sorted(source.namelist()):
            content = source.read(name)
            if name == "docProps/core.xml":
                content = re.sub(
                    rb"(?<=>)\d{4}-\d{2}-\d{2}T[^<]+(?=</dcterms:)",
                    b"2026-01-01T00:00:00Z",
                    content,
                )
            entry = ZipInfo(name)
            entry.create_system = 0
            target.writestr(entry, content, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    generate(Path("demo-data/listings.xlsx"))
