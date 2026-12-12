import csv
from pathlib import Path
from statistics import fmean


def input_profile(rows):
    """Сводка по площади и группам комнат в формате признаков модели."""
    areas = []
    rooms = [0, 0, 0, 0]
    for row in rows:
        areas.append(float(row["total_meters"]))
        group = next((i for i in (1, 2, 3) if int(row[f"rooms_{i}"])), 0)
        rooms[group] += 1
    if not areas:
        return None
    return {
        "count": len(areas),
        "mean_area": fmean(areas),
        "room_shares": [count / len(areas) for count in rooms],
    }


def compare_inputs(records, reference_path: Path):
    recent = [
        record["features"] for record in records
        if record["status"] == "success" and record["features"]
    ]
    if not recent:
        return None, "Отправьте запрос на расчёт цены, чтобы сравнить признаки."
    try:
        with reference_path.open(encoding="utf-8-sig", newline="") as source:
            reference = input_profile(csv.DictReader(source))
        current = input_profile(recent)
    except (OSError, KeyError, ValueError, TypeError):
        return None, "Сравнение появится после подготовки данных для обучения."
    if reference is None:
        return None, "Сравнение появится после подготовки данных для обучения."
    return {"reference": reference, "current": current}, None
