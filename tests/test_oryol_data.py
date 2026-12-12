import csv

from oryol_data import read_oryol_csv


def test_read_oryol_csv_keeps_secondary_apartments_without_inventing_links(tmp_path):
    row = {
        "saJtk": "",
        "s6KKu": "2-комн. квартира",
        "s6KKu 2": "41,5 м²",
        "s6KKu 3": "2/5 эт.",
        "sS4xs": "Орел, улица Пушкина, 10",
        "s5oAg": "4\u00a0500\u00a0000 ₽",
        "s7NDB": "Квартира с балконом.\nТелефон +7 (999) 123-45-67.",
    }
    path = tmp_path / "oryol.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerows([
            row,
            {**row, "saJtk": "Новостройка"},
            {**row, "sS4xs": "Курск, улица Ленина, 10"},
            {**row, "s6KKu 3": "5-15/21 эт."},
            {**row, "s6KKu": "2-комн. апартаменты"},
        ])

    listing, = read_oryol_csv(path)
    assert listing["url"] is None
    assert listing["address"] == "Орёл, улица Пушкина, 10"
    assert listing["price"] == 4_500_000
    assert (listing["rooms"], listing["area"], listing["floor"], listing["total_floors"]) == (2, 41.5, 2, 5)
    assert listing["description"] == "Квартира с балконом.\nТелефон [контакт скрыт]."
    assert read_oryol_csv(path)[0]["id"] == listing["id"]
