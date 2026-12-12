import os
import sqlite3
import sys
from unittest.mock import Mock

import pandas as pd
import pytest
from haystack import Document
from haystack.dataclasses import ChatMessage

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

import extract_descriptions as ed  # noqa: E402
from service.llm_chat import ChatError, _RagEngine, load_documents  # noqa: E402

HEADER = [
    "picture-image src",
    "s6L8c",
    "sNO6x href",
    "s6KKu",
    "s6KKu 2",
    "s6KKu 3",
    "sS4xs",
    "sgzUn",
    "si5bH",
    "s7NDB",
    "s5oAg",
]


def _write_xlsx(path) -> None:
    rows = [
        HEADER,
        [
            "https://img.dmclk.ru/1.jpg",
            "Квартира проверена",
            "https://domclick.ru/card/sale__flat__111",
            "2-комн. квартира",
            "50,5 м²",
            "5/9 эт.",
            "Москва, улица Тестовая, 1",
            "Тестово",
            "Продажа",
            "Уютная квартира с ремонтом.\\nРядом парк.",
            "12 000 000 ₽",
        ],
        [
            "https://img.dmclk.ru/2.jpg",
            "Квартира проверена",
            "",
            "1-комн. квартира",
            "33 м²",
            "2/5 эт.",
            "Москва, улица Пустая, 2",
            "Пусто",
            "Продажа",
            "Строка без ссылки на объявление — должна быть пропущена.",
            "9 000 000 ₽",
        ],
    ]
    pd.DataFrame(rows).to_excel(path, header=False, index=False)


def test_extract_listings_parses_description_and_meta(tmp_path):
    xlsx = tmp_path / "domclick.xlsx"
    _write_xlsx(xlsx)

    listings = ed.extract_listings_from_file(str(xlsx))

    assert len(listings) == 1
    listing = listings[0]
    assert listing["id"] == "111"
    assert listing["rooms"] == 2
    assert listing["area"] == 50.5
    assert (listing["floor"], listing["total_floors"]) == (5, 9)
    assert listing["price"] == 12_000_000
    assert listing["address"] == "Москва, улица Тестовая, 1"
    assert listing["description"] == "Уютная квартира с ремонтом.\nРядом парк."


def test_save_listings_is_idempotent(tmp_path):
    xlsx = tmp_path / "domclick.xlsx"
    _write_xlsx(xlsx)
    listings = ed.extract_listings_from_file(str(xlsx))
    db_path = tmp_path / "listings.db"

    assert ed.save_listings(listings, str(db_path)) == 1
    ed.save_listings(listings, str(db_path))

    with sqlite3.connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM listing_descriptions").fetchone()[0]
        description = conn.execute(
            "SELECT description FROM listing_descriptions WHERE id = '111'"
        ).fetchone()[0]
    assert count == 1
    assert "ремонтом" in description


def test_import_persists_vectors_and_replaces_previous_catalog(tmp_path, monkeypatch):
    from service import llm_chat

    xlsx = tmp_path / "domclick.xlsx"
    _write_xlsx(xlsx)
    db_path = str(tmp_path / "listings.db")
    listing, = ed.extract_listings_from_file(str(xlsx))
    ed.save_listings([{**listing, "id": "999"}], db_path)

    def fake_embed(listings):
        assert [item["id"] for item in listings] == ["111"]
        return "test-model", {"111": [1.0, 0.5]}

    monkeypatch.setattr(llm_chat, "embed_listings", fake_embed)
    ed.main(str(tmp_path), db_path)

    document, = load_documents(db_path, embedding_model="test-model")
    assert document.meta["id"] == "111"
    assert document.embedding == [1.0, 0.5]
    with pytest.raises(ChatError, match="отсутствует часть векторов"):
        load_documents(db_path, embedding_model="another-model")


def test_chat_keeps_cards_when_ollama_only_returns_a_number(monkeypatch):
    pipeline = Mock()
    pipeline.run.return_value = {
        "retriever": {"documents": [Document(content="Квартира рядом с парком.", meta={"id": "111"})]},
        "llm": {"replies": [ChatMessage.from_assistant("1.")]},
    }
    engine = _RagEngine()
    monkeypatch.setattr(engine, "_ensure_ready", lambda: pipeline)

    result = engine.ask("Квартира рядом с парком")

    assert result["answer"] == "Результаты поиска показаны в карточках ниже."
    assert result["documents"][0]["id"] == "111"
