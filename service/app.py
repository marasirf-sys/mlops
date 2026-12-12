import argparse
from datetime import datetime
import json
import math
import os
import sqlite3
from logging.config import dictConfig
from pathlib import Path
from time import perf_counter

from flask import Flask, render_template, request

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "encoding": "utf-8",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)

import dotenv
config = {
    **dotenv.dotenv_values('.env.example'),
    **{k: v for k, v in dotenv.dotenv_values('.env').items() if v is not None},
}
config.update({key: os.environ[key] for key in config if key in os.environ})

from flask_cors import CORS
cors = CORS(app, resources={r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5500")}})

from flask_httpauth import HTTPTokenAuth
auth = HTTPTokenAuth(scheme='Bearer')
tokens = {config['APP_TOKEN']: "user1"}


@auth.verify_token
def verify_token(token):
    if token in tokens:
        return tokens[token]


try:
    from . import predict as prediction_models
    from .monitoring import compare_inputs
except ImportError:
    import predict as prediction_models
    from monitoring import compare_inputs

# RAG-чат не должен ломать сервис, если haystack/ollama не установлены
try:
    try:
        from . import llm_chat
    except ImportError:
        import llm_chat
    LLM_IMPORT_ERROR = None
except ImportError as exc:
    llm_chat = None
    LLM_IMPORT_ERROR = str(exc)

# Значения из .env(.example) доступны llm_chat через переменные окружения
for _key in ("OLLAMA_URL", "OLLAMA_EMBED_MODEL", "OLLAMA_LLM_MODEL", "LISTINGS_DB_PATH", "RAG_TOP_K"):
    if config.get(_key):
        os.environ[_key] = config[_key]

MODEL_NAME = config.get("MODEL_NAME", "baseline_const")
DB_PATH = "service/predictions.db"
TRAINING_FEATURES_PATH = Path("features/train_features.csv")

app.config["model_name"] = MODEL_NAME
app.config["predictor"] = None


# ----------------------------- Работа с SQLite -----------------------------
def get_db_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Создает таблицу логов предсказаний в SQLite, если её еще нет."""
    with get_db_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                raw_input TEXT NOT NULL,
                features TEXT,
                prediction INTEGER,
                error TEXT,
                latency_ms REAL,
                http_status INTEGER
            )
            """
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(prediction_logs)")}
        if "latency_ms" not in columns:
            conn.execute("ALTER TABLE prediction_logs ADD COLUMN latency_ms REAL")
        if "http_status" not in columns:
            conn.execute("ALTER TABLE prediction_logs ADD COLUMN http_status INTEGER")


def log_prediction(
    raw_input: dict,
    features: dict | None,
    output_price: int | None,
    status: str,
    error: str | None = None,
    *,
    latency_ms: float,
    http_status: int,
):
    """Записывает вход и выход модели в SQLite."""
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (
                timestamp, model, status, raw_input, features, prediction, error, latency_ms, http_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                app.config.get("model_name", MODEL_NAME),
                status,
                json.dumps(raw_input, ensure_ascii=False),
                json.dumps(features, ensure_ascii=False) if features else None,
                output_price,
                error,
                latency_ms,
                http_status,
            ),
        )
        conn.commit()


def get_dashboard_data(limit: int = 100) -> tuple[list[dict], dict]:
    """Возвращает последние записи и агрегированную статистику из SQLite."""
    with get_db_connection() as conn:
        stats_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS ok_count,
                AVG(CASE WHEN status = 'success' THEN prediction END) AS avg_price,
                AVG(CASE WHEN http_status IS NOT NULL THEN http_status BETWEEN 500 AND 599 END) AS error_rate
            FROM prediction_logs
            """
        ).fetchone()

        latency_row = conn.execute(
            """
            WITH ranked AS (
                SELECT latency_ms,
                       ROW_NUMBER() OVER (ORDER BY latency_ms) AS rank,
                       COUNT(*) OVER () AS sample_count
                FROM prediction_logs
                WHERE latency_ms IS NOT NULL
            )
            SELECT latency_ms FROM ranked WHERE rank = (sample_count * 95 + 99) / 100
            """
        ).fetchone()

        rows = conn.execute(
            """
            SELECT id, timestamp, model, status, raw_input, features, prediction, error,
                   latency_ms, http_status
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    records = []
    for r in rows:
        records.append({
            "id": r["id"],
            "timestamp": r["timestamp"],
            "model": r["model"],
            "status": r["status"],
            "raw_input": json.loads(r["raw_input"]) if r["raw_input"] else {},
            "features": json.loads(r["features"]) if r["features"] else None,
            "prediction": r["prediction"],
            "error": r["error"],
            "latency_ms": r["latency_ms"],
            "http_status": r["http_status"],
        })

    stats = {
        "total": stats_row["total"] or 0,
        "ok_count": stats_row["ok_count"] or 0,
        "avg_price": stats_row["avg_price"] or 0,
        "p95_ms": latency_row["latency_ms"] if latency_row else None,
        "error_rate": stats_row["error_rate"],
    }
    return records, stats


init_db()


# ----------------------------- Маршруты API -----------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    started = perf_counter()
    body = request.get_json(silent=True)
    data = body if isinstance(body, dict) else {}
    try:
        total_meters = float(data["area"])
        floors_count = int(data["total_floors"])
        rooms = int(data["rooms"])
        floor = int(data["floor"])
        valid_area = math.isfinite(total_meters) and total_meters > 0
        if not valid_area or rooms < 0 or not 1 <= floor <= floors_count:
            raise ValueError("Недопустимые параметры квартиры")
    except (ValueError, KeyError, TypeError, OverflowError):
        message = "Проверьте площадь, число комнат, этаж и этажность."
        log_prediction(data, None, None, "error", message, latency_ms=(perf_counter() - started) * 1000,
                       http_status=400)
        return {"status": "error", "data": message}, 400

    features = {
        "total_meters": total_meters,
        "floors_count": floors_count,
        "rooms_1": rooms == 1,
        "rooms_2": rooms == 2,
        "rooms_3": rooms >= 3,
        "first_floor": floor == 1,
        "last_floor": floor == floors_count,
    }
    row = [features[name] for name in prediction_models.FEATURES]

    try:
        if app.config["predictor"] is None:
            app.config["predictor"] = prediction_models.get_predictor(app.config["model_name"])
        price = app.config["predictor"]([row])[0]
        price = int(price)
    except NotImplementedError as exc:
        app.logger.error("Model error: %s", exc)
        log_prediction(data, features, None, "error", str(exc), latency_ms=(perf_counter() - started) * 1000,
                       http_status=501)
        return {"status": "error", "data": str(exc)}, 501
    except Exception:
        app.logger.exception("Prediction failed")
        message = "Ошибка при расчёте цены"
        log_prediction(data, features, None, "error", message, latency_ms=(perf_counter() - started) * 1000,
                       http_status=500)
        return {"status": "error", "data": message}, 500

    log_prediction(data, features, price, "success", latency_ms=(perf_counter() - started) * 1000,
                   http_status=200)

    return {"status": "success", "data": price}


@app.route("/api/chat", methods=["POST"])
@auth.login_required
def chat():
    """RAG-чат: подбор квартир по описанию объявлений (Ollama + Haystack)."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return {"status": "error", "data": "Ожидается JSON с вопросом"}, 400

    question = data.get("question") or data.get("message")
    if not isinstance(question, str) or not question.strip():
        return {"status": "error", "data": "Пустой вопрос"}, 400
    question = question.strip()
    if llm_chat is None:
        app.logger.warning("Модуль чата недоступен: %s", LLM_IMPORT_ERROR)
        return {"status": "error", "data": "Чат недоступен. Проверьте установку зависимостей."}, 503

    try:
        result = llm_chat.ask(question)
    except llm_chat.ChatError as exc:
        app.logger.warning("Ошибка чата: %s", exc, exc_info=True)
        return {"status": "error", "data": str(exc)}, 503
    except Exception:
        app.logger.exception("Ошибка обработки запроса к чату")
        return {"status": "error", "data": "Не удалось обработать запрос. Повторите попытку."}, 500

    app.logger.info("Чат вернул объявлений: %d", len(result["documents"]))
    return {"status": "success", "data": result}


@app.route("/dashboard")
def dashboard():
    records, stats = get_dashboard_data(limit=100)
    comparison, comparison_message = compare_inputs(records, TRAINING_FEATURES_PATH)
    return render_template(
        "dash.html",
        records=records,
        stats=stats,
        db_path=DB_PATH,
        active_model=app.config.get("model_name", MODEL_NAME),
        comparison=comparison,
        comparison_message=comparison_message,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
        default=MODEL_NAME,
    )
    parser.add_argument("--port", type=int, default=5500, help="Локальный порт Flask")
    args = parser.parse_args()

    app.config["model_name"] = args.model
    app.config["predictor"] = prediction_models.get_predictor(args.model)
    app.logger.info(f"Use model: {args.model}")
    app.run(host="127.0.0.1", port=args.port)
