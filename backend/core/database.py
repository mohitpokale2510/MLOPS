import sqlite3
from pathlib import Path
from typing import Dict, Any


BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "data" / "app.db"


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT UNIQUE NOT NULL,
                value TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_prediction(prediction: int, probability: float, risk_level: str, payload: str) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO predictions (prediction, probability, risk_level, payload) VALUES (?, ?, ?, ?)",
            (prediction, probability, risk_level, payload),
        )
        conn.commit()


def upsert_model_metadata(metadata: Dict[str, Any]) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        for key, value in metadata.items():
            conn.execute(
                """
                INSERT INTO model_metadata (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (str(key), str(value)),
            )
        conn.commit()
