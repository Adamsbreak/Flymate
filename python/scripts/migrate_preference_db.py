from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    python_root = Path(__file__).resolve().parents[1]
    load_dotenv(python_root / ".env")
    load_dotenv(python_root / ".env.local", override=False)
    dsn = os.getenv("TRAVEL_POSTGRES_DSN", "").strip()
    if not dsn:
        raise SystemExit("TRAVEL_POSTGRES_DSN is required")

    import psycopg

    migration = (
        Path(__file__).resolve().parents[1]
        / "langgraph_travel"
        / "preferences"
        / "migrations"
        / "001_preference_memory.sql"
    )
    with psycopg.connect(dsn) as conn:
        conn.execute(migration.read_text(encoding="utf-8"))
    print(f"applied {migration.name}")


if __name__ == "__main__":
    main()
