"""Export the tracked brand catalog manifest to a local SQLite file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3


def seed_sqlite(manifest_path: Path, image_root: Path, db_path: Path, include_splits: tuple[str, ...]) -> int:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = [r for r in payload["records"] if r["split"] in include_splits and r["role"] == "gallery"]

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trademarks (
                code TEXT PRIMARY KEY,
                brand_id TEXT NOT NULL,
                name TEXT NOT NULL,
                aliases_json TEXT NOT NULL,
                nice_classes_json TEXT NOT NULL,
                source_dataset TEXT NOT NULL,
                license TEXT NOT NULL,
                source_url TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                pixel_sha TEXT NOT NULL,
                split TEXT NOT NULL
            )
            """
        )
        conn.execute("DELETE FROM trademarks")
        inserted = 0
        for row in records:
            img_path = image_root / row["rel_path"]
            if not img_path.exists():
                continue
            conn.execute(
                "INSERT INTO trademarks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    row["id"],
                    row["brand_id"],
                    row["name"],
                    json.dumps(row.get("aliases", []), ensure_ascii=False),
                    json.dumps(row.get("nice_classes", []), ensure_ascii=False),
                    row["source_dataset"],
                    row["license"],
                    row["source_url"],
                    row["rel_path"],
                    row["pixel_sha"],
                    row["split"],
                ),
            )
            inserted += 1
        conn.commit()
    finally:
        conn.close()
    return inserted


def main() -> None:
    parser = argparse.ArgumentParser(description="Export gallery metadata from a brand catalog manifest to SQLite.")
    parser.add_argument("--manifest", type=Path, default=Path("data/brand_catalog_manifest.json"))
    parser.add_argument("--image-root", type=Path, default=Path(".lab/datasets/brands/images"))
    parser.add_argument("--sqlite", type=Path, default=Path(".lab/trademark_seed.sqlite"))
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    n_sql = seed_sqlite(args.manifest, args.image_root, args.sqlite, tuple(args.splits))
    print(f"Seeded SQLite ({args.sqlite}): {n_sql} gallery trademarks.")


if __name__ == "__main__":
    main()
