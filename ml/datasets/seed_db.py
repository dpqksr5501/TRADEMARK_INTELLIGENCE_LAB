"""Seed or restore the trademark database from the GitHub-tracked reproducible brand catalog manifest.

Supports both:
1. MongoDB seeding (for the full PHP + Nginx + FastAPI web workspace)
2. Standalone local JSON/SQLite export (so evaluation & study work without running mongod)
"""

from __future__ import annotations

import argparse
from hashlib import sha256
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


def seed_mongodb(manifest_path: Path, image_root: Path, mongo_uri: str, db_name: str, include_splits: tuple[str, ...]) -> int:
    from pymongo import MongoClient
    from read_api.catalog import Catalog

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = [r for r in payload["records"] if r["split"] in include_splits and r["role"] == "gallery"]

    with MongoClient(mongo_uri, serverSelectionTimeoutMS=2500) as client:
        db = client[db_name]
        catalog = Catalog(db)
        inserted = 0
        for row in records:
            img_path = image_root / row["rel_path"]
            if not img_path.exists():
                continue
            code = row["id"][:32].upper()
            source = {
                "office": "SEED",
                "application": sha256(row["brand_id"].encode("utf-8")).hexdigest()[:12],
                "publication": row["source_dataset"],
                "url": row["source_url"],
            }
            try:
                catalog.register(code, row["name"], source=source)
            except ValueError:
                pass
            db["trademarks"].update_one(
                {"_id": code},
                {
                    "$set": {
                        "aliases": row.get("aliases", [])[:8],
                        "nice_classes": row.get("nice_classes", []),
                        "brand_id": row["brand_id"],
                        "license": row["license"],
                    }
                },
            )
            catalog.index_image(code, img_path.read_bytes(), [], replace=True, auto_regions=True)
            inserted += 1
    return inserted


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed local SQLite or MongoDB from brand catalog manifest.")
    parser.add_argument("--manifest", type=Path, default=Path("data/brand_catalog_manifest.json"))
    parser.add_argument("--image-root", type=Path, default=Path(".lab/datasets/brands/images"))
    parser.add_argument("--sqlite", type=Path, default=Path("data/trademark_seed.sqlite"))
    parser.add_argument("--mongo-uri", type=str, default=None)
    parser.add_argument("--db-name", type=str, default="trademark_lab")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    n_sql = seed_sqlite(args.manifest, args.image_root, args.sqlite, tuple(args.splits))
    print(f"Seeded SQLite ({args.sqlite}): {n_sql} gallery trademarks.")
    if args.mongo_uri:
        n_mongo = seed_mongodb(args.manifest, args.image_root, args.mongo_uri, args.db_name, tuple(args.splits))
        print(f"Seeded MongoDB ({args.mongo_uri}/{args.db_name}): {n_mongo} gallery trademarks.")


if __name__ == "__main__":
    main()
