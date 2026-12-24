"""Validate a local library backup and restore only to a NEW directory."""

import argparse
import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path


def restore(source, dest):
    with closing(
        sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("pragma trusted_schema=OFF")
        if (
            db.execute("pragma integrity_check").fetchone()[0] != "ok"
            or db.execute("pragma foreign_key_check").fetchall()
        ):
            raise ValueError("Tệp sao lưu bị lỗi")
        for name in ["current", "blocks", "turns", "traces", "versions"]:
            db.execute("SELECT 1 FROM " + name + " LIMIT 1")
        for vid, name, data in db.execute("select id,name,raw from versions"):
            if hashlib.sha256(name.encode() + b"\0" + data).hexdigest() != vid:
                raise ValueError("Nội dung không khớp với mã phiên bản")
        dest.mkdir(parents=True, exist_ok=False)
        with closing(sqlite3.connect(dest / "library.sqlite")) as out:
            db.backup(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    restore(args.source, args.dest)
