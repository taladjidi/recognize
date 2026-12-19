"""Export one user's face detections and cluster titles to a .npz file (read-only).

usage: dump_faces.py USER --out PATH|- [--config nc_config.json]

Arrays: det_id, file_id, box (x, y, width, height), cluster_id (NULL -> 0, -1 = rejected),
threshold, vector, cluster_ids, cluster_titles. Progress and summary go to stderr.
"""

import argparse
import io
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python"))

VECTOR_DIM = 512  # face embedding length (python/db.py face_vector, InsightFace ArcFace)
CHUNK_ROWS = 2000  # rows per SELECT (same page size as tools/dedupe_faces.py PAGE)
DEFAULT_CONFIG = "/usr/share/nextcloud/apps/recognize/python/nc_config.json"  # deployed app config
NEVER_CLUSTERED = 0  # cluster_id written for SQL NULL (never stored by the daemon)
REJECTED = -1  # cluster_id stored for a rejected detection (python/db.py)


def log(msg: str) -> None:
    print(msg, file=sys.stderr)


def parse_vector(raw):
    """Return the vector as a float32 array, or None if NULL, invalid JSON or wrong length."""
    if raw is None:
        return None
    try:
        values = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
        vec = np.asarray(values, dtype=np.float32)
    except (ValueError, TypeError):
        return None
    if vec.shape != (VECTOR_DIM,):
        return None
    return vec


def count_rows(db, user: str) -> int:
    t = db._table("recognize_face_detections")
    return db._execute(f"SELECT COUNT(*) FROM {t} WHERE user_id = {db._ph()}", (user,)).fetchone()[0]


def fetch_chunk(db, user: str, last_id: int) -> list[dict]:
    t = db._table("recognize_face_detections")
    cur = db._execute(
        f"SELECT id, file_id, x, y, width, height, face_vector, cluster_id, threshold "
        f"FROM {t} WHERE user_id = {db._ph()} AND id > {db._ph()} ORDER BY id LIMIT {CHUNK_ROWS}",
        (user, last_id))
    return db._fetchall_dicts(cur)


def nan_if_null(v) -> float:
    return np.nan if v is None else v


def to_record(row: dict, vec) -> tuple:
    """One kept detection as a tuple of column values."""
    box = [nan_if_null(row[k]) for k in ("x", "y", "width", "height")]
    cluster = NEVER_CLUSTERED if row["cluster_id"] is None else row["cluster_id"]
    thr = 0.0 if row["threshold"] is None else row["threshold"]
    return row["id"], row["file_id"], box, cluster, thr, vec


def log_progress(done: int, total: int, t0: float) -> None:
    rate = done / max(time.monotonic() - t0, 1e-9)
    eta = (total - done) / rate
    log(f"{done}/{total} rows, {rate:.0f} rows/s, ETA {eta:.0f}s")


def read_detections(db, user: str) -> tuple[list[tuple], int]:
    """All kept detections of user in id order, and the number skipped."""
    total = count_rows(db, user)
    kept, skipped, done, last_id, t0 = [], 0, 0, 0, time.monotonic()
    while done < total:
        rows = fetch_chunk(db, user, last_id)
        if not rows:
            break
        for row in rows:
            vec = parse_vector(row["face_vector"])
            if vec is None:
                skipped += 1
            else:
                kept.append(to_record(row, vec))
        last_id = rows[-1]["id"]
        done += len(rows)
        log_progress(done, total, t0)
    return kept, skipped


def build_arrays(kept: list[tuple], clusters: list[dict]) -> dict:
    cols = list(zip(*kept))
    return {
        "det_id": np.array(cols[0], dtype=np.int64),
        "file_id": np.array(cols[1], dtype=np.int64),
        "box": np.array(cols[2], dtype=np.float32).reshape(-1, 4),
        "cluster_id": np.array(cols[3], dtype=np.int64),
        "threshold": np.array(cols[4], dtype=np.float32),
        "vector": np.stack(cols[5]).astype(np.float32),
        "cluster_ids": np.array([c["id"] for c in clusters], dtype=np.int64),
        "cluster_titles": np.array([c["title"] or "" for c in clusters], dtype=str),
    }


def npz_bytes(arrays: dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def write_output(data: bytes, out: str) -> None:
    if out == "-":
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    else:
        with open(out, "wb") as f:
            f.write(data)


def log_summary(arrays: dict, skipped: int) -> None:
    cid = arrays["cluster_id"]
    titled = int(np.count_nonzero(arrays["cluster_titles"] != ""))
    log(f"detections kept: {len(cid)}")
    log(f"detections skipped: {skipped}")
    log(f"clusters: {len(arrays['cluster_ids'])}")
    log(f"titled clusters: {titled}")
    log(f"never clustered (0): {int(np.count_nonzero(cid == NEVER_CLUSTERED))}")
    log(f"rejected (-1): {int(np.count_nonzero(cid == REJECTED))}")


def dump(db, user: str, out: str) -> int:
    kept, skipped = read_detections(db, user)
    if not kept:
        log(f"no usable face detections for user {user} (skipped {skipped})")
        return 1
    arrays = build_arrays(kept, db.get_face_clusters_for_user(user))
    write_output(npz_bytes(arrays), out)
    log_summary(arrays, skipped)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("user")
    ap.add_argument("--out", required=True, metavar="PATH", help="output .npz path, or - for stdout")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    a = ap.parse_args(argv)

    import config as nc_config
    from db import DB
    db = DB(nc_config.load(a.config))
    try:
        return dump(db, a.user, a.out)
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
