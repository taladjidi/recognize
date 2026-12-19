"""tools/faces_eval/dump_faces.py: export detections and cluster titles to .npz."""

import importlib.util
import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from db import DB

TOOL = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "faces_eval", "dump_faces.py")
SMALL_CHUNK = 2  # rows per query in the test, forces several chunks
DIM = 512  # VECTOR_DIM of the tool

_spec = importlib.util.spec_from_file_location("dump_faces", TOOL)
df = importlib.util.module_from_spec(_spec)
sys.modules["dump_faces"] = df
_spec.loader.exec_module(df)


@pytest.fixture
def cfg(tmp_path):
    return {"dbtype": "sqlite3", "dbhost": "", "dbuser": "", "dbpassword": "", "dbname": str(tmp_path / "t.db"),
            "dbtableprefix": "oc_", "datadirectory": str(tmp_path / "data"),
            "config_php": str(tmp_path / "config.php")}


@pytest.fixture
def cfg_path(cfg, tmp_path):
    p = tmp_path / "nc_config.json"
    p.write_text(json.dumps(cfg))
    return str(p)


@pytest.fixture
def db(cfg):
    d = DB(cfg)
    d.create_face_detections_table()
    d.create_face_clusters_table()
    yield d
    d.close()


def _vec(seed):
    return json.dumps(np.random.default_rng(seed).random(DIM).astype(float).tolist())


def _det(db, file_id, vector, cluster_id, user="alice", threshold=0.5, x=0.1):
    cur = db._execute("INSERT INTO oc_recognize_face_detections (file_id, user_id, x, y, width, height, "
                      "face_vector, cluster_id, threshold) VALUES (?, ?, ?, 0.2, 0.3, 0.4, ?, ?, ?)",
                      (file_id, user, x, vector, cluster_id, threshold))
    db._commit()
    return cur.lastrowid


@pytest.fixture
def populated(db):
    named = db.create_face_cluster("alice", "Alice person")
    plain = db.create_face_cluster("alice", "")
    other = db.create_face_cluster("bob", "Bob person")
    ids = [
        _det(db, 1, _vec(1), named),
        _det(db, 2, _vec(2), named),
        _det(db, 3, _vec(3), plain),
        _det(db, 4, _vec(4), None, threshold=None),
        _det(db, 5, _vec(5), -1),
        _det(db, 6, None, named),
        _det(db, 7, json.dumps([1.0, 2.0]), named),
        _det(db, 8, "not json", named),
    ]
    _det(db, 9, _vec(9), other, user="bob")
    return {"named": named, "plain": plain, "ids": ids}


def _run(db, out="x.npz"):
    return df.dump(db, "alice", out)


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def test_round_trip(db, populated, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(df, "CHUNK_ROWS", SMALL_CHUNK)
    out = str(tmp_path / "o.npz")
    assert _run(db, out) == 0
    z = _load(out)
    ids = populated["ids"]
    assert z["det_id"].tolist() == ids[:5]
    assert z["file_id"].tolist() == [1, 2, 3, 4, 5]
    assert z["cluster_id"].tolist() == [populated["named"]] * 2 + [populated["plain"], 0, -1]
    assert z["threshold"].tolist() == [0.5, 0.5, 0.5, 0.0, 0.5]
    assert z["box"].shape == (5, 4) and z["box"].dtype == np.float32
    np.testing.assert_allclose(z["box"][0], [0.1, 0.2, 0.3, 0.4], rtol=1e-6)
    assert z["vector"].shape == (5, DIM) and z["vector"].dtype == np.float32
    np.testing.assert_allclose(z["vector"][0], json.loads(_vec(1)), rtol=1e-6)
    assert z["cluster_ids"].tolist() == [populated["named"], populated["plain"]]
    assert z["cluster_titles"].tolist() == ["Alice person", ""]
    err = capsys.readouterr().err
    assert "kept: 5" in err and "skipped: 3" in err and "rejected (-1): 1" in err
    assert "titled clusters: 1" in err and "never clustered (0): 1" in err
    assert "Alice person" not in err
    assert "8/8 rows" in err


def test_other_user_excluded(db, populated, tmp_path):
    out = str(tmp_path / "o.npz")
    _run(db, out)
    assert 9 not in _load(out)["file_id"]


def test_no_detections_exit_1(db, tmp_path, capsys):
    assert df.dump(db, "nobody", str(tmp_path / "o.npz")) == 1
    assert not (tmp_path / "o.npz").exists()
    assert "no usable" in capsys.readouterr().err


def test_stdout_matches_file(db, populated, cfg_path, tmp_path):
    out = str(tmp_path / "o.npz")
    assert _run(db, out) == 0
    res = subprocess.run([sys.executable, TOOL, "alice", "--out", "-", "--config", cfg_path],
                         capture_output=True, check=True, cwd=os.path.dirname(__file__))
    a, b = _load(out), dict(np.load(io.BytesIO(res.stdout), allow_pickle=False))
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert b"rows" in res.stderr
