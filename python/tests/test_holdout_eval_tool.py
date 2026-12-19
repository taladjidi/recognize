"""tools/faces_eval/holdout_eval.py: hold-out evaluation of the face clustering (synthetic vectors)."""

import importlib.util
import json
import os
import sys

import numpy as np

import clustering

_spec = importlib.util.spec_from_file_location(
    "holdout_eval",
    os.path.join(os.path.dirname(__file__), "..", "..", "tools", "faces_eval", "holdout_eval.py"))
he = importlib.util.module_from_spec(_spec)
sys.modules["holdout_eval"] = he
_spec.loader.exec_module(he)

DIM = 512  # embedding size
BOX = (0.1, 0.1, 0.2, 0.2)  # x, y, width, height, relative; passes MIN_DETECTION_SIZE
TIGHT_NOISE = 0.2  # noise norm of a tight identity (within-cluster distance ~0.3)
LOOSE_NOISE = 0.825  # noise norm giving pairwise distance ~0.9 after normalisation
FULL_PCT = 100.0


def _unit(v):
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)


def _directions(n, seed):
    return _unit(np.random.default_rng(seed).normal(size=(n, DIM)))


def _cloud(centre, count, noise_norm, rng):
    noise = _unit(rng.normal(size=(count, DIM))) * noise_norm
    return _unit(centre + noise)


def _make_dump(groups, titles, extra=()):
    """groups: list of vector blocks (cluster ids 1..); extra: vectors of never-clustered faces."""
    vectors = [v for g in groups for v in g] + list(extra)
    cids = [i + 1 for i, g in enumerate(groups) for _ in g] + [0] * len(extra)
    n = len(vectors)
    return he.Dump(
        det_id=np.arange(1, n + 1, dtype=np.int64),
        file_id=np.arange(1, n + 1, dtype=np.int64),
        box=np.tile(np.array(BOX, dtype=np.float32), (n, 1)),
        cluster_id=np.array(cids, dtype=np.int64),
        threshold=np.zeros(n, dtype=np.float32),
        vector=np.array(vectors, dtype=np.float32),
        cluster_ids=np.arange(1, len(groups) + 1, dtype=np.int64),
        cluster_titles=np.array(titles),
    )


def _tight_dump(count=30):
    rng = np.random.default_rng(0)
    centres = _directions(3, 1)
    groups = [_cloud(c, count, TIGHT_NOISE, rng) for c in centres]
    return _make_dump(groups, ["A", "B", "C"])


def _evaluate(dump, people, holdout=0.3, repeats=2):
    return he.evaluate(dump, people, holdout, repeats, 0)


def test_tight_identities_all_correct():
    result = _evaluate(_tight_dump(), ["A", "B", "C"])
    for person in "ABC":
        assert result["mean_pct"][person]["CORRECT"] == FULL_PCT
    assert all(r["held_out"] > 0 for r in result["repeats"])


REMOVED_THRESHOLD = 0.5  # a face the user removed from its cluster


def test_held_out_rows_do_not_leak():
    dump = _tight_dump()
    dump.threshold[:] = REMOVED_THRESHOLD  # every clustered row carries a threshold
    held = he.draw_holdout(dump, 0.3, np.random.default_rng(0))
    db = he.build_db(dump, held)
    assert len(held) > 0
    assert (db.cluster_id[held] == 0).all()
    assert (db.threshold[held] == 0).all()
    in_db = {r["id"] for r in db.get_clustered_detections("u")}
    assert in_db.isdisjoint(int(dump.det_id[i]) for i in held)


def test_run_production_hands_held_rows_to_clustering_as_unclustered(monkeypatch):
    dump = _tight_dump()
    held = he.draw_holdout(dump, 0.3, np.random.default_rng(0))
    held_ids = {int(dump.det_id[i]) for i in held}
    seen = []

    def spy(db, user_id):
        clustered = {r["id"] for r in db.get_clustered_detections(user_id)}
        fresh = {r["id"] for r in db.get_unclustered_detections(user_id, min_size=0.0)}
        seen.append((clustered, fresh))
        return {}

    monkeypatch.setattr(clustering, "cluster_user_faces", spy)
    he.run_production(dump, held)
    clustered, fresh = seen[0]
    assert held_ids
    assert clustered.isdisjoint(held_ids)
    assert held_ids <= fresh


def test_whole_identity_held_out_ends_new():
    dump = _tight_dump()
    held = np.flatnonzero(dump.cluster_id == 1)
    db, _ = he.run_production(dump, held)
    assert db.created
    outcomes = {he.classify(int(db.cluster_id[i]), 1, db) for i in held}
    assert outcomes == {he.Outcome.NEW}


def test_merged_ids_are_followed():
    rng = np.random.default_rng(8)
    centres = _directions(3, 9)
    halves = [_cloud(centres[0], 20, TIGHT_NOISE, rng), _cloud(centres[0], 20, TIGHT_NOISE, rng),
              _cloud(centres[1], 30, TIGHT_NOISE, rng), _cloud(centres[2], 30, TIGHT_NOISE, rng)]
    dump = _make_dump(halves, ["", "", "B", "C"])
    result = _evaluate(dump, ["B", "C"], repeats=1)
    run = result["repeats"][0]
    assert run["merges"] >= 1
    assert run["clusters_after"] < run["clusters_before"]
    untitled = run["holdout"][he.UNTITLED]
    assert untitled["CORRECT"] == 2 * round(0.3 * 20)  # both halves
    assert sum(untitled[o.value] for o in he.Outcome) == untitled["CORRECT"]


def _hand_db():
    dump = _make_dump([_directions(4, 2)[:1]] * 4, ["", "N", "", ""])
    db = he.MemoryDB(dump, dump.cluster_id.copy(), dump.threshold.copy())
    db.created.add(9)
    db.titles[9] = ""
    db.merged[3] = 1
    return db


def test_classify_each_outcome():
    db = _hand_db()
    assert he.classify(2, 1, db) is he.Outcome.WRONG_NAMED
    assert he.classify(4, 1, db) is he.Outcome.WRONG_UNNAMED
    assert he.classify(9, 1, db) is he.Outcome.NEW
    assert he.classify(0, 1, db) is he.Outcome.STUCK
    assert he.classify(1, 1, db) is he.Outcome.CORRECT
    assert he.classify(1, 3, db) is he.Outcome.CORRECT  # original merged into 1
    db.created.add(1)
    assert he.classify(1, 1, db) is he.Outcome.CORRECT  # CORRECT wins over NEW


def test_orphan_cluster_ids_never_held_out():
    dump = _tight_dump()
    orphan = 99
    dump.cluster_id[:30] = orphan  # A's faces lose their cluster row
    dump.cluster_ids = np.array([2, 3], dtype=np.int64)
    dump.cluster_titles = np.array(["B", "C"])
    held = he.draw_holdout(dump, 0.5, np.random.default_rng(0))
    assert len(held) > 0
    assert not (dump.cluster_id[held] == orphan).any()


def test_draw_holdout_skips_faces_failing_size_filter():
    dump = _tight_dump()
    dump.box[0] = (0.1, 0.1, 0.0, 0.0)
    for seed in range(5):
        held = he.draw_holdout(dump, 1.0, np.random.default_rng(seed))
        assert len(held) > 0
        assert 0 not in held


def test_resolve_people_drops_duplicates():
    assert he.resolve_people(_tight_dump(), "A,B,A") == ["A", "B"]


def _titled_db():
    dump = _tight_dump(count=2)
    cid = dump.cluster_id.copy()
    thr = np.array([0.5, 0, 0.5, 0, 0, 0], dtype=np.float32)
    db = he.MemoryDB(dump, cid, thr)
    db.titles = {1: "", 2: "", 3: "T"}
    return db


def test_memory_merge_refusals_change_nothing():
    for src, dst in ((3, 1), (7, 1), (1, 7)):
        db = _titled_db()
        before = db.cluster_id.copy(), dict(db.titles)
        assert db.merge_face_clusters("u", src, dst) is False
        assert (db.cluster_id == before[0]).all()
        assert db.titles == before[1]
        assert db.merged == {}


def test_memory_merge_success_unclusters_removed_faces():
    db = _titled_db()
    assert db.merge_face_clusters("u", 1, 2) is True
    assert db.cluster_id.tolist() == [0, 2, 0, 2, 3, 3]
    assert 1 not in db.titles
    assert db.merged == {1: 2}


def test_tally_unassigned_ignores_small_boxes():
    dump = _tight_dump(count=10)
    small = _make_dump([dump.vector], ["A"], extra=[dump.vector[0], dump.vector[1]])
    small.box[-1] = (0.1, 0.1, 0.0, 0.0)  # fails the size filter
    groups = he.group_by_cluster(small, ["A"])
    final = small.cluster_id.copy()
    final[-2:] = 1
    out = he.tally_unassigned(final, small, groups, ["A"])
    assert out["verified"]["A"] == 1


def _same_distribution_dump():
    rng = np.random.default_rng(5)
    centre = _directions(1, 6)[0]
    return _make_dump([_cloud(centre, 40, LOOSE_NOISE, rng), _cloud(centre, 40, LOOSE_NOISE, rng)],
                      ["A", "B"])


def _tar_001(dump):
    ver = he.verification(dump, ["A", "B"], 0)
    return ver["overall"]["tar_at_far"]["0.01"]["tar"]


def test_tar_low_for_same_distribution_and_full_for_separated():
    assert _tar_001(_same_distribution_dump()) < 0.1
    assert _tar_001(_tight_dump(count=30)) == 1.0


def test_unresolvable_far_is_null():
    ver = he.verification(_tight_dump(count=30), ["A", "B", "C"], 0)
    assert ver["overall"]["tar_at_far"]["0.0001"]["tar"] is None


def _write_npz(path, dump):
    np.savez(path, det_id=dump.det_id, file_id=dump.file_id, box=dump.box,
             cluster_id=dump.cluster_id, threshold=dump.threshold, vector=dump.vector,
             cluster_ids=dump.cluster_ids, cluster_titles=dump.cluster_titles)


def test_main_writes_json_with_holdout(tmp_path):
    npz = tmp_path / "dump.npz"
    out = tmp_path / "out.json"
    _write_npz(npz, _tight_dump(count=20))
    code = he.main([str(npz), "--people", "A,B", "--repeats", "1", "--out", str(out)])
    assert code == 0
    result = json.loads(out.read_text())
    assert len(result["holdout"]["repeats"]) == 1
    assert "grid" not in result
    assert result["parameters"]["seed"] == 0
    assert result["dump"]["detections"] == 60


def test_main_holdout_zero(tmp_path):
    npz = tmp_path / "dump.npz"
    out = tmp_path / "out.json"
    _write_npz(npz, _tight_dump(count=20))
    code = he.main([str(npz), "--people", "A", "--holdout", "0", "--repeats", "1", "--out", str(out)])
    assert code == 0
    run = json.loads(out.read_text())["holdout"]["repeats"][0]
    assert run["holdout"] == {}
    assert run["held_out"] == 0


def test_main_unknown_title_fails(tmp_path):
    npz = tmp_path / "dump.npz"
    _write_npz(npz, _tight_dump(count=20))
    code = he.main([str(npz), "--people", "Nobody", "--out", str(tmp_path / "x.json")])
    assert code != 0
    assert not (tmp_path / "x.json").exists()
