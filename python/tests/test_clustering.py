"""Tests for semi-supervised face clustering."""

import numpy as np
import pytest

from clustering import (
    MERGE_MAX_MEDIAN_DISTANCE,
    NEIGHBOUR_MAX_DISTANCE,
    UNRECOGNISABLE_FACE,
    _calculate_centroid,
    _distances,
    _euclidean_distance,
    _neighbour_targets,
    _unrecognisable,
    cluster_all_users,
    cluster_user_faces,
    find_duplicate_clusters,
)
from db import DB

SEED = 7
SEEDS = range(5)
REMOVED_THRESHOLD = 0.5
BIG_CLUSTER_FACES = 100
SHARED_PHOTO_COUNT = 10  # 10% of 100, above MERGE_MAX_SHARED_PHOTOS
CHUNK_SMALL = 4
CHUNK_FRESH_FACES = 20
MANY_CLUSTERS = 40
FACES_PER_CLUSTER = 6
SMALL_HALF = 3
UNKNOWN_CLUSTER_ID = 999
UNKNOWN_CLUSTER_FACES = 10
SHARED_PHOTOS_START = 5000
FAR_ANGLE = 2.0  # radians; chord 1.68 > NEIGHBOUR_MAX_DISTANCE
NEAR_ANGLE = 0.5  # radians; chord 0.49
PERSON_FACES = 20
UNRECOGNISABLE_FACES = 5
STRANGERS = 6  # different people, pairwise distance ~1.41
UNRECOGNISABLE_NOISE = 0.6  # noise norm on the unit anchor: cosine to it 0.86, pairwise distance 0.73
WIDE_NOISE = 0.0547  # per component: noise norm 1.24, pairwise distance ~1.1 (one person, wide)
FRESH_START = 5000


@pytest.fixture
def sqlite_config():
    return {
        "dbtype": "sqlite3",
        "dbhost": "",
        "dbuser": "",
        "dbpassword": "",
        "dbname": ":memory:",
        "dbtableprefix": "oc_",
        "datadirectory": "/tmp/data",
    }


@pytest.fixture
def db(sqlite_config):
    d = DB(sqlite_config)
    d.create_face_detections_table()
    d.create_face_clusters_table()
    yield d
    d.close()


def _make_embedding(cluster_center, noise_scale=0.02):
    """Generate a random embedding near a cluster center."""
    vec = cluster_center + np.random.randn(512).astype(np.float32) * noise_scale
    vec /= np.linalg.norm(vec)
    return vec


def _insert_faces(db, user_id, embeddings, file_id_start=1000):
    """Insert face detections with given embeddings, return face IDs."""
    ids = []
    for i, emb in enumerate(embeddings):
        face = {
            "x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4,
            "vector": emb.tolist(),
        }
        fid = db.insert_face_detection(
            file_id=file_id_start + i, user_id=user_id, face=face,
        )
        ids.append(fid)
    return ids


class TestClusterUserFaces:
    def test_empty_user(self, db):
        """User with no faces should return zeros."""
        stats = cluster_user_faces(db, "nobody")
        assert stats["n_faces"] == 0
        assert stats["n_clusters"] == 0

    def test_no_fresh_detections(self, db):
        """If all detections are already clustered, skip clustering."""
        np.random.seed(42)
        center = np.random.randn(512).astype(np.float32)
        center /= np.linalg.norm(center)
        embeddings = [_make_embedding(center, noise_scale=0.02) for _ in range(10)]
        _insert_faces(db, "alice", embeddings)

        # First clustering: assigns to clusters
        stats1 = cluster_user_faces(db, "alice")
        assert stats1["n_assigned"] > 0

        # Second clustering: no fresh detections, should skip
        stats2 = cluster_user_faces(db, "alice")
        assert stats2["n_assigned"] == 0

    def test_creates_cluster_rows(self, db):
        """Clustering should create rows in recognize_face_clusters."""
        np.random.seed(42)
        center = np.random.randn(512).astype(np.float32)
        center /= np.linalg.norm(center)
        embeddings = [_make_embedding(center, noise_scale=0.02) for _ in range(10)]
        _insert_faces(db, "alice", embeddings)

        cluster_user_faces(db, "alice")

        clusters = db.get_face_clusters_for_user("alice")
        assert len(clusters) >= 1

    def test_cluster_ids_reference_cluster_table(self, db):
        """Detection cluster_ids should reference actual face_clusters rows."""
        np.random.seed(42)
        center = np.random.randn(512).astype(np.float32)
        center /= np.linalg.norm(center)
        embeddings = [_make_embedding(center, noise_scale=0.02) for _ in range(10)]
        _insert_faces(db, "alice", embeddings)

        cluster_user_faces(db, "alice")

        faces = db.get_face_detections_for_user("alice")
        clusters = db.get_face_clusters_for_user("alice")
        cluster_ids = {c["id"] for c in clusters}

        for f in faces:
            if f["cluster_id"] is not None:
                assert f["cluster_id"] in cluster_ids, (
                    f"Detection {f['id']} has cluster_id={f['cluster_id']} "
                    f"not in clusters table: {cluster_ids}"
                )

    def test_two_clusters(self, db):
        """Two well-separated groups should form two clusters."""
        np.random.seed(42)
        center_a = np.random.randn(512).astype(np.float32)
        center_a /= np.linalg.norm(center_a)
        center_b = -center_a

        embs_a = [_make_embedding(center_a, noise_scale=0.02) for _ in range(10)]
        embs_b = [_make_embedding(center_b, noise_scale=0.02) for _ in range(10)]
        _insert_faces(db, "alice", embs_a, file_id_start=1000)
        _insert_faces(db, "alice", embs_b, file_id_start=2000)

        stats = cluster_user_faces(db, "alice")
        assert stats["n_clusters"] >= 2

    def test_preserves_existing_clusters(self, db):
        """New detections near an existing cluster should join it, not create a new one."""
        np.random.seed(42)
        center = np.random.randn(512).astype(np.float32)
        center /= np.linalg.norm(center)

        # First batch: 10 faces → creates a cluster
        embs1 = [_make_embedding(center, noise_scale=0.02) for _ in range(10)]
        _insert_faces(db, "alice", embs1, file_id_start=1000)
        stats1 = cluster_user_faces(db, "alice")
        n_clusters_1 = stats1["n_clusters"]

        # Second batch: 5 more faces near same center
        embs2 = [_make_embedding(center, noise_scale=0.02) for _ in range(5)]
        _insert_faces(db, "alice", embs2, file_id_start=2000)
        stats2 = cluster_user_faces(db, "alice")

        # Should not create additional clusters for the same person
        assert stats2["n_clusters"] == n_clusters_1
        assert stats2["n_assigned"] > 0

    def test_respects_threshold(self, db):
        """Detections with threshold set should not be assigned if too far."""
        np.random.seed(42)
        center = np.random.randn(512).astype(np.float32)
        center /= np.linalg.norm(center)

        # Create faces and cluster them
        embs = [_make_embedding(center, noise_scale=0.02) for _ in range(10)]
        ids = _insert_faces(db, "alice", embs, file_id_start=1000)
        cluster_user_faces(db, "alice")

        # Now simulate user removing a face: set threshold very low so it
        # should be blocked from re-clustering
        t = db._table("recognize_face_detections")
        db._execute(
            f"UPDATE {t} SET cluster_id = NULL, threshold = 0.001 WHERE id = {db._ph()}",
            (ids[0],),
        )
        db._commit()

        # Re-cluster — the face with threshold should NOT be re-assigned
        # (its distance to any centroid will be > 0.001)
        cluster_user_faces(db, "alice")
        face = [f for f in db.get_face_detections_for_user("alice") if f["id"] == ids[0]]
        assert len(face) == 1
        assert face[0]["cluster_id"] is None, "Face with tiny threshold should stay unassigned"


class TestClusterAllUsers:
    def test_multiple_users(self, db):
        """Cluster faces for multiple users independently."""
        np.random.seed(42)
        center_a = np.random.randn(512).astype(np.float32)
        center_a /= np.linalg.norm(center_a)
        center_b = np.random.randn(512).astype(np.float32)
        center_b /= np.linalg.norm(center_b)

        _insert_faces(db, "alice", [_make_embedding(center_a) for _ in range(10)], 1000)
        _insert_faces(db, "bob", [_make_embedding(center_b) for _ in range(10)], 2000)

        results = cluster_all_users(db, user_ids=["alice", "bob"])

        assert "alice" in results
        assert "bob" in results
        assert results["alice"]["n_faces"] > 0
        assert results["bob"]["n_faces"] > 0

    def test_error_handling(self, db):
        """Errors for one user shouldn't affect others."""
        np.random.seed(42)
        center = np.random.randn(512).astype(np.float32)
        center /= np.linalg.norm(center)
        _insert_faces(db, "alice", [_make_embedding(center) for _ in range(10)])

        results = cluster_all_users(db, user_ids=["alice", "nobody"])

        assert "alice" in results
        assert results["alice"]["n_faces"] > 0
        assert "nobody" in results
        assert results["nobody"]["n_faces"] == 0


class TestClusterRegressions:
    def test_assigned_rejected_row_not_reassigned(self, db):
        """A clustered row carrying threshold > 0 must not be re-assigned or counted."""
        np.random.seed(42)
        center = np.random.randn(512).astype(np.float32)
        center /= np.linalg.norm(center)
        embs = [_make_embedding(center, noise_scale=0.02) for _ in range(10)]
        ids = _insert_faces(db, "alice", embs, file_id_start=1000)
        cluster_user_faces(db, "alice")

        t = db._table("recognize_face_detections")
        # Permissive threshold: the threshold check alone would let it through
        db._execute(f"UPDATE {t} SET threshold = 1.5 WHERE id = {db._ph()}", (ids[0],))
        db._commit()
        # One genuinely fresh face, so clustering actually runs
        _insert_faces(db, "alice", [_make_embedding(center, noise_scale=0.02)], file_id_start=5000)

        stats = cluster_user_faces(db, "alice")
        assert stats["n_assigned"] == 1, "only the fresh face may be assigned"

    def test_redetected_vectors_never_move_clustered_rows(self, db):
        """tools/redetect_rotated.py rewrites vectors of clustered rows in place: even when a
        new vector sits on another person's cluster, the row keeps its cluster (and its name)."""
        np.random.seed(7)
        ca, cb = (v / np.linalg.norm(v) for v in np.random.randn(2, 512).astype(np.float32))
        ids_a = _insert_faces(db, "alice", [_make_embedding(ca) for _ in range(10)], file_id_start=1000)
        ids_b = _insert_faces(db, "alice", [_make_embedding(cb) for _ in range(10)], file_id_start=2000)
        cluster_user_faces(db, "alice")
        before = {d["id"]: d["cluster_id"] for d in db.get_face_detections_for_user("alice")}
        assert before[ids_a[0]] != before[ids_b[0]]
        t = db._table("recognize_face_clusters")
        db._execute(f"UPDATE {t} SET title = 'Tom' WHERE id = {db._ph()}", (before[ids_a[0]],))
        rows = {d["id"]: d for d in db.get_face_detections_for_user("alice")}
        for i in ids_a[:4]:
            assert db.update_face_detection_box(rows[i], {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4,
                                                          "vector": _make_embedding(cb).tolist()}) == 1
        db.commit()
        new = _insert_faces(db, "alice", [_make_embedding(cb) for _ in range(5)], file_id_start=3000)

        cluster_user_faces(db, "alice")
        after = {d["id"]: d["cluster_id"] for d in db.get_face_detections_for_user("alice")}
        assert {i: after[i] for i in before} == before
        assert all(after[i] == before[ids_b[0]] for i in new)
        titles = {c["id"]: c["title"] for c in db.get_face_clusters_for_user("alice")}
        assert titles[before[ids_a[0]]] == "Tom"

    def test_php_removed_face_not_put_back(self, db):
        """Face removed PHP-style (threshold = distance to old centroid incl. itself)."""
        np.random.seed(42)
        center = np.random.randn(512).astype(np.float32)
        center /= np.linalg.norm(center)
        embs = [_make_embedding(center, noise_scale=0.02) for _ in range(10)]
        ids = _insert_faces(db, "alice", embs, file_id_start=1000)
        cluster_user_faces(db, "alice")

        old_centroid = _calculate_centroid(embs)
        removed_threshold = _euclidean_distance(old_centroid, embs[0])
        t = db._table("recognize_face_detections")
        db._execute(
            f"UPDATE {t} SET cluster_id = NULL, threshold = {db._ph()} WHERE id = {db._ph()}",
            (removed_threshold, ids[0]),
        )
        db._commit()
        # Fresh faces near the removed one pull the new group's centroid towards it
        near = [_make_embedding(embs[0], noise_scale=0.02) for _ in range(5)]
        _insert_faces(db, "alice", near, file_id_start=3000)

        cluster_user_faces(db, "alice")
        face = [f for f in db.get_face_detections_for_user("alice") if f["id"] == ids[0]]
        assert face[0]["cluster_id"] is None, "removed face must not return to its old cluster"


class TestClusterAllUsersState:
    def test_unchanged_user_is_skipped(self, db):
        np.random.seed(42)
        center = np.random.randn(512).astype(np.float32)
        center /= np.linalg.norm(center)
        _insert_faces(db, "alice", [_make_embedding(center) for _ in range(10)], 1000)
        state = {}

        first = cluster_all_users(db, user_ids=["alice"], state=state)
        assert "alice" in first
        # The first run assigned rows, which changes the set: one settling run
        second = cluster_all_users(db, user_ids=["alice"], state=state)
        assert "alice" in second
        third = cluster_all_users(db, user_ids=["alice"], state=state)
        assert "alice" not in third, "unchanged user must be skipped"

        _insert_faces(db, "alice", [_make_embedding(center)], file_id_start=9000)
        fourth = cluster_all_users(db, user_ids=["alice"], state=state)
        assert "alice" in fourth, "new unclustered detection must trigger a run"
        assert "error" not in fourth["alice"]


class TestSkipRaceAndLazyCluster:
    def test_change_during_run_is_not_skipped(self, db, monkeypatch):
        import clustering as clustering_mod

        np.random.seed(42)
        center = np.random.randn(512).astype(np.float32)
        center /= np.linalg.norm(center)
        ids = _insert_faces(db, "alice", [_make_embedding(center) for _ in range(10)], 1000)
        cluster_user_faces(db, "alice")
        t = db._table("recognize_face_detections")

        real = clustering_mod.cluster_user_faces
        calls = []

        def run_then_unassign(db_, user_id):
            out = real(db_, user_id)
            if not calls:  # a removal landing mid-run, on the first run only
                db_._execute(f"UPDATE {t} SET cluster_id = NULL WHERE id = {db_._ph()}", (ids[0],))
                db_._commit()
            calls.append(user_id)
            return out

        monkeypatch.setattr(clustering_mod, "cluster_user_faces", run_then_unassign)
        state = {}
        assert "alice" in cluster_all_users(db, user_ids=["alice"], state=state)
        assert "alice" in cluster_all_users(db, user_ids=["alice"], state=state), \
            "change made during the previous run must not be skipped"
        # The run that re-assigned the row changed the set again: one settling run
        assert "alice" in cluster_all_users(db, user_ids=["alice"], state=state)
        assert "alice" not in cluster_all_users(db, user_ids=["alice"], state=state), \
            "settled user must be skipped"


class TestLazyClusterCreation:
    def test_all_rejected_group_creates_no_cluster(self, db):
        np.random.seed(7)
        center = np.random.randn(512).astype(np.float32)
        center /= np.linalg.norm(center)
        _insert_faces(db, "alice", [_make_embedding(center) for _ in range(10)], 1000)
        t = db._table("recognize_face_detections")
        db._execute(f"UPDATE {t} SET threshold = 0.001 WHERE user_id = {db._ph()}", ("alice",))
        db._commit()

        stats = cluster_user_faces(db, "alice")
        assert stats["n_assigned"] == 0
        assert db.get_face_clusters_for_user("alice") == []


def _person(seed):
    rng = np.random.default_rng(seed)
    center = rng.standard_normal(512).astype(np.float32)
    return center / np.linalg.norm(center)


def _cluster_of(db, user_id, center, n, file_start, title=""):
    """Create a cluster row holding n new faces of the person; return its id."""
    ids = _insert_faces(db, user_id, [_make_embedding(center) for _ in range(n)], file_start)
    cid = db.create_face_cluster(user_id, title)
    db.update_face_clusters(ids, [cid] * n)
    return cid


def _new_db(config):
    d = DB(config)
    d.create_face_detections_table()
    d.create_face_clusters_table()
    return d


def _set_threshold(db, detection_id, value):
    t = db._table("recognize_face_detections")
    db._execute(f"UPDATE {t} SET threshold = {db._ph()} WHERE id = {db._ph()}", (value, detection_id))


def _circle_vectors(angles):
    """512-dim unit vectors on the circle spanned by the first two coordinates."""
    out = np.zeros((len(angles), 512), dtype=np.float32)
    out[:, 0], out[:, 1] = np.cos(angles), np.sin(angles)
    return out


def _cluster_from(db, user_id, vectors, file_start, title=""):
    ids = _insert_faces(db, user_id, list(vectors), file_start)
    cid = db.create_face_cluster(user_id, title)
    db.update_face_clusters(ids, [cid] * len(ids))
    return cid, ids


def _cluster_ids(db, user_id):
    return {d["id"]: d["cluster_id"] for d in db.get_face_detections_for_user(user_id)}


def _angle_vectors(angles):
    return np.array([[np.cos(a), np.sin(a), 0.0] for a in angles], dtype=np.float32)


class TestNeighbourAssignment:
    def test_many_clusters(self, db):
        np.random.seed(SEED)
        centers = [_person(i) for i in range(MANY_CLUSTERS)]
        cids = [_cluster_of(db, "u", c, FACES_PER_CLUSTER, i * 100) for i, c in enumerate(centers)]
        fresh = [_insert_faces(db, "u", [_make_embedding(c)], 90000 + i)[0] for i, c in enumerate(centers)]
        stats = cluster_user_faces(db, "u")
        assert stats["n_new_clusters"] == 0
        assert len(db.get_face_clusters_for_user("u")) == MANY_CLUSTERS
        by_id = _cluster_ids(db, "u")
        assert [by_id[f] for f in fresh] == cids

    def test_split_neighbours_not_assigned(self):
        ref = _angle_vectors([0.1, 0.3, 0.35, -0.2, -0.25])
        ref_clusters = np.array([1, 1, 1, 2, 2], dtype=np.int64)
        assert _neighbour_targets(_angle_vectors([0.0]), ref, ref_clusters).tolist() == [0]

    def test_distance_limit_and_single_face_cluster(self):
        ref = _angle_vectors([0.0])
        ref_clusters = np.array([5], dtype=np.int64)
        assert _neighbour_targets(_angle_vectors([FAR_ANGLE]), ref, ref_clusters).tolist() == [0]
        assert 2 * np.sin(NEAR_ANGLE / 2) <= NEIGHBOUR_MAX_DISTANCE
        assert _neighbour_targets(_angle_vectors([NEAR_ANGLE]), ref, ref_clusters).tolist() == [5]

    def test_unseen_person_forms_one_cluster(self, db):
        np.random.seed(SEED)
        _cluster_of(db, "u", _person(1), UNKNOWN_CLUSTER_FACES, 0)
        other = _person(2)
        ids = _insert_faces(db, "u", [_make_embedding(other) for _ in range(2)], 500)
        stats = cluster_user_faces(db, "u")
        assert stats["n_new_clusters"] == 1
        by_id = _cluster_ids(db, "u")
        assert by_id[ids[0]] == by_id[ids[1]] is not None

    def test_unknown_cluster_ids_are_not_reference(self, db):
        np.random.seed(SEED)
        _cluster_of(db, "u", _person(1), UNKNOWN_CLUSTER_FACES, 0)
        center = _person(2)
        ghosts = _insert_faces(db, "u", [_make_embedding(center) for _ in range(UNKNOWN_CLUSTER_FACES)], 500)
        db.update_face_clusters(ghosts, [UNKNOWN_CLUSTER_ID] * len(ghosts))
        fresh = _insert_faces(db, "u", [_make_embedding(center)], 900)[0]
        cluster_user_faces(db, "u")
        assert _cluster_ids(db, "u")[fresh] is None


class TestDuplicateMerge:
    def _split_person(self, db, title_big="", title_small="", small_start=0):
        center = _person(3)
        big = _cluster_of(db, "u", center, FACES_PER_CLUSTER, 0, title_big)
        small = _cluster_of(db, "u", center, SMALL_HALF, small_start, title_small)
        fresh = _insert_faces(db, "u", [_make_embedding(center)], 700)[0]
        return big, small, fresh

    def test_split_person_merges_into_larger(self, sqlite_config):
        for seed in SEEDS:
            np.random.seed(seed)
            db = _new_db(sqlite_config)
            big, _small, _fresh = self._split_person(db, small_start=100)
            stats = cluster_user_faces(db, "u")
            assert stats["n_merged"] == 1
            assert set(_cluster_ids(db, "u").values()) == {big}
            assert [c["id"] for c in db.get_face_clusters_for_user("u")] == [big]
            db.close()

    def test_merge_keeps_title(self, sqlite_config):
        for seed in SEEDS:
            np.random.seed(seed)
            db = _new_db(sqlite_config)
            _big, small, _fresh = self._split_person(db, title_small="Bob", small_start=100)
            cluster_user_faces(db, "u")
            assert set(_cluster_ids(db, "u").values()) == {small}
            assert [c["title"] for c in db.get_face_clusters_for_user("u")] == ["Bob"]
            db.close()

    def test_titled_clusters_never_merge(self, db):
        np.random.seed(SEED)
        self._split_person(db, title_big="Ann", title_small="Bob", small_start=100)
        stats = cluster_user_faces(db, "u")
        assert stats["n_merged"] == 0
        assert len(db.get_face_clusters_for_user("u")) == 2

    def test_shared_photos_do_not_merge(self, db):
        np.random.seed(SEED)
        center = _person(3)
        _cluster_of(db, "u", center, FACES_PER_CLUSTER, SHARED_PHOTOS_START)
        _cluster_of(db, "u", center, FACES_PER_CLUSTER, SHARED_PHOTOS_START)
        _insert_faces(db, "u", [_make_embedding(center)], 700)
        stats = cluster_user_faces(db, "u")
        assert stats["n_merged"] == 0
        assert len(db.get_face_clusters_for_user("u")) == 2

    def test_db_merge_is_scoped_to_user(self, db):
        np.random.seed(SEED)
        center = _person(4)
        a_src = _cluster_of(db, "alice", center, SMALL_HALF, 0)
        a_dst = _cluster_of(db, "alice", center, SMALL_HALF, 100)
        b_ids = _insert_faces(db, "bob", [_make_embedding(center)], 200)
        db.update_face_clusters(b_ids, [a_src])
        assert db.merge_face_clusters("bob", a_src, a_dst) is False
        assert a_src in {c["id"] for c in db.get_face_clusters_for_user("alice")}
        assert set(_cluster_ids(db, "alice").values()) == {a_src, a_dst}
        db.merge_face_clusters("alice", a_src, a_dst)
        db.commit()
        assert set(_cluster_ids(db, "alice").values()) == {a_dst}
        assert _cluster_ids(db, "bob") == {b_ids[0]: a_src}
        assert [c["id"] for c in db.get_face_clusters_for_user("alice")] == [a_dst]


class TestReviewRound1:
    def test_removed_face_does_not_return_through_merge(self, db):
        a, _ = _cluster_from(db, "u", _circle_vectors(np.linspace(-0.3, 0.3, 10)), 0, "Ann")
        _cluster_from(db, "u", _circle_vectors(np.linspace(1.0, 1.4, 10)), 100)
        fresh = _insert_faces(db, "u", list(_circle_vectors([0.65, 0.64, 0.66])), 500)
        _set_threshold(db, fresh[0], REMOVED_THRESHOLD)
        cluster_user_faces(db, "u")
        assert _cluster_ids(db, "u")[fresh[0]] != a

    def test_db_merge_unclusters_removed_faces(self, db):
        src, src_ids = _cluster_from(db, "u", _circle_vectors([0.0, 0.1]), 0)
        dst, dst_ids = _cluster_from(db, "u", _circle_vectors([0.0, 0.1]), 100)
        _set_threshold(db, src_ids[0], REMOVED_THRESHOLD)
        _set_threshold(db, dst_ids[0], REMOVED_THRESHOLD)
        assert db.merge_face_clusters("u", src, dst) is True
        by_id = _cluster_ids(db, "u")
        assert by_id[src_ids[0]] is None and by_id[dst_ids[0]] is None
        assert by_id[src_ids[1]] == dst and by_id[dst_ids[1]] == dst
        assert [c["id"] for c in db.get_face_clusters_for_user("u")] == [dst]

    def test_db_merge_refused(self, db):
        titled, _ = _cluster_from(db, "u", _circle_vectors([0.0]), 0, "Ann")
        plain, _ = _cluster_from(db, "u", _circle_vectors([0.0]), 100)
        before = _cluster_ids(db, "u")
        missing = plain + titled + 1
        assert db.merge_face_clusters("u", titled, plain) is False
        assert db.merge_face_clusters("u", missing, plain) is False
        assert db.merge_face_clusters("u", plain, missing) is False
        assert _cluster_ids(db, "u") == before
        assert len(db.get_face_clusters_for_user("u")) == 2

    def test_merge_before_assign(self, db, monkeypatch):
        np.random.seed(SEED)
        center = _person(3)
        _cluster_of(db, "u", center, FACES_PER_CLUSTER, 0)
        _cluster_of(db, "u", center, SMALL_HALF, 100)
        fresh = _insert_faces(db, "u", [_make_embedding(center) for _ in range(3)], 700)
        calls = []
        merge, assign = db.merge_face_clusters, db.assign_detection_to_cluster
        monkeypatch.setattr(db, "merge_face_clusters", lambda *a: calls.append("merge") or merge(*a))
        monkeypatch.setattr(db, "assign_detection_to_cluster", lambda *a: calls.append("assign") or assign(*a))
        cluster_user_faces(db, "u")
        assert calls[0] == "merge"
        assert len(set(_cluster_ids(db, "u").values())) == 1
        assert all(_cluster_ids(db, "u")[f] is not None for f in fresh)

    def test_need_is_limited_by_cluster_size(self):
        ref = _angle_vectors([0.0, 1.0, 1.1, 2.0, 2.1, 2.2])
        ref_clusters = np.array([1, 2, 2, 2, 2, 2], dtype=np.int64)
        fresh = _angle_vectors([-0.4, 0.9])
        assert _neighbour_targets(fresh, ref, ref_clusters).tolist() == [1, 0]

    def test_one_merge_per_cluster_per_round(self):
        vectors = _circle_vectors([0.0, 0.4, 0.9])
        clusters = np.array([1, 2, 3], dtype=np.int64)
        files = np.array([10, 20, 30], dtype=np.int64)
        merges = find_duplicate_clusters(vectors, clusters, files, set(), np.random.default_rng(0))
        assert len(merges) == 1
        src, dst, distance = merges[0]
        assert (src, dst) == (2, 1)
        assert distance == pytest.approx(2 * np.sin(0.2), abs=1e-4)

    def test_chunking_matches_unchunked(self, monkeypatch):
        rng = np.random.default_rng(SEED)
        ref = _circle_vectors(np.sort(rng.uniform(0, 1.5, 30)))
        ref_clusters = np.repeat(np.arange(1, 7), 5).astype(np.int64)
        fresh = _circle_vectors(rng.uniform(0, 1.5, CHUNK_FRESH_FACES))
        expected = _neighbour_targets(fresh, ref, ref_clusters)
        monkeypatch.setattr("clustering.NEIGHBOUR_CHUNK", CHUNK_SMALL)
        assert _neighbour_targets(fresh, ref, ref_clusters).tolist() == expected.tolist()

    def test_shared_photos_counted_on_whole_clusters(self):
        for seed in SEEDS:
            np.random.seed(seed)
            center = _person(seed)
            vectors = np.array([_make_embedding(center) for _ in range(2 * BIG_CLUSTER_FACES)])
            clusters = np.repeat([1, 2], BIG_CLUSTER_FACES).astype(np.int64)
            files = np.concatenate([
                np.arange(BIG_CLUSTER_FACES),
                np.arange(BIG_CLUSTER_FACES - SHARED_PHOTO_COUNT, 2 * BIG_CLUSTER_FACES - SHARED_PHOTO_COUNT),
            ]).astype(np.int64)
            merges = find_duplicate_clusters(vectors, clusters, files, set(), np.random.default_rng(seed))
            assert merges == []


def _unrecognisable_faces(n, seed):
    """n unit vectors near UNRECOGNISABLE_FACE, close enough to each other to form a DBSCAN group."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, 512)).astype(np.float32)
    noise *= UNRECOGNISABLE_NOISE / np.linalg.norm(noise, axis=1, keepdims=True)
    vectors = UNRECOGNISABLE_FACE + noise
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _person_faces(seed, n, noise_scale=0.02):
    return np.array([_make_embedding(_person(seed), noise_scale) for _ in range(n)])


class TestUnrecognisableFaces:
    def test_flags_only_unrecognisable(self):
        assert _unrecognisable(_unrecognisable_faces(UNRECOGNISABLE_FACES, SEED)).all()
        assert not _unrecognisable(np.array([_person(s) for s in SEEDS])).any()

    def test_leave_untitled_cluster(self, db):
        vectors = np.concatenate([_person_faces(SEED, PERSON_FACES), _unrecognisable_faces(UNRECOGNISABLE_FACES, SEED)])
        cid, ids = _cluster_from(db, "alice", vectors, 1000)
        stats = cluster_user_faces(db, "alice")
        got = _cluster_ids(db, "alice")
        assert [got[i] for i in ids[:PERSON_FACES]] == [cid] * PERSON_FACES
        assert [got[i] for i in ids[PERSON_FACES:]] == [None] * UNRECOGNISABLE_FACES
        assert stats["n_evicted"] == UNRECOGNISABLE_FACES

    def test_wide_person_cluster_is_not_dissolved(self, db):
        person = _person_faces(SEED, PERSON_FACES, WIDE_NOISE)
        pairs = np.triu_indices(PERSON_FACES, 1)
        assert np.median(_distances(person, person)[pairs]) > MERGE_MAX_MEDIAN_DISTANCE
        cid, ids = _cluster_from(db, "alice", np.concatenate([person, _unrecognisable_faces(UNRECOGNISABLE_FACES, SEED)]), 1000)
        cluster_user_faces(db, "alice")
        got = _cluster_ids(db, "alice")
        assert [got[i] for i in ids] == [cid] * PERSON_FACES + [None] * UNRECOGNISABLE_FACES

    def test_cluster_held_by_unrecognisable_faces_is_dissolved(self, db):
        strangers = np.array([_make_embedding(_person(s)) for s in range(STRANGERS)])
        _cluster_from(db, "alice", np.concatenate([_unrecognisable_faces(UNRECOGNISABLE_FACES, SEED), strangers]), 1000)
        stats = cluster_user_faces(db, "alice")
        assert db.get_face_clusters_for_user("alice") == []
        assert set(_cluster_ids(db, "alice").values()) == {None}
        assert stats["n_clusters"] == 0

    def test_titled_cluster_kept_and_joined_by_no_unrecognisable_face(self, db):
        vectors = np.concatenate([_person_faces(SEED, PERSON_FACES), _unrecognisable_faces(UNRECOGNISABLE_FACES, SEED)])
        cid, ids = _cluster_from(db, "alice", vectors, 1000, title="Alice")
        fresh = _insert_faces(db, "alice", list(_unrecognisable_faces(1, SEED + 1)), FRESH_START)
        cluster_user_faces(db, "alice")
        got = _cluster_ids(db, "alice")
        assert [got[i] for i in ids] == [cid] * len(ids)
        assert got[fresh[0]] is None

    def test_unrecognisable_fresh_faces_form_no_cluster(self, db):
        faces = list(_person_faces(SEED, PERSON_FACES)) + list(_unrecognisable_faces(UNRECOGNISABLE_FACES, SEED))
        ids = _insert_faces(db, "alice", faces, 1000)
        cluster_user_faces(db, "alice")
        got = _cluster_ids(db, "alice")
        assert len(db.get_face_clusters_for_user("alice")) == 1
        assert len({got[i] for i in ids[:PERSON_FACES]}) == 1
        assert [got[i] for i in ids[PERSON_FACES:]] == [None] * UNRECOGNISABLE_FACES

    def test_db_dissolve_refused_for_titled_or_other_user(self, db):
        titled, titled_ids = _cluster_from(db, "alice", _person_faces(SEED, SMALL_HALF), 1000, title="Alice")
        plain, plain_ids = _cluster_from(db, "alice", _person_faces(SEED + 1, SMALL_HALF), 2000)
        assert not db.dissolve_face_cluster("alice", titled)
        assert not db.dissolve_face_cluster("bob", plain)
        assert db.dissolve_face_cluster("alice", plain)
        db.commit()
        got = _cluster_ids(db, "alice")
        assert [got[i] for i in titled_ids + plain_ids] == [titled] * SMALL_HALF + [None] * SMALL_HALF
        assert [c["id"] for c in db.get_face_clusters_for_user("alice")] == [titled]

    def test_db_unassign_is_scoped_to_user(self, db):
        cid, ids = _cluster_from(db, "alice", _person_faces(SEED, SMALL_HALF), 1000)
        assert db.unassign_face_detections("bob", ids) == 0
        assert db.unassign_face_detections("alice", []) == 0
        assert db.unassign_face_detections("alice", ids[:1]) == 1
        db.commit()
        got = _cluster_ids(db, "alice")
        assert [got[i] for i in ids] == [None] + [cid] * (SMALL_HALF - 1)
