"""Semi-supervised face clustering: nearest-neighbour assignment, then duplicate merge.

Groups face detections by visual similarity using their 512-dim embeddings.
Runs per-user: each user's faces are clustered independently.

Flow of cluster_user_faces:
  1. Load the user's clusters, every clustered face (reference) and the
     unclustered ("fresh", incl. user-rejected) faces.
  2. Unrecognisable faces (no usable identity: their embedding lies near the
     model's embedding of a featureless crop) are never clustered: they leave
     untitled clusters, an untitled cluster whose other faces are not one
     person is dissolved, and they are neither reference nor fresh faces.
  3. A fresh face joins an existing cluster when its nearest reference faces
     agree on that cluster and all lie within NEIGHBOUR_MAX_DISTANCE.
  4. Fresh faces left over are grouped by two-pass clustering (DBSCAN, then
     agglomerative on micro-cluster centroids) into new clusters.
  5. Duplicate clusters (same person split in two) are merged, titled clusters
     being kept; two titled clusters never merge.
  6. Per-detection thresholds (negative feedback from user removals) are
     respected in steps 3 and 4.

This preserves user work (renames, merges, manual assignments) while still
discovering new clusters from fresh detections.
"""

import json
import logging
import os
import time
import traceback
from typing import NamedTuple

import numpy as np

log = logging.getLogger(__name__)

# Two-pass clustering parameters for L2-normalized ArcFace 512-dim embeddings.
# Same-person euclidean distance: ~0.4-0.8; different person: ~1.0+
PASS1_EPS = 0.8       # DBSCAN eps — conservative, high-precision micro-clusters
PASS1_MIN_SAMPLES = 2  # Minimum core point density
PASS2_THRESHOLD = 1.0  # Agglomerative merge threshold on centroids (average linkage)
METRIC = "euclidean"

# Nearest-neighbour assignment, measured on a 42k-face library (hold-out 30%, 2026-12-19):
# K=3, d=1.0 puts 94-98% of held-out faces back in their cluster with <=0.6% in a wrong one.
NEIGHBOUR_K = 3                # nearest clustered faces that must agree
NEIGHBOUR_MAX_DISTANCE = 1.0   # euclidean, unit vectors
NEIGHBOUR_CHUNK = 1024         # query rows per matrix product (memory bound)
# Duplicate merge: median pairwise distance between two clusters' samples. Same library:
# different-named clusters are never below 1.18; halves of one cluster have p95 1.04.
MERGE_MAX_MEDIAN_DISTANCE = 1.05
MERGE_SAMPLE = 60              # faces sampled per cluster
MERGE_CANDIDATES = 5           # nearest centroids compared per cluster
MERGE_MAX_SHARED_PHOTOS = 0.05  # share of the smaller cluster's photos also in the other
MERGE_MAX_ROUNDS = 12          # measured: 7 rounds to converge at 1.05
MERGE_SEED = 0                 # sampling is deterministic

MIN_DATASET_SIZE = 10  # Minimum detections to attempt clustering
MIN_DETECTION_SIZE = 0.03  # Minimum face bbox size (relative)
MIN_LEFTOVER_FACES = 2  # Fewer leftover faces cannot form a new cluster
MIN_MERGE_CLUSTERS = 2  # Fewer clusters cannot hold a duplicate
EMBEDDING_DIM = 512  # ArcFace embedding size
UNIT_SQUARED_DISTANCE = 2.0  # |a-b|^2 = 2 - 2 a.b for unit vectors
# Faces with no usable identity (blur, occlusion, non-faces) embed near one direction, the
# model's embedding of a black crop (written by tools/faces_eval/unrecognisable_face.py).
# Same library: cosine to it is above 0.3 for 79% of the faces of its seven mixed clusters
# and for 8 of 9,349 faces of named clusters; the histogram has its valley at 0.25-0.3.
UNRECOGNISABLE_FACE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "unrecognisable_face.json")
UNRECOGNISABLE_MIN_COS = 0.3   # cosine, unit vectors
MIN_KEPT_FACES = 2             # recognisable faces an untitled cluster needs to stay a cluster
# Median pairwise distance of one person's faces. Same library: at most 1.17 in named clusters,
# at least 1.37 in what is left of a mixed cluster once its unrecognisable faces are out.
ONE_PERSON_MAX_MEDIAN_DISTANCE = 1.2

with open(UNRECOGNISABLE_FACE_PATH) as _f:
    UNRECOGNISABLE_FACE = np.asarray(json.load(_f), dtype=np.float32)  # [512] unit vector


def _calculate_centroid(vectors):
    """Calculate the mean centroid of a set of face vectors.

    Args:
        vectors: list of 512-dim vectors (lists or numpy arrays).

    Returns:
        numpy array [512] centroid, or zero vector if empty.
    """
    if len(vectors) == 0:
        return np.zeros(512, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)


def _euclidean_distance(v1, v2):
    """Euclidean distance between two vectors."""
    return float(np.linalg.norm(np.asarray(v1) - np.asarray(v2)))


def _distances(a, b):
    """Euclidean distances [len(a), len(b)] between rows of unit-vector matrices."""
    sq = UNIT_SQUARED_DISTANCE - UNIT_SQUARED_DISTANCE * (a @ b.T)
    return np.sqrt(np.maximum(sq, 0.0))


def _chunk_targets(chunk, ref, ref_clusters, cluster_ids, sizes, k):
    """Target cluster (0 = none) of each row of chunk, by the nearest-neighbour rule."""
    dist = _distances(chunk, ref)
    near = np.argpartition(dist, k - 1, axis=1)[:, :k]
    nd = np.take_along_axis(dist, near, axis=1)
    order = np.argsort(nd, axis=1)
    nd = np.take_along_axis(nd, order, axis=1)
    nc = ref_clusters[np.take_along_axis(near, order, axis=1)]
    first = nc[:, 0]
    n = sizes[np.searchsorted(cluster_ids, first)]
    need = np.minimum(k, n)
    agree = np.cumsum((nc == first[:, None]) & (nd <= NEIGHBOUR_MAX_DISTANCE), axis=1)
    full = agree[np.arange(len(first)), need - 1] == need
    return np.where(full, first, 0)


def _neighbour_targets(fresh, ref, ref_clusters):
    """Existing cluster each fresh face joins (0 = none).

    The face joins cluster c when its min(NEIGHBOUR_K, size of c) nearest
    reference faces all belong to c and all lie within NEIGHBOUR_MAX_DISTANCE,
    c being the cluster of its nearest reference face.

    Args:
        fresh: [N, 512] float32 unit vectors.
        ref: [M, 512] float32 unit vectors of clustered faces.
        ref_clusters: [M] int64 cluster ids of ref.

    Returns:
        [N] int64 target cluster ids.
    """
    targets = np.zeros(len(fresh), dtype=np.int64)
    if len(ref) == 0:
        return targets
    k = min(NEIGHBOUR_K, len(ref))
    cluster_ids, inverse = np.unique(ref_clusters, return_inverse=True)
    sizes = np.bincount(inverse)
    for start in range(0, len(fresh), NEIGHBOUR_CHUNK):
        stop = start + NEIGHBOUR_CHUNK
        targets[start:stop] = _chunk_targets(
            fresh[start:stop], ref, ref_clusters, cluster_ids, sizes, k,
        )
    return targets


class _ClusterSample(NamedTuple):
    cluster_id: int
    vectors: np.ndarray  # [<=MERGE_SAMPLE, 512]
    centroid: np.ndarray  # normalised mean of vectors
    photos: frozenset  # file ids of the sampled faces
    size: int  # members in the whole cluster


def _sample_clusters(vectors, clusters, file_ids, rng):
    """One _ClusterSample per cluster id, sampled without replacement."""
    order = np.argsort(clusters, kind="stable")
    ids, starts, counts = np.unique(clusters[order], return_index=True, return_counts=True)
    groups = np.split(order, starts[1:])
    samples = []
    for cluster_id, members, count in zip(ids, groups, counts):
        photos = frozenset(file_ids[members].tolist())
        if len(members) > MERGE_SAMPLE:
            members = rng.choice(members, MERGE_SAMPLE, replace=False)
        sample = vectors[members]
        centroid = sample.mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        samples.append(_ClusterSample(
            int(cluster_id), sample, centroid,
            photos, int(count),
        ))
    return samples


def _candidate_pairs(samples):
    """Index pairs (i < j) of each cluster with its MERGE_CANDIDATES nearest centroids."""
    centroids = np.array([s.centroid for s in samples])
    dist = _distances(centroids, centroids)
    np.fill_diagonal(dist, np.inf)
    count = min(MERGE_CANDIDATES, len(samples) - 1)
    nearest = np.argsort(dist, axis=1)[:, :count]
    return {(min(i, int(j)), max(i, int(j))) for i in range(len(samples)) for j in nearest[i]}


def _median_distance(a, b):
    """Median of all pairwise distances between two samples."""
    return float(np.median(_distances(a.vectors, b.vectors)))


def _shares_photos(a, b):
    """True when the two clusters have too many photos in common (different people)."""
    limit = MERGE_MAX_SHARED_PHOTOS * min(len(a.photos), len(b.photos))
    return len(a.photos & b.photos) > limit


def _merge_direction(a, b, titled):
    """(src, dst) samples: untitled into titled, smaller into larger, higher id into lower."""
    a_titled, b_titled = a.cluster_id in titled, b.cluster_id in titled
    if a_titled != b_titled:
        return (b, a) if a_titled else (a, b)
    if a.size != b.size:
        return (a, b) if a.size < b.size else (b, a)
    return (a, b) if a.cluster_id > b.cluster_id else (b, a)


def find_duplicate_clusters(vectors, clusters, file_ids, titled, rng):
    """One round of duplicate-cluster merges.

    Args:
        vectors: [M, 512] unit vectors.
        clusters: [M] cluster id of each vector.
        file_ids: [M] file id of each vector.
        titled: set of cluster ids with a non-empty title.
        rng: numpy Generator used for sampling.

    Returns:
        List of (src, dst, distance); no cluster appears twice.
    """
    samples = _sample_clusters(vectors, clusters, file_ids, rng)
    if len(samples) < MIN_MERGE_CLUSTERS:
        return []
    kept = []
    for i, j in _candidate_pairs(samples):
        a, b = samples[i], samples[j]
        if a.cluster_id in titled and b.cluster_id in titled:
            continue
        distance = _median_distance(a, b)
        if distance <= MERGE_MAX_MEDIAN_DISTANCE:
            kept.append((distance, a, b))
    kept.sort(key=lambda p: p[0])
    used = set()
    merges = []
    for distance, a, b in kept:
        if a.cluster_id in used or b.cluster_id in used or _shares_photos(a, b):
            continue
        used.update((a.cluster_id, b.cluster_id))
        src, dst = _merge_direction(a, b, titled)
        merges.append((src.cluster_id, dst.cluster_id, distance))
    return merges


def _two_pass_cluster(embeddings):
    """Two-pass clustering: DBSCAN micro-clusters then agglomerative merge.

    Pass 1 (DBSCAN): Creates small, high-precision clusters with a tight
    distance threshold. False negatives (missed merges) are expected and
    corrected in pass 2.

    Pass 2 (Agglomerative): Computes centroids of pass-1 clusters and merges
    those within PASS2_THRESHOLD using average linkage. This catches same-person
    clusters that were too far apart for DBSCAN's single-point threshold.

    Args:
        embeddings: numpy array [N, 512] of L2-normalized face vectors.

    Returns:
        numpy array [N] of cluster labels (-1 for noise).
    """
    from sklearn.cluster import DBSCAN, AgglomerativeClustering

    # Pass 1: Conservative DBSCAN
    pass1 = DBSCAN(eps=PASS1_EPS, min_samples=PASS1_MIN_SAMPLES,
                   metric=METRIC, n_jobs=-1)
    labels = pass1.fit_predict(embeddings)

    unique_labels = set(labels)
    unique_labels.discard(-1)

    if len(unique_labels) < 2:
        return labels

    # Compute micro-cluster centroids
    centroids = {}
    for lbl in unique_labels:
        mask = labels == lbl
        centroids[lbl] = embeddings[mask].mean(axis=0)

    # Pass 2: Agglomerative merge on centroids
    centroid_labels = list(centroids.keys())
    centroid_arr = np.array([centroids[l] for l in centroid_labels])

    agg = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=PASS2_THRESHOLD,
        metric=METRIC,
        linkage="average",
    )
    merge_labels = agg.fit_predict(centroid_arr)

    # Build merge map and apply
    merge_map = {centroid_labels[i]: int(merge_labels[i])
                 for i in range(len(centroid_labels))}

    final_labels = labels.copy()
    for orig_lbl, new_lbl in merge_map.items():
        if orig_lbl != new_lbl:
            final_labels[labels == orig_lbl] = new_lbl

    n_before = len(unique_labels)
    n_after = len(set(merge_map.values()))
    if n_before != n_after:
        log.info("Two-pass clustering: %d micro-clusters merged to %d clusters",
                 n_before, n_after)

    return final_labels


def _unrecognisable(vectors):
    """[N] bool: faces whose cosine to UNRECOGNISABLE_FACE is above UNRECOGNISABLE_MIN_COS."""
    return vectors @ UNRECOGNISABLE_FACE > UNRECOGNISABLE_MIN_COS


def _one_person(vectors, rng):
    """True when the faces' median pairwise distance (on a sample) is one person's."""
    if len(vectors) < MIN_KEPT_FACES:
        return False
    if len(vectors) > MERGE_SAMPLE:
        vectors = vectors[rng.choice(len(vectors), MERGE_SAMPLE, replace=False)]
    pairs = np.triu_indices(len(vectors), 1)
    return float(np.median(_distances(vectors, vectors)[pairs])) <= ONE_PERSON_MAX_MEDIAN_DISTANCE


def _evict_cluster(db, user_id, cluster_id, members, flagged, vectors, det_ids, rng):
    """Unassign the cluster's unrecognisable faces, or dissolve it when the rest is not one person.

    Returns ([M] bool mask of the faces unassigned, True when the cluster was dissolved).
    """
    rest = members & ~flagged
    if _one_person(vectors[rest], rng):
        out = members & flagged
        db.unassign_face_detections(user_id, det_ids[out].tolist())
        log.info("Cluster %d: %d unrecognisable faces unassigned, %d kept",
                 cluster_id, int(out.sum()), int(rest.sum()))
        return out, False
    if not db.dissolve_face_cluster(user_id, cluster_id):
        log.warning("Dissolving cluster %d refused (titled or deleted meanwhile)", cluster_id)
        return np.zeros_like(members), False
    log.info("Cluster %d dissolved: %d of its %d faces unrecognisable, the rest not one person",
             cluster_id, int((members & flagged).sum()), int(members.sum()))
    return members, True


def _evict_unrecognisable(db, user_id, vectors, clusters, det_ids, titled, rng):
    """Take unrecognisable faces out of untitled clusters (see _evict_cluster).

    Unrecognisable faces of titled clusters stay there (user work) but are not reference faces.

    Returns ([M] bool mask of the reference faces kept, faces unassigned, clusters dissolved).
    """
    flagged = _unrecognisable(vectors)
    unassigned = np.zeros(len(vectors), dtype=bool)
    n_dissolved = 0
    for cluster_id in np.unique(clusters[flagged]).tolist():
        if cluster_id in titled:
            continue
        out, dissolved = _evict_cluster(
            db, user_id, cluster_id, clusters == cluster_id, flagged, vectors, det_ids, rng,
        )
        unassigned |= out
        n_dissolved += dissolved
    return ~(flagged | unassigned), int(unassigned.sum()), n_dissolved


def _removed(row):
    """True for a face the user removed from a cluster (threshold > 0)."""
    return (row.get("threshold") or 0.0) > 0.0


def _load_reference(db, user_id, known):
    """Vectors, cluster ids, file ids and detection ids of clustered faces whose cluster row exists.

    Faces the user removed before (threshold > 0) are left out.
    """
    # shortcut: every clustered vector is loaded and JSON-decoded each run (seconds for ~40k faces), upgrade to a cached matrix keyed by max id if it shows in the service loop
    rows = [r for r in db.get_clustered_detections(user_id) if r["cluster_id"] in known and not _removed(r)]
    vectors = np.array([r["face_vector"] for r in rows], dtype=np.float32).reshape(-1, EMBEDDING_DIM)
    clusters = np.array([r["cluster_id"] for r in rows], dtype=np.int64)
    files = np.array([r["file_id"] for r in rows], dtype=np.int64)
    ids = np.array([r["id"] for r in rows], dtype=np.int64)
    return vectors, clusters, files, ids


def _load_fresh(db, user_id):
    """Recognisable unclustered faces big enough to cluster: (rows, [N, 512] float32 vectors)."""
    rows = db.get_unclustered_detections(user_id, min_size=MIN_DETECTION_SIZE)
    vectors = np.array([r["face_vector"] for r in rows], dtype=np.float32).reshape(-1, EMBEDDING_DIM)
    keep = ~_unrecognisable(vectors)
    return [r for r, k in zip(rows, keep) if k], vectors[keep]


def _may_join(threshold, vector, centroid):
    """A face the user removed before (threshold > 0) joins only when closer than threshold."""
    return not threshold > 0.0 or _euclidean_distance(centroid, vector) < threshold


def _assign_known(db, fresh, fresh_vecs, targets, ref_vecs, ref_clusters):
    """Assign fresh faces to their neighbour target; return [(fresh index, cluster id)]."""
    assigned = []
    for idx in np.flatnonzero(targets):
        target = int(targets[idx])
        threshold = fresh[idx].get("threshold") or 0.0
        if threshold > 0.0:
            centroid = _calculate_centroid(ref_vecs[ref_clusters == target])
            if not _may_join(threshold, fresh_vecs[idx], centroid):
                continue
        db.assign_detection_to_cluster(fresh[idx]["id"], target)
        assigned.append((int(idx), target))
    return assigned


def _assign_group(db, user_id, fresh, fresh_vecs, members):
    """Assign one new group to a lazily created cluster; return (assigned, n_new)."""
    assigned = []
    cluster_id = None
    for idx in members:
        threshold = fresh[idx].get("threshold") or 0.0
        if threshold > 0.0:
            others = [fresh_vecs[j] for j in members if j != idx]
            if not others or not _may_join(threshold, fresh_vecs[idx], _calculate_centroid(others)):
                continue
        if cluster_id is None:
            cluster_id = db.create_face_cluster(user_id)
        db.assign_detection_to_cluster(fresh[idx]["id"], cluster_id)
        assigned.append((int(idx), cluster_id))
    return assigned, int(cluster_id is not None)


def _assign_leftovers(db, user_id, fresh, fresh_vecs, leftover):
    """Group leftover fresh faces into new clusters; return (assigned, n_new)."""
    if len(leftover) < MIN_LEFTOVER_FACES:
        return [], 0
    labels = _two_pass_cluster(fresh_vecs[leftover])
    assigned, n_new = [], 0
    for label in sorted(set(labels.tolist()) - {-1}):
        members = leftover[labels == label]
        group, created = _assign_group(db, user_id, fresh, fresh_vecs, members)
        assigned.extend(group)
        n_new += created
    return assigned, n_new


def _merge_duplicates(db, user_id, vectors, clusters, file_ids, titled, rng):
    """Merge duplicate clusters in the DB and in `clusters` (relabelled in place); return count."""
    n_merged = 0
    for _ in range(MERGE_MAX_ROUNDS):
        merges = find_duplicate_clusters(vectors, clusters, file_ids, titled, rng)
        if not merges:
            break
        for src, dst, distance in merges:
            if not db.merge_face_clusters(user_id, src, dst):
                log.info("Merge of cluster %d into %d refused (titled or deleted); ending pass",
                         src, dst)
                return n_merged
            moved = clusters == src
            clusters[moved] = dst
            n_merged += 1
            log.info("Merged cluster %d into %d: %d faces moved, distance %.3f",
                     src, dst, int(moved.sum()), distance)
    return n_merged


def cluster_user_faces(db, user_id):
    """Incremental semi-supervised clustering for a single user.

    Preserves titled clusters and user edits. Takes unrecognisable faces out of
    untitled clusters, assigns recognisable unclustered (fresh + rejected)
    detections to existing clusters by nearest neighbours, groups the rest into
    new clusters, then merges duplicate clusters.

    Args:
        db: DB instance.
        user_id: Nextcloud user ID string.

    Returns:
        Dict with clustering stats.
    """
    t0 = time.monotonic()

    clusters = db.get_face_clusters_for_user(user_id)
    known = {c["id"] for c in clusters}
    titled = {c["id"] for c in clusters if c.get("title")}
    rng = np.random.default_rng(MERGE_SEED)
    ref_vecs, ref_clusters, ref_files, ref_ids = _load_reference(db, user_id, known)
    keep, n_evicted, n_dissolved = _evict_unrecognisable(
        db, user_id, ref_vecs, ref_clusters, ref_ids, titled, rng,
    )
    db.commit()
    ref_vecs, ref_clusters, ref_files = ref_vecs[keep], ref_clusters[keep], ref_files[keep]
    fresh, fresh_vecs = _load_fresh(db, user_id)

    n_faces = len(fresh) + len(ref_vecs)
    n_clusters = len(clusters)
    if n_faces < MIN_DATASET_SIZE or not fresh:
        log.debug("User %s: not enough data for clustering (%d total, %d fresh)",
                  user_id, n_faces, len(fresh))
        return {
            "n_faces": n_faces, "n_clusters": n_clusters - n_dissolved,
            "n_noise": 0, "n_assigned": 0, "n_evicted": n_evicted, "elapsed_s": 0.0,
        }

    n_merged = _merge_duplicates(db, user_id, ref_vecs, ref_clusters, ref_files, titled, rng)
    targets = _neighbour_targets(fresh_vecs, ref_vecs, ref_clusters)
    assigned = _assign_known(db, fresh, fresh_vecs, targets, ref_vecs, ref_clusters)
    leftover = np.flatnonzero(targets == 0)
    new_assigned, n_new_clusters = _assign_leftovers(db, user_id, fresh, fresh_vecs, leftover)
    assigned += new_assigned

    kept = [(i, c) for i, c in assigned if not _removed(fresh[i])]
    rows = np.array([i for i, _ in kept], dtype=np.int64)
    all_vecs = np.concatenate([ref_vecs, fresh_vecs[rows]])
    all_clusters = np.concatenate([ref_clusters, np.array([c for _, c in kept], dtype=np.int64)])
    all_files = np.concatenate([ref_files, np.array([fresh[i]["file_id"] for i in rows], dtype=np.int64)])
    n_merged += _merge_duplicates(db, user_id, all_vecs, all_clusters, all_files, titled, rng)

    db.commit()

    elapsed = time.monotonic() - t0
    log.info(
        "User %s: %d unrecognisable faces unassigned, %d clusters dissolved, assigned %d "
        "detections, %d new clusters, %d merged, %d clusters before (%.2fs)",
        user_id, n_evicted, n_dissolved, len(assigned), n_new_clusters, n_merged, n_clusters, elapsed,
    )
    return {
        "n_faces": n_faces,
        "n_clusters": n_clusters + n_new_clusters - n_merged - n_dissolved,
        "n_assigned": len(assigned),
        "n_new_clusters": n_new_clusters,
        "n_merged": n_merged,
        "n_evicted": n_evicted,
        "n_noise": len(fresh) - len(assigned),
        "elapsed_s": elapsed,
    }


def cluster_all_users(db, user_ids=None, state=None, **kwargs):
    """Cluster faces for multiple users.

    Args:
        db: DB instance.
        user_ids: List of user IDs to cluster.
        state: Optional dict user_id -> unclustered signature from the last
               successful run. Users whose signature is unchanged are skipped
               and left out of the result. Updated in place.

    Returns:
        Dict mapping user_id to cluster stats.
    """
    results = {}
    for user_id in user_ids:
        try:
            sig = db.get_unclustered_signature(user_id)
            if state is not None and state.get(user_id) == sig:
                log.debug("User %s: no unclustered changes, skipping", user_id)
                continue
            stats = cluster_user_faces(db, user_id)
            results[user_id] = stats
            if state is not None:
                # Pre-run signature: a change made during the run is seen next cycle
                state[user_id] = sig
        except Exception as e:
            log.error(
                "Clustering failed for user %s: %s\n%s",
                user_id, e, traceback.format_exc(),
            )
            results[user_id] = {"error": str(e)}

    return results
