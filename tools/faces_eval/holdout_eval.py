"""Offline evaluation of how well the Recognize face clustering puts faces in the right person.

Input is an .npz dump of real embeddings (written by a sibling tool). Two measurements:

1. verification: genuine vs impostor Euclidean distances between faces of the verified
   people (--people), with TAR at fixed FAR. Tells whether the embedding itself separates them.
2. holdout: the production path. A fraction of the members of each big cluster is moved back
   to "never clustered" and the real clustering.cluster_user_faces (including its merge of
   duplicate clusters) runs on an in-memory DB. Each held-out face ends CORRECT (own cluster,
   followed through merges), WRONG_NAMED / WRONG_UNNAMED (another pre-existing cluster, with or
   without a title), NEW (a cluster created by the run) or STUCK (still unassigned).
   Nothing in production code is changed.

LIMIT OF THE METHOD: held-out faces were already assigned to a cluster in the dump, so they
are easier than the faces that are unassigned today (those failed to cluster for a reason).
Hold-out results are an optimistic bound on the unassigned faces, not an estimate of them;
for those faces only counts are reported (their true person is unknown).

Usage:
    holdout_eval.py DUMP.npz --people NAME[,NAME...] [--holdout 0.3] [--repeats 3]
                    [--seed 0] [--out PATH]
"""
import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python"))

import clustering

MAX_PAIRS = 2_000_000  # pairs per class (genuine / impostor) and per group; bound on memory and time
MIN_HOLDOUT_CLUSTER = 10  # faces; clusters smaller than this are left untouched
FAR_LEVELS = (1e-2, 1e-3, 1e-4)  # false accept rates of the verification table
PERCENTILES = (5, 50, 95)  # percent, distance summary
PAIR_CHUNK = 100_000  # pairs per distance batch (100k x 512 float32 = 200 MB)
USER = "holdout-eval"  # user id handed to cluster_user_faces; ignored by MemoryDB
UNTITLED = "untitled"  # group of clusters with an empty title
OTHER_TITLED = "other_titled"  # group of titled clusters that are not verified
NORM_TOLERANCE = 1e-3  # |norm - 1| above this triggers the re-normalisation warning
MIN_NORM = 1e-12  # floor of a vector norm when re-normalising, avoids division by zero
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "bench-results"  # repo root
DEFAULT_HOLDOUT = 0.3  # fraction of each big cluster held out
DEFAULT_REPEATS = 3  # seeded repetitions of the hold-out draw
JSON_INDENT = 1  # spaces
STACKLEVEL_CALLER = 2  # frames up, so the warning points at load_dump's caller
SEED_VERIFICATION = 1  # stream tag mixed into the seed for the verification pairs
SEED_HOLDOUT = 2  # stream tag mixed into the seed for the hold-out draws
PERCENT = 100.0  # percent per unit fraction
EXIT_BAD_PEOPLE = 2  # process exit code when a --people title is unknown
MIN_GENUINE_DIFF = 1  # smallest index offset when drawing two distinct faces
PAIR_ORDER = 2  # faces per pair, n choose 2


class Outcome(Enum):
    CORRECT = "CORRECT"
    WRONG_NAMED = "WRONG_NAMED"
    WRONG_UNNAMED = "WRONG_UNNAMED"
    NEW = "NEW"
    STUCK = "STUCK"


class Joined(Enum):
    VERIFIED = "verified"
    OTHER = "other_existing"
    NEW = "new"
    LEFT = "left"


@dataclass
class Dump:
    det_id: np.ndarray
    file_id: np.ndarray
    box: np.ndarray
    cluster_id: np.ndarray
    threshold: np.ndarray
    vector: np.ndarray
    cluster_ids: np.ndarray
    cluster_titles: np.ndarray


# ---------------------------------------------------------------- loading

def load_dump(path):
    """Load the .npz without pickle; re-normalise vectors that are not unit length."""
    with np.load(path, allow_pickle=False) as z:
        dump = Dump(
            det_id=z["det_id"], file_id=z["file_id"], box=z["box"], cluster_id=z["cluster_id"],
            threshold=z["threshold"], vector=z["vector"].astype(np.float32),
            cluster_ids=z["cluster_ids"], cluster_titles=z["cluster_titles"],
        )
    norms = np.linalg.norm(dump.vector, axis=1)
    if np.abs(norms - 1.0).max() > NORM_TOLERANCE:
        warnings.warn("vectors are not L2-normalised; re-normalising", stacklevel=STACKLEVEL_CALLER)
        dump.vector = dump.vector / np.maximum(norms, MIN_NORM)[:, None]
    return dump


def dump_counts(dump):
    return {
        "detections": len(dump.det_id),
        "clusters": len(dump.cluster_ids),
        "titled_clusters": int(sum(1 for t in dump.cluster_titles if t)),
        "never_clustered": int((dump.cluster_id == 0).sum()),
        "rejected": int((dump.cluster_id < 0).sum()),
        "clustered": int((dump.cluster_id > 0).sum()),
    }


# ---------------------------------------------------------------- in-memory DB

def passes_size_filter(box, min_size):
    """Same filter as db.get_unclustered_detections; a NaN box does not pass."""
    return (box[:, 2] >= min_size) & (box[:, 3] >= min_size)


def members_by_cluster(det_id, cluster_id):
    """cluster id -> row indices of its members, ordered by detection id (clusters > 0 only)."""
    groups = {}
    for i in np.argsort(det_id, kind="stable"):
        if cluster_id[i] > 0:
            groups.setdefault(int(cluster_id[i]), []).append(int(i))
    return groups


class MemoryDB:
    """The DB methods cluster_user_faces calls, over arrays. Rows carry the same keys as db.py."""

    def __init__(self, dump, cluster_id, threshold):
        self.dump = dump
        self.cluster_id = cluster_id
        self.threshold = threshold
        self.row_of = {int(d): i for i, d in enumerate(dump.det_id)}
        self.titles = {int(c): str(t) for c, t in zip(dump.cluster_ids, dump.cluster_titles)}
        self.merged = {}  # merged-away cluster id -> cluster id it went into
        self.created = set()  # cluster ids made in this run
        self.next_id = int(max(dump.cluster_ids.max(initial=0), cluster_id.max(initial=0))) + 1

    def _row(self, i):
        return {
            "id": int(self.dump.det_id[i]),
            "file_id": int(self.dump.file_id[i]),
            "face_vector": self.dump.vector[i],
            "cluster_id": int(self.cluster_id[i]),
            "threshold": float(self.threshold[i]),
        }

    def get_face_clusters_for_user(self, user_id):
        return [{"id": c, "title": t or None} for c, t in self.titles.items()]

    def get_clustered_detections(self, user_id):
        return [self._row(i) for i in np.flatnonzero(self.cluster_id > 0)]

    def get_unclustered_detections(self, user_id, min_size=0.0):
        ok = (self.cluster_id == 0) & passes_size_filter(self.dump.box, min_size)
        return [self._row(i) for i in np.flatnonzero(ok)]

    def create_face_cluster(self, user_id):
        cid = self.next_id
        self.next_id += 1
        self.titles[cid] = ""
        self.created.add(cid)
        return cid

    def merge_face_clusters(self, user_id, src_id, dst_id):
        if src_id not in self.titles or dst_id not in self.titles or self.titles[src_id]:
            return False
        in_pair = (self.cluster_id == src_id) | (self.cluster_id == dst_id)
        self.cluster_id[in_pair & (self.threshold > 0)] = 0
        self.cluster_id[self.cluster_id == src_id] = dst_id
        del self.titles[src_id]
        self.merged[src_id] = dst_id
        return True

    def unassign_face_detections(self, user_id, detection_ids):
        rows = [self.row_of[int(d)] for d in detection_ids]
        self.cluster_id[rows] = 0
        return len(rows)

    def dissolve_face_cluster(self, user_id, cluster_id):
        if cluster_id not in self.titles or self.titles[cluster_id]:
            return False
        self.cluster_id[self.cluster_id == cluster_id] = 0
        del self.titles[cluster_id]
        return True

    def assign_detection_to_cluster(self, detection_id, cluster_id):
        self.cluster_id[self.row_of[int(detection_id)]] = cluster_id

    def commit(self):
        """Nothing to flush: assignments are already in self.cluster_id."""


# ---------------------------------------------------------------- groups

def person_of_title(title, people):
    match title:
        case "":
            return UNTITLED
        case _ if title in people:
            return title
        case _:
            return OTHER_TITLED


def group_by_cluster(dump, people):
    """cluster id -> person name, OTHER_TITLED or UNTITLED."""
    return {int(c): person_of_title(str(t), people)
            for c, t in zip(dump.cluster_ids, dump.cluster_titles)}


def verified_faces(dump, people):
    """Verified person -> row indices of all their faces (every cluster with that title)."""
    out = {}
    for person in people:
        cids = [int(c) for c, t in zip(dump.cluster_ids, dump.cluster_titles) if str(t) == person]
        out[person] = np.flatnonzero(np.isin(dump.cluster_id, cids))
    return out


# ---------------------------------------------------------------- verification

def pair_distances(vectors, left, right):
    """Euclidean distance of vectors[left[k]] and vectors[right[k]], in chunks."""
    out = np.empty(len(left), dtype=np.float32)
    for lo in range(0, len(left), PAIR_CHUNK):
        sl = slice(lo, lo + PAIR_CHUNK)
        out[sl] = np.linalg.norm(vectors[left[sl]] - vectors[right[sl]], axis=1)
    return out


def genuine_pairs(idx, rng):
    n = len(idx)
    if n * (n - 1) // PAIR_ORDER <= MAX_PAIRS:
        a, b = np.triu_indices(n, k=1)
    else:
        a = rng.integers(0, n, MAX_PAIRS)
        b = (a + rng.integers(MIN_GENUINE_DIFF, n, MAX_PAIRS)) % n  # never equal to a
    return idx[a], idx[b]


def impostor_pairs(idx_a, idx_b, rng):
    if len(idx_a) * len(idx_b) <= MAX_PAIRS:
        a, b = np.meshgrid(np.arange(len(idx_a)), np.arange(len(idx_b)), indexing="ij")
        a, b = a.ravel(), b.ravel()
    else:
        a = rng.integers(0, len(idx_a), MAX_PAIRS)
        b = rng.integers(0, len(idx_b), MAX_PAIRS)
    return idx_a[a], idx_b[b]


def distance_stats(dist):
    if len(dist) == 0:
        return {"pairs": 0, **{f"p{p}": None for p in PERCENTILES}}
    values = np.percentile(dist, PERCENTILES)
    return {"pairs": len(dist), **{f"p{p}": float(v) for p, v in zip(PERCENTILES, values)}}


def tar_table(genuine, impostor):
    """TAR and distance threshold at each FAR; null when the impostor count cannot resolve it."""
    table = {}
    for far in FAR_LEVELS:
        if len(genuine) == 0 or len(impostor) * far < 1:
            table[f"{far:g}"] = {"threshold": None, "tar": None}
        else:
            thr = float(np.quantile(impostor, far))
            table[f"{far:g}"] = {"threshold": thr, "tar": float((genuine <= thr).mean())}
    return table


def subsample(dist, rng):
    if len(dist) <= MAX_PAIRS:
        return dist
    return dist[rng.choice(len(dist), MAX_PAIRS, replace=False)]


def verification(dump, people, seed):
    """Genuine / impostor distance statistics and TAR@FAR, overall, per person and per pair.

    Per person: that person's genuine distances against the overall impostor threshold.
    Per pair: the overall genuine distances against that pair's impostor threshold.
    """
    rng = np.random.default_rng([seed, SEED_VERIFICATION])
    faces = verified_faces(dump, people)
    gen = {p: pair_distances(dump.vector, *genuine_pairs(idx, rng)) for p, idx in faces.items()}
    imp = {}
    for i, a in enumerate(people):
        for b in people[i + 1:]:
            imp[(a, b)] = pair_distances(dump.vector, *impostor_pairs(faces[a], faces[b], rng))
    all_gen = subsample(np.concatenate(list(gen.values())), rng)
    all_imp = subsample(np.concatenate(list(imp.values())) if imp else np.empty(0, np.float32), rng)
    return {
        "overall": {"genuine": distance_stats(all_gen), "impostor": distance_stats(all_imp),
                    "tar_at_far": tar_table(all_gen, all_imp)},
        "per_person": {p: {"genuine": distance_stats(d), "tar_at_far": tar_table(d, all_imp)}
                       for p, d in gen.items()},
        "per_pair": {f"{a}|{b}": {"impostor": distance_stats(d), "tar_at_far": tar_table(all_gen, d)}
                     for (a, b), d in imp.items()},
    }


# ---------------------------------------------------------------- hold-out

def draw_holdout(dump, fraction, rng):
    """Rows moved to cluster 0: a fraction of every big cluster that has a row in the dump.

    Orphan cluster ids (absent from dump.cluster_ids) are never held out. Members need a usable box.
    """
    usable = passes_size_filter(dump.box, clustering.MIN_DETECTION_SIZE)
    real = {int(c) for c in dump.cluster_ids}
    held = []
    for cid, members in members_by_cluster(dump.det_id, dump.cluster_id).items():
        eligible = np.array([i for i in members if usable[i]], dtype=np.int64)
        if cid in real and len(members) >= MIN_HOLDOUT_CLUSTER and len(eligible) > 0:
            n = min(len(eligible), round(fraction * len(members)))
            held.append(rng.choice(eligible, n, replace=False))
    return np.sort(np.concatenate(held)) if held else np.empty(0, dtype=np.int64)


def build_db(dump, held):
    """MemoryDB with the rows `held` moved back to never-clustered (cluster 0, threshold 0)."""
    cluster_id = dump.cluster_id.copy()
    threshold = dump.threshold.copy()
    cluster_id[held] = 0
    threshold[held] = 0.0
    return MemoryDB(dump, cluster_id, threshold)


def run_production(dump, held):
    """Hold out `held`, run the real cluster_user_faces; return the MemoryDB and the stats dict."""
    db = build_db(dump, held)
    stats = clustering.cluster_user_faces(db, USER)
    return db, stats


def resolve(cluster_id, merged):
    """Follow `merged` from a cluster id to the id that was not merged away."""
    while cluster_id in merged:
        cluster_id = merged[cluster_id]
    return cluster_id


def classify(final, original, db):
    if final == 0:
        return Outcome.STUCK
    if final == resolve(original, db.merged):
        return Outcome.CORRECT
    if final in db.created:
        return Outcome.NEW
    if db.titles[final]:
        return Outcome.WRONG_NAMED
    return Outcome.WRONG_UNNAMED


def classify_joined(final, groups):
    """(Joined kind, verified person or None) for a face that was cluster 0 in the dump."""
    match final:
        case 0:
            return Joined.LEFT, None
        case _ if final not in groups:
            return Joined.NEW, None
        case _ if groups[final] in (UNTITLED, OTHER_TITLED):
            return Joined.OTHER, None
        case _:
            return Joined.VERIFIED, groups[final]


def tally_holdout(db, dump, held, groups):
    """group -> {outcome: count, 'new_clusters': distinct new cluster ids} for held-out faces."""
    out = {}
    new_ids = {}
    for i in held:
        original = int(dump.cluster_id[i])
        final = int(db.cluster_id[i])
        group = groups.get(original, OTHER_TITLED)
        outcome = classify(final, original, db)
        row = out.setdefault(group, {o.value: 0 for o in Outcome})
        row[outcome.value] += 1
        if outcome is Outcome.NEW:
            new_ids.setdefault(group, set()).add(final)
    for group, row in out.items():
        row["new_clusters"] = len(new_ids.get(group, ()))
    return out


def eligible_unassigned(cluster_id, dump):
    """Mask of faces at cluster 0 whose box passes clustering.MIN_DETECTION_SIZE."""
    return (cluster_id == 0) & passes_size_filter(dump.box, clustering.MIN_DETECTION_SIZE)


def tally_unassigned(final, dump, groups, people):
    """Counts for faces that were cluster 0 in the dump and pass the size filter (person unknown)."""
    out = {"verified": {p: 0 for p in people}, Joined.OTHER.value: 0,
           Joined.NEW.value: 0, Joined.LEFT.value: 0}
    for i in np.flatnonzero(eligible_unassigned(dump.cluster_id, dump)):
        kind, person = classify_joined(int(final[i]), groups)
        match kind:
            case Joined.VERIFIED:
                out["verified"][person] += 1
            case _:
                out[kind.value] += 1
    return out


def percentages(row):
    total = sum(row[o.value] for o in Outcome)
    return {o.value: (PERCENT * row[o.value] / total if total else None) for o in Outcome}


# ---------------------------------------------------------------- evaluation

def mean_percentages(repeats):
    """Mean over repeats of the per-repeat outcome percentages, per group."""
    groups = sorted({g for r in repeats for g in r["holdout"]})
    out = {}
    for g in groups:
        per_repeat = [percentages(r["holdout"][g]) for r in repeats if g in r["holdout"]]
        out[g] = {o.value: float(np.mean([p[o.value] for p in per_repeat])) for o in Outcome}
    return out


def report_progress(stream, step, total, started):
    if stream is None:
        return
    elapsed = time.monotonic() - started
    eta = elapsed / step * (total - step)
    stream.write(f"production run {step} of {total}: elapsed {elapsed:.0f}s, ETA {eta:.0f}s\n")
    stream.flush()


def merges_into_titled(db):
    """Number of merges whose resolved target cluster has a title."""
    return sum(1 for dst in db.merged.values() if db.titles[resolve(dst, db.merged)])


def run_repeat(dump, people, groups, held):
    """One production run on `held`, with every number the report needs."""
    start = dump.cluster_id.copy()
    start[held] = 0
    before = int(eligible_unassigned(start, dump).sum())
    db, stats = run_production(dump, held)
    return {
        "holdout": tally_holdout(db, dump, held, groups),
        "unassigned": tally_unassigned(db.cluster_id, dump, groups, people),
        "held_out": len(held),
        "stats": stats,
        "merges": len(db.merged),
        "merges_into_titled": merges_into_titled(db),
        "clusters_before": len(dump.cluster_ids),
        "clusters_after": len(db.titles),
        "eligible_unassigned_before": before,
        "eligible_unassigned_after": int(eligible_unassigned(db.cluster_id, dump).sum()),
    }


def evaluate(dump, people, holdout, repeats, seed, progress=None):
    groups = group_by_cluster(dump, people)
    started = time.monotonic()
    runs = []
    for rep in range(repeats):
        held = draw_holdout(dump, holdout, np.random.default_rng([seed, SEED_HOLDOUT, rep]))
        runs.append(run_repeat(dump, people, groups, held))
        report_progress(progress, rep + 1, repeats, started)
    return {"repeats": runs, "mean_pct": mean_percentages(runs)}


# ---------------------------------------------------------------- output

def format_group(group, mean_pct):
    pct = mean_pct.get(group)
    if pct is None:
        return f"{group}: n/a"
    return f"{group}: " + "/".join(f"{pct[o.value]:.1f}" for o in Outcome)


def format_last_repeat(last):
    return (f"last repeat: merges={last['merges']} "
            f"clusters {last['clusters_before']} -> {last['clusters_after']} "
            f"eligible unassigned {last['eligible_unassigned_before']} -> "
            f"{last['eligible_unassigned_after']} elapsed {last['stats']['elapsed_s']:.1f}s")


def print_summary(result, ver, people, out):
    out.write("held-out outcome percent CORRECT/WRONG_NAMED/WRONG_UNNAMED/NEW/STUCK, "
              "mean over repeats\n")
    for group in [*people, OTHER_TITLED, UNTITLED]:
        out.write(format_group(group, result["mean_pct"]) + "\n")
    if result["repeats"]:
        out.write(format_last_repeat(result["repeats"][-1]) + "\n")
    tar = ver["overall"]["tar_at_far"]
    out.write("verification (overall): " + ", ".join(
        f"TAR@FAR{far}=" + ("null" if v["tar"] is None else f"{v['tar']:.4f}")
        for far, v in tar.items()) + "\n")


def resolve_people(dump, raw):
    """Verified names, or None when one of them is not a cluster title."""
    people = list(dict.fromkeys(p for p in (s.strip() for s in raw.split(",")) if p))
    titles = {str(t) for t in dump.cluster_titles}
    return people if people and all(p in titles for p in people) else None


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dump")
    ap.add_argument("--people", required=True, help="comma-separated verified cluster titles")
    ap.add_argument("--holdout", type=float, default=DEFAULT_HOLDOUT)
    ap.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def default_out():
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return DEFAULT_OUT_DIR / f"{stamp}-faces-holdout.json"


def main(argv=None):
    args = parse_args(argv)
    dump = load_dump(args.dump)
    people = resolve_people(dump, args.people)
    if people is None:
        sys.stderr.write("error: a --people title is not a cluster title "
                         f"({dump_counts(dump)['titled_clusters']} titled clusters)\n")
        return EXIT_BAD_PEOPLE
    ver = verification(dump, people, args.seed)
    result_holdout = evaluate(dump, people, args.holdout, args.repeats, args.seed,
                              progress=sys.stderr)
    print_summary(result_holdout, ver, people, sys.stdout)
    path = Path(args.out) if args.out else default_out()
    path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "parameters": {"people": people, "holdout": args.holdout, "repeats": args.repeats,
                       "seed": args.seed, "max_pairs": MAX_PAIRS,
                       "min_holdout_cluster": MIN_HOLDOUT_CLUSTER},
        "dump": dump_counts(dump), "verification": ver, "holdout": result_holdout,
    }
    path.write_text(json.dumps(result, indent=JSON_INDENT))
    sys.stderr.write(f"wrote {path}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
