"""Near-duplicate removal and group-aware split assignment for both manifests.

  1. 64-bit DCT perceptual hash per crop (stored as ``phash``).
  2. Union-find groups: crops sharing ``parent_image_id`` and crops whose hashes are within
     ``--group-dist`` bits (re-uploads / same photo in two sources) end up in one group
     (``group_id``), so near-identical images can never sit on both sides of a split.
  3. Within a group, crops within ``--dup-dist`` bits of an already kept crop are marked
     ``excluded: "near_duplicate_of:<id>"`` (labelled crops are preferred as keepers).
  4. Splits by group (deterministic sha1 of the group id):
       restraint: test = every clip-derived group + ~25 % of Wikimedia Commons groups (held out),
                  val = ~15 % of the rest, train = the rest
       phone:     test = every clip-derived group + ~10 % of Open Images groups,
                  val = ~15 % of the rest, train = the rest
     So the restraint test set is REAL ride imagery that no training crop shares a parent with.
  Our own footage (source "own_footage") is left exactly as imported: its split is the one chosen per
  filming day in import_footage.py, and this script never changes, clears or de-duplicates it.

Re-runnable: a record's split only changes if its group changes. Usage:
    .venv/bin/python training/data/dedupe_split.py [--drop-missing]

It needs the public pictures on this computer. If one is missing it stops and writes nothing, because it would mark
every missing picture as gone and empty the lists. --drop-missing does that on purpose: only after rebuilding the
public pictures, for the few that are no longer online.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict

import numpy as np
from common import REPO, log, phash, read_manifest, write_manifest

TEST_FRAC = {"restraint": {"wikimedia_commons": 25}, "phone": {"open_images": 10}}
VAL_PCT = 15


def _popcount64(x: np.ndarray) -> np.ndarray:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def _pct(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 100


def missing_files(task: str) -> int:
    """Public pictures in use that are not on this computer."""
    return sum(1 for r in read_manifest(task)
               if r["source"] != "own_footage" and not r.get("excluded") and not (REPO / r["path"]).is_file())  # fmt: skip


def process(task: str, dup_dist: int, group_dist: int) -> None:
    recs = read_manifest(task)
    if not recs:
        return
    live = []
    for r in recs:
        if r["source"] == "own_footage":
            continue  # split is pinned per filming day by import_footage.py
        p = REPO / r["path"]
        if not p.is_file():
            r["excluded"] = r.get("excluded") or "missing_file"
            continue
        if not r.get("phash"):
            r["phash"] = f"{phash(p):016x}"
        if r.get("excluded", "").startswith(("near_duplicate_of:", "missing_file")):
            r.pop("excluded")  # recomputed below (or a missing file that is back)
        if not r.get("excluded"):
            live.append(r)
    n = len(live)
    hashes = np.array([int(r["phash"], 16) for r in live], dtype=np.uint64)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    first_by_parent: dict[str, int] = {}
    for i, r in enumerate(live):
        k = r.get("parent_image_id") or r["id"]
        if k in first_by_parent:
            union(i, first_by_parent[k])
        else:
            first_by_parent[k] = i
    close_pairs: list[tuple[int, int, int]] = []
    for i in range(n):
        d = _popcount64(hashes[i + 1 :] ^ hashes[i])
        for j in np.nonzero(d <= group_dist)[0]:
            jj = i + 1 + int(j)
            union(i, jj)
            if d[j] <= dup_dist:
                close_pairs.append((i, jj, int(d[j])))
    # near-duplicate exclusion: prefer labelled, then human, keep first
    rank = lambda r: (r.get("label_source") != "human", r.get("label") is None, r["id"])  # noqa: E731
    order = sorted(range(n), key=lambda i: rank(live[i]))
    pos = {i: k for k, i in enumerate(order)}
    adj = defaultdict(list)
    for i, j, _ in close_pairs:
        adj[i].append(j)
        adj[j].append(i)
    removed = set()
    for i in order:
        if i in removed:
            continue
        for j in adj[i]:
            if j not in removed and pos[j] > pos[i] and live[j].get("label_source") != "human":
                removed.add(j)
                live[j]["excluded"] = f"near_duplicate_of:{live[i]['id']}"
    # groups and splits
    members = defaultdict(list)
    for i in range(n):
        members[find(i)].append(i)
    for idx in members.values():
        rs = [live[i] for i in idx]
        gid = min((r.get("parent_image_id") or r["id"]) for r in rs)
        sources = {r["source"] for r in rs}
        if "clip" in sources:
            split, why = "test", "clip-derived (real footage held out)"
        else:
            src = sorted(sources)[0]
            tf = TEST_FRAC[task].get(src, 0)
            p = _pct(gid)
            if p < tf:
                split, why = "test", f"held-out {src} group"
            elif p < tf + VAL_PCT:
                split, why = "val", "group hash"
            else:
                split, why = "train", "group hash"
        for r in rs:
            r["group_id"] = gid
            r["split"] = split
            r["split_reason"] = why
    for r in recs:
        if r["source"] == "own_footage":
            continue  # an excluded own-footage crop keeps its filming day's split (import_footage.check_split)
        if r.get("excluded") and not r.get("excluded", "").startswith("near_duplicate_of:") and r not in live:
            r["split"] = None
    write_manifest(task, recs)
    c = Counter((r["split"], r.get("label")) for r in recs if not r.get("excluded"))
    log(f"{task}: {len(recs)} records, {len(removed)} near-duplicates excluded, {len(members)} groups")
    for k in sorted(c, key=str):
        log(f"   {k}: {c[k]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["restraint", "phone", "both"], default="both")
    ap.add_argument("--dup-dist", type=int, default=6)
    ap.add_argument("--group-dist", type=int, default=10)
    ap.add_argument("--drop-missing", action="store_true", help="mark pictures that are not on this computer as gone")
    a = ap.parse_args()
    tasks = [t for t in ("restraint", "phone") if a.task in (t, "both")]
    missing = {t: n for t in tasks if (n := missing_files(t))}
    if missing and not a.drop_missing:
        raise SystemExit("Stopped, nothing was changed. Public pictures that are not on this computer: "
                         + ", ".join(f"{t} {n}" for t, n in missing.items())
                         + ". Rebuild them first (docs/TRAINING_DATA.md). Use --drop-missing only if they are no longer "
                         "online: it takes them out of the lists.")  # fmt: skip
    for t in tasks:
        process(t, a.dup_dist, a.group_dist)


if __name__ == "__main__":
    main()
