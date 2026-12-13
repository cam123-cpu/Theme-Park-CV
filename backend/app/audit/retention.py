"""Per-run evidence-snapshot thinning (bounded storage for long runs).

Snapshots cited by a HOLD/FAULT (decision, state transition or check transition) or by
any operator action are always kept. Other ("routine") snapshots beyond
``MAX_ROUTINE_SNAPSHOTS_PER_RUN`` are pruned oldest first. Pruning never silently drops a
hash-bound row: a chained SYSTEM_HEALTH event listing each pruned snapshot's id and content
hashes (``data.snapshot_prune``) is appended *before* the rows are deleted, so the verifier
accepts those citations as deliberately removed and still detects any other deletion.
"""

from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass, field
from typing import Any

from app.domain.models import AuditEventType, EvidenceSource

from .verification import SNAPSHOT_PRUNE_KEY

log = logging.getLogger(__name__)

MAX_ROUTINE_SNAPSHOTS_PER_RUN = 500
CHECK_EVERY_TICKS = 50
PROTECTED_STATES = ("HOLD", "FAULT")


@dataclass
class _State:
    scanned_seq: int = 0
    protected: set[str] = field(default_factory=set)
    ticks: int = 0


_STATE: weakref.WeakKeyDictionary[Any, _State] = weakref.WeakKeyDictionary()


def _protects(citation: dict[str, Any]) -> bool:
    t = citation.get("event_type")
    d = citation.get("data") or {}
    if t in ("OPERATOR_ACTION", "OPERATOR_ACTION_REJECTED"):
        return True
    if t in ("STATE_TRANSITION", "DECISION_CHANGED") and d.get("to") in PROTECTED_STATES:
        return True
    return t == "CHECK_TRANSITION" and d.get("to_status") in PROTECTED_STATES


def thin_snapshots(run: Any, cap: int = MAX_ROUTINE_SNAPSHOTS_PER_RUN, force: bool = False) -> list[str]:
    """Prune routine snapshots of ``run`` beyond ``cap``. Returns the pruned ids. Never raises."""
    try:
        st = _STATE.setdefault(run, _State())
        st.ticks += 1
        if not force and st.ticks % CHECK_EVERY_TICKS:
            return []
        db = run.db
        if db.snapshot_count(run.run_id) <= cap:
            return []
        for c in db.get_snapshot_citations(run.run_id, after_seq=st.scanned_seq):
            st.scanned_seq = max(st.scanned_seq, int(c["seq"]))
            if _protects(c):
                st.protected.add(str(c["snapshot_id"]))
        order = {s["snapshot_id"]: i for i, s in enumerate(db.list_snapshots(run.run_id))}  # creation order
        digests = sorted(db.snapshot_digests(run.run_id), key=lambda d: order.get(d["snapshot_id"], 0))
        routine = [d for d in digests if d["snapshot_id"] not in st.protected]
        doomed = routine[: max(0, len(routine) - cap)]
        if not doomed:
            return []
        run.record(
            AuditEventType.SYSTEM_HEALTH,
            f"Evidence retention: {len(doomed)} routine snapshot(s) pruned (HOLD/FAULT/operator evidence kept)",
            run.clock.now(),
            source=EvidenceSource.SYSTEM_HEALTH,
            data={SNAPSHOT_PRUNE_KEY: doomed, "cap": cap},
        )
        db.delete_snapshots(run.run_id, [d["snapshot_id"] for d in doomed])
        return [d["snapshot_id"] for d in doomed]
    except Exception:
        log.exception("snapshot thinning failed")
        return []
