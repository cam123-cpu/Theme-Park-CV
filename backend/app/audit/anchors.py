"""Anchor-log index: parse the anchor log once, check its line chain, and pick the trusted
record of each kind per run (shared by ``verify_run``, ``integrity_report`` and exports).

Trust rule (round-2 review): only entries whose MAC verifies with the current audit key
count. An entry signed with an unknown ``key_id`` or carrying a bad MAC is never used as a
run-start record, checkpoint, manifest or tombstone, and is reported as a problem (unknown
key_ids listed in ``CTD_AUDIT_RETIRED_KEYS`` are tolerated: ignored, not flagged). The first
valid record of a kind wins; later valid duplicates are flagged.

Line chain (format v2): ``seq`` runs 1, 2, 3, ... and ``prev_mac`` repeats the previous
line's ``mac``. A gap, a reorder, a removed first line or an unchained line after chained
ones is a problem. ``db_head`` (the newest seq this database appended, stored in the
database) detects removal of the newest lines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .events import DuplicateKeyError, loads_strict
from .keys import ANCHOR_GENESIS, AuditKey, retired_key_ids

RECORD_KINDS = ("run_started", "manifest", "tombstone", "checkpoint")
_IGNORED_FOR_DUPLICATES = ("written_at", "seq", "prev_mac", "mac", "v", "_line", "_mac_ok")


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass
class RunAnchors:
    run_started: dict[str, Any] | None = None
    manifest: dict[str, Any] | None = None
    tombstone: dict[str, Any] | None = None
    checkpoint: dict[str, Any] | None = None  # the valid checkpoint with the highest last_seq
    problems: list[str] = field(default_factory=list)  # bad-MAC lines / conflicting duplicates for this run
    warnings: list[str] = field(default_factory=list)
    foreign: list[tuple[str | None, str]] = field(default_factory=list)  # (unknown key_id, message)

    def problems_for(self, chain_key_id: str | None, current_key_id: str | None) -> list[str]:
        """Problems that make this run fail. Lines signed with an unknown key are forgeries,
        except when the run's own chain carries that same (non-current) key_id: then the run
        is simply unverifiable with the current key, and is reported as such."""
        out = list(self.problems)
        for kid, msg in self.foreign:
            if kid is not None and kid == chain_key_id and kid != current_key_id:
                continue
            out.append(msg)
        return out

    @property
    def anchored(self) -> bool:
        return self.run_started is not None or self.manifest is not None or self.checkpoint is not None


@dataclass
class AnchorIndex:
    key_id: str | None
    entries: list[dict[str, Any]] = field(default_factory=list)
    runs: dict[str, RunAnchors] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)  # structural (chain, truncation, missing file)
    line_problems: list[str] = field(default_factory=list)  # bad MAC / unknown key / unparsable lines
    head_seq: int = 0
    valid_entries: int = 0
    unverifiable_entries: int = 0
    retired_entries: int = 0
    file_present: bool = True

    def run(self, run_id: str) -> RunAnchors:
        return self.runs.get(run_id) or RunAnchors()

    @property
    def all_problems(self) -> list[str]:
        return list(dict.fromkeys([*self.problems, *self.line_problems]))


def _comparable(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if k not in _IGNORED_FOR_DUPLICATES}


def build_index(
    lines: list[str],
    key: AuditKey | None,
    *,
    db_head: int | None = None,
    file_present: bool = True,
    anchor_required: bool = False,
) -> AnchorIndex:
    """Parse and check the anchor log. ``anchor_required``: the log must exist (a key exists or
    the database holds keyed runs / has appended anchors)."""
    idx = AnchorIndex(key_id=key.key_id if key is not None else None, file_present=file_present)
    retired = retired_key_ids()
    if not file_present and anchor_required:
        idx.problems.append("The audit anchor log is missing although an audit key / keyed runs exist "
                            "(deleted or moved): deletion and truncation can no longer be ruled out.")
    prev_seq = 0
    prev_mac = ANCHOR_GENESIS
    chained_seen = False
    for n, line in enumerate(lines, 1):
        try:
            obj = loads_strict(line)
        except (ValueError, DuplicateKeyError, RecursionError) as e:
            idx.problems.append(f"Anchor log line {n} is not valid JSON ({e}).")
            continue
        if not isinstance(obj, dict):
            idx.problems.append(f"Anchor log line {n} is not a JSON object.")
            continue
        # -- line chain ------------------------------------------------------------------
        seq = obj.get("seq")
        if "seq" in obj:
            if not _is_int(seq):
                idx.problems.append(f"Anchor log line {n} has a non-integer seq.")
            else:
                if not chained_seen and seq != 1:
                    idx.problems.append(f"Anchor log starts at seq {seq}: earlier lines were removed.")
                elif chained_seen and seq != prev_seq + 1:
                    idx.problems.append(f"Anchor log line {n}: seq {seq} follows {prev_seq} "
                                        "(lines removed, inserted or reordered).")
                elif obj.get("prev_mac") != (prev_mac if chained_seen else ANCHOR_GENESIS):
                    idx.problems.append(f"Anchor log line {n} (seq {seq}) does not link to the previous line.")
                chained_seen = True
                prev_seq = seq
                prev_mac = obj.get("mac") if isinstance(obj.get("mac"), str) else ""
        elif chained_seen:
            idx.problems.append(f"Anchor log line {n} is unchained but follows chained lines (inserted).")
        # -- MAC ---------------------------------------------------------------------------
        kid = obj.get("key_id")
        rid = obj.get("run_id")
        kind = obj.get("kind")
        mac_ok: bool | None = None
        if key is not None and kid == key.key_id:
            mac_ok = key.check(obj)
        entry = {**obj, "_line": n, "_mac_ok": mac_ok}
        idx.entries.append(entry)
        ra = idx.runs.setdefault(rid, RunAnchors()) if isinstance(rid, str) else None
        label = f"Anchor log line {n} ({kind} {rid})"
        if mac_ok is False:
            msg = f"{label} has an invalid MAC (forged or altered)."
            idx.line_problems.append(msg)
            if ra is not None:
                ra.problems.append(msg)
            else:
                idx.problems.append(msg)
            continue
        if mac_ok is None:
            if isinstance(kid, str) and kid in retired:
                idx.retired_entries += 1
                continue
            idx.unverifiable_entries += 1
            if key is None:
                continue  # no key at all: reported once by the caller (key missing)
            msg = f"{label} is signed with unknown key_id {kid!r} (forged, or a replaced key)."
            idx.line_problems.append(msg)
            if ra is not None:
                ra.foreign.append((kid if isinstance(kid, str) else None, msg))
            else:
                idx.problems.append(msg)
            continue
        idx.valid_entries += 1
        if ra is None or kind not in RECORD_KINDS:
            continue
        if kind == "checkpoint":
            if _is_int(obj.get("last_seq")) and isinstance(obj.get("last_hash"), str) and (
                    ra.checkpoint is None or obj["last_seq"] > ra.checkpoint["last_seq"]):
                ra.checkpoint = entry
            continue
        current = getattr(ra, kind)
        if current is None:
            setattr(ra, kind, entry)
        else:
            same = _comparable(current) == _comparable(entry)
            msg = (f"Duplicate signed {kind} record for run {rid} (line {n}, first at line {current['_line']})"
                   + ("." if same else " with different content; the first one is used."))
            idx.line_problems.append(msg)
            (ra.warnings if same else ra.problems).append(msg)
    idx.head_seq = prev_seq
    if db_head is not None and db_head > prev_seq:
        idx.problems.append(f"Anchor log truncated: this database appended up to anchor seq {db_head}, "
                            f"the log ends at seq {prev_seq}.")
    return idx
