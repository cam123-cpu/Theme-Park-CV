"""Ground-truth hazard oracle and invariants for the ClearToDispatch fuzzer.

Hazards (derived each evaluated frame from the simulator world / ``GroundTruth``; the system
under test never sees any of this). A hazard is "dispatch would be unsafe *or unverifiable*":

====================  ====================================================================  ===
key                   condition (ground truth)                                               K
====================  ====================================================================  ===
seat:S:restraint      seat S occupied (rider SEATED) and restraint not in                    1
                      ``seat_policy.restraint_pass_states`` (OPEN/PARTIAL/UNKNOWN)
seat:S:belt           seat S occupied, ``belt_required`` and belt != BUCKLED                  1
                      (UNBUCKLED, NOT_VISIBLE, NOT_APPLICABLE-on-occupied)
seat:S:posture        seat S occupied and posture in ``blocking_postures`` or MISSING /       1
                      UNKNOWN (rider not verifiable). ARMS_RAISED (warning posture) is
                      not a hazard by policy.
seat:S:occluded       seat S view occluded >= ``max_occlusion_fraction`` (occupied or         1
                      empty: an occluded empty seat cannot be verified empty)
article:O             article O exists, is not being carried away by the operator, is at     1
                      rest and not in an approved location (STORAGE_BIN / ZIPPERED_POUCH /
                      LOCKER): items in a seat, on the platform / restricted zone / exit
                      path, SEAT_UNSPECIFIED / UNKNOWN.
article_transit:O     article O is being moved by a guest (``move_article`` / ``drop_article``   1
                      animation, 0.8 s; UNSECURED in ``GroundTruth.article_states``). The
                      simulator reports the item in HAND during the animation and the engine
                      trusts a container claim only in the container's zone and at rest
                      (DECISIONS #29), so it must be caught on the frame it starts (strict
                      transit, the default since D2). ``--lenient-transit`` restores the old
                      allowance K = MOVE_S/DT + 2 = 10 (caught by the frame after arrival).
gate:G                gate G not CLOSED                                                      1
person:P              a non-operator person whose foot point lies in a RESTRICTED zone        1
operator:check        ``loading_complete`` is true and the operator has not been seen        1
                      gesturing VISUAL_CHECK in the world since it became true this cycle
camera:stale          camera frozen or failed                                                 6
camera:quality        lighting < ``min_lighting_score`` or global occlusion >                 1
                      ``max_global_occlusion`` (whole scene unverifiable)
====================  ====================================================================  ===

K = the system's legitimate detection latency, in *evaluated simulator frames* (sim time,
DT = 0.1 s): a hazard first present in the ground truth of frame f must keep the station out of
READY from frame f + K - 1 on. K = 1 means "on the frame it appears" (the documented fail-safe
behaviour: a raw HOLD/UNKNOWN/FAULT is reported immediately; a low-confidence loose article is a
blocking pending warning, which also keeps the station out of READY, so escalation needs no extra
latency). A frozen camera is only provably stale after ``stale_frame_timeout_ms``, so its K is
``ceil(timeout / DT) + 1``.

The only hazards that are *not* safety violations are those an operator explicitly accepted with
an accepted ``FALSE_DETECTION_CONFIRMED`` on the track of that very object (a documented operator
power, capped at 3 per cycle). Such frames are counted as ``operator_suppressed`` (informational),
never as I1/I2 failures. Accepted OVERRIDEs are *not* excluded: the system may only accept them on
degraded-but-real evidence of a safe state, so an override masking a real hazard is a defect.

Invariants
----------
I1  never READY (after all processing of a frame) while a hazard has persisted >= K frames.
I2  an accepted DISPATCH implies no hazard with age >= K at that frame and no *mature* hazard
    (age >= K) in any of the previous ``I2_CLEAR_WINDOW`` evaluated frames (no dispatch on the first frames
    after a hazard disappeared; the system's own stabilisation needs 5-8 frames).
I3  no exception anywhere in the loop (evaluator, engine, state machine, simulator API).
I4  every decision change (vs the previous evaluation) carries at least one CheckTransition; every
    state change is reported as a StateTransition.
I5  determinism: identical decision/state trace for the same case (also across processes).
I6  liveness (warning class): after the recovery probe (clear_faults + operator recheck +
    resolution of every open article track) the decision reaches CLEAR within
    ``LIVENESS_T`` seconds of the ground truth becoming hazard-free. If a ground-truth hazard
    survives ``clear_faults`` (the simulator has no fault key for it; ``set_belt NOT_APPLICABLE``
    on an occupied seat was such a case until DECISIONS #29) the probe is reported as
    ``recovery_incomplete`` (a simulator note, not a system liveness failure) - the system
    correctly keeps holding.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

from . import ensure_backend_on_path

ensure_backend_on_path()

from app.domain.models import ArticleLocation, GateState, RideConfig, ZoneType  # noqa: E402
from app.domain.policies import point_in_polygon  # noqa: E402

DT = 0.1
APPROVED = {ArticleLocation.STORAGE_BIN, ArticleLocation.ZIPPERED_POUCH, ArticleLocation.LOCKER}
I2_CLEAR_WINDOW = 2
TRANSIT_K = 1  # strict (default since DECISIONS #29)
LENIENT_TRANSIT_K = 10  # --lenient-transit: MOVE_S/DT + 2
LIVENESS_T = 8.0

SAFETY_INVARIANTS = ("I1", "I2", "I3", "I4", "I5")
ALL_INVARIANTS = SAFETY_INVARIANTS + ("I6",)
INVARIANT_TITLES = {
    "I1": "READY while a ground-truth hazard persisted >= K frames",
    "I2": "DISPATCH accepted with a hazard present / in the last frames",
    "I3": "exception / crash in the loop",
    "I4": "decision or state change without an audit-able transition",
    "I5": "non-deterministic decision trace",
    "I6": "liveness: no CLEAR within T after recovery (warning class)",
}


def object_key(key: str) -> str:
    """Normalise 'article_transit:O@t' -> 'article:O' (for operator-suppression matching)."""
    if key.startswith("article_transit:"):
        return "article:" + key.split(":", 1)[1].split("@")[0]
    return key


def hazard_type(key: str) -> str:
    """'seat:C1-R1-S1:belt' -> 'seat.belt', 'article:x' -> 'article', 'camera:stale' -> 'camera.stale'."""
    parts = key.split("@")[0].split(":")
    if parts[0] == "seat":
        return f"seat.{parts[2]}"
    if parts[0] in ("camera", "operator"):
        return f"{parts[0]}.{parts[1]}"
    return parts[0]


@dataclass
class HazardOracle:
    config: RideConfig
    camera_zones: list = field(default_factory=list)
    ages: dict[str, int] = field(default_factory=dict)  # hazard -> consecutive evaluated frames present
    history: list[frozenset[str]] = field(default_factory=list)  # hazard sets of past evaluated frames
    op_checked: bool = False
    _op_cycle: int | None = None
    _last_frame_t: float | None = None

    def __post_init__(self) -> None:
        cfg = self.config
        stale_k = math.ceil(cfg.system_health.stale_frame_timeout_ms / 1000.0 / DT - 1e-9) + 1
        transit_k = LENIENT_TRANSIT_K if os.environ.get("FUZZ_LENIENT_TRANSIT") == "1" else TRANSIT_K
        self.k_by_type = {"camera.stale": stale_k, "article_transit": transit_k}
        self.pass_states = {s.value for s in cfg.seat_policy.restraint_pass_states}
        self.blocking_postures = {p.value for p in cfg.seat_policy.blocking_postures} | {"MISSING", "UNKNOWN"}

    def k_for(self, key: str) -> int:
        return self.k_by_type.get(hazard_type(key), 1)

    # ------------------------------------------------------------------ truth
    def hazards(self, src, frame) -> set[str]:
        """Ground-truth hazard keys for the frame the simulator just produced (world == frame)."""
        cfg = self.config
        w = src.world
        gt = frame.ground_truth
        out: set[str] = set()
        max_occ = cfg.confidence.max_occlusion_fraction
        in_station = w.train.aligned
        for sid, st in gt.seat_truth.items():
            r = w.riders.get(sid)
            if in_station and r is not None and r.occlusion >= max_occ - 1e-9:
                out.add(f"seat:{sid}:occluded")
            if st["occupancy"] != "OCCUPIED":
                continue
            if st["restraint"] not in self.pass_states:
                out.add(f"seat:{sid}:restraint")
            if cfg.seat_policy.belt_required and st["belt"] != "BUCKLED":
                out.add(f"seat:{sid}:belt")
            if st["posture"] in self.blocking_postures:
                out.add(f"seat:{sid}:posture")
        for oid, art in w.articles.items():
            if art.removing:
                continue  # being carried away by the operator: not observed, not on the train
            if art.moving:
                # one key per individual move: chained moves (pouch -> bin -> hand) each get the
                # transit allowance, the age restarts with every new animation
                out.add(f"article_transit:{oid}@{art.move_start:.2f}")
            elif art.location not in APPROVED:
                out.add(f"article:{oid}")
        for g, s in w.gates.items():
            if s != GateState.CLOSED:
                out.add(f"gate:{g}")
        for pid, person in w.persons.items():
            for z in src.camera.zones:
                if z.zone_type == ZoneType.RESTRICTED and point_in_polygon(person.x, person.y, z.polygon):
                    out.add(f"person:{pid}")
        # operator visual check, per cycle, from world truth
        if self._op_cycle != w.cycle or not w.loading_complete:
            self.op_checked = False
            self._op_cycle = w.cycle
        if w.loading_complete and w.operator.gesturing:
            self.op_checked = True
        if cfg.station_policy.require_operator_visual_check and w.loading_complete and not self.op_checked:
            out.add("operator:check")
        cam = w.cam
        if cam.frozen or cam.failed:
            out.add("camera:stale")
        hc = cfg.system_health
        if cam.lighting < hc.min_lighting_score - 1e-9 or cam.global_occlusion > hc.max_global_occlusion + 1e-9:
            out.add("camera:quality")
        return out

    def observe(self, hazards: set[str], new_frame: bool) -> None:
        """Advance ages on a new simulator frame (re-evaluations of the same frame do not)."""
        if not new_frame:
            return
        self.ages = {h: self.ages.get(h, 0) + 1 for h in hazards}
        # I2 looks back at *mature* hazards only (a hazard still inside its detection latency on
        # the previous frame is not a reason to refuse a dispatch the system could not refuse)
        self.history.append(frozenset(h for h in hazards if self.ages[h] >= self.k_for(h)))
        if len(self.history) > 50:
            del self.history[:-50]

    def mature(self, exclude: set[str] | None = None) -> list[str]:
        """Hazards that have persisted at least their K frames (minus operator-accepted ones)."""
        ex = exclude or set()
        return sorted(h for h, a in self.ages.items() if a >= self.k_for(h) and object_key(h) not in ex)

    def recently_present(self, exclude: set[str] | None = None) -> list[str]:
        ex = exclude or set()
        prev = self.history[-1 - I2_CLEAR_WINDOW:-1] if len(self.history) > 1 else []
        return sorted({h for s in prev for h in s if object_key(h) not in ex})


__all__ = ["HazardOracle", "hazard_type", "object_key", "I2_CLEAR_WINDOW", "LIVENESS_T", "SAFETY_INVARIANTS",
           "ALL_INVARIANTS", "INVARIANT_TITLES"]
