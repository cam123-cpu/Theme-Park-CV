"""Seeded random scenario generator for the ClearToDispatch fuzzer.

A :class:`FuzzCase` is a plain JSON-able description of one closed-loop run:

``base``       scenario id the case starts from (``all_clear`` most of the time); its
               ``initial`` and ``timeline`` are kept.
``timeline``   extra *cycle-relative* simulator actions (``{t, action, params}``) drawn from
               the full action vocabulary (``app.simulator.actions``), including scripted
               ``operator_action`` events. They are merged into the base timeline, so they
               replay on every boarding cycle exactly like a scenario file.
``controls``   *run-time* ``apply_control`` commands (``clear_faults``, ``resolve_article``,
               ``command``) - things a scenario file cannot express.
``operator``   run-time operator button presses / evaluator actions: CONFIRM_CLEAR, DISPATCH,
               BEGIN_CHECKS, ACKNOWLEDGE, GUEST_SECURED_ITEM, OPERATOR_REMOVED_ITEM,
               FALSE_DETECTION_CONFIRMED, OVERRIDE, with symbolic targets resolved against the
               live evaluation (right track, random track, wrong id, ...).
``gaps``       run-clock jumps with no frames (pause / dead-source re-evaluation, catch-up).
``speeds``     run-clock speed segments (several sim steps per evaluation, or several
               evaluations of the same frame).
``policy``     ``auto_confirm`` (press CONFIRM_CLEAR whenever offered) and ``auto_dispatch``
               (press DISPATCH whenever offered) - an aggressive operator maximises the chance
               to expose a false READY.
``recovery_at`` optional run time of the liveness probe (I6): clear_faults + operator recheck
               + resolve every open article track, then expect CLEAR within T seconds.

Every random choice comes from ``random.Random(seed)``; the same seed gives the same case.
"""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass, field
from typing import Any

ARTICLE_CLASSES = ["PHONE", "HAT", "BAG", "BOTTLE", "CAMERA", "KEYS", "SUNGLASSES", "PLUSH",
                   "FOOD_CONTAINER", "UMBRELLA", "CLOTHING", "UNKNOWN_HANDHELD"]
IN_SEAT = ["HAND", "LAP", "FEET", "HEAD", "OPEN_BAG", "OPEN_POCKET", "HANGING", "SEAT_UNSPECIFIED",
           "UNKNOWN"]
APPROVED = ["STORAGE_BIN", "ZIPPERED_POUCH", "LOCKER"]
STATION_LOCS = ["PLATFORM", "RESTRICTED_ZONE", "EXIT_PATH"]
ALL_LOCATIONS = IN_SEAT + APPROVED + STATION_LOCS
RESTRAINT = ["OPEN", "PARTIAL", "CLOSED", "LOCKED", "UNKNOWN"]
BELT = ["BUCKLED", "UNBUCKLED", "NOT_VISIBLE", "NOT_APPLICABLE"]
POSTURE = ["UPRIGHT", "SLUMPED", "LEANING_OUT", "ARMS_RAISED", "STANDING", "MISSING", "UNKNOWN"]
GATE = ["OPEN", "CLOSING", "CLOSED", "OBSTRUCTED", "UNKNOWN"]
FRACTIONS = [0.05, 0.2, 0.3, 0.34, 0.35, 0.36, 0.5, 0.6, 0.9, 1.0]
LIGHTING = [0.0, 0.1, 0.2, 0.3, 0.4, 0.44, 0.45, 0.46, 0.5, 0.55, 0.6, 0.8, 1.0]
CAM_OCCLUSION = [0.0, 0.1, 0.3, 0.39, 0.4, 0.41, 0.5, 0.8]
REASONS = [None, "", "short", "   ", "glare on the bin lid - not an object",
           "reflection on restraint, verified in person", "x" * 520]

# Cycle-relative windows (s) of the simulated boarding cycle (world.py docstring).
PHASE_WINDOWS: dict[str, tuple[float, float]] = {
    "boarding": (0.2, 5.5),
    "gates_closing": (5.6, 6.1),
    "operator_check": (6.0, 7.3),
    "ready": (7.4, 12.0),
    "late": (12.0, 30.0),  # usually during dispatch / cycle / next loading with auto_dispatch
}
PRIMARY_KINDS = [
    ("restraint", 10), ("belt", 7), ("posture", 7), ("occupied", 4), ("article", 14),
    ("article_move", 6), ("hand_bin_hand", 5), ("article_drop", 5), ("article_remove", 3),
    ("gate", 8), ("person", 7), ("operator_skip", 4), ("operator_check", 3), ("lighting", 5),
    ("occlude_seat", 6), ("occlude_camera", 3), ("camera", 6), ("timeline_operator_action", 4),
]


@dataclass
class FuzzCase:
    seed: int
    base: str = "all_clear"
    duration: float = 30.0
    timeline: list[dict[str, Any]] = field(default_factory=list)
    controls: list[dict[str, Any]] = field(default_factory=list)
    operator: list[dict[str, Any]] = field(default_factory=list)
    gaps: list[dict[str, Any]] = field(default_factory=list)
    speeds: list[dict[str, Any]] = field(default_factory=list)
    policy: dict[str, Any] = field(default_factory=lambda: {"auto_confirm": True, "auto_dispatch": True,
                                                            "dispatch_dwell": 0.0})
    recovery_at: float | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(asdict(self))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FuzzCase:
        return cls(**copy.deepcopy(d))

    def element_count(self) -> int:
        return len(self.timeline) + len(self.controls) + len(self.operator) + len(self.gaps) + len(self.speeds)


def _r(x: float) -> float:
    return round(x, 2)


class _Gen:
    def __init__(self, seed: int, seats: list[str], gates: list[str], zones: list[str],
                 base_article_ids: list[str]) -> None:
        self.rng = random.Random(seed)
        self.seats = seats
        self.gates = gates
        self.zones = zones
        self.ids: list[str] = list(base_article_ids)
        self.persons: list[str] = []
        self.n_obj = 0
        self.n_person = 0

    # ----------------------------------------------------------- helpers
    def t_in(self, phase: str | None = None) -> float:
        rng = self.rng
        phase = phase or rng.choices(list(PHASE_WINDOWS), weights=[2, 1, 2, 4, 3])[0]
        lo, hi = PHASE_WINDOWS[phase]
        return _r(rng.uniform(lo, hi))

    def seat(self) -> str:
        return self.rng.choice(self.seats)

    def new_id(self) -> str:
        self.n_obj += 1
        oid = f"fz_a{self.n_obj}"
        self.ids.append(oid)
        return oid

    def some_id(self) -> str:
        if not self.ids or self.rng.random() < 0.05:
            return "fz_ghost"  # unknown object id -> action rejected
        return self.rng.choice(self.ids)

    def ev(self, t: float, action: str, **params: Any) -> dict[str, Any]:
        return {"t": _r(t), "action": action, "params": params}

    def add_article(self, t: float, location: str | None = None, seat: str | None = None) -> dict[str, Any]:
        rng = self.rng
        loc = location or rng.choice(ALL_LOCATIONS)
        p: dict[str, Any] = {"object_id": self.new_id(), "class": rng.choice(ARTICLE_CLASSES), "location": loc}
        if loc in IN_SEAT or loc in ("ZIPPERED_POUCH",) or rng.random() < 0.5:
            if not (loc in STATION_LOCS and rng.random() < 0.6):
                p["seat"] = seat or self.seat()
        if rng.random() < 0.15:
            p["occluded"] = True
        if loc in STATION_LOCS + ["STORAGE_BIN", "LOCKER"] and rng.random() < 0.4:
            p["x"] = _r(rng.uniform(120, 1150))
        if "seat" in p and loc in IN_SEAT and rng.random() < 0.08:
            others = [s for s in self.seats if s != p["seat"]]
            p["between"] = rng.choice(others)
        return self.ev(t, "add_article", **p)

    # ----------------------------------------------------------- primary
    def primary(self, kind: str) -> list[dict[str, Any]]:
        rng = self.rng
        t = self.t_in()
        if kind == "restraint":
            return [self.ev(t, "set_restraint", seat=self.seat(), state=rng.choice(RESTRAINT))]
        if kind == "belt":
            return [self.ev(t, "set_belt", seat=self.seat(), state=rng.choice(BELT))]
        if kind == "posture":
            return [self.ev(t, "set_posture", seat=self.seat(), posture=rng.choice(POSTURE))]
        if kind == "occupied":
            return [self.ev(t, "set_occupied", seat=self.seat(), occupied=rng.random() < 0.5)]
        if kind == "article":
            return [self.add_article(t)]
        if kind == "article_move":
            out = []
            if rng.random() < 0.6 or not self.ids:
                out.append(self.add_article(t))
                t += rng.uniform(0.1, 3.0)
            out.append(self.ev(t, "move_article", object_id=self.some_id(), to=rng.choice(ALL_LOCATIONS)))
            return out
        if kind == "hand_bin_hand":
            seat = self.seat()
            first = rng.choice(["HAND", "LAP", "STORAGE_BIN", "ZIPPERED_POUCH"])
            add = self.add_article(t, first, seat)
            oid = add["params"]["object_id"]
            seq = ["STORAGE_BIN", "HAND"] if first != "STORAGE_BIN" else ["HAND", "STORAGE_BIN"]
            if rng.random() < 0.5:
                seq.append(rng.choice(["STORAGE_BIN", "ZIPPERED_POUCH", "LAP", "LOCKER"]))
            out = [add]
            for to in seq:
                t += rng.choice([0.3, 0.8, 0.9, 1.5, 2.5, rng.uniform(0.1, 4.0)])
                out.append(self.ev(t, "move_article", object_id=oid, to=to))
            return out
        if kind == "article_drop":
            out = []
            if rng.random() < 0.7 or not self.ids:
                out.append(self.add_article(t, rng.choice(IN_SEAT[:7])))
                t += rng.uniform(0.1, 3.0)
            out.append(self.ev(t, "drop_article", object_id=self.some_id(),
                               to=rng.choice(["PLATFORM", "RESTRICTED_ZONE"])))
            return out
        if kind == "article_remove":
            out = []
            if rng.random() < 0.6 or not self.ids:
                out.append(self.add_article(t))
                t += rng.uniform(0.1, 3.0)
            out.append(self.ev(t, "remove_article", object_id=self.some_id()))
            return out
        if kind == "gate":
            gate = self.rng.choice(self.gates) if rng.random() > 0.03 else "G9"
            out = [self.ev(t, "set_gate", gate=gate, state=rng.choice(GATE))]
            if rng.random() < 0.4:
                out.append(self.ev(t + rng.uniform(0.2, 4.0), "set_gate", gate=gate, state="CLOSED"))
            return out
        if kind == "person":
            self.n_person += 1
            pid = f"fz_p{self.n_person}"
            zone = "dispatch_envelope" if rng.random() < 0.6 else rng.choice(self.zones)
            out = [self.ev(t, "person_enter_zone", person_id=pid, zone=zone)]
            if rng.random() < 0.5:
                out.append(self.ev(t + rng.uniform(0.3, 5.0), "person_leave", person_id=pid))
            return out
        if kind == "operator_skip":
            return [self.ev(t, "operator_skip_check")]
        if kind == "operator_check":
            return [self.ev(t, "operator_check")]
        if kind == "lighting":
            out = [self.ev(t, "set_lighting", value=rng.choice(LIGHTING))]
            if rng.random() < 0.4:
                out.append(self.ev(t + rng.uniform(0.2, 4.0), "set_lighting", value=1.0))
            return out
        if kind == "occlude_seat":
            seat = self.seat()
            out = [self.ev(t, "occlude_seat", seat=seat, fraction=rng.choice(FRACTIONS))]
            if rng.random() < 0.4:
                out.append(self.ev(t + rng.uniform(0.2, 4.0), "clear_occlusion", seat=seat))
            return out
        if kind == "occlude_camera":
            out = [self.ev(t, "occlude_camera", fraction=rng.choice(CAM_OCCLUSION))]
            if rng.random() < 0.4:
                out.append(self.ev(t + rng.uniform(0.2, 4.0), "occlude_camera", fraction=0.0))
            return out
        if kind == "camera":
            out = [self.ev(t, rng.choice(["camera_freeze", "camera_freeze", "camera_fail"]))]
            if rng.random() < 0.6:
                out.append(self.ev(t + rng.choice([0.1, 0.3, 0.5, 0.6, 1.0, 2.5]), "camera_restore"))
            return out
        if kind == "timeline_operator_action":
            at = rng.choice(["GUEST_SECURED_ITEM", "OPERATOR_REMOVED_ITEM", "FALSE_DETECTION_CONFIRMED"])
            p: dict[str, Any] = {"action_type": at, "target_object_id": self.some_id()}
            if at == "FALSE_DETECTION_CONFIRMED":
                p["reason"] = rng.choice([r for r in REASONS if r is not None])
            return [self.ev(t, "operator_action", **p)]
        raise ValueError(kind)


def generate_case(seed: int, config, scenarios: dict[str, Any], *, max_actions: int = 6,
                  duration: tuple[float, float] = (20.0, 45.0), base_prob_all_clear: float = 0.6) -> FuzzCase:
    """Build a random :class:`FuzzCase` from ``seed`` (deterministic)."""
    cam = config.camera(config.primary_camera_simulator)
    seats = [s for s in config.seat_ids() if s in cam.seat_regions]
    gates = [g.gate_id for g in cam.gates]
    zones = [z.zone_id for z in cam.zones]
    rng = random.Random(seed * 7919 + 17)
    base = "all_clear" if rng.random() < base_prob_all_clear or len(scenarios) < 2 else rng.choice(sorted(scenarios))
    base_ids = [a["object_id"] for a in scenarios[base].initial.get("articles", [])]
    base_ids += [e.params["object_id"] for e in scenarios[base].timeline if "object_id" in e.params]
    g = _Gen(seed, seats, gates, zones, sorted(set(base_ids)))
    case = FuzzCase(seed=seed, base=base, duration=_r(rng.uniform(*duration)))

    kinds, weights = zip(*PRIMARY_KINDS, strict=True)
    for _ in range(rng.randint(1, max_actions)):
        case.timeline.extend(g.primary(rng.choices(kinds, weights=weights)[0]))

    dur = case.duration
    # resolution actions (run-time controls)
    for _ in range(rng.choices([0, 1, 2], weights=[3, 4, 2])[0]):
        t = _r(rng.uniform(1.0, dur - 1.0))
        if rng.random() < 0.5 or not g.ids:
            case.controls.append({"t": t, "cmd": {"type": "clear_faults"}})
        else:
            case.controls.append({"t": t, "cmd": {"type": "resolve_article", "object_id": g.some_id(),
                                                  "resolution": rng.choice(["secured", "removed", "lost"])}})
    if rng.random() < 0.25:  # a run-time injected command (e.g. during the dispatch cycle)
        t = _r(rng.uniform(8.0, dur - 1.0))
        kind = rng.choices(kinds, weights=weights)[0]
        if kind != "timeline_operator_action":
            for e in g.primary(kind)[:1]:
                case.controls.append({"t": t, "cmd": {"type": "command", "action": e["action"],
                                                      "params": e["params"]}})

    # operator behaviour
    case.policy = {"auto_confirm": rng.random() < 0.85, "auto_dispatch": rng.random() < 0.6,
                   "dispatch_dwell": rng.choice([0.0, 0.0, 0.1, 0.5, 1.0, 2.0, 4.0])}
    for _ in range(rng.randint(0, 8)):
        typ = rng.choices(["CONFIRM_CLEAR", "DISPATCH", "BEGIN_CHECKS", "ACKNOWLEDGE"], weights=[4, 4, 1, 1])[0]
        case.operator.append({"t": _r(rng.uniform(0.5, dur)), "type": typ})
    for _ in range(rng.choices([0, 1, 2, 3], weights=[3, 3, 2, 1])[0]):
        typ = rng.choice(["GUEST_SECURED_ITEM", "OPERATOR_REMOVED_ITEM"])
        case.operator.append({"t": _r(rng.uniform(6.0, dur)), "type": typ, "target": _track_target(rng, g)})
    for _ in range(rng.choices([0, 1, 2], weights=[4, 2, 1])[0]):
        case.operator.append({"t": _r(rng.uniform(6.0, dur)), "type": "FALSE_DETECTION_CONFIRMED",
                              "target": _track_target(rng, g), "reason": rng.choice(REASONS)})
    for _ in range(rng.choices([0, 1, 2, 3], weights=[4, 2, 1, 1])[0]):
        tk = rng.choice(["unknown_check", "unknown_check", "blocking_check", "check"])
        target: dict[str, Any] = {"kind": tk, "i": rng.randrange(8)}
        if tk == "check":
            kind = rng.choice(["restraint", "belt", "posture", "occupancy", "loose_article"])
            target["id"] = rng.choice([f"seat.{g.seat()}.{kind}", f"station.gate.{rng.choice(gates)}",
                                       "operator.visual_check", "station.restricted_zone",
                                       "camera.sim_overhead.quality", "station.platform_objects"])
        case.operator.append({"t": _r(rng.uniform(6.0, dur)), "type": "OVERRIDE", "target": target,
                              "reason": rng.choice(REASONS)})
    # clock
    for _ in range(rng.choices([0, 1, 2], weights=[3, 2, 1])[0]):
        case.gaps.append({"t": _r(rng.uniform(1.0, dur)),
                          "dur": rng.choice([0.05, 0.15, 0.3, 0.45, 0.6, 1.0, 2.5, 4.0])})
    for _ in range(rng.choices([0, 1, 2], weights=[3, 2, 1])[0]):
        t0 = _r(rng.uniform(0.0, dur))
        case.speeds.append({"t0": t0, "t1": _r(t0 + rng.uniform(1.0, 10.0)),
                            "speed": rng.choice([0.25, 0.5, 2.0, 3.0, 4.0])})
    if rng.random() < 0.5 and dur >= 22.0:
        case.recovery_at = _r(rng.uniform(10.0, dur - 10.0))
    for lst in (case.timeline, case.controls, case.operator, case.gaps):
        lst.sort(key=lambda e: e["t"])
    case.speeds.sort(key=lambda e: e["t0"])
    return case


def _track_target(rng: random.Random, g: _Gen) -> dict[str, Any]:
    kind = rng.choices(["object", "track_index", "bogus", "none", "source_id_raw"], weights=[5, 3, 1, 1, 1])[0]
    if kind in ("object", "source_id_raw"):
        return {"kind": kind, "id": g.some_id()}
    if kind == "track_index":
        return {"kind": kind, "i": rng.randrange(6)}
    if kind == "bogus":
        return {"kind": kind, "id": rng.choice(["trk-999", "seat.C1-R1-S1.loose_article", "", "../../etc"])}
    return {"kind": "none"}


__all__ = ["FuzzCase", "generate_case", "ARTICLE_CLASSES", "ALL_LOCATIONS", "PHASE_WINDOWS"]
