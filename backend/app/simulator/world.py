"""Deterministic 2D station world (virtual overhead camera, 1280x720).

The world owns all simulated truth: riders (one slot per seat), articles,
gates, platform persons, the operator, the train and the camera. It advances in
fixed ``dt`` steps from ``tick``; nothing here reads the wall clock or uses an
unseeded RNG.

Boarding cycle timing (cycle-relative seconds, 12 seats):

* seat ``i`` (config seat order C1-R1-S1, C1-R1-S2, C1-R2-S1, ...) locks at
  ``1.0 + 0.4*i``; its rider walks from the load platform for 0.9 s and sits
  0.4 s before the lock, the belt buckles 0.15 s before and the restraint goes
  PARTIAL 0.3 s before. Seats therefore verify one after another.
* gates start CLOSING at 5.6 s and are CLOSED at 6.1 s (``loading_complete``
  latches true from then on for the rest of the cycle, even if a gate is later
  forced open by a fault).
* the operator walks out at 5.0 s (1.0 s), holds VISUAL_CHECK 6.0-7.2 s (so it
  is observed for >1 s after ``loading_complete``, avoiding a HOLD flash while
  the operator is still walking), and walks back (1.0 s) - READY_WAIT ~8.2 s.
* unload: train returns in 1.2 s, riders exit 0.12 s apart (fits unloading_s=4).

Phases: BOARDING, GATES_CLOSING, OPERATOR_CHECK, READY_WAIT, DISPATCHED,
RETURNING, UNLOADING.
"""

from __future__ import annotations

import random
from typing import Any

from app.domain.models import (
    ArticleClass,
    ArticleLocation,
    BeltState,
    CameraConfig,
    GateState,
    Posture,
    RestraintState,
    RideConfig,
    parse_seat_id,
)

from .entities import (
    APPROVED_LOCATIONS,
    BUCKLE_LEAD,
    CHECK_POS,
    DT,
    EXIT_DELAY,
    EXIT_STEP,
    EXIT_WALK_S,
    GATE_CLOSING_S,
    GATES_PAD,
    INITIAL_KEYS,
    LOCK_STEP,
    LOCK_T0,
    MOVE_S,
    OP_GESTURE_S,
    OP_LEAD_S,
    OP_WALK_S,
    PALETTE_SIZE,
    PANEL_POS,
    PARTIAL_LEAD,
    PERSON_WALK_S,
    RETURN_FROM,
    RETURN_S,
    SIT_LEAD,
    TRAIN_ACCEL,
    TRAIN_OFFSCREEN,
    WALK_S,
    ActionError,
    Article,
    CameraState,
    Operator,
    Person,
    Rider,
    Train,
)
from .geometry import (
    IN_SEAT_LOCATIONS,
    Rect,
    article_rect,
    ease,
    lerp,
    lerp_rect,
    person_rect,
    poly_bounds,
    rect_center,
    shift,
)

_OPERATOR_IDLE_MODES = ("PANEL", "TO", "STAND", "RETURN")


class World:
    def __init__(self, config: RideConfig, camera: CameraConfig, extra_cameras: tuple[str, ...] = ()) -> None:
        self.config = config
        self.camera = camera
        # Other simulated cameras (multi-camera mode). Their per-camera condition lives in
        # ``view_states``; ``cam`` is the primary camera's state (and the station lighting).
        self.extra_camera_ids: tuple[str, ...] = tuple(c for c in extra_cameras if c != camera.camera_id)
        self.view_states: dict[str, CameraState] = {c: CameraState() for c in self.extra_camera_ids}
        self.seat_ids = [s for s in config.seat_ids() if s in camera.seat_regions]
        self.seat_rects: dict[str, Rect] = {s: poly_bounds(camera.seat_regions[s]) for s in self.seat_ids}
        self.zone_rects: dict[str, Rect] = {z.zone_id: poly_bounds(z.polygon) for z in camera.zones}
        self.gate_ids = [g.gate_id for g in camera.gates]
        n = len(self.seat_ids)
        self.gates_close_t = LOCK_T0 + LOCK_STEP * max(0, n - 1) + GATES_PAD
        self.gates_closed_t = self.gates_close_t + GATE_CLOSING_S
        self.op_start_t = self.gates_close_t - OP_LEAD_S
        self.t = 0.0
        self.cycle = 0
        self.cycle_start = 0.0
        self.rng = random.Random(0)
        self.riders: dict[str, Rider] = {}
        self.articles: dict[str, Article] = {}
        self.removed: dict[str, str | None] = {}  # operator-removed object -> owner
        self.gates: dict[str, GateState] = {}
        self.gate_auto: set[str] = set()
        self.gates_locked = False
        self.persons: dict[str, Person] = {}
        self.operator = Operator()
        self.train = Train()
        self.cam = CameraState()
        self.faults: dict[str, str] = {}  # fault key -> label (insertion ordered)
        self.initial_occupied: dict[str, bool] = {}
        self.loading_latched = False
        self.unloading_start: float | None = None
        self.persist_skip = False

    # ------------------------------------------------------------------ setup
    def reset_cycle(self, initial: dict[str, Any], seed: int, cycle: int) -> None:
        unknown = set(initial) - INITIAL_KEYS
        if unknown:
            raise ValueError(f"unknown scenario initial keys: {sorted(unknown)}")
        self.cycle = cycle
        self.cycle_start = self.t
        self.rng = random.Random(seed * 1009 + cycle * 7919)
        empty = set(initial.get("empty_seats", []))
        overrides = {k: RestraintState(v) for k, v in initial.get("restraint_overrides", {}).items()}
        self.riders = {}
        self.faults = {}
        for i, sid in enumerate(self.seat_ids):
            occupied = sid not in empty
            r = Rider(
                seat_id=sid,
                index=i,
                occupied=occupied,
                lock_at=LOCK_T0 + LOCK_STEP * i,
                palette=self.rng.randrange(PALETTE_SIZE),
                stage="WAITING" if occupied else "EMPTY",
                belt=BeltState.UNBUCKLED if occupied else BeltState.NOT_APPLICABLE,
            )
            if sid in overrides:
                r.restraint_target = overrides[sid]
                if overrides[sid] not in (RestraintState.LOCKED, RestraintState.CLOSED):
                    self.faults[f"seat:{sid}:restraint"] = f"restraint_override {sid}={overrides[sid]}"
            self.riders[sid] = r
        self.initial_occupied = {s: r.occupied for s, r in self.riders.items()}
        self.articles = {}
        self.removed = {}
        for spec in initial.get("articles", []):
            art = self.make_article(spec)
            self.articles[art.object_id] = art
            if art.location not in APPROVED_LOCATIONS:
                self.faults[f"article:{art.object_id}"] = f"article {art.object_id} {art.location}"
        self.gates = {g: GateState.OPEN for g in self.gate_ids}
        self.gate_auto = set(self.gate_ids)
        self.gates_locked = False
        self.persons = {}
        skip = bool(initial.get("skip_operator_check", False)) or self.persist_skip
        self.operator = Operator(skip=skip)
        if skip:
            self.faults["operator:check"] = "operator_skip_check"
        self.train = Train(mode_start=self.t)
        self.cam = CameraState(lighting=float(initial.get("lighting", 1.0)))
        self.view_states = {c: CameraState() for c in self.extra_camera_ids}
        if self.cam.lighting < 0.6:
            self.faults["camera:lighting"] = f"set_lighting {self.cam.lighting:.2f}"
        self.loading_latched = False
        self.unloading_start = None

    def make_article(self, spec: dict[str, Any]) -> Article:
        """Build an article from a spec. Bad input raises ActionError (a ValueError), so an
        ``add_article`` control is rejected cleanly instead of escaping ``step()``."""
        seat = spec.get("seat")
        if seat is not None and seat not in self.seat_rects:
            raise ActionError(f"unknown seat {seat!r} for article {spec.get('object_id')!r}")
        try:
            return Article(
                object_id=str(spec["object_id"]),
                cls=ArticleClass(spec["class"]),
                location=ArticleLocation(spec["location"]),
                owner=seat,
                home_seat=seat,
                occluded=bool(spec.get("occluded", False)),
                anchor_x=float(spec["x"]) if spec.get("x") is not None else None,
                between_seat=self._between(spec),
            )
        except ActionError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise ActionError(f"invalid article spec {spec.get('object_id')!r}: {exc}") from exc

    def _between(self, spec: dict[str, Any]) -> str | None:
        other = spec.get("between")
        if other is None:
            return None
        if spec.get("seat") is None or other not in self.seat_rects or other == spec.get("seat"):
            raise ActionError(f"invalid 'between' seat {other!r} for article {spec.get('object_id')!r}")
        return str(other)

    # ------------------------------------------------------------- properties
    @property
    def cycle_t(self) -> float:
        return self.t - self.cycle_start

    @property
    def phase(self) -> str:
        if self.train.mode in ("DEPARTING", "AWAY"):
            return "DISPATCHED"
        if self.train.mode == "RETURNING":
            return "RETURNING"
        if self.unloading_start is not None:
            return "UNLOADING"
        ct = self.cycle_t
        if ct < self.gates_close_t - 1e-9:
            return "BOARDING"
        if ct < self.gates_closed_t - 1e-9:
            return "GATES_CLOSING"
        op = self.operator
        if op.mode not in _OPERATOR_IDLE_MODES or (not op.check_done and not op.skip):
            return "OPERATOR_CHECK"
        return "READY_WAIT"

    @property
    def loading_complete(self) -> bool:
        return self.loading_latched and self.phase not in ("DISPATCHED", "RETURNING", "UNLOADING")

    def seat_in_row(self, seat: str) -> int:
        return parse_seat_id(seat)[2]

    # ---------------------------------------------------------------- cameras
    @property
    def camera_ids(self) -> list[str]:
        return [self.camera.camera_id, *self.extra_camera_ids]

    def has_camera(self, camera_id: str) -> bool:
        return camera_id == self.camera.camera_id or camera_id in self.view_states

    def cam_state(self, camera_id: str | None) -> CameraState:
        """Condition of one camera (None or the primary id -> the primary camera)."""
        if camera_id is None or camera_id == self.camera.camera_id:
            return self.cam
        return self.view_states[camera_id]

    def effective_lighting(self, state: CameraState) -> float:
        return self.cam.lighting * (1.0 - state.glare)

    # --------------------------------------------------------------- geometry
    def rider_walk_pos(self, r: Rider) -> tuple[float, float] | None:
        """Foot point of a walking/exiting rider (None when seated/absent)."""
        sx1, sy1, sx2, sy2 = self.seat_rects[r.seat_id]
        cx, cy = (sx1 + sx2) / 2, (sy1 + sy2) / 2
        if r.stage == "WALKING":
            u = ease((self.cycle_t - (r.lock_at - SIT_LEAD - WALK_S)) / WALK_S)
            if u < 0.6:
                return cx, lerp(610.0, 488.0, u / 0.6)
            return cx, lerp(488.0, cy + 20, (u - 0.6) / 0.4)
        if r.stage == "EXITING" and r.exit_start is not None:
            u = ease((self.t - r.exit_start) / EXIT_WALK_S)
            return cx, lerp(cy, 180.0, u)
        return None

    def article_home_rect(self, art: Article, location: ArticleLocation) -> Rect:
        seat = art.home_seat
        rect = self.seat_rects.get(seat) if seat else None
        r = article_rect(
            art.cls, location, art.object_id, rect, self.seat_in_row(seat) if seat else 1,
            art.anchor_x, self.zone_rects,
        )
        if art.between_seat and seat and location in IN_SEAT_LOCATIONS:
            # Exactly on the boundary between two seats: centred on the midpoint of their centres.
            (ax, ay), (bx, by) = rect_center(rect), rect_center(self.seat_rects[art.between_seat])
            w, h = r[2] - r[0], r[3] - r[1]
            mx, my = (ax + bx) / 2, (ay + by) / 2
            r = (mx - w / 2, my - h / 2, mx + w / 2, my + h / 2)
        if location in IN_SEAT_LOCATIONS:
            r = shift(r, self.train.offset_x)
        return r

    def article_rect(self, art: Article) -> Rect:
        target = art.move_target_rect
        if art.moving and art.move_from is not None:
            if target is None:
                target = self.article_home_rect(art, art.move_to or art.location)
            return lerp_rect(art.move_from, target, ease((self.t - art.move_start) / MOVE_S))
        return self.article_home_rect(art, art.location)

    def article_visible(self, art: Article) -> bool:
        """Visible to the camera (seat items only once the owner sits, train in station)."""
        if art.removing:
            return False
        in_seat = art.location in IN_SEAT_LOCATIONS and not art.moving
        if in_seat and not self.train.aligned:
            return False
        if in_seat and art.home_seat:
            r = self.riders.get(art.home_seat)
            if r is not None and r.occupied and not r.seated:
                return False
        return True

    def operator_rect(self) -> Rect:
        return person_rect(self.operator.x, self.operator.y)

    # ------------------------------------------------------------------- tick
    def tick(self, dt: float = DT) -> None:
        self.t = round(self.t + dt, 6)
        self._tick_riders()
        self._tick_gates()
        if self.cycle_t >= self.gates_closed_t - 1e-9:
            self.loading_latched = True
        self._tick_operator()
        self._tick_persons()
        self._tick_articles()
        self._tick_train()

    def _tick_riders(self) -> None:
        ct = self.cycle_t
        for r in self.riders.values():
            if self.unloading_start is None:
                if r.stage == "WAITING" and ct >= r.lock_at - SIT_LEAD - WALK_S - 1e-9:
                    r.stage = "WALKING"
                if r.stage == "WALKING" and ct >= r.lock_at - SIT_LEAD - 1e-9:
                    r.stage = "SEATED"
                self._auto_states(r, ct)
            elif r.exit_start is not None:
                if r.stage == "SEATED" and self.t >= r.exit_start - 1e-9:
                    r.stage = "EXITING"
                    for oid in [a.object_id for a in self.articles.values() if a.owner == r.seat_id]:
                        del self.articles[oid]
                        self.faults.pop(f"article:{oid}", None)
                if r.stage == "EXITING" and self.t >= r.exit_start + EXIT_WALK_S - 1e-9:
                    r.stage = "GONE"
                    r.occupied = False
                    r.belt = BeltState.NOT_APPLICABLE

    def _auto_states(self, r: Rider, ct: float) -> None:
        present = r.seated or not r.occupied
        if "restraint" in r.auto:
            if ct >= r.lock_at - 1e-9 and present:
                r.restraint = r.restraint_target
            elif ct >= r.lock_at - PARTIAL_LEAD - 1e-9 and present and r.restraint_target != RestraintState.OPEN:
                r.restraint = RestraintState.PARTIAL
            else:
                r.restraint = RestraintState.OPEN
        if "belt" in r.auto:
            if not r.occupied:
                r.belt = BeltState.NOT_APPLICABLE
            elif r.seated and ct >= r.lock_at - BUCKLE_LEAD - 1e-9:
                r.belt = BeltState.BUCKLED
            else:
                r.belt = BeltState.UNBUCKLED
        if "posture" in r.auto:
            r.posture = Posture.UPRIGHT

    def _tick_gates(self) -> None:
        ct = self.cycle_t
        for g in self.gate_auto:
            if self.gates_locked or ct >= self.gates_closed_t - 1e-9:
                self.gates[g] = GateState.CLOSED
            elif ct >= self.gates_close_t - 1e-9:
                self.gates[g] = GateState.CLOSING
            else:
                self.gates[g] = GateState.OPEN

    def start_operator_check(self) -> None:
        self.operator.skip = False
        self.operator.mode = "OUT"
        self.operator.mode_start = self.t

    def _tick_operator(self) -> None:
        op = self.operator
        el = self.t - op.mode_start
        if op.mode == "PANEL":
            op.x, op.y = PANEL_POS
            if (not op.check_done and not op.skip and self.unloading_start is None
                    and self.train.mode == "STATION" and self.cycle_t >= self.op_start_t - 1e-9):
                self.start_operator_check()
        elif op.mode == "OUT":
            u = ease(el / OP_WALK_S)
            op.x, op.y = lerp(PANEL_POS[0], CHECK_POS[0], u), lerp(PANEL_POS[1], CHECK_POS[1], u)
            if el >= OP_WALK_S - 1e-9:
                op.mode, op.mode_start = "CHECK", self.t
        elif op.mode == "CHECK":
            op.x, op.y = CHECK_POS
            if el >= OP_GESTURE_S - 1e-9:
                op.mode, op.mode_start = "BACK", self.t
                op.check_done = True
        elif op.mode == "BACK":
            u = ease(el / OP_WALK_S)
            op.x, op.y = lerp(CHECK_POS[0], PANEL_POS[0], u), lerp(CHECK_POS[1], PANEL_POS[1], u)
            if el >= OP_WALK_S - 1e-9:
                op.mode, op.mode_start = "PANEL", self.t
        elif op.mode in ("TO", "RETURN"):
            dest = op.target if op.mode == "TO" else PANEL_POS
            u = ease(el / OP_WALK_S)
            op.x, op.y = lerp(op.from_pos[0], dest[0], u), lerp(op.from_pos[1], dest[1], u)
            if el >= OP_WALK_S - 1e-9:
                op.mode, op.mode_start = ("STAND" if op.mode == "TO" else "PANEL"), self.t
        elif op.mode == "STAND":
            op.x, op.y = op.target

    def operator_stand(self, x: float, y: float) -> None:
        """Operator walks to (x, y) and stays there (e.g. in front of a camera) until operator_return."""
        op = self.operator
        op.from_pos, op.target = (op.x, op.y), (x, y)
        op.mode, op.mode_start = "TO", self.t

    def operator_return(self) -> None:
        op = self.operator
        if op.mode in ("TO", "STAND"):
            op.from_pos = (op.x, op.y)
            op.mode, op.mode_start = "RETURN", self.t

    def abort_operator_check(self) -> None:
        op = self.operator
        op.skip = True
        if op.mode in ("OUT", "CHECK"):
            op.mode, op.mode_start = "BACK", self.t

    def _tick_persons(self) -> None:
        for pid in list(self.persons):
            p = self.persons[pid]
            u = ease((self.t - p.move_start) / PERSON_WALK_S)
            p.x, p.y = lerp(p.start[0], p.target[0], u), lerp(p.start[1], p.target[1], u)
            if p.leaving and u >= 1.0:
                del self.persons[pid]

    def _tick_articles(self) -> None:
        for oid in list(self.articles):
            art = self.articles[oid]
            if art.moving and self.t - art.move_start >= MOVE_S - 1e-9:
                if art.removing:
                    del self.articles[oid]
                    self.removed[oid] = art.owner
                    continue
                art.location = art.move_to or art.location
                art.move_from = art.move_to = art.move_target_rect = None

    def move_article(self, art: Article, to: ArticleLocation) -> None:
        art.move_from = self.article_rect(art)
        art.move_to = to
        art.move_target_rect = None
        art.move_start = self.t

    def remove_article_to_operator(self, art: Article) -> None:
        art.move_from = self.article_rect(art)
        ox, oy = self.operator.x, self.operator.y - 24
        w, h = art.move_from[2] - art.move_from[0], art.move_from[3] - art.move_from[1]
        art.move_target_rect = (ox - w / 2, oy - h / 2, ox + w / 2, oy + h / 2)
        art.move_to = art.location
        art.move_start = self.t
        art.removing = True

    # ------------------------------------------------------------------ cycle
    def depart(self) -> None:
        if self.train.mode in ("DEPARTING", "AWAY"):
            return
        self.gates_locked = True
        for g in self.gate_ids:
            self.gates[g] = GateState.CLOSED
            self.gate_auto.add(g)
            self.faults.pop(f"gate:{g}", None)
        self.train.mode, self.train.mode_start = "DEPARTING", self.t

    def return_train(self) -> None:
        if self.train.mode in ("RETURNING", "STATION"):
            return
        self.train.mode, self.train.mode_start = "RETURNING", self.t
        self.train.offset_x = RETURN_FROM

    def _tick_train(self) -> None:
        tr = self.train
        el = self.t - tr.mode_start
        if tr.mode == "DEPARTING":
            tr.offset_x = 0.5 * TRAIN_ACCEL * el * el
            if tr.offset_x >= TRAIN_OFFSCREEN + 200:
                tr.mode, tr.mode_start = "AWAY", self.t
        elif tr.mode == "AWAY":
            tr.offset_x = TRAIN_OFFSCREEN + 200
        elif tr.mode == "RETURNING":
            u = min(1.0, el / RETURN_S)
            tr.offset_x = RETURN_FROM * (1 - u) ** 2
            if u >= 1.0:
                tr.offset_x = 0.0
                tr.mode, tr.mode_start = "STATION", self.t
                self._begin_unload()

    def _begin_unload(self) -> None:
        self.unloading_start = self.t
        k = 0
        for r in self.riders.values():
            r.auto.clear()
            r.restraint = RestraintState.OPEN
            r.occlusion = 0.0
            if r.occupied and r.seated:
                r.belt = BeltState.UNBUCKLED
                r.exit_start = self.t + EXIT_DELAY + EXIT_STEP * k
                k += 1
        self.faults = {k2: v for k2, v in self.faults.items() if k2.startswith(("camera:", "view:"))}

    # ------------------------------------------------------------------ truth
    def article_state(self, art: Article) -> str:
        return "SECURED" if art.location in APPROVED_LOCATIONS and not art.moving else "UNSECURED"

    def rider_center(self, seat: str) -> tuple[float, float]:
        return rect_center(shift(self.seat_rects[seat], self.train.offset_x))
