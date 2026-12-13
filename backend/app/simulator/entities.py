"""Simulated station entities and timing constants (see world.py for the cycle)."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.domain.models import (
    ArticleClass,
    ArticleLocation,
    BeltState,
    PersonRole,
    Posture,
    RestraintState,
)

from .geometry import Rect


class ActionError(ValueError):
    """Invalid simulator action / control input: rejected cleanly (never escapes step())."""

DT = 0.1
LOCK_T0 = 1.0
LOCK_STEP = 0.4
SIT_LEAD = 0.4
WALK_S = 0.9
PARTIAL_LEAD = 0.3
BUCKLE_LEAD = 0.15
GATES_PAD = 0.2
GATE_CLOSING_S = 0.5
OP_WALK_S = 1.0
OP_GESTURE_S = 1.2
OP_LEAD_S = 0.6  # operator leaves the panel this long before gates start closing
MOVE_S = 0.8
PERSON_WALK_S = 1.0
TRAIN_ACCEL = 650.0
TRAIN_OFFSCREEN = 1180.0
RETURN_S = 1.2
RETURN_FROM = -1300.0
EXIT_DELAY = 0.2
EXIT_STEP = 0.12
EXIT_WALK_S = 0.7
PANEL_POS = (1220.0, 600.0)
CHECK_POS = (820.0, 590.0)
PALETTE_SIZE = 8

APPROVED_LOCATIONS = frozenset(
    {ArticleLocation.STORAGE_BIN, ArticleLocation.ZIPPERED_POUCH, ArticleLocation.LOCKER}
)
INITIAL_KEYS = frozenset(
    {"empty_seats", "articles", "lighting", "skip_operator_check", "restraint_overrides"}
)


@dataclass
class Rider:
    seat_id: str
    index: int
    occupied: bool  # a rider is assigned to this seat this cycle
    lock_at: float
    palette: int
    stage: str = "WAITING"  # WAITING/WALKING/SEATED/EXITING/GONE (EMPTY when unassigned)
    posture: Posture = Posture.UPRIGHT
    restraint: RestraintState = RestraintState.OPEN
    belt: BeltState = BeltState.UNBUCKLED
    restraint_target: RestraintState = RestraintState.LOCKED
    auto: set[str] = field(default_factory=lambda: {"restraint", "belt", "posture"})
    occlusion: float = 0.0
    exit_start: float | None = None

    @property
    def seated(self) -> bool:
        return self.stage == "SEATED"


@dataclass
class Article:
    object_id: str
    cls: ArticleClass
    location: ArticleLocation
    owner: str | None  # true seat (ground truth); None for unowned / dropped
    home_seat: str | None = None  # seat used for zone placement (bin under seat ...)
    occluded: bool = False
    anchor_x: float | None = None
    between_seat: str | None = None  # placed on the boundary between home_seat and this seat
    move_from: Rect | None = None
    move_to: ArticleLocation | None = None
    move_target_rect: Rect | None = None  # fixed target (removal -> operator)
    move_start: float = 0.0
    removing: bool = False

    @property
    def moving(self) -> bool:
        return self.move_from is not None


@dataclass
class Person:
    person_id: str
    role: PersonRole
    start: tuple[float, float]
    target: tuple[float, float]
    move_start: float
    leaving: bool = False
    x: float = 0.0
    y: float = 0.0


@dataclass
class Operator:
    x: float = PANEL_POS[0]
    y: float = PANEL_POS[1]
    mode: str = "PANEL"  # PANEL/OUT/CHECK/BACK, or TO/STAND/RETURN (operator_stand / operator_return)
    mode_start: float = 0.0
    check_done: bool = False
    skip: bool = False
    target: tuple[float, float] = PANEL_POS  # operator_stand destination
    from_pos: tuple[float, float] = PANEL_POS  # start of the current TO / RETURN walk

    @property
    def gesturing(self) -> bool:
        return self.mode == "CHECK"


@dataclass
class Train:
    mode: str = "STATION"  # STATION/DEPARTING/AWAY/RETURNING
    mode_start: float = 0.0
    offset_x: float = 0.0

    @property
    def visible(self) -> bool:
        return abs(self.offset_x) < TRAIN_OFFSCREEN

    @property
    def aligned(self) -> bool:
        return self.mode == "STATION" and abs(self.offset_x) < 1.0


@dataclass
class CameraState:
    """Per-camera condition. ``lighting`` is the station lighting and is only read from the
    primary camera's state (``world.cam``); every camera applies its own ``glare``."""

    lighting: float = 1.0
    global_occlusion: float = 0.0
    frozen: bool = False
    failed: bool = False
    glare: float = 0.0  # 0..1; effective lighting = station lighting * (1 - glare)
    seat_occlusion: dict[str, float] = field(default_factory=dict)  # view-specific (seat -> fraction)
    misreads: dict[str, RestraintState] = field(default_factory=dict)  # seat -> reported restraint
