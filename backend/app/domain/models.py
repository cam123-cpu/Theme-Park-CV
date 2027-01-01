"""ClearToDispatch v1 contracts.

FROZEN CONTRACT (schema_version 1.x). Changes must be additive (new optional
fields with defaults) and recorded in docs/AGENT_HANDOFFS.md. The frontend
mirrors these types in frontend/src/lib/contracts.ts.

Conventions
- All timestamps are float seconds (epoch or run clock). The evaluator never
  reads the wall clock itself; callers pass ``now`` so behaviour is deterministic.
- Geometry is in camera pixel coordinates of the camera that produced the
  observation (the simulator uses a virtual 1280x720 overhead camera).
- Confidence values are 0..1. ``None`` means "not applicable", never "high".
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0.0"

Polygon = list[tuple[float, float]]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)


# --------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------


class StationState(StrEnum):
    IDLE = "IDLE"
    LOADING = "LOADING"
    CHECKING = "CHECKING"
    READY = "READY"
    DISPATCHING = "DISPATCHING"
    CYCLE_RUNNING = "CYCLE_RUNNING"
    UNLOADING = "UNLOADING"
    HOLD = "HOLD"
    FAULT = "FAULT"


class CheckStatus(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    HOLD = "HOLD"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    FAULT = "FAULT"


class Severity(StrEnum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class EvidenceSource(StrEnum):
    SIMULATED_GROUND_TRUTH = "SIMULATED_GROUND_TRUTH"
    MODEL_INFERENCE = "MODEL_INFERENCE"
    OPERATOR_CONFIRMED = "OPERATOR_CONFIRMED"
    SYSTEM_HEALTH = "SYSTEM_HEALTH"


class CheckScope(StrEnum):
    SEAT = "SEAT"
    CAR = "CAR"
    STATION = "STATION"
    CAMERA = "CAMERA"
    OPERATOR = "OPERATOR"


class DispatchDecision(StrEnum):
    """Aggregate of all dispatch-blocking checks for one frame.

    CLEAR   every blocking check is PASS/NOT_APPLICABLE (stable).
    PENDING no failures, but at least one blocking check is still verifying
            (raw PASS, not yet stable). Never permits READY.
    HOLD    at least one blocking check is HOLD or UNKNOWN.
    FAULT   a system-health check is FAULT (stale/failed camera, model failure).
    """

    CLEAR = "CLEAR"
    PENDING = "PENDING"
    HOLD = "HOLD"
    FAULT = "FAULT"


class RunMode(StrEnum):
    SIMULATOR = "SIMULATOR"
    VIDEO = "VIDEO"


class Occupancy(StrEnum):
    OCCUPIED = "OCCUPIED"
    EMPTY = "EMPTY"
    UNKNOWN = "UNKNOWN"


class Posture(StrEnum):
    UPRIGHT = "UPRIGHT"
    SLUMPED = "SLUMPED"
    LEANING_OUT = "LEANING_OUT"
    ARMS_RAISED = "ARMS_RAISED"
    STANDING = "STANDING"
    MISSING = "MISSING"  # seat expected occupied but rider not visible
    UNKNOWN = "UNKNOWN"


class RestraintState(StrEnum):
    OPEN = "OPEN"
    PARTIAL = "PARTIAL"
    CLOSED = "CLOSED"
    LOCKED = "LOCKED"  # visually locked (indicator visible)
    UNKNOWN = "UNKNOWN"


class BeltState(StrEnum):
    BUCKLED = "BUCKLED"
    UNBUCKLED = "UNBUCKLED"
    NOT_VISIBLE = "NOT_VISIBLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class GateState(StrEnum):
    OPEN = "OPEN"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"
    OBSTRUCTED = "OBSTRUCTED"
    UNKNOWN = "UNKNOWN"


class ArticleClass(StrEnum):
    PHONE = "PHONE"
    HAT = "HAT"
    BAG = "BAG"
    BOTTLE = "BOTTLE"
    CAMERA = "CAMERA"
    KEYS = "KEYS"
    SUNGLASSES = "SUNGLASSES"
    PLUSH = "PLUSH"
    FOOD_CONTAINER = "FOOD_CONTAINER"
    UMBRELLA = "UMBRELLA"
    CLOTHING = "CLOTHING"
    UNKNOWN_HANDHELD = "UNKNOWN_HANDHELD"


class ArticleLocation(StrEnum):
    HAND = "HAND"
    LAP = "LAP"
    FEET = "FEET"
    HEAD = "HEAD"
    OPEN_BAG = "OPEN_BAG"
    OPEN_POCKET = "OPEN_POCKET"
    HANGING = "HANGING"
    STORAGE_BIN = "STORAGE_BIN"
    ZIPPERED_POUCH = "ZIPPERED_POUCH"
    LOCKER = "LOCKER"
    PLATFORM = "PLATFORM"
    RESTRICTED_ZONE = "RESTRICTED_ZONE"
    EXIT_PATH = "EXIT_PATH"
    SEAT_UNSPECIFIED = "SEAT_UNSPECIFIED"  # inside a seat region, sub-location unknown
    UNKNOWN = "UNKNOWN"


class SecuredState(StrEnum):
    UNSECURED = "UNSECURED"
    SECURED = "SECURED"
    OPERATOR_REMOVED = "OPERATOR_REMOVED"
    AMBIGUOUS = "AMBIGUOUS"
    NOT_PRESENT = "NOT_PRESENT"


class ArticleTrackStatus(StrEnum):
    PENDING_WARNING = "PENDING_WARNING"  # low-confidence / not yet persistent
    HOLD = "HOLD"  # blocking dispatch
    RECHECK = "RECHECK"  # resolution reported, waiting for stable fresh evidence
    CLEARED = "CLEARED"  # no longer blocking (secured / removed / gone)
    ALLOWED = "ALLOWED"  # policy allows this article in this location


class ZoneType(StrEnum):
    PLATFORM = "PLATFORM"
    STORAGE_BIN = "STORAGE_BIN"
    RESTRICTED = "RESTRICTED"
    EXIT_PATH = "EXIT_PATH"
    OPERATOR_STATION = "OPERATOR_STATION"
    TRAIN = "TRAIN"


class PersonRole(StrEnum):
    OPERATOR = "OPERATOR"
    GUEST = "GUEST"
    UNKNOWN = "UNKNOWN"


class OperatorGesture(StrEnum):
    NONE = "NONE"
    VISUAL_CHECK = "VISUAL_CHECK"  # operator walked/looked the train and signalled


class CameraStatus(StrEnum):
    OK = "OK"
    DEGRADED = "DEGRADED"
    STALE = "STALE"
    FAILED = "FAILED"


class OperatorActionType(StrEnum):
    CONFIRM_CLEAR = "CONFIRM_CLEAR"  # human confirms all-clear; only when decision CLEAR
    DISPATCH = "DISPATCH"  # simulated dispatch; only when READY
    BEGIN_CHECKS = "BEGIN_CHECKS"  # end loading phase (video mode / manual)
    ACKNOWLEDGE = "ACKNOWLEDGE"  # acknowledge a HOLD/FAULT (audit only)
    GUEST_SECURED_ITEM = "GUEST_SECURED_ITEM"
    OPERATOR_REMOVED_ITEM = "OPERATOR_REMOVED_ITEM"
    FALSE_DETECTION_CONFIRMED = "FALSE_DETECTION_CONFIRMED"
    OVERRIDE = "OVERRIDE"  # typed reason required; never shown as a vision PASS


class AuditEventType(StrEnum):
    RUN_STARTED = "RUN_STARTED"
    RUN_ENDED = "RUN_ENDED"
    CONFIG_LOADED = "CONFIG_LOADED"
    SCENARIO_LOADED = "SCENARIO_LOADED"
    CHECK_TRANSITION = "CHECK_TRANSITION"
    STATE_TRANSITION = "STATE_TRANSITION"
    DECISION_CHANGED = "DECISION_CHANGED"
    ARTICLE_TRANSITION = "ARTICLE_TRANSITION"
    OPERATOR_ACTION = "OPERATOR_ACTION"
    OPERATOR_ACTION_REJECTED = "OPERATOR_ACTION_REJECTED"
    DISPATCH = "DISPATCH"
    CYCLE_EVENT = "CYCLE_EVENT"
    SYSTEM_HEALTH = "SYSTEM_HEALTH"
    FAULT_INJECTED = "FAULT_INJECTED"
    FAULT_CLEARED = "FAULT_CLEARED"
    EVIDENCE_SNAPSHOT = "EVIDENCE_SNAPSHOT"


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


class BBox(Contract):
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


class Keypoint(Contract):
    name: str  # e.g. "nose", "left_wrist" (MediaPipe naming)
    x: float
    y: float
    confidence: float


# --------------------------------------------------------------------------
# Observation contract (shared by simulator and vision pipeline)
# --------------------------------------------------------------------------


class SeatObservation(Contract):
    """What one frame says about one seat. Produced by simulator or vision."""

    seat_id: str
    occupancy: Occupancy
    occupancy_conf: float
    rider_track_id: str | None = None
    rider_bbox: BBox | None = None
    keypoints: list[Keypoint] = Field(default_factory=list)
    posture: Posture = Posture.UNKNOWN
    posture_conf: float = 0.0
    restraint: RestraintState = RestraintState.UNKNOWN
    restraint_conf: float = 0.0
    belt: BeltState = BeltState.NOT_VISIBLE
    belt_conf: float = 0.0
    occluded: bool = False
    occlusion_fraction: float = 0.0
    source: EvidenceSource
    # Free-form provenance, e.g. {"restraint_model": "placeholder-unknown"}
    detail: dict[str, Any] = Field(default_factory=dict)


class ArticleObservation(Contract):
    """One candidate loose article in one frame (before association/tracking)."""

    observation_id: str
    track_hint: str | None = None  # simulator object id or vision tracker id
    article_class: ArticleClass
    raw_label: str  # original detector label or simulator class name
    raw_confidence: float
    confidence: float  # confidence after taxonomy mapping
    bbox: BBox
    observed_location: ArticleLocation = ArticleLocation.UNKNOWN
    containment_conf: float = 0.0  # confidence in observed_location
    occluded: bool = False
    source: EvidenceSource
    # Simulator only: the seat the object truly belongs to. Used by evaluation
    # to score association. The association logic MUST NOT read this.
    ground_truth_seat_id: str | None = None


class PersonObservation(Contract):
    """A person who is not seated in the train (operator, guest on platform)."""

    track_id: str
    role: PersonRole
    bbox: BBox
    confidence: float
    keypoints: list[Keypoint] = Field(default_factory=list)
    gesture: OperatorGesture = OperatorGesture.NONE
    gesture_conf: float = 0.0
    source: EvidenceSource


class GateObservation(Contract):
    gate_id: str
    state: GateState
    confidence: float
    source: EvidenceSource


class TrainObservation(Contract):
    present: bool
    aligned: bool
    confidence: float
    offset_px: float = 0.0
    source: EvidenceSource


class CameraHealth(Contract):
    camera_id: str
    status: CameraStatus
    frame_timestamp: float  # capture time of the frame
    fps: float
    inference_latency_ms: float
    dropped_frames: int = 0
    lighting_score: float = 1.0  # 0 dark .. 1 nominal
    global_occlusion: float = 0.0  # 0..1 fraction of view blocked
    model_available: bool = True
    model_name: str
    model_version: str
    error: str | None = None


class FrameObservation(Contract):
    schema_version: str = SCHEMA_VERSION
    frame_id: int
    timestamp: float
    camera_id: str
    mode: RunMode
    source: EvidenceSource
    source_version: str  # e.g. "station-sim/1.0.0" or "yolox-nano-onnx/0.1.1rc0"
    seats: list[SeatObservation]
    articles: list[ArticleObservation] = Field(default_factory=list)
    persons: list[PersonObservation] = Field(default_factory=list)
    gates: list[GateObservation] = Field(default_factory=list)
    train: TrainObservation
    health: CameraHealth
    # Source says boarding is finished (simulator phase, or BEGIN_CHECKS in video).
    loading_complete: bool = True


# --------------------------------------------------------------------------
# Evaluation outputs
# --------------------------------------------------------------------------


class StabilityInfo(Contract):
    consecutive_pass: int = 0
    required: int = 0
    verifying: bool = False  # raw PASS but not yet stable


class EvidenceRef(Contract):
    snapshot_id: str | None = None
    frame_id: int | None = None
    bboxes: list[BBox] = Field(default_factory=list)
    object_ids: list[str] = Field(default_factory=list)
    note: str | None = None


class CameraVerdict(Contract):
    """One camera's view of a check (multi-camera fusion, ARCHITECTURE §11).

    ``role`` says how fusion used it: pass | verifying | na | advisory | override | hazard |
    hazard_unknown | article_pending | no_view | not_covered | dropped.
    """

    camera_id: str
    status: CheckStatus
    raw_status: CheckStatus | None = None
    confidence: float | None = None
    usable: bool
    role: str = ""
    note: str = ""


class StationCheck(Contract):
    check_id: str  # e.g. "seat.C2-R1-S2.restraint", "station.gate.G3"
    name: str
    scope: CheckScope
    kind: str  # occupancy|restraint|belt|posture|loose_article|gate|restricted_zone|
    # platform_objects|operator|train_alignment|camera_freshness|camera_quality|model_health
    subject_id: str | None = None  # seat_id, gate_id, camera_id ...
    status: CheckStatus
    raw_status: CheckStatus  # before temporal stability
    severity: Severity
    confidence: float | None = None
    source: EvidenceSource
    timestamp: float
    frame_id: int
    explanation: str
    recommended_action: str
    blocks_dispatch: bool
    rule_id: str
    policy_version: str
    stability: StabilityInfo = Field(default_factory=StabilityInfo)
    evidence: EvidenceRef | None = None
    candidate_seats: list[str] = Field(default_factory=list)
    # Multi-camera fusion only: every camera's verdict on this check (empty for one camera).
    views: list[CameraVerdict] = Field(default_factory=list)


class HighlightTarget(Contract):
    kind: Literal["seat", "zone", "gate", "camera", "operator", "article", "train"]
    ids: list[str]
    bbox: BBox | None = None


class BlockingReason(Contract):
    rank: int  # 1 = most important
    check_id: str
    scope: CheckScope
    subject_id: str | None = None
    status: CheckStatus
    severity: Severity
    title: str  # short plain English, e.g. "Lap bar open — C2-R1-S2"
    explanation: str
    recommended_action: str
    source: EvidenceSource
    confidence: float | None = None
    highlight: HighlightTarget


class ConfidencePoint(Contract):
    t: float
    confidence: float


class ArticleTransition(Contract):
    t: float
    frame_id: int
    from_state: SecuredState | None
    to_state: SecuredState
    from_location: ArticleLocation | None
    to_location: ArticleLocation
    from_status: ArticleTrackStatus | None
    to_status: ArticleTrackStatus
    reason: str


class LooseArticleTrack(Contract):
    track_id: str
    article_class: ArticleClass
    raw_label: str
    secured_state: SecuredState
    location: ArticleLocation
    status: ArticleTrackStatus
    seat_id: str | None = None
    candidate_seats: list[str] = Field(default_factory=list)  # >1 => ambiguous association
    car: int | None = None
    row: int | None = None
    zone_id: str | None = None
    zone_type: ZoneType | None = None
    rider_track_id: str | None = None
    bbox: BBox | None = None
    confidence: float
    confidence_history: list[ConfidencePoint] = Field(default_factory=list)
    first_seen: float
    last_seen: float
    persistence_frames: int
    stable_clear_frames: int = 0
    blocks_dispatch: bool
    policy_rule: str
    explanation: str  # why it violates / satisfies policy
    clear_actions: list[str] = Field(default_factory=list)  # what clears it
    needs_human_confirmation: bool = False
    operator_resolution: OperatorActionType | None = None
    source: EvidenceSource
    source_object_id: str | None = None  # ArticleObservation.track_hint (sim object id / tracker id)
    evidence_frame_id: int | None = None
    history: list[ArticleTransition] = Field(default_factory=list)


class CheckTransition(Contract):
    check_id: str
    from_status: CheckStatus | None
    to_status: CheckStatus
    t: float
    frame_id: int
    explanation: str
    source: EvidenceSource
    confidence: float | None = None


class SeatView(Contract):
    """Aggregated per-seat state for the seat grid."""

    seat_id: str
    car: int
    row: int
    seat: int
    occupancy: Occupancy
    posture: Posture
    restraint: RestraintState
    belt: BeltState
    articles: list[str] = Field(default_factory=list)  # article track ids
    status: CheckStatus  # worst of this seat's checks
    confidence: float | None = None  # min confidence across seat checks
    check_ids: list[str] = Field(default_factory=list)
    summary: str  # e.g. "Lap bar OPEN" / "Verified"
    source: EvidenceSource


class EvaluationResult(Contract):
    frame_id: int
    timestamp: float
    decision: DispatchDecision
    checks: list[StationCheck]
    seats: list[SeatView]
    articles: list[LooseArticleTrack]
    blocking_reasons: list[BlockingReason]
    check_transitions: list[CheckTransition] = Field(default_factory=list)
    article_transitions: list[tuple[str, ArticleTransition]] = Field(default_factory=list)
    pending_warnings: list[str] = Field(default_factory=list)  # check ids WARN non-blocking
    policy_version: str
    processing_ms: float = 0.0


# --------------------------------------------------------------------------
# Operator, state machine, audit
# --------------------------------------------------------------------------


class OperatorAction(Contract):
    action_type: OperatorActionType
    operator_id: str = "operator-demo"
    timestamp: float
    target_id: str | None = None  # article track id, seat id, check id
    reason: str | None = None  # required for OVERRIDE and FALSE_DETECTION_CONFIRMED


class OperatorActionResult(Contract):
    accepted: bool
    message: str
    action: OperatorAction


class StateTransition(Contract):
    from_state: StationState
    to_state: StationState
    t: float
    reason: str


class AuditEvent(Contract):
    seq: int
    run_id: str
    timestamp: float
    frame_id: int | None = None
    event_type: AuditEventType
    source: EvidenceSource
    summary: str  # one plain-English line
    data: dict[str, Any] = Field(default_factory=dict)
    source_version: str
    config_hash: str
    snapshot_id: str | None = None
    prev_hash: str
    hash: str  # HMAC-SHA256(key, prev_hash + canonical_json(event without hash)); legacy: sha256
    # Audit integrity (omitted from the hashed body when None, so legacy events still verify).
    key_id: str | None = None  # first 16 hex of sha256(audit key); None = legacy unkeyed
    snapshot_sha256: str | None = None  # sha256 of the cited snapshot JSON
    jpeg_sha256: str | None = None  # sha256 of the cited snapshot JPEG


# --------------------------------------------------------------------------
# Scene render data (simulator visual; video mode uses an annotated stream)
# --------------------------------------------------------------------------


class SceneRider(Contract):
    seat_id: str
    occupied: bool
    posture: Posture
    restraint: RestraintState
    belt: BeltState
    bbox: BBox | None = None
    palette: int = 0  # deterministic shirt colour index


class SceneArticle(Contract):
    object_id: str
    article_class: ArticleClass
    bbox: BBox
    location: ArticleLocation
    secured: bool


class SceneGate(Contract):
    gate_id: str
    polygon: Polygon
    state: GateState


class SceneZone(Contract):
    zone_id: str
    zone_type: ZoneType
    name: str
    polygon: Polygon


class ScenePerson(Contract):
    track_id: str
    role: PersonRole
    bbox: BBox
    gesture: OperatorGesture


class SceneCameraView(Contract):
    """One simulated camera angle. The UI draws it by applying ``transform`` (2x3 affine,
    station-plane -> camera pixels) to the shared station-plane scene. ``occluders`` are in
    this camera's pixel coordinates."""

    camera_id: str
    name: str
    width: int
    height: int
    transform: list[list[float]]
    occluders: list[BBox] = Field(default_factory=list)
    frozen: bool = False
    failed: bool = False
    lighting: float = 1.0
    glare: float = 0.0


class SceneRender(Contract):
    width: int
    height: int
    seat_polygons: dict[str, Polygon]
    zones: list[SceneZone]
    gates: list[SceneGate]
    riders: list[SceneRider]
    articles: list[SceneArticle]
    persons: list[ScenePerson]
    train_offset_x: float
    train_visible: bool
    lighting: float
    occluders: list[BBox] = Field(default_factory=list)
    camera_frozen: bool = False
    phase: str  # simulator phase label, e.g. "BOARDING", "CHECKING", "DEPARTED"
    # Multi-camera simulator: one entry per simulated camera (primary first).
    camera_views: list[SceneCameraView] = Field(default_factory=list)


class GroundTruth(Contract):
    """Simulator truth for evaluation only; never fed into evaluation logic."""

    scenario_id: str
    t: float
    seat_truth: dict[str, dict[str, str]]  # seat_id -> {occupancy, restraint, belt, posture}
    article_seats: dict[str, str | None]  # object_id -> true seat id
    article_states: dict[str, SecuredState]
    active_faults: list[str]


# --------------------------------------------------------------------------
# Snapshot pushed to the dashboard
# --------------------------------------------------------------------------


class SystemHealthView(Contract):
    camera_status: CameraStatus
    frame_age_ms: float
    fps: float
    inference_latency_ms: float
    processing_ms: float
    model_name: str
    model_version: str
    model_available: bool
    stream_clients: int = 0


class AvailableActions(Contract):
    can_confirm: bool
    can_dispatch: bool
    confirm_disabled_reason: str | None = None
    dispatch_disabled_reason: str | None = None


class RideData(Contract):
    """Counts for the screen and the ride log (runtime/ride_log.py). DISPLAY ONLY: no check reads them.
    Totals are of this run. ``people_now`` is None without a good picture."""

    source: str  # "camera", "recorded clip" or "simulator"
    people_now: int | None = None
    seats_unsure: int = 0
    seats: int = 0
    rides: int = 0
    people_total: int = 0
    unsure_total: int = 0  # seats the app was not sure about when the train left: not in people_total
    last_people: int | None = None
    last_seconds: float | None = None  # from sent off until back, None while it is away
    not_saved: int = 0  # rides missing in the file


class StationSnapshot(Contract):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    mode: RunMode
    scenario_id: str | None
    frame_id: int
    timestamp: float
    station_state: StationState
    decision: DispatchDecision
    operator_confirmed: bool
    state_reason: str
    seats: list[SeatView]
    checks: list[StationCheck]
    blocking_reasons: list[BlockingReason]
    articles: list[LooseArticleTrack]
    pending_warnings: list[str] = Field(default_factory=list)
    scene: SceneRender | None = None
    video_stream_url: str | None = None
    health: SystemHealthView
    actions: AvailableActions
    active_faults: list[str] = Field(default_factory=list)
    source_version: str
    config_version: str
    config_hash: str
    policy_version: str
    paused: bool = False
    speed: float = 1.0
    last_event_seq: int = 0
    # Cameras that fed this snapshot (primary first; >1 = multi-camera fusion).
    camera_ids: list[str] = Field(default_factory=list)
    ride_data: RideData | None = None


# --------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------


class ScenarioEvent(Contract):
    t: float  # seconds after scenario start (sim clock)
    action: str  # see simulator docs, e.g. "set_restraint", "add_article", "operator_action"
    params: dict[str, Any] = Field(default_factory=dict)


class ScenarioExpectation(Contract):
    decision: DispatchDecision  # expected decision after settle_by_s (and at end)
    blocking_checks: list[str] = Field(default_factory=list)  # check ids expected blocking
    settle_by_s: float = 10.0
    # object_id -> expected seat (or null) for association scoring
    article_seats: dict[str, str | None] = Field(default_factory=dict)
    notes: str = ""


class ScenarioDefinition(Contract):
    scenario_id: str
    title: str
    description: str
    category: Literal["baseline", "restraint", "loose_article", "station", "system", "operator", "combined"]
    seed: int = 7
    duration_s: float = 20.0
    initial: dict[str, Any] = Field(default_factory=dict)  # simulator-specific world setup
    timeline: list[ScenarioEvent] = Field(default_factory=list)
    expected: ScenarioExpectation
    # Optional checkpoints for multi-stage scenarios (e.g. hold then clear)
    checkpoints: list[dict[str, Any]] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Ride configuration
# --------------------------------------------------------------------------


class ZoneConfig(Contract):
    zone_id: str
    zone_type: ZoneType
    name: str
    polygon: Polygon


class GateConfig(Contract):
    gate_id: str
    name: str
    polygon: Polygon


class CameraConfig(Contract):
    camera_id: str
    name: str
    kind: Literal["simulated", "video", "webcam"]
    width: int
    height: int
    seat_regions: dict[str, Polygon]
    zones: list[ZoneConfig] = Field(default_factory=list)
    gates: list[GateConfig] = Field(default_factory=list)
    # Simulated cameras only: 2x3 affine [[a, b, c], [d, e, f]] mapping station-plane
    # coordinates (the primary simulator camera, 1280x720 overhead) to this camera's pixels:
    # x' = a*x + b*y + c, y' = d*x + e*y + f. None = identity (the station plane itself).
    station_transform: list[list[float]] | None = None
    # Which point of a person must be inside a seat to count as sitting there. "feet": bottom of the
    # person box, so staff standing in front of a ride car are not taken for riders. "body": middle of
    # the box, for a bench webcam that sees chairs from the front, where legs hang below the seat.
    seated_point: Literal["feet", "body"] = "feet"

    @field_validator("station_transform")
    @classmethod
    def _check_transform(cls, v: list[list[float]] | None) -> list[list[float]] | None:
        if v is None:
            return v
        if len(v) != 2 or any(len(row) != 3 for row in v):
            raise ValueError("station_transform must be a 2x3 matrix")
        if not all(math.isfinite(x) for row in v for x in row):
            raise ValueError("station_transform must be finite")
        det = v[0][0] * v[1][1] - v[0][1] * v[1][0]
        if abs(det) < 1e-6:
            raise ValueError("station_transform must be invertible")
        return v


class FusionConfig(Contract):
    """Multi-camera fusion policy (ARCHITECTURE §11)."""

    # Any camera FAULT (stale/failed/model down) -> FAULT. False: a faulted camera drops out,
    # the remaining coverage decides and a non-blocking "redundancy degraded" WARN is shown.
    require_all_cameras: bool = True
    # Conflicting positive readings (e.g. OCCUPIED vs EMPTY) -> HOLD (False: UNKNOWN; both block).
    disagreement_holds: bool = True


class LayoutConfig(Contract):
    cars: int = Field(ge=1, le=12)
    rows_per_car: int = Field(ge=1, le=8)
    seats_per_row: int = Field(ge=1, le=6)


class StabilityConfig(Contract):
    pass_stable_frames: int = Field(5, ge=1)  # consecutive PASS frames before HOLD->PASS
    immediate_hold_min_conf: float = Field(0.6, ge=0, le=1)  # critical fault this sure => HOLD now


class ConfidenceConfig(Contract):
    pass_min_conf: float = Field(0.8, ge=0, le=1)  # below this a PASS claim becomes UNKNOWN
    occupancy_min_conf: float = Field(0.7, ge=0, le=1)
    max_occlusion_fraction: float = Field(0.35, ge=0, le=1)


class SeatPolicyConfig(Contract):
    restraint_pass_states: list[RestraintState] = Field(
        default_factory=lambda: [RestraintState.CLOSED, RestraintState.LOCKED]
    )
    belt_required: bool = True
    empty_seat_restraint_policy: Literal["PASS", "WARN", "HOLD"] = "WARN"
    blocking_postures: list[Posture] = Field(
        default_factory=lambda: [Posture.LEANING_OUT, Posture.STANDING, Posture.SLUMPED]
    )
    warning_postures: list[Posture] = Field(default_factory=lambda: [Posture.ARMS_RAISED])


class ArticleClassPolicy(Contract):
    action: Literal["HOLD", "WARN", "ALLOW"] = "HOLD"


class LooseArticleThresholds(Contract):
    detect_min_conf: float = Field(0.25, ge=0, le=1)
    immediate_hold_conf: float = Field(0.75, ge=0, le=1)
    escalate_after_frames: int = Field(3, ge=1)
    clear_stable_frames: int = Field(8, ge=1)
    secured_min_conf: float = Field(0.7, ge=0, le=1)
    association_max_distance_px: float = Field(140, gt=0)
    association_ambiguity_ratio: float = Field(0.8, gt=0, le=1)
    track_max_missed_frames: int = Field(5, ge=1)
    track_iou_match: float = Field(0.2, ge=0, le=1)


class LooseArticlePolicy(Contract):
    ride_intensity: Literal["family", "water", "launch_coaster"] = "launch_coaster"
    approved_secured_locations: list[ArticleLocation] = Field(
        default_factory=lambda: [
            ArticleLocation.STORAGE_BIN,
            ArticleLocation.ZIPPERED_POUCH,
            ArticleLocation.LOCKER,
        ]
    )
    classes: dict[ArticleClass, ArticleClassPolicy] = Field(default_factory=dict)
    platform_objects_block: bool = True
    ambiguous_blocks: bool = True
    thresholds: LooseArticleThresholds = Field(default_factory=LooseArticleThresholds)


class StationPolicyConfig(Contract):
    gate_ids: list[str] = Field(default_factory=list)
    require_operator_visual_check: bool = True
    operator_confirmation_required: bool = True
    require_train_alignment: bool = True


class SystemHealthConfig(Contract):
    stale_frame_timeout_ms: float = Field(500, gt=0)
    min_fps: float = Field(5, ge=0)
    min_lighting_score: float = Field(0.45, ge=0, le=1)
    max_global_occlusion: float = Field(0.4, ge=0, le=1)


class CycleConfig(Contract):
    dispatching_s: float = 2.0
    cycle_running_s: float = 8.0
    unloading_s: float = 4.0


class AuditConfig(Contract):
    retention_runs: int = 50
    export_formats: list[Literal["json", "html"]] = Field(default_factory=lambda: ["json", "html"])
    hash_chain: bool = True


class PrivacyConfig(Contract):
    face_blur: bool = True


class RideConfig(Contract):
    config_version: str
    ride_name: str
    station_name: str
    layout: LayoutConfig
    cameras: list[CameraConfig]
    primary_camera_simulator: str
    primary_camera_video: str
    seat_policy: SeatPolicyConfig = Field(default_factory=SeatPolicyConfig)
    loose_articles: LooseArticlePolicy = Field(default_factory=LooseArticlePolicy)
    station_policy: StationPolicyConfig = Field(default_factory=StationPolicyConfig)
    stability: StabilityConfig = Field(default_factory=StabilityConfig)
    confidence: ConfidenceConfig = Field(default_factory=ConfidenceConfig)
    system_health: SystemHealthConfig = Field(default_factory=SystemHealthConfig)
    cycle: CycleConfig = Field(default_factory=CycleConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    policy_version: str = "policy-1.0.0"
    # Simulated cameras that observe the station together (empty -> [primary_camera_simulator]).
    simulator_cameras: list[str] = Field(default_factory=list)
    fusion: FusionConfig = Field(default_factory=FusionConfig)

    @model_validator(mode="after")
    def _check_simulator_cameras(self) -> RideConfig:
        ids = {c.camera_id: c for c in self.cameras}
        if len(set(self.simulator_cameras)) != len(self.simulator_cameras):
            raise ValueError("simulator_cameras must not contain duplicates")
        for cid in self.simulator_cameras:
            cam = ids.get(cid)
            if cam is None:
                raise ValueError(f"simulator_cameras: {cid!r} is not a defined camera")
            if cam.kind != "simulated":
                raise ValueError(f"simulator_cameras: {cid!r} is not a simulated camera")
            if cid != self.primary_camera_simulator and cam.station_transform is None:
                raise ValueError(f"simulator_cameras: {cid!r} needs a station_transform")
        if self.simulator_cameras and self.primary_camera_simulator not in self.simulator_cameras:
            raise ValueError("simulator_cameras must include primary_camera_simulator")
        return self

    def simulator_camera_ids(self) -> list[str]:
        """Simulated cameras in use, primary first."""
        rest = [c for c in self.simulator_cameras if c != self.primary_camera_simulator]
        return [self.primary_camera_simulator, *rest]

    def seat_ids(self) -> list[str]:
        return [
            seat_id(c, r, s)
            for c in range(1, self.layout.cars + 1)
            for r in range(1, self.layout.rows_per_car + 1)
            for s in range(1, self.layout.seats_per_row + 1)
        ]

    def camera(self, camera_id: str) -> CameraConfig:
        for cam in self.cameras:
            if cam.camera_id == camera_id:
                return cam
        raise KeyError(camera_id)


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------


class RunSummary(Contract):
    run_id: str
    mode: RunMode
    scenario_id: str | None
    video_source: str | None = None
    started_at: float
    ended_at: float | None = None
    frames: int = 0
    events: int = 0
    dispatches: int = 0
    holds: int = 0
    final_state: StationState | None = None
    config_hash: str
    source_version: str
    chain_valid: bool | None = None


def seat_id(car: int, row: int, seat: int) -> str:
    return f"C{car}-R{row}-S{seat}"


def parse_seat_id(value: str) -> tuple[int, int, int]:
    c, r, s = value.split("-")
    return int(c[1:]), int(r[1:]), int(s[1:])


# --------------------------------------------------------------------------
# Vision overlay (VIDEO mode only; additive). Structured per-frame tracking data
# published over the WebSocket as {"type": "vision", "data": VisionOverlay} so the
# client can draw graphics itself. Geometry is in PROCESSED-FRAME pixels
# (``width`` x ``height``), i.e. the same space as GET /api/video/frame.jpg and the
# MJPEG stream, NOT camera-config space. Track ids are session-ephemeral tracker ids
# ("P-12", "O-7"): they never encode or persist identity.
# --------------------------------------------------------------------------

#: COCO-17 keypoint order used by ``OverlayTrack.keypoints`` (indices 0-4 are head
#: points, kept for posture geometry only).
COCO17_KEYPOINTS: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)  # fmt: skip

OverlayTrackKind = Literal["person", "object"]
OverlaySeatStatus = Literal["PASS", "WARN", "HOLD", "UNKNOWN", "EMPTY"]


class OverlayModelInfo(Contract):
    detector: str
    pose: str | None = None
    tracker: str


class OverlayTrack(Contract):
    track_id: str
    kind: OverlayTrackKind
    label: str  # COCO label, or "person"
    article_class: str | None = None
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 (frame pixels)
    conf: float
    velocity: tuple[float, float] = (0.0, 0.0)  # px/s (Kalman)
    trail: list[tuple[float, float]] = Field(default_factory=list, max_length=40)
    # 17 x [x, y, score] in COCO17_KEYPOINTS order, or None (no pose model / not posed / rejected).
    keypoints: list[tuple[float, float, float]] | None = Field(default=None, min_length=17, max_length=17)
    seat_id: str | None = None
    flags: list[str] = Field(default_factory=list)
    age_frames: int = 0


class SeatReadings(Contract):
    """Raw model scores for the bench screen. DISPLAY ONLY: they travel on the overlay, which no check reads.
    ``None`` probs with a gate means the model ran but gave no score; no gate means there is no model in use.
    ``*_not_loaded`` tells the two "no model" cases apart: the file is in the models folder but could not be loaded.
    ``*_state`` is what the app itself decided from these scores on this frame. The screen shows it, so its words
    can never be more reassuring than the app's own decision."""

    restraint_probs: dict[str, float] | None = None
    restraint_gate: str | None = None
    restraint_state: str | None = None
    restraint_not_loaded: bool = False
    belt_probs: dict[str, float] | None = None
    belt_gate: str | None = None
    belt_state: str | None = None
    belt_not_loaded: bool = False
    # The phone model's own score for the hands at this seat (the highest one: the rider's, or those of a helper who
    # reaches into it). A phone it is sure about is a box in ``tracks``; without this, a score below its limit would
    # show as a plain "No phone detected". ``phone_hands_unseen``: it has not looked at every one of these hands lately.
    phone_score: float | None = None
    phone_hands_unseen: bool = False
    phone_gate: str | None = None
    phone_not_loaded: bool = False
    blocked: str | None = None  # why this seat cannot be read on this frame; its scores are then left out
    unsure: str | None = None  # why nobody can say whether a person is in this seat


class OverlaySeat(Contract):
    seat_id: str
    polygon: list[tuple[float, float]]
    status: OverlaySeatStatus
    occupant: str | None = None  # person track id
    readings: SeatReadings | None = None


class VisionOverlay(Contract):
    camera_id: str
    frame_id: int
    t: float  # frame timestamp (run clock)
    width: int
    height: int
    fps: float  # measured processed-frame rate
    latency_ms: float  # frame capture -> overlay ready
    model: OverlayModelInfo
    tracks: list[OverlayTrack] = Field(default_factory=list)
    seats: list[OverlaySeat] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
