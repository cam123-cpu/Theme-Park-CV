# ClearToDispatch — Architecture (v1, contracts frozen)

ClearToDispatch is a **decision-support prototype**. It is an independent visual verification layer for a ride load station. The dispatch interlock is **simulated only**, and a human operator stays in control. See `SAFETY_AND_LIMITATIONS.md`.

## 1. System overview

```
 ┌──────────────── FrameSource (one per run) ────────────────┐
 │ SimulatorSource (app/simulator)   VideoSource (app/vision)│
 │  deterministic world + scenarios   OpenCV + YOLOX-ONNX +  │
 │  emits SIMULATED_GROUND_TRUTH      IoU tracker, emits     │
 │  observations + SceneRender        MODEL_INFERENCE + JPEG │
 └───────────────┬───────────────────────────────────────────┘
                 │ FrameObservation  (shared contract, app/domain/models.py)
                 ▼
 ┌──────────── StationEvaluator (app/domain/evaluator.py) ───┐
 │ seat/station/camera rules (checks.py, policies.py)        │
 │ LooseArticleEngine (app/loose_articles)  ← association,   │
 │   tracking, secured-state policy, temporal escalation     │
 │ temporal stability (stability.py), ranking (ranking.py)   │
 └───────────────┬───────────────────────────────────────────┘
                 │ EvaluationResult (decision CLEAR|PENDING|HOLD|FAULT)
                 ▼
 StationStateMachine (app/domain/state_machine.py) ── deterministic, timers via `now`
                 ▼
 RunManager (app/runtime) ─▶ AuditLog (hash-chained, SQLite) ─▶ exports JSON/HTML
                 ▼
 FastAPI (app/api): REST + WebSocket /ws/stream ─▶ React dashboard (frontend/)
```

The frontend renders the state the backend sends and makes no safety decisions of its own.

## 2. Clock and determinism

- `RunClock` (runtime) is a run clock in seconds. It starts at wall time, advances at `speed × wall dt` and stops while paused. Every `now` comes from it.
- The simulator advances in fixed `dt = 0.1 s` steps (10 Hz). `SimulatorSource.step()` produces exactly one frame. Tests and evaluation call `step()` and pass `now = frame.timestamp`. They never sleep and never read the wall clock.
- When a source returns `None`, the RunManager **re-evaluates the last observation with the new `now`**. That makes a frozen or dead camera become a FAULT through the freshness rule.

## 3. Check catalogue (IDs are part of the contract)

| check_id | scope | rule (default policy) | blocks |
|---|---|---|---|
| `seat.<S>.occupancy` | SEAT | OCCUPIED/EMPTY with conf ≥ `occupancy_min_conf` and occlusion ≤ max → PASS; otherwise UNKNOWN | yes when UNKNOWN |
| `seat.<S>.restraint` | SEAT | Occupied: state in `restraint_pass_states` with conf ≥ `pass_min_conf` → PASS. OPEN/PARTIAL → HOLD (CRITICAL). UNKNOWN or low conf → UNKNOWN. Empty: OPEN/PARTIAL → `empty_seat_restraint_policy` (WARN non-blocking by default). Occupancy unknown → UNKNOWN | yes |
| `seat.<S>.belt` | SEAT | Occupied and `belt_required`: BUCKLED with conf ≥ min → PASS; UNBUCKLED → HOLD; NOT_VISIBLE → UNKNOWN. Empty → NOT_APPLICABLE | yes |
| `seat.<S>.posture` | SEAT | Occupied: UPRIGHT → PASS; `blocking_postures` → HOLD; `warning_postures` → WARN (non-blocking); MISSING/UNKNOWN → UNKNOWN. Empty → NOT_APPLICABLE | yes |
| `seat.<S>.loose_article` | SEAT | Produced by the LooseArticleEngine (see §5) | yes |
| `station.gate.<G>` | STATION | CLOSED with conf ≥ min → PASS; OPEN/CLOSING/OBSTRUCTED → HOLD (CRITICAL); missing observation/UNKNOWN → UNKNOWN | yes |
| `station.restricted_zone` | STATION | Any non-seated person whose foot point (bottom-centre of bbox) lies in a RESTRICTED zone with conf ≥ `detect_min_conf` → HOLD (CRITICAL). The operator is not exempt | yes |
| `station.platform_objects` | STATION | LooseArticleEngine: an object on PLATFORM/RESTRICTED/EXIT with no seat association → HOLD | yes |
| `station.train_alignment` | STATION | present and aligned with conf ≥ min → PASS; otherwise HOLD | yes |
| `operator.visual_check` | OPERATOR | An OPERATOR person with gesture VISUAL_CHECK and conf ≥ min, seen since `loading_complete` became true in this cycle (latched; reset each cycle) → PASS; not yet seen → UNKNOWN ("operator visual check not observed") | yes |
| `camera.<C>.freshness` | CAMERA | `now − health.frame_timestamp > stale_frame_timeout_ms`, status STALE/FAILED, or fps < `min_fps` → FAULT (SYSTEM_HEALTH) | yes |
| `camera.<C>.quality` | CAMERA | lighting < `min_lighting_score` or global occlusion > max → UNKNOWN (SYSTEM_HEALTH) | yes |
| `model.health` | CAMERA | `health.model_available == false` → FAULT | yes |

`<S>` is a seat id such as `C2-R1-S2`, `<G>` is a gate id from `station_policy.gate_ids`, and `<C>` is the observation's camera id. If the active camera has no region for a seat, every seat check for that seat is UNKNOWN ("seat not covered by camera").

**Decision aggregation:** if any blocking check is FAULT, the decision is **FAULT**. Otherwise, if any blocking check is HOLD or UNKNOWN, it is **HOLD**. Otherwise, if any blocking check is WARN (still verifying), it is **PENDING**. Otherwise it is **CLEAR**.

## 4. Temporal stability (`stability.py`)

The rule is applied per check to the evaluator's own rules. LooseArticleEngine checks bypass it because the engine has its own temporal logic.

- A raw HOLD, UNKNOWN or FAULT is reported **immediately**. This is fail-safe: a critical fault triggers HOLD within one frame (≤100 ms at 10 Hz).
- A raw PASS after any non-PASS output becomes `WARN` with `blocks_dispatch=true` and `stability.verifying=true`. The explanation reads "Verifying: k/N stable frames". After `pass_stable_frames` consecutive raw PASS frames it becomes PASS.
- A non-blocking WARN, such as the empty-seat restraint warning, stays WARN with `blocks_dispatch=false`.

## 5. Loose-article subsystem (`app/loose_articles`)

1. **Taxonomy** (`taxonomy.py`) maps detector or simulator labels to `ArticleClass`. It keeps `raw_label` and `raw_confidence`. COCO mapping: cell phone→PHONE, handbag/backpack/suitcase→BAG, bottle/cup/wine glass→BOTTLE, umbrella→UMBRELLA, teddy bear→PLUSH, sports ball/frisbee/remote→UNKNOWN_HANDHELD. COCO has no hat or keys class; the simulator covers those.
2. **Association** (`association.py`) determines zone membership from the object centre-in-polygon for each zone type. It then scores candidate seats using the seat-polygon containment/overlap, the overlap with the rider bbox, and the distance from the object centre to the rider/seat centre (≤ `association_max_distance_px`). If the second-best occupied seat scores at least `association_ambiguity_ratio` × the best, the association is **ambiguous**: `seat_id=None`, both seats go in `candidate_seats`, and the state is AMBIGUOUS, which HOLDs both seats.
3. **Location and secured state** (`policy.py`):
   - The observed location is used if `containment_conf ≥ secured_min_conf`. Otherwise the location is derived from the zone.
   - An approved location (`approved_secured_locations`) with enough confidence → SECURED. An approved location with low confidence, or an occluded object → AMBIGUOUS.
   - HAND/LAP/FEET/HEAD/OPEN_BAG/OPEN_POCKET/HANGING → UNSECURED. SEAT_UNSPECIFIED → AMBIGUOUS. PLATFORM/RESTRICTED_ZONE/EXIT_PATH → UNSECURED (platform object).
   - The class policy action (HOLD/WARN/ALLOW) then applies.
4. **Temporal behaviour** (`tracker.py`, `engine.py`):
   - Tracks persist by `track_hint`, or by IoU ≥ `track_iou_match`.
   - Confidence below `detect_min_conf` is ignored.
   - Unsecured with conf ≥ `immediate_hold_conf` → HOLD immediately.
   - Lower confidence → PENDING_WARNING (non-blocking, listed in `pending_warnings`). It escalates to HOLD after `escalate_after_frames` frames of persistence.
   - Clearing needs `clear_stable_frames` consecutive fresh frames in which the object is gone, SECURED, or no longer associated with the rider. During that time the status is RECHECK, which is blocking and shown as WARN/verifying.
   - Tracks are removed from the active set after `track_max_missed_frames`, but they stay in the history for the audit log.
5. **Operator actions:**
   - `GUEST_SECURED_ITEM` and `OPERATOR_REMOVED_ITEM` put the track into RECHECK. Fresh observations must confirm the action before it clears. In simulator mode the RunManager also tells the simulator to move or remove the object.
   - `FALSE_DETECTION_CONFIRMED` needs a reason. It marks the track as resolved with source OPERATOR_CONFIRMED and keeps all of its evidence and history.
6. **Dispatch** is refused while any PENDING_WARNING exists. A pending warning does not revoke READY, which avoids flicker, but it does block the DISPATCH action.

## 6. Station state machine

- With no run, the state is IDLE. Starting a run puts it in LOADING.
- **LOADING**: stays here until `observation.loading_complete` is true, then moves to CHECKING. A FAULT decision during LOADING goes straight to FAULT.
- **Verification states** (CHECKING/HOLD/READY/FAULT), evaluated on every frame:
  - FAULT → FAULT.
  - HOLD → HOLD.
  - PENDING → CHECKING.
  - CLEAR → READY if the operator has confirmed, otherwise CHECKING (shown as "All checks pass — awaiting operator confirmation").
  - Any decision other than CLEAR **revokes the operator confirmation**, and the revocation is audit-logged.
  - If `loading_complete` goes false, the state returns to LOADING.
- **CONFIRM_CLEAR** is accepted only in CHECKING with decision CLEAR. It sets the confirmation and moves to READY.
- **DISPATCH** is accepted only when the state is READY, the decision is CLEAR, the operator has confirmed, and there are no pending warnings. It moves to DISPATCHING and uses up the confirmation.
- **Timers** run from `tick(now)`: DISPATCHING lasts `dispatching_s`, then CYCLE_RUNNING lasts `cycle_running_s`, then UNLOADING lasts `unloading_s`, then LOADING. Evaluation results are ignored during these phases.
- **BEGIN_CHECKS** (used in video mode) marks loading as complete.
- **OVERRIDE** goes to the evaluator. It applies only to a single check whose current status is UNKNOWN; HOLD and FAULT checks cannot be overridden. The check is then shown as PASS with source OPERATOR_CONFIRMED and an `override` flag in its evidence note. The override lasts until the next cycle, or until the raw status becomes HOLD/FAULT. It needs a typed reason of at least 8 characters.
- Every action is audited, and so is every rejected action, with its reason.

## 7. Routing of operator actions (RunManager)

- CONFIRM_CLEAR, DISPATCH, BEGIN_CHECKS and ACKNOWLEDGE go to `state_machine.on_operator_action`.
- GUEST_SECURED_ITEM, OPERATOR_REMOVED_ITEM, FALSE_DETECTION_CONFIRMED and OVERRIDE go to `evaluator.apply_operator_action`. In simulator mode, if a secured or removed action is accepted, the RunManager then calls `source.apply_control({"type":"resolve_article","object_id": track.source_object_id,"resolution":"secured"|"removed"})`.

## 8. Module constructors (contract)

```python
StationEvaluator(config: RideConfig, camera_id: str, mode: RunMode)          # app/domain/evaluator.py
StationStateMachine(config: RideConfig, start_state=StationState.LOADING)    # app/domain/state_machine.py
LooseArticleEngineImpl(config: RideConfig, camera_id: str)                   # app/loose_articles/engine.py
SimulatorSource(config, scenario_id: str, seed: int | None = None)           # app/simulator/engine.py ; .step(), .scenario, .sim_time
load_scenarios(dir: Path | None = None) -> dict[str, ScenarioDefinition]     # app/simulator/scenarios.py
FAULT_PRESETS: list[dict]  # {id,label,category,description,command}       # app/simulator/faults.py
VideoSource(config, camera_id: str, source: str, loop: bool = True)          # app/vision/pipeline.py ; source = "sample:<name>" | path | "webcam:<idx>"
vision_status() -> dict  # model_available, model_name, model_version, pose_available, error, setup_instructions
```

## 9. API (backend, port 8000)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | liveness, version, vision status |
| GET | `/api/config` | ride config, hash, version |
| GET | `/api/scenarios` | scenario list (id, title, description, category, expected) |
| GET | `/api/faults` | fault preset catalogue |
| POST | `/api/runs` | `{mode, scenario_id?, video_source?, speed?}`: starts a run and stops any previous run |
| GET | `/api/runs/current` | latest StationSnapshot |
| POST | `/api/runs/current/control` | `{action: play\|pause\|reset\|speed\|load_scenario, value?}` |
| POST | `/api/runs/current/faults` | `{preset_id}` or `{command}`: inject a fault |
| DELETE | `/api/runs/current/faults` | clear injected faults |
| POST | `/api/runs/current/operator-actions` | OperatorAction body (timestamp filled by server) → OperatorActionResult |
| GET | `/api/runs` | RunSummary list |
| GET | `/api/runs/{id}/events?after_seq=&limit=` | audit events |
| GET | `/api/runs/{id}/snapshots/{snapshot_id}` | stored evidence snapshot (StationSnapshot JSON) |
| GET | `/api/runs/{id}/snapshots/{snapshot_id}.jpg` | annotated frame (video mode) |
| GET | `/api/runs/{id}/export.json` | full audit export |
| GET | `/api/runs/{id}/report.html` | human-readable report |
| GET | `/api/runs/{id}/verify` | hash-chain verification |
| POST | `/api/video/upload` | upload a clip (multipart) |
| GET | `/api/video/stream.mjpg` | annotated MJPEG stream (video mode) |
| GET | `/api/vision/status` | model availability and setup instructions |
| WS | `/ws/stream` | server pushes `{"type":"snapshot","data":StationSnapshot}` at ≤10 Hz and `{"type":"event","data":AuditEvent}` |

Evidence snapshots are stored on every check transition into HOLD/UNKNOWN/FAULT, every decision change, and every operator action. Each one is the full StationSnapshot, plus the JPEG in video mode, and is referenced by `AuditEvent.snapshot_id`.

The audit hash chain is `hash = sha256(prev_hash + canonical_json(event_without_hash))`, starting from `prev_hash = "0"*64`.

## 10. Simulator geometry

The virtual overhead camera is 1280×720 (`config/rides/demo_coaster.yaml`, generated by `scripts/gen_demo_geometry.py`):

- The train runs along +x. The exit platform is above the train and the load platform with air gates G1–G6 is below it.
- Approved storage bins are along the bottom edge. The restricted dispatch envelope is on the track ahead of the train, and the operator panel is at the bottom right.
- Seat `C{c}-R{r}-S{s}`: x0 = 140 + (c−1)·350 + (r−1)·150 and width 130. S1 spans y 285–365 and S2 spans y 375–455.
