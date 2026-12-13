# ClearToDispatch — Architecture (v1 contracts; additive changes recorded in AGENT_HANDOFFS.md)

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
| `seat.<S>.restraint` | SEAT | Occupied: state in `restraint_pass_states` with conf ≥ `pass_min_conf` → PASS. OPEN/PARTIAL with conf ≥ `immediate_hold_min_conf` → HOLD (CRITICAL); below it → UNKNOWN with severity CRITICAL ("Possible open lap bar ..."). UNKNOWN or low-conf pass state → UNKNOWN. Placeholder model / conf 0 → UNKNOWN "not observed by this camera — cannot verify". Empty (confident, contradiction-free): OPEN/PARTIAL → `empty_seat_restraint_policy` (WARN non-blocking by default, only if the reading meets `pass_min_conf`, else UNKNOWN). Occupancy unknown → UNKNOWN | yes |
| `seat.<S>.belt` | SEAT | Occupied and `belt_required`: BUCKLED with conf ≥ min → PASS; UNBUCKLED → HOLD (low conf: UNKNOWN, CRITICAL); NOT_VISIBLE → UNKNOWN. Empty → NOT_APPLICABLE | yes |
| `seat.<S>.posture` | SEAT | Occupied: UPRIGHT with conf ≥ `pass_min_conf` → PASS; `blocking_postures` (or any unclassified posture) → HOLD (low conf: UNKNOWN, CRITICAL); `warning_postures` with conf ≥ `pass_min_conf` → WARN (non-blocking), lower → UNKNOWN; MISSING/UNKNOWN → UNKNOWN. Empty → NOT_APPLICABLE | yes |
| `seat.<S>.loose_article` | SEAT | Produced by the LooseArticleEngine (see §5) | yes |
| `station.gate.<G>` | STATION | CLOSED with conf ≥ min → PASS; OPEN/CLOSING/OBSTRUCTED → HOLD (CRITICAL) at conf ≥ `immediate_hold_min_conf`, else UNKNOWN (CRITICAL); missing observation/UNKNOWN → UNKNOWN | yes |
| `station.restricted_zone` | STATION | Any non-seated person whose foot point (bottom-centre of bbox) lies in a RESTRICTED zone with conf ≥ `detect_min_conf` → HOLD (CRITICAL). The operator is not exempt | yes |
| `station.platform_objects` | STATION | LooseArticleEngine: an object on PLATFORM/RESTRICTED/EXIT with no seat association → HOLD | yes |
| `station.train_alignment` | STATION | present and aligned with conf ≥ min → PASS; misaligned/absent → HOLD at conf ≥ `immediate_hold_min_conf`, else UNKNOWN (CRITICAL). Video mode reports the train not observed (conf 0) → UNKNOWN | yes |
| `operator.visual_check` | OPERATOR | An OPERATOR person with gesture VISUAL_CHECK and valid conf ≥ min, seen on a *usable* frame since `loading_complete` became true in this cycle (latched; reset each cycle) → PASS; not yet seen → UNKNOWN ("Operator visual check not observed"). Never overridable | yes |
| `camera.<C>.freshness` | CAMERA | `now − health.frame_timestamp > stale_frame_timeout_ms`, status STALE/FAILED, or fps < `min_fps` → FAULT (SYSTEM_HEALTH) | yes |
| `camera.<C>.quality` | CAMERA | lighting < `min_lighting_score` or global occlusion > max → UNKNOWN (SYSTEM_HEALTH) | yes |
| `model.health` | CAMERA | `health.model_available == false` → FAULT | yes |

`<S>` is a seat id such as `C2-R1-S2`, `<G>` is a gate id from `station_policy.gate_ids`, and `<C>` is the observation's camera id. If the active camera has no region for a seat, every seat check for that seat is UNKNOWN ("seat not covered by camera").

Cross-cutting rules: an invalid confidence (NaN, ±inf, negative, > 1) never meets any threshold and gives UNKNOWN; a seat reported EMPTY with rider evidence gives occupancy UNKNOWN ("contradictory evidence"), so restraint/belt/posture block; conflicting duplicate seat observations give that seat's checks UNKNOWN. Checks for values the video pipeline does not measure keep the frame's `MODEL_INFERENCE` source but carry `evidence.note = "not observed"`. `runtime` may add synthetic blocking checks `system.evaluator` / `system.runtime` (SYSTEM_HEALTH) on software or persistence failures.

**Decision aggregation:** if any blocking check is FAULT, the decision is **FAULT**. Otherwise, if any blocking check is HOLD or UNKNOWN, it is **HOLD**. Otherwise, if any blocking check is WARN (still verifying), it is **PENDING**. Otherwise it is **CLEAR**.

## 4. Temporal stability (`stability.py`)

The rule is applied per check to the evaluator's own rules. LooseArticleEngine checks bypass it because the engine has its own temporal logic.

- A raw HOLD, UNKNOWN or FAULT is reported **immediately**. This is fail-safe: a critical fault triggers HOLD within one frame (≤100 ms at 10 Hz).
- A raw PASS after any non-PASS output becomes `WARN` with `blocks_dispatch=true` and `stability.verifying=true`. The explanation reads "Verifying: k/N stable frames". After `pass_stable_frames` consecutive raw PASS frames it becomes PASS.
- A non-blocking WARN, such as the empty-seat restraint warning, stays WARN with `blocks_dispatch=false`.
- **Usable-frame gating.** A frame advances a streak only if it is *usable*: camera freshness (including the camera id), image quality and model health all PASS (`checks.frame_unusable_reason`), and its capture time (`health.frame_timestamp`) is strictly later than the last usable frame's. An unusable frame resets PASS streaks (health checks themselves are exempt), so during a dark, stale or occluded frame every other check shows "Verifying 0/N" behind the health fault. The identity of a frame is `policies.observation_key` (frame id, timestamps, article digest), so re-evaluating the identical observation never advances anything, while a reused frame id with different content is still processed.

## 5. Loose-article subsystem (`app/loose_articles`)

1. **Taxonomy** (`taxonomy.py`) maps detector or simulator labels to `ArticleClass`. It keeps `raw_label` and `raw_confidence`. COCO mapping: cell phone→PHONE, handbag/backpack/suitcase→BAG, bottle/cup/wine glass→BOTTLE, umbrella→UMBRELLA, teddy bear→PLUSH, sports ball/frisbee/remote→UNKNOWN_HANDHELD. COCO has no hat or keys class; the simulator covers those.
2. **Association** (`association.py`) determines zone membership from the object centre-in-polygon for each zone type. It then scores candidate seats using the seat-polygon containment/overlap, the overlap with the rider bbox, and the distance from the object centre to the rider/seat centre (≤ `association_max_distance_px`). Distance alone never associates: direct evidence (seat overlap, rider-box overlap or a nearby wrist) is required. Every occupied seat scoring at least `association_ambiguity_ratio` × the best makes the association **ambiguous**: `seat_id=None`, all those seats go in `candidate_seats`, and the state is AMBIGUOUS, which HOLDs every candidate seat (scenario `ambiguous_seat_association`).
3. **Location and secured state** (`policy.py`):
   - The observed location is used if `containment_conf ≥ secured_min_conf`. Otherwise the location is derived from the zone.
   - An approved location (`approved_secured_locations`) with enough confidence → SECURED. An approved location with low confidence, or an occluded object → AMBIGUOUS.
   - HAND/LAP/FEET/HEAD/OPEN_BAG/OPEN_POCKET/HANGING → UNSECURED. SEAT_UNSPECIFIED → AMBIGUOUS. PLATFORM/RESTRICTED_ZONE/EXIT_PATH → UNSECURED (platform object).
   - A claimed STORAGE_BIN/LOCKER location whose centre lies in a seat polygon or rider box (and not in a STORAGE_BIN zone) is a contradictory container claim → AMBIGUOUS. A malformed detector confidence → AMBIGUOUS, HOLD at once (`R-LA-INVALID-CONF-01`).
   - The class policy action (HOLD/WARN/ALLOW) then applies.
4. **Temporal behaviour** (`tracker.py`, `engine.py`):
   - Tracks persist by `track_hint`, or by IoU ≥ `track_iou_match` (suppressed tracks: identical `track_hint` only, never IoU).
   - Confidence below `detect_min_conf` is ignored.
   - Unsecured with conf ≥ `immediate_hold_conf` → HOLD immediately.
   - Lower confidence → PENDING_WARNING (listed in `pending_warnings`). It escalates to HOLD when violations are seen on `escalate_after_frames` of the last `escalate_after_frames + track_max_missed_frames` usable frames (leaky window: a miss ages the window, it does not reset it). A pending warning from a blocking violation never expires; it is withdrawn only after `clear_stable_frames` usable confirming frames.
   - Clearing needs `clear_stable_frames` fresh, usable frames in which the object is gone, SECURED, or no longer associated with the rider. "Gone" counts only if every implicated seat passes `policies.seat_clear_evidence_reason` (covered, one observation, not occluded beyond the limit, confident OCCUPIED or contradiction-free EMPTY). During that time the status is RECHECK, which is blocking and shown as WARN/verifying. An unusable frame freezes escalation/expiry and resets clear progress.
   - Non-blocking tracks are removed from the active set after `track_max_missed_frames`, but they stay in the history for the audit log. HOLD/RECHECK tracks never expire.
5. **Operator actions:**
   - `GUEST_SECURED_ITEM` and `OPERATOR_REMOVED_ITEM` put the track into RECHECK. Fresh observations must confirm the action before it clears. In simulator mode the RunManager also tells the simulator to move or remove the object.
   - `FALSE_DETECTION_CONFIRMED` needs a reason. It marks the track as resolved with source OPERATOR_CONFIRMED and keeps all of its evidence and history. At most 3 per cycle are accepted on HOLD tracks with confidence ≥ `immediate_hold_conf` (`engine.MAX_FALSE_DETECTIONS_PER_CYCLE`); the count and all suppressions reset at `new_cycle()`, which `StationEvaluator.reset_cycle()` calls.
6. **Pending warnings and dispatch.** While any blocking `article:` pending warning exists the decision can still be CLEAR (no red flash), but the state machine keeps CHECKING, refuses CONFIRM_CLEAR and DISPATCH, and revokes an existing confirmation (audited "new pending loose-article warning (...)").

## 6. Station state machine

- With no run, the state is IDLE. Starting a run puts it in LOADING.
- **LOADING**: stays here until `observation.loading_complete` is true, then moves to CHECKING. A FAULT decision during LOADING goes straight to FAULT.
- **Verification states** (CHECKING/HOLD/READY/FAULT), evaluated on every frame:
  - FAULT → FAULT.
  - HOLD → HOLD.
  - PENDING → CHECKING.
  - CLEAR with a pending `article:` warning → CHECKING, and the confirmation is revoked.
  - CLEAR → READY if the operator has confirmed (or `operator_confirmation_required` is false), otherwise CHECKING (shown as "All checks pass — awaiting operator confirmation").
  - Any decision other than CLEAR **revokes the operator confirmation**, and the revocation is audit-logged.
  - If `loading_complete` goes false, the state returns to LOADING.
- **CONFIRM_CLEAR** is accepted only in CHECKING with decision CLEAR, no pending loose-article warning, and a last evaluation no older than `stale_frame_timeout_ms`. It sets the confirmation and moves to READY.
- **DISPATCH** is accepted only when the state is READY, the decision is CLEAR, the operator has confirmed, there are no pending warnings, and the last evaluation is no older than `stale_frame_timeout_ms`. It moves to DISPATCHING and uses up the confirmation.
- **Runtime guards** (`runtime/actions.py::proceed_refusal`, applied before the state machine): CONFIRM_CLEAR and DISPATCH are also refused while the run is paused ("Paused — resume to dispatch"), while the last result is invalidated by an injected fault, a fault clear, a simulator article resolution or a video BEGIN_CHECKS ("Evaluation out of date (...) — wait for a fresh frame", cleared when a new frame is evaluated), when the last result is older than 1 s of wall-clock time, and while a runtime fault is active. The RunManager runs one tick before CONFIRM/DISPATCH (unless paused or faulted). The snapshot's `actions` reflect the paused/invalidated guards; the wall-age bound is enforced at action time.
- **Timers** run from `tick(now)`: DISPATCHING lasts `dispatching_s`, then CYCLE_RUNNING lasts `cycle_running_s`, then UNLOADING lasts `unloading_s`, then LOADING. Evaluation results are ignored during these phases.
- **BEGIN_CHECKS** (used in video mode) marks loading as complete. In SIMULATOR mode it does not override the source's own `loading_complete`.
- **OVERRIDE** goes to the evaluator. It applies only to a single check whose displayed and raw status are both UNKNOWN, and only when that UNKNOWN comes from degraded-but-real evidence of a safe state. It is refused for HOLD/FAULT; camera/model checks; `operator.visual_check`; `station.restricted_zone`; loose-article and platform checks; hazard readings at any confidence (restraint not in the pass states or UNKNOWN, belt not BUCKLED, blocking/unclassified posture, gate not CLOSED, train misaligned/absent, contradictory occupancy); never-observed values (no observation, not covered, conf 0, placeholder restraint, no belt model, gate missing, train conf 0); confidence < 0.2; and once `MAX_OVERRIDES_PER_CYCLE = 2` overrides have been accepted this cycle (withdrawn ones count). It needs a typed reason of at least 8 characters. The check is then shown as PASS with source OPERATOR_CONFIRMED and `evidence.note = "OVERRIDE: <reason>"`. It is withdrawn (audited in the check explanation) when the raw status changes, the evidence fingerprint changes (reported state, gate/train state, subject, evidence ids, occlusion), the evidence degrades (not observed, conf < 0.2 or < half the grant-time value), and on `reset_cycle()` / `reset()`.
- Every action is audited, and so is every rejected action, with its reason.

## 7. Routing of operator actions (RunManager)

- CONFIRM_CLEAR, DISPATCH, BEGIN_CHECKS and ACKNOWLEDGE go to `state_machine.on_operator_action`.
- GUEST_SECURED_ITEM, OPERATOR_REMOVED_ITEM, FALSE_DETECTION_CONFIRMED and OVERRIDE go to `evaluator.apply_operator_action`. In simulator mode, if a secured or removed action is accepted, the RunManager then calls `source.apply_control({"type":"resolve_article","object_id": track.source_object_id,"resolution":"secured"|"removed"})`.
- CONFIRM_CLEAR and DISPATCH first pass the runtime guards in §6. Request bodies are validated: `operator_id` ≤ 64, `target_id` ≤ 200, `reason` ≤ 500 characters, no control characters or surrogates, no NaN/Infinity. A domain rejection returns HTTP 200 with `accepted: false`; every rejection is audited as OPERATOR_ACTION_REJECTED.
- The RunManager calls `evaluator.reset_cycle()` on UNLOADING → LOADING (clears the operator latch, overrides, the override count, and loose-article suppressions and the false-detection count).

## 8. Module constructors (contract)

```python
StationEvaluator(config: RideConfig, camera_id: str, mode: RunMode)          # app/domain/evaluator.py
StationStateMachine(config: RideConfig, start_state=StationState.LOADING, mode=None)  # app/domain/state_machine.py
LooseArticleEngineImpl(config: RideConfig, camera_id: str)                   # app/loose_articles/engine.py
SimulatorSource(config, scenario_id: str, seed: int | None = None)           # app/simulator/engine.py ; .step(), .scenario, .sim_time
load_scenarios(dir: Path | None = None) -> dict[str, ScenarioDefinition]     # app/simulator/scenarios.py
FAULT_PRESETS: list[dict]  # {id,label,category,description,command}       # app/simulator/faults.py
VideoSource(config, camera_id: str, source: str, loop: bool = True)          # app/vision/pipeline.py ; the API accepts only "sample:<name>" | "upload:<filename>" | "webcam:<idx>"
vision_status() -> dict  # model_available, model_name, model_version, pose_available, error, setup_instructions
```

## 9. API (backend, port 8000)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | liveness, version, vision status |
| GET | `/api/config` | ride config, hash, version |
| GET | `/api/scenarios` | scenario list (id, title, description, category, expected) |
| GET | `/api/faults` | fault preset catalogue |
| POST | `/api/runs` | `{mode, scenario_id?, video_source?, speed?}`: starts a run and stops any previous run (201 + StationSnapshot). `video_source` must be `sample:<[A-Za-z0-9_-]+>`, `upload:<filename>` or `webcam:<n>` (422 `INVALID_VIDEO_SOURCE`; webcam 403 `WEBCAM_DISABLED` when `CTD_ALLOW_WEBCAM=0`, the docker-compose default) |
| GET | `/api/runs/current` | latest StationSnapshot |
| DELETE | `/api/runs/current` | stop the current run (returns its RunSummary) |
| POST | `/api/runs/current/control` | `{action: play\|pause\|reset\|speed\|load_scenario, value?}` |
| POST | `/api/runs/current/faults` | `{preset_id}`, or `{command}` where `command` is `{"type":"inject","preset_id"}` or `{"type":"command","action","params"}` with `action` from the simulator fault vocabulary (`FAULT_COMMAND_ACTIONS`); anything else → 422 `FAULT_COMMAND_NOT_ALLOWED` / `FAULT_COMMAND_INVALID`. Returns `{ok, reply}` |
| DELETE | `/api/runs/current/faults` | clear injected faults |
| POST | `/api/runs/current/operator-actions` | OperatorAction body (timestamp filled by server) → OperatorActionResult |
| GET | `/api/runs` | RunSummary list |
| GET | `/api/runs/{id}/events?after_seq=&limit=` or `?tail=N` | audit events (plain `AuditEvent[]`); `tail` returns the newest N in ascending order |
| GET | `/api/runs/{id}/snapshots/{snapshot_id}` | stored evidence snapshot (StationSnapshot JSON) |
| GET | `/api/runs/{id}/snapshots/{snapshot_id}.jpg` | annotated frame (video mode) |
| GET | `/api/runs/{id}/export.json` | full audit export |
| GET | `/api/runs/{id}/report.html` | human-readable report |
| GET | `/api/runs/{id}/verify` | hash-chain verification: `{run_id, ok, status, first_bad_seq, event_count, problems[], gaps[], expected_last_seq, algorithm, last_hash}`. `status` is `ok` / `failed` / `disabled`; with `audit.hash_chain: false`, `ok` is `null` ("not verified") |
| POST | `/api/video/upload` | upload a clip (multipart, streamed; 411 without Content-Length, 413 over the limit) → `{filename, original_filename, size_bytes, video_source: "upload:<filename>"}` |
| GET | `/api/video/stream.mjpg` | annotated MJPEG stream (video mode) |
| GET | `/api/vision/status` | model availability and setup instructions |
| WS | `/ws/stream` | first message `{"type":"snapshot"}` or `{"type":"idle"}`; then snapshots at ≤10 Hz (coalesced, plus one after each action; ~1 Hz heartbeat while paused) and every `{"type":"event","data":AuditEvent}` (never dropped; a client 20k events behind is closed with 1013). `ping` → `{"type":"pong"}`. The Origin must be in `cors_origins`, the same host, or a loopback origin when the server is loopback-bound; a missing Origin is allowed |

Evidence snapshots are stored on every check transition into HOLD/UNKNOWN/FAULT, every decision change, and every operator action. Each one is the full StationSnapshot, plus the JPEG in video mode, and is referenced by `AuditEvent.snapshot_id`.

Errors are always `{"error":{"code","message","detail"}}`. The API has no authentication.

The audit hash chain is `hash = sha256(prev_hash + canonical_json(event_without_hash))`, starting from `prev_hash = "0"*64`. `canonical_json` is `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)` over the event in JSON mode; bodies are sanitized before hashing and storing (NaN/±Inf → `null`, lone surrogates replaced). Verification also accepts the legacy `ensure_ascii=False` encoding. Each run stores a tail anchor (`last_seq`, `last_hash`; written at most once per second while live and always on RUN_ENDED), so a truncated tail, a missing RUN_ENDED on an ended run, or an event-count mismatch fails verification. The JSON export carries `disclaimer`, `operator_confirmation_required`, `chain_verification` (same fields as `/verify`) and `limitations` (which follow the run's config); the HTML report shows a banner when confirmation was disabled.

## 10. Simulator geometry

The virtual overhead camera is 1280×720 (`config/rides/demo_coaster.yaml`, generated by `scripts/gen_demo_geometry.py`):

- The train runs along +x. The exit platform is above the train and the load platform with air gates G1–G6 is below it.
- Approved storage bins are along the bottom edge. The restricted dispatch envelope is on the track ahead of the train, and the operator panel is at the bottom right.
- Seat `C{c}-R{r}-S{s}`: x0 = 140 + (c−1)·350 + (r−1)·150 and width 130. S1 spans y 285–365 and S2 spans y 375–455.
