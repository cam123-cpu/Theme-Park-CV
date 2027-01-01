# Safety and limitations

**ClearToDispatch is a decision-support prototype with a simulated dispatch interlock. It is not a
safety system, it is not certified, and it must not be connected to, or relied on in place of, any
real ride control.**

This document says what the prototype is for, what it does not claim, which fail-safe principles
are implemented (with pointers to code and tests), what is simulated and what is inferred, the known
limitations, how it responds to failures, and what a real pilot would require.

---

## 1. Intended use

- **Demonstration and research.** It shows how an independent visual verification layer at a ride
  load station *could* present per-seat and station-level evidence to an operator, how it should
  behave when it is uncertain, and how its decisions can be audited.
- **Advisory only.** Its output is a recommendation (CLEAR / PENDING / HOLD / FAULT) plus reasons. The
  "Dispatch (simulated)" button changes a software state and nothing else.
- **Human in the loop.** READY requires a separate operator confirmation (**Confirm all clear**) in
  addition to a CLEAR result. The operator remains responsible for the dispatch decision.
  **Warning:** this is a config setting (`station_policy.operator_confirmation_required`, default
  and shipped value `true`). Setting it to `false` lets a CLEAR result reach READY without a human
  confirmation. The loader **refuses** such a config unless `CTD_ALLOW_UNSAFE_CONFIG=1` is set
  (DECISIONS #22); when allowed, the override is listed in `LoadedConfig.unsafe_overrides`, and the
  audit export and HTML report show a prominent "Operator confirmation was DISABLED" banner. Do not
  demo with it off.
- The dashboard footer always shows **SIMULATED DISPATCH · DECISION SUPPORT ONLY · NOT A CERTIFIED
  SAFETY SYSTEM**, pinned so it is never truncated.

## 2. Explicit non-claims

ClearToDispatch does **not**:

- replace ride operators, attendants, or the operator's own visual check of the train;
- replace or supplement the manufacturer's ride control system, PLCs, safety relays, or restraint
  position and lock sensors;
- replace daily inspections, maintenance procedures, or regulatory and jurisdictional certification;
- implement any safety function with a safety integrity level (SIL/PL), and it is not developed under
  IEC 61508, ISO 13849, or any other functional-safety process;
- have a trained restraint classifier (video mode reports every restraint as UNKNOWN);
- claim any real-world detection, association, or decision accuracy (none has been measured);
- identify people, perform facial recognition, or compute biometric templates.

Any statement that this software "makes rides safer" is unsupported until the pilot steps in §8 are
complete.

## 3. Fail-safe principles implemented

| Principle | Behaviour | Code | Tests |
|---|---|---|---|
| **Unknown is not safe** | Any blocking check that is UNKNOWN gives a HOLD decision, never CLEAR. Low confidence on a PASS claim (< `pass_min_conf` 0.8) becomes UNKNOWN. Invalid confidences (NaN, ±inf, negative, > 1) never meet a threshold and give UNKNOWN. A low-confidence *hazard* reading (for example an OPEN lap bar below `immediate_hold_min_conf`) is UNKNOWN with severity CRITICAL ("Possible ...") and is not overridable. The only route from UNKNOWN to a passing check is the narrow override below | `backend/app/domain/checks.py`, `policies.py`, `evaluator.py` (aggregation) | `tests/domain/test_domain_evaluator.py::test_decision_aggregation`, `::test_lighting_makes_station_hold`, `tests/domain/test_safety_fixes.py` |
| **Contradictory evidence is unknown** | A seat reported EMPTY together with rider evidence (rider box or track, posture, belt state, keypoints) gives occupancy UNKNOWN; restraint, belt and posture then block. Conflicting duplicate seat observations give UNKNOWN | `domain/policies.py::rider_evidence`, `checks.py` | `tests/domain/test_safety_fixes.py` |
| **Only usable frames are temporal evidence** | A frame advances PASS streaks, the operator visual-check latch, loose-article escalation/clear counters and "item gone" evidence only if camera freshness (incl. camera id), image quality and model health all PASS and its capture time is later than the last usable frame. Unusable frames can still raise hazards. "Gone" counts only when the held seat was visible and occupancy-verified | `domain/checks.py::frame_unusable_reason`, `stability.py`, `loose_articles/engine.py` | `tests/adversarial/test_adv_redteam2.py::test_c1_unusable_frames_never_clear_article_hold`, `::test_c1_stabilizer_streak_resets_on_unusable_frame`, `::test_m4_one_capture_resent_does_not_complete_streak` |
| **Faults hold immediately** | Raw HOLD/UNKNOWN/FAULT is reported on the frame it appears (≤ 100 ms at 10 Hz). Only PASS is delayed | `domain/stability.py` | `test_domain_evaluator.py::test_hold_is_immediate_within_one_frame_from_clear` |
| **Clearing needs stable evidence** | A recovered check needs `pass_stable_frames` (5) consecutive fresh, usable PASS frames. Re-evaluating the same frame never advances a counter | `domain/stability.py` | `::test_recovery_needs_n_consecutive_pass`, `::test_same_frame_reevaluation_does_not_advance_stability` |
| **Loose articles clear only on fresh evidence** | RECHECK needs 8 distinct fresh, usable frames showing the object gone, secured, or unassociated. An operator "secured"/"removed" report alone clears nothing. Contradicting evidence returns the track to HOLD. A pending warning from a blocking violation never expires, escalates through a leaky window (a missed frame does not reset it), refuses CONFIRM and DISPATCH and revokes an existing confirmation | `loose_articles/engine.py` | `tests/loose_articles/test_la_engine.py::test_clearing_requires_n_distinct_fresh_frames`, `::test_recheck_contradicted_by_fresh_evidence_returns_to_hold`, `::test_guest_secured_but_item_vanished_does_not_clear`, `tests/adversarial/test_adv_redteam2.py::test_h2_pending_warning_kept_until_stable_clear_and_refuses_confirm`, `::test_h2_new_pending_warning_revokes_confirmation` |
| **False detections are bounded** | FALSE_DETECTION_CONFIRMED needs a reason; at most 3 per cycle, counted across every track status and confidence (the 4th is refused). With several cameras the 3 are station-wide, counted per physical object across all angles (DECISIONS #27). A suppressed track continues only under the identical tracker id, never by IoU, so it cannot swallow a new real object. Suppressions are lifted at every cycle boundary | `loose_articles/engine.py`, `domain/evaluator.py::reset_cycle` | `test_adv_redteam2.py::test_h1_false_detection_cap_on_confident_holds`, `tests/loose_articles/test_la_false_detection_cap.py`, `::test_h1_suppressed_track_does_not_capture_new_real_object`, `tests/domain/test_cycle_suppression_regression.py`, `tests/fusion/test_review_round2.py` |
| **Ambiguity holds every candidate** | Ambiguous seat association holds all candidate seats. Occluded or low-confidence secured state is AMBIGUOUS, so HOLD. A class missing from the config holds | `loose_articles/association.py`, `policy.py` | `::test_ambiguous_association_holds_both_candidate_seats`, `::test_occluded_object_is_ambiguous_hold`, `::test_class_missing_from_config_holds` |
| **Container claims are trusted only where the container is, and at rest** | A STORAGE_BIN/LOCKER claim counts only with the bbox centre inside a storage-bin zone; a ZIPPERED_POUCH claim only inside the seat polygon or rider box of the one associated seat. Anything else is a contradictory claim (AMBIGUOUS, holds for HOLD classes). A track that was SECURED and whose bbox centre then moves more than max(12 px, 25 % of its larger side) is "in transit" (AMBIGUOUS, `R-LA-MOVED-01`) and must be seen at rest again through RECHECK (8 frames) before it counts as secured (DECISIONS #29). The simulator reports an item a guest is moving as in HAND | `loose_articles/policy.py::container_contradiction`, `engine.py::_guard_secured_motion`, `simulator/observe.py` | `tests/loose_articles/test_la_engine.py::test_container_claim_over_platform_is_not_secured`, `::test_secured_item_that_moves_is_rechecked_at_rest`, `tests/simulator/test_controls.py::test_guest_move_reports_item_in_hand_during_transit` |
| **Stale data is a FAULT** | Frame age > `stale_frame_timeout_ms` (500), camera STALE/FAILED, fps < 5, a camera id mismatch or a future timestamp all give FAULT. When no new frame arrives, the last observation is re-evaluated with the current time | `domain/checks.py`, `runtime/run_manager.py` | `test_domain_evaluator.py::test_dead_source_reevaluated_later_becomes_fault`, `tests/api/test_api_run_manager.py::test_stale_source_reevaluates_last_observation_with_later_now`, `tests/api/test_api_integration.py::test_real_camera_stale_faults_via_run_clock` |
| **Missing model is a FAULT** | No weights or a broken detector gives `model.health` FAULT. Video seats report confidence 0.0, never a confident EMPTY | `vision/detectors.py`, `domain/checks.py` | `tests/vision/test_vision_detectors.py::test_unavailable_detector_is_honest`, `tests/vision/test_vision_pipeline.py::test_unavailable_detector_reports_model_unavailable` |
| **A detector miss cannot certify an empty seat** | In video mode "no person detected" is reported as EMPTY at 0.6, below `occupancy_min_conf` 0.7, so it becomes UNKNOWN and holds. With the detector unavailable every seat is UNKNOWN at 0.0. The video pipeline never asserts the train is present (present=false, confidence 0) | `vision/pipeline.py` (`PipelineSettings.empty_conf`) | `tests/vision/test_vision_review_fixes.py::test_m1_low_conf_empty_drawn_as_unknown`, `::test_l4_train_not_asserted_present` |
| **Software errors fail toward HOLD/FAULT** | Evaluator exception: FAULT with a synthetic `system.evaluator` check. Any other tick exception, an audit-append failure after a state-changing operator action, or a DB persistence failure: FAULT via `system.runtime`, and CONFIRM/DISPATCH refused until recovery plus a new confirmation. Loose-article engine exception or missing check: UNKNOWN. Engine import failure: every article check UNKNOWN | `runtime/failsafe.py`, `runtime/run.py`, `domain/evaluator.py` | `tests/api/test_api_run_manager.py::test_evaluator_crash_forces_fault_not_stale_clear`, `test_domain_evaluator.py::test_engine_exception_fails_safe`, `::test_failsafe_engine_never_passes` |
| **Confirmation is revocable** | Any decision other than CLEAR withdraws the operator confirmation (audited). After HOLD/FAULT the operator must confirm again | `domain/state_machine.py` | `test_domain_state_machine.py::test_confirmation_revoked_on_any_non_clear`, `::test_fault_and_recovery_path` |
| **Confirm and dispatch are gated** | DISPATCH only with READY + CLEAR + confirmed + no pending loose-article warning + last evaluation fresher than `stale_frame_timeout_ms` (500 ms) on the run clock. CONFIRM_CLEAR only in CHECKING with CLEAR, no pending warning and a fresh evaluation. In addition the runtime refuses both while the run is paused ("Paused — resume to dispatch"), after a fault injection / fault clear / article resolution / BEGIN_CHECKS until a new frame is evaluated, when the last result is more than 1 s old in wall-clock time, and while a runtime fault is active | `domain/state_machine.py::dispatch_refusal`, `::confirm_refusal`, `runtime/actions.py::proceed_refusal` | `::test_dispatch_rejected_unless_ready`, `::test_dispatch_rejected_with_pending_article_warning`, `::test_dispatch_with_stale_result_rejected`, `test_adv_redteam2.py::test_h4_paused_run_refuses_confirm_and_dispatch`, `::test_h4_dispatch_right_after_fault_injection_refused`, `::test_h4_wall_clock_stale_result_refused` |
| **Never READY with a failing check** | Property test over random sequences | `domain/` | `tests/domain/test_domain_property.py::test_never_ready_with_failing_blocking_check` |
| **Narrow override** | Only for a check that is UNKNOWN (raw and displayed) because real evidence of a safe state is degraded. Refused for HOLD/FAULT, camera/model checks, `operator.visual_check`, `station.restricted_zone`, loose-article/platform checks, hazard readings at any confidence, never-observed values (not covered, confidence 0, placeholder restraint model, no belt model, missing gate, train confidence 0) and confidence < 0.2. At most **2 per load cycle** (withdrawn ones count). Needs a reason of ≥ 8 characters. Shown as OVERRIDDEN with source OPERATOR_CONFIRMED. Withdrawn when the raw status or the evidence fingerprint changes, when the evidence degrades (not observed, < 0.2 or < half its grant-time confidence, newly occluded) and at the next cycle | `domain/evaluator.py`, `policies.py` | `test_domain_evaluator.py::test_override_rejected_for_hold_fault_short_reason_and_unknown_target`, `::test_override_cleared_when_raw_becomes_hold`, `::test_override_cleared_on_reset_cycle`, `test_safety_fixes.py::test_override_refused_for_low_confidence_hazard_reading`, `::test_override_refused_for_unobserved_checks`, `::test_override_cap_per_cycle`, `test_adv_redteam2.py::test_m1_override_withdrawn_when_evidence_degrades` |
| **Video mode cannot reach CLEAR** | Restraint, belt, gates, train and operator gesture are unobserved in video mode and none of them is overridable, so no sequence of overrides reaches CLEAR | `domain/evaluator.py::_override_evidence_refusal`, `vision/pipeline.py` | `test_safety_fixes.py::test_webcam_bench_video_no_override_sequence_reaches_clear` |
| **The UI makes no safety decisions** | The frontend renders backend state. Actions are disabled while the stream is not live or in replay ("Stream not live — actions disabled until the feed recovers"). The override list is a convenience filter (blocking UNKNOWN checks); the backend decides and may refuse. The backend re-validates every action anyway | `frontend/src/lib/store.ts::actionsBlockedReason` | `frontend/src/**/*.test.ts(x)` (vitest), `frontend/e2e` (Playwright) |
| **Config errors and unsafe policies fail loudly** | Invalid YAML, unknown keys, missing seat regions or gate polygons, `immediate_hold_conf < detect_min_conf`, `pass_min_conf < 0.5`, OPEN/PARTIAL/UNKNOWN restraint pass states, no gates, blocking postures without STANDING/LEANING_OUT, unsecured "approved" locations, and health/confidence thresholds outside safety bounds (DECISIONS #21) refuse to start. No silent defaults. Toggles that switch off a check, gate, stabilization, audit hash chain or face blur (operator confirmation / visual check / train alignment, belt, empty-seat PASS, SLUMPED not blocking, platform/ambiguity blocking, non-HOLD article classes, stable-frame counts < 3, `require_all_cameras: false`, `hash_chain: false`, `face_blur: false`) are refused unless `CTD_ALLOW_UNSAFE_CONFIG=1`; when allowed they are exposed as `unsafe_overrides` (DECISIONS #22). YAML files over 1 MB or using anchors/aliases are refused (ride configs and scenarios) | `backend/app/config/loader.py` | `test_adv_redteam2.py::test_m3_unsafe_config_refused`, `::test_m3_shipped_configs_still_validate`, `tests/config/test_pentest_config.py` |
| **Tamper-evident audit** | Every event is HMAC-SHA256 chained with a 32-byte key kept in a file outside the database (`<db dir>/keys/audit.key` or `CTD_AUDIT_KEY_PATH`), and each event records the `key_id`. CONFIG_LOADED binds the sha256 of the stored config, and evidence citations bind the snapshot JSON/JPEG hashes. Each run gets a signed run-start record and, when it ends, a signed manifest (counters, start/end, final state, config hash, snapshot hashes). Both are appended to an append-only anchor log, and retention appends a signed tombstone before deleting a run. Verification never trusts the stored config (`audit.hash_chain: false` in `config_json` cannot downgrade it). It rejects duplicate JSON keys and decreasing timestamps. A missing key gives "unverifiable (key missing)", never ok, and is never silently replaced. Only MAC-verified anchor lines count, and the anchor lines themselves are seq/prev_mac chained. A run without a valid manifest is `unverified_tail`, never ok, and signed checkpoints bound how much of a crashed run can be truncated. Pre-key runs are labelled `legacy_unkeyed` (not ok). `/api/audit/integrity` lists runs deleted without a tombstone, runs that never ended cleanly, forged or truncated anchor records and runs the current key cannot verify. `../.venv/bin/python -m app.audit.verify` checks an export offline. Every action, including rejected ones, is logged. Every decision change carries at least one CheckTransition: a transition is emitted when a check's status *or* its `blocks_dispatch` flag changes (an advisory WARN becoming a verifying WARN flips CLEAR → PENDING) | `backend/app/audit/`, `domain/evaluator.py::check_transitions` | `tests/audit/test_tamper_detection.py`, `tests/audit/test_tamper_round2.py`, `tests/domain/test_domain_evaluator.py::test_blocks_dispatch_flip_is_a_transition`, `tests/api/test_api_audit.py::test_tamper_detected_at_edited_seq`, `tests/api/test_api_review_fixes.py::test_l7_hash_chain_disabled_reports_disabled` |
| **Narrow API surface** | The fault endpoint accepts only preset injections and simulator fault commands (allowlist); `video_source` must be `sample:<name>`, `upload:<file>` or `webcam:<n>` (webcam can be disabled); NaN/Infinity in JSON bodies is rejected; WebSocket connections need an allowed or same-host Origin. Every HTTP and WebSocket request must be addressed to a loopback host name (`localhost`, `127.0.0.1`, `[::1]`, plus `CTD_ALLOWED_HOSTS`), which stops DNS rebinding; writes with a foreign `Origin` or `Sec-Fetch-Site: cross-site` are refused before rate limiting, so a hostile page can neither act (CSRF via form/no-cors "simple" requests, uploads included) nor spend the dashboard's rate budget; JSON bodies must be `application/json` and at most 64 KiB; 500s carry the security headers (DECISIONS #31). There is **no authentication**; docker-compose binds to 127.0.0.1 by default | `backend/app/api/`, `runtime/actions.py`, `runtime/factories.py` | `test_api_review_fixes.py::test_m4_fault_endpoint_allowlist`, `::test_l3_websocket_origin_check`, `test_hardening_round2.py` |

These are design properties of prototype software, verified by unit and integration tests. They are
not a substitute for verified safety software: a crashed or hung process cannot refuse anything,
which is one reason this must never be the interlock.

## 4. Simulated evidence and inferred evidence

Every check carries an `EvidenceSource`, shown as a badge in the UI and recorded in the audit log:

| Source | Meaning |
|---|---|
| `SIMULATED_GROUND_TRUTH` | Produced by the deterministic simulator. States are scripted. Confidences are **synthetic**, generated from scene conditions (lighting, occlusion) with seeded noise |
| `MODEL_INFERENCE` | Produced by real models on real frames in video mode (YOLOX-Nano detections, IoU tracks, MediaPipe keypoints or bbox heuristics, frame-quality measurements) |
| `OPERATOR_CONFIRMED` | A human assertion (override, false-detection confirmation). Never presented as a vision result |
| `SYSTEM_HEALTH` | Camera freshness, fps, lighting, occlusion, model availability |

In video mode with the shipped models, only person and article detection, tracking, posture
heuristics (confidence capped at 0.6) and camera health are inferred. Restraint is a placeholder
(UNKNOWN). Belt, gates, train alignment and the operator gesture are not observed. Note that checks
for these unobserved values still carry the `MODEL_INFERENCE` badge, because they were produced from
a video frame; their status is UNKNOWN and their explanation reads "... not observed by this camera —
cannot verify" (`evidence.note = "not observed"`). The badge names the evidence pipeline, not a
verified result. See the table in the README and
[CV_PIPELINE.md §3](CV_PIPELINE.md).

## 5. Known limitations

1. **No trained restraint model.** `PlaceholderRestraintClassifier` always returns UNKNOWN at 0.0, so
   video mode always holds, and the restraint check cannot be overridden. A reference loader exists for a model you train yourself
   (`models/restraint_classifier.onnx`, IO contract in `backend/app/vision/restraint.py`). No such model
   has been trained or validated.
2. **Video mode cannot verify gates, belts, train alignment or the operator gesture.** These are
   UNKNOWN by design and overrides of unobserved values are refused, so video mode cannot reach a
   dispatchable CLEAR. An operator can still override up to two degraded-but-real readings per
   cycle (for example an EMPTY-at-0.6 occupancy or a capped posture); the station stays on HOLD.
3. **COCO classes.** The detector was trained on COCO photographs, not ride vehicles or overhead
   station views. COCO has no hat, keys, sunglasses, camera or clothing class. Small objects (phones,
   keys) at platform-camera distances are often missed. The simulator covers the missing classes.
4. **Simple tracker.** Tracking is a greedy IoU tracker (no appearance model). Fast motion and long
   occlusions create new ids, and ids never encode identity.
5. **Single camera.** One camera per run. There is no multi-view fusion, so anything occluded from
   that viewpoint is UNKNOWN. The demo video camera covers only 4 of 12 seats.
6. **Synthetic simulator confidences.** Simulator numbers say nothing about how a real model would
   score the same scene. Evaluation on the simulator measures decision logic only.
7. **Heuristic posture.** Posture rules have hand-picked thresholds and no evaluation data. Every
   rule-derived posture (MediaPipe keypoints or bbox fallback) is capped at 0.6 confidence and
   labelled unevaluated, so it can never verify a posture alone.
8. **Occlusion metric.** Occlusion is estimated from near-uniform image blocks. A plain surface can
   read as "occluded", and a textured blocker can go undetected.
9. **Face obscuring is a heuristic.** With a working detector it pixelates and blurs the head region
   (pose head keypoints when available, else the top 32 % of the box) of every live person track,
   including tracks not re-detected for up to 5 frames, and of raw person detections down to score
   0.1. People the detector never finds are **not** blurred, and the frame says so. With no working
   detector the whole frame is pixelated. The OpenCV Haar path is used only if the installed OpenCV
   ships it (opencv-python-headless 5.x does not).
10. **Override persistence under continued occlusion.** An override is withdrawn when the raw status
    or the observed evidence changes, or when the evidence degrades. But a change that stays
    entirely hidden behind an occluder does not change the evidence the camera reports, so the
    override can stay displayed for the rest of the cycle. Overrides are meant only for checks the
    operator has physically verified, and are capped at 2 per cycle.
11. **Operator latch after a HOLD.** The operator visual-check latch, once set by a usable frame, is
    not re-required after a later HOLD in the same cycle (the simulator gestures once per cycle, and
    scenarios such as `loose_article_cleared_by_operator` would otherwise never recover). The
    operator's **Confirm all clear** is always re-required.
12. **Empty-seat open restraint passes by default.** `empty_seat_restraint_policy: WARN` is
    non-blocking. Set it to HOLD if the park's procedure requires every restraint closed.
13. **Operator-station objects are allowed.** An object in the OPERATOR_STATION zone is treated as
    the operator's equipment ([REVIEW] in AGENT_HANDOFFS).
14. **Seat calibration is a placeholder.** The video camera's seat polygons have to be drawn for each
    real camera position.
15. **No real-world accuracy has been measured.** No labelled station footage exists in this project.
16. **Video annotation overlay is cluttered.** In the annotated video frame, zone names can overlap the
    model/latency HUD text at the top-left. This is cosmetic only; the dashboard panels carry the
    authoritative state.
17. **Transit detection is geometric.** An item carried out of a container is caught because the
    detector reports it in hand, or because its box leaves the container's zone, or because it moves
    more than the motion tolerance (max(12 px, 25 % of its larger side)) after being seen secured.
    A detector that keeps a container label on an item that moves less than that tolerance inside the
    container's own zone (for example from one pouch position to another in the same seat) is still
    trusted. Real detectors do not report containment at all today (`observed_location` is UNKNOWN in
    video mode), so this matters for future containment models; the fuzzer's `article_transit`
    hazard covers the simulator case (EVALUATION §6).
18. **The local API trusts any process on the machine.** The Host allow-list, Origin checks and rate
    limits (DECISIONS #31) only stop *web pages* (DNS rebinding, cross-site forms/fetches) and runaway
    clients. Any local program can call the API, can set any Host/Origin header, and shares the
    loopback address with the dashboard, so it can spend the dashboard's rate budget. Behind Docker's
    port mapping every host client appears as the bridge gateway and shares one budget. Exposing the
    port on a network, or adding names to `CTD_ALLOWED_HOSTS`, needs an authenticating proxy in front.
19. **A confident sensor error in the safe direction is undetectable.** If a camera confidently
    reads an open lap bar as LOCKED/CLOSED, nothing contradicts it unless another usable angle sees
    the hazard: with one camera, or with the other angles merely blocked, that reading verifies the
    seat. Fusion only catches safe-direction errors that another angle can see. The simulator's
    `view_disagreement` control injects only hazard-direction readings (OPEN, PARTIAL, UNKNOWN) so
    the demo cannot stage this as a working dispatch (DECISIONS #25).

## 6. Failure modes and the system's response

| Failure / threat | Detection | System response | Residual risk |
|---|---|---|---|
| **Frozen camera** (same frame re-sent) | Simulator: camera reports STALE. Video: no new frame for > 500 ms | `camera.<C>.freshness` FAULT, which withdraws confirmation. Dispatch is refused. Recovery needs 5 stable fresh frames and a new **Confirm all clear** | A camera that sends *new* frames of a frozen scene is not detected: a looped recording, or a stuck picture with a running clock drawn on it |
| **Camera failure / no signal** | Health FAILED, fps < `min_fps` | FAULT, same as above | |
| **Network loss between backend and dashboard** | WebSocket drops; the frontend marks the stream stale/lost | Banner "Showing last known state … NOT LIVE. Do not act on it." All operator actions are disabled until the stream recovers. The backend re-validates every action, runs a fresh tick before CONFIRM/DISPATCH, and refuses them if the last evaluation is stale (500 ms run clock, 1 s wall clock) | A browser on a stale tab is visibly marked, but only a human can heed the banner |
| **Seat occlusion** (jacket, another guest, a staff member) | Seat occlusion fraction > 0.35, or flagged occluded | Seat occupancy UNKNOWN, so restraint, belt and posture become UNKNOWN: HOLD. A confident open restraint or blocking posture stays HOLD and cannot be overridden | Only checks whose underlying reading is a safe value at reduced confidence can be overridden (2 per cycle). In the `occluded_seat` scenario only the occupancy check qualifies, so the seat keeps holding (see limitation 10) |
| **Low light / glare** | `lighting_score` < 0.45; confidences fall below 0.8 | `camera.<C>.quality` UNKNOWN, low-confidence checks UNKNOWN: HOLD. Dark frames are not usable temporal evidence, so nothing clears on them | Moderate lighting loss that keeps confidences above threshold depends on model calibration, which is unmeasured |
| **Global view blockage** (lens covered, sprayed) | Near-uniform block fraction > 0.4 | Camera quality UNKNOWN: HOLD | A textured blocker may not be detected (limitation 8) |
| **Adversarial or unusual objects** (look-alike items, a bag shaped to fool the detector, unfamiliar shapes) | Depends on the detector | Unknown classes map to UNKNOWN_HANDHELD at a confidence penalty. Low-confidence objects become pending warnings that refuse confirm and dispatch and escalate to HOLD after 3 recent usable frames. Malformed detector confidences give an immediate AMBIGUOUS HOLD | **Undetected objects produce no evidence at all.** The system cannot hold for what it does not see. This is the main reason it can only be additive to the human check |
| **Detector misses a rider** | n/a | Video: the seat reads EMPTY at 0.6, so UNKNOWN: HOLD. The domain never treats it as a verified empty seat | |
| **Ambiguous ownership of an object** | Two occupied seats score within the 0.8 ratio | AMBIGUOUS: every candidate seat holds | |
| **Object dropped on the platform / in the envelope** | Object in PLATFORM/RESTRICTED/EXIT with no seat association | `station.platform_objects` HOLD. Objects in a RESTRICTED zone are never ALLOWed | |
| **Person in the dispatch envelope** | Foot point inside a RESTRICTED zone, confidence ≥ 0.25 | `station.restricted_zone` HOLD. The operator is not exempt | A person fully hidden from the camera is not seen |
| **Config error** (bad YAML, unknown key, missing seat region or gate polygon, unsafe threshold) | Validation at startup | The backend refuses to start (ConfigError). No fallback to defaults | Valid but *wrong* geometry (polygons drawn in the wrong place) is not detectable by validation. It needs commissioning checks |
| **Missing / corrupt model weights** | Detector unavailable | `model.health` FAULT in video mode. Simulator unaffected | |
| **Hostile video upload: decompression bomb** (tiny file, huge resolution) | Header width/height checked right after opening; every decoded frame's shape checked too | Source refused above 4096 px per side or ~8.8 MP: camera FAILED, so SYSTEM_HEALTH FAULT and no frame is processed. Measured on an 8000×8000 clip: peak memory 2.2 GB before, ~107 MB after | A clip whose header gives no size is decoded once before the per-frame check refuses it (bounded by one frame). Long or high-frame-rate clips within the bounds still cost CPU; the container's `mem_limit` is the backstop |
| **Hostile or swapped model file** | Size + SHA-256 against the pinned table; ONNX external-data scan | Unverified files are refused unless `CTD_ALLOW_UNVERIFIED_MODELS=1`. **ONNX models with external data are refused even with that flag** (they would make onnxruntime open a file path chosen by the model). Unparseable files are refused | `CTD_ALLOW_UNVERIFIED_MODELS=1` still runs an arbitrary embedded-weights model you supplied: use it only for files you built. onnxruntime parser bugs are not mitigated beyond running in the hardened container |
| **Dependency / base-image substitution** | `pip --require-hashes` against `backend/requirements.lock`; Docker base images pinned by digest; model downloads capped at pinned size + small margin | Install or build fails instead of using a changed package, image or oversized download | Python 3.11 setups (or `CTD_NO_LOCK=1`) use the unpinned spec, with a warning. MediaPipe is installed outside the lock. The Docker hardening has not been run in this environment (no Docker engine available) |
| **Software exception in evaluation** | try/except in the runtime and evaluator | FAULT (`system.evaluator`) or UNKNOWN article checks. Audited once, with recovery also audited | A hang (as opposed to an exception) stops producing results. The dashboard stream goes stale and dispatch is refused for staleness, but no watchdog process exists |
| **Audit tampering** | Keyed hash chain, signed run manifest, external anchor log, tail anchor | `/verify` returns `ok: false`, `status: "failed"` with `problems[]` (edits, inserts, deletions, reordering, re-hashing without the key, summary/config/start-end/snapshot edits). `/api/audit/integrity` reports runs missing from the database without a tombstone. The UI chain badge shows CHAIN BROKEN, or CHAIN NOT VERIFIED when the key is missing or hashing was disabled | **Out of scope:** an insider who can also read the key file can forge events, manifests and anchor records. The key separation raises the bar, and the anchor log still detects deletion only if it is kept where that insider cannot rewrite it (append-only or remote storage; not done here). A crashed run has no manifest: it is reported `unverified_tail` (never ok), and only its events after the newest signed checkpoint (at most 100 events / 5 s) can be truncated undetectably. Someone who can rewrite **both** the database and the anchor log (still without the key) can cut the end of the anchor log and lower the database's recorded anchor head consistently: the newest runs then look crashed (`unverified_tail` / `no_manifest`), or vanish entirely if their rows and anchor lines are both removed. Only an anchor log on storage they cannot rewrite closes that. The chain does not prove the clock or the evidence source were honest. Full list: §7 "Audit integrity: residual limits" |

## 7. Privacy

- **No biometrics.** No facial recognition, no embeddings, no identity. Track ids (`p1`, `o3`) are
  per-run counters.
- **Face obscuring.** When `privacy.face_blur: true` (the default), video-mode annotated frames are
  face-obscured before any overlay is drawn: head regions of detected persons, or the full frame
  when no detector is available. People the detector misses are not blurred. The stored evidence
  JPEGs are these annotated frames. Method and limits: §5 item 9.
- **What is stored.** SQLite at `data/ctd.sqlite3` (override with `CTD_DB_PATH`) holds runs, audit
  events and evidence snapshots (StationSnapshot JSON, plus the annotated JPEG in video mode).
  Uploaded clips are stored under `data/uploads/` (`CTD_UPLOAD_DIR`).
- **Ride log: counts only.** The same file keeps one row per ride: when it was sent off, how many seats were taken, how many
  the app was not sure about, and how long it took. No name, track id or picture. These rows stay when an old run is deleted.
  `delete_pictures.py` deletes them too, so download the file first (**Download ride data** under the picture).
- **Retention.** The oldest runs beyond `audit.retention_runs` (default 50) are deleted when a new run
  starts, including their events and evidence snapshots (JPEGs are stored in the snapshots table). The active run is never deleted. Each deletion
  first appends a signed tombstone (run id, last hash, event count, holds) to the audit anchor log, so a pruned run
  is distinguishable from one deleted behind the system's back. Within a run, routine evidence snapshots beyond 500
  are thinned; snapshots cited by HOLD/FAULT or operator actions are kept, and every prune is recorded in the chain
  first. What is deleted is also overwritten in the file (SQLite `secure_delete`). Uploaded clips are **not** removed by
  retention. `python3 scripts/delete_pictures.py` deletes the whole database and the uploads; it refuses while a copy of the
  app has the database open. The signed list of runs in the anchor log stays, so `/api/audit/integrity` then reports those runs
  as missing.
- **Browser.** Every `/api/` answer is sent with `Cache-Control: no-store`, so the browser keeps no copy of a picture on disk.
- **Audit key.** `data/keys/audit.key` (or `CTD_AUDIT_KEY_PATH`) and the anchor log
  `data/keys/audit-anchors.jsonl` (`CTD_AUDIT_ANCHOR_PATH`) are git-ignored. Losing the key makes stored runs
  "unverifiable". Anyone holding it can forge audit records, so keep it with tighter permissions than the database.
  The key is created with `chmod 600`; on Windows the server also tries `icacls <key> /inheritance:r /grant:r
  <user>:F` (owner-only ACL). That is best effort: a failure is only logged, so check the ACL yourself
  (`icacls data\keys\audit.key`). Back the key up separately from the database.
- **Audit key lost or replaced.** The server refuses to create a new key while the database holds keyed runs or
  the anchor log holds records (`AUDIT_KEY_ERROR`, HTTP 503 when a run starts), because a fresh key would silently
  make every existing run unverifiable and would let whoever replaced the file sign new anchor records. Recovery:
  restore the original `audit.key` from a backup. Only if it is truly lost, start a new key era deliberately:
  set `CTD_AUDIT_ALLOW_NEW_KEY=1` for one start, then list the old key_id (shown in `/api/audit/integrity` and on
  every event) in `CTD_AUDIT_RETIRED_KEYS`; runs signed with it stay "unverifiable (key retired)" and are counted
  as `retired_key_runs` instead of failing `/api/audit/integrity`. Set `CTD_AUDIT_KEY_ID` to pin the expected
  key_id, so a replaced key file is refused at the next start. A key file shorter than 32 bytes is reported as
  corrupt, never overwritten. A running server keeps the key it loaded even if the file is deleted under it.
- **Audit integrity: residual limits** (round-2 review, DECISIONS #30). (1) Anyone who can read the key can forge
  everything, including anchor lines; the anchor log sits next to the key on the same disk. (2) A crashed run is
  `unverified_tail`: events after its newest signed checkpoint (up to 100 events / 5 s) can be removed without
  detection. (3) Write access to both the database and the anchor log (without the key) allows cutting the newest
  anchor lines and lowering `audit_meta.anchor_head` together: the newest runs then read as crashed or disappear.
  (4) Runs signed with a retired or lost key stay unverifiable forever. (5) Keyed runs recorded before genesis
  binding (all-zero genesis) now fail verification with an explicit "unbound all-zero genesis" problem; re-record
  them. Unchained (v1) anchor lines before the first chained line are accepted as they are. (6) Two server
  processes appending to one anchor file are not coordinated (one process per data dir). (7) The offline
  verifier checks snapshot hashes, not snapshot content, and cannot tell a stripped manifest from a crashed run
  (both exit 2).
- **Footage.** Use only footage of people who have consented to be filmed. Do not commit theme-park
  footage or footage of identifiable members of the public (see `sample_data/README.md` and
  `docs/DATA_LABELING_GUIDE.md` §1).
- A real deployment would need a privacy impact assessment, signage, and a retention policy agreed
  with the operator and local law.

## 8. What a real pilot would need

The following is context only, not a compliance claim. Applicable standards and regulations depend on
the jurisdiction and the ride, and must be determined by qualified safety engineers together with the
ride manufacturer.

1. **Hazard analysis and risk assessment** for the specific ride and station. For example, an
   ISO 12100-style risk assessment, with an explicit decision about whether the function is advisory
   (non-safety) or would ever claim a safety function. Any safety-function claim brings in a
   functional-safety lifecycle (IEC 61508 or a sector derivative, or ISO 13849 for machinery control),
   with requirements this prototype does not attempt to meet.
2. **Amusement-ride standards and jurisdiction rules.** For example, ASTM F24 committee standards
   (such as ASTM F2291 for design and F770 for operations and maintenance), EN 13814 where applicable,
   and the local authority having jurisdiction.
3. **Manufacturer involvement.** Restraint and gate states should come from the manufacturer's sensors
   and control system, not be inferred from video. Any integration must be specified and approved by
   the manufacturer. The vision layer would be an independent cross-check, not a source of truth.
4. **Shadow mode first.** Run read-only alongside existing operations for an extended period. Log the
   system's decisions next to the actual dispatch decisions, with no operator-facing prompts at first,
   and compare.
5. **Labelled data from the actual station.** Restraint crops and loose-article annotations per
   [DATA_LABELING_GUIDE.md](DATA_LABELING_GUIDE.md), split by day and camera, covering lighting,
   weather, crowding and rider diversity, with consent and privacy controls.
6. **Trained and validated models,** with the safety-relevant metrics reported first: restraint
   false-closed rate, missed holds, time-to-HOLD, and false-hold rate with its operational cost. See
   [EVALUATION.md](EVALUATION.md).
7. **Independent validation** by a party not involved in development, including adversarial and
   edge-case testing, plus commissioning checks of camera calibration and zone geometry.
8. **Human factors.** Operator training, alarm-fatigue assessment, override governance, and
   supervisory review of override and false-detection patterns.
9. **Engineering hardening.** A watchdog and heartbeat between the vision layer and any consumer;
   redundant cameras; time synchronisation; secured networking and authentication (the prototype has
   none); the audit anchor log on append-only or remote storage and the key in an HSM/KMS; operator authentication (operator ids are client-asserted today); and change control for config and policy versions. The demo container already runs read-only with memory/pid limits, no capabilities and `no-new-privileges`, and installs hash-locked dependencies on digest-pinned base images, but this is the minimum, not a production hardening review.
