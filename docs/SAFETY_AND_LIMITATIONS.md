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
| **Unknown is not safe** | Any blocking check that is UNKNOWN gives a HOLD decision, never CLEAR. Low confidence on a PASS claim (< `pass_min_conf` 0.8) becomes UNKNOWN | `backend/app/domain/checks.py`, `evaluator.py` (aggregation) | `tests/domain/test_domain_evaluator.py::test_decision_aggregation`, `::test_lighting_makes_station_hold` |
| **Faults hold immediately** | Raw HOLD/UNKNOWN/FAULT is reported on the frame it appears (≤ 100 ms at 10 Hz). Only PASS is delayed | `domain/stability.py` | `test_domain_evaluator.py::test_hold_is_immediate_within_one_frame_from_clear` |
| **Clearing needs stable evidence** | A recovered check needs `pass_stable_frames` (5) consecutive fresh PASS frames. Re-evaluating the same frame never advances a counter | `domain/stability.py` | `::test_recovery_needs_n_consecutive_pass`, `::test_same_frame_reevaluation_does_not_advance_stability` |
| **Loose articles clear only on fresh evidence** | RECHECK needs 8 distinct fresh frames showing the object gone, secured, or unassociated. An operator "secured"/"removed" report alone clears nothing. Contradicting evidence returns the track to HOLD | `loose_articles/engine.py` | `tests/loose_articles/test_la_engine.py::test_clearing_requires_n_distinct_fresh_frames`, `::test_recheck_contradicted_by_fresh_evidence_returns_to_hold`, `::test_guest_secured_but_item_vanished_does_not_clear` |
| **Ambiguity holds every candidate** | Ambiguous seat association holds all candidate seats. Occluded or low-confidence secured state is AMBIGUOUS, so HOLD. A class missing from the config holds | `loose_articles/association.py`, `policy.py` | `::test_ambiguous_association_holds_both_candidate_seats`, `::test_occluded_object_is_ambiguous_hold`, `::test_class_missing_from_config_holds` |
| **Stale data is a FAULT** | Frame age > `stale_frame_timeout_ms` (500), camera STALE/FAILED, fps < 5, a camera id mismatch or a future timestamp all give FAULT. When no new frame arrives, the last observation is re-evaluated with the current time | `domain/checks.py`, `runtime/run_manager.py` | `test_domain_evaluator.py::test_dead_source_reevaluated_later_becomes_fault`, `tests/api/test_api_run_manager.py::test_stale_source_reevaluates_last_observation_with_later_now`, `tests/api/test_api_integration.py::test_real_camera_stale_faults_via_run_clock` |
| **Missing model is a FAULT** | No weights or a broken detector gives `model.health` FAULT. Video seats report confidence 0.0, never a confident EMPTY | `vision/detectors.py`, `domain/checks.py` | `tests/vision/test_vision_detectors.py::test_unavailable_detector_is_honest`, `tests/vision/test_vision_pipeline.py::test_unavailable_detector_reports_model_unavailable` |
| **A detector miss cannot certify an empty seat** | In video mode "no person detected" is reported as EMPTY at 0.6, below `occupancy_min_conf` 0.7, so it becomes UNKNOWN and holds | `vision/pipeline.py` (`PipelineSettings.empty_conf`) | (DECISIONS #16) |
| **Software errors fail toward HOLD/FAULT** | Evaluator exception: FAULT with a synthetic `system.evaluator` check. Loose-article engine exception or missing check: UNKNOWN. Engine import failure: every article check UNKNOWN | `runtime/failsafe.py`, `domain/evaluator.py` | `tests/api/test_api_run_manager.py::test_evaluator_crash_forces_fault_not_stale_clear`, `test_domain_evaluator.py::test_engine_exception_fails_safe`, `::test_failsafe_engine_never_passes` |
| **Confirmation is revocable** | Any decision other than CLEAR withdraws the operator confirmation (audited). After HOLD/FAULT the operator must confirm again | `domain/state_machine.py` | `test_domain_state_machine.py::test_confirmation_revoked_on_any_non_clear`, `::test_fault_and_recovery_path` |
| **Dispatch is gated** | Only READY + CLEAR + confirmed + no pending loose-article warning + last evaluation fresher than 500 ms | `domain/state_machine.py::dispatch_refusal` | `::test_dispatch_rejected_unless_ready`, `::test_dispatch_rejected_with_pending_article_warning`, `::test_dispatch_with_stale_result_rejected` |
| **Never READY with a failing check** | Property test over random sequences | `domain/` | `tests/domain/test_domain_property.py::test_never_ready_with_failing_blocking_check` |
| **Narrow override** | Only for a check that is currently UNKNOWN (raw and displayed), never for HOLD/FAULT or camera/model checks. Needs a reason of ≥ 8 characters. Shown as OVERRIDDEN with source OPERATOR_CONFIRMED. Dropped when the raw status turns HOLD/FAULT and at the next cycle | `domain/evaluator.py` | `test_domain_evaluator.py::test_override_rejected_for_hold_fault_short_reason_and_unknown_target`, `::test_override_cleared_when_raw_becomes_hold`, `::test_override_cleared_on_reset_cycle` |
| **The UI makes no safety decisions** | The frontend renders backend state. Actions are disabled while the stream is not live or in replay ("Stream not live — actions disabled until the feed recovers"). The backend re-validates every action anyway | `frontend/src/lib/store.ts::actionsBlockedReason` | |
| **Config errors fail loudly** | Invalid YAML, unknown keys, missing seat regions or gate polygons, `immediate_hold_conf < detect_min_conf`, or `pass_min_conf < 0.5` refuse to start. No silent defaults | `backend/app/config/loader.py` | |
| **Tamper-evident audit** | Every event is SHA-256 chained (`hash = sha256(prev_hash + canonical_json(event))`). `/verify` reports the first bad sequence number. Every action, including rejected ones, is logged | `backend/app/audit/` | `tests/api/test_api_audit.py::test_tamper_detected_at_edited_seq`, `tests/api/test_api_endpoints.py::test_verify_detects_tampering_via_api` |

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
heuristics and camera health are inferred. Restraint is a placeholder (UNKNOWN). Belt, gates, train
alignment and the operator gesture are not observed. See the table in the README and
[CV_PIPELINE.md §3](CV_PIPELINE.md).

## 5. Known limitations

1. **No trained restraint model.** `PlaceholderRestraintClassifier` always returns UNKNOWN at 0.0, so
   video mode always holds on occupied seats. A reference loader exists for a model you train yourself
   (`models/restraint_classifier.onnx`, IO contract in `backend/app/vision/restraint.py`). No such model
   has been trained or validated.
2. **Video mode cannot verify gates, belts, train alignment or the operator gesture.** These are
   UNKNOWN or holding by design, so video mode cannot reach a dispatchable CLEAR.
3. **COCO classes.** The detector was trained on COCO photographs, not ride vehicles or overhead
   station views. COCO has no hat, keys, sunglasses, camera or clothing class. Small objects (phones,
   keys) at platform-camera distances are often missed. The simulator covers the missing classes.
4. **Simple tracker.** Tracking is a greedy IoU tracker (no appearance model). Fast motion and long
   occlusions create new ids, and ids never encode identity.
5. **Single camera.** One camera per run. There is no multi-view fusion, so anything occluded from
   that viewpoint is UNKNOWN. The demo video camera covers only 4 of 12 seats.
6. **Synthetic simulator confidences.** Simulator numbers say nothing about how a real model would
   score the same scene. Evaluation on the simulator measures decision logic only.
7. **Heuristic posture.** Posture rules have hand-picked thresholds and no evaluation data. The bbox
   fallback is capped at 0.6 confidence, so it can never verify a posture alone.
8. **Occlusion metric.** Occlusion is estimated from near-uniform image blocks. A plain surface can
   read as "occluded", and a textured blocker can go undetected.
9. **Face obscuring is a heuristic.** It pixelates and blurs pose head keypoints (when available) plus
   the top 32 % of every detected person box. The OpenCV Haar path is used only if the installed
   OpenCV ships it (opencv-python-headless 5.x does not). Faces outside detected person boxes are not
   obscured.
10. **Override persistence under continued occlusion.** An override lasts for the cycle unless the
    check's raw status becomes HOLD or FAULT. If the seat stays occluded, a change hidden behind the
    occluder still reads UNKNOWN, so the override stays displayed. Overrides are meant only for seats
    the operator has physically verified.
11. **False-detection suppression persists across cycles within a run.** A track marked
    FALSE_DETECTION_CONFIRMED is suppressed by its source id (`track_hint`), and the loose-article
    engine is not reset at cycle boundaries (`evaluator.reset_cycle()` clears only the visual-check
    latch and overrides). The simulator reuses object ids on every cycle, so if a scripted or
    re-injected object was marked false in an earlier cycle, its reappearance is suppressed. Verified
    with `phone_in_hand`: a false detection marked in cycle 1 leaves the phone reported CLEARED in
    cycle 2 while the simulated phone is in the rider's hand. <!-- VERIFY: open issue reported to loose-article/domain owners; update or remove once fixed -->
12. **Empty-seat open restraint passes by default.** `empty_seat_restraint_policy: WARN` is
    non-blocking. Set it to HOLD if the park's procedure requires every restraint closed.
13. **Operator-station objects are allowed.** An object in the OPERATOR_STATION zone is treated as
    the operator's equipment ([REVIEW] in AGENT_HANDOFFS).
14. **Seat calibration is a placeholder.** The video camera's seat polygons have to be drawn for each
    real camera position.
15. **No real-world accuracy has been measured.** No labelled station footage exists in this project.

## 6. Failure modes and the system's response

| Failure / threat | Detection | System response | Residual risk |
|---|---|---|---|
| **Frozen camera** (same frame re-sent) | Simulator: camera reports STALE. Video: no new frame for > 500 ms | `camera.<C>.freshness` FAULT, which withdraws confirmation. Dispatch is refused. Recovery needs 5 stable fresh frames and a new **Confirm all clear** | A camera that sends *new* frames of a frozen scene (for example a looped recording) is not detected |
| **Camera failure / no signal** | Health FAILED, fps < `min_fps` | FAULT, same as above | |
| **Network loss between backend and dashboard** | WebSocket drops; the frontend marks the stream stale/lost | Banner "Showing last known state … NOT LIVE. Do not act on it." All operator actions are disabled until the stream recovers. The backend re-validates every action, and DISPATCH is refused if the last evaluation is older than 500 ms | A browser on a stale tab is visibly marked, but only a human can heed the banner |
| **Seat occlusion** (jacket, another guest, a staff member) | Seat occlusion fraction > 0.35, or flagged occluded | Seat occupancy UNKNOWN, so restraint, belt and posture become UNKNOWN: HOLD. A confident open restraint or blocking posture stays HOLD and cannot be overridden | The operator can override each UNKNOWN check with a reason (see limitation 10) |
| **Low light / glare** | `lighting_score` < 0.45; confidences fall below 0.8 | `camera.<C>.quality` UNKNOWN, low-confidence checks UNKNOWN: HOLD | Moderate lighting loss that keeps confidences above threshold depends on model calibration, which is unmeasured |
| **Global view blockage** (lens covered, sprayed) | Near-uniform block fraction > 0.4 | Camera quality UNKNOWN: HOLD | A textured blocker may not be detected (limitation 8) |
| **Adversarial or unusual objects** (look-alike items, a bag shaped to fool the detector, unfamiliar shapes) | Depends on the detector | Unknown classes map to UNKNOWN_HANDHELD at a confidence penalty. Low-confidence objects become pending warnings that refuse dispatch and escalate to HOLD after 3 frames | **Undetected objects produce no evidence at all.** The system cannot hold for what it does not see. This is the main reason it can only be additive to the human check |
| **Detector misses a rider** | n/a | Video: the seat reads EMPTY at 0.6, so UNKNOWN: HOLD. The domain never treats it as a verified empty seat | |
| **Ambiguous ownership of an object** | Two occupied seats score within the 0.8 ratio | AMBIGUOUS: every candidate seat holds | |
| **Object dropped on the platform / in the envelope** | Object in PLATFORM/RESTRICTED/EXIT with no seat association | `station.platform_objects` HOLD. Objects in a RESTRICTED zone are never ALLOWed | |
| **Person in the dispatch envelope** | Foot point inside a RESTRICTED zone, confidence ≥ 0.25 | `station.restricted_zone` HOLD. The operator is not exempt | A person fully hidden from the camera is not seen |
| **Config error** (bad YAML, unknown key, missing seat region or gate polygon, unsafe threshold) | Validation at startup | The backend refuses to start (ConfigError). No fallback to defaults | Valid but *wrong* geometry (polygons drawn in the wrong place) is not detectable by validation. It needs commissioning checks |
| **Missing / corrupt model weights** | Detector unavailable | `model.health` FAULT in video mode. Simulator unaffected | |
| **Software exception in evaluation** | try/except in the runtime and evaluator | FAULT (`system.evaluator`) or UNKNOWN article checks. Audited once, with recovery also audited | A hang (as opposed to an exception) stops producing results. The dashboard stream goes stale and dispatch is refused for staleness, but no watchdog process exists |
| **Audit tampering** | Hash-chain verification | `/verify` returns `ok: false` with `first_bad_seq`. The UI chain badge shows CHAIN BROKEN | Someone with write access could rewrite the *whole* chain. External anchoring of hashes would be needed |

## 7. Privacy

- **No biometrics.** No facial recognition, no embeddings, no identity. Track ids (`p1`, `o3`) are
  per-run counters.
- **Face obscuring.** When `privacy.face_blur: true` (the default), video-mode annotated frames are
  face-obscured before any overlay is drawn. The stored evidence JPEGs are these annotated frames.
  Method and limits: §5 item 9.
- **What is stored.** SQLite at `data/ctd.sqlite3` (override with `CTD_DB_PATH`) holds runs, audit
  events and evidence snapshots (StationSnapshot JSON, plus the annotated JPEG in video mode).
  Uploaded clips are stored under `data/uploads/` (`CTD_UPLOAD_DIR`).
- **Retention.** The oldest runs beyond `audit.retention_runs` (default 50) are deleted when a new run
  starts, including their events and evidence snapshots (JPEGs are stored in the snapshots table). The active run is never deleted. Uploaded clips are
  **not** removed by retention; delete them manually.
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
   none); external anchoring of audit hashes; and change control for config and policy versions.
