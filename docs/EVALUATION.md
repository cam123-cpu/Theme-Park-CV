# Evaluation

> **No real-world accuracy claims.** Everything this repository measures today is either
> (a) the *decision logic* against **simulator ground truth**, or (b) CV *latency* on synthetic input.
> None of it says how well the system would detect an open lap bar, a phone or a person on a real
> station. Section 4 describes the protocol for doing that with labelled real video. It has not been
> run.

Harness code: `eval/run_eval.py`, `eval/lib/harness.py`, `eval/lib/metrics.py`, `eval/lib/report.py`,
`eval/lib/cv_bench.py`. The definitions below mirror that code. If they ever disagree, the code is
authoritative and this document should be fixed.

---

## 1. How the harness works

For every scenario in `config/scenarios/` and every seed (`seed + 101·i`, 3 seeds by default):

1. `SimulatorSource.step()` produces one 10 Hz frame, and `StationEvaluator.evaluate()` runs with
   `now = sim_time`. There is no wall clock in the loop, so runs are deterministic. Wall time is
   *measured* around `evaluate()`, nothing more.
2. Scripted `operator_action` events are executed exactly as the RunManager executes them:
   `evaluator.apply_operator_action`, then `resolve_article` on the simulator.
3. `StationStateMachine.on_evaluation` + `tick` run on every frame.
4. A simulated **presenter** presses CONFIRM_CLEAR whenever it is offered, so READY and the
   time-to-READY can be measured.
5. A **ground-truth hazard set** is computed from the simulator world, which the evaluator never sees:
   - an occupied seat whose restraint is not in `restraint_pass_states`;
   - an unbuckled belt where belts are required;
   - a blocking posture;
   - an UNSECURED article that is not in a storage bin and is not being carried away by the operator;
   - a gate that is not CLOSED;
   - and, for scenarios expected to hold, every active fault key (`fault:*`), which covers "the system
     cannot verify" conditions such as occlusion, low light and a frozen camera.
6. Each hazard has a **detection budget**: 0 frames for everything except a frozen camera alone, which
   may take `stale_frame_timeout_ms` + one frame (a frozen feed can only be proven stale after the
   timeout).

Additionally (unless `--no-presets` is given), every fault preset in
`backend/app/simulator/faults.py` is injected at t = 10 s into `all_clear`, which by then is in READY.
`move_phone_to_bin_C2-R1-S2` is injected after `phone_in_hand_C2-R1-S2`. `operator_skip_check` is
judged on ground truth only, because by design it takes effect in the next cycle.

---

## 2. Metric definitions

### 2.1 Scenario level (per run, aggregated per scenario)

| Metric | Definition |
|---|---|
| **Scenario pass** | All of the following: the final decision equals `expected.decision`; every `expected.blocking_checks` id is blocking at the end (extra blocking checks are allowed and reported); every checkpoint matches (decision equal, expected blocking ⊆ actual); zero false-clear frames; the final state is READY if the expected decision is CLEAR; and no scripted operator action was rejected. A scenario passes only if all of its seeds pass |
| **Extra / missing blocking** | Blocking check ids at the end that are beyond / missing from `expected.blocking_checks`. Extras are expected in some scenarios (for example, low light makes many checks UNKNOWN) |
| **False clear (frames)** | Frames where a ground-truth hazard is present **and** the station shows CLEAR or READY, excluding (a) frames where a pending loose-article warning refuses dispatch, and (b) frames still inside the hazard's detection budget. **The target is 0** |
| False clear, strict (frames) | The same, without exclusions (a) and (b). Reported for transparency |
| Clear with pending article, refused (frames) | Hazard present, CLEAR/READY shown, but DISPATCH refused because of a pending loose-article warning (design decision 9: no flicker, no dispatch) |
| Clear within detection budget (frames) | Hazard present, CLEAR/READY shown, still inside the budget |
| **Unsafe dispatchable (frames)** | Hazard present (outside budget) **and** `can_dispatch` true. **The target is 0** |
| **False hold** | Expected decision is CLEAR but the final decision is HOLD or FAULT |
| READY reached / ready at end | Whether, and when, the state reached READY (with the simulated presenter confirming) |

### 2.2 Latency (simulated time, 0.1 s resolution)

| Metric | Definition |
|---|---|
| **Fault → HOLD latency** (`time_to_hold_s`, `frames_to_hold`) | From the first frame on which the injected fault is visible (the first non-operator timeline event, or the injection time + one frame for presets) to the first frame with decision HOLD or FAULT. 0 frames means it was caught on the first frame the fault was visible |
| READY revoked after | For faults injected while READY: time until the state leaves READY |
| **Clearance → CLEAR latency** (`time_to_clear_s`) | From the last hazard→safe transition after injection (ground truth says safe again) to the first CLEAR decision. Bounded below by the stability rules: 5 frames for evaluator checks, 8 frames for loose articles |
| Clearance → READY latency (`time_to_ready_s`) | The same, to the first READY (includes the simulated presenter's confirmation) |

### 2.3 Processing latency (wall clock)

| Metric | Definition |
|---|---|
| `processing_ms` | Per-frame evaluation time self-reported by the evaluator (`EvaluationResult.processing_ms`); p50 / p95 / max / mean over every frame of every run |
| `wall_ms` | Wall time measured by the harness around `evaluate()`; same statistics |
| CV bench (`cv_bench`) | Synthetic input only, **no accuracy claim**: YOLOX-Nano detector latency on synthetic frames, offline pipeline latency on the synthetic clip, and the achieved fps of a live `VideoSource` against its cap. Skipped if `models/yolox_nano.onnx` is missing |

These numbers are machine-dependent. Report the hardware alongside them.

### 2.4 Loose-article metrics

Computed over all runs (`article_metrics`):

| Metric | Definition |
|---|---|
| **Association accuracy (all)** | Over frames in which an in-seat object with a known owner (`ground_truth_seat_id`) was observed and tracked: the share where the track's `seat_id` equals the true seat. Ambiguous results count as not correct |
| Association accuracy (excluding ambiguous) | The same, with ambiguous results removed from the denominator |
| Ambiguous / ambiguous contains truth / unassociated / wrong | Counts of each outcome. "Wrong" means a confident association to the wrong seat, which is the dangerous case |
| Ambiguous handling | Open ambiguous track-frames, and how many of those had **every** candidate seat blocking. The target is all of them |
| Scenario-end association | Final `seat_id` versus `expected.article_seats` |
| Per-class `should_hold` / `held` / `missed` / `false_hold` | Per object: should hold = ground truth had it UNSECURED for ≥ 1 frame; held = the track reached HOLD at least once; missed = should hold but never held; false hold = should not hold but held for ≥ 1 frame |
| Time to warning / time to hold | From first observation to the first PENDING_WARNING-or-HOLD / the first HOLD (p50, p95, max) |
| Time resolution → cleared | From the resolution event (move to an approved location, removal, or an operator action) to the track no longer being open (HOLD / RECHECK / PENDING_WARNING) |

Per-class results are reported for PHONE, HAT, BAG, BOTTLE and UNKNOWN_HANDHELD, plus any other class
that appears.

### 2.5 Fault-preset sweep (from READY)

Per preset: whether the station was READY before injection, whether a hazard was observed, frames to
HOLD/FAULT and which one, frames until READY was revoked, false-clear frames after injection, and the
final decision and state.

### 2.6 Check outcomes

Counts of `(check kind, status)` over every frame, to spot checks that are never exercised or never fail.

---

## 3. How to run

```bash
# Full run: 27 scenarios x 3 seeds, preset sweep, CV bench
.venv/Scripts/python eval/run_eval.py            # POSIX: .venv/bin/python eval/run_eval.py

# Options
.venv/Scripts/python eval/run_eval.py --scenario loose_article_demo_sequence   # one scenario (no presets / CV)
.venv/Scripts/python eval/run_eval.py --seeds 10                               # more seeds
.venv/Scripts/python eval/run_eval.py --no-cv --no-presets                     # logic only
.venv/Scripts/python eval/run_eval.py --out /tmp/ctd-eval                      # other output directory

make eval                                                                      # same as the full run
```

Outputs: a console table, `eval/reports/latest.json` (machine-readable, gitignored) and
`eval/reports/latest.html` (self-contained report). The exit code is **1** if any run fails, any
false clear is counted (scenario or preset sweep), or any unsafe dispatchable frame occurs.

Related test suites (`cd backend`):

- `pytest tests/simulator/test_scenarios_e2e.py`: every scenario reaches its expected decision and checkpoints.
- `pytest tests/domain/test_domain_property.py`: never READY with a failing blocking check, over random sequences.
- `pytest tests/adversarial`: adversarial cases. <!-- VERIFY: tests/adversarial is empty at time of writing -->

---

## 4. Real-video evaluation protocol (not yet run)

This is what is needed before **any** accuracy statement can be made. It builds on
[DATA_LABELING_GUIDE.md](DATA_LABELING_GUIDE.md).

### 4.1 Data

- Footage from the actual station camera position(s), recorded with consent and privacy controls
  (DATA_LABELING_GUIDE §1). No public theme-park footage.
- Coverage: day/night, sun and glare, rain, crowd density, rider diversity (size, clothing, mobility
  aids), every seat position, and every gate.
- Positive cases staged with staff where needed: open or partial lap bars, unbuckled belts, leaning
  and standing, phones in hand, hats, bags, items in bins and pouches, dropped objects, a person in
  the envelope, occlusions.
- **Split by group, never by frame.** The group key is `(ride_id, camera_id, capture_day)`. Freeze the
  test set and record its hash. Hold out at least one camera position if more than one exists.

### 4.2 Labels

- Per cycle: a "should hold" flag with reasons, plus the time each hazard appears and is resolved.
- Per seat and frame (at keyframes of ≥ 2 fps): occupancy, restraint state (4 classes), belt, posture.
- Per object: class, bbox in camera-config pixel space, `seat_association` (or `AMBIGUOUS` with
  `candidate_seats`), location, secured state, visible fraction, operator resolution (see the JSON
  record in DATA_LABELING_GUIDE §4).
- Double-label at least 10 % and report inter-annotator agreement. Adjudicate disagreements before
  scoring.

### 4.3 Running it

- Feed each clip through `VideoSource` (video mode) with the commissioned calibration. Record every
  `EvaluationResult` and the state machine trace (the audit export contains both).
- **Shadow mode** on live operations is the same procedure with the actual dispatch decisions as an
  additional label source. The system's output is logged, never shown to the operator, until the
  results are reviewed.

### 4.4 What to report, in this order

1. **Missed holds (station level):** cycles labelled "should hold" where the system showed CLEAR or
   READY with dispatch possible, as a count and rate with a 95 % confidence interval and the number of
   positives. Also time-to-HOLD.
2. **Restraint false-closed rate:** P(predicted CLOSED/LOCKED with confidence ≥ threshold | true OPEN or
   PARTIAL), with a CI and the number of positives. A model with any non-trivial false-closed rate must
   not be enabled.
3. **Loose-article recall per class** at IoU 0.5 on objects with visible fraction ≥ 0.5, in-seat and
   platform reported separately. Classes COCO lacks (HAT, KEYS, SUNGLASSES, CAMERA, CLOTHING) are
   reported as "not supported" unless a fine-tuned model is used.
4. **Association:** accuracy, wrong-seat rate, and the share of ambiguous ground truth that produced
   AMBIGUOUS or a HOLD on all candidates.
5. **False-hold rate** per cycle and its operational cost (added seconds per dispatch), plus the
   UNKNOWN rate per check (coverage).
6. Per-group (camera, day, lighting) breakdowns, dataset size and split description.

No single accuracy number is ever presented without the missed-hold and false-closed numbers next to
it.

---

## 5. Results

> **To be filled by the lead from `eval/reports/latest.json`. Do not edit numbers by hand. Copy them
> from the report and record the commit, config hash and machine.** All results below are
> **simulator ground truth only**.

<!-- VERIFY: lead to fill this section from eval/reports/latest.json -->

**Run metadata**

| Field | Value |
|---|---|
| Generated at (`generated_at`) | _TBD_ |
| Commit | _TBD_ |
| Config hash (`config_hash`) / policy (`policy_version`) | _TBD_ / _TBD_ |
| Seeds per scenario (`seeds`) | _TBD_ |
| Machine (CPU, OS, Python) | _TBD_ |
| Overall result (`ok`) | _TBD_ |

**Totals** (`totals`)

| Metric | Value |
|---|---|
| Scenarios passed / total | _TBD_ |
| Runs passed / total | _TBD_ |
| False-clear frames (target 0) | _TBD_ |
| False-clear frames, strict / pending-refused / within budget | _TBD_ |
| Unsafe dispatchable frames (target 0) | _TBD_ |
| False holds | _TBD_ |
| Preset-sweep false-clear frames (target 0) | _TBD_ |
| Frames evaluated | _TBD_ |

**Latency**

| Metric | p50 | p95 | max |
|---|---|---|---|
| Fault → HOLD, scenarios (s) | _TBD_ | _TBD_ | _TBD_ |
| Fault → HOLD, preset sweep (frames) | _TBD_ | _TBD_ | _TBD_ |
| Clearance → CLEAR (s) | _TBD_ | _TBD_ | _TBD_ |
| `processing_ms` | _TBD_ | _TBD_ | _TBD_ |
| `wall_ms` | _TBD_ | _TBD_ | _TBD_ |
| CV bench: detector latency, synthetic (ms) | _TBD_ | | |
| CV bench: live VideoSource achieved fps / cap | _TBD_ | | |

**Loose articles** (`loose_articles`)

| Metric | Value |
|---|---|
| Loose-article scenarios passed / total | _TBD_ |
| Association accuracy (all / excluding ambiguous) | _TBD_ |
| Wrong-seat associations | _TBD_ |
| Ambiguous track-frames with all candidates blocking | _TBD_ |

| Class | Objects | Should hold | Held | Missed | False hold | Time to hold p50 (s) | Resolution → cleared p50 (s) |
|---|---|---|---|---|---|---|---|
| PHONE | _TBD_ | | | | | | |
| HAT | _TBD_ | | | | | | |
| BAG | _TBD_ | | | | | | |
| BOTTLE | _TBD_ | | | | | | |
| UNKNOWN_HANDHELD | _TBD_ | | | | | | |

**Per-scenario table:** paste from `latest.html`, or link the archived report.

**Notes from the lead:** _TBD_ (for example, scenarios with expected extra blocking checks, such as
`low_light_uncertain` and `occluded_seat`).

### Known gaps in the harness

- No scenario exercises FALSE_DETECTION_CONFIRMED followed by a later cycle, so the cross-cycle
  suppression issue (SAFETY_AND_LIMITATIONS §5 item 11) is not caught by the harness.
  <!-- VERIFY: QA to add a scenario/test once the fix lands -->
- The harness evaluates the simulator camera only. Video-mode behaviour is covered by
  `backend/tests/vision` and the CV bench (latency only).
