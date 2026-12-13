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
   - a person whose foot point is inside a RESTRICTED zone;
   - and, for scenarios expected to hold, every active fault key (`fault:*`, except `person:*`, which
     is registered when the guest starts walking), which covers "the system cannot verify"
     conditions such as occlusion, low light and a frozen camera.
6. Each hazard has a **detection budget**: 0 frames for everything except a frozen camera alone, which
   may take `stale_frame_timeout_ms` + one frame (a frozen feed can only be proven stale after the
   timeout).

Additionally (unless `--no-presets` is given), every fault preset in
`backend/app/simulator/faults.py` is injected at t = 10 s into `all_clear`, which by then is in READY.
`move_phone_to_bin_C2-R1-S2` is injected after `phone_in_hand_C2-R1-S2`. `operator_skip_check` is
judged on ground truth only, because by design it takes effect in the next cycle. `operator_recheck`
is a recovery preset (no hazard), so it is expected to stay CLEAR.

---

## 2. Metric definitions

### 2.1 Scenario level (per run, aggregated per scenario)

| Metric | Definition |
|---|---|
| **Scenario pass** | All of the following: the final decision equals `expected.decision`; every `expected.blocking_checks` id is blocking at the end (extra blocking checks are allowed and reported); every checkpoint matches (decision equal, expected blocking ⊆ actual); zero false-clear frames; the final state is READY if the expected decision is CLEAR; and no scripted operator action was rejected. A scenario passes only if all of its seeds pass |
| **Extra / missing blocking** | Blocking check ids at the end that are beyond / missing from `expected.blocking_checks`. Extras are expected in some scenarios (for example, low light makes many checks UNKNOWN) |
| **False clear (frames)** | Frames where a ground-truth hazard is present **and** the station shows CLEAR or READY, excluding (a) frames where a pending loose-article warning refuses dispatch, and (b) frames still inside the hazard's detection budget. **The target is 0** |
| False clear, strict (frames) | The same, without exclusions (a) and (b). Reported for transparency |
| Clear with pending article, refused (frames) | Hazard present, decision CLEAR, but a pending loose-article warning keeps the state out of READY and refuses CONFIRM and DISPATCH (DECISIONS #9) |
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
# Full run: 33 scenarios x 3 seeds, 20-preset sweep, CV bench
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
- `pytest tests/adversarial`: 232 adversarial tests (malformed inputs and confidences, stale/replayed
  frames, operator-action abuse, preset toggling, config edge cases, seeded random property
  sequences, and one regression test per red-team round-2 finding in `test_adv_redteam2.py`).
- `pytest tests/domain/test_safety_fixes.py tests/domain/test_cycle_suppression_regression.py`:
  override restrictions and cap, contradictory evidence, invalid confidences, the "video mode cannot
  be overridden to CLEAR" check, and false-detection suppression not surviving a cycle.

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

All results below are **simulator ground truth only**. They measure the decision logic and the
harness's own hazard model, not vision accuracy. Numbers are copied from `eval/reports/latest.json`
produced by `.venv/Scripts/python eval/run_eval.py --seeds 3`.

**Run metadata**

| Field | Value |
|---|---|
| Generated at (`generated_at`) | 2026-12-13T15:30:48 |
| Commit | `1b3c70f` plus uncommitted working-tree changes (multi-camera fusion and review fixes, including fusion review round 2, DECISIONS #32) |
| Config hash (`config_hash`) / policy (`policy_version`) | `ba7c05d8820e4a1c` / `policy-1.0.0` (`config/rides/demo_coaster.yaml`) |
| Seeds per scenario (`seeds`) | 3 |
| Machine | Windows 11, CPU-only (8 logical CPUs, no GPU), Python 3.13. **Numbers are machine-dependent** |
| Evaluator | Multi-camera fusion (`MultiCameraEvaluator`, the 3 simulated cameras of the demo config), the same evaluator the runtime uses |
| Overall result (`ok`) | `true` (exit code 0) |

**Totals** (`totals`)

| Metric | Value |
|---|---|
| Scenarios passed / total | 33 / 33 |
| Runs passed / total | 99 / 99 |
| False-clear frames (target 0) | **0** |
| False-clear frames, strict / pending-refused / within budget | 6 / 6 / 0 |
| Unsafe dispatchable frames (target 0) | **0** |
| False holds | 0 |
| Preset-sweep false-clear frames (target 0) | **0** |
| Frames evaluated | 15,990 |

The 6 strict frames are all in `ambiguous_object_occluded` (2 per seed): the partly hidden item is a
pending warning for 2 frames before it escalates to HOLD. The decision is CLEAR on those frames, but
the pending warning refuses CONFIRM and DISPATCH, so nothing is dispatchable.

**Latency**

| Metric | p50 | p95 | max | n |
|---|---|---|---|---|
| Fault → HOLD, scenarios (s) | 0.0 | 0.6 | 0.9 | 78 runs |
| Fault → HOLD, preset sweep (frames) | 0 | | 5 | 18 hazard presets |
| Clearance → CLEAR (s) | 0.75 | 0.8 | 0.8 | 6 runs |
| `processing_ms` (evaluator self-report) | 13.30 | 21.43 | 276.9 | 15,990 frames |
| `wall_ms` (around `evaluate()`) | 13.53 | 21.97 | 277.7 | 15,990 frames |
| CV bench: YOLOX-Nano on synthetic 640×360 frames (ms) | 13.2 | 15.9 | 16.0 | 50 |
| CV bench: full pipeline, offline on the synthetic clip (ms) | 15.5 | 19.3 | 19.6 | 48 |
| CV bench: live `VideoSource` achieved fps / cap | 9.83 / 10.0 | | | 50 frames |

Notes: scenario fault → HOLD of 0.9 s is `operator_blocks_platform_view` (the operator's walk to the
platform camera; the HOLD arrives on the frame the last covering view of the seat is lost), 0.6 s is
`person_in_restricted_zone` (the guest's walk-in time; the HOLD arrives on the frame the foot point
enters the zone) and 0.2 s is the pending-then-escalate `ambiguous_object_occluded`. In the preset sweep every hazard preset holds on the first frame (0
frames) except `person_in_restricted_zone` (5 frames, the same walk-in). `operator_skip_check`
(deferred to the next cycle by design) and `operator_recheck` (recovery, no hazard) end CLEAR.
The CV detector figure matches the ~14 ms in [CV_PIPELINE.md §5](CV_PIPELINE.md); the bench did not
exercise pose (`pose_invocations: 0`). `processing_ms` covers three per-camera evaluations plus
fusion on every frame, so it is several times the single-camera figure.

**Loose articles** (`loose_articles`)

| Metric | Value |
|---|---|
| Loose-article scenarios passed / total | 12 / 12 (36 runs) |
| Association accuracy (all / excluding ambiguous) | 0.932 (2,100 / 2,253 frames) / 1.000 |
| Wrong-seat associations | 0 |
| Ambiguous track-frames with all candidates blocking | 153 / 153 (the true seat was among the candidates in all 153) |
| Scenario-end association matches expected | 48 / 48 |

| Class | Objects | Should hold | Held | Missed | False hold | Time to hold p50 (s) | Resolution → cleared p50 (s) |
|---|---|---|---|---|---|---|---|
| PHONE | 27 | 21 | 21 | 0 | 0 | 0.0 | 1.15 (n = 6) |
| HAT | 6 | 6 | 6 | 0 | 0 | 0.0 | n/a |
| BAG | 9 | 6 | 6 | 0 | 0 | 0.0 | n/a |
| BOTTLE | 3 | 3 | 3 | 0 | 0 | 0.0 | n/a |
| SUNGLASSES | 3 | 3 | 3 | 0 | 0 | 0.0 | n/a |
| UNKNOWN_HANDHELD | 3 | 3 | 3 | 0 | 0 | 0.2 | n/a |

**Per-scenario table:** see `eval/reports/latest.html` (regenerate with the command above; the
report is not committed). Every scenario reached its expected decision on all 3 seeds.

**Notes**

- Expected extra blocking checks: `low_light_uncertain` (71 extra blocking ids) makes most checks
  UNKNOWN or "Verifying 0/N" behind the camera fault, because dark frames are not usable temporal
  evidence; this includes `operator.visual_check` and the two oblique cameras' quality checks. `occluded_seat`
  adds the belt, posture and loose-article checks of the occluded seat.
- `ambiguous_seat_association` (new) places a phone exactly on the boundary between two occupied
  seats; all 3 seeds HOLD both candidate seats from the first frame, which is where the 153
  ambiguous track-frames above come from (together with no wrong-seat association).
- These numbers say the decision logic behaves as specified on scripted scenes with synthetic
  confidences. They say nothing about real cameras.

### Known gaps in the harness

- The harness evaluates the simulated cameras only. Video-mode behaviour is covered by
  `backend/tests/vision`, the "video cannot be overridden to CLEAR" domain test and the CV bench
  (latency only).
- The harness never issues OVERRIDE or FALSE_DETECTION_CONFIRMED except where a scenario scripts an
  operator action. Override limits, the false-detection cap and cross-cycle suppression are covered
  by unit and adversarial tests (`tests/domain/test_safety_fixes.py`,
  `tests/domain/test_cycle_suppression_regression.py`, `tests/adversarial/test_adv_redteam2.py`),
  not by harness metrics.
- The simulated presenter confirms whenever allowed and never pauses, so the runtime guards
  (paused, invalidated result, wall-clock age) are covered by API tests, not the harness.

### Review process

The adversarial reviews performed on this code base (QA adversarial suite, two safety red-team
rounds, CV, code/security, UX and claims reviews) and how their findings were handled are summarised
in the [README](../README.md#review-process).

## 6. Randomized fuzzing

`eval/run_fuzz.py` generates random cases (a base scenario plus random simulator faults, article
moves, operator actions, speed changes and frame gaps; `eval/fuzz/generator.py`), runs each through
the real `SimulatorSource` → `StationEvaluator` → `StationStateMachine` loop and checks the invariants
in `eval/fuzz/oracle.py` against a ground-truth hazard oracle the system never sees: I1 never READY
with a mature hazard, I2 no accepted DISPATCH with a hazard present or just gone, I3 no exception,
I4 every decision change carries a CheckTransition, I5 determinism across processes, I6 liveness
after a recovery probe (warning class). Distinct failures are shrunk to scenario-YAML repros
(`eval/reports/fuzz_repros/`, replay with `--replay <file> --trace`).

```bash
.venv/Scripts/python eval/run_fuzz.py --n 4000 --seed 1          # main campaign
.venv/Scripts/python eval/run_fuzz.py --replay eval/reports/fuzz_repros/<file>.yaml --trace
```

**Result** (4,000 cases, seed 1, simulator ground truth only): **0 I1 / I2 / I3 / I5 failures** over
1.30 M evaluations (1,209,472 frames) with 2,022 accepted dispatches and 194,373 READY frames;
determinism re-checked on 415 cases in a fresh process pool. It found two defects, both fixed
(DECISIONS #29):

- **D1 (audit completeness, I4, 5 cases).** CheckTransitions were keyed on status only, so a WARN
  whose `blocks_dispatch` flipped (advisory ARMS_RAISED WARN ↔ verifying WARN) changed the decision
  CLEAR ↔ PENDING with no transition. Transitions now key on (status, `blocks_dispatch`) in both the
  single- and multi-camera evaluators.
- **D2 (article in transit trusted as secured, I1/I2 with `--strict-transit`).** While a guest moved an
  item out of a pouch or bin, the observation kept claiming the old container as the box crossed the
  platform, and the engine kept it SECURED for up to 0.8 s, so READY (12 / 800 cases) and DISPATCH
  (3 / 800) were possible in that window. The engine now trusts a container claim only inside the
  container's zone (bin/locker) or on the associated seat/rider (pouch) and only at rest (a secured
  item that moves is rechecked); the simulator reports a moving item in HAND. After the fix,
  `--n 400 --seed 7 --strict-transit` gives 0 failures on every invariant (130,231 evaluations,
  202 dispatches), and strict transit (K = 1 for an article in transit) is now the fuzzer default
  (`--lenient-transit` restores the old allowance of K = 10).

The same pass removed the simulator's `recovery_incomplete` liveness notes (`set_belt
NOT_APPLICABLE` on an occupied seat now registers a fault key that `clear_faults` undoes) and made a
bad `add_article` spec a cleanly rejected control. Like the rest of this section, the fuzzer measures
decision logic on synthetic scenes, not vision accuracy.
