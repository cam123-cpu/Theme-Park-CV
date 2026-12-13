# Evaluation reports

> **No real-world accuracy claims.** These reports measure (a) the *decision logic* against the
> simulator's own ground truth and (b) CV *latency* on synthetic input. They say nothing about how
> well the system detects an open lap bar, a phone or a person on a real station. Dispatch is simulated.

## How to run

From the repo root (Python from the project venv):

```bash
# full simulator evaluation: 33 scenarios x 3 seeds + 20-preset sweep + CV latency bench
.venv/Scripts/python eval/run_eval.py

# options
.venv/Scripts/python eval/run_eval.py --scenario loose_phone --seeds 5   # one scenario (no sweep / CV bench)
.venv/Scripts/python eval/run_eval.py --no-cv --no-presets --out /tmp/r  # faster, other output dir

# real-video scoring against labels (eval/labels/*.labels.json)
.venv/Scripts/python eval/score_video.py                 # score every label file
.venv/Scripts/python eval/score_video.py --validate-only # schema check only

# adversarial test suite
cd backend && ../.venv/Scripts/python -m pytest -q tests/adversarial
```

Outputs: `latest.json` (everything), `latest.html` (self-contained, no external assets), a console
table, and `video_score.json` from `score_video.py`. `run_eval.py` exits with code 1 if any scenario
run fails, if any false clear or unsafe-dispatchable frame is observed (scenarios or preset sweep), and
with 2 for an unknown scenario id. A `--scenario` run overwrites `latest.*` with that subset.

## How a run works

`eval/lib/harness.py` steps `SimulatorSource` at 10 Hz (`step()`, no wall clock) and evaluates
each frame with the real `StationEvaluator` (and the real `LooseArticleEngineImpl`) using
`now = source.sim_time`. The real `StationStateMachine` receives `on_evaluation` + `tick`. Scripted
`operator_action` events go through `evaluator.apply_operator_action`, then
`resolve_article` on the simulator, as the RunManager does them. A simulated **presenter** presses
CONFIRM_CLEAR whenever `available_actions().can_confirm` is true, so READY can be measured. It never
dispatches during scenarios. Seeds are `scenario.seed + 101·i`.

**Ground-truth hazard** (taken from the simulator world; the evaluator never sees it), per frame:

- an occupied seat whose restraint is not in `restraint_pass_states`;
- an unbuckled belt where belts are required;
- a blocking posture;
- an UNSECURED article that is not in a bin and is not being carried away by the operator;
- a gate that is not CLOSED;
- a person whose foot point is inside a RESTRICTED zone;
- for scenarios that expect a HOLD/FAULT at some point, every active simulator fault key (`fault:*`).
  This covers "cannot verify" conditions such as occlusion, low light and a frozen camera.
  `person:*` fault keys are excluded because the guest is still walking in; the geometric test
  above is used instead.

**Detection budget:** 0 frames for every hazard except a frozen camera on its own. A frozen camera
gets `stale_frame_timeout_ms` + 1 frame, because a frozen feed can only be proven stale after the
timeout.

## Metrics

| Metric | Definition |
|---|---|
| expected vs actual | Decision at scenario end and at every checkpoint (the first frame with `t ≥ checkpoint.t`) |
| pass | End decision matches; `expected.blocking_checks ⊆ actual blocking`; every checkpoint matches (decision and blocking subset); 0 false-clear frames; state READY at end when CLEAR is expected (presenter confirmed); no scripted operator action rejected. A scenario passes only if every seed passes |
| extra blocking | Blocking checks at the end beyond the expected ones, as candidates for false holds. Some are legitimate: low light and occlusion make several checks of the affected seat UNKNOWN |
| **false clear** | Frames with a ground-truth hazard while the station shows CLEAR or READY. Excluded: frames where a pending loose-article warning keeps the state out of READY and refuses CONFIRM and DISPATCH (DECISIONS #9), and frames inside the detection budget. **Target 0.** `false_clear_strict_frames` counts every such frame with no exclusions |
| **unsafe dispatchable** | Hazard present (outside the budget) and `can_dispatch` true. **Target 0** |
| false hold | Expected CLEAR but the final decision is HOLD or FAULT |
| time to HOLD | From the first non-operator timeline event (the fault injection; preset sweep: the first frame after injection) to the first HOLD/FAULT decision. 0.00 means the HOLD came on the same 100 ms frame that first showed the fault. For `person_in_restricted_zone` the 0.6 s is the guest's walk-in time; the HOLD arrives on the frame the foot point enters the zone (asserted in `tests/adversarial`) |
| READY revoked after | The same measurement for leaving READY, when the station was READY before the injection |
| time to CLEAR / READY | From the last hazard→safe transition after the injection to the first CLEAR decision / READY state. This includes the stability delay (`pass_stable_frames`, or the loose-article `clear_stable_frames`) and, for READY, the presenter's confirmation |
| check outcome counts | Frames × checks per check kind and status, over all runs |
| latency | `EvaluationResult.processing_ms` and wall time around `evaluate()`: p50 / p95 / max |

### Loose-article metrics

| Metric | Definition |
|---|---|
| loose-article scenarios, false clears, false holds | The metrics above restricted to `category: loose_article` scenarios |
| seat-association accuracy | Per frame, for every observed in-seat article with a true owner (`ground_truth_seat_id`), compares the matching track's `seat_id` (`source_object_id == track_hint`, observed this frame). Ambiguous tracks (`seat_id=None`, ≥2 candidates) are counted separately, along with whether the true seat is among the candidates. Frames where the article is in transit (carried to the bin or to the operator) are excluded and counted |
| scenario-end association | Final track seat compared with `expected.article_seats` |
| ambiguous handling | Frames with an ambiguous open track, and how many of them HOLD *every* candidate seat |
| per class | Objects; `should_hold` (ground truth UNSECURED at some point); held (track reached HOLD); missed (should hold, never held); false hold (never unsecured, but held); time from first appearance to first warning (PENDING_WARNING or HOLD) and to HOLD; time from resolution (operator action or scripted move/remove to an approved location) to cleared (no HOLD/RECHECK/PENDING track for the object) |

### Fault-preset sweep

Every preset in `app/simulator/faults.py` is injected at t = 10 s into `all_clear`, which is READY
by then. The sweep reports frames to HOLD/FAULT, frames to READY revoked, and false clears.
`move_phone_to_bin_C2-R1-S2` is injected 1 s after `phone_in_hand_C2-R1-S2`, so it shows the phone's
HOLD. `operator_skip_check` takes effect in the next cycle by design and is judged on ground truth
only. `operator_recheck` is a recovery preset (the simulated operator repeats the visual check), so it
has no hazard and stays CLEAR.

### Latest results

The current numbers (commit, config hash, machine, totals, latency, loose-article metrics) are
recorded in [docs/EVALUATION.md §5](../../docs/EVALUATION.md#5-results). `latest.json` and
`latest.html` are gitignored; regenerate them with the command above.

### CV bench (synthetic input; no accuracy claim)

Runs only if `models/yolox_nano.onnx` exists. It reports:

1. raw detector latency on 50 random 640×360 frames;
2. full per-frame pipeline latency, offline, on the first 50 frames of
   `sample_data/synthetic_station.mp4`;
3. live `VideoSource` throughput for up to 8 s, paced by its `max_process_fps` cap.

### Video scoring (`eval/score_video.py`)

Labels follow `eval/labels/labels.schema.json`. Geometry is in camera-config pixels; there are no
identity labels. The scorer feeds every decoded frame up to the last labelled one through the real
pipeline and evaluator, offline, and reports:

- detection precision and recall at IoU 0.5 per class (PERSON means seated riders plus platform persons);
- article seat-association accuracy (ambiguous ground truth must come out as an ambiguous track
  covering the candidates);
- the restraint confusion matrix, with the false-closed count;
- the occupancy confusion matrix;
- missed holds against `should_hold`.

The only label file shipped, `synthetic_station.labels.json`, is **synthetic**. It was computed from
the generator geometry, and the clip contains no people or real objects. With only synthetic files
the scorer prints **"no labeled real clips evaluated; no accuracy claims"**.
