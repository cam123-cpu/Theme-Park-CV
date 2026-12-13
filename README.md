# ClearToDispatch

> **Decision-support prototype. Simulated dispatch interlock. Not a certified safety system.**
> ClearToDispatch never controls a ride. It does not replace ride operators, manufacturer control
> systems, restraint sensors, PLCs, daily inspections, or certification. Every "dispatch" in this
> repository is a state change in software, and the human operator stays in control. Read
> [docs/SAFETY_AND_LIMITATIONS.md](docs/SAFETY_AND_LIMITATIONS.md) before showing this to anyone.

ClearToDispatch is a demo of an independent visual verification layer for a ride load station. It
watches one overhead camera view of a train in the station and checks each seat for occupancy, lap-bar
state, seatbelt, posture and loose articles (phones, hats, bags and so on). It also checks air gates,
the restricted dispatch envelope, train alignment, the operator's visual-check gesture and the camera's
own health. It turns all of that into one station decision (CLEAR, PENDING, HOLD or FAULT), a ranked
list of plain-English reasons, and a hash-chained audit trail.

The central rule is **unknown is not safe**. A seat the camera cannot see, a stale frame, a low
confidence or a missing model all produce HOLD or FAULT, never CLEAR. A clear result only offers
the operator a **Confirm all clear** button. The operator must press it before the simulated
**Dispatch** button is enabled, and any change to a non-clear result withdraws that confirmation.

![Dashboard](docs/img/dashboard.png)
<!-- VERIFY: lead to add docs/img/dashboard.png (frontend has `npm run screenshot`, frontend/scripts/screenshot.mjs) -->

---

## Contents

- [Quickstart](#quickstart)
- [Modes and evidence sources](#modes-and-evidence-sources)
- [Scenarios](#scenarios)
- [Fault presets](#fault-presets)
- [Loose-article subsystem](#loose-article-subsystem)
- [Architecture](#architecture)
- [Testing and evaluation](#testing-and-evaluation)
- [Configuration](#configuration)
- [Model setup and licenses](#model-setup-and-licenses)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [License](#license)

---

## Quickstart

### One command

| Platform | Command |
|---|---|
| Windows (PowerShell) | `scripts\run_demo.ps1` (if scripts are blocked: `powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1`) |
| Linux / macOS / Git Bash | `scripts/run_demo.sh` |
| With make | `make demo` |

Then open **http://localhost:8000**.

`run_demo` runs `scripts/setup.sh` (or `setup.ps1`) first. That script creates `.venv` (Python 3.11 or
newer), installs `backend/requirements.txt`, runs `npm install` and `npm run build` in `frontend/` if
the build is missing or stale, and downloads the YOLOX-Nano weights if they are missing (being offline
is fine). It then serves the API, the WebSocket stream and the built dashboard from one uvicorn
process on port 8000. On startup the backend automatically starts a simulator run of the `all_clear`
scenario (`CTD_AUTOSTART=0` turns this off).

Useful environment variables: `PORT` (default 8000), `HOST` (bash) / `CTD_HOST` (PowerShell) (default
127.0.0.1), `CTD_SKIP_SETUP=1`, `CTD_SKIP_FRONTEND=1`, `CTD_SKIP_MODELS=1`. PowerShell also takes
`-Port`, `-NoModels`, `-NoFrontend`, `-ForceBuild` and `-SkipSetup`. For development with hot reload,
`make dev` / `scripts/dev.sh` runs uvicorn `--reload` on :8000 and Vite on :5173. Vite proxies `/api` and `/ws`.

### Manual steps

```bash
# 1. Python environment (3.11+; developed on 3.13)
python -m venv .venv
# Windows:  .venv\Scripts\activate      POSIX:  source .venv/bin/activate
pip install -r backend/requirements.txt

# 2. Dashboard
cd frontend
npm install
npm run build            # produces frontend/dist, which the backend serves at /
cd ..

# 3. Optional: model weights for video mode (simulator mode needs none)
python scripts/download_models.py

# 4. Run
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000. API docs are at http://localhost:8000/docs. If `frontend/dist` is
missing, only the API is served.

---

## Modes and evidence sources

Every check in the UI and the audit log carries an **evidence source** badge, so nobody mistakes
simulated data for model output.

| Mode | How to start | Frame source | Evidence source label | What it demonstrates |
|---|---|---|---|---|
| **Simulator** (default) | Auto-starts; or pick a scenario from the **Scenario** menu | Deterministic 10 Hz world (`backend/app/simulator`), 12 seats, 6 gates, scripted scenarios, injectable faults | `SIMULATED_GROUND_TRUTH` | The full decision logic, state machine, loose-article engine, operator workflow and audit trail, end to end |
| **Video** | **Video mode** menu: sample clip, uploaded file, or webcam | OpenCV capture, then YOLOX-Nano ONNX (onnxruntime CPU), IoU tracker, optional MediaPipe pose (`backend/app/vision`) | `MODEL_INFERENCE` | Real detection, tracking, seat association, loose-article mapping, camera-health monitoring and face obscuring on real frames. **It will normally HOLD by design** (see below) |
| **Audit replay** | Click any timeline event marked with the replay icon, or **Replay snapshot** in the evidence drawer | Stored evidence snapshot (full `StationSnapshot`, plus the annotated JPEG in video mode) | Whatever the original frame carried | Exactly what the station showed at a decision change, a new HOLD/UNKNOWN/FAULT, or an operator action. A **REPLAY — not live** banner is shown, with Prev / Next / Exit replay |

Operator actions are labelled `OPERATOR_CONFIRMED`, and camera and model checks are labelled `SYSTEM_HEALTH`.

### What is simulated and what is real model inference

| Check / signal | Simulator mode | Video mode |
|---|---|---|
| Person detection, seat occupancy | Simulated (confidences synthesized from lighting and occlusion, with seeded noise) | **Real** YOLOX-Nano person detections. A seat with no detected person is reported EMPTY at 0.6 confidence, below `occupancy_min_conf` 0.7, so it becomes UNKNOWN and holds. A detector miss can never certify a seat as empty |
| Lap bar / restraint | Simulated | **Placeholder**: always UNKNOWN (no trained restraint model exists). Loads `models/restraint_classifier.onnx` only if you supply one |
| Seatbelt | Simulated | Not implemented: NOT_VISIBLE, so UNKNOWN for occupied seats |
| Posture | Simulated | Heuristic on MediaPipe keypoints (if installed), otherwise a bbox heuristic capped at 0.6 confidence |
| Loose articles | Simulated objects and locations | **Real** COCO detections mapped to article classes (phone, bag, bottle, umbrella, plush, some handhelds). COCO has no hat, keys, sunglasses, camera or clothing class |
| Air gates | Simulated | Not observed: UNKNOWN |
| Train alignment | Simulated | Not measured: always holds |
| Operator visual-check gesture | Simulated | No gesture model: UNKNOWN |
| Restricted-zone intrusion | Simulated person walking into the zone | Real person detections, foot point tested against the zone polygon |
| Camera freshness, fps, lighting, occlusion | Simulated health (with injectable freeze/fail/dim) | **Real** measurements of the feed |
| Dispatch | Simulated state change | Simulated state change |

Video mode therefore cannot produce a dispatchable CLEAR with the shipped models, and this is
intentional ([DECISIONS #12](docs/DECISIONS.md)). Its job is to show what real inference contributes
and how it fails safe, not to clear a train. See [docs/CV_PIPELINE.md](docs/CV_PIPELINE.md).

---

## Scenarios

The 27 scenarios live in `config/scenarios/*.yaml`. Times are seconds after the start of a boarding
cycle. Every scenario starts as a normal boarding: riders board, lap bars lock seat by seat, gates
close at about 6.1 s, the operator gives the visual-check gesture and the station reaches CLEAR at
about 6.5 s. Scenario faults are injected at t ≥ 10.5 s. "Expected" is the decision at the end of
the scenario, and it is asserted by `backend/tests/simulator/test_scenarios_e2e.py` and the eval
harness.

| # | Scenario id | Category | What happens | Expected | Expected blocking check(s) |
|---|---|---|---|---|---|
| 1 | `all_clear` | baseline | Twelve riders board, restraints lock, gates close, operator visual check. Every check passes | **CLEAR** | none |
| 2 | `empty_seat_restraint_open` | restraint | C3-R2-S2 is empty and its restraint is left open | **CLEAR** | none (non-blocking WARN `seat.C3-R2-S2.restraint` under the default `empty_seat_restraint_policy: WARN`) |
| 3 | `lap_bar_open` | restraint | The C2-R1-S2 rider lifts the lap bar fully open | **HOLD** | `seat.C2-R1-S2.restraint` |
| 4 | `restraint_partially_lowered` | restraint | The C1-R2-S1 restraint is pushed up to a partial, unlocked position | **HOLD** | `seat.C1-R2-S1.restraint` |
| 5 | `seatbelt_unbuckled` | restraint | The C3-R1-S1 secondary belt comes unbuckled | **HOLD** | `seat.C3-R1-S1.belt` |
| 6 | `rider_leaning_out` | restraint | The C3-R2-S1 rider leans out of the seat envelope | **HOLD** | `seat.C3-R2-S1.posture` |
| 7 | `rider_slumped` | restraint | The C2-R2-S1 rider slumps in the seat | **HOLD** | `seat.C2-R2-S1.posture` |
| 8 | `gate_open` | station | Air gate G3 re-opens after loading completed | **HOLD** | `station.gate.G3` |
| 9 | `gate_obstructed` | station | Air gate G5 reports OBSTRUCTED | **HOLD** | `station.gate.G5` |
| 10 | `person_in_restricted_zone` | station | A guest walks from the platform onto the track ahead of the train | **HOLD** | `station.restricted_zone` |
| 11 | `object_dropped_on_platform` | station | Sunglasses fall from the C1-R1-S2 rider onto the load platform | **HOLD** | `station.platform_objects` |
| 12 | `operator_check_missing` | operator | The operator never performs the visual-check gesture | **HOLD** | `operator.visual_check` |
| 13 | `phone_in_hand` | loose_article | The C2-R1-S2 rider takes out a phone | **HOLD** | `seat.C2-R1-S2.loose_article` |
| 14 | `loose_phone` | loose_article | A phone is left loose on the C1-R2-S2 lap | **HOLD** | `seat.C1-R2-S2.loose_article` |
| 15 | `phone_in_open_pocket` | loose_article | A phone is visible in an open pocket (C2-R2-S2). Open pockets are not approved | **HOLD** | `seat.C2-R2-S2.loose_article` |
| 16 | `loose_hat` | loose_article | The C1-R2-S1 rider wears a loose hat on a launch coaster | **HOLD** | `seat.C1-R2-S1.loose_article` |
| 17 | `bag_on_lap` | loose_article | The C3-R1-S2 rider holds a bag on the lap | **HOLD** | `seat.C3-R1-S2.loose_article` |
| 18 | `bottle_between_feet` | loose_article | A water bottle sits between the C1-R1-S2 rider's feet | **HOLD** | `seat.C1-R1-S2.loose_article` |
| 19 | `ambiguous_object_occluded` | loose_article | A partly hidden unidentified handheld in C2-R1-S1. Its location cannot be confirmed, so it starts as a pending warning and escalates | **HOLD** | `seat.C2-R1-S1.loose_article` |
| 20 | `item_in_storage_bin_pass` | loose_article | A bag and a phone are in the approved storage bins | **CLEAR** | none |
| 21 | `secured_zippered_pouch_pass` | loose_article | A phone is zipped into the C1-R1-S1 seat-back pouch (an approved location) | **CLEAR** | none |
| 22 | `loose_article_cleared_by_operator` | loose_article | A phone on the C2-R2-S1 lap (HOLD at 13 s). The operator removes it at 14 s and fresh frames confirm the clear | **CLEAR** | none (checkpoint HOLD at 13 s) |
| 23 | `loose_article_demo_sequence` | loose_article | Phone in the C2-R1-S2 hand (HOLD), moved to the storage bin (CLEAR by 19 s), then a hat on C1-R2-S1 and a bag on the C3-R1-S2 lap together | **HOLD** | `seat.C1-R2-S1.loose_article`, `seat.C3-R1-S2.loose_article` |
| 24 | `multiple_faults` | combined | Lap bar open (C2-R1-S2), gate G3 open, phone in hand (C1-R1-S1) and belt unbuckled (C3-R2-S2) at once. All four reasons ranked | **HOLD** | `seat.C2-R1-S2.restraint`, `station.gate.G3`, `seat.C1-R1-S1.loose_article`, `seat.C3-R2-S2.belt` |
| 25 | `occluded_seat` | system | A jacket blocks 60 % of the camera's view of C1-R1-S2 (limit 35 %). The seat cannot be verified | **HOLD** | `seat.C1-R1-S2.occupancy`, `seat.C1-R1-S2.restraint` (UNKNOWN, overridable) |
| 26 | `low_light_uncertain` | system | Lighting drops to 0.3. Confidences fall below the 0.8 pass threshold | **HOLD** | `camera.sim_overhead.quality`, `seat.C1-R1-S1.restraint` (UNKNOWN) |
| 27 | `camera_stale` | system | The overhead camera freezes and keeps re-sending the same frame | **FAULT** | `camera.sim_overhead.freshness` |

A scenario's timeline replays on every boarding cycle. Injected faults are dropped when a new cycle
starts. The exception is "Operator skips visual check", which lasts until **Clear faults**.

## Fault presets

The **Inject fault** menu (`GET /api/faults`, defined in `backend/app/simulator/faults.py`) can be
used on top of any running simulator scenario:

| Category | Preset id | Label |
|---|---|---|
| restraint | `raise_lap_bar_C2-R1-S2` | Raise lap bar C2-R1-S2 |
| restraint | `partial_restraint_C1-R2-S1` | Partial restraint C1-R2-S1 |
| restraint | `unbuckle_C3-R1-S1` | Unbuckle belt C3-R1-S1 |
| loose_article | `phone_in_hand_C2-R1-S2` | Phone in hand C2-R1-S2 |
| loose_article | `move_phone_to_bin_C2-R1-S2` | Move phone to bin C2-R1-S2 (moves the phone from the preset above) |
| loose_article | `hat_on_C1-R2-S1` | Hat on head C1-R2-S1 |
| loose_article | `bag_on_lap_C3-R1-S2` | Bag on lap C3-R1-S2 |
| loose_article | `bottle_feet_C1-R1-S2` | Bottle at feet C1-R1-S2 |
| station | `drop_object_platform` | Object dropped on platform |
| posture | `lean_out_C3-R2-S1` | Rider leaning out C3-R2-S1 |
| posture | `slump_C2-R2-S1` | Rider slumped C2-R2-S1 |
| station | `open_gate_G3` | Open gate G3 |
| station | `obstruct_gate_G5` | Obstruct gate G5 |
| station | `person_in_restricted_zone` | Person in dispatch envelope |
| operator | `operator_skip_check` | Operator skips visual check (takes effect next cycle if the check was already done) |
| system | `occlude_seat_C1-R1-S2` | Occlude seat C1-R1-S2 |
| system | `freeze_camera` | Freeze camera |
| system | `camera_fail` | Camera failure |
| system | `dim_lights` | Dim station lights |

**Clear faults** restores everything. The station then has to re-verify (5 stable frames for each
recovered check) and the operator has to confirm again.

---

## Loose-article subsystem

Code: `backend/app/loose_articles/`. Spec: [ARCHITECTURE §5](docs/ARCHITECTURE.md).

- **Classes.** PHONE, HAT, BAG, BOTTLE, CAMERA, KEYS, SUNGLASSES, PLUSH, FOOD_CONTAINER, UMBRELLA,
  CLOTHING and UNKNOWN_HANDHELD. Each class has a HOLD, WARN or ALLOW policy in the ride config. In the
  demo config every class is HOLD (`ride_intensity: launch_coaster`). A class missing from the config
  holds (fail-safe).
- **Association.** An object is tied to a seat only on direct evidence: overlap with the seat polygon,
  overlap with the rider's box, or a wrist close by. Distance alone never associates an object. If two
  occupied seats score within 0.8 of each other, the association is **ambiguous** and every candidate
  seat holds.
- **Secured state.** STORAGE_BIN, ZIPPERED_POUCH and LOCKER are approved locations: SECURED when the
  containment confidence is ≥ 0.7, AMBIGUOUS when it is lower. HAND, LAP, FEET, HEAD, OPEN_BAG,
  OPEN_POCKET and HANGING are UNSECURED. An object on the platform, in the restricted zone or on the
  exit path with no seat association holds the station under `station.platform_objects`.
- **Temporal rules.** An unsecured object at confidence ≥ 0.75 holds immediately. Lower confidence
  gives a non-blocking *pending warning*, which escalates to HOLD after 3 frames. A pending warning
  does not withdraw READY (so the display does not flicker), but it **refuses Dispatch**. Clearing
  takes **8 consecutive fresh frames** in which the object is gone, secured, or no longer associated
  (status RECHECK, which blocks). A blocking track never expires.
- **Operator actions.** These are on the decision panel. **Guest secured item** and **Operator removed
  item** do not clear anything by themselves. They put the track into RECHECK, and fresh frames must
  confirm the action. **False detection…** requires a typed reason, keeps the full evidence and history,
  and suppresses that track. Every action, accepted or rejected, is audited.

---

## Architecture

```
            ┌──────────── FrameSource (one per run) ────────────┐
            │ SimulatorSource            VideoSource            │
            │ app/simulator              app/vision             │
            │ SIMULATED_GROUND_TRUTH     YOLOX-ONNX + IoU       │
            │                            tracker + pose         │
            │                            MODEL_INFERENCE        │
            └────────────────────┬──────────────────────────────┘
                                 │ FrameObservation (app/domain/models.py)
                                 ▼
            ┌──────────── StationEvaluator (app/domain) ────────┐
            │ seat / station / camera rules     checks.py       │
            │ LooseArticleEngine                app/loose_articles
            │ temporal stability (5 frames)     stability.py    │
            │ ranked plain-English reasons      ranking.py      │
            └────────────────────┬──────────────────────────────┘
                                 │ EvaluationResult: CLEAR | PENDING | HOLD | FAULT
                                 ▼
            StationStateMachine (state_machine.py)
            LOADING → CHECKING → READY → DISPATCHING → CYCLE_RUNNING → UNLOADING
                         ↕ HOLD / FAULT         (operator Confirm required for READY)
                                 ▼
            RunManager (app/runtime) ──▶ AuditLog: SHA-256 hash chain, SQLite,
                                 │        evidence snapshots, JSON + HTML export
                                 ▼
            FastAPI REST + WebSocket /ws/stream ──▶ React dashboard (frontend/)
                                                    renders only; makes no safety decisions
```

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Contracts, check catalogue, decision aggregation, state machine, API |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Design decisions and assumptions (items marked [REVIEW]) |
| [docs/CV_PIPELINE.md](docs/CV_PIPELINE.md) | Video-mode pipeline, models, real vs placeholder, performance |
| [docs/DATA_LABELING_GUIDE.md](docs/DATA_LABELING_GUIDE.md) | How to label restraint crops and loose articles for a real model |
| [docs/SAFETY_AND_LIMITATIONS.md](docs/SAFETY_AND_LIMITATIONS.md) | Intended use, non-claims, fail-safe principles, failure modes, pilot requirements |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Metric definitions, how to run the harness, real-video protocol, results |
| [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) | 3- and 7-minute presenter scripts and Q&A prep |
| [docs/AGENT_HANDOFFS.md](docs/AGENT_HANDOFFS.md) | Ownership and resolved behaviour notes |

---

## Testing and evaluation

```bash
# Backend unit, integration and scenario tests (domain, loose articles, simulator, API, vision)
cd backend && ../.venv/Scripts/python -m pytest -q        # POSIX: ../.venv/bin/python -m pytest -q

# All 27 scenarios end to end against the real evaluator
cd backend && ../.venv/Scripts/python -m pytest tests/simulator/test_scenarios_e2e.py -q

# Simulator evaluation harness: every scenario x 3 seeds, a sweep of every fault preset from READY,
# and a CV latency bench. Writes eval/reports/latest.json and latest.html.
# Exits 1 on any failed run or any false clear.
.venv/Scripts/python eval/run_eval.py                    # options: --scenario ID --seeds N --no-cv --no-presets

# End-to-end smoke test against a real uvicorn process (HTTP + WebSocket)
.venv/Scripts/python scripts/smoke_test.py

# Frontend
cd frontend && npm run typecheck && npm test && npm run lint   # <!-- VERIFY: no *.test.* files in frontend/src at time of writing -->

# Make targets (bash): make test | make eval | make smoke | make lint | make e2e
# make verify (or scripts/verify_all.sh / verify_all.ps1) runs ruff, pytest, frontend typecheck + test + build,
# eval and the smoke test, and prints a summary
make e2e                                                 # Playwright  <!-- VERIFY: frontend/e2e is empty at time of writing -->
```

Evaluation results come from **simulated ground truth only**. They measure the decision logic, not
real-world vision accuracy. See [docs/EVALUATION.md](docs/EVALUATION.md).

---

## Configuration

The ride config is YAML, validated at startup against `RideConfig` (`backend/app/domain/models.py`).
Unknown keys are rejected. An invalid config **fails loudly**; the backend never falls back to defaults.

| Key | Purpose (demo value) |
|---|---|
| `layout` | `cars` × `rows_per_car` × `seats_per_row` (3 × 2 × 2 = 12 seats, ids `C{car}-R{row}-S{seat}`) |
| `cameras[]` | Per camera: `seat_regions` polygons, `zones` (TRAIN, PLATFORM, STORAGE_BIN, RESTRICTED, EXIT_PATH, OPERATOR_STATION), `gates` |
| `primary_camera_simulator` / `primary_camera_video` | Which camera each mode evaluates (`sim_overhead` / `platform_cam_1`) |
| `seat_policy` | `restraint_pass_states` (CLOSED, LOCKED), `belt_required`, `empty_seat_restraint_policy` (PASS / **WARN** / HOLD), `blocking_postures`, `warning_postures` |
| `loose_articles` | `classes` (per-class HOLD/WARN/ALLOW), `approved_secured_locations`, `platform_objects_block`, `ambiguous_blocks`, `thresholds` (detect 0.25, immediate hold 0.75, escalate 3 frames, clear 8 frames, secured 0.7, association 140 px / ratio 0.8). `ride_intensity` is a label used in explanations; the behaviour comes from `classes` |
| `station_policy` | `gate_ids`, `require_operator_visual_check`, `operator_confirmation_required`, `require_train_alignment` |
| `stability` | `pass_stable_frames` (5), `immediate_hold_min_conf` (0.6) |
| `confidence` | `pass_min_conf` (0.8; values below 0.5 are refused), `occupancy_min_conf` (0.7), `max_occlusion_fraction` (0.35) |
| `system_health` | `stale_frame_timeout_ms` (500), `min_fps` (5), `min_lighting_score` (0.45), `max_global_occlusion` (0.4) |
| `cycle` | `dispatching_s` 2, `cycle_running_s` 8, `unloading_s` 4 |
| `audit` | `retention_runs` (50), `export_formats`, `hash_chain` |
| `privacy` | `face_blur` (true) |

Values not set in `config/rides/demo_coaster.yaml` take the model defaults shown in parentheses.
`GET /api/config` returns the loaded config, its hash and the policy version. Both are stamped on
every check and on the audit export.

**Switching configs.** Set `CTD_RIDE_CONFIG` to a YAML path before starting the backend. Use an
**absolute path**: the path is resolved against the process's working directory, and both
`run_demo` scripts start uvicorn from `backend/`.

```bash
CTD_RIDE_CONFIG="$PWD/config/rides/webcam_bench.yaml" scripts/run_demo.sh    # 1 car x 1 row x 2 seats, webcam:0
# PowerShell: $env:CTD_RIDE_CONFIG = "$PWD\config\rides\webcam_bench.yaml"; scripts\run_demo.ps1
```

`config/rides/webcam_bench.yaml` is a two-chair bench for webcam experiments. Its simulator layout has
only two seats, so most scenarios and fault presets, which name seats such as C2-R1-S2, do not apply to it.

Other environment variables: `CTD_DB_PATH` (default `data/ctd.sqlite3`), `CTD_AUTOSTART`,
`CTD_UPLOAD_DIR` (default `data/uploads`), `CTD_MODELS_DIR`, `CTD_SAMPLE_DATA_DIR`, and
`CTD_BACKEND` (Vite dev proxy target).

---

## Model setup and licenses

Model weights are not committed.

```bash
python scripts/download_models.py           # YOLOX-Nano ONNX (~3.7 MB), needed for video mode
python scripts/download_models.py --all     # + YOLOX-S ONNX (~36 MB) + MediaPipe pose lite (~5.8 MB)
python scripts/download_models.py --check   # verify size + SHA-256 of what is present
```

Optional pose support: `pip install --no-deps mediapipe` (the `--no-deps` is deliberate, because its
`opencv-contrib-python` dependency clashes with `opencv-python-headless`; see DECISIONS #4).
<!-- VERIFY: mediapipe is installed in the dev venv but not by scripts/setup.sh; confirm whether --no-deps install needs extra deps on a clean machine -->

| Model | Use | License |
|---|---|---|
| YOLOX-Nano ONNX (Megvii, release 0.1.1rc0) | Person and loose-article detection (default) | Apache-2.0 |
| YOLOX-S ONNX (Megvii) | Optional; used only if Nano is absent. Too slow for 10 Hz on CPU | Apache-2.0 |
| MediaPipe Pose Landmarker lite (Google) | Optional rider keypoints for posture | Apache-2.0 |
| Restraint classifier | **Does not exist.** A placeholder reports UNKNOWN. An IO contract for a model you train yourself is in `backend/app/vision/restraint.py` | n/a |

**Why not Ultralytics YOLO:** it is AGPL-3.0, or requires a paid enterprise license, which would create
license risk for any future commercial use. YOLOX plus onnxruntime is permissively licensed and runs
at about 14 ms per frame on CPU on the development machine (see CV_PIPELINE §5).

Without weights, the app still starts. Simulator mode is unaffected, and video mode reports a
`model.health` FAULT with setup instructions.

---

## Repository layout

```
backend/
  app/
    domain/          contracts (models.py, interfaces.py), checks, policies, stability, ranking,
                     evaluator, state machine
    loose_articles/  taxonomy, association, secured-state policy, tracker, engine
    simulator/       deterministic world, scenarios loader, actions, fault presets (faults.py)
    vision/          video pipeline: detectors (YOLOX ONNX), tracking, calibration, pose,
                     restraint placeholder, annotation / face obscuring, status
    runtime/         RunManager, run clock, fail-safe wrapper, snapshots, operator-action routing
    audit/           hash-chained events, JSON export, HTML report
    api/             FastAPI REST routes + WebSocket /ws/stream
    storage/         SQLite (runs, events, evidence snapshots)
    config/          ride-config loader (fail loudly)
  tests/             domain, loose_articles, simulator, api, vision, adversarial
config/
  rides/             demo_coaster.yaml (12 seats), webcam_bench.yaml (2 seats)
  scenarios/         27 scenario YAMLs
frontend/            React + TypeScript + Vite dashboard (renders backend state only)
eval/                run_eval.py, lib/ (harness, metrics, report, cv_bench), labels/, reports/
scripts/             run_demo.{sh,ps1}, setup.{sh,ps1}, dev.sh, verify_all.{sh,ps1}, smoke_test.py,
                     download_models.py, gen_demo_geometry.py
Makefile             setup / demo / dev / test / eval / smoke / lint / models / verify / clean
models/              downloaded weights (gitignored) + README with SHA-256s
sample_data/         synthetic_station.mp4 (drawn shapes, no people) + generator
docs/                architecture, decisions, CV pipeline, labeling guide, safety, evaluation, demo script
```

---

## Limitations

This is a demo, not a safety system. In short: there is no trained restraint model; the simulator's
confidences are synthetic; COCO has no hat or keys class; there is one camera and a simple IoU tracker;
video mode cannot verify gates or belts; and **no real-world accuracy has been measured**. The full
list, failure modes, and what a real pilot would require are in
[docs/SAFETY_AND_LIMITATIONS.md](docs/SAFETY_AND_LIMITATIONS.md).

## License

**No license has been chosen yet**, and the repository has no LICENSE file. Until one is added, no
rights to use, copy or distribute the code are granted. Third-party components keep their own
licenses: YOLOX and MediaPipe are Apache-2.0, and the npm and PyPI dependencies have their respective
licenses. Do not add theme-park footage or footage of identifiable members of the public to this
repository (see `sample_data/README.md`).
