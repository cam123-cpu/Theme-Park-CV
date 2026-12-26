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
confidence, an invalid confidence value or a missing model all produce HOLD or FAULT, never CLEAR.
The only way an UNKNOWN check can count as passing is a narrow operator **override** (typed reason,
at most 2 per load cycle, refused for hazard readings, unobserved values, the operator's visual
check, loose articles and camera/model checks; see [Overrides](#overrides)). A clear result only
offers the operator a **Confirm all clear** button. The operator must press it before the simulated
**Dispatch** button is enabled, and any non-clear result withdraws that confirmation. (The
confirmation step is configurable: `station_policy.operator_confirmation_required: false` skips it.
Both shipped configs keep it on, and the audit report flags a run where it was off.)

![Dashboard: all-clear state awaiting operator confirmation](docs/img/dashboard.png)

![Dashboard: HOLD with ranked blocking reasons](docs/img/hold.png)

---

## Team: start here

Three people, three separate jobs, each with their own AI agent. **Read your own file and follow it top to bottom.**

| Person | Job | Instructions |
|---|---|---|
| Joseph | Live demo app; reviews and merges everything | [docs/team/JOSEPH.md](docs/team/JOSEPH.md) |
| Cam | The CNN models: lap bar, belt, phone; repo settings | [docs/team/CAM.md](docs/team/CAM.md) |
| Ryan | Data: mock seat, import, labelling, filming kit | [docs/team/RYAN.md](docs/team/RYAN.md) |

**Goal, about 2 weeks:** a webcam on a two-seat mock ride shows, live and per seat, whether the lap bar is down, the belt is
buckled and a phone is out, using models trained on our own footage.

**Where we are:** the simulator, dashboard, video pipeline and training code work, and the app can load a belt model. There is
**no real footage yet**, so no model is reliable on a real seat, and nobody has trained a belt model yet.

| Days | What happens |
|---|---|
| 1-5 | Everyone builds their track on synthetic data (tasks 1 to 4); Ryan also builds the mock seat |
| 6 | Merge all three and run the whole chain once; mock seat ready and test clip checked |
| 7-9 | Everyone films the mock seat: 3 separate days for training, tuning and testing |
| 10-11 | Ryan finishes labels, Cam trains and tests |
| 12-14 | Joseph puts the models in the bench screen; fix, rehearse, demo |

**The rules**
1. Work only on branches that start with your name (`cam/...`). Never touch a teammate's branch or `main`.
2. Edit only your own files. The list is in [CONTRACTS.md](docs/team/CONTRACTS.md); `python3 scripts/team.py check` (Windows: `python`) tells you.
3. Open a pull request when a task is done. Only Joseph merges.
4. This repo is public: no videos, photos of people, consent forms, keys or model files.

Agents read [AGENTS.md](AGENTS.md) automatically. A park would use this only as a second pair of eyes, after a silent trial,
the ride manufacturer's involvement and independent safety validation (see [Safety](docs/SAFETY_AND_LIMITATIONS.md)).

---

## Contents

- [Team: start here](#team-start-here)
- [Quickstart](#quickstart)
- [Modes and evidence sources](#modes-and-evidence-sources)
- [Scenarios](#scenarios)
- [Fault presets](#fault-presets)
- [Loose-article subsystem](#loose-article-subsystem)
- [Overrides](#overrides)
- [Architecture](#architecture)
- [Testing and evaluation](#testing-and-evaluation)
- [Review process](#review-process)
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
| **Two chairs and a webcam** | `scripts/run_bench.sh` (Windows: `powershell -ExecutionPolicy Bypass -File scripts\run_bench.ps1`), see [JOSEPH.md](docs/team/JOSEPH.md) |

Then open **http://localhost:8000**.

`run_demo` runs `scripts/setup.sh` (or `setup.ps1`) first. That script creates `.venv` (Python 3.11 to
3.14; 3.15 is too new for the pinned packages), installs the backend dependencies from `backend/requirements.lock` (exact pins + SHA-256
hashes, `pip --require-hashes`; on Python 3.11, or with `CTD_NO_LOCK=1`, it falls back to the loose
`backend/requirements.txt` with a warning), runs `npm install` and `npm run build` in `frontend/` if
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
# 1. Python environment (3.11 to 3.14; developed on 3.13)
python3 -m venv .venv                  # Windows: python -m venv .venv
# Windows:  .venv\Scripts\activate      POSIX:  source .venv/bin/activate
pip install --require-hashes -r backend/requirements.lock   # Python 3.12+; exact pins + hashes
# (Python 3.11, or to float versions: pip install -r backend/requirements.txt, the loose spec)

# 2. Dashboard
cd frontend
npm install
npm run build            # produces frontend/dist, which the backend serves at /
cd ..

# 3. Optional: model weights for video mode (simulator mode needs none)
python scripts/download_models.py

# 4. Run
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-proxy-headers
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
| **Audit replay** | Click any timeline event marked with the replay icon, or **Replay evidence snapshot** in the evidence drawer | Stored evidence snapshot (full `StationSnapshot`, plus the annotated JPEG in video mode) | Whatever the original frame carried | Exactly what the station showed at a decision change, a new HOLD/UNKNOWN/FAULT, or an operator action. A **REPLAY — not live** banner is shown, with Prev / Next / Exit replay |

Operator actions are labelled `OPERATOR_CONFIRMED`, and camera and model checks are labelled `SYSTEM_HEALTH`.

Note on the `MODEL_INFERENCE` badge: in video mode every check produced from a video frame carries
it, **including checks for values the camera never measured** (the placeholder restraint, belt,
gates, train, operator gesture). The badge says where the frame came from, not that a model
verified the value. Those checks are UNKNOWN and their explanation says so, for example
"Restraint on C1-R1-S1 not observed by this camera — cannot verify (no trained restraint model)",
with `evidence.note = "not observed"`.

### What is simulated and what is real model inference

| Check / signal | Simulator mode | Video mode |
|---|---|---|
| Person detection, seat occupancy | Simulated (confidences synthesized from lighting and occlusion, with seeded noise) | **Real** YOLOX-Nano person detections. A seat with no detected person is reported EMPTY at 0.6 confidence, below `occupancy_min_conf` 0.7, so it becomes UNKNOWN and holds. A detector miss can never certify a seat as empty. With the detector unavailable every seat is UNKNOWN at 0.0 |
| Lap bar / restraint | Simulated | **Placeholder** without `models/restraint_classifier.onnx`: always UNKNOWN, "not observed by this camera". Cannot be overridden. With a model that has not passed its gate, it can only add a HOLD (open or partly closed), never a PASS |
| Seatbelt | Simulated | **Placeholder** without `models/belt_classifier.onnx` (nobody has trained one yet): NOT_VISIBLE, so UNKNOWN for occupied seats. Cannot be overridden. A model must pass its gate before BUCKLED is ever reported |
| Posture | Simulated | Rules on MediaPipe keypoints (if installed), otherwise a bbox heuristic. Both are unevaluated, so confidence is capped at 0.6 (below `pass_min_conf` 0.8): posture can never PASS on its own |
| Loose articles | Simulated objects and locations | **Real** COCO detections mapped to article classes (phone, bag, bottle, umbrella, plush, some handhelds). COCO has no hat, keys, sunglasses, camera or clothing class |
| Air gates | Simulated | Not observed: UNKNOWN, cannot be overridden |
| Train alignment | Simulated | Not observed (reported present=false, confidence 0.0): UNKNOWN, cannot be overridden |
| Operator visual-check gesture | Simulated | No gesture model: UNKNOWN. `operator.visual_check` is never overridable in any mode |
| Restricted-zone intrusion | Simulated person walking into the zone | Real person detections, foot point tested against the zone polygon |
| Camera freshness, fps, lighting, occlusion | Simulated health (with injectable freeze/fail/dim) | **Real** measurements of the feed |
| Dispatch | Simulated state change | Simulated state change |

**Video mode cannot produce a dispatchable CLEAR with the shipped models**, and this is intentional
([DECISIONS #12](docs/DECISIONS.md)). Restraint, belt, every gate, train alignment and the operator
visual check are UNKNOWN on every video frame, and the evaluator refuses to override any of them
(unobserved value, placeholder model, or the operator's own check). An operator can override at most
two degraded-but-real readings per cycle (for example a seat's EMPTY-at-0.6 occupancy or a posture
capped at 0.6), which still leaves the station on HOLD. This is covered by
`backend/tests/domain/test_safety_fixes.py::test_webcam_bench_video_no_override_sequence_reaches_clear`
and was re-checked for empty, occupied and mixed bench seats. Video mode's job is to show what real
inference contributes and how it fails safe, not to clear a train. See
[docs/CV_PIPELINE.md](docs/CV_PIPELINE.md).

### Live CV view (real footage, motion tracking)

In video mode the dashboard shows a **Live CV** view. The backend streams structured tracking data
(`{"type":"vision"}` over the WebSocket, at most 15 Hz). The browser draws the graphics over the
face-blurred frames:

- tracking boxes with stable per-run IDs from a ByteTrack-style tracker;
- body skeletons (17 keypoints, smoothed; no face landmarks);
- motion trails, velocity arrows and seat zones;
- motion flags (arm raised, leaning out, standing, phone in hand);
- a per-track speed sparkline and an optional activity heatmap;
- an editor to drag seat-zone vertices and copy the resulting YAML.

Track IDs are never stored or matched across runs. Motion flags are unevaluated heuristics capped at
confidence 0.6, so they can only make a decision stricter.

**Real footage.** `.venv/bin/python scripts/fetch_clips.py` (Windows: `.venv\Scripts\python`) downloads 7 openly
licensed clips (CC BY 3.0,
CC BY-SA 4.0 and the Pexels License). Each is checked against a pinned SHA-256 and trimmed, then
installed as `sample:cc_*`: coaster load stations, a train dispatch, cable-car boarding and seated
riders using phones. Attribution travels with each file (`*.LICENSE.txt`), is shown in the video
view and is listed in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md). The clips are not committed to
git. `config/rides/clip_cc_i305_station.yaml` is an approximate seat calibration for the load-station
clip.

**Measured on an idle laptop CPU at 960 px, with automatic load shedding:**

| Clip | Overlay rate | Median latency | People tracked (median) |
|---|---|---|---|
| `cc_i305_station` | 8.3 Hz | 101 ms | 13 |
| `cc_sf_cablecar_boarding` | 7.8 Hz | 118 ms | 17 |

Camera freshness held, with no FAULT. If processing cannot keep up, the camera health says
"processing too slow" and freshness faults the station. The safety bounds are not relaxed.

---

### Trained restraint and phone classifiers (experimental, gated off)

`training/` holds a reproducible CPU pipeline: openly licensed real crops (Wikimedia Commons, Open Images V7,
our licensed clips; `docs/TRAINING_DATA.md`), a procedural synthetic restraint generator, MobileNetV3-Small
fine-tuning, ONNX export with parity tests, and evaluation on **real** test crops only. Five rounds are logged in
`training/eval/history.jsonl` (real-test accuracy 0.42 synthetic-only to 0.84 shipped). The honest result: the
restraint model called **none of the 7 real open restraints in the test set a hazard**. Public photos contain
almost no open, partial or visibly locked bars, so the synthetic-to-real gap is not closed (`docs/MODEL_CARD_restraint.md`).

Both models are therefore **gated off**: the backend recomputes `training/eval/gate.json` against the model's exact
sha256 and allows a certifying output only with at least 200 human-labelled real test crops, including at least
200 OPEN/PARTIAL, and a false-secure rate of at most 0.5%. Every label today is AI-assisted, so the gate is closed.
Until it opens, the restraint model can only *add* a HOLD (OPEN/PARTIAL, confidence capped at 0.6) and otherwise
reports UNKNOWN; the phone model can only add evidence. Rebuild with `training/train/build_models.py`; confirm labels
with `.venv/bin/python training/label_tool/server.py` (Windows: `.venv\Scripts\python`).

## Scenarios

The 33 scenarios live in `config/scenarios/*.yaml`. Times are seconds after the start of a boarding
cycle. Every scenario starts as a normal boarding: riders board, lap bars lock seat by seat, gates
close at about 6.1 s, the operator gives the visual-check gesture and the station reaches CLEAR at
about 6.5 s. Scenario timeline events start at t ≥ 10.5 s (initial conditions such as an occluded
seat or a skipped operator check apply from the start). "Expected" is the decision at the end of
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
| 20 | `ambiguous_seat_association` | loose_article | After the all-clear, a phone appears exactly on the boundary between occupied seats C2-R2-S1 and C2-R2-S2 and cannot be attributed to one rider | **HOLD** | `seat.C2-R2-S1.loose_article`, `seat.C2-R2-S2.loose_article` (every candidate seat holds) |
| 21 | `item_in_storage_bin_pass` | loose_article | A bag and a phone are in the approved storage bins | **CLEAR** | none |
| 22 | `secured_zippered_pouch_pass` | loose_article | A phone is zipped into the C1-R1-S1 seat-back pouch (an approved location) | **CLEAR** | none |
| 23 | `loose_article_cleared_by_operator` | loose_article | A phone on the C2-R2-S1 lap (HOLD at 13 s). The operator removes it at 14 s and fresh frames confirm the clear | **CLEAR** | none (checkpoint HOLD at 13 s) |
| 24 | `loose_article_demo_sequence` | loose_article | Phone in the C2-R1-S2 hand (HOLD), moved to the storage bin (CLEAR by 19 s), then a hat on C1-R2-S1 and a bag on the C3-R1-S2 lap together | **HOLD** | `seat.C1-R2-S1.loose_article`, `seat.C3-R1-S2.loose_article` |
| 25 | `multiple_faults` | combined | Lap bar open (C2-R1-S2), gate G3 open, phone in hand (C1-R1-S1) and belt unbuckled (C3-R2-S2) at once. All four reasons ranked | **HOLD** | `seat.C2-R1-S2.restraint`, `station.gate.G3`, `seat.C1-R1-S1.loose_article`, `seat.C3-R2-S2.belt` |
| 26 | `occluded_seat` | system | A jacket blocks 60 % of the camera's view of C1-R1-S2 (limit 35 %). The seat cannot be verified | **HOLD** | `seat.C1-R1-S2.occupancy`, `seat.C1-R1-S2.restraint` (UNKNOWN; only the occupancy check is overridable, so overrides cannot clear this seat) |
| 27 | `low_light_uncertain` | system | Lighting drops to 0.3. Confidences fall below the 0.8 pass threshold | **HOLD** | `camera.sim_overhead.quality`, `seat.C1-R1-S1.restraint` (UNKNOWN) |
| 28 | `camera_stale` | system | The overhead camera freezes and keeps re-sending the same frame | **FAULT** | `camera.sim_overhead.freshness` |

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
| operator | `operator_recheck` | Operator performs visual check (recovery preset: the operator gives the visual-check signal again, for example after a camera fault during the gesture or after clearing `operator_skip_check`) |
| system | `occlude_seat_C1-R1-S2` | Occlude seat C1-R1-S2 |
| system | `freeze_camera` | Freeze camera |
| system | `camera_fail` | Camera failure |
| system | `dim_lights` | Dim station lights |

That is 20 presets. **Clear faults** restores everything. The station then has to re-verify (5 stable
usable frames for each recovered check) and the operator has to confirm again. Until a fresh frame
has been evaluated after an injection or a clear, **Confirm all clear** and **Dispatch** are refused
("Evaluation out of date ... — wait for a fresh frame"). If a fault interrupted the operator's
visual-check gesture, `operator.visual_check` stays UNKNOWN until **Operator performs visual check**
is used (or the next cycle).

---

## Loose-article subsystem

Code: `backend/app/loose_articles/`. Spec: [ARCHITECTURE §5](docs/ARCHITECTURE.md).

- **Classes.** PHONE, HAT, BAG, BOTTLE, CAMERA, KEYS, SUNGLASSES, PLUSH, FOOD_CONTAINER, UMBRELLA,
  CLOTHING and UNKNOWN_HANDHELD. Each class has a HOLD, WARN or ALLOW policy in the ride config. In the
  demo config every class is HOLD (`ride_intensity: launch_coaster`). A class missing from the config
  holds (fail-safe).
- **Association.** An object is tied to a seat only on direct evidence: overlap with the seat polygon,
  overlap with the rider's box, or a wrist close by. Distance alone never associates an object. Every
  occupied seat scoring at least 0.8 × the best seat's score becomes a candidate; with more than one
  candidate the association is **ambiguous** and every candidate seat holds.
- **Secured state.** STORAGE_BIN, ZIPPERED_POUCH and LOCKER are approved locations: SECURED when the
  containment confidence is ≥ 0.7, AMBIGUOUS when it is lower. HAND, LAP, FEET, HEAD, OPEN_BAG,
  OPEN_POCKET and HANGING are UNSECURED. An object on the platform, in the restricted zone or on the
  exit path with no seat association holds the station under `station.platform_objects`.
- **Temporal rules.** An unsecured object at confidence ≥ 0.75 holds immediately. Lower confidence
  gives a *pending warning*, which escalates to HOLD once it has been seen on 3 of the recent usable
  frames (a leaky window, so a missed frame ages the count instead of resetting it). The decision
  stays CLEAR (no red flash), but while a pending warning exists the state stays CHECKING,
  **Confirm all clear** and **Dispatch** are refused, and an earlier confirmation is revoked. A
  pending warning from a blocking violation never expires. Clearing takes **8 usable fresh frames**
  in which the object is gone, secured, or no longer associated (status RECHECK, which blocks);
  "gone" counts only on frames where the held seat was visible and its occupancy verified. A
  blocking track never expires. Dark, frozen or occluded frames never advance escalation or clearing.
- **Operator actions.** These are on the decision panel. **Guest secured item** and **Operator removed
  item** do not clear anything by themselves. They put the track into RECHECK, and fresh frames must
  confirm the action. **False detection…** requires a typed reason, keeps the full evidence and history,
  and suppresses that track. At most 3 false detections per cycle are accepted, on any track
  (the 4th is refused). A suppressed track continues only under the identical tracker id, and every
  suppression is lifted at the next cycle. Every action, accepted or rejected, is audited.

---

## Overrides

**OVERRIDE…** in the decision panel lets the operator assert that one UNKNOWN check is fine. The
dashboard lists every blocking UNKNOWN check; the backend decides, and refuses when:

- the check is HOLD or FAULT (an override never touches a confirmed hazard or a fault);
- it is a camera or model check, `operator.visual_check`, `station.restricted_zone`, or any
  loose-article / platform-object check (use the article actions instead);
- the underlying reading is itself a hazard at any confidence: lap bar not CLOSED/LOCKED (including
  UNKNOWN), belt not BUCKLED, blocking or unclassified posture, gate not CLOSED, train misaligned or
  absent, contradictory occupancy evidence. Low-confidence hazard readings are shown as UNKNOWN with
  severity CRITICAL and an explanation starting "Possible ...";
- the value was never observed: seat not covered, confidence 0.0, placeholder restraint model, no
  belt model, gate missing, train confidence 0;
- the confidence is below 0.2;
- 2 overrides have already been accepted this load cycle (withdrawn ones still count);
- the reason is shorter than 8 characters.

An accepted override shows the check as OVERRIDDEN with source `OPERATOR_CONFIRMED`. It is
withdrawn, with an audited explanation, as soon as the raw status changes, the observed evidence
changes, the evidence degrades (not observed, confidence below 0.2 or below half its grant-time
value, seat view newly occluded), and at the next cycle. In practice this means an override can
cover a low-confidence CLOSED gate or LOCKED lap bar, or the occupancy reading of an occluded seat,
but it cannot clear an occluded seat on its own (its restraint, belt and posture readings are
UNKNOWN and not overridable) and it cannot clear a dark station (more than two checks go UNKNOWN).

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
            RunManager (app/runtime) ──▶ AuditLog: keyed HMAC chain, SQLite,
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
# Mac and Linux. On Windows, write .venv/Scripts/python wherever it says .venv/bin/python.

# Backend unit, integration and scenario tests (domain, loose articles, simulator, API, vision)
cd backend && ../.venv/bin/python -m pytest -q

# All 33 scenarios end to end against the real evaluator
cd backend && ../.venv/bin/python -m pytest tests/simulator/test_scenarios_e2e.py -q

# Simulator evaluation harness: every scenario x 3 seeds, a sweep of all 20 fault presets from READY,
# and a CV latency bench. Writes eval/reports/latest.json and latest.html.
# Exits 1 on any failed run or any false clear.
.venv/bin/python eval/run_eval.py                    # options: --scenario ID --seeds N --no-cv --no-presets

# End-to-end smoke test against a real uvicorn process (HTTP + WebSocket)
.venv/bin/python scripts/smoke_test.py

# Frontend: typecheck, vitest unit tests, ESLint
cd frontend && npm run typecheck && npm test && npm run lint

# Frontend end to end: Playwright, 10 specs in frontend/e2e (bench demo screen, all-clear, HOLD, fault flows, loose
# articles, replay, audit export, clean console, stream lost). Needs `npx playwright install chromium`
# once. Starts its own backend on :8010 unless CTD_BASE_URL points at a running server.
cd frontend && npm run e2e          # or: make e2e (reuses a server already on $PORT, then without the bench screen test)

# Verify an exported audit bundle offline (recomputes the keyed chain, signed manifest, config and
# snapshot hashes and summary counters; ignores the bundle's own chain_verification block).
# Exit 0 = verified (keyed chain + MAC-valid run-start record + MAC-valid manifest matching the end of the
# chain), 1 = tampered (incl. key_id mismatch), 2 = not verifiable (key missing or different, no manifest
# because the run crashed or the manifest was stripped, no run-start record, legacy unkeyed, hashing
# disabled), 3 = malformed input (unreadable, > 200 MB, too deeply nested, wrong field types).
cd backend && ../.venv/bin/python -m app.audit.verify path/to/run-...-audit.json --key ../data/keys/audit.key
# Anchor log vs database (runs deleted without a tombstone, runs that never ended cleanly, forged or
# truncated anchor lines, runs the current key cannot verify); deep mode is paginated (limit/offset):
curl "http://127.0.0.1:8000/api/audit/integrity?deep=true&limit=50&offset=0"

# Make targets (bash): make test | make eval | make smoke | make lint | make e2e
# make verify (or scripts/verify_all.sh / verify_all.ps1) runs ruff, pytest, frontend typecheck + test + build,
# eval and the smoke test, and prints a summary

```

Current totals (2026-12-13, after the overnight hardening round): backend pytest **1476 passed,
5 skipped** (domain 229, loose_articles 169, simulator 261, api 199, vision 127, adversarial 232,
fusion 65, audit 113, config 51, fuzz 35); frontend vitest **75 passed**; Playwright e2e **14/14**;
smoke test **15/15**; eval harness **33/33 scenarios, 99/99 runs, 0 false-clear frames, 0 unsafe
dispatchable frames** (3-camera fusion). Randomized fuzzing: 4,000 generated cases, 1.30M
evaluations, 2,022 accepted dispatches, 0 safety-invariant violations (`eval/run_fuzz.py`,
see [docs/EVALUATION.md](docs/EVALUATION.md) §6).

Evaluation results come from **simulated ground truth only**. They measure the decision logic, not
real-world vision accuracy. See [docs/EVALUATION.md](docs/EVALUATION.md).

---

## Review process

Before this version, the code went through several adversarial reviews, each by a reviewer who had
not written the code under review:

- **QA adversarial suite** (`backend/tests/adversarial`): malformed inputs, stale and replayed frames,
  operator-action abuse, preset toggling, config edge cases and seeded random property sequences.
- **Independent safety red-team** (two rounds): attempts to reach CLEAR/READY or dispatch with a
  hazard present, for example through overrides, false-detection churn, intermittent detections,
  dark or frozen frames, pause/inject races and unsafe configs.
- **Computer-vision review**: privacy blur, posture confidence, train/occupancy reporting,
  calibration mismatch, taxonomy, model verification and health accounting.
- **Code and security review** of the API, runtime, audit and storage: audit-chain hardening,
  request validation, fault-endpoint allowlist, video-source restrictions, WebSocket origin check,
  upload limits and fail-safe handling of runtime and persistence errors.
- **UX review** of the dashboard: state legibility, hold signalling, replay and the pinned disclaimer.
- **Claims review** of the documentation against the code (this README and `docs/` were revised
  after it).

Every critical and high finding was fixed and has a regression test (for example
`tests/adversarial/test_adv_redteam2.py`, `tests/domain/test_safety_fixes.py`,
`tests/domain/test_cycle_suppression_regression.py`, `tests/api/test_api_review_fixes.py`,
`tests/vision/test_vision_review_fixes.py`). Medium and low findings were fixed or are listed as
limitations. Design calls that came out of the reviews are recorded in
[docs/DECISIONS.md](docs/DECISIONS.md) (#9, #11, #17 to #21). None of this is independent
validation in the functional-safety sense.

A later hardening round added two rounds of penetration-style review against frozen snapshots of
the code: API/web, safety bypass, audit tamper-evidence, supply chain and hostile media, then a
second round against the hardened code covering fusion, audit cryptography and the new API defences.
Findings and fixes are recorded in [docs/DECISIONS.md](docs/DECISIONS.md) #22 to #32. Highlights:

- Keyed audit chain, signed run manifests, an anchor log and an offline verifier (#23, #30).
- A Host allow-list, cross-origin write refusal, body caps and rate limits (#31).
- A decompression-bomb guard on video input (#24).
- Refusal of unsafe configs (#22).
- A station-wide false-detection budget across cameras (#27).
- Two fuzzer-found defects fixed: transitions not audited when only `blocks_dispatch` changes, and
  items in transit trusted as secured (#29).

Regression tests are in `tests/api/test_hardening_*.py`, `tests/audit/`, `tests/config/`,
`tests/fusion/test_review_round2.py` and `tests/fuzz/`.

---

## Configuration

The ride config is YAML, validated at startup against `RideConfig` (`backend/app/domain/models.py`).
Unknown keys are rejected. An invalid config **fails loudly**; the backend never falls back to defaults.
The loader also refuses unsafe policies, for example OPEN/PARTIAL/UNKNOWN as restraint pass states,
no gates, `blocking_postures` without STANDING and LEANING_OUT, unsecured locations listed as
approved, or thresholds outside safety bounds ([DECISIONS #21](docs/DECISIONS.md)).

**Safety-weakening toggles need an explicit opt-in** ([DECISIONS #22](docs/DECISIONS.md)). A config that
switches off a check, gate, stabilization, audit integrity or privacy is refused at startup unless
`CTD_ALLOW_UNSAFE_CONFIG=1` is set: `station_policy.operator_confirmation_required`,
`require_operator_visual_check` or `require_train_alignment` false; `seat_policy.belt_required` false,
`empty_seat_restraint_policy: PASS` or SLUMPED missing from `blocking_postures`;
`loose_articles.platform_objects_block` / `ambiguous_blocks` false or any class action other than HOLD;
`pass_stable_frames` / `clear_stable_frames` below 3; `fusion.require_all_cameras`, `audit.hash_chain` or
`privacy.face_blur` false. With the opt-in the config loads, the overrides are logged and listed in
`LoadedConfig.unsafe_overrides` (`app.config.unsafe_config_flags(cfg)`). The opt-in never relaxes the
hard bounds above. YAML files (ride configs and scenarios) over 1 MB or using anchors/aliases are refused.

| Key | Purpose (demo value) |
|---|---|
| `layout` | `cars` × `rows_per_car` × `seats_per_row` (3 × 2 × 2 = 12 seats, ids `C{car}-R{row}-S{seat}`) |
| `cameras[]` | Per camera: `seat_regions` polygons, `zones` (TRAIN, PLATFORM, STORAGE_BIN, RESTRICTED, EXIT_PATH, OPERATOR_STATION), `gates` |
| `primary_camera_simulator` / `primary_camera_video` | Which camera each mode evaluates (`sim_overhead` / `platform_cam_1`) |
| `seat_policy` | `restraint_pass_states` (CLOSED, LOCKED), `belt_required`, `empty_seat_restraint_policy` (PASS / **WARN** / HOLD), `blocking_postures`, `warning_postures` |
| `loose_articles` | `classes` (per-class HOLD/WARN/ALLOW), `approved_secured_locations`, `platform_objects_block`, `ambiguous_blocks`, `thresholds` (detect 0.25, immediate hold 0.75, escalate 3 frames, clear 8 frames, secured 0.7, association 140 px / ratio 0.8). `ride_intensity` is a label used in explanations; the behaviour comes from `classes` |
| `station_policy` | `gate_ids`, `require_operator_visual_check`, `operator_confirmation_required` (true; **false lets CLEAR reach READY without a human confirmation**, is refused unless `CTD_ALLOW_UNSAFE_CONFIG=1`, and the audit report then shows a warning banner), `require_train_alignment` |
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
CTD_ALLOW_WEBCAM=1 CTD_RIDE_CONFIG="$PWD/config/rides/webcam_bench.yaml" scripts/run_demo.sh    # 1 car x 1 row x 2 seats, webcam:0
# PowerShell: $env:CTD_ALLOW_WEBCAM = "1"; $env:CTD_RIDE_CONFIG = "$PWD\config\rides\webcam_bench.yaml"; scripts\run_demo.ps1
```

`config/rides/webcam_bench.yaml` is a two-chair bench for webcam experiments. Its simulator layout has
only two seats, so most scenarios and fault presets, which name seats such as C2-R1-S2, do not apply to it.

Other environment variables: `CTD_DETECTOR=yolox_s.onnx` (use the larger detector first), `CTD_DB_PATH` (default `data/ctd.sqlite3`), `CTD_AUTOSTART`,
`CTD_UPLOAD_DIR` (default `data/uploads`), `CTD_MODELS_DIR`, `CTD_SAMPLE_DATA_DIR`, and
`CTD_BACKEND` (Vite dev proxy target).

### Security notes (local demo, no authentication)

The API has **no authentication** by design: run it on loopback only (the scripts and the
docker-compose port mapping do). Because any web page you visit can still try to reach
`localhost`, the server limits what such a page can do ([DECISIONS #31](docs/DECISIONS.md)):

- **Host allow-list (DNS rebinding).** HTTP and WebSocket requests must be addressed to `localhost`,
  `127.0.0.1` or `[::1]` (any port); anything else gets `421 HOST_NOT_ALLOWED`. To open the dashboard
  under another name (e.g. a LAN host name behind your own authenticating proxy), list it in
  `CTD_ALLOWED_HOSTS` (comma-separated).
- **No cross-site writes.** POST/PUT/PATCH/DELETE (uploads included) with a foreign `Origin` or
  `Sec-Fetch-Site: cross-site` get `403 CROSS_ORIGIN_REFUSED`. Allowed origins: the page's own origin
  on an allowed host, plus `CTD_CORS_ORIGINS` (default the Vite dev server on :5173). JSON endpoints
  require `Content-Type: application/json` (`415 JSON_REQUIRED`).
- **Limits.** Request bodies are capped at 64 KiB (`413 REQUEST_TOO_LARGE`), except the streamed
  video upload (200 MB, plus the upload quota). Per-client rate limits cover writes, exports/reports,
  `/verify` and `/api/audit/integrity` (`deep=true` about once per 10 s); `CTD_RATE_LIMIT=0` turns
  them off. At most 16 WebSocket clients, 8 per address.
- **Run uvicorn with `--no-proxy-headers`** (all scripts and the Dockerfile do). Otherwise uvicorn
  trusts `X-Forwarded-For` from loopback peers, and a client could pick its own rate-limit identity.
  Requests that carry forwarding headers anyway share one rate-limit bucket.

---

## Model setup and licenses

Model weights are not committed.

```bash
# Mac and Linux shown. Windows: .venv\Scripts\python instead of .venv/bin/python
.venv/bin/python scripts/download_models.py           # YOLOX-Nano ONNX (~3.7 MB), needed for video mode
.venv/bin/python scripts/download_models.py --all     # + YOLOX-S ONNX (~36 MB) + MediaPipe pose lite (~5.8 MB)
.venv/bin/python scripts/download_models.py --check   # verify size + SHA-256 of what is present
```

Optional pose support (without it the bbox heuristic is used): `scripts/setup.sh --with-pose` or `scripts\setup.ps1 -WithPose`.
`run_bench` does this for you. By hand:

```bash
pip install --no-deps mediapipe && pip install absl-py flatbuffers matplotlib sounddevice
```

The `--no-deps` is deliberate, because MediaPipe's `opencv-contrib-python` dependency clashes with
`opencv-python-headless` (DECISIONS #4); the second command installs the runtime dependencies it
still needs.

| Model | Use | License of the code (for the weights, see below) |
|---|---|---|
| YOLOX-Nano ONNX (Megvii, release 0.1.1rc0) | Person and loose-article detection (default) | Apache-2.0 |
| YOLOX-S ONNX (Megvii) | Optional; used only if Nano is absent. Too slow for 10 Hz on CPU | Apache-2.0 |
| MediaPipe Pose Landmarker lite (Google) | Optional rider keypoints for posture | Apache-2.0 |
| Lap-bar, belt and phone classifiers | Trained by us, never committed. Without the file, a placeholder reports UNKNOWN (the phone check then uses the detector only) | see below |

**Not cleared for commercial use.** An open license on the code does not settle the weights or the photos they were trained on.
[docs/MODEL_CARD_licences.md](docs/MODEL_CARD_licences.md) lists every model and dataset, and marks most of the weights "ask a lawyer".
Do that before selling anything built on them.

**Why not Ultralytics YOLO:** it is AGPL-3.0, or requires a paid enterprise license, which would create
license risk for any future commercial use. The YOLOX and onnxruntime code is permissively licensed and runs
at about 14 ms per frame on CPU on an idle development machine (see CV_PIPELINE §5).

Without weights, the app still starts. Simulator mode is unaffected, and video mode reports a
`model.health` FAULT with setup instructions.

Each download is capped at the pinned size plus a small margin (1 %, at least 64 KiB) and aborted
early if the server sends or declares more.

> **`CTD_ALLOW_UNVERIFIED_MODELS=1` is a footgun: use it only with model files you produced
> yourself.** It lets the app load detector/pose files whose size or SHA-256 do not match the pinned
> table (reported with version `unverified`). Even then, **an ONNX model that uses external data
> (`data_location=EXTERNAL` / `external_data`, i.e. weights stored in a separate file the model
> names by path) is always refused**, verified or not, because loading it would make onnxruntime open
> whatever local path the model file points at. The same check applies to a trained
> `restraint_classifier.onnx`. Re-export such models with all weights embedded.

**Docker / dependency hardening (pen test):** the image installs Python packages from
`backend/requirements.lock` with `--require-hashes`, pins both base images by `@sha256` digest, and
`docker-compose.yml` runs the container with a read-only root filesystem (writable: the `/data`
volume and a 64 MB `/tmp` tmpfs), `mem_limit: 2g`, `pids_limit: 256`, `cap_drop: [ALL]` and
`no-new-privileges`. Model weights therefore have to be baked in at build time (`FETCH_MODELS=1`
or a populated `models/`). Regenerate the lock after changing `requirements.txt` (command in the
lock file header). Video sources above 4096 px on a side or ~8.8 MP are refused (camera FAILED,
SYSTEM_HEALTH FAULT) before decoding, see CV_PIPELINE.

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
  scenarios/         28 scenario YAMLs
frontend/            React + TypeScript + Vite dashboard (renders backend state only); src/**/*.test.ts(x)
                     (vitest), e2e/ (Playwright)
eval/                run_eval.py, lib/ (harness, metrics, report, cv_bench), labels/, reports/
scripts/             run_demo.{sh,ps1}, setup.{sh,ps1}, dev.sh, verify_all.{sh,ps1}, smoke_test.py,
                     download_models.py, delete_pictures.py, gen_demo_geometry.py
Makefile             setup / demo / dev / test / eval / smoke / lint / models / verify / clean
models/              downloaded weights (gitignored) + README with SHA-256s
sample_data/         synthetic_station.mp4 (drawn shapes, no people) + generator
docs/                architecture, decisions, CV pipeline, labeling guide, safety, evaluation, demo script
```

---

## Limitations

This is a demo, not a safety system. In short: there is no trained restraint model; the simulator's
confidences are synthetic; COCO has no hat or keys class; there is one camera and a simple IoU tracker;
video mode cannot verify restraints, belts, gates, the train or the operator gesture; face blur
misses people the detector misses; the API has no authentication; and **no real-world accuracy has
been measured**. The full
list, failure modes, and what a real pilot would require are in
[docs/SAFETY_AND_LIMITATIONS.md](docs/SAFETY_AND_LIMITATIONS.md).

## License

**No license has been chosen yet**, and the repository has no LICENSE file. Until one is added, no
rights to use, copy or distribute the code are granted. Third-party components keep their own
licenses: the YOLOX and MediaPipe code is Apache-2.0 (model weights are a separate question, see
[docs/MODEL_CARD_licences.md](docs/MODEL_CARD_licences.md)), and the npm and PyPI dependencies have their respective
licenses. Do not add theme-park footage or footage of identifiable members of the public to this
repository (see `sample_data/README.md`).
