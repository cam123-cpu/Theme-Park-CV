# ClearToDispatch: Demo script

**Showing the two-chair webcam demo? Use the bench script right below.** The rest of this page is for the simulator, which is
also your second backup if the webcam fails.

## Bench demo script (two chairs and a webcam)

**Before:** run `scripts/run_bench.sh`, load your seat map, and rehearse every row twice with the real chairs, light and people.
Check the background too: with a plain wall over more than about a third of the picture, the app can think the camera is covered. Hang a patterned
blanket or posters behind the chairs.
Everyone on camera has signed consent that also covers this: being shown live on a screen, the small pictures that the
demo saves on this laptop, and the backup clip.
Plug the laptop in. The demo page keeps its screen on while the page is in front, but a browser may stop doing that on a low
battery.
While the demo runs, `.venv/bin/python scripts/rehearse.py` in a second window walks you through rows 2 to 9, twice, and gives
each a verdict. Only **SHOW IT** means ready. It watches the bench demo, not the backup: if the bench demo runs on another
port, add `--port` and its number.
**Only show a row that worked in rehearsal.** The lap bar, belt and jacket rows need Cam's trained models.
Have a jacket or hoodie ready for each seat. It has to hide the whole bar and the whole belt.

**Showing it to people?** Press **Big picture**, next to the yellow banner. The picture and the two seats get larger, and the
station's own list makes room for them. How many things are still open stays on the screen. Press **Normal view** for the list.

**On a projector or an old screen**, is the right side cut off? The page needs a width of 1200 points. Zoom the browser out to
80% (Cmd and minus on a Mac, Ctrl and minus on Windows) until you see both seats and the **Normal view** button. Try it on
the real projector before the audience comes.

**No internet at the venue?** The demo runs without it. But start it once at home after every update (`git pull`): that
first start may have to download something.

**Film a backup clip, in case the webcam fails.** Do it after the last good rehearsal, with the same chairs, seats and light.
Stop the demo (only one program can use the webcam), then do rows 2 to 8 in front of the camera:
```bash
.venv/bin/python scripts/record.py backup --seconds 90
```
If the webcam fails on the day, stop the demo and run `scripts/run_bench.sh --clip backup`. The same AI reads the clip live, and
the screen says RECORDED CLIP. Say it too. Put only people in this clip who agree to be shown: the consent form of the filming
days says that those clips are not shown in public, so never use one of them here. No clip? Keep
`PORT=8010 scripts/run_demo.sh` running in another window: the simulator is the second backup.

**On demo day, before people come:** rehearse once more in the room itself, then run `.venv/bin/python scripts/demo_day.py`. It
tells you which rows to show, and what is still to do. For example, it says so when a model, the seat map or the app has changed
since you rehearsed. The day before, stop pulling new code and swapping models: every change means rehearsing again.

**After the demo:** press Ctrl+C in every window, then run `python3 scripts/delete_pictures.py`. It deletes the pictures that the
demo saved, and refuses while a copy of the app is still running. Then delete the backup clip, as the consent form promises. The
command names the file, normally `data/footage/backup.mp4`. Only this file, not the folder: the clips of the filming days are in
it too.

| # | Do | The seat should show | Say |
|---|---|---|---|
| 1 | Point at the yellow banner | BENCH DEMO: UNVALIDATED MODEL, NOT A SAFETY DECISION | "This is a prototype and a second pair of eyes. It never decides that a ride is safe." |
| 2 | One person sits down | Person in seat | "It works out who is in which seat." |
| 3 | Bar up, then halfway | Bar up, Bar halfway | "It spots a bar that is not down." |
| 4 | Bar down | Bar looks down | "It says *looks* down. The operator and the ride's own sensors still decide." |
| 5 | Belt off, then on | Belt off, Belt looks buckled | "Same for the belt." |
| 6 | Lay a jacket over the lap | Not sure for the bar, Belt not visible or Not sure for the belt | "It cannot see through a jacket, and it does not guess. Somebody has to look." |
| 7 | Hold up a phone, then put it away | Phone in hand, Phone seen, Phone seen a moment ago or Maybe a phone, then No phone detected | "Loose items matter on a ride." |
| 8 | Cover the camera | Can't see, on every line | "This is the important one. When it cannot see, it says so." |
| 9 | Uncover it | Readings come back | "Next step: a silent trial, where it only records what it would have said." |

Someone standing right in front of a chair also counts as "Person in seat", so keep the space in front clear.

If both seats say "Phone seen near the seats", the app saw the phone but outside the seat areas. Hold it in front of
you, not out to the side.

If a seat says "Bar looks down and locked", do not show the bar rows. These chairs have no lock, so the model would be
claiming something nobody can see. Tell Cam.

If a seat says "Bar looks down" or "Belt looks buckled" while the jacket hides it, the model is guessing. Leave row 6 out, and tell
Cam. The bar and belt rows before it then only show what it does in plain view, so do not claim more than that.

The big banner at the top never gives an all-clear here. That is correct: a webcam cannot see gates or the train.

**If they ask how accurate it is:** give the number from the model card and how many images it came from. You can add what the
screen itself said on our filmed clips: the last lines of `scripts/check_clips.py --day 3`, for example "right in 118 of 128
checks, dangerous in 3, on 22 clips from 2 setups". Dangerous means that it looked fine at some moment while it was not. Always
say the whole line, and everything it lists under NOT CHECKED. If there is no test on our own footage yet, say "we have not
measured that yet".

---

## Simulator scripts

There are two presenter scripts: a **3-minute** version (the core story) and a **7-minute** version
(the full tour). Both use exact UI labels and fault-preset labels. Preset ids come from
`backend/app/simulator/faults.py`; UI text comes from `frontend/src/components/`. Q&A prep is at the end.

**The framing never changes:** ClearToDispatch is a decision-support prototype with a **simulated**
interlock. It does not replace operators, manufacturer controls, restraint sensors, PLCs, inspections
or certification. Say this in the first 15 seconds and again at the close.

---

## Before you present

1. Start the app: `scripts/run_demo.ps1` (Windows) or `scripts/run_demo.sh`, then open
   http://localhost:8000. Use a browser window about **1440 px wide** (the e2e suite runs at
   1440×900). 1280 px works (the layout's minimum width); below 1500 px the footer hides its
   frame-age / processing / clients / events readouts.
2. Check that the top bar shows the station name ("Station A — Load") and a live state pill, and that
   the footer shows the pinned disclaimer **SIMULATED DISPATCH · DECISION SUPPORT ONLY · NOT A
   CERTIFIED SAFETY SYSTEM**. If the station line reads **Backend offline** and the control bar shows
   **Backend offline — retry**, the backend is not running.
3. Open the **Scenario** menu and pick **All clear** (`all_clear`). This starts a fresh run with a
   clean audit chain. Use **Reset** to replay the boarding from the start at any time.
4. Speed: **1×** for the core story. Switch to **0.5×** for the loose-article recheck so the audience
   can watch the 8-frame counter. Faults can be injected at any speed. Do not use **Pause** to "freeze
   a good moment": while paused, **Confirm all clear** and **Dispatch** are refused ("Paused — resume
   to dispatch").
5. For video mode: run `.venv/bin/python scripts/download_models.py` beforehand (Windows: `.venv\Scripts\python`),
   and open the **Video mode** menu
   once to confirm **Model available**.
6. Know the timing at 1×. A boarding cycle reaches CLEAR about 6.5 s after LOADING starts. A recovered
   check needs 5 stable frames (0.5 s), and a loose article needs 8 fresh frames (0.8 s). After
   Dispatch the cycle runs DISPATCHING 2 s, CYCLE RUNNING 8 s, UNLOADING 4 s, then LOADING again.

Screen regions referred to below: **top bar** (state pill, camera pill, fps / frame age / processing),
**control bar** (Scenario, Play/Pause, speed 0.5× / 1× / 2× / 4×, Reset, Inject fault, Clear faults,
Loose-article demo, Video mode, JSON / Report / chain badge), **station view** (overhead scene with
seats, gates, zones and object boxes; top-right HUD with the evidence-source badge, "Sim phase" and
the frame id), **seat grid** (one card per seat: Occ / Bar / Belt / Pose / Item), **decision panel**
(state banner, "Decision …" line, state reason, ranked blocking reasons, Confirm all clear, Dispatch
(simulated), loose-article and override actions), **audit timeline** (filters All / Checks / State /
Articles / Operator / System), the **footer** (stream status and the pinned disclaimer), and the
**evidence drawer**, which opens when you click a seat, a reason, an object or a check.

---

## 3-minute script

| Time | Click / action | What the audience sees | Talk track |
|---|---|---|---|
| 0:00 | (dashboard open, `all_clear` running) | Footer: SIMULATED DISPATCH · DECISION SUPPORT ONLY · NOT A CERTIFIED SAFETY SYSTEM | "This is ClearToDispatch, a second pair of eyes for the load station. It's a decision-support prototype. The dispatch button here is simulated and never touches a ride. The operator, the ride's own controls and the restraint sensors stay in charge." |
| 0:15 | **Reset** | State LOADING; the station-view HUD reads "Sim phase Boarding". Riders board and lap bars lock seat by seat. Seat cards show VERIFYING with a progress bar and "verifying k/5", then PASS, one after another | "One overhead camera, twelve seats. For each seat we check occupancy, lap bar, belt, posture and loose articles. A check only turns green after five stable frames in a row. One good frame is not enough." |
| 0:30 | (wait for the gates to close, about 6.5 s after Reset) | Banner **CHECKING**, "Decision CLEAR", state reason **All checks pass — awaiting operator confirmation**. Under the button: "All checks pass — confirm after your own visual check". HUD: "Sim phase Train in station" | "Everything is green, and it still won't dispatch. The system never clears a train on its own. The operator has to confirm after doing their own check." |
| 0:40 | **Confirm all clear** | State **READY**. **Dispatch (simulated)** becomes enabled | "Now the operator has confirmed, and only now can they dispatch." |
| 0:50 | **Inject fault** → **Raise lap bar C2-R1-S2** | Instant **HOLD** within one frame (100 ms). Seat C2-R1-S2 pulses for 2 s and is selected (the hold pulse; off under reduced-motion settings). Reason #1: **Lap bar open — C2-R1-S2**, "Lap bar OPEN on occupied seat C2-R1-S2 (confidence ~0.95)", with the action "Lower and lock the lap bar on C2-R1-S2, then recheck". Dispatch is disabled: "Dispatch refused: station is HOLD — 1 blocking reason" | "A rider lifts their lap bar. The station goes to HOLD on the next frame, the seat is highlighted, and the reason is in plain English with a recommended action. The operator's earlier confirmation is withdrawn automatically. Any non-clear result withdraws it." |
| 1:10 | Click reason #1 (or the seat card) | Evidence drawer: confidence, raw status, severity, blocks dispatch, rule, policy, stability, frame, source **SIMULATED GROUND TRUTH**, and the link **Replay evidence snapshot** ("frame N · when it went HOLD") | "Every decision carries its evidence: what was seen, how confident it was, which policy version applied, and a stored snapshot of the moment. The source badge tells you this one is simulated, not model output." |
| 1:25 | Close the drawer. **Clear faults** | Seat card VERIFYING ("verifying k/5"), then PASS. The banner line reads "Decision PENDING" while the seat re-verifies, then "Decision CLEAR"; state CHECKING, "All checks pass — awaiting operator confirmation" | "Fixing the lap bar doesn't snap back to green. The seat has to re-verify, and the operator has to confirm again." |
| 1:40 | **Confirm all clear** → **Dispatch (simulated)** | DISPATCHING → banner **ON CIRCUIT** (state pill CYCLE RUNNING; HUD "Sim phase Train on circuit"; the decision panel says "Train on circuit — checks resume when the train returns") → UNLOADING (14 s at 1× in total) → LOADING | "Simulated dispatch. The train cycles and comes back, and the next load is verified again from scratch: the visual check, the confirmation and any overrides from last cycle are all gone." (Tip: press **2×** during the cycle and **1×** when it returns.) |
| 2:00 | Once the returning train reaches CHECKING: **Confirm all clear** → READY, then **Inject fault** → **Phone in hand C2-R1-S2** (or **Loose-article demo** → **1 · Phone in hand C2-R1-S2**) | Phone bounding box in C2-R1-S2. Seat card red. **HOLD**: **Unsecured phone — C2-R1-S2**, "Unsecured phone associated with C2-R1-S2 (in hand, confidence ~0.9) — launch_coaster policy forbids loose phones" | "Loose articles are the other half. The system detects the phone, associates it with a specific rider's seat, and applies the ride's policy: on a launch coaster, no loose phones." |
| 2:20 | **Inject fault** → **Move phone to bin C2-R1-S2** | Phone moves to the storage bin. Track goes UNSECURED → SECURED, status RECHECK with a "Verifying clear: k/8" counter. Then CLEAR, "All checks pass — awaiting operator confirmation" | "Putting it in the bin doesn't instantly clear anything. It needs eight fresh frames confirming the phone is secured, and then a human confirms again." |
| 2:40 | Close | | "So the rules are: unknown is never safe, faults hold instantly, clearing takes stable evidence plus a human, and every step is audited. What this isn't: there's no trained restraint model, the simulator's confidences are synthetic, and we've measured no real-world accuracy. A real deployment would start in shadow mode next to existing controls, with the manufacturer involved. It wouldn't start here." |

---

## 7-minute script

### 1. Framing and baseline (0:00 to 1:15)

1. **Scenario** → **All clear** (fresh run). Say the framing line.
2. **Reset**. Point at the station view: three cars of two rows each, air gates G1–G6 along the load
   platform, storage bins along the bottom edge, the restricted dispatch envelope on the track ahead
   of the train, and the operator panel at bottom right.
3. While the riders board, point at the seat grid: cards move from VERIFYING (k/5) to PASS one by one.
   *"Green has to be earned with five consecutive stable frames. Red is immediate."*
4. Gates close, the operator does the visual check, and the banner reads **All checks pass — awaiting
   operator confirmation**. Point at **Dispatch (simulated)**, which is disabled with the reason
   "Dispatch refused: operator has not confirmed the all-clear".
5. **Confirm all clear**. The state goes to **READY**. *"Two independent things: every vision check is
   clear, and a human has confirmed. READY needs both."*

### 2. Critical restraint fault (1:15 to 2:15)

1. **Inject fault** → **Raise lap bar C2-R1-S2**.
2. HOLD on the next frame. Seat C2-R1-S2 is highlighted, and reason #1 reads **Lap bar open — C2-R1-S2**
   with "Lower and lock the lap bar on C2-R1-S2, then recheck". Dispatch is disabled ("Dispatch refused:
   station is HOLD — 1 blocking reason"), and the timeline shows the confirmation being revoked.
3. Click the reason to open the evidence drawer. Show the confidence, the **SIMULATED GROUND TRUTH**
   source badge, the policy version, the frame and **Replay evidence snapshot**. Close it.
4. Optional: **Acknowledge (audit only)**. *"Acknowledging records that the operator saw the hold. It
   does not clear anything."*
5. **Clear faults**. C2-R1-S2 shows VERIFYING 1/5 … 5/5, then PASS. The state returns to CHECKING, not
   READY. **Confirm all clear** → READY → **Dispatch (simulated)**.
6. DISPATCHING → CYCLE RUNNING → UNLOADING → LOADING. *"During the cycle the evaluator's output is
   ignored. When the train returns, it starts again from LOADING. The operator's visual check,
   the confirmation and any overrides from last cycle are cleared, so everything has to be verified again."*

### 3. Loose-article sequence (2:15 to 4:15)

Set speed to **0.5×** for this section.

1. Reach READY: wait for CHECKING, then **Confirm all clear**.
2. **Inject fault** → **Phone in hand C2-R1-S2** (or **Loose-article demo** → **1 · Phone in hand
   C2-R1-S2**).
   - The station view shows a box around the phone with class and confidence ("PHONE 0.92").
   - The C2-R1-S2 seat card turns red and its **Item** row reads "PHONE · loose". The association is
     shown as text: the seat id in the loose-article row of the decision panel and the
     **Association** / **Rider track** fields in the evidence drawer. The scene draws a leader line
     from the box to its label, not an object-to-rider line.
   - HOLD reason: **Unsecured phone — C2-R1-S2**, "Unsecured phone associated with C2-R1-S2 (in hand,
     confidence ~0.9) — launch_coaster policy forbids loose phones".
   - *"It's not just 'phone detected'. It's this phone, this rider, this seat, this policy."*
3. **Inject fault** → **Move phone to bin C2-R1-S2** (or **Loose-article demo** → **2 · Move phone to bin**).
   - While the phone moves across the platform, the reason can briefly change to **Object: phone on
     platform** (an unattributed object). That is correct fail-safe behaviour and worth pointing out:
     *"While it's in transit nobody owns it, so it still holds."*
   - In the bin, the track shows **SECURED** with status **RECHECK** and a "Verifying clear: k/8"
     counter.
   - After 8 fresh frames the decision is CLEAR, but the state is **CHECKING**, not READY: the HOLD
     withdrew the earlier confirmation. **Confirm all clear** → READY.
4. **Loose-article demo** → **3 · Hat C1-R2-S1 + bag lap C3-R1-S2**. This injects the presets **Hat on
   head C1-R2-S1** and **Bag on lap C3-R1-S2**, which you can also pick one by one from **Inject fault**.
   - Two red seats and two ranked reasons (**Unsecured hat — C1-R2-S1**, **Unsecured bag — C3-R1-S2**).
     *"Multiple holds are listed in priority order, so the operator knows where to walk first."*
5. Resolve with the operator actions in the decision panel. The panel acts on the selected article:
   click a seat card or the object's box first.
   - Click seat **C1-R2-S1**, then **Guest secured item**. The simulator moves the hat to the bin. The
     track goes RECHECK and clears after 8 fresh frames. *(While it moves, a reason naming the
     neighbouring seat or "hat on platform" can flash for a moment. That is fail-safe.)*
   - Click seat **C3-R1-S2**, then **Operator removed item**. The bag disappears ("item no longer
     detected; operator reported operator removed the item") and the track clears after 8 frames.
   - Show the workflow for a false alarm: **Inject fault** → **Bottle at feet C1-R1-S2**, click seat
     C1-R1-S2, then **False detection…**. The **Confirm false detection** dialog requires a reason; type
     one, for example "Checked in person: reflection on the floor, no bottle". The track resolves as
     operator-confirmed. *"The system accepts the operator's judgement here, but it keeps the evidence,
     records who said what and why, allows at most three of these per cycle on confident holds, and
     forgets the suppression at the next cycle."*
6. Open the evidence drawer on one article (click its box or the track id in the decision panel).
   Show **Secured**, **Location**, **Association**, **Clear streak**, **Confidence history**, **What
   clears it**, and the **Transition history** table.
7. In the **Audit timeline**, filter **Articles**, then **Operator**. Show the accepted actions (Guest
   secured item / Operator removed item / False detection confirmed with its reason) and any rejected
   ones. Click an event with the replay icon: the banner reads "REPLAY — frame N @ time — not live",
   with **Prev** / **Next**. Then **Exit replay** (or Esc).
8. Set speed back to **1×**.

### 4. Audit export (4:15 to 4:45)

1. In the control bar, point at the chain badge (**CHAIN VERIFIED · N**; it would read CHAIN BROKEN
   on a tampered chain and CHAIN NOT VERIFIED (disabled) if hashing were turned off in the config). *"Every event is SHA-256
   chained to the one before it. Edit one row and verification fails at that exact event."*
2. Click **JSON**: the full export of events, evidence references, config hash and policy version.
3. Click **Report**: a self-contained, printable HTML report with the run summary, decision timeline,
   holds and faults with reasons, operator actions (overrides highlighted, rejections listed), loose-
   article history, system health, check transitions, chain verification and limitations, with the
   disclaimer at the top.
4. (Optional, for engineers) `GET /api/runs/{id}/verify` returns `{ok, status, first_bad_seq,
   event_count, problems, gaps, ...}`. While the run is live it is checked against the in-memory
   tail; an ended run must end with RUN_ENDED.

### 5. System faults: camera stale, occlusion, override (4:45 to 5:50)

1. **Inject fault** → **Freeze camera**. The state goes to **FAULT**: **Camera fault — sim_overhead**,
   "camera reports STALE (frame frozen (identical frames))". *"A frozen camera is the most dangerous
   failure, because the last picture looked fine. The system won't evaluate old frames as if they
   were current. In video mode a feed that stops delivering frames goes stale after 500 ms."*
2. **Clear faults**. The camera check re-verifies (5 frames), the state goes to CHECKING, and the
   operator would have to confirm again. If the freeze interrupted the operator's visual-check
   gesture, `operator.visual_check` stays UNKNOWN ("Operator visual check not observed"); use
   **Inject fault** → **Operator performs visual check** to have the simulated operator repeat it.
3. **Inject fault** → **Occlude seat C1-R1-S2**. HOLD: **Occupancy not verified — C1-R1-S2**,
   "Occupancy of C1-R1-S2 unknown: view of C1-R1-S2 is 60% blocked (limit 35%)". The restraint, belt,
   posture and loose-article checks on that seat are UNKNOWN too ("cannot be judged: occupancy not
   confirmed").
4. Override. The **OVERRIDE** row lists the blocking UNKNOWN checks; the backend decides which ones
   can actually be overridden. Choose `seat.C1-R1-S2.occupancy`, click **OVERRIDE…**, type a reason of
   at least 8 characters ("Walked to C1-R1-S2, rider seated"), then **Submit override**. That check
   shows **OVERRIDDEN** (source OPERATOR CONFIRMED).
5. Now try `seat.C1-R1-S2.restraint`. It is refused: "Override refused by backend: Override refused:
   seat.C1-R1-S2.restraint reads lap bar UNKNOWN: only a low-confidence secured reading can be
   overridden". The belt, posture and loose-article checks are refused the same way. The station
   **still holds**. *"An override can vouch for degraded evidence of a safe state. It can't invent
   evidence the camera never had."*
   - What override **does**: it lets a human assert one specific UNKNOWN check whose reading is a
     safe value at reduced confidence (for example a CLOSED gate or LOCKED lap bar read at 0.7, or an
     occluded seat's occupancy), with a typed reason, recorded in the audit trail. At most 2 per load
     cycle. It is withdrawn when the reading changes or degrades, and at the next cycle.
   - What override **does not do**: it cannot touch a HOLD or a FAULT (an open lap bar, an open gate,
     a stale camera), a low-confidence hazard reading ("Possible open lap bar …"), a value the camera
     never observed, the operator's visual check, the restricted zone, loose articles, or camera and
     model checks. It is never shown as a vision pass, and it does not skip **Confirm all clear**.
6. **Clear faults**.

### 6. Video mode honesty (5:50 to 6:30)

1. **Video mode** → check **MODEL STATUS** (**Model available**). Under **SAMPLE CLIP**, choose
   `synthetic_station`, then **Start**.
2. The station view shows the annotated stream with the **MODEL INFERENCE** watermark and the
   privacy note (with the detector loaded: "head-region blur: N regions (detected persons only;
   undetected people are NOT blurred)"). The state is LOADING. Click **Begin checks** in the decision
   panel.
3. The station goes to HOLD and stays there, with dozens of blocking reasons. The top reason is
   usually **Train position not verified** ("Train alignment not observed by this camera — cannot
   verify"), followed by **Occupancy not verified — C1-R1-S1** ("Seat C1-R1-S1 reads empty but
   confidence 0.60 is below 0.70") and **Lap bar not verified — C1-R1-S1**. The drawn circles
   occasionally produce a genuine false "sports ball" detection, which holds as an unknown handheld.
   Say why:
   - The restraint check uses a **placeholder** that always reports UNKNOWN. No trained restraint model
     exists, so video mode can never claim a lap bar is closed.
   - Belts, gates, train alignment and the operator gesture have no model at all, so they are UNKNOWN.
     Eight of the twelve seats are not covered by this camera.
   - These checks still carry the **MODEL INFERENCE** badge, because they come from the video frame.
     The explanation is what matters: "not observed by this camera — cannot verify".
   - The synthetic clip contains drawn shapes, not people. The detector correctly finds no one, and a
     seat with no detected person is reported UNKNOWN rather than "empty".
   - None of the unobserved checks can be overridden, so no sequence of overrides reaches CLEAR.
   - *"This mode is here to show real inference, real camera-health monitoring and real face obscuring,
     and to show that it fails safe. It's designed to be unable to clear a train."*
4. Click **Simulator mode** to go back.

### 7. Close (6:30 to 7:00)

*"To recap: unknown is never safe; critical faults hold within one frame; clearing takes stable,
fresh evidence and then a human confirmation; overrides are narrow, reasoned and audited; and the
audit chain is tamper-evident. Now what this isn't. It isn't a safety system. There's no trained
restraint model. The simulator's confidences are synthetic. COCO can't see hats or keys. It's one
camera with a simple tracker. And we've measured no real-world accuracy. The path to a pilot is
hazard analysis, shadow mode next to the existing controls, labelled data from the actual station,
independent validation, and the ride manufacturer at the table. The details are in
SAFETY_AND_LIMITATIONS.md."*

---

## Known demo caveats

- The **Loose-article demo** buttons inject the same backend presets as **Inject fault**. A step is
  disabled ("unavailable") if the backend does not offer its preset.
- Moving an article (to the bin or by **Guest secured item**) animates it across the scene. For about
  half a second the reason can name a neighbouring seat or "on platform". The station holds the whole
  time.
- Picking a scenario from the **Scenario** menu starts a **new run**, with a new run id and a new
  audit chain. **Reset** restarts the same run's scenario and logs the reset.
- After any HOLD or FAULT, READY never returns by itself. The operator must press **Confirm all clear**
  again. This is intended.
- Right after **Inject fault** or **Clear faults**, Confirm and Dispatch are refused until a fresh
  frame has been evaluated ("Evaluation out of date (...) — wait for a fresh frame"). At 1× this is a
  fraction of a second.
- **Pause** refuses Confirm and Dispatch ("Paused — resume to dispatch"). Resume before confirming.
- If a camera fault (freeze, failure, dim lights) overlaps the operator's visual-check gesture
  (about 6.0–7.2 s into the cycle), `operator.visual_check` stays UNKNOWN after **Clear faults**.
  Use **Inject fault** → **Operator performs visual check** (`operator_recheck`), or let the next
  cycle start. The same applies after clearing **Operator skips visual check**.
- `empty_seat_restraint_open` shows the empty seat's card as **EMPTY** (muted, "restraint open"):
  a non-blocking warning, not a pass.
- Confidence numbers vary slightly between runs (seeded noise). Say "about 0.9", not an exact figure.
- Overrides are capped at 2 per load cycle and false detections at 3 per cycle on confident holds.
  If you rehearse those steps repeatedly, dispatch a cycle (or pick the scenario again) to reset
  the counts.
- Never answer "how accurate is it?" with a simulator number. Simulator results measure decision logic only.

---

## Q&A prep

### Operations leaders

**Q: Will this slow down dispatch?**
A: In the simulator, a fully loaded train reaches CLEAR about half a second after the last condition
is met (five stable frames at 10 Hz). Loose-article clears take 0.8 s. What we haven't measured is
throughput on a real station, false-hold rates on real footage, or how often operators would be
interrupted. That is exactly what a shadow-mode pilot measures before anyone relies on it.

**Q: Does this replace the second operator or the restraint check walk?**
A: No. It's designed as an additional, independent check. The operator still walks the train and
gives the visual-check signal, and READY requires the operator's own confirmation as well.

**Q: What happens when it's wrong and holds a good train?**
A: The operator sees why it's holding and what would clear it. They resolve the article (secured,
removed, or false detection with a reason) or override a narrow UNKNOWN check with a reason (at most
two per cycle). Every
one of those actions is audited. A real deployment would need a measured false-hold rate before
anyone decides whether it's acceptable.

**Q: Can operators just override everything to keep the line moving?**
A: No. Overrides only apply to UNKNOWN checks whose underlying reading is a safe value at reduced
confidence, one check at a time, each with a typed reason, and at most two per load cycle. They can't
touch a confirmed or possible hazard (an open lap bar, an open gate, a person in the envelope), a
value the camera never saw, the operator's own visual check, loose articles, or a camera or model
fault. False detections are capped at three per cycle on confident holds. Every override is in the
audit report, so supervisors can review the patterns.

**Q: What about guest privacy?**
A: No facial recognition and no identities. In video mode, the head of every detected
person is blurred before a picture is shown or stored. A person the detector misses is not blurred. The system tracks "a person in seat C2-R1-S2", not who they are.

### CV / ML engineers

**Q: What models are actually running?**
A: In video mode: YOLOX-Nano (Apache-2.0) through onnxruntime on CPU, about 14 ms per frame on an idle
dev machine; a greedy IoU tracker; and MediaPipe Pose if installed (Apache-2.0), otherwise a bbox
heuristic. Posture rules are unevaluated, so their confidence is capped at 0.6 and can never pass a
posture check on its own. There is no restraint model; it's a placeholder that always returns UNKNOWN. The simulator
runs no model at all, and its output is labelled SIMULATED_GROUND_TRUTH.

**Q: What's your accuracy?**
A: We make no real-world accuracy claim. The eval harness measures the decision logic against
simulator ground truth: scenario pass/fail, false clears, latency. It doesn't measure vision accuracy.
EVALUATION.md describes the protocol for real labelled video, but we haven't run it.

**Q: COCO doesn't have hats or keys.**
A: Correct. The simulator covers those classes. In video mode, hats, keys, sunglasses, cameras and
clothing aren't detectable with COCO weights. You'd need a fine-tuned detector on station footage.
DATA_LABELING_GUIDE.md specifies how to label it.

**Q: Why not Ultralytics YOLOv8/11?**
A: AGPL-3.0, or a paid enterprise license. YOLOX is Apache-2.0, and that's good enough for a demo.

**Q: How does association work, and what about two riders reaching for the same object?**
A: Association needs direct evidence: seat-polygon overlap, overlap with the rider's box, or a wrist
nearby. Distance alone never associates. Every occupied seat scoring within 80 % of the best becomes
a candidate, the association is ambiguous, and every candidate seat holds (scenario
`ambiguous_seat_association`).

**Q: Isn't an IoU tracker fragile?**
A: Yes. Fast motion and long occlusions create new track ids. Because blocking tracks never expire and
clearing needs eight fresh confirming frames, an id switch tends to cause a longer hold rather than a
false clear. A real system would need a stronger tracker and measured id-switch rates.

**Q: How do you handle a frozen or dropped feed?**
A: When there's no new frame, the last observation is re-evaluated with the current time, so the
freshness rule fires after 500 ms. A camera reporting STALE or FAILED faults immediately. Re-evaluating
the same frame never advances a stability counter or a clear counter, and neither does any frame that
fails the freshness, image-quality or model-health checks.

### Safety engineers

**Q: Is this a safety function? What SIL/PL?**
A: No. It has no safety integrity level and is not designed to any functional-safety standard. The
interlock is simulated. Any real use would start with a hazard analysis, and the function would most
likely stay advisory (non-safety-rated) alongside certified controls.

**Q: What's the failure mode if the software crashes?**
A: If the evaluator throws, the runtime substitutes a FAULT result (`system.evaluator`), which
withdraws the operator confirmation. Other runtime, audit-write or database failures force FAULT via
`system.runtime`. If the loose-article engine fails, every article check becomes
UNKNOWN. If the model is missing, `model.health` is FAULT. Dispatch is refused if the last evaluation
is older than the stale timeout. But this is fail-safe *software design* in a prototype. It isn't
verified safety software, and a crashed process can't refuse anything. That's why it can't be the
interlock.

**Q: Can it ever show CLEAR when a hazard is present?**
A: In the simulator, the harness counts frames where a ground-truth hazard is present while the
station is CLEAR or READY, and frames where dispatch would have been possible. On the current run
(33 scenarios × 3 seeds plus the 20-preset sweep) both are zero; see EVALUATION.md §5. By design, a
pending low-confidence article can coexist with a CLEAR decision for a couple of frames, but it keeps
the state out of READY and refuses Confirm and Dispatch. On real video we have no such measurement.

**Q: Why does an empty seat with an open restraint pass?**
A: That's a configurable policy (`empty_seat_restraint_policy`). The demo default is a non-blocking
WARN, and only for a confidently empty seat with a confident restraint reading. Many parks require every restraint closed, and setting it to HOLD enforces that. It's flagged
for review in DECISIONS #10.

**Q: What does the override actually assert, and for how long?**
A: The operator asserts that one specific UNKNOWN check is fine, with a reason of at least 8
characters. It lasts until the end of the cycle, and is withdrawn earlier if the raw status changes,
the observed evidence changes, or the evidence degrades. One honest limitation: a change that stays
completely hidden behind an occluder doesn't change what the camera reports, so the override would
still be displayed. That's why overrides are narrow, capped at two per cycle, audited, and intended
for cases where the operator has physically verified the check.

**Q: Can the confirmation step be turned off?**
A: Yes, `station_policy.operator_confirmation_required: false` exists for experimentation, and then a
CLEAR goes straight to READY. Both shipped configs keep it on, and the audit export and HTML report
put a "confirmation DISABLED" banner on any run where it was off. Don't demo with it off.

**Q: Which standards would apply?**
A: As context, not as a compliance claim: ISO 12100 for risk assessment, IEC 61508 and its derivatives
if any safety function were ever claimed, and the ASTM F24 amusement-ride standards (for example
F2291, F770) for ride design and operation. Local jurisdiction requirements and the manufacturer's
own requirements apply too. See SAFETY_AND_LIMITATIONS.md.
