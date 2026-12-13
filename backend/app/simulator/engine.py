"""SimulatorSource: deterministic FrameSource for the simulated station.

* ``step()`` advances exactly ``DT = 0.1`` s of sim time and returns one
  :class:`SourceFrame` (observation + SceneRender + GroundTruth + events).
  Without a prior ``next_frame`` call, frame timestamps equal sim time, so
  tests can evaluate with ``now = source.sim_time``.
* ``next_frame(now)`` keeps sim time in step with the run clock: the first call
  pins ``start_time = now``; later calls step until ``sim_time`` catches up with
  ``now - start_time`` (at most ``MAX_CATCHUP_STEPS`` per call; larger debts are
  dropped by moving ``start_time``) and return the latest frame.
* Frozen / failed camera: the last fresh observation is re-emitted with the
  same ``frame_id`` and ``frame_timestamp`` (health STALE / FAILED) while sim
  time advances, so the evaluator's freshness rule FAULTs. Use
  ``now = source.sim_time`` (not the observation timestamp) when evaluating.
* ``on_station_state`` animates dispatch (train departs +x), return, unload,
  and on LOADING starts a new boarding cycle (scenario initial + timeline
  replayed relative to the cycle start, cycle index mixed into the seed).
  Faults injected through ``apply_control`` do not survive a new cycle, except
  ``operator_skip_check`` (persists until ``clear_faults``).
* ``apply_control`` command types: inject, command, clear_faults,
  load_scenario, resolve_article. Returns ``{"ok", "message", "fault_id"?}``.
* Multi-camera (``config.simulator_cameras`` with more than one camera, and the
  source built on the primary simulator camera): every frame also carries
  ``extra_observations`` (camera id -> observation) for the other cameras, and
  the scene carries ``camera_views``. Each extra camera has its own frame counter,
  RNG (seeded from seed, cycle and camera id) and freeze/fail state; the primary
  observation is computed exactly as in single-camera mode.
"""

from __future__ import annotations

import random
from typing import Any

from app.domain.interfaces import SourceFrame
from app.domain.models import (
    ArticleLocation,
    FrameObservation,
    GroundTruth,
    OperatorActionType,
    RideConfig,
    RunMode,
    ScenarioDefinition,
    SceneRender,
    SecuredState,
    StationState,
)

from .actions import ActionError, apply_action, clear_all, describe, validate_action
from .entities import DT
from .faults import PRESETS_BY_ID
from .observe import SOURCE_VERSION, View, build_observation, degrade_health
from .scenarios import load_scenarios
from .scene import build_camera_views, build_scene
from .world import World

MAX_CATCHUP_STEPS = 20
_CYCLE_STATES = (StationState.DISPATCHING, StationState.CYCLE_RUNNING, StationState.UNLOADING)


class SimulatorSource:
    mode: RunMode = RunMode.SIMULATOR
    source_version: str = SOURCE_VERSION
    DT: float = DT

    def __init__(
        self,
        config: RideConfig,
        scenario_id: str,
        seed: int | None = None,
        scenarios: dict[str, ScenarioDefinition] | None = None,
        camera_id: str | None = None,
    ) -> None:
        self.config = config
        self.scenarios = scenarios if scenarios is not None else load_scenarios()
        self.camera = config.camera(camera_id or config.primary_camera_simulator)
        sim_ids = config.simulator_camera_ids()
        multi = self.camera.camera_id == config.primary_camera_simulator and len(sim_ids) > 1
        self.extra_cameras = [config.camera(c) for c in sim_ids[1:]] if multi else []
        self._seed_override = seed
        self._frame_id = 0
        self._start_time: float | None = None
        self._pending_events: list[dict[str, Any]] = []
        if scenario_id not in self.scenarios:
            raise KeyError(f"unknown scenario {scenario_id!r}")
        self._load(scenario_id)

    # ---------------------------------------------------------------- setup
    def _load(self, scenario_id: str) -> None:
        self._scenario = self.scenarios[scenario_id]
        self.seed = self._seed_override if self._seed_override is not None else self._scenario.seed
        self.world = World(self.config, self.camera, tuple(c.camera_id for c in self.extra_cameras))
        self.cycle = 0
        self._last_frame: SourceFrame | None = None
        self._last_fresh: tuple[FrameObservation, SceneRender] | None = None
        self._extra_last: dict[str, FrameObservation] = {}
        self._extra_frame_ids: dict[str, int] = {c.camera_id: 0 for c in self.extra_cameras}
        self._last_state: StationState | None = None
        self._begin_cycle()

    def _begin_cycle(self) -> None:
        self.world.reset_cycle(self._scenario.initial, self.seed, self.cycle)
        self._rng = random.Random(self.seed * 31 + self.cycle)
        self._extra_rngs = {c.camera_id: random.Random(f"{self.seed}:{self.cycle}:{c.camera_id}")
                            for c in self.extra_cameras}
        self._extra_frozen: dict[str, FrameObservation] = {}
        self._timeline = sorted(self._scenario.timeline, key=lambda e: e.t)
        self._tl_idx = 0
        self._frozen: tuple[FrameObservation, SceneRender] | None = None

    # ----------------------------------------------------------- properties
    @property
    def scenario(self) -> ScenarioDefinition:
        return self._scenario

    @property
    def sim_time(self) -> float:
        """Run-clock time of the simulation (start_time + sim seconds)."""
        return round((self._start_time or 0.0) + self.world.t, 6)

    @property
    def active_faults(self) -> list[str]:
        return list(self.world.faults.values())

    @property
    def phase(self) -> str:
        return self.world.phase

    @property
    def last_frame(self) -> SourceFrame | None:
        return self._last_frame

    # ---------------------------------------------------------------- frames
    def step(self) -> SourceFrame:
        self.world.tick(DT)
        self._fire_timeline()
        ts = self.sim_time
        cam = self.world.cam
        if cam.frozen or cam.failed:
            if self._frozen is None:
                self._frozen = self._last_fresh or self._fresh(ts)
            obs = degrade_health(self._frozen[0], self.world)
            scene = self._frozen[1].model_copy(update={"camera_frozen": True})
        else:
            self._frozen = None
            obs, scene = self._fresh(ts)
        extra = self._extra_observations(ts)
        if self.extra_cameras:
            scene = scene.model_copy(update={"camera_views": build_camera_views(self.world, self.extra_cameras)})
        events, self._pending_events = self._pending_events, []
        frame = SourceFrame(observation=obs, scene=scene, ground_truth=self._ground_truth(), events=events,
                            extra_observations=extra)
        self._last_frame = frame
        return frame

    def _extra_observations(self, ts: float) -> dict[str, FrameObservation]:
        out: dict[str, FrameObservation] = {}
        for cam in self.extra_cameras:
            cid = cam.camera_id
            state = self.world.cam_state(cid)
            if state.frozen or state.failed:
                if cid not in self._extra_frozen:
                    self._extra_frozen[cid] = self._extra_last.get(cid) or self._fresh_extra(cam, state, ts)
                out[cid] = degrade_health(self._extra_frozen[cid], self.world, state)
            else:
                self._extra_frozen.pop(cid, None)
                out[cid] = self._fresh_extra(cam, state, ts)
        return out

    def _fresh_extra(self, cam, state, ts: float) -> FrameObservation:  # noqa: ANN001
        cid = cam.camera_id
        self._extra_frame_ids[cid] += 1
        view = View(cam, state, cam.station_transform)
        obs = build_observation(self.world, self._extra_rngs[cid], self._extra_frame_ids[cid], ts, view)
        self._extra_last[cid] = obs
        return obs

    def _fresh(self, ts: float) -> tuple[FrameObservation, SceneRender]:
        self._frame_id += 1
        obs = build_observation(self.world, self._rng, self._frame_id, ts)
        scene = build_scene(self.world)
        self._last_fresh = (obs, scene)
        return self._last_fresh

    def next_frame(self, now: float) -> SourceFrame | None:
        if self._start_time is None:
            self._start_time = now - self.world.t
        target = now - self._start_time
        steps = 0
        # Events from every intermediate step must reach the caller (scripted operator
        # actions, fault notes); otherwise catch-up at speed > 1x would drop them.
        merged: list = []
        while self.world.t + DT <= target + 1e-6 and steps < MAX_CATCHUP_STEPS:
            frame = self.step()
            merged.extend(frame.events)
            steps += 1
        if steps > 1 and self._last_frame is not None:
            self._last_frame.events = merged
        if self.world.t + DT <= target + 1e-6:  # still far behind: drop the debt
            self._start_time = now - self.world.t
        if self._last_frame is None:
            self.step()
        return self._last_frame

    def _ground_truth(self) -> GroundTruth:
        w = self.world
        seat_truth = {
            sid: {
                "occupancy": "OCCUPIED" if r.seated else "EMPTY",
                "restraint": r.restraint.value,
                "belt": r.belt.value,
                "posture": r.posture.value if r.seated else "UNKNOWN",
            }
            for sid, r in w.riders.items()
        }
        article_seats: dict[str, str | None] = {oid: owner for oid, owner in w.removed.items()}
        states: dict[str, SecuredState] = {oid: SecuredState.OPERATOR_REMOVED for oid in w.removed}
        for oid, art in w.articles.items():
            article_seats[oid] = art.owner
            states[oid] = SecuredState(w.article_state(art))
        return GroundTruth(
            scenario_id=self._scenario.scenario_id,
            t=round(w.t, 6),
            seat_truth=seat_truth,
            article_seats=article_seats,
            article_states=states,
            active_faults=self.active_faults,
        )

    # -------------------------------------------------------------- actions
    def _fire_timeline(self) -> None:
        ct = self.world.cycle_t
        while self._tl_idx < len(self._timeline) and self._timeline[self._tl_idx].t <= ct + 1e-6:
            ev = self._timeline[self._tl_idx]
            self._tl_idx += 1
            self._run_action(ev.action, dict(ev.params), None, "scenario")

    def _run_action(self, action: str, params: dict[str, Any], label: str | None, origin: str) -> dict[str, Any]:
        t = round(self.world.t, 6)
        if action == "operator_action":
            try:
                validate_action(action, params)
            except ValueError as exc:
                return {"ok": False, "message": str(exc)}
            self._pending_events.append({
                "kind": "operator_action",
                "action_type": OperatorActionType(params["action_type"]).value,
                "target_object_id": params.get("target_object_id"),
                "reason": params.get("reason"),
                "t": t,
                "origin": origin,
            })
            return {"ok": True, "message": f"operator action {params['action_type']} emitted"}
        try:
            message = apply_action(self.world, action, params, label)
        except ActionError as exc:
            self._pending_events.append({"kind": "action_rejected", "action": action, "params": params,
                                         "message": str(exc), "t": t, "origin": origin})
            return {"ok": False, "message": str(exc)}
        kind = "scenario_event" if origin == "scenario" else "fault_injected"
        self._pending_events.append({"kind": kind, "action": action, "params": params,
                                     "message": message, "t": t, "origin": origin})
        return {"ok": True, "message": message}

    def apply_control(self, command: dict[str, Any], now: float) -> dict[str, Any]:
        ctype = command.get("type")
        if ctype == "inject":
            preset = PRESETS_BY_ID.get(str(command.get("preset_id")))
            if preset is None:
                return {"ok": False, "message": f"unknown fault preset {command.get('preset_id')!r}"}
            cmd = preset["command"]
            res = self._run_action(cmd["action"], dict(cmd["params"]), preset["id"], "inject")
            if res["ok"]:
                res["fault_id"] = preset["id"]
                if cmd["action"] == "operator_skip_check":
                    self.world.persist_skip = True
            return res
        if ctype == "command":
            action = str(command.get("action", ""))
            params = dict(command.get("params") or {})
            label = describe(action, params)
            res = self._run_action(action, params, label, "command")
            if res["ok"] and label in self.world.faults.values():
                res["fault_id"] = label
            return res
        if ctype == "clear_faults":
            n = clear_all(self.world)
            self._pending_events.append({"kind": "faults_cleared", "count": n, "t": round(self.world.t, 6)})
            return {"ok": True, "message": f"cleared {n} fault(s)"}
        if ctype == "load_scenario":
            sid = str(command.get("scenario_id"))
            if sid not in self.scenarios:
                return {"ok": False, "message": f"unknown scenario {sid!r}"}
            self._load(sid)
            if self._start_time is not None:
                self._start_time = now
            self._pending_events.append({"kind": "scenario_loaded", "scenario_id": sid, "t": 0.0})
            return {"ok": True, "message": f"loaded scenario {sid}"}
        if ctype == "resolve_article":
            return self._resolve_article(str(command.get("object_id")), str(command.get("resolution")))
        return {"ok": False, "message": f"unknown control type {ctype!r}"}

    def _resolve_article(self, object_id: str, resolution: str) -> dict[str, Any]:
        art = self.world.articles.get(object_id)
        if art is None or art.removing:
            return {"ok": False, "message": f"unknown article {object_id!r}"}
        if resolution == "secured":
            self.world.move_article(art, ArticleLocation.STORAGE_BIN)
        elif resolution == "removed":
            self.world.remove_article_to_operator(art)
        else:
            return {"ok": False, "message": f"unknown resolution {resolution!r}"}
        self.world.faults.pop(f"article:{object_id}", None)
        self._pending_events.append({"kind": "article_resolved", "object_id": object_id,
                                     "resolution": resolution, "t": round(self.world.t, 6)})
        return {"ok": True, "message": f"article {object_id} {resolution}"}

    # ---------------------------------------------------------- station loop
    def on_station_state(self, state: StationState, now: float) -> None:
        prev, self._last_state = self._last_state, state
        if state == prev:
            return
        t = round(self.world.t, 6)
        if state == StationState.DISPATCHING:
            self.world.depart()
        elif state == StationState.UNLOADING:
            self.world.return_train()
        elif state == StationState.LOADING and prev in _CYCLE_STATES:
            self.cycle += 1
            self._begin_cycle()
        else:
            return
        self._pending_events.append({"kind": "cycle_event", "state": state.value, "cycle": self.cycle, "t": t})

    def close(self) -> None:
        self._pending_events.clear()
