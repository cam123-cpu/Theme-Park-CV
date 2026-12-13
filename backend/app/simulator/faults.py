"""Fault-injection presets for the dashboard inject panel.

Each preset's ``command`` is ``{"action": ..., "params": {...}}`` using the
simulator action vocabulary (:mod:`app.simulator.actions`). Inject one with
``source.apply_control({"type": "inject", "preset_id": id}, now)``; the
returned ``fault_id`` is the preset id and appears in ``active_faults``.
"""

from __future__ import annotations

from typing import Any


def _p(pid: str, label: str, category: str, description: str, action: str, **params: Any) -> dict[str, Any]:
    return {
        "id": pid,
        "label": label,
        "category": category,
        "description": description,
        "command": {"action": action, "params": params},
    }


# Recovery presets are demo controls that restore or resolve something (they can satisfy a
# gate such as the operator visual check), not faults: the runtime audits them as recovery
# actions, not FAULT_INJECTED.
RECOVERY_CATEGORY = "recovery"

FAULT_PRESETS: list[dict[str, Any]] = [
    _p("raise_lap_bar_C2-R1-S2", "Raise lap bar C2-R1-S2", "restraint",
       "Rider lifts the lap bar to fully OPEN.", "set_restraint", seat="C2-R1-S2", state="OPEN"),
    _p("partial_restraint_C1-R2-S1", "Partial restraint C1-R2-S1", "restraint",
       "Restraint only partially lowered (not locked).", "set_restraint", seat="C1-R2-S1", state="PARTIAL"),
    _p("unbuckle_C3-R1-S1", "Unbuckle belt C3-R1-S1", "restraint",
       "Secondary seatbelt unbuckled.", "set_belt", seat="C3-R1-S1", state="UNBUCKLED"),
    _p("phone_in_hand_C2-R1-S2", "Phone in hand C2-R1-S2", "loose_article",
       "Rider takes out a phone and holds it.", "add_article",
       object_id="inj_phone_C2-R1-S2", seat="C2-R1-S2", **{"class": "PHONE"}, location="HAND"),
    _p("move_phone_to_bin_C2-R1-S2", "Move phone to bin C2-R1-S2", RECOVERY_CATEGORY,
       "The injected phone (inj_phone_C2-R1-S2) is put into the approved storage bin.",
       "move_article", object_id="inj_phone_C2-R1-S2", to="STORAGE_BIN"),
    _p("hat_on_C1-R2-S1", "Hat on head C1-R2-S1", "loose_article",
       "Loose hat worn on a launch coaster.", "add_article",
       object_id="inj_hat_C1-R2-S1", seat="C1-R2-S1", **{"class": "HAT"}, location="HEAD"),
    _p("bag_on_lap_C3-R1-S2", "Bag on lap C3-R1-S2", "loose_article",
       "Bag held on the rider's lap.", "add_article",
       object_id="inj_bag_C3-R1-S2", seat="C3-R1-S2", **{"class": "BAG"}, location="LAP"),
    _p("bottle_feet_C1-R1-S2", "Bottle at feet C1-R1-S2", "loose_article",
       "Water bottle between the rider's feet.", "add_article",
       object_id="inj_bottle_C1-R1-S2", seat="C1-R1-S2", **{"class": "BOTTLE"}, location="FEET"),
    _p("drop_object_platform", "Object dropped on platform", "station",
       "Sunglasses dropped on the load platform near G3 (no seat association).", "add_article",
       object_id="inj_platform_sunglasses", **{"class": "SUNGLASSES"}, location="PLATFORM", x=560),
    _p("lean_out_C3-R2-S1", "Rider leaning out C3-R2-S1", "posture",
       "Rider leans out of the seat envelope.", "set_posture", seat="C3-R2-S1", posture="LEANING_OUT"),
    _p("slump_C2-R2-S1", "Rider slumped C2-R2-S1", "posture",
       "Rider slumped in the seat.", "set_posture", seat="C2-R2-S1", posture="SLUMPED"),
    _p("open_gate_G3", "Open gate G3", "station",
       "Air gate G3 re-opens.", "set_gate", gate="G3", state="OPEN"),
    _p("obstruct_gate_G5", "Obstruct gate G5", "station",
       "Air gate G5 obstructed and cannot close.", "set_gate", gate="G5", state="OBSTRUCTED"),
    _p("person_in_restricted_zone", "Person in dispatch envelope", "station",
       "A guest walks onto the track ahead of the train.", "person_enter_zone",
       person_id="inj_guest_restricted", zone="dispatch_envelope"),
    _p("operator_skip_check", "Operator skips visual check", "operator",
       "Operator does not perform the visual-check gesture (takes effect next cycle if already done).",
       "operator_skip_check"),
    _p("operator_recheck", "Operator performs visual check", RECOVERY_CATEGORY,
       "Operator walks the train and gives the visual-check signal again (recovery: e.g. after a camera "
       "fault during the gesture, or after clear_faults following operator_skip_check).",
       "operator_check"),
    _p("occlude_seat_C1-R1-S2", "Occlude seat C1-R1-S2", "system",
       "A jacket blocks 60% of the camera view of the seat.", "occlude_seat", seat="C1-R1-S2", fraction=0.6),
    _p("freeze_camera", "Freeze camera", "system",
       "Camera keeps sending the same frame (stale timestamps).", "camera_freeze"),
    _p("camera_fail", "Camera failure", "system",
       "Camera signal lost.", "camera_fail"),
    _p("dim_lights", "Dim station lights", "system",
       "Lighting drops to 0.3; confidences fall below the pass threshold.", "set_lighting", value=0.3),
]

# Multi-camera presets (demo config cameras). Kept out of FAULT_PRESETS so single-camera
# consumers (and their "every preset holds from READY" sweeps) are unchanged; the runtime
# offers them via presets_for(config) when the ride config has several simulated cameras.
# Several are deliberately NOT hazards: another angle covers the affected checks.
CAMERA_FAULT_PRESETS: list[dict[str, Any]] = [
    _p("occlude_seat_overhead_C1-R1-S2", "Block overhead view of C1-R1-S2", "camera",
       "Only the overhead camera loses C1-R1-S2 (a guest's arm); the angled cameras still verify it.",
       "occlude_seat", seat="C1-R1-S2", fraction=0.7, camera="sim_overhead"),
    _p("freeze_platform_camera", "Freeze platform camera", "camera",
       "The platform oblique camera keeps re-sending one frame (FAULT while require_all_cameras).",
       "camera_freeze", camera="sim_platform_oblique"),
    _p("fail_platform_camera", "Platform camera failure", "camera",
       "Platform oblique camera signal lost (FAULT while require_all_cameras).",
       "camera_fail", camera="sim_platform_oblique"),
    _p("fail_exit_camera", "Exit camera failure", "camera",
       "Exit oblique camera signal lost (FAULT while require_all_cameras).",
       "camera_fail", camera="sim_exit_oblique"),
    _p("glare_exit_camera", "Sun glare on exit camera", "camera",
       "Glare washes out the exit oblique camera; its readings drop out and the other angles decide.",
       "glare", camera="sim_exit_oblique", value=0.7),
    _p("misread_restraint_platform_C2-R1-S2", "Platform camera misreads C2-R1-S2 lap bar", "camera",
       "The platform camera reads the C2-R1-S2 lap bar as OPEN while the overhead reads it LOCKED: "
       "camera disagreement -> HOLD.", "view_disagreement", seat="C2-R1-S2", camera="sim_platform_oblique",
       restraint="OPEN"),
    _p("operator_blocks_platform_C2-R1-S2", "Operator stands in front of C2-R1-S2", "camera",
       "The operator stands on the platform in front of C2-R1-S2, blocking the platform camera's view "
       "of that column (the other angles still see it).", "operator_stand", seat="C2-R1-S2"),
]

ALL_PRESETS: list[dict[str, Any]] = FAULT_PRESETS + CAMERA_FAULT_PRESETS
PRESETS_BY_ID: dict[str, dict[str, Any]] = {p["id"]: p for p in ALL_PRESETS}


def is_recovery_preset(preset_id: str | None) -> bool:
    p = PRESETS_BY_ID.get(str(preset_id)) if preset_id is not None else None
    return p is not None and p["category"] == RECOVERY_CATEGORY


def presets_for(config: Any) -> list[dict[str, Any]]:
    """Presets that apply to this ride config (camera presets only with their cameras)."""
    try:
        sim = set(config.simulator_camera_ids())
    except AttributeError:
        return list(FAULT_PRESETS)
    if len(sim) < 2:
        return list(FAULT_PRESETS)
    extra = [p for p in CAMERA_FAULT_PRESETS if p["command"]["params"].get("camera", next(iter(sim))) in sim]
    return FAULT_PRESETS + extra
