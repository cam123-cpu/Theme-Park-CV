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
    _p("move_phone_to_bin_C2-R1-S2", "Move phone to bin C2-R1-S2", "loose_article",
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
    _p("operator_recheck", "Operator performs visual check", "operator",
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

PRESETS_BY_ID: dict[str, dict[str, Any]] = {p["id"]: p for p in FAULT_PRESETS}
