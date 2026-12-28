"""The three classifiers: class order, manifest labels and file name of each (contracts 1 and 2). No torch here."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    classes: tuple[str, ...]  # index == position in the model's output (contract 2)
    label_map: dict[str, int]  # manifest label -> index; "unsure" and empty are left out by load_real
    unsafe: list[int]  # the states the app must never miss
    secure: list[int]  # calling an unsafe crop one of these is the dangerous mistake
    onnx: str


TASKS: dict[str, Task] = {
    "restraint": Task(
        ("OPEN", "PARTIAL", "CLOSED", "LOCKED", "NOT_VISIBLE"),
        {"OPEN": 0, "PARTIAL": 1, "CLOSED_UNVERIFIED": 2, "CLOSED": 2, "LOCKED": 3, "no_restraint_visible": 4},
        [0, 1], [2, 3], "restraint_classifier.onnx",
    ),
    "belt": Task(
        ("UNBUCKLED", "BUCKLED", "NOT_VISIBLE"),
        {"UNBUCKLED": 0, "BUCKLED": 1, "no_belt_visible": 2},
        [0], [1], "belt_classifier.onnx",
    ),
    "phone": Task(("no_phone", "phone"), {"no_phone": 0, "phone": 1}, [1], [0], "phone_classifier.onnx"),
}  # fmt: skip
