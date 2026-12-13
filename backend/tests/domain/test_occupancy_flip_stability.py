"""F4 (fusion review round 2, DECISIONS #32): a PASS that changes what it claims re-earns its streak.

Occupancy PASS:OCCUPIED -> PASS:EMPTY used to keep the stable streak (the stabilizer tracked
only PASS vs not-PASS), and belt/posture become N/A on an empty seat, so a seat that had been
blocking went CLEAR one frame after it first read empty.
"""

from __future__ import annotations

from app.domain.models import CheckStatus, DispatchDecision
from app.domain.stability import CheckStabilizer
from tests.domain.factories import Runner, check, new_evaluator

SEAT = "C2-R2-S1"


def test_stabilizer_restarts_streak_when_claim_changes(ride_config):
    stab = CheckStabilizer(3)
    ev, _ = new_evaluator(ride_config)
    base = check(Runner(ev, ride_config).settle(), f"seat.{SEAT}.occupancy")
    raw = base.model_copy(update={"status": CheckStatus.PASS, "raw_status": CheckStatus.PASS})
    for f in range(1, 4):
        out = stab.apply(raw, f, True, "OCCUPIED")
    assert out.status == CheckStatus.PASS and stab.streak(raw.check_id) == 3
    out = stab.apply(raw, 4, True, "EMPTY")
    assert out.status == CheckStatus.WARN and out.blocks_dispatch and stab.streak(raw.check_id) == 1
    stab.apply(raw, 5, True, "EMPTY")
    assert stab.apply(raw, 6, True, "EMPTY").status == CheckStatus.PASS
    # Same claim on a re-evaluated frame does not reset or advance.
    assert stab.apply(raw, 6, True, "EMPTY").stability.consecutive_pass == 3


def test_seat_emptying_reverifies_before_clear(ride_config):
    ev, _ = new_evaluator(ride_config)
    r = Runner(ev, ride_config)
    # Occupied seat with an unbuckled belt -> blocking.
    res = r.run(ride_config.stability.pass_stable_frames + 5,
                seats={SEAT: {"belt": "NOT_APPLICABLE"}})
    assert res.decision == DispatchDecision.HOLD
    assert check(res, f"seat.{SEAT}.occupancy").status == CheckStatus.PASS
    # Now the seat reads EMPTY: the occupancy PASS must re-earn N stable frames.
    res = r.step(empty={SEAT})
    occ = check(res, f"seat.{SEAT}.occupancy")
    assert occ.raw_status == CheckStatus.PASS
    assert occ.status == CheckStatus.WARN and occ.blocks_dispatch
    assert res.decision != DispatchDecision.CLEAR
    res = r.run(ride_config.stability.pass_stable_frames - 1, empty={SEAT})
    assert check(res, f"seat.{SEAT}.occupancy").status == CheckStatus.PASS
