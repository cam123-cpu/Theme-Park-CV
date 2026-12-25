"""StationStateMachine (ARCHITECTURE §6). Deterministic: time only from ``now`` arguments."""

from __future__ import annotations

from app.domain.models import (
    AvailableActions,
    DispatchDecision,
    EvaluationResult,
    OperatorAction,
    OperatorActionResult,
    OperatorActionType,
    RideConfig,
    RunMode,
    StateTransition,
    StationState,
)

S = StationState
D = DispatchDecision
VERIFICATION_STATES = frozenset({S.CHECKING, S.HOLD, S.READY, S.FAULT})
CYCLE_STATES = frozenset({S.DISPATCHING, S.CYCLE_RUNNING, S.UNLOADING})
STATE_MACHINE_ACTIONS = frozenset({
    OperatorActionType.CONFIRM_CLEAR, OperatorActionType.DISPATCH,
    OperatorActionType.BEGIN_CHECKS, OperatorActionType.ACKNOWLEDGE,
})


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def article_pending(result: EvaluationResult | None) -> list[str]:
    """Pending loose-article warnings (these refuse DISPATCH; other pending WARNs do not)."""
    return [p for p in result.pending_warnings if p.startswith("article:")] if result else []


def _top_title(result: EvaluationResult) -> str:
    r = result.blocking_reasons
    if not r:
        return "no reason reported"
    more = f" (+{len(r) - 1} more)" if len(r) > 1 else ""
    return r[0].title + more


class StationStateMachine:
    def __init__(self, config: RideConfig, start_state: StationState = StationState.LOADING,
                 mode: RunMode | None = None) -> None:
        self.config = config
        # L1: BEGIN_CHECKS latches "loading complete" only in VIDEO mode (where the source cannot
        # know). In SIMULATOR mode the source's loading_complete still has to agree. None (no
        # mode known, e.g. unit tests) keeps the latch.
        self.mode = mode
        self.state: StationState = start_state
        self.operator_confirmed: bool = False
        self.phase_started_at: float | None = None
        self.state_reason: str = self._idle_reason(start_state)
        self.last_decision: DispatchDecision | None = None
        self.confirmation_revoked_at: float | None = None
        self.dispatch_count: int = 0
        self._begin_checks = False

    # ------------------------------------------------------------- helpers

    @staticmethod
    def _idle_reason(state: StationState) -> str:
        return {
            S.IDLE: "No active run",
            S.LOADING: "Loading guests — waiting for loading to complete",
        }.get(state, f"Station {state.value}")

    def _go(self, to: StationState, now: float, reason: str, out: list[StateTransition]) -> None:
        if to == self.state:
            return
        out.append(StateTransition(from_state=self.state, to_state=to, t=now, reason=reason))
        self.state = to
        self.phase_started_at = now

    def _revoke(self, now: float, why: str) -> str:
        if not self.operator_confirmed:
            return ""
        self.operator_confirmed = False
        self.confirmation_revoked_at = now
        return f"Operator confirmation revoked: {why}. "

    def reset(self, start_state: StationState = StationState.LOADING) -> None:
        self.__init__(self.config, start_state, self.mode)  # type: ignore[misc]

    def restart_loading(self) -> None:
        """The source lost its picture for a while: an earlier BEGIN_CHECKS no longer counts."""
        self._begin_checks = False

    # ---------------------------------------------------------- evaluation

    def on_evaluation(self, result: EvaluationResult, loading_complete: bool, now: float) -> list[StateTransition]:
        out: list[StateTransition] = []
        self.last_decision = result.decision
        if self.state == S.IDLE or self.state in CYCLE_STATES:
            return out  # evaluation results are ignored outside the load/verify phases
        if self._begin_checks and self.mode in (None, RunMode.VIDEO):
            loading_complete = True
        d = result.decision

        if self.state == S.LOADING:
            if d == D.FAULT:
                self._go(S.FAULT, now, f"System FAULT during loading: {_top_title(result)}", out)
                self.state_reason = f"FAULT — {_top_title(result)}"
                return out
            if not loading_complete:
                self.state_reason = "Loading guests — waiting for loading to complete"
                return out
            self._go(S.CHECKING, now, "Loading complete — starting verification", out)

        # Verification states: CHECKING / HOLD / READY / FAULT
        revoked = self._revoke(now, f"decision {d.value}") if d != D.CLEAR else ""
        if d == D.FAULT:
            self._go(S.FAULT, now, f"{revoked}System FAULT: {_top_title(result)}", out)
            self.state_reason = f"FAULT — {_top_title(result)}"
            return out
        if not loading_complete:
            revoked = revoked or self._revoke(now, "loading resumed")
            self._go(S.LOADING, now, f"{revoked}Loading resumed (loading_complete false)", out)
            self.state_reason = "Loading guests — waiting for loading to complete"
            return out
        if d == D.HOLD:
            self._go(S.HOLD, now, f"{revoked}HOLD: {_top_title(result)}", out)
            n = len(result.blocking_reasons)
            self.state_reason = f"HOLD — {_top_title(result)}" if n else "HOLD"
        elif d == D.PENDING:
            self._go(S.CHECKING, now, f"{revoked}Verifying — checks stabilising", out)
            n = sum(1 for r in result.blocking_reasons if r.status.value == "WARN")
            self.state_reason = f"Verifying — {_plural(n, 'check')} stabilising"
        else:  # CLEAR
            needs_confirm = self.config.station_policy.operator_confirmation_required
            pending = article_pending(result)
            if pending:
                # H2: a loose-article warning that appeared after the confirmation revokes it
                # (CONFIRM_CLEAR is refused while any is pending, so any pending one is new).
                revoked = self._revoke(now, f"new pending loose-article warning ({', '.join(pending)})")
                self._go(S.CHECKING, now, f"{revoked}Pending loose-article warning must be resolved", out)
                self.state_reason = f"Verifying — {_plural(len(pending), 'pending loose-article warning')}"
            elif self.operator_confirmed or not needs_confirm:
                self._go(S.READY, now, "All checks pass and operator confirmed" if needs_confirm
                         else "All checks pass (operator confirmation not required)", out)
                self.state_reason = "Ready — all checks pass, operator confirmed"
            else:
                self._go(S.CHECKING, now, "All checks pass — awaiting operator confirmation", out)
                self.state_reason = "All checks pass — awaiting operator confirmation"
        return out

    # --------------------------------------------------------------- timers

    def tick(self, now: float) -> list[StateTransition]:
        out: list[StateTransition] = []
        c = self.config.cycle
        phases = {S.DISPATCHING: (c.dispatching_s, S.CYCLE_RUNNING, "Dispatch complete — train running"),
                  S.CYCLE_RUNNING: (c.cycle_running_s, S.UNLOADING, "Train returned — unloading"),
                  S.UNLOADING: (c.unloading_s, S.LOADING, "Unloading complete — new loading cycle")}
        while self.state in phases and self.phase_started_at is not None:
            dur, nxt, why = phases[self.state]
            end = self.phase_started_at + dur
            if now < end:
                break
            self._go(nxt, end, why, out)  # phase boundaries are exact, independent of tick rate
            if nxt == S.LOADING:
                self._begin_checks = False
                self.operator_confirmed = False
        self.state_reason = {
            S.DISPATCHING: "Dispatching (simulated interlock released)",
            S.CYCLE_RUNNING: "Train on circuit",
            S.UNLOADING: "Unloading guests",
            S.LOADING: "Loading guests — waiting for loading to complete",
        }.get(self.state, self.state_reason) if out or self.state in phases else self.state_reason
        return out

    # ------------------------------------------------------ operator actions

    def _stale_ms(self, result: EvaluationResult, now: float | None) -> float | None:
        """Age of ``result`` in ms if it is older than the stale-frame timeout, else None."""
        if now is None:
            return None
        age_ms = (now - result.timestamp) * 1000.0
        return age_ms if age_ms > self.config.system_health.stale_frame_timeout_ms else None

    def confirm_refusal(self, result: EvaluationResult | None, now: float | None = None) -> str | None:
        """Why CONFIRM_CLEAR would be refused now, or None if it would be accepted."""
        if self.state == S.READY and self.operator_confirmed:
            return "Confirm refused: already confirmed (station READY)"
        if self.state != S.CHECKING:
            if self.state in (S.HOLD, S.FAULT) and result is not None:
                return (f"Confirm refused: station is {self.state.value} — "
                        f"{_plural(len(result.blocking_reasons), 'blocking reason')}")
            return f"Confirm refused: station is {self.state.value}, not CHECKING"
        if result is None:
            return "Confirm refused: no evaluation available"
        if result.decision != D.CLEAR:
            if result.decision == D.PENDING:
                return "Confirm refused: checks still verifying (decision PENDING)"
            return (f"Confirm refused: decision is {result.decision.value} — "
                    f"{_plural(len(result.blocking_reasons), 'blocking reason')}")
        pending = article_pending(result)
        if pending:
            return (f"Confirm refused: {_plural(len(pending), 'pending loose-article warning')} must be "
                    "resolved first")
        stale = self._stale_ms(result, now)
        if stale is not None:
            return f"Confirm refused: last evaluation is stale ({stale:.0f} ms old)"
        return None

    def dispatch_refusal(self, result: EvaluationResult | None, now: float | None = None) -> str | None:
        """Why DISPATCH would be refused now, or None if it would be accepted."""
        if self.state != S.READY:
            if self.state in (S.HOLD, S.FAULT) and result is not None:
                return (f"Dispatch refused: station is {self.state.value} — "
                        f"{_plural(len(result.blocking_reasons), 'blocking reason')}")
            if self.state == S.CHECKING and result is not None and result.decision == D.CLEAR:
                return "Dispatch refused: operator has not confirmed the all-clear"
            return f"Dispatch refused: station is {self.state.value}, not READY"
        if result is None:
            return "Dispatch refused: no evaluation available"
        if result.decision != D.CLEAR:
            return (f"Dispatch refused: decision is {result.decision.value} — "
                    f"{_plural(len(result.blocking_reasons), 'blocking reason')}")
        if self.config.station_policy.operator_confirmation_required and not self.operator_confirmed:
            return "Dispatch refused: operator has not confirmed the all-clear"
        pending = article_pending(result)
        if pending:
            n = len(pending)
            verb = "warning must" if n == 1 else "warnings must"
            return f"Dispatch refused: {n} pending loose-article {verb} be resolved"
        stale = self._stale_ms(result, now)
        if stale is not None:
            return f"Dispatch refused: last evaluation is stale ({stale:.0f} ms old)"
        return None

    def available_actions(self, result: EvaluationResult | None, now: float | None = None) -> AvailableActions:
        cr = self.confirm_refusal(result, now)
        dr = self.dispatch_refusal(result, now)
        return AvailableActions(can_confirm=cr is None, can_dispatch=dr is None,
                                confirm_disabled_reason=cr, dispatch_disabled_reason=dr)

    def on_operator_action(
        self, action: OperatorAction, result: EvaluationResult | None, now: float
    ) -> tuple[OperatorActionResult, list[StateTransition]]:
        out: list[StateTransition] = []
        t = action.action_type

        def res(ok: bool, msg: str) -> tuple[OperatorActionResult, list[StateTransition]]:
            return OperatorActionResult(accepted=ok, message=msg, action=action), out

        if t not in STATE_MACHINE_ACTIONS:
            return res(False, f"{t.value} is handled by the evaluator, not the station state machine")
        if self.state == S.IDLE and t != OperatorActionType.ACKNOWLEDGE:
            return res(False, f"{t.value} refused: no active run")

        if t == OperatorActionType.ACKNOWLEDGE:
            return res(True, f"Acknowledged (station {self.state.value})")

        if t == OperatorActionType.BEGIN_CHECKS:
            if self.state != S.LOADING:
                return res(False, f"Begin checks refused: station is {self.state.value}, not LOADING")
            self._begin_checks = True
            if result is not None and result.decision == D.FAULT:
                self._go(S.FAULT, now, f"Begin checks: system FAULT — {_top_title(result)}", out)
                self.state_reason = f"FAULT — {_top_title(result)}"
            else:
                self._go(S.CHECKING, now, "Operator began checks (loading marked complete)", out)
                self.state_reason = "Verifying — waiting for checks"
            return res(True, "Loading marked complete — verification started")

        if t == OperatorActionType.CONFIRM_CLEAR:
            why = self.confirm_refusal(result, now)
            if why:
                return res(False, why)
            self.operator_confirmed = True
            self._go(S.READY, now, f"Operator {action.operator_id} confirmed all-clear", out)
            self.state_reason = "Ready — all checks pass, operator confirmed"
            return res(True, "All-clear confirmed — station READY")

        # DISPATCH
        why = self.dispatch_refusal(result, now)
        if why:
            return res(False, why)
        self.operator_confirmed = False  # confirmation is used up
        self.dispatch_count += 1
        self._go(S.DISPATCHING, now, f"Operator {action.operator_id} dispatched (simulated)", out)
        self.state_reason = "Dispatching (simulated interlock released)"
        return res(True, "Dispatch accepted (simulated) — train departing")
