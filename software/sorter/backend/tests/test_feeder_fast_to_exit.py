"""A lead piece short of the exit's fall-off zone is carried there in one quick
move, also while the next channel is busy, and stops a set distance short; the
slow exit pulses then only meter the last bit."""

from __future__ import annotations

from types import SimpleNamespace

from perception.cascade import Action
from subsystems.feeder.pulse_perception.config import PulsePerceptionConfig
from subsystems.feeder.pulse_perception.flow import PulsePerceptionFeeding


def _feeder() -> tuple[PulsePerceptionFeeding, list[tuple[str, float]]]:
    feeder = PulsePerceptionFeeding.__new__(PulsePerceptionFeeding)
    moves: list[tuple[str, float]] = []
    feeder._busy = lambda stepper: False
    feeder._shake_owed = {}
    feeder._moved_until = {}
    feeder._gates = {}
    feeder._landing = {}
    feeder._classification_ready = lambda cfg: False
    feeder._exitStep = lambda channel, state, cfg: SimpleNamespace(kind="push", deg=2.0, why=None)
    feeder._move = lambda label, channel, stepper, deg, pause, cfg, enforce_min=True, backwards=False: moves.append((label, round(deg, 2))) or True
    return feeder, moves


def _piece(gap: float) -> SimpleNamespace:
    return SimpleNamespace(com_forward_to_exit_deg=gap, sv_bt_track_id=1)


def _run(feeder, action, channel: int, gaps: list[float], standoff: float, hidden_cap=None) -> None:
    cfg = PulsePerceptionConfig(**{f"ch{channel}_fast_to_exit_standoff_deg": standoff})
    state = SimpleNamespace(ts=1.0, in_drop=False, pieces=tuple(_piece(g) for g in gaps))
    feeder._apply_action(f"ch{channel}", channel, action, SimpleNamespace(_name="s"), state, cfg, hidden_cap)


def test_while_c4_is_busy_c3_carries_the_lead_to_just_short_of_the_fall_off() -> None:
    feeder, moves = _feeder()
    _run(feeder, Action.FREEZE, 3, [40.0], standoff=3.0)
    assert moves == [("ch3_stage", 37.0)]


def test_the_piece_behind_is_kept_back_by_the_margin() -> None:
    margin = PulsePerceptionConfig().exit_move_margin_deg
    feeder, moves = _feeder()
    _run(feeder, Action.FREEZE, 3, [40.0, 45.0], standoff=3.0)
    assert moves == [("ch3_stage", round(min(37.0, 45.0 - 3.0 - margin), 2))]


def test_once_staged_c3_waits_while_c4_is_busy() -> None:
    feeder, moves = _feeder()
    _run(feeder, Action.FREEZE, 3, [3.0], standoff=3.0)
    assert moves == []


def test_once_staged_and_c4_is_ready_the_slow_exit_pulses_take_over() -> None:
    feeder, moves = _feeder()
    _run(feeder, Action.PRECISE, 3, [3.0], standoff=3.0)
    assert moves == [("ch3_exit", 2.0)]


def test_c4_ready_with_the_lead_far_back_first_moves_fast() -> None:
    feeder, moves = _feeder()
    _run(feeder, Action.PRECISE, 3, [60.0], standoff=3.0)
    assert moves == [("ch3_stage", 57.0)]


def test_off_by_default() -> None:
    feeder, moves = _feeder()
    _run(feeder, Action.FREEZE, 3, [40.0], standoff=0.0)
    assert moves == []


def test_c2_does_the_same() -> None:
    feeder, moves = _feeder()
    _run(feeder, Action.FREEZE, 2, [25.0], standoff=2.0)
    assert moves == [("ch2_stage", 23.0)]


def test_not_while_a_piece_rides_the_unseen_arc() -> None:
    feeder, moves = _feeder()
    _run(feeder, Action.FREEZE, 3, [40.0], standoff=3.0, hidden_cap=10.0)
    assert moves == []


def test_not_on_a_picture_taken_before_the_last_move_ended() -> None:
    feeder, moves = _feeder()
    feeder._moved_until = {3: 5.0}
    _run(feeder, Action.FREEZE, 3, [40.0], standoff=3.0)
    assert moves == []
