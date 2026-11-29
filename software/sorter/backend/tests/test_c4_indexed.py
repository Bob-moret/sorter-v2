"""Indexed C4 ([c4] indexed = true): the platter only stops on whole pockets.
A piece stays where it landed (the floor turns with the fins), so every move is
planned from the pieces' gaps to the fall-off."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import pytest

from defs.known_object import ClassificationStatus, PieceStage
from subsystems.classification_channel.two_piece import flow as two_piece
from subsystems.classification_channel.two_piece import indexed as idx
from subsystems.classification_channel.two_piece.constants import C4_TRAVEL_SIGN
from subsystems.classification_channel.two_piece.flow import (
    TwoPieceClassificationChannel,
    _Phase,
    _TrackedPiece,
)

CFG = idx.IndexedConfig(enabled=True)  # 5 fins, 72 deg pockets


# ----------------------------------------------------------------- pure helpers


@pytest.mark.parametrize(
    "gap, pockets",
    [
        (219.0, 2),  # landed normally (median landing of 29 Nov)
        (147.0, 1),  # bounced one pocket forward
        (291.0, 3),  # bounced one pocket back
        (75.0, 0),  # already in the ready pocket
    ],
)
def test_pockets_to_ready(gap, pockets) -> None:
    assert idx.pocketsToReady(gap, CFG) == pockets
    ready = gap - pockets * CFG.pitch
    assert CFG.safe_deg <= ready < CFG.safe_deg + CFG.pitch


def test_eject_turns_two_pockets_past_the_edge() -> None:
    assert idx.pocketsToEject(75.0, CFG) == 2
    assert 75.0 - 2 * CFG.pitch <= -CFG.clear_deg


def test_one_pocket_step_is_never_used_when_it_leaves_the_piece_on_the_edge() -> None:
    cfg = idx.IndexedConfig(enabled=True, min_eject_pockets=1)
    # 75 - 72 = 3 deg: on the edge, so the eject still takes two pockets.
    assert idx.pocketsToEject(75.0, cfg) == 2


def test_six_fins() -> None:
    cfg = idx.IndexedConfig(enabled=True, fins=6, safe_deg=35.0, clear_deg=20.0, min_eject_pockets=1)
    assert cfg.pitch == 60.0
    assert idx.pocketsToReady(219.0, cfg) == 3  # 219 -> 39
    assert idx.pocketsToEject(39.0, cfg) == 1  # 39 -> -21


def test_snapped_move_lands_on_a_stop_and_never_goes_back() -> None:
    assert idx.snappedMove(2, 72.0, 0.0) == 144.0
    assert idx.snappedMove(2, 72.0, 4.0) == 140.0
    assert idx.snappedMove(1, 72.0, -3.0) == 75.0
    assert idx.snappedMove(0, 72.0, 5.0) == 67.0


def test_residual() -> None:
    assert idx.residualDeg(144.0, 72.0) == pytest.approx(0.0)
    assert idx.residualDeg(146.5, 72.0) == pytest.approx(2.5)
    assert idx.residualDeg(141.0, 72.0) == pytest.approx(-3.0)


def test_would_reach_edge() -> None:
    # Eject 144: a piece in the buffer pocket (147) stops at 3 -> on the edge.
    assert idx.wouldReachEdge([(7, 147.0), (8, 219.0)], 144.0, CFG) == [7]


def test_config_from_c4_defaults_off() -> None:
    cfg = idx.configFromC4({})
    assert not cfg.enabled and cfg.fins == 5 and cfg.min_eject_pockets == 2
    cfg = idx.configFromC4({"indexed": True, "indexed_fins": 6, "indexed_step_pockets": "x"})
    assert cfg.enabled and cfg.fins == 6 and cfg.min_eject_pockets == 2


def test_nominal_plan_names_the_neighbour_risk() -> None:
    line = idx.nominalPlan(219.0, CFG)
    assert "ready 75" in line and "-69" in line and "misc" in line


# ----------------------------------------------------------------- the flow


class _Worker:
    def __init__(self) -> None:
        self.ctx = SimpleNamespace(known_object=None)


def _channel(monkeypatch, cfg: idx.IndexedConfig = CFG, head_alone: float = 2.0):
    monkeypatch.setattr(two_piece, "_indexedConfig", lambda: cfg)
    monkeypatch.setattr(two_piece, "_headAloneAfterS", lambda: head_alone)
    ch = TwoPieceClassificationChannel.__new__(TwoPieceClassificationChannel)
    ch.logger = logging.getLogger("test_c4_indexed")
    ch.ctx = SimpleNamespace(config=SimpleNamespace(discharge_speed_usteps_per_s=6000))
    ch.shared = SimpleNamespace(distribution_ready=True, bucket_passthrough_hold=False)
    ch.transport = SimpleNamespace(clearPieceForDistribution=lambda obj=None: True)
    ch._cycles = SimpleNamespace(rotated=lambda *a, **k: None, staged=lambda *a, **k: None)
    ch._pieces = {}
    ch._phase = _Phase.WAITING
    ch._phase_started_at = time.monotonic()
    ch._ready_since = time.monotonic()
    ch._bucket_hold_cycles = 0
    ch._eject_target = None
    ch._stage_target = None
    ch._turned_at = 0.0
    ch._last_in_drop = False
    ch._travel_deg = 0.0
    moves: list[float] = []

    def move(deg, speed, acceleration=None):
        moves.append(round(deg, 2))
        ch._last_move = (speed, acceleration)
        ch._travel_deg += C4_TRAVEL_SIGN * deg
        return True

    ch.startOutputMove = move
    return ch, moves


def _piece(ch, tid, *, zone, gap, placed=False, part="3001", captured=True):
    tp = _TrackedPiece(tid, _Worker(), time.monotonic())
    tp.zone, tp.gap_to_exit = zone, gap
    tp.capture_done = captured
    obj = SimpleNamespace(
        stage=PieceStage.distributing if placed else PieceStage.created,
        part_id=part,
        color_id="1",
        classification_status=ClassificationStatus.classified,
    )
    tp.worker.ctx.known_object = obj
    tp.placed = placed
    ch._pieces[tid] = tp
    return tp


def _run_planned(ch):
    """Issue the move planned by the last rotation decision."""
    now = time.monotonic()
    assert ch._indexedIssuePlanned(now)


@pytest.mark.parametrize("gap, pockets", [(219.0, 2), (147.0, 1), (291.0, 3)])
def test_a_landed_piece_is_staged_into_the_ready_pocket(monkeypatch, gap, pockets) -> None:
    ch, moves = _channel(monkeypatch)
    _piece(ch, 1, zone=two_piece._ZONE_DROP, gap=gap)
    ch._indexedMaybeRotate(CFG)
    assert ch._phase == _Phase.STAGING
    _run_planned(ch)
    assert moves == [round(C4_TRAVEL_SIGN * pockets * 72.0, 2)]


def test_a_ready_head_is_ejected_two_pockets_with_the_drop_piece(monkeypatch) -> None:
    ch, moves = _channel(monkeypatch)
    head = _piece(ch, 1, zone=two_piece._ZONE_PRECISE, gap=75.0, placed=True)
    _piece(ch, 2, zone=two_piece._ZONE_DROP, gap=219.0)
    ch._indexedMaybeRotate(CFG)
    assert ch._phase == _Phase.EJECTING and ch._eject_target is head
    _run_planned(ch)
    assert moves == [round(C4_TRAVEL_SIGN * 144.0, 2)]


def test_the_move_corrects_for_the_platter_being_off_its_stop(monkeypatch) -> None:
    ch, moves = _channel(monkeypatch)
    ch._travel_deg = 3.0
    _piece(ch, 1, zone=two_piece._ZONE_PRECISE, gap=72.0, placed=True)
    _piece(ch, 2, zone=two_piece._ZONE_DROP, gap=216.0)
    ch._indexedMaybeRotate(CFG)
    _run_planned(ch)
    assert moves == [round(C4_TRAVEL_SIGN * 141.0, 2)]


def test_no_turn_while_the_chute_is_not_aimed(monkeypatch) -> None:
    ch, moves = _channel(monkeypatch)
    ch.shared.distribution_ready = False
    _piece(ch, 1, zone=two_piece._ZONE_PRECISE, gap=75.0, placed=True)
    _piece(ch, 2, zone=two_piece._ZONE_DROP, gap=219.0)
    ch._indexedMaybeRotate(CFG)
    assert ch._phase == _Phase.WAITING and moves == []


def test_a_neighbour_that_would_fall_sends_the_throw_to_misc(monkeypatch) -> None:
    ch, moves = _channel(monkeypatch)
    head = _piece(ch, 1, zone=two_piece._ZONE_PRECISE, gap=75.0, placed=True, part="3001")
    _piece(ch, 2, zone=two_piece._ZONE_DROP, gap=147.0, part="3003")  # bounced forward
    ch._indexedMaybeRotate(CFG)
    assert ch._phase == _Phase.WAITING and moves == []
    assert ch._bucket_hold_cycles == 1 and ch.shared.bucket_passthrough_hold
    assert not head.placed  # re-aimed at misc on the next tick
    # Re-aimed and ready again: the hold is on, so the eject goes ahead.
    head.placed = True
    head.known_object.stage = PieceStage.distributing
    ch._indexedMaybeRotate(CFG)
    assert ch._phase == _Phase.EJECTING


def test_a_neighbour_for_the_same_bin_may_fall_with_it(monkeypatch) -> None:
    ch, moves = _channel(monkeypatch)
    _piece(ch, 1, zone=two_piece._ZONE_PRECISE, gap=75.0, placed=True, part="3001")
    _piece(ch, 2, zone=two_piece._ZONE_DROP, gap=147.0, part="3001")
    ch._indexedMaybeRotate(CFG)
    assert ch._phase == _Phase.EJECTING and ch._bucket_hold_cycles == 0


def test_a_lone_eject_first_shuts_the_feeder_gate(monkeypatch) -> None:
    ch, moves = _channel(monkeypatch, head_alone=0.5)
    ch._ready_since = time.monotonic() - 1.0
    _piece(ch, 1, zone=two_piece._ZONE_PRECISE, gap=75.0, placed=True)
    ch._indexedMaybeRotate(CFG)
    assert ch._indexed_gate_hold_at is not None and ch._phase == _Phase.WAITING
    ch._indexed_gate_hold_at -= CFG.gate_settle_s + 0.1
    ch._indexedMaybeRotate(CFG)
    assert ch._phase == _Phase.EJECTING and ch._stage_target is None


def test_a_piece_arriving_while_the_gate_is_shut_cancels_the_lone_eject(monkeypatch) -> None:
    ch, moves = _channel(monkeypatch, head_alone=0.5)
    ch._ready_since = time.monotonic() - 1.0
    _piece(ch, 1, zone=two_piece._ZONE_PRECISE, gap=75.0, placed=True)
    ch._indexedMaybeRotate(CFG)
    ch._indexed_gate_hold_at -= CFG.gate_settle_s + 0.1
    ch._last_in_drop = True
    ch._indexedMaybeRotate(CFG)
    assert ch._phase == _Phase.WAITING and ch._indexed_gate_hold_at is None


def test_off_by_default_the_old_rotation_runs(monkeypatch) -> None:
    ch, moves = _channel(monkeypatch, cfg=idx.IndexedConfig(enabled=False))
    called = []
    monkeypatch.setattr(TwoPieceClassificationChannel, "_indexedMaybeRotate", lambda self, cfg: called.append(1))
    ch._maybeEjectHeadAlone = lambda: None
    ch._maybeStartRotation()
    assert called == []


def test_an_indexed_move_uses_the_indexed_acceleration_and_a_fresh_speed(monkeypatch) -> None:
    cfg = idx.IndexedConfig(enabled=True, accel=20000)
    ch, moves = _channel(monkeypatch, cfg=cfg)
    monkeypatch.setattr(two_piece, "_dischargeSpeed", lambda fallback: 7500)
    _piece(ch, 1, zone=two_piece._ZONE_DROP, gap=219.0)
    ch._indexedMaybeRotate(cfg)
    _run_planned(ch)
    assert ch._last_move == (7500, 20000)


def test_relink_reach_covers_an_indexed_move(monkeypatch) -> None:
    monkeypatch.setattr(two_piece, "_indexedConfig", lambda: idx.IndexedConfig(enabled=True))
    assert two_piece._relinkTurnedDeg() >= 144.0
    monkeypatch.setattr(two_piece, "_indexedConfig", lambda: idx.IndexedConfig(enabled=False))
    assert two_piece._relinkTurnedDeg() == two_piece._RELINK_TURNED_DEG


def test_after_the_stop_a_stranger_near_the_edge_sends_the_next_throw_to_misc(monkeypatch) -> None:
    ch, moves = _channel(monkeypatch)
    head = _piece(ch, 1, zone=two_piece._ZONE_PRECISE, gap=75.0, placed=True, part="3001")
    _piece(ch, 2, zone=two_piece._ZONE_PRECISE, gap=6.0, part="3003")
    # The stranger is the most forward piece, so it is the head: make it ejected
    # to look at the case of a piece beside the head instead.
    ch._pieces[2].gap_to_exit = 6.0
    ch._headPiece = lambda: head
    ch._indexedEdgeCheck()
    assert ch._bucket_hold_cycles == 1 and not head.placed


def test_after_the_stop_nothing_happens_when_only_the_head_is_near_the_edge(monkeypatch) -> None:
    ch, moves = _channel(monkeypatch)
    head = _piece(ch, 1, zone=two_piece._ZONE_PRECISE, gap=6.0, placed=True)
    _piece(ch, 2, zone=two_piece._ZONE_PRECISE, gap=75.0)
    ch._headPiece = lambda: head
    ch._indexedEdgeCheck()
    assert ch._bucket_hold_cycles == 0 and head.placed


def test_config_reads_accel_and_relink() -> None:
    cfg = idx.configFromC4({"indexed": True, "indexed_accel": 20000, "indexed_relink_deg": 170})
    assert cfg.accel == 20000 and cfg.relink_deg == 170.0
    assert idx.configFromC4({}).accel == 10000
