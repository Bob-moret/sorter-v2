"""MISC_BIN: misc pieces go to one bin instead of through the open doors, for a
machine whose doors cannot open yet. Unset, misc passes through as before."""

from __future__ import annotations

import queue
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from subsystems.distribution.chute import BinAddress
from subsystems.distribution.positioning import Positioning, isMiscBin
from subsystems.shared_variables import SharedVariables
from sorting_profile import MISC_CATEGORY


class _Logger:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def info(self, *a, **k) -> None:
        pass

    def debug(self, *a, **k) -> None:
        pass

    def warning(self, msg: str, *a, **k) -> None:
        self.warnings.append(msg)

    def error(self, *a, **k) -> None:
        pass


def _bin(*category_ids: str) -> SimpleNamespace:
    return SimpleNamespace(category_ids=list(category_ids), not_in_inventory=False)


def _mkPositioning(sections: list[list[SimpleNamespace]]) -> Positioning:
    gc = SimpleNamespace(
        logger=_Logger(),
        runtime_stats=SimpleNamespace(observeStateTransition=lambda *a, **k: None),
        disable_servos=False,
    )
    layout = SimpleNamespace(
        layers=[
            SimpleNamespace(
                enabled=True,
                max_dimension_mm=None,
                max_pieces_per_bin=None,
                sections=[SimpleNamespace(enabled=True, bins=bins) for bins in sections],
            )
        ]
    )
    chute = SimpleNamespace(
        moveToBin=lambda address: 100,
        isBinReachable=lambda address: True,
        stepper=SimpleNamespace(stopped=True),
        checking=False,
        positionCheckDue=lambda: False,
    )
    sorting_profile = SimpleNamespace(
        getCategoryIdForPart=lambda part_id, color_id: "cat_a",
        highValueCategoryId=lambda price: None,
    )
    positioning = Positioning(
        SimpleNamespace(servos=[SimpleNamespace(available=True)]),  # type: ignore[arg-type]
        gc,  # type: ignore[arg-type]
        SharedVariables(),
        chute,  # type: ignore[arg-type]
        layout,  # type: ignore[arg-type]
        sorting_profile,  # type: ignore[arg-type]
        queue.Queue(),
    )
    positioning._isLayerUsable = lambda layer_index: True  # type: ignore[method-assign]
    return positioning


@pytest.fixture(autouse=True)
def _noDatabase():
    with patch("bin_contents.get_current_bin_piece_counts", return_value={}), patch(
        "subsystems.distribution.positioning._persistBinCategories", lambda layout: None
    ):
        yield


def _sixByThree() -> list[list[SimpleNamespace]]:
    return [[_bin("taken") for _ in range(3)] for _ in range(6)]


def test_misc_goes_to_the_bin_misc_bin_names(monkeypatch) -> None:
    monkeypatch.setenv("MISC_BIN", "1,18")
    positioning = _mkPositioning(_sixByThree())
    assert positioning._findOrAssignBinForCategory(MISC_CATEGORY) == (BinAddress(0, 5, 2), False)


def test_without_misc_bin_misc_still_passes_through(monkeypatch) -> None:
    monkeypatch.delenv("MISC_BIN", raising=False)
    positioning = _mkPositioning(_sixByThree())
    assert positioning._findOrAssignBinForCategory(MISC_CATEGORY) == (None, False)


def test_a_new_category_never_claims_the_misc_bin(monkeypatch) -> None:
    monkeypatch.setenv("MISC_BIN", "1,1")
    sections = [[_bin(), _bin()], [_bin("taken")]]
    positioning = _mkPositioning(sections)
    address, assigned = positioning._findOrAssignBinForCategory("cat_new")
    assert (address, assigned) == (BinAddress(0, 0, 1), True)
    assert sections[0][0].category_ids == []


def test_a_bin_the_layout_does_not_have_is_said_and_ignored(monkeypatch) -> None:
    monkeypatch.setenv("MISC_BIN", "1,99")
    positioning = _mkPositioning(_sixByThree())
    assert positioning._findOrAssignBinForCategory(MISC_CATEGORY) == (None, False)
    assert any("MISC_BIN" in w for w in positioning.gc.logger.warnings)


@pytest.mark.parametrize("raw", ["18", "a,b", "0,3", "1,2,3"])
def test_an_unreadable_setting_is_ignored(monkeypatch, raw: str) -> None:
    monkeypatch.setenv("MISC_BIN", raw)
    positioning = _mkPositioning(_sixByThree())
    assert positioning._findOrAssignBinForCategory(MISC_CATEGORY) == (None, False)


# A bottom layer whose door servo cannot move (dodgysorter: layer 3's servo is
# broken, its door stays shut): MISC_BIN may name a bin there. The doors above
# open and the chute aims at the bin, so the piece lands on the shut door.


def _threeLayers(bottom_usable: bool, bottom_enabled_below: bool = False) -> Positioning:
    positioning = _mkPositioning(_sixByThree())
    layer = positioning.layout.layers[0]
    bottom = SimpleNamespace(
        enabled=True,
        max_dimension_mm=None,
        max_pieces_per_bin=None,
        sections=[SimpleNamespace(enabled=True, bins=[_bin("taken"), _bin("taken")]) for _ in range(6)],
    )
    below = SimpleNamespace(enabled=bottom_enabled_below, max_dimension_mm=None, max_pieces_per_bin=None, sections=[])
    positioning.layout.layers = [layer, layer, bottom, below]
    opened: list[int] = []

    class _Servo:
        def __init__(self, i: int) -> None:
            self.i = i
            self.stopped = True
            self.available = True

        def open(self) -> bool:
            opened.append(self.i)
            return True

        def close(self) -> bool:
            return True

    positioning.irl.servos = [_Servo(i) for i in range(4)]
    positioning._isLayerUsable = lambda li: li < 2 or (li == 2 and bottom_usable)  # type: ignore[method-assign]
    positioning.opened = opened  # type: ignore[attr-defined]
    return positioning


def test_misc_bin_on_a_bottom_layer_whose_door_cannot_move(monkeypatch) -> None:
    monkeypatch.setenv("MISC_BIN", "3,12")
    positioning = _threeLayers(bottom_usable=False)
    assert positioning._findOrAssignBinForCategory(MISC_CATEGORY) == (BinAddress(2, 5, 1), False)


def test_misc_bin_on_a_stuck_layer_with_a_layer_below_is_not_used(monkeypatch) -> None:
    monkeypatch.setenv("MISC_BIN", "3,12")
    positioning = _threeLayers(bottom_usable=False, bottom_enabled_below=True)
    assert positioning._findOrAssignBinForCategory(MISC_CATEGORY) == (None, False)


def test_aiming_at_a_shut_door_opens_the_doors_above_and_waits_for_them(monkeypatch) -> None:
    monkeypatch.setenv("MISC_BIN", "3,12")
    positioning = _threeLayers(bottom_usable=False)
    piece = SimpleNamespace(uuid="p1", stage=None, category_id=None, destination_bin=None,
                            distribution_motion_started_at=None)
    with patch("subsystems.distribution.positioning.knownObjectToEvent", lambda p: p):
        assert positioning._aimAtBin(piece, BinAddress(2, 5, 1), MISC_CATEGORY) is None
    assert positioning.opened == [0, 1]
    assert piece.destination_bin == (2, 5, 1)
    assert piece.category_id == MISC_CATEGORY
    assert positioning._door_servo_index is None
    assert positioning._wait_all_doors is True
    assert positioning._phase == "moving"


def test_is_misc_bin_counts_across_sections(monkeypatch) -> None:
    monkeypatch.setenv("MISC_BIN", "3,12")
    sections = [[0, 0]] * 6
    assert isMiscBin(2, sections, 5, 1)
    assert not isMiscBin(2, sections, 5, 0)
    assert not isMiscBin(1, sections, 5, 1)
    monkeypatch.delenv("MISC_BIN")
    assert not isMiscBin(2, sections, 5, 1)


def test_a_category_can_use_a_bottom_layer_whose_door_cannot_move(monkeypatch) -> None:
    monkeypatch.delenv("MISC_BIN", raising=False)
    positioning = _threeLayers(bottom_usable=False)
    positioning.layout.layers[2].sections[0].bins[0].category_ids = ["cat_low"]
    assert positioning._findOrAssignBinForCategory("cat_low") == (BinAddress(2, 0, 0), False)


def test_a_shut_bottom_door_is_not_trusted_when_a_door_above_cannot_open(monkeypatch) -> None:
    monkeypatch.delenv("MISC_BIN", raising=False)
    positioning = _threeLayers(bottom_usable=False)
    positioning._isLayerUsable = lambda li: li == 0  # type: ignore[method-assign]
    assert positioning._doorFixedShut(2) is False
