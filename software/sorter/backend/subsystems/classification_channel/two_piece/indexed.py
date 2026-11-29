"""Indexed C4: the platter only stops on whole pockets.

The C4 rotor has fins (5 by default) and its floor turns with them, so a piece
stays where it landed. When every move is a whole number of pockets, every
piece comes to rest at its landing angle plus a multiple of the pocket pitch,
and the next stop of each piece is known before the channel turns.

All angles here are a piece's ``gap_to_exit``: degrees still to travel before
it reaches the near edge of the fall-off. A move of ``m`` degrees takes every
piece on the platter from gap ``g`` to ``g - m``.

Off unless ``[c4] indexed = true`` in machine.toml. The pure helpers below are
what the flow calls; they hold no state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

DEFAULT_FINS = 5
# A piece left resting closer than this to the fall-off may slide or be nudged
# over it, so no piece other than the one being ejected may stop nearer.
DEFAULT_SAFE_DEG = 40.0
# The piece being ejected must be carried at least this far past the edge,
# so it has left the platter by the time the channel stops.
DEFAULT_CLEAR_DEG = 30.0
# Pockets the eject move turns at least. 2 keeps an empty pocket between the
# piece waiting for the chute and the one that landed behind it.
DEFAULT_MIN_EJECT_POCKETS = 2
# How long the feeder gate stays shut before a piece is ejected alone, so a
# piece C3 is still delivering lands on a standing platter, not a turning one.
DEFAULT_GATE_SETTLE_S = 1.0
# Re-measure the fins with the camera every this many indexed moves.
DEFAULT_FIN_CHECK_EVERY = 25
# A lost piece may be handed to a new id this far along after a turn (an
# indexed move is two pockets, 144 deg with 5 fins).
DEFAULT_RELINK_DEG = 160.0
# Acceleration of an indexed move; 10000 is the firmware default, so leaving
# it unset changes nothing.
DEFAULT_ACCEL = 10000


@dataclass(frozen=True)
class IndexedConfig:
    enabled: bool = False
    fins: int = DEFAULT_FINS
    safe_deg: float = DEFAULT_SAFE_DEG
    clear_deg: float = DEFAULT_CLEAR_DEG
    min_eject_pockets: int = DEFAULT_MIN_EJECT_POCKETS
    gate_settle_s: float = DEFAULT_GATE_SETTLE_S
    fin_check_every: int = DEFAULT_FIN_CHECK_EVERY
    relink_deg: float = DEFAULT_RELINK_DEG
    accel: int = DEFAULT_ACCEL

    @property
    def pitch(self) -> float:
        return 360.0 / float(self.fins)


def configFromC4(c4: dict) -> IndexedConfig:
    """[c4] settings -> IndexedConfig; bad values fall back to the defaults."""

    def num(key, default, lo, hi, cast=float):
        try:
            return min(hi, max(lo, cast(c4.get(key, default))))
        except (TypeError, ValueError):
            return default

    return IndexedConfig(
        enabled=bool(c4.get("indexed", False)),
        fins=num("indexed_fins", DEFAULT_FINS, 3, 12, int),
        safe_deg=num("indexed_safe_deg", DEFAULT_SAFE_DEG, 5.0, 120.0),
        clear_deg=num("indexed_clear_deg", DEFAULT_CLEAR_DEG, 5.0, 120.0),
        min_eject_pockets=num("indexed_step_pockets", DEFAULT_MIN_EJECT_POCKETS, 1, 4, int),
        gate_settle_s=num("indexed_gate_settle_s", DEFAULT_GATE_SETTLE_S, 0.2, 5.0),
        fin_check_every=num("indexed_fin_check_every", DEFAULT_FIN_CHECK_EVERY, 0, 1000, int),
        relink_deg=num("indexed_relink_deg", DEFAULT_RELINK_DEG, 60.0, 300.0),
        accel=num("indexed_accel", DEFAULT_ACCEL, 1000, 40000, int),
    )


def residualDeg(travel_deg: float, pitch: float) -> float:
    """How far the platter stands past its nearest pocket stop, in (-pitch/2, pitch/2]."""
    r = math.fmod(float(travel_deg), pitch)
    if r > pitch / 2.0:
        r -= pitch
    elif r <= -pitch / 2.0:
        r += pitch
    return r


def snappedMove(pockets: int, pitch: float, residual: float) -> float:
    """Forward move that turns ``pockets`` pockets and ends exactly on a stop.
    Never backwards: when the residual would make it so, one pocket more."""
    move = pockets * pitch - residual
    while move < 1.0:
        move += pitch
    return move


def pocketsToReady(gap: float, cfg: IndexedConfig) -> int:
    """Pockets that bring a piece at ``gap`` into the ready pocket: the stop
    nearest the fall-off that is still at least ``safe_deg`` short of it.

    A piece that landed normally needs 2 (5 fins), one that bounced a pocket
    forward 1, one that bounced a pocket back 3."""
    p = cfg.pitch
    return max(0, math.ceil((float(gap) - cfg.safe_deg - p) / p))


def pocketsToEject(gap: float, cfg: IndexedConfig) -> int:
    """Pockets that carry the piece at ``gap`` at least ``clear_deg`` past the edge."""
    k = math.ceil((float(gap) + cfg.clear_deg) / cfg.pitch)
    return max(cfg.min_eject_pockets, k, 1)


def wouldReachEdge(gaps: Iterable[tuple[int, float]], move: float, cfg: IndexedConfig) -> list[int]:
    """Ids of the pieces that a move of ``move`` degrees leaves on, at or past
    the fall-off (closer than ``safe_deg``): they would fall with, or right
    after, the piece the chute is aimed for."""
    return [tid for tid, g in gaps if float(g) - move < cfg.safe_deg]


def nominalPlan(landing_gap: float, cfg: IndexedConfig) -> str:
    """One line on what the settings do with a piece that landed at
    ``landing_gap``: where it waits for the chute and where the eject leaves it."""
    k_r = pocketsToReady(landing_gap, cfg)
    ready = landing_gap - k_r * cfg.pitch
    k_e = pocketsToEject(ready, cfg)
    behind = ready + cfg.pitch - k_e * cfg.pitch
    note = ""
    if -cfg.clear_deg < behind < cfg.safe_deg:
        note = (
            f"; a piece one pocket behind it would stop {behind:.0f} deg from the edge, "
            f"so it is thrown to misc with it"
        )
    return (
        f"{cfg.fins} fins ({cfg.pitch:.0f} deg): landing {landing_gap:.0f} -> ready {ready:.0f} "
        f"after {k_r} pockets -> {ready - k_e * cfg.pitch:.0f} after {k_e}{note}"
    )


def measureFinAngle(vision) -> Optional[tuple[float, float]]:
    """The fins' angle in the camera image (mod one pitch of 72 deg) and the
    detector's prominence, from the live classification-channel frame; None
    when there is no frame or the detector is unsure. Read-only."""
    try:
        from .spoke_home import DETECTOR_PARAMS, detectSpokeAngle, loadSpokeHomeGeometry
    except Exception:
        return None
    capture = None
    if hasattr(vision, "getCaptureThreadForRole"):
        capture = vision.getCaptureThreadForRole("classification_channel") or vision.getCaptureThreadForRole(
            "carousel"
        )
    frame_obj = getattr(capture, "latest_frame", None) if capture is not None else None
    frame = getattr(frame_obj, "raw", None) if frame_obj is not None else None
    if frame is None:
        return None
    geometry = loadSpokeHomeGeometry(frame.shape[:2])
    if geometry is None:
        return None
    result = detectSpokeAngle(frame, geometry[0], DETECTOR_PARAMS)
    if not result.success:
        return None
    return float(result.angle_deg), float(result.prominence_ratio)
