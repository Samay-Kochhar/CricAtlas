"""Read-only API over the shared cricket records: /api/v2/data/..."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.app.config import resolve_records_path
from backend.app.multiformat.service import DeliveryFilter, MultiFormatService

router = APIRouter(prefix="/api/v2/data", tags=["multi-format data"])


@lru_cache
def get_multiformat_service() -> MultiFormatService:
    root = Path(__file__).resolve().parents[4]
    return MultiFormatService(resolve_records_path(root))


def _filter(
    format: str | None = None,
    gender: str | None = Query(None, pattern="^(male|female)$"),
    competition: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
) -> DeliveryFilter:
    return DeliveryFilter(format=format, gender=gender, competition=competition, year_from=year_from, year_to=year_to)


def _guard(call):
    try:
        return call()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/coverage")
def coverage(service: MultiFormatService = Depends(get_multiformat_service)):
    """Formats, date ranges, line/length availability and the limitation statements."""
    return _guard(service.coverage)


@router.get("/competitions")
def competitions(
    format: str | None = None,
    gender: str | None = Query(None, pattern="^(male|female)$"),
    service: MultiFormatService = Depends(get_multiformat_service),
):
    return {"items": _guard(lambda: service.competitions(format=format, gender=gender))}


@router.get("/odi/historical-scorecards")
def historical_odi_scorecards(service: MultiFormatService = Depends(get_multiformat_service)):
    """Published innings scores for matches without complete delivery records."""
    return {"coverage": "innings_totals_only", "items": _guard(service.historical_odi_scorecards)}


@router.get("/players/search")
def search_players(q: str = Query(..., min_length=2), service: MultiFormatService = Depends(get_multiformat_service)):
    items = _guard(lambda: service.search_players(q))
    return {"query": q, "items": items, "count": len(items)}


def _player_or_404(service: MultiFormatService, player_id: str):
    player = _guard(lambda: service.player(player_id))
    if player is None:
        raise HTTPException(status_code=404, detail=f"Unknown player id {player_id!r}; use /players/search")
    return player


@router.get("/players/{player_id}/stats")
def player_stats(
    player_id: str,
    role: str = Query("batting", pattern="^(batting|bowling)$"),
    flt: DeliveryFilter = Depends(_filter),
    service: MultiFormatService = Depends(get_multiformat_service),
):
    player = _player_or_404(service, player_id)
    return {"player": player, "role": role, "by_format": service.player_stats(player_id, role, flt)}


@router.get("/players/{player_id}/line-length")
def player_line_length(
    player_id: str,
    role: str = Query("batting", pattern="^(batting|bowling)$"),
    dimension: str = Query("length", pattern="^(length|line)$"),
    flt: DeliveryFilter = Depends(_filter),
    service: MultiFormatService = Depends(get_multiformat_service),
):
    player = _player_or_404(service, player_id)
    return {"player": player, **service.line_length(player_id, role, dimension, flt)}
