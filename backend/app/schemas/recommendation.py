"""Pydantic schemas for recommendations."""
from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel


class RecommendationSource(str, Enum):
    SESSION_BASED = "session_based"
    COLLABORATIVE = "collaborative"
    COLD_START = "cold_start"
    TRENDING = "trending"


class RecommendationItem(BaseModel):
    product_id: str
    score: float
    source: RecommendationSource
    rank: int


class RecommendationRequest(BaseModel):
    session_id: str
    user_id: Optional[str] = None
    session_items: list[str] = []
    top_k: int = 10
    device_type: str = "desktop"
    referral_source: str = "direct"
    exclude_product_ids: list[str] = []


class RecommendationResponse(BaseModel):
    session_id: str
    items: list[RecommendationItem]
    source: RecommendationSource
    is_cold_start: bool
    computed_in_ms: float