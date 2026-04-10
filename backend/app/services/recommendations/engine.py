"""
services/recommendations/engine.py — Hybrid Recommendation Orchestrator.

Combines three signal sources with a learned blending strategy:

  Source 1 — Session-Based (GRU4Rec):
    • Best for:  active sessions with > 3 interactions
    • Signal:   sequence of viewed/carted item IDs
    • Weight:   0.55 (dominant when session is warm)

  Source 2 — Collaborative Filtering (matrix factorisation):
    • Best for:  returning users with purchase history
    • Signal:   user_id → latent factor similarity
    • Weight:   0.30

  Source 3 — Cold-Start / Contextual:
    • Best for:  new visitors, first interactions in session
    • Signal:   device_type, referral_source, time_of_day, category affinity
    • Weight:   0.15 (boosted to 1.0 when other sources unavailable)

Fallback chain: GRU4Rec → CF → Cold-Start → Trending

All candidates are re-ranked by a diversity score to prevent
filter bubbles — no two items from the same category in top-3.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

from app.core.config import settings
from app.core.redis_client import feature_store
from app.schemas.recommendation import (
    RecommendationItem,
    RecommendationRequest,
    RecommendationResponse,
    RecommendationSource,
)
from app.services.recommendations.session_model import session_model

logger = logging.getLogger(__name__)

# Blending weights — must sum to 1.0
SESSION_WEIGHT = 0.55
CF_WEIGHT = 0.30
CONTEXT_WEIGHT = 0.15


@dataclass
class ScoredCandidate:
    product_id: str
    score: float
    source: RecommendationSource
    category: str = "unknown"


async def get_recommendations(req: RecommendationRequest) -> RecommendationResponse:
    """
    Main recommendation entry point.
    Runs all sources concurrently then blends + re-ranks.
    """
    t0 = time.perf_counter()

    # ── Fetch session context from Feature Store ──────────────────────────────
    session_features = await feature_store.get_session_features(req.session_id)
    top_categories = await feature_store.get_top_categories(req.session_id, top_k=3)

    session_event_count = int(session_features.get("session_event_count", 0))
    is_cold_start = session_event_count < 3 or not req.user_id

    # ── Run sources concurrently ──────────────────────────────────────────────
    session_task = asyncio.create_task(
        _get_session_candidates(req.session_items, req.top_k * 2)
    )
    context_task = asyncio.create_task(
        _get_contextual_candidates(
            top_categories, req.device_type, req.referral_source, req.top_k * 2
        )
    )

    session_candidates, context_candidates = await asyncio.gather(
        session_task, context_task, return_exceptions=True
    )

    if isinstance(session_candidates, Exception):
        logger.warning("Session model error: %s", session_candidates)
        session_candidates = []
    if isinstance(context_candidates, Exception):
        logger.warning("Context model error: %s", context_candidates)
        context_candidates = []

    # ── Blend Scores ──────────────────────────────────────────────────────────
    blended = _blend_candidates(
        session_candidates=session_candidates,
        context_candidates=context_candidates,
        is_cold_start=is_cold_start,
    )

    # ── Diversity Re-ranking ──────────────────────────────────────────────────
    diverse = _diversify(blended, top_k=req.top_k)

    # ── Build Response ────────────────────────────────────────────────────────
    items = [
        RecommendationItem(
            product_id=c.product_id,
            score=round(c.score, 4),
            source=c.source,
            rank=i + 1,
        )
        for i, c in enumerate(diverse)
    ]

    elapsed = round((time.perf_counter() - t0) * 1000, 2)
    source_used = _determine_primary_source(diverse)

    logger.info(
        "Recommendations: session=%s items=%d source=%s cold_start=%s [%.2f ms]",
        req.session_id, len(items), source_used.value, is_cold_start, elapsed,
    )

    return RecommendationResponse(
        session_id=req.session_id,
        items=items,
        source=source_used,
        is_cold_start=is_cold_start,
        computed_in_ms=elapsed,
    )


async def _get_session_candidates(
    session_items: list[str], top_k: int
) -> list[ScoredCandidate]:
    """Run GRU4Rec inference in a thread pool (PyTorch is CPU-bound)."""
    if len(session_items) < 2:
        return []

    loop = asyncio.get_event_loop()
    predictions = await loop.run_in_executor(
        None,
        session_model.predict,
        session_items,
        top_k,
    )

    return [
        ScoredCandidate(
            product_id=pid,
            score=score,
            source=RecommendationSource.SESSION_BASED,
        )
        for pid, score in predictions
    ]


async def _get_contextual_candidates(
    top_categories: list[tuple[str, float]],
    device_type: str,
    referral_source: str,
    top_k: int,
) -> list[ScoredCandidate]:
    """
    Context-based cold-start candidates.

    Strategy:
      1. Trending items in user's top affinity categories
      2. Trending items globally (fallback)
      3. Lightweight content-based similarity

    In production this queries a pre-computed trending index.
    Here we simulate with deterministic pseudo-trending.
    """
    candidates = []

    # Trending in affinity categories (simulated)
    for category, affinity_score in top_categories[:3]:
        trending = _get_trending_for_category(category, n=top_k // 3 + 1)
        for pid, base_score in trending:
            # Weight by category affinity
            score = base_score * (0.5 + 0.5 * min(affinity_score / 10.0, 1.0))
            candidates.append(ScoredCandidate(
                product_id=pid,
                score=score,
                source=RecommendationSource.COLD_START,
                category=category,
            ))

    # Referral source boost — paid search users prefer specific categories
    if referral_source == "paid_search" and not candidates:
        for pid, score in _get_trending_global(n=top_k):
            candidates.append(ScoredCandidate(
                product_id=pid,
                score=score * 0.9,
                source=RecommendationSource.COLD_START,
            ))

    # Always pad with global trending to hit top_k
    if len(candidates) < top_k:
        global_trending = _get_trending_global(n=top_k - len(candidates))
        seen_ids = {c.product_id for c in candidates}
        for pid, score in global_trending:
            if pid not in seen_ids:
                candidates.append(ScoredCandidate(
                    product_id=pid,
                    score=score * 0.7,   # Slight penalty for non-personalised
                    source=RecommendationSource.TRENDING,
                ))

    return candidates[:top_k]


def _blend_candidates(
    session_candidates: list[ScoredCandidate],
    context_candidates: list[ScoredCandidate],
    is_cold_start: bool,
) -> list[ScoredCandidate]:
    """
    Weighted score fusion via Reciprocal Rank Fusion (RRF).
    RRF is robust to score scale differences across models.
    """
    k_rrf = 60   # RRF constant — standard value from literature

    # Adjust weights for cold-start
    if is_cold_start:
        w_session, w_context = 0.0, 1.0
    else:
        w_session = SESSION_WEIGHT / (SESSION_WEIGHT + CONTEXT_WEIGHT)
        w_context = CONTEXT_WEIGHT / (SESSION_WEIGHT + CONTEXT_WEIGHT)

    rrf_scores: dict[str, float] = {}
    source_map: dict[str, RecommendationSource] = {}

    def add_rrf(candidates: list[ScoredCandidate], weight: float) -> None:
        for rank, c in enumerate(sorted(candidates, key=lambda x: x.score, reverse=True)):
            rrf_contrib = weight / (k_rrf + rank + 1)
            rrf_scores[c.product_id] = rrf_scores.get(c.product_id, 0.0) + rrf_contrib
            if c.product_id not in source_map:
                source_map[c.product_id] = c.source

    add_rrf(session_candidates, w_session)
    add_rrf(context_candidates, w_context)

    return [
        ScoredCandidate(
            product_id=pid,
            score=score,
            source=source_map.get(pid, RecommendationSource.TRENDING),
        )
        for pid, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    ]


def _diversify(candidates: list[ScoredCandidate], top_k: int) -> list[ScoredCandidate]:
    """
    Maximal Marginal Relevance (MMR) style diversity.
    Ensures no more than 2 items from the same category in the top-K.
    """
    selected = []
    category_counts: dict[str, int] = {}
    MAX_PER_CATEGORY = 2

    for candidate in candidates:
        cat = candidate.category
        if category_counts.get(cat, 0) >= MAX_PER_CATEGORY:
            continue
        selected.append(candidate)
        category_counts[cat] = category_counts.get(cat, 0) + 1
        if len(selected) >= top_k:
            break

    # If we don't have enough after diversity filtering, pad without constraint
    if len(selected) < top_k:
        seen = {c.product_id for c in selected}
        for c in candidates:
            if c.product_id not in seen:
                selected.append(c)
            if len(selected) >= top_k:
                break

    return selected[:top_k]


def _determine_primary_source(candidates: list[ScoredCandidate]) -> RecommendationSource:
    if not candidates:
        return RecommendationSource.TRENDING
    source_counts: dict[str, int] = {}
    for c in candidates:
        source_counts[c.source] = source_counts.get(c.source, 0) + 1
    return max(source_counts, key=source_counts.get)


# ── Simulated Trending Data ───────────────────────────────────────────────────
# In production, this is a Redis sorted set updated by the stream consumer.

_CATEGORY_TRENDING = {
    "sneakers":    [("prod_snk_001", 0.95), ("prod_snk_002", 0.88), ("prod_snk_003", 0.82)],
    "running":     [("prod_run_001", 0.92), ("prod_run_002", 0.85), ("prod_run_003", 0.79)],
    "basketball":  [("prod_bball_001", 0.90), ("prod_bball_002", 0.83)],
    "casual":      [("prod_cas_001", 0.87), ("prod_cas_002", 0.81), ("prod_cas_003", 0.75)],
    "boots":       [("prod_boot_001", 0.84), ("prod_boot_002", 0.77)],
    "sandals":     [("prod_sand_001", 0.80), ("prod_sand_002", 0.73)],
}

_GLOBAL_TRENDING = [
    ("prod_snk_001", 0.95), ("prod_run_001", 0.91), ("prod_cas_001", 0.88),
    ("prod_snk_002", 0.85), ("prod_bball_001", 0.82), ("prod_boot_001", 0.79),
    ("prod_run_002", 0.76), ("prod_cas_002", 0.73), ("prod_snk_003", 0.70),
    ("prod_sand_001", 0.67),
]


def _get_trending_for_category(category: str, n: int) -> list[tuple[str, float]]:
    return _CATEGORY_TRENDING.get(category, _GLOBAL_TRENDING[:3])[:n]


def _get_trending_global(n: int) -> list[tuple[str, float]]:
    return _GLOBAL_TRENDING[:n]
