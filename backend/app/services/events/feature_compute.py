"""
services/events/feature_compute.py — Real-time feature engineering.

Computes three key signals synchronously during event ingestion:
  1. Session Engagement Score  — weighted sum of interaction depth
  2. Category Affinity Vector  — recency-weighted category interest
  3. Purchase Intent Probability — rule-based score (replaced by ML in prod)

All computations are O(1) or O(log N) — never block the ingestion path.
Total budget: < 5ms per event (leaving 195ms for network + downstream).
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

from app.core.redis_client import feature_store
from app.schemas.event import ClickstreamEvent, EventType, UserSegment

logger = logging.getLogger(__name__)

# ── Engagement Signal Weights ─────────────────────────────────────────────────
# Each event type contributes a weighted score to session engagement.
# Weights are calibrated to mirror purchase funnel depth.
ENGAGEMENT_WEIGHTS: dict[EventType, float] = {
    EventType.PAGE_VIEW:        0.5,
    EventType.CATEGORY_BROWSE:  0.8,
    EventType.SEARCH:           1.0,
    EventType.PRODUCT_VIEW:     2.0,
    EventType.IMAGE_ZOOM:       2.5,
    EventType.REVIEW_READ:      3.0,
    EventType.WISHLIST_ADD:     4.0,
    EventType.CART_ADD:         6.0,
    EventType.CART_REMOVE:     -2.0,   # Negative signal — reconsideration
    EventType.CART_VIEW:        3.5,
    EventType.CHECKOUT_START:   8.0,
    EventType.PURCHASE:        10.0,
    EventType.SESSION_START:    0.1,
    EventType.SESSION_END:      0.0,
}

# Intent threshold for binary classification output
HIGH_INTENT_SCORE_THRESHOLD = 7.0
MEDIUM_INTENT_SCORE_THRESHOLD = 3.0

# Recency decay: affinity score halves every N seconds
AFFINITY_HALF_LIFE_SECONDS = 600.0   # 10 minutes


@dataclass
class ComputedFeatures:
    """Features computed for a single event — returned to the caller."""
    session_id: str
    event_type: str
    engagement_delta: float           # Score added by this specific event
    new_engagement_score: float       # Running total for the session
    intent_probability: float         # [0, 1] purchase intent estimate
    top_categories: list[tuple[str, float]]  # [(category, affinity_score)]
    demand_velocity: int              # Product views in last 5 min (if applicable)
    features_written: bool = True
    compute_ms: float = 0.0


async def compute_and_store_features(event: ClickstreamEvent) -> ComputedFeatures:
    """
    Main entry point — called synchronously during event ingestion.
    Runs all feature updates in parallel via Redis pipelines.
    Returns computed features for immediate use in API response.
    """
    t0 = time.perf_counter()

    # ── Step 1: Engagement Score Update ──────────────────────────────────────
    engagement_delta = ENGAGEMENT_WEIGHTS.get(event.event_type, 0.5)
    current_features = await feature_store.get_session_features(event.session_id)
    current_score = float(current_features.get("engagement_score", 0.0))
    new_score = max(0.0, current_score + engagement_delta)

    # ── Step 2: Category Affinity Update ────────────────────────────────────
    category_weight = _category_weight_for_event(event)
    if event.product and category_weight > 0:
        await feature_store.increment_category_affinity(
            event.session_id,
            event.product.category,
            weight=category_weight,
        )

    # ── Step 3: Demand Velocity (product-level) ───────────────────────────────
    demand_velocity = 0
    if event.event_type == EventType.PRODUCT_VIEW and event.product:
        await feature_store.record_product_view(event.product.product_id)
        demand_velocity = await feature_store.get_demand_velocity(
            event.product.product_id
        )

    # ── Step 4: Intent Probability ────────────────────────────────────────────
    intent_prob = _compute_intent_probability(
        engagement_score=new_score,
        event_type=event.event_type,
        user_segment=event.user_segment,
        has_cart=current_features.get("has_cart_items", False),
    )

    # ── Step 5: Persist Updated Features ─────────────────────────────────────
    updates: dict[str, Any] = {
        "engagement_score": round(new_score, 3),
        "intent_probability": round(intent_prob, 4),
        "last_event_type": event.event_type.value,
        "last_seen_ms": int(time.time() * 1000),
        "session_event_count": int(current_features.get("session_event_count", 0)) + 1,
        "user_segment": event.user_segment.value,
        "device_type": event.device_type.value,
    }

    # Track cart state for intent scoring
    if event.event_type == EventType.CART_ADD:
        updates["has_cart_items"] = True
    elif event.event_type == EventType.PURCHASE:
        updates["has_cart_items"] = False
        updates["purchase_count"] = int(current_features.get("purchase_count", 0)) + 1

    if event.product:
        updates["last_product_id"] = event.product.product_id
        updates["last_category"] = event.product.category
        updates["last_price_shown"] = event.product.price_shown

    await feature_store.update_session_features(event.session_id, updates)

    # ── Step 6: Fetch Top Categories for Response ─────────────────────────────
    top_categories = await feature_store.get_top_categories(event.session_id, top_k=5)

    elapsed = (time.perf_counter() - t0) * 1000
    logger.debug(
        "Features computed for session=%s event=%s [%.2f ms]",
        event.session_id, event.event_type.value, elapsed,
    )

    return ComputedFeatures(
        session_id=event.session_id,
        event_type=event.event_type.value,
        engagement_delta=engagement_delta,
        new_engagement_score=round(new_score, 3),
        intent_probability=round(intent_prob, 4),
        top_categories=top_categories,
        demand_velocity=demand_velocity,
        compute_ms=round(elapsed, 2),
    )


def _category_weight_for_event(event: ClickstreamEvent) -> float:
    """
    Derive affinity weight based on event type.
    Cart actions signal stronger category preference than mere views.
    """
    weights = {
        EventType.PRODUCT_VIEW:  1.0,
        EventType.IMAGE_ZOOM:    1.5,
        EventType.REVIEW_READ:   1.2,
        EventType.WISHLIST_ADD:  2.0,
        EventType.CART_ADD:      3.0,
        EventType.PURCHASE:      5.0,
    }
    return weights.get(event.event_type, 0.0)


def _compute_intent_probability(
    engagement_score: float,
    event_type: EventType,
    user_segment: UserSegment,
    has_cart: bool,
) -> float:
    """
    Heuristic purchase intent estimator.

    In production this is replaced by a calibrated logistic regression
    trained on historical session → purchase outcomes. This deterministic
    fallback ensures the system works at hackathon time without training data.

    Returns probability in [0, 1].
    """
    # Base: sigmoid of engagement score normalised to [0, 50] range
    normalised = min(engagement_score / 50.0, 1.0)
    base_prob = _sigmoid(normalised * 6 - 3)   # Maps [0,1] → sigmoid curve

    # Adjustments
    adjustments = 0.0

    # Cart presence is the strongest signal
    if has_cart:
        adjustments += 0.20
    if event_type == EventType.CHECKOUT_START:
        adjustments += 0.35
    elif event_type == EventType.CART_ADD:
        adjustments += 0.15
    elif event_type == EventType.WISHLIST_ADD:
        adjustments += 0.08
    elif event_type == EventType.CART_REMOVE:
        adjustments -= 0.12

    # Segment adjustments (behavioural, not demographic)
    segment_boost = {
        UserSegment.LOYALTY:        0.10,
        UserSegment.HIGH_VALUE:     0.08,
        UserSegment.RETURNING:      0.05,
        UserSegment.PRICE_SENSITIVE: -0.05,
        UserSegment.NEW_VISITOR:    0.0,
        UserSegment.UNKNOWN:        0.0,
    }
    adjustments += segment_boost.get(user_segment, 0.0)

    return max(0.0, min(1.0, base_prob + adjustments))


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)
