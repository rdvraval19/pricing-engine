"""Pydantic schemas for pricing."""
from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class PriceAdjustmentReason(str, Enum):
    HIGH_DEMAND = "high_demand"
    LOW_DEMAND = "low_demand"
    LIMITED_STOCK = "limited_stock"
    COMPETITOR_MATCH = "competitor_match"
    LOYALTY_DISCOUNT = "loyalty_discount"
    NEW_VISITOR_OFFER = "new_visitor_offer"
    FLASH_SALE = "flash_sale"
    BASE_PRICE = "base_price"
    CAP_HIT = "cap_hit"
    MARGIN_FLOOR_HIT = "margin_floor_hit"


REASON_COPY: dict[PriceAdjustmentReason, str] = {
    PriceAdjustmentReason.HIGH_DEMAND: "High demand — price reflects current popularity",
    PriceAdjustmentReason.LOW_DEMAND: "Special price — limited time offer",
    PriceAdjustmentReason.LIMITED_STOCK: "Only a few left — price reflects scarcity",
    PriceAdjustmentReason.COMPETITOR_MATCH: "Price matched to give you the best deal",
    PriceAdjustmentReason.LOYALTY_DISCOUNT: "Your loyalty discount is applied",
    PriceAdjustmentReason.NEW_VISITOR_OFFER: "Welcome offer — enjoy a first-time discount",
    PriceAdjustmentReason.FLASH_SALE: "Flash sale — limited time only",
    PriceAdjustmentReason.BASE_PRICE: "Standard price",
    PriceAdjustmentReason.CAP_HIT: "Price adjusted to stay within our fair pricing limit",
    PriceAdjustmentReason.MARGIN_FLOOR_HIT: "Lowest possible price reached",
}


class PriceExplanation(BaseModel):
    primary_reason: PriceAdjustmentReason
    secondary_reasons: list[PriceAdjustmentReason] = []
    user_copy: str
    discount_pct: float
    demand_velocity: int = 0
    inventory_level: int = 100
    confidence: float = 1.0
    is_personalized: bool = False
    fairness_checked: bool = True


class PricingRequest(BaseModel):
    product_id: str
    session_id: str
    user_segment: str = "unknown"
    base_price: float
    cost_price: float
    inventory_level: int = 100
    competitor_price: Optional[float] = None
    engagement_score: float = 0.0
    intent_probability: float = 0.0
    demand_velocity: int = 0
    experiment_variant: Optional[str] = None
    category: str = "default"


class PricingResponse(BaseModel):
    product_id: str
    session_id: str
    final_price: float
    base_price: float
    discount_pct: float
    explanation: PriceExplanation
    variant_id: Optional[str] = None
    computed_in_ms: float
    cached: bool = False


class BulkProductRequest(BaseModel):
    product_id: str
    base_price: float
    cost_price: float
    inventory_level: int = 100
    competitor_price: Optional[float] = None
    category: str = "default"


class BulkPricingRequest(BaseModel):
    session_id: str
    user_segment: str = "unknown"
    products: list[BulkProductRequest]


class BulkPricingResponse(BaseModel):
    prices: dict[str, PricingResponse]
    session_id: str
    total_computed_ms: float