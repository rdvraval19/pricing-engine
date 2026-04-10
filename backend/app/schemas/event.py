"""Pydantic schemas for event ingestion."""
from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field
import time


class EventType(str, Enum):
    PAGE_VIEW = "page_view"
    CATEGORY_BROWSE = "category_browse"
    SEARCH = "search"
    PRODUCT_VIEW = "product_view"
    IMAGE_ZOOM = "image_zoom"
    REVIEW_READ = "review_read"
    WISHLIST_ADD = "wishlist_add"
    CART_ADD = "cart_add"
    CART_REMOVE = "cart_remove"
    CART_VIEW = "cart_view"
    CHECKOUT_START = "checkout_start"
    PURCHASE = "purchase"
    SESSION_START = "session_start"
    SESSION_END = "session_end"


class UserSegment(str, Enum):
    NEW_VISITOR = "new_visitor"
    RETURNING = "returning"
    LOYALTY = "loyalty"
    HIGH_VALUE = "high_value"
    PRICE_SENSITIVE = "price_sensitive"
    UNKNOWN = "unknown"


class DeviceType(str, Enum):
    DESKTOP = "desktop"
    MOBILE = "mobile"
    TABLET = "tablet"


class ProductContext(BaseModel):
    product_id: str
    category: str
    price_shown: float
    base_price: float
    inventory_level: int = 100


class PurchaseContext(BaseModel):
    order_id: str
    order_total: float
    items: list[dict] = []
    payment_method: str = "card"
    coupon_used: bool = False


class ClickstreamEvent(BaseModel):
    session_id: str = Field(..., min_length=8, max_length=128)
    event_type: EventType
    timestamp_ms: int = Field(default_factory=lambda: int(time.time() * 1000))
    device_type: DeviceType = DeviceType.DESKTOP
    user_segment: UserSegment = UserSegment.UNKNOWN
    referral_source: str = "direct"
    product: Optional[ProductContext] = None
    purchase: Optional[PurchaseContext] = None

    def to_stream_fields(self) -> dict:
        import json
        fields = {
            "session_id": self.session_id,
            "event_type": self.event_type.value,
            "timestamp_ms": str(self.timestamp_ms),
            "device_type": self.device_type.value,
            "user_segment": self.user_segment.value,
            "referral_source": self.referral_source,
        }
        if self.product:
            fields["product"] = json.dumps(self.product.model_dump())
        if self.purchase:
            fields["purchase"] = json.dumps(self.purchase.model_dump())
        return fields


class EventIngestResponse(BaseModel):
    success: bool
    event_id: str
    session_id: str
    features_updated: bool
    latency_ms: float


class EventBatch(BaseModel):
    events: list[ClickstreamEvent] = Field(..., max_length=100)


class BatchIngestResponse(BaseModel):
    success: bool
    accepted: int
    rejected: int
    event_ids: list[str]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    redis_connected: bool
    stream_len: int
    p99_latency_ms: float
    meets_sla: bool