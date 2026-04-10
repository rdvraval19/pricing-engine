"""
core/config.py — Environment-driven configuration via Pydantic Settings.
All secrets and tunable knobs live here; never hard-code in business logic.
"""
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── Application ──────────────────────────────────────────────────────────
    APP_NAME: str = "Dynamic Pricing Engine"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"

    # ── Security ─────────────────────────────────────────────────────────────
    SECRET_KEY: str = Field(default="dev-secret-change-in-production-min-32-chars")
    API_KEY_HEADER: str = "X-API-Key"
    INTERNAL_API_KEY: str = Field(default="internal-dev-key")
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:3001"]

    # ── Redis ─────────────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_MAX_CONNECTIONS: int = 50
    REDIS_SOCKET_TIMEOUT: float = 1.0          # Hard cap: never let Redis stall us
    REDIS_CONNECT_TIMEOUT: float = 2.0

    # Stream configuration
    EVENTS_STREAM_KEY: str = "events:clickstream"
    EVENTS_CONSUMER_GROUP: str = "feature-computers"
    EVENTS_CONSUMER_NAME: str = "worker-1"
    STREAM_MAX_LEN: int = 100_000              # Rolling window — trim older entries
    STREAM_BLOCK_MS: int = 100                 # Blocking read timeout (ms)
    STREAM_BATCH_SIZE: int = 50                # Events per consumer poll

    # Feature store TTLs (seconds)
    SESSION_FEATURE_TTL: int = 1_800           # 30 min — session window
    USER_FEATURE_TTL: int = 86_400             # 24 hr  — user-level features
    PRODUCT_DEMAND_TTL: int = 60               # 1 min  — demand velocity cache
    PRICING_CACHE_TTL: int = 30                # 30 s   — computed price cache

    # ── Database ──────────────────────────────────────────────────────────────
    DATABASE_URL: str = "sqlite+aiosqlite:///./pricing_engine.db"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    # ── Pricing Engine ────────────────────────────────────────────────────────
    # Business rules — these are hard constraints, never violated
    MIN_MARGIN_PCT: float = 0.10               # 10% gross margin floor
    MAX_DISCOUNT_PCT: float = 0.40             # 40% max discount from base price
    MAX_SURGE_PCT: float = 0.25               # 25% max surge above base price
    PRICE_PARITY_WINDOW_HOURS: int = 24        # Price can't swing > X% in 24h

    # Demand velocity thresholds
    HIGH_DEMAND_THRESHOLD: int = 50           # views/min triggering surge
    LOW_DEMAND_THRESHOLD: int = 5             # views/min triggering discount
    DEMAND_VELOCITY_WINDOW_SECONDS: int = 300  # 5-minute rolling window

    # Elasticity model weights
    DEMAND_WEIGHT: float = 0.35
    INVENTORY_WEIGHT: float = 0.25
    COMPETITOR_WEIGHT: float = 0.20
    SEGMENT_WEIGHT: float = 0.20

    # ── Recommendation Engine ─────────────────────────────────────────────────
    RECOMMENDATION_COUNT: int = 10
    CF_MODEL_PATH: str = "ml/models/cf_model.pkl"
    GRU_MODEL_PATH: str = "ml/models/gru4rec.pt"
    COLD_START_FALLBACK_COUNT: int = 10

    # Session-based model config
    GRU_HIDDEN_SIZE: int = 128
    GRU_NUM_LAYERS: int = 2
    GRU_DROPOUT: float = 0.3
    MAX_SESSION_LENGTH: int = 50

    # ── A/B Testing ───────────────────────────────────────────────────────────
    AB_ENABLED: bool = True
    AB_SALT: str = "pricing-ab-2024"           # Deterministic hashing salt
    DEFAULT_EXPERIMENT_TRAFFIC_PCT: float = 0.5

    # ── Observability ─────────────────────────────────────────────────────────
    LATENCY_P99_TARGET_MS: float = 200.0       # SLA gate used in health checks
    METRICS_WINDOW_SECONDS: int = 60           # Rolling window for p99 calc

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors(cls, v: str | list) -> list[str]:
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",")]
        return v

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"

    @property
    def redis_stream_config(self) -> dict:
        return {
            "stream_key": self.EVENTS_STREAM_KEY,
            "group": self.EVENTS_CONSUMER_GROUP,
            "consumer": self.EVENTS_CONSUMER_NAME,
            "max_len": self.STREAM_MAX_LEN,
            "block_ms": self.STREAM_BLOCK_MS,
            "batch_size": self.STREAM_BATCH_SIZE,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton — safe to call anywhere without import overhead."""
    return Settings()


settings = get_settings()
