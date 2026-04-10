"""Cold-start fallback for new users."""
from __future__ import annotations

GLOBAL_TRENDING = [
    ("prod_snk_001", 0.95), ("prod_run_001", 0.91), ("prod_cas_001", 0.88),
    ("prod_snk_002", 0.85), ("prod_bball_001", 0.82), ("prod_boot_001", 0.79),
]


def get_cold_start_recommendations(top_k: int = 10) -> list[tuple[str, float]]:
    return GLOBAL_TRENDING[:top_k]