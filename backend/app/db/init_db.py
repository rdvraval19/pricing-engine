"""app/db/init_db.py — Create tables and seed catalog data."""
from __future__ import annotations
import asyncio
import logging
from app.db.session import engine, Base

logger = logging.getLogger(__name__)


async def init_db() -> None:
    """Create all tables. Safe to call repeatedly (CREATE IF NOT EXISTS)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables created.")


if __name__ == "__main__":
    asyncio.run(init_db())
