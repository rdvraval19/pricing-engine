"""Background stream consumer — processes events from Redis Streams."""
from __future__ import annotations
import logging
from app.core.redis_client import stream_consumer

logger = logging.getLogger(__name__)


async def consume_events() -> None:
    """Simple consumer loop — extended in main.py _run_stream_consumer."""
    while True:
        messages = await stream_consumer.read()
        for entry_id, fields in messages:
            logger.debug("Consumed event: %s", fields.get("event_type"))
        if messages:
            await stream_consumer.ack(*[m[0] for m in messages])