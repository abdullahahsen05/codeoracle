from __future__ import annotations
from typing import AsyncGenerator
import json


async def answer_to_sse_stream(answer_dict: dict) -> AsyncGenerator[dict, None]:
    import asyncio
    claim = answer_dict.get("claim", "")
    for i in range(0, len(claim), 10):
        yield {"event": "delta", "data": json.dumps({"claim_delta": claim[i:i+10]})}
        await asyncio.sleep(0)
    yield {"event": "done", "data": json.dumps(answer_dict)}
