"""Minimal LLM connectivity test for the optimization pipeline.

Sends one trivial prompt straight to the LLM service and exits non-zero on
any failure, so the runner script can abort before starting servers.
"""
import sys
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.utils.query import oai_client
from src.config import config


async def main() -> int:
    if oai_client is None:
        print("ERROR: no LLM client (check OPENAI_API_KEY / OPENAI_BASE_URL in .env)")
        return 1
    try:
        response = await asyncio.wait_for(
            oai_client.chat.completions.create(
                model=config.MODEL,
                messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            ),
            timeout=60,
        )
        text = response.choices[0].message.content or ""
    except Exception as e:
        print(f"ERROR: LLM service check failed: {e}")
        return 1
    if not text.strip():
        print("ERROR: LLM returned an empty response")
        return 1
    print(f"LLM OK ({config.MODEL}): {text.strip()[:120]}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
