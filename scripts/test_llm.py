"""LLM connectivity test using the same streaming path as the agent.

One trivial prompt goes through llm_request (streaming + thinking), so a
failure here means the optimization loop would fail too. Exits non-zero on
any failure, letting the runner abort before starting any work.
"""
import sys
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.utils.query import llm_request
from src.config import config


async def main() -> int:
    if not config.MODEL:
        print("ERROR: MODEL is not set (check the runner script and .env)")
        return 1
    try:
        response = await asyncio.wait_for(
            llm_request(
                [{"role": "user", "content": "Reply with exactly: OK"}],
                model=config.MODEL,
            ),
            timeout=60,
        )
        text = response.generations[0] if response.generations else ""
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
