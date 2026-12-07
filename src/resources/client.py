import aiohttp

# The compile server is uvicorn with its default timeout_keep_alive of 5 s.
# An LLM generation can leave this session idle for minutes; an idle pooled
# connection would then be dead when the next /lint or /compile reuses it.
# Discard idle connections before the server does. Requests still pass their
# own business timeout (lint 120 s, compile 600 s) to session.post(), so
# there is no shorter session-wide ClientTimeout to mismatch.
KEEPALIVE_TIMEOUT_S = 4.0


def build_connector() -> aiohttp.TCPConnector:
    return aiohttp.TCPConnector(
        limit=1024,
        keepalive_timeout=KEEPALIVE_TIMEOUT_S,
    )


class TCPClient:
    _session = None

    @classmethod
    def get_session(cls):
        if cls._session is None:
            cls._session = aiohttp.ClientSession(
                connector=build_connector()
            )
        return cls._session

    @classmethod
    async def close_session(cls):
        if cls._session:
            await cls._session.close()
            cls._session = None
