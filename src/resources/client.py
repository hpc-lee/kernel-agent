import aiohttp


class TCPClient:
    _session = None

    @classmethod
    def get_session(cls):
        if cls._session is None:
            connector = aiohttp.TCPConnector(limit=1024)
            cls._session = aiohttp.ClientSession(connector=connector)
        return cls._session

    @classmethod
    async def close_session(cls):
        if cls._session:
            await cls._session.close()
            cls._session = None
