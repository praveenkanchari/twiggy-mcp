"""Official Python MCP SDK Streamable HTTP client wrapper."""
from typing import Any, Dict, List
from ..config import settings

class TwiggyMCPClient:
    def __init__(self, server_url: str | None = None, bearer_token: str = "") -> None:
        self.server_url = server_url or settings.mcp_server_url
        self.bearer_token = bearer_token

    async def list_tools(self) -> List[Dict[str, Any]]:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        headers = {"Authorization": f"Bearer {self.bearer_token}"} if self.bearer_token else {}
        async with streamablehttp_client(self.server_url, headers=headers) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                res = await session.list_tools()
                return [t.model_dump() for t in res.tools]

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        headers = {"Authorization": f"Bearer {self.bearer_token}"} if self.bearer_token else {}
        args = dict(arguments)
        args.setdefault("bearer_token", self.bearer_token)
        async with streamablehttp_client(self.server_url, headers=headers) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await session.call_tool(name, args)
