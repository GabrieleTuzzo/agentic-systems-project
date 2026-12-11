import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from mcp.shared.exceptions import MCPError

from src.agents.mcp_client import tools_dal_server
from src.agents.registry import Tool
from src.exceptions import AppError

logger = logging.getLogger(__name__)


class ServerMcpNonDisponibileError(AppError):
    def __init__(self) -> None:
        super().__init__(503, "MCP_NON_DISPONIBILE", "Il servizio dei conti non è disponibile.")


def trasporto_per(url: str, token: str) -> StreamableHttpTransport:
    return StreamableHttpTransport(url, headers={"Authorization": f"Bearer {token}"})


@asynccontextmanager
async def collegati(
    trasporto: StreamableHttpTransport,
) -> AsyncIterator[Client[StreamableHttpTransport]]:
    pila = AsyncExitStack()
    try:
        client = await pila.enter_async_context(Client(trasporto))
    except (MCPError, OSError) as e:
        logger.error(
            "mcp_non_disponibile", extra={"url": trasporto.url, "errore": type(e).__name__}
        )
        raise ServerMcpNonDisponibileError() from e
    async with pila:
        yield client


async def tools_remoti(client: Client[Any], prefisso: str) -> list[Tool]:
    return [replace(t, name=f"{prefisso}__{t.name}") for t in await tools_dal_server(client)]
