# src/lg/memoria.py — cosa l'assistente ricorda di un operatore fra una conversazione e l'altra
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from langgraph.store.base import BaseStore, TTLConfig
from langgraph.store.postgres.aio import AsyncPostgresStore
from pydantic import BaseModel, ConfigDict

from src.auth.deps import UserContext
from src.config import settings

GIORNI = 90
CHIAVE = "operatore"


class Preferenze(BaseModel):
    model_config = ConfigDict(extra="forbid")

    formato: Literal["breve", "dettagliato"] = "breve"


def namespace(user: UserContext) -> tuple[str, str]:
    return ("preferenze", user.username)


async def leggi(store: BaseStore, user: UserContext) -> Preferenze:
    voce = await store.aget(namespace(user), CHIAVE)
    return Preferenze.model_validate(voce.value) if voce else Preferenze()


async def salva(store: BaseStore, user: UserContext, preferenze: Preferenze) -> None:
    await store.aput(namespace(user), CHIAVE, preferenze.model_dump())


async def dimentica(store: BaseStore, user: UserContext) -> None:
    await store.adelete(namespace(user), CHIAVE)


@asynccontextmanager
async def store_postgres(
    scadenza_minuti: float = GIORNI * 24 * 60,
) -> AsyncIterator[AsyncPostgresStore]:
    dsn = settings.database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    ttl: TTLConfig = {
        "default_ttl": scadenza_minuti,
        "refresh_on_read": False,
        "omit_expired": True,
    }
    async with AsyncPostgresStore.from_conn_string(dsn, ttl=ttl) as store:
        await store.setup()
        await store.start_ttl_sweeper()
        try:
            yield store
        finally:
            await store.stop_ttl_sweeper()
