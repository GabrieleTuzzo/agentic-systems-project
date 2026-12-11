# src/lg/tempo.py — tornare indietro su un'esecuzione
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph


@dataclass(frozen=True)
class Passo:
    config: RunnableConfig
    step: int
    prossimo: tuple[str, ...]
    visitati: list[str]
    costo_eur: Decimal


async def cronologia(
    grafo: CompiledStateGraph[Any, Any, Any, Any], config: RunnableConfig
) -> list[Passo]:
    passi = [
        Passo(
            config=s.config,
            step=int(s.metadata.get("step", -1)) if s.metadata else -1,
            prossimo=tuple(s.next),
            visitati=list(s.values.get("visitati", [])),
            costo_eur=s.values.get("costo_eur", Decimal("0")),
        )
        async for s in grafo.aget_state_history(config)
    ]
    return list(reversed(passi))


async def prova_da(
    grafo: CompiledStateGraph[Any, Any, Any, Any],
    passo: Passo,
    modifica: dict[str, Any],
) -> dict[str, Any]:
    ramo = await grafo.aupdate_state(passo.config, modifica)
    return await grafo.ainvoke(None, ramo, interrupt_before=["scrivi"])
