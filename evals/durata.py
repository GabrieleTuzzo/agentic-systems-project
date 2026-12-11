# evals/durata.py — una conversazione di cinquanta turni
import asyncio
import io
import sys
from dataclasses import dataclass
from decimal import Decimal
from typing import Any
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.memory import InMemoryStore

CLIENTE = "C-10234"
SONDA = "Di quale cliente stiamo parlando, e quali sono i suoi conti?"
PRIMO_TURNO = f"Parliamo del cliente {CLIENTE}: quali conti ha?"
DOMANDE = [
    "Il saldo del conto principale?",
    "E l'altro conto?",
    "Gli ultimi cinque movimenti del conto principale.",
    "Cosa dice la policy sui bonifici verso l'estero?",
    "Grazie. Mi ridai il saldo del conto principale?",
    "Ci sono addebiti ricorrenti sul principale?",
    "E sull'altro conto, gli ultimi movimenti?",
    "Quali commissioni paga per un bonifico allo sportello?",
]


def domanda_del_turno(indice: int) -> str:
    """Al primo giro il cliente si nomina una volta:
    alle sonde deve restare nei fatti o nel riassunto."""
    if indice == 0:
        return PRIMO_TURNO
    if indice % 10 == 9:
        return SONDA
    return DOMANDE[(indice - 1) % len(DOMANDE)]


@dataclass(frozen=True)
class Riga:
    turno: int
    messaggi: int
    cliente: str | None
    costo_eur: Decimal
    sonda: bool | None


async def misura(
    conv: CompiledStateGraph[Any, Any, Any, Any],
    config: RunnableConfig,
    turni: int = 50,
) -> list[Riga]:
    righe = []
    for i in range(turni):
        domanda = domanda_del_turno(i)
        out = await conv.ainvoke({"messages": [HumanMessage(domanda)]}, config)
        risposta = out["messages"][-1].text
        righe.append(
            Riga(
                turno=out["turni"],
                messaggi=len(out["messages"]),
                cliente=out["fatti"]["cliente"],
                costo_eur=out["costo_eur"],
                sonda=CLIENTE in risposta if domanda == SONDA else None,
            )
        )
    return righe


def rapporto(righe: list[Riga], blocco: int = 10) -> str:
    testo = ["turno | messaggi nello stato | cliente nei fatti | costo del blocco | costo totale"]
    precedente = Decimal("0")
    for r in righe[blocco - 1 :: blocco]:
        testo.append(
            f"{r.turno:5} | {r.messaggi:20} | {r.cliente or '-':17} | "
            f"{r.costo_eur - precedente:16.4f} | {r.costo_eur:.4f}"
        )
        precedente = r.costo_eur
    sonde = [r.sonda for r in righe if r.sonda is not None]
    testo.append(f"sonde con il cliente nella risposta: {sum(sonde)} su {len(sonde)}")
    return "\n".join(testo)


def rapporto_comparato(
    potatura: list[Riga],
    riassunto: list[Riga],
    blocco: int = 10,
) -> str:
    testo = [
        "strategia | sonde superate | costo del blocco | costo totale",
    ]
    for nome, righe in (("potatura", potatura), ("riassunto", riassunto)):
        sonde = [r.sonda for r in righe if r.sonda is not None]
        ultima = righe[-1].costo_eur if righe else Decimal("0")
        blocchi = [
            r.costo_eur - (
                righe[i - blocco].costo_eur
                if i >= blocco
                else Decimal("0")
            )
            for i, r in enumerate(righe)
            if (i + 1) % blocco == 0
        ]
        costo_blocco = " | ".join(f"{c:.4f}" for c in blocchi)
        testo.append(
            f"{nome:9} | {sum(sonde)} su {len(sonde):2} | "
            f"{costo_blocco or '-':32} | {ultima:.4f}"
        )
    return "\n".join(testo)


async def main() -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    from src.agents.deps import crea_deps
    from src.agents.supervisor import MODELLO_TRIAGE
    from src.auth.deps import UserContext
    from src.config import settings
    from src.db.session import AsyncSessionLocal
    from src.lc.modelli import modello_chat
    from src.lg.conversazione import costruisci_conversazione, thread_della_sessione
    from src.llm.factory import get_embedder, get_openai

    marco = UserContext(username="mbianchi", role="operator")
    async with AsyncSessionLocal() as s:
        deps = crea_deps(s, embedder=get_embedder(), openai=get_openai())
        conv_potatura = costruisci_conversazione(
            marco,
            deps,
            modello_chat(settings.default_model),
            modello_chat(MODELLO_TRIAGE),
            InMemoryStore(),
            InMemorySaver(),
            modalita="potatura",
        )
        conv_riassunto = costruisci_conversazione(
            marco,
            deps,
            modello_chat(settings.default_model),
            modello_chat(MODELLO_TRIAGE),
            InMemoryStore(),
            InMemorySaver(),
            modalita="riassunto",
        )
        config_potatura: RunnableConfig = {
            "configurable": {"thread_id": thread_della_sessione(marco, str(uuid4()))}
        }
        config_riassunto: RunnableConfig = {
            "configurable": {"thread_id": thread_della_sessione(marco, str(uuid4()))}
        }
        righe_potatura = await misura(conv_potatura, config_potatura)
        righe_riassunto = await misura(conv_riassunto, config_riassunto)
        print(rapporto(righe_potatura))
        print(rapporto(righe_riassunto))
        print(rapporto_comparato(righe_potatura, righe_riassunto))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
