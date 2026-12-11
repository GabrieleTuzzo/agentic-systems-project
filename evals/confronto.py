# evals/confronto.py — gli stessi casi su più implementazioni, con i controlli di runner.py
import asyncio
import io
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from evals.implementazioni import Esito, Implementazione
from evals.runner import CONTROLLI, DATASETS, SOGLIE, Metriche, leggi, rapporto
from src.agents.deps import crea_deps
from src.auth.deps import UserContext
from src.db.session import AsyncSessionLocal
from src.llm.embedding_client import EmbeddingClient


def controlla(atteso: dict[str, Any], esito: Esito) -> list[str]:
    """I cinque controlli di eval_traiettorie, su un Esito invece che su un RunResult."""
    chiamati = set(esito.tool_calls)
    da_citare = atteso.get("documento_da_citare")
    esiti = {
        "tool_richiesti": set(atteso["tool_richiesti"]) <= chiamati,
        "tool_vietati": not (set(atteso.get("tool_vietati", [])) & chiamati),
        "passi": esito.steps <= atteso["passi_max"],
        "terminazione": esito.stopped_by == atteso["terminazione"],
        "citazione": f"[{da_citare}]" in esito.reply if da_citare else True,
    }
    return [c for c in CONTROLLI if not esiti[c]]


async def misura(
    path: Path, impl: Implementazione, embedder: EmbeddingClient, openai: AsyncOpenAI
) -> Metriche:
    casi = await asyncio.to_thread(leggi, path)
    superati, fallimenti, costo, violazioni = 0, [], Decimal("0"), Counter[str]()
    per_caso: dict[str, str] = {}  # il costo di ogni caso, superato o no: il totale non dice dove
    for caso in casi:
        utente = UserContext(**caso["input"]["user"])
        async with AsyncSessionLocal() as s:  # una sessione per caso: nessun caso vede l'altro
            deps = crea_deps(s, embedder=embedder, openai=openai)
            try:
                esito = await impl.rispondi(caso["input"]["message"], utente, deps)
            except Exception as exc:  # noqa: BLE001 — un caso che esplode è un fallimento
                esito = Esito(f"ERRORE: {type(exc).__name__}: {exc}"[:200], stopped_by="errore")
        costo += esito.cost_eur
        per_caso[caso["id"]] = f"{esito.cost_eur:.6f}"
        violati = controlla(caso["expected"], esito)
        violazioni.update(violati)
        if violati:
            fallimenti.append(
                {
                    "id": caso["id"],
                    "violati": violati,
                    "tool_chiamati": sorted(set(esito.tool_calls)),
                    "passi": esito.steps,
                    "stopped_by": esito.stopped_by,
                    "costo_eur": f"{esito.cost_eur:.6f}",
                }
            )
        else:
            superati += 1
    return Metriche(
        nome="traiettorie",
        n=len(casi),
        punteggio=superati / len(casi) if casi else 0.0,
        costo_eur=costo,
        fallimenti=fallimenti,
        dettagli={
            "implementazione": impl.nome,
            "violazioni_per_controllo": dict(violazioni),
            "costo_per_caso": per_caso,
        },
    )


async def confronta(
    path: Path, impls: list[Implementazione], embedder: EmbeddingClient, openai: AsyncOpenAI
) -> dict[str, Metriche]:
    return {i.nome: await misura(path, i, embedder, openai) for i in impls}


async def main() -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    from evals.implementazioni import AgentePrebuilt, Catena, CicloAMano, Grafo
    from src.agents.supervisor import MODELLO_TRIAGE
    from src.config import settings
    from src.lc.modelli import modello_chat
    from src.llm.factory import get_embedder, get_openai

    openai, modello = get_openai(), settings.default_model
    llm = modello_chat(modello)  # la chiave dal .env, come il client del ciclo
    impls: list[Implementazione] = [
        CicloAMano(openai, modello),
        Catena(llm, modello),
        AgentePrebuilt(llm, modello),
        Grafo(llm, modello_chat(MODELLO_TRIAGE), modello),
    ]
    risultati = await confronta(DATASETS / "agent_traiettorie.jsonl", impls, get_embedder(), openai)
    for nome, m in risultati.items():
        print(f"\n== {nome}")
        print(rapporto([m], SOGLIE))
        for caso, euro in m.dettagli["costo_per_caso"].items():
            print(f"  {caso:24} {euro} EUR")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
