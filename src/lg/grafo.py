# src/lg/grafo.py — il supervisor del repository, con il flusso deciso dal codice e la sosta dentro
import json
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any, Protocol, cast
from uuid import uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import ValidationError

from src.agents.approval import RIFIUTO
from src.agents.deps import Deps
from src.agents.loop import BUDGET_PER_RUN, PREZZI_PER_1K
from src.agents.supervisor import PROMPT_SINTESI, SPECIALISTI
from src.agents.tools import SegnalazioneArgs, _sopra_soglia, build_tools_for
from src.auth.deps import UserContext
from src.config import settings
from src.lc.agente import chiamate_vere, come_e_finita
from src.lc.strumenti import in_fila
from src.lg.stato import Contesto, Contributo, Decisione, Instradamento, StatoBanca

MAX_PASSI = 12
PASSI_SPECIALISTA = 4
ISTRADAMENTI: tuple[Instradamento, ...] = (
    "dati_conto",
    "policy",
    "entrambi",
    "segnalazione",
    "istruttoria",
)

PERCORSI: dict[Instradamento, list[str]] = {
    "dati_conto": ["dati_conto"],
    "policy": ["policy"],
    "entrambi": ["dati_conto", "policy"],
    "segnalazione": ["dati_conto", "policy", "prepara", "chiedi", "scrivi"],
    "istruttoria": ["dati_conto", "istruttoria"],
}
SERVONO_LA_PROPOSTA = {"chiedi", "scrivi"}

PROMPT_TRIAGE = """Classifica la domanda di un operatore di filiale. Rispondi con una parola sola:
dati_conto    se riguarda clienti, conti, saldi o movimenti;
policy        se riguarda regole, soglie, procedure o adempimenti;
segnalazione  se l'operatore chiede di aprire una segnalazione alla Compliance;
istruttoria   se chiede di analizzare i movimenti di un conto per capire se vanno segnalati;
entrambi      se servono dati e regole insieme, o se non sei sicuro."""

PROMPT_PREPARA = """Prepara gli argomenti di una segnalazione alla Compliance a partire dalla
domanda dell'operatore e dai dati raccolti. L'IBAN va copiato esattamente come compare nei dati
del conto; l'importo solo se la domanda o i dati lo indicano. Non inventare nulla."""

PREZZI = {**PREZZI_PER_1K, "gpt-5-mini": (Decimal("0.00023"), Decimal("0.00187"))}

PROMPT_ISTRUTTORIA = """Sei lo specialista delle istruttorie di LipariBank. Leggi i movimenti del
conto con il tool, cerca la policy che li riguarda, e di' se ci sono elementi da segnalare: quali
movimenti, con date e importi esatti, e quale documento, citato fra parentesi quadre. Non decidi tu
se aprire una segnalazione: lo decide l'operatore, e sopra soglia un responsabile."""

ETICHETTE = {
    "triage": "Sto capendo la richiesta",
    "dati_conto": "Sto leggendo i conti",
    "policy": "Sto cercando nelle policy",
    "istruttoria": "Sto analizzando i movimenti",
    "prepara": "Sto preparando la segnalazione",
    "chiedi": "La segnalazione aspetta un responsabile",
    "scrivi": "Sto aprendo la segnalazione",
    "sintesi": "Sto scrivendo la risposta",
    "chiusura": "Chiudo con quello che ho",
}

STILI = {
    "breve": " Rispondi in tre frasi al massimo, con i numeri esatti.",
    "dettagliato": " Rispondi con tutti i dati dei contributi, in un elenco.",
}


class Nodo(Protocol):
    def __call__(self, state: StatoBanca) -> Awaitable[dict[str, Any]]: ...


def avanza(nodo: str) -> None:
    get_stream_writer()({"fase": ETICHETTE[nodo]})


def costo(messaggi: list[BaseMessage], modello: str) -> Decimal:
    ingresso, uscita = PREZZI[modello]
    totale = Decimal("0")
    for m in messaggi:
        uso = m.usage_metadata if isinstance(m, AIMessage) else None
        if uso:
            totale += (uso["input_tokens"] * ingresso + uso["output_tokens"] * uscita) / 1000
    return totale


def successori(nodo: str) -> list[str]:
    dopo = {"sintesi", "chiusura"}
    for percorso in PERCORSI.values():
        riga = ["triage", *percorso]
        if nodo in riga and riga.index(nodo) + 1 < len(riga):
            dopo.add(riga[riga.index(nodo) + 1])
    return sorted(dopo)


def instrada(state: StatoBanca) -> str:
    if state["costo_eur"] > BUDGET_PER_RUN:
        return "chiusura"
    if state["passi"] >= MAX_PASSI:
        return "chiusura"
    for nodo in PERCORSI[state["instradamento"]]:
        if nodo in state["visitati"]:
            continue
        if nodo in SERVONO_LA_PROPOSTA and not state.get("proposta"):
            continue
        return nodo
    return "sintesi"


def chiudi(state: StatoBanca) -> dict[str, Any]:
    sforato = state.get("costo_eur", Decimal("0")) > BUDGET_PER_RUN
    fatti = [c["contenuto"] for c in state.get("contributi", []) if c["completo"]]
    mancano = [
        n
        for n in PERCORSI[state.get("instradamento", "entrambi")]
        if n not in state.get("visitati", [])
    ]
    testo = "Non ho completato la richiesta: " + (
        "il budget previsto si è esaurito." if sforato else "i passi previsti si sono esauriti."
    )
    if fatti:
        testo += " Quello che ho verificato: " + " ".join(fatti)
    if mancano:
        testo += " Resta da fare: " + ", ".join(mancano) + "."
    return {
        "risposta": testo,
        "stopped_by": "budget" if sforato else "max_steps",
        "visitati": ["chiusura"],
    }


def costruisci_grafo(
    user: UserContext,
    deps: Deps,
    llm: BaseChatModel,
    llm_triage: BaseChatModel,
    checkpointer: BaseCheckpointSaver[Any] | None,
    modello: str = "gpt-4o-mini",
    modello_triage: str = "gpt-4o-mini",
    llm_ragiona: BaseChatModel | None = None,
    modello_ragiona: str = "gpt-5-mini",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    tools = build_tools_for(user, deps)
    by_name = {t.name: t for t in tools}

    async def triage(state: StatoBanca) -> dict[str, Any]:
        avanza("triage")
        breve = llm_triage.bind(max_tokens=5)
        r = await breve.ainvoke([SystemMessage(PROMPT_TRIAGE), HumanMessage(state["domanda"])])
        scelta = r.text.strip().lower()
        if scelta not in ISTRADAMENTI:
            scelta = "entrambi"
        return {
            "instradamento": scelta,
            "passi": 1,
            "costo_eur": costo([r], modello_triage),
            "visitati": ["triage"],
        }

    def specialista(nome: str) -> Nodo:
        s = SPECIALISTI[nome]
        agente = create_agent(
            llm,
            in_fila([by_name[t] for t in s.tool_names]),
            system_prompt=s.system_prompt,
            middleware=[ModelCallLimitMiddleware(run_limit=PASSI_SPECIALISTA, exit_behavior="end")],
        )

        async def nodo(state: StatoBanca) -> dict[str, Any]:
            avanza(nome)
            out = await agente.ainvoke({"messages": [HumanMessage(state["domanda"])]})
            vere = chiamate_vere(out["messages"])
            uscita, testo = come_e_finita(out)
            contributo: Contributo = {
                "specialista": s.nome,
                "completo": uscita == "model",
                "contenuto": testo,
                "tool_calls": [c["name"] for m in vere for c in m.tool_calls],
            }
            return {
                "contributi": [contributo],
                "passi": len(vere),
                "costo_eur": costo(out["messages"], modello),
                "visitati": [nome],
            }

        return nodo

    async def prepara(state: StatoBanca) -> dict[str, Any]:
        avanza("prepara")
        estrattore = llm.with_structured_output(
            SegnalazioneArgs, method="function_calling", include_raw=True
        )
        materiale = json.dumps(
            {"domanda": state["domanda"], "contributi": state["contributi"]},
            ensure_ascii=False,
        )
        out = cast(
            dict[str, Any],
            await estrattore.ainvoke([SystemMessage(PROMPT_PREPARA), HumanMessage(materiale)]),
        )
        args = out["parsed"]
        aggiornamento: dict[str, Any] = {
            "passi": 1,
            "costo_eur": costo([out["raw"]], modello),
            "visitati": ["prepara"],
        }
        if isinstance(args, SegnalazioneArgs):
            aggiornamento["proposta"] = args.model_dump(mode="json")
        else:
            aggiornamento["contributi"] = [
                {
                    "specialista": "segnalazione",
                    "completo": False,
                    "contenuto": "La segnalazione non è stata preparata: mancano dati validi.",
                    "tool_calls": [],
                }
            ]
        return aggiornamento

    def chiedi(state: StatoBanca) -> dict[str, Any]:
        args = SegnalazioneArgs.model_validate(state["proposta"])
        if not _sopra_soglia(args):
            sotto: Decisione = {"approvato": True, "da": None, "motivo": None}
            return {"decisione": sotto, "visitati": ["chiedi"]}
        avanza("chiedi")
        risposta = interrupt(
            {
                "azione": "apri_segnalazione_compliance",
                "conto": args.account_id,
                "importo": str(args.importo) if args.importo is not None else "non indicato",
                "motivo": args.motivo,
                "richiesto_da": state["richiedente"],
            }
        )
        grezza = risposta if isinstance(risposta, dict) else {}
        decisione: Decisione = {
            "approvato": grezza.get("approvato") is True,
            "da": grezza.get("da"),
            "motivo": grezza.get("motivo") if grezza else "decisione non leggibile",
        }
        return {"decisione": decisione, "visitati": ["chiedi"]}

    async def scrivi(state: StatoBanca) -> dict[str, Any]:
        avanza("scrivi")
        decisione = state["decisione"]
        if decisione["approvato"]:
            try:
                args = SegnalazioneArgs.model_validate(state["proposta"])
            except ValidationError:
                esito = "La segnalazione non è stata aperta: argomenti non validi."
            else:
                esito = await by_name["apri_segnalazione_compliance"].run(args)
        else:
            esito = RIFIUTO.format(
                da=decisione["da"] or "di turno",
                motivo=decisione["motivo"] or "non indicato",
            )
        contributo: Contributo = {
            "specialista": "segnalazione",
            "completo": True,
            "contenuto": esito,
            "tool_calls": ["apri_segnalazione_compliance"] if decisione["approvato"] else [],
        }
        return {"contributi": [contributo], "visitati": ["scrivi"]}

    async def istruttoria(state: StatoBanca, runtime: Runtime[Contesto]) -> dict[str, Any]:
        avanza("istruttoria")
        contesto = runtime.context or Contesto()
        modello_del_giorno = (
            llm_ragiona.model_copy(
                update={
                    "reasoning_effort": contesto.sforzo,
                    "max_tokens": contesto.max_token_istruttoria,
                }
            )
            if llm_ragiona
            else llm
        )
        agente = create_agent(
            modello_del_giorno,
            in_fila([by_name[t] for t in ("list_recent_movements", "search_documents")]),
            system_prompt=PROMPT_ISTRUTTORIA,
            middleware=[ModelCallLimitMiddleware(run_limit=PASSI_SPECIALISTA, exit_behavior="end")],
        )
        materiale = json.dumps(
            {"domanda": state["domanda"], "contributi": state["contributi"]},
            ensure_ascii=False,
        )
        out = await agente.ainvoke({"messages": [HumanMessage(materiale)]})
        vere = chiamate_vere(out["messages"])
        uscita, testo = come_e_finita(out)
        if uscita == "model" and not testo.strip():
            testo = "L'istruttoria non ha prodotto una risposta entro il budget di ragionamento."
            uscita = "max_steps"
        contributo: Contributo = {
            "specialista": "istruttoria",
            "completo": uscita == "model",
            "contenuto": testo,
            "tool_calls": [c["name"] for m in vere for c in m.tool_calls],
        }
        return {
            "contributi": [contributo],
            "passi": len(vere),
            "costo_eur": costo(out["messages"], modello_ragiona if llm_ragiona else modello),
            "visitati": ["istruttoria"],
        }

    def chiusura(state: StatoBanca) -> dict[str, Any]:
        avanza("chiusura")
        return chiudi(state)

    async def sintesi(state: StatoBanca, runtime: Runtime[Contesto]) -> dict[str, Any]:
        avanza("sintesi")
        contesto = runtime.context or Contesto()
        stile = STILI[contesto.stile]
        materiale = json.dumps(
            {"domanda": state["domanda"], "contributi": state["contributi"]},
            ensure_ascii=False,
        )
        r = await llm.bind(max_tokens=500).ainvoke(
            [SystemMessage(PROMPT_SINTESI + stile), HumanMessage(materiale)]
        )
        return {
            "risposta": r.text,
            "stopped_by": "model",
            "passi": 1,
            "costo_eur": costo([r], modello),
            "visitati": ["sintesi"],
        }

    g = StateGraph(StatoBanca, context_schema=Contesto)
    g.add_node("triage", triage)
    for nome in ("dati_conto", "policy"):
        g.add_node(nome, specialista(nome))
    g.add_node("prepara", prepara)
    g.add_node("chiedi", chiedi)
    g.add_node("scrivi", scrivi)
    g.add_node("istruttoria", istruttoria)
    g.add_node("sintesi", sintesi)
    g.add_node("chiusura", chiusura)

    g.add_edge(START, "triage")
    for da in ("triage", "dati_conto", "policy", "istruttoria", "prepara", "chiedi", "scrivi"):
        g.add_conditional_edges(da, instrada, successori(da))
    g.add_edge("sintesi", END)
    g.add_edge("chiusura", END)
    return g.compile(checkpointer=checkpointer)


def stato_iniziale(domanda: str, user: UserContext) -> dict[str, Any]:
    return {"domanda": domanda, "richiedente": user.username}


def thread_per(user: UserContext) -> str:
    return f"{user.username}:{uuid4()}"


@asynccontextmanager
async def checkpointer_postgres() -> AsyncIterator[AsyncPostgresSaver]:
    dsn = settings.database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    async with AsyncPostgresSaver.from_conn_string(dsn) as saver:
        await saver.setup()
        yield saver


TABELLE_DI_LANGGRAPH = frozenset(
    {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"}
    | {"store", "store_migrations"}
)


def fuori_dalle_migration(
    oggetto: object, nome: str | None, tipo: str, riflesso: bool, confronto: object
) -> bool:
    return not (tipo == "table" and nome in TABELLE_DI_LANGGRAPH)
