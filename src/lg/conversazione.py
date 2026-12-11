# src/lg/conversazione.py — il grafo del G2, dentro una conversazione che dura cinquanta turni
import re
from decimal import Decimal
from operator import add
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    trim_messages,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from src.agents.deps import Deps
from src.agents.loop import PREZZI_PER_1K
from src.auth.deps import UserContext
from src.lg import memoria
from src.lg.grafo import costruisci_grafo, stato_iniziale
from src.lg.stato import Contesto

MAX_MESSAGGI = 12
SOGLIA_RIASSUNTO = MAX_MESSAGGI
SOGLIA_MESSAGGI = SOGLIA_RIASSUNTO
TOKEN_CONTESTO = 600
CLIENTE = re.compile(r"\bC-\d{5}\b")
IBAN = re.compile(r"\bIT\d{2}[A-Z]\d{10,23}\b")
PROMPT_RIASSUNTO = """Riassumi i turni precedenti della conversazione in italiano.
Mantieni cliente, conti, importi, date e decisioni già emerse. Non aggiungere fatti.
Se arriva un riassunto precedente, aggiornalo con i nuovi turni invece di ricominciare."""


class Fatti(TypedDict):
    cliente: str | None
    conti: list[str]


class StatoConversazione(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    fatti: Fatti
    turni: Annotated[int, add]
    costo_eur: Annotated[Decimal, add]
    preferenze: dict[str, Any]
    riassunto: str


def aggiorna_fatti(fatti: Fatti | None, domanda: str, risposta: str) -> Fatti:
    prima = fatti or {"cliente": None, "conti": []}
    nominati = CLIENTE.findall(domanda)
    conti = list(dict.fromkeys([*prima["conti"], *IBAN.findall(risposta)]))[-10:]
    return {"cliente": nominati[-1] if nominati else prima["cliente"], "conti": conti}


def domanda_con_contesto(
    messaggi: list[AnyMessage],
    fatti: Fatti | None,
    domanda: str,
    riassunto: str = "",
) -> str:
    recenti = trim_messages(
        messaggi[:-1],
        max_tokens=TOKEN_CONTESTO,
        token_counter="approximate",
        strategy="last",
        start_on="human",
    )
    righe = []
    if riassunto:
        righe.append("Riassunto della conversazione:\n" + riassunto)
    if fatti and fatti["cliente"]:
        righe.append(f"Il cliente di cui si parla: {fatti['cliente']}.")
    if fatti and fatti["conti"]:
        righe.append("Conti già nominati: " + ", ".join(fatti["conti"]) + ".")
    for m in recenti:
        chi = "operatore" if isinstance(m, HumanMessage) else "assistente"
        righe.append(f"{chi}: {m.text}")
    if not righe:
        return domanda
    return (
        "Contesto della conversazione:\n" + "\n".join(righe) + f"\n\nDomanda di adesso: {domanda}"
    )


def costo_risposta(messaggi: list[AnyMessage], llm: BaseChatModel) -> Decimal:
    modello = getattr(llm, "model_name", None) or getattr(llm, "model", "gpt-4o-mini")
    prezzi = getattr(llm, "prezzi", None)
    if prezzi is not None:
        ingresso, uscita = prezzi[modello]
    else:
        ingresso, uscita = PREZZI_PER_1K.get(str(modello), PREZZI_PER_1K["gpt-4o-mini"])
    totale = Decimal("0")
    for messaggio in messaggi:
        uso = messaggio.usage_metadata if isinstance(messaggio, AIMessage) else None
        if uso:
            totale += (
                uso["input_tokens"] * ingresso + uso["output_tokens"] * uscita
            ) / 1000
    return totale


def costruisci_conversazione(
    user: UserContext,
    deps: Deps,
    llm: BaseChatModel,
    llm_triage: BaseChatModel,
    store: BaseStore,
    checkpointer: BaseCheckpointSaver[Any] | None,
    llm_ragiona: BaseChatModel | None = None,
    modalita: Literal["riassunto", "potatura"] = "riassunto",
) -> CompiledStateGraph[Any, Any, Any, Any]:
    banca = costruisci_grafo(user, deps, llm, llm_triage, None, llm_ragiona=llm_ragiona)

    async def ricorda(state: StatoConversazione) -> dict[str, Any]:
        preferenze = await memoria.leggi(store, user)
        return {"preferenze": preferenze.model_dump(), "riassunto": state.get("riassunto", "")}

    async def turno(state: StatoConversazione) -> dict[str, Any]:
        domanda = state["messages"][-1].text
        testo = domanda_con_contesto(
            state["messages"],
            state.get("fatti"),
            domanda,
            state.get("riassunto", ""),
        )
        stile = memoria.Preferenze.model_validate(state["preferenze"]).formato
        out = await banca.ainvoke(stato_iniziale(testo, user), context=Contesto(stile=stile))
        return {
            "messages": [AIMessage(out["risposta"])],
            "fatti": aggiorna_fatti(state.get("fatti"), domanda, out["risposta"]),
            "turni": 1,
            "costo_eur": out["costo_eur"],
        }

    async def riassumi(state: StatoConversazione) -> dict[str, Any]:
        vecchi = state["messages"][:-MAX_MESSAGGI]
        if not vecchi:
            return {}
        righe = []
        precedente = state.get("riassunto", "")
        if precedente:
            righe.append("Riassunto precedente:\n" + precedente)
        for messaggio in vecchi:
            chi = "operatore" if isinstance(messaggio, HumanMessage) else "assistente"
            righe.append(f"{chi}: {messaggio.text}")
        risposta = await llm.bind(max_tokens=300).ainvoke(
            [
                SystemMessage(PROMPT_RIASSUNTO),
                HumanMessage("\n".join(righe)),
            ]
        )
        return {
            "riassunto": risposta.text,
            "messages": [RemoveMessage(id=m.id) for m in vecchi if m.id],
            "costo_eur": costo_risposta([risposta], llm),
        }

    def pota(state: StatoConversazione) -> dict[str, Any]:
        vecchi = state["messages"][:-MAX_MESSAGGI]
        return {"messages": [RemoveMessage(id=m.id) for m in vecchi if m.id]} if vecchi else {}

    g = StateGraph(StatoConversazione)
    g.add_node("ricorda", ricorda)
    g.add_node("turno", turno)
    if modalita == "potatura":
        g.add_node("pota", pota)
    else:
        g.add_node("riassumi", riassumi)
    g.add_edge(START, "ricorda")
    g.add_edge("ricorda", "turno")
    if modalita == "potatura":
        g.add_edge("turno", "pota")
        g.add_edge("pota", END)
    else:
        g.add_edge("turno", "riassumi")
        g.add_edge("riassumi", END)
    return g.compile(checkpointer=checkpointer)


def thread_della_sessione(user: UserContext, sessione: str) -> str:
    return f"{user.username}:{sessione}"
