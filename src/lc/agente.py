# src/lc/agente.py — lo stesso agente del ciclo, costruito con create_agent
from decimal import Decimal
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
)
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from src.agents.prompts import AGENT_SYSTEM
from src.agents.registry import Tool
from src.lc.strumenti import in_fila, quando

TETTO = (
    "Non ho completato la richiesta entro i passi previsti: la risposta non c'è. "
    "Riformula la domanda in modo più specifico, o dividila in domande più semplici."
)

PROMPT_RISPOSTA_TIPIZZATA = """Per la risposta finale usa i campi strutturati: riporta solo gli
importi letti dai tool o dai documenti. Se un importo richiesto non è disponibile, usa
valore=null (oppure lascia importi vuoto) e imposta completo=false. Non inventare un valore per
riempire lo schema; completo=true solo se tutti i dati richiesti sono disponibili."""


class ImportoRisposta(BaseModel):
    voce: str = Field(description="Che cosa misura l'importo.")
    valore: Decimal | None = Field(
        default=None, description="Importo esatto, oppure null se il dato non è disponibile."
    )
    valuta: str | None = Field(default=None, description="Codice valuta, per esempio EUR.")


class RispostaAgente(BaseModel):
    testo: str = Field(
        description="Risposta breve in italiano, senza aggiungere dati non verificati."
    )
    importi: list[ImportoRisposta] = Field(default_factory=list)
    fonti: list[str] = Field(
        default_factory=list, description="Tool o identificativi dei documenti usati."
    )
    completo: bool = Field(
        description="False se uno o più dati richiesti non sono disponibili o manca una risposta."
    )


def costruisci_agente(
    llm: BaseChatModel,
    tools: list[Tool],
    checkpointer: BaseCheckpointSaver[Any],
    max_steps: int = 6,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """I tool arrivano già costruiti per l'operatore: da qui in poi l'identità non passa."""
    # due middleware di tipi generici diversi: senza l'annotazione mypy rifiuta la lista
    middleware: list[AgentMiddleware[Any, Any]] = [
        # thread_limit, non run_limit: dopo una sosta la ripresa è un'invocazione nuova, e
        # run_limit ripartirebbe da zero; il ciclo del repository conta anche i passi di prima
        ModelCallLimitMiddleware(thread_limit=max_steps, exit_behavior="end"),
        HumanInTheLoopMiddleware(
            interrupt_on={
                t.name: {"allowed_decisions": ["approve", "reject"], "when": quando(t)}
                for t in tools
                if t.scrive  # chi non dichiara di leggere è trattato come chi scrive
            }
        ),
    ]
    return create_agent(
        llm,
        in_fila(tools),  # una fila sola: le chiamate dello stesso passo condividono la sessione
        system_prompt=f"{AGENT_SYSTEM}\n\n{PROMPT_RISPOSTA_TIPIZZATA}",
        middleware=middleware,
        checkpointer=checkpointer,  # senza, la sosta non ha dove aspettare
        response_format=ToolStrategy(RispostaAgente, handle_errors=False),
    )


def chiamate_vere(messaggi: list[BaseMessage]) -> list[AIMessage]:
    """Le risposte del provider. Quando scatta il tetto il middleware scrive un messaggio
    dell'assistente anche lui, ma non viene dal provider: non ha usage_metadata."""
    return [m for m in messaggi if isinstance(m, AIMessage) and m.usage_metadata]


def come_e_finita(stato: dict[str, Any]) -> tuple[str, str]:
    """(stopped_by, testo), con gli stessi nomi del ciclo del repository."""
    if stato.get("__interrupt__"):
        return "awaiting_approval", "In attesa di approvazione."
    if isinstance(stato.get("structured_response"), RispostaAgente):
        return "model", stato["structured_response"].testo
    messaggi: list[BaseMessage] = stato["messages"]
    ultima = messaggi[-1] if messaggi else None
    if isinstance(ultima, AIMessage) and ultima.usage_metadata and not ultima.tool_calls:
        return "errore", "Risposta strutturata non prodotta."
    return "max_steps", TETTO  # il tetto non è una risposta, anche se il middleware ne scrive una
