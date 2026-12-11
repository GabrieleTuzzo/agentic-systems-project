# src/lg/delega.py
from operator import add
from typing import Annotated, Any, Literal, TypedDict

from a2a.client import Client
from a2a.helpers import get_artifact_text, get_message_text, new_text_message
from a2a.types import Role, SendMessageRequest, TaskState
from a2a.utils.errors import A2AError
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

GIRI_MAX = 3
CHIEDE = TaskState.Name(TaskState.TASK_STATE_INPUT_REQUIRED)
FINITO = TaskState.Name(TaskState.TASK_STATE_COMPLETED)
TROPPI_GIRI = (
    "L'agente dell'istruttoria continua a chiedere: la richiesta va ripresa da una persona."
)
PERSO = "TASK_PERSO"
TASK_PERSO = (
    "L'agente dell'istruttoria non ha più la richiesta: va rifatta, o ripresa da una persona."
)


class StatoDelega(TypedDict, total=False):
    richiesta: str
    task_id: str
    context_id: str
    stato: str
    domanda: str
    esito: str
    giri: Annotated[int, add]


def costruisci_delega(
    client: Client, checkpointer: BaseCheckpointSaver[Any] | None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    async def invia(state: StatoDelega) -> dict[str, Any]:
        messaggio = new_text_message(state["richiesta"], role=Role.ROLE_USER)
        if state.get("task_id"):
            messaggio.task_id, messaggio.context_id = state["task_id"], state["context_id"]
        ultimo = None
        try:
            async for risposta in client.send_message(SendMessageRequest(message=messaggio)):
                ultimo = risposta
        except A2AError:
            return {"stato": PERSO, "esito": TASK_PERSO, "domanda": "", "giri": 1}
        if ultimo is None or not ultimo.task.id:
            raise RuntimeError("l'agente non ha restituito un task")
        task = ultimo.task
        stato = TaskState.Name(task.status.state)
        aggiornamento: dict[str, Any] = {
            "task_id": task.id,
            "context_id": task.context_id,
            "stato": stato,
            "domanda": get_message_text(task.status.message) if stato == CHIEDE else "",
            "giri": 1,
        }
        if stato == FINITO:
            aggiornamento["esito"] = "\n".join(get_artifact_text(a) for a in task.artifacts)
        elif stato != CHIEDE:
            aggiornamento["esito"] = get_message_text(task.status.message) or stato
        return aggiornamento

    def chiedi(state: StatoDelega) -> dict[str, Any]:
        risposta = interrupt({"agente": "istruttoria-lipari", "domanda": state["domanda"]})
        return {"richiesta": risposta if isinstance(risposta, str) else ""}

    def troppi_giri(state: StatoDelega) -> dict[str, Any]:
        return {"esito": TROPPI_GIRI}

    def dopo_invio(state: StatoDelega) -> Literal["chiedi", "troppi_giri", "__end__"]:
        if state["stato"] != CHIEDE:
            return "__end__"
        return "chiedi" if state.get("giri", 0) < GIRI_MAX else "troppi_giri"

    g = StateGraph(StatoDelega)
    g.add_node("invia", invia)
    g.add_node("chiedi", chiedi)
    g.add_node("troppi_giri", troppi_giri)
    g.add_edge(START, "invia")
    g.add_conditional_edges("invia", dopo_invio, ["chiedi", "troppi_giri", END])
    g.add_edge("chiedi", "invia")
    g.add_edge("troppi_giri", END)
    return g.compile(checkpointer=checkpointer)
