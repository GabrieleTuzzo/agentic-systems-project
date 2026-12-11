# src/lg/stato.py — il contratto fra i nodi: cosa entra, cosa si accumula, cosa si decide
from dataclasses import dataclass
from decimal import Decimal
from operator import add
from typing import Annotated, Any, Literal, TypedDict

Instradamento = Literal["dati_conto", "policy", "entrambi", "segnalazione", "istruttoria"]
Uscita = Literal["model", "budget", "max_steps"]
Specialista = Literal["dati_conto", "policy", "segnalazione", "istruttoria"]


class Contributo(TypedDict):
    """Quello che un nodo consegna alla sintesi: dati che il codice sa leggere, non prosa."""

    specialista: Specialista
    completo: bool
    contenuto: str
    tool_calls: list[str]


class Decisione(TypedDict):
    approvato: bool
    da: str | None
    motivo: str | None


class StatoBanca(TypedDict):
    domanda: str
    richiedente: str

    contributi: Annotated[list[Contributo], add]
    visitati: Annotated[list[str], add]
    passi: Annotated[int, add]
    costo_eur: Annotated[Decimal, add]

    instradamento: Instradamento
    proposta: dict[str, Any] | None
    decisione: Decisione
    risposta: str
    stopped_by: Uscita


@dataclass(frozen=True)
class Contesto:
    """Quello che vale per un'invocazione e non è stato del grafo."""

    stile: Literal["breve", "dettagliato"] = "breve"
    sforzo: Literal["minimal", "low", "medium", "high"] = "low"
    max_token_istruttoria: int = 4000
