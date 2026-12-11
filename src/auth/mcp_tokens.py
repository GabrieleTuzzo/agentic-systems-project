# src/auth/mcp_tokens.py - i token per i server pubblicati
import hashlib
import hmac
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt

from src.auth.deps import UserContext
from src.auth.tokens import ALGORITHM
from src.config import settings
from src.exceptions import AppError

EMITTENTE = os.environ.get("LIPARI_EMITTENTE", "http://127.0.0.1:8000").rstrip("/") + "/"
RISORSA_MCP = os.environ.get("LIPARI_MCP_URL", "http://127.0.0.1:8200/mcp")
RISORSA_A2A = os.environ.get("LIPARI_A2A_URL", "http://127.0.0.1:8300")
DURATA = timedelta(minutes=10)

SCOPE_DEL_RUOLO: dict[str, frozenset[str]] = {
    "operator": frozenset({"conti:leggi", "policy:leggi", "istruttoria:chiedi"}),
    "compliance_lead": frozenset({"policy:leggi", "istruttoria:chiedi"}),
    "risk_lead": frozenset({"policy:leggi"}),
}
SCOPE_DELLA_RISORSA: dict[str, frozenset[str]] = {
    RISORSA_MCP: frozenset({"conti:leggi", "policy:leggi"}),
    RISORSA_A2A: frozenset({"istruttoria:chiedi"}),
}


@dataclass(frozen=True)
class ClienteRegistrato:
    descrizione: str
    risorse: frozenset[str]
    scope: frozenset[str]


CLIENTI: dict[str, ClienteRegistrato] = {
    "assistente-filiale": ClienteRegistrato(
        "il grafo dell'assistente di filiale",
        frozenset({RISORSA_MCP, RISORSA_A2A}),
        frozenset({"conti:leggi", "policy:leggi", "istruttoria:chiedi"}),
    ),
    "supporto-procedure": ClienteRegistrato(
        "l'assistente del supporto",
        frozenset({RISORSA_MCP}),
        frozenset({"policy:leggi"}),
    ),
    "agente-compliance": ClienteRegistrato(
        "l'agente della Compliance",
        frozenset({RISORSA_A2A}),
        frozenset({"istruttoria:chiedi"}),
    ),
}


class TokenNegatoError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(403, "TOKEN_NEGATO", message)


class ClientNonAutenticatoError(AppError):
    def __init__(self) -> None:
        super().__init__(401, "CLIENT_NON_AUTENTICATO", "Client non autenticato.")


def segreto_del_client(client_id: str) -> str:
    return hmac.new(
        settings.jwt_secret.encode(), f"client:{client_id}".encode(), hashlib.sha256
    ).hexdigest()


def autentica_client(client_id: str, segreto: str) -> None:
    atteso = segreto_del_client(client_id) if client_id in CLIENTI else ""
    if not atteso or not hmac.compare_digest(segreto, atteso):
        raise ClientNonAutenticatoError()


def emetti(user: UserContext, client_id: str, risorsa: str) -> tuple[str, frozenset[str]]:
    cliente = CLIENTI.get(client_id)
    if cliente is None:
        raise TokenNegatoError("client non registrato")
    if risorsa not in cliente.risorse:
        raise TokenNegatoError("servizio non previsto per questo client")
    concessi = (
        cliente.scope
        & SCOPE_DEL_RUOLO.get(user.role, frozenset())
        & SCOPE_DELLA_RISORSA.get(risorsa, frozenset())
    )
    if not concessi:
        raise TokenNegatoError("nessuno scope concedibile")
    adesso = datetime.now(UTC)
    payload: dict[str, Any] = {
        "iss": EMITTENTE,
        "sub": user.username,
        "role": user.role,
        "aud": risorsa,
        "azp": client_id,
        "scope": " ".join(sorted(concessi)),
        "iat": adesso,
        "exp": adesso + DURATA,
        "jti": str(uuid.uuid4()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=ALGORITHM), concessi


if __name__ == "__main__":
    nome = sys.argv[1] if len(sys.argv) > 1 else ""
    if nome not in CLIENTI:
        print(f"client sconosciuto; quelli registrati: {', '.join(sorted(CLIENTI))}")
        raise SystemExit(1)
    print(segreto_del_client(nome))
