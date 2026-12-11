# tests/test_g4_pubblicare.py
from datetime import UTC, datetime
from pathlib import Path

import jwt
import pytest

from liparibank_a2a.agente import crea_app
from liparibank_mcp.pubblico import crea_server
from src.auth.deps import UserContext
from src.auth.mcp_tokens import (
    DURATA,
    EMITTENTE,
    RISORSA_A2A,
    RISORSA_MCP,
    TokenNegatoError,
    emetti,
)
from src.auth.tokens import ALGORITHM
from src.config import settings

RADICE = Path(__file__).resolve().parents[1]
MARCO = UserContext(username="mbianchi", role="operator")
LEAD = UserContext(username="lverdi", role="risk_lead")
GIULIA = UserContext(username="grossi", role="compliance_lead")


def test_lo_scope_e_l_intersezione_fra_client_ruolo_e_servizio() -> None:
    assert emetti(MARCO, "supporto-procedure", RISORSA_MCP)[1] == {"policy:leggi"}
    assert emetti(MARCO, "assistente-filiale", RISORSA_MCP)[1] == {
        "conti:leggi",
        "policy:leggi",
    }
    assert emetti(MARCO, "assistente-filiale", RISORSA_A2A)[1] == {"istruttoria:chiedi"}
    assert emetti(LEAD, "assistente-filiale", RISORSA_MCP)[1] == {"policy:leggi"}
    assert emetti(GIULIA, "agente-compliance", RISORSA_A2A)[1] == {"istruttoria:chiedi"}


def test_il_token_e_breve_e_dice_per_chi_e_per_quale_client() -> None:
    token, _ = emetti(MARCO, "supporto-procedure", RISORSA_MCP)
    dati = jwt.decode(token, settings.jwt_secret, algorithms=[ALGORITHM], audience=RISORSA_MCP)
    assert dati["exp"] - dati["iat"] == DURATA.total_seconds() == 600
    assert (dati["sub"], dati["azp"], dati["iss"]) == (
        "mbianchi",
        "supporto-procedure",
        EMITTENTE,
    )


@pytest.mark.parametrize(
    ("client_id", "risorsa", "ruolo"),
    [
        ("sconosciuto", RISORSA_MCP, "operator"),
        ("supporto-procedure", RISORSA_A2A, "operator"),
        ("agente-compliance", RISORSA_MCP, "compliance_lead"),
        ("assistente-filiale", RISORSA_MCP, "public"),
        ("assistente-filiale", RISORSA_A2A, "risk_lead"),
    ],
)
def test_lo_scambio_si_nega(client_id: str, risorsa: str, ruolo: str) -> None:
    with pytest.raises(TokenNegatoError):
        emetti(UserContext(username="mbianchi", role=ruolo), client_id, risorsa)


def test_le_applicazioni_si_costruiscono() -> None:
    async def rispondi(_: UserContext, __: str) -> str:
        return "Niente da segnalare."

    assert crea_server(RISORSA_MCP.removesuffix("/mcp")).name == "liparibank"
    assert crea_app(rispondi, base_url=RISORSA_A2A).title == "FastAPI"


def test_carta_chiede_il_bearer() -> None:
    async def rispondi(_: UserContext, __: str) -> str:
        return "Niente da segnalare."

    carta = __import__("liparibank_a2a.agente", fromlist=["carta"]).carta()
    assert carta.supported_interfaces[0].url == f"{RISORSA_A2A}/a2a"
    assert "bearer" in carta.security_schemes


def test_token_senza_scadenza_si_rifiuta() -> None:
    adesso = datetime.now(UTC)
    payload = {
        "iss": EMITTENTE,
        "sub": "mbianchi",
        "role": "operator",
        "aud": RISORSA_A2A,
        "scope": "istruttoria:chiedi",
        "iat": adesso,
    }
    token = jwt.encode(payload, settings.jwt_secret, ALGORITHM)
    try:
        jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[ALGORITHM],
            audience=RISORSA_A2A,
            issuer=EMITTENTE,
            options={"require": ["exp"]},
        )
    except jwt.InvalidTokenError:
        return
    pytest.fail("Un token senza scadenza è stato accettato")
