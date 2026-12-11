# tests/unit/test_g10.py — riassunto, trappola e confronto con la potatura
from decimal import Decimal
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from evals.durata import domanda_del_turno
from src.lg.conversazione import costo_risposta, domanda_con_contesto


def test_il_cliente_si_nomina_solo_all_inizio_e_le_sonde_arrivano_senza_ripeterlo() -> None:
    assert "C-10234" in domanda_del_turno(0)
    assert "C-10234" not in domanda_del_turno(1)
    assert "C-10234" not in domanda_del_turno(9)
    assert "C-10234" not in domanda_del_turno(19)


def test_il_riassunto_accompagna_la_domanda_e_include_il_cliente_nei_fatti() -> None:
    messaggi = [
        HumanMessage("Parliamo del cliente C-10234"),
        AIMessage("Ok."),
        HumanMessage("Quanti conti ha?"),
    ]
    fatti = {"cliente": "C-10234", "conti": ["IT60A0000000000000000000000"]}
    testo = domanda_con_contesto(
        messaggi,
        fatti,
        "Di quale cliente stiamo parlando?",
        "Il cliente C-10234 possiede il conto IT60A0000000000000000000000.",
    )
    assert "Riassunto della conversazione" in testo
    assert "C-10234" in testo
    assert "Di quale cliente stiamo parlando?" in testo


def test_il_riassunto_della_richiesta_aggiunge_il_suo_costo_esatto() -> None:
    modello = SimpleNamespace(model_name="gpt-4o-mini")
    risposta = AIMessage(
        content="riassunto",
        usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
    )
    costo = costo_risposta([risposta], modello)  # type: ignore[arg-type]
    ingresso, uscita = Decimal("0.00014"), Decimal("0.00056")
    assert costo == (100 * ingresso + 20 * uscita) / 1000
