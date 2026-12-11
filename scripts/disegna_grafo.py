# scripts/disegna_grafo.py — il disegno del grafo in docs/grafo.md
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from src.agents.deps import Deps
from src.auth.deps import UserContext
from src.lg.grafo import costruisci_grafo

DESTINAZIONE = Path("docs/grafo.md")


def main() -> None:
    modello = ChatOpenAI(model="gpt-4o-mini", api_key=SecretStr("non-usata"))
    utente = UserContext(username="disegno", role="operator")
    grafo = costruisci_grafo(utente, cast(Deps, MagicMock()), modello, modello, None)
    mermaid = grafo.get_graph().draw_mermaid()
    DESTINAZIONE.parent.mkdir(exist_ok=True)
    DESTINAZIONE.write_text(
        "# Il grafo\n\n"
        "Generato da `scripts/disegna_grafo.py`. Gli archi che escono da ogni nodo sono le scelte\n"
        "di `instrada`, che non è un nodo: è la funzione che, letto lo stato, sceglie l'arco.\n\n"
        f"```mermaid\n{mermaid}```\n",
        encoding="utf-8",
    )
    print(f"scritto {DESTINAZIONE}")


if __name__ == "__main__":
    main()
