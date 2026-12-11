# scripts/seed_users.py
"""I tre utenti di sviluppo."""
import argparse
import asyncio

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import select

from src.auth.passwords import hash_password
from src.db.models import AppUser
from src.db.session import AsyncSessionLocal

BRUCIATA = "bootcamp"
MINIMO = 12

UTENTI = [
    ("mbianchi", "Marco Bianchi", "operator"),
    ("grossi", "Giulia Rossi", "compliance_lead"),
    ("lverdi", "Lucia Verdi", "risk_lead"),
]


class Credenziali(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    seed_password: SecretStr = SecretStr("")


def password_di_sviluppo() -> str:
    valore = Credenziali().seed_password.get_secret_value()
    if not valore:
        raise SystemExit("Manca SEED_PASSWORD nel .env: scegline una di almeno 12 caratteri.")
    if valore == BRUCIATA:
        raise SystemExit("SEED_PASSWORD è quella che stava nel codice ed è pubblica: cambiala.")
    if len(valore) < MINIMO:
        raise SystemExit(f"SEED_PASSWORD è troppo corta: almeno {MINIMO} caratteri.")
    return valore


async def semina(password: str, *, ruota: bool = False) -> tuple[int, int]:
    creati = ruotati = 0
    async with AsyncSessionLocal() as session:
        for username, full_name, role in UTENTI:
            utente = await session.scalar(select(AppUser).where(AppUser.username == username))
            if utente is None:
                session.add(
                    AppUser(
                        username=username,
                        full_name=full_name,
                        password_hash=hash_password(password),
                        role=role,
                    )
                )
                creati += 1
            elif ruota:
                utente.password_hash = hash_password(password)
                ruotati += 1
        await session.commit()
    return creati, ruotati


async def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gli utenti di sviluppo.")
    parser.add_argument(
        "--ruota", action="store_true", help="riscrive la password degli utenti che ci sono già"
    )
    args = parser.parse_args(argv)
    creati, ruotati = await semina(password_di_sviluppo(), ruota=args.ruota)
    print(f"{creati} utenti creati, {ruotati} password riscritte")
    if not args.ruota and creati < len(UTENTI):
        print("   chi c'era già ha ancora la password di prima: per cambiarla, --ruota")


if __name__ == "__main__":
    asyncio.run(main())
