"""Rebuild EXPLÍCITO do dataset processado (fora do fluxo de treino/sanidade/geração).

Uso intencional (somente quando houver mudança auditada nos dados/contrato):
    python scripts/rebuild_dataset.py

Este comando regenera data/processed/dataset_megasena_virada_processed.csv e
seu manifesto. Não é chamado por treino, sanidade, geração nem testes.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from lstm_virada.data import HASH_DATASET_PROCESSADO_OFICIAL, run_pipeline


def main() -> int:
    raw_megasena = Path("data/raw/megasena-download-resultados.csv")
    raw_virada = Path("data/raw/mega_da_virada.csv")
    output = Path("data/processed/dataset_megasena_virada_processed.csv")

    print("REBUILD EXPLÍCITO do dataset processado")
    print(f"  raw: {raw_megasena}")
    print(f"  raw: {raw_virada}")
    print(f"  out: {output}")
    print(f"  hash oficial atual: {HASH_DATASET_PROCESSADO_OFICIAL}")

    _df, dataset_hash, _manifest = run_pipeline(raw_megasena, raw_virada, output)
    print(f"  hash gerado: {dataset_hash}")
    if dataset_hash == HASH_DATASET_PROCESSADO_OFICIAL:
        print("  STATUS: hash idêntico ao oficial congelado.")
    else:
        print("  STATUS: HASH DIFERENTE do oficial congelado. Atualize o hash oficial/manifesto apenas com decisão explícita.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
