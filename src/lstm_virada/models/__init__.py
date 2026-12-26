"""Pacote de modelos probabilísticos para a Mega da Virada.

Contém:
- M0: Uniforme (piso)
- M1: Plackett–Luce marginalizado (modelo primário)
- M2: Fisher (sensibilidade)
- M3: Produto posicional normalizado (ablação)
- M4: Plackett–Luce neural sequencial (ablação opcional)
- M5: LSTM de 6 cabeças como M3 / pseudo-likelihood (ablação)
"""

from __future__ import annotations

from typing import Final

from lstm_virada.models.fisher import FisherError, FisherModel
from lstm_virada.models.lstm_seis_cabecas import (
    VARIANTE_CCE,
    VARIANTE_SET,
    LSTMSeisCabecas,
    LSTMSeisCabecasError,
)
from lstm_virada.models.plackett_luce import PlackettLuce, PlackettLuceError
from lstm_virada.models.positional import PositionalError, PositionalModel
from lstm_virada.models.seq_pl import (
    NUM_CLASSES,
    NUM_DEZENAS_JOGO,
    SeqPLError,
    SeqPLModel,
)

# Nomes públicos aceitos pelo pipeline. "M3" é o nome canônico da hipótese S1
# (produto posicional neural); "M5-SET" identifica a arquitetura/variante LSTM
# que o implementa. O alias é explícito para não duplicar o modelo em silêncio.
MODELOS_DISPONIVEIS: Final[tuple[str, ...]] = (
    "M1",
    "M1-V",
    "M2",
    "M3",
    "M3-V",
    "M4",
    "M5-SET",
    "M5-CCE",
)
ALIASES_MODELO: Final[dict[str, str]] = {"M3": "M5-SET", "M3-V": "M5-SET"}


def resolver_modelo(modelo_nome: str) -> str:
    """Resolve o nome público do modelo para a implementação efetiva.

    M3 e M5-SET são o mesmo modelo (produto posicional neural com likelihood
    de conjunto, spec §12.4/§12.6 e ADR-002). O nome "M3" é preservado nos
    resultados como rótulo da hipótese S1; a implementação resolvida é
    "M5-SET". Ver emenda E-001 em spec/PROJECT_SPEC.md.

    Args:
        modelo_nome: nome público ("M1", "M2", "M3", "M4", "M5-SET",
            "M5-CCE").

    Returns:
        Nome da implementação efetiva.

    Raises:
        ValueError: Se o nome não estiver em MODELOS_DISPONIVEIS.
    """
    if modelo_nome not in MODELOS_DISPONIVEIS:
        raise ValueError(
            f"Modelo não suportado: {modelo_nome!r}. "
            f"Esperado um de {MODELOS_DISPONIVEIS}."
        )
    return ALIASES_MODELO.get(modelo_nome, modelo_nome)


__all__ = [
    "ALIASES_MODELO",
    "MODELOS_DISPONIVEIS",
    "NUM_CLASSES",
    "NUM_DEZENAS_JOGO",
    "VARIANTE_CCE",
    "VARIANTE_SET",
    "FisherError",
    "FisherModel",
    "LSTMSeisCabecas",
    "LSTMSeisCabecasError",
    "PlackettLuce",
    "PlackettLuceError",
    "PositionalError",
    "PositionalModel",
    "SeqPLError",
    "SeqPLModel",
    "resolver_modelo",
]
