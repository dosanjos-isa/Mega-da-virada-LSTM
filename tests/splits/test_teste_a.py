"""Testes do splitter do Teste A (spec §14.2, pré-registro §4.2).

O Teste A é a análise confirmatória: o recorte é definido por recência
(300 concursos regulares mais recentes) e precisa recusar qualquer desvio
do snapshot pré-registrado, em vez de redefinir o teste em silêncio.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from lstm_virada.splits import (
    TESTE_A_N_TESTE,
    TESTE_A_REF_FIM,
    TESTE_A_REF_INICIO,
    TESTE_A_REF_VAL_INICIO,
    SplitError,
    TesteASplitter,
    verificar_referencia_preregistrada,
)

_CSV_PROCESSADO = (
    Path(__file__).resolve().parent.parent.parent
    / "data"
    / "processed"
    / "dataset_megasena_virada_processed.csv"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _historico(n: int, viradas: tuple[int, ...] = ()) -> pd.DataFrame:
    """Histórico sintético com concursos 1..n e Viradas nos números dados."""
    rng = np.random.default_rng(11)
    viradas_set = set(viradas)
    rows = []
    for c in range(1, n + 1):
        dezenas = sorted(rng.choice(np.arange(1, 61), size=6, replace=False))
        rows.append(
            {
                "concurso": c,
                "data": "2024-01-01",
                "ano": 2024,
                "virada_ano": 2024 if c in viradas_set else 0,
                "d1": dezenas[0],
                "d2": dezenas[1],
                "d3": dezenas[2],
                "d4": dezenas[3],
                "d5": dezenas[4],
                "d6": dezenas[5],
                "is_virada": 1 if c in viradas_set else 0,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Estrutura do split
# ---------------------------------------------------------------------------
def test_split_teste_a_estrutura_basica() -> None:
    split = TesteASplitter(_historico(800)).split()

    assert split.test_concursos.size == TESTE_A_N_TESTE
    assert split.val_concursos.size == TESTE_A_N_TESTE
    assert int(split.test_concursos[0]) == 501
    assert int(split.test_concursos[-1]) == 800
    assert int(split.val_concursos[0]) == 201
    assert int(split.val_concursos[-1]) == 500
    assert split.as_of_concurso == 501
    assert int(split.train_concursos.max()) == 500


def test_split_teste_a_sem_vazamento() -> None:
    split = TesteASplitter(_historico(900, viradas=(350, 620))).split()

    # Treino estritamente anterior ao teste; validação anterior ao teste.
    assert int(split.train_concursos.max()) < split.as_of_concurso
    assert int(split.val_concursos.max()) < int(split.test_concursos.min())

    # Índices de teste disjuntos de treino e validação; a validação está
    # contida no treino (spec §17: validação = 2471-2772, treino = 1-2772).
    train = set(split.train_indices.tolist())
    val = set(split.val_indices.tolist())
    test = set(split.test_indices.tolist())
    assert val <= train
    assert not (train & test)
    assert not (val & test)


# ---------------------------------------------------------------------------
# 2. Exclusão de Viradas
# ---------------------------------------------------------------------------
def test_split_teste_a_exclui_viradas_do_teste_e_da_validacao() -> None:
    df = _historico(800, viradas=(550, 700))
    split = TesteASplitter(df).split()

    viradas = set(df.loc[df["is_virada"] == 1, "concurso"].astype(int))
    assert viradas == {550, 700}
    assert not (viradas & set(split.test_concursos.tolist()))
    assert not (viradas & set(split.val_concursos.tolist()))
    assert split.test_concursos.size == TESTE_A_N_TESTE


def test_split_teste_a_virada_no_fim_nao_entra_no_teste() -> None:
    df = _historico(801, viradas=(801,))
    split = TesteASplitter(df).split()

    assert 801 not in set(split.test_concursos.tolist())
    assert int(split.test_concursos[-1]) == 800
    assert split.test_concursos.size == TESTE_A_N_TESTE


# ---------------------------------------------------------------------------
# 3. Erros explícitos
# ---------------------------------------------------------------------------
def test_split_teste_a_sem_coluna_is_virada_erro() -> None:
    df = _historico(800).drop(columns=["is_virada"])
    with pytest.raises(SplitError, match="is_virada"):
        TesteASplitter(df).split()


def test_split_teste_a_regulares_insuficientes_erro() -> None:
    with pytest.raises(SplitError, match="insuficientes"):
        TesteASplitter(_historico(400)).split()


def test_split_teste_a_n_teste_invalido_erro() -> None:
    with pytest.raises(SplitError, match="n_teste"):
        TesteASplitter(_historico(800), n_teste=0)


def test_verificar_referencia_recusa_outro_recorte() -> None:
    split = TesteASplitter(_historico(800)).split()
    with pytest.raises(SplitError, match="pré-registrado"):
        verificar_referencia_preregistrada(split)


# ---------------------------------------------------------------------------
# 4. Snapshot real pré-registrado
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not _CSV_PROCESSADO.exists(),
    reason="dataset processado ausente",
)
def test_split_teste_a_confere_snapshot_preregistrado() -> None:
    df = pd.read_csv(_CSV_PROCESSADO)
    split = TesteASplitter(df).split()

    # Valores normativos do pré-registro §4.2.
    verificar_referencia_preregistrada(split)
    assert int(split.test_concursos[0]) == TESTE_A_REF_INICIO == 2773
    assert int(split.test_concursos[-1]) == TESTE_A_REF_FIM == 3074
    assert int(split.val_concursos[0]) == TESTE_A_REF_VAL_INICIO == 2471
    assert int(split.val_concursos[-1]) == 2772
    assert int(split.train_concursos.max()) == 2772

    # Viradas 2810 e 2955 ficam de fora do teste (spec §14.2).
    assert 2810 not in set(split.test_concursos.tolist())
    assert 2955 not in set(split.test_concursos.tolist())
