from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from lstm_virada.inferencia import carregar_janela_inferencia, InferenciaJanelaError


def test_janela_3080_3099() -> None:
    root = Path(__file__).resolve().parents[2]
    info = carregar_janela_inferencia(
        processed_path=root / "data/processed/dataset_megasena_virada_processed.csv",
        inferencia_csv=root / "data/inferencia/sorteios_3075_3099.csv",
    )
    assert info["janela_inicio"] == 3080
    assert info["janela_fim"] == 3099
    assert info["expected_target_concurso"] == 3100
    assert info["target_is_virada"] == 1
    assert info["x_seq"].shape == (1, 20, 61)
    assert info["hash_dataset_congelado"] == "d040c0d07b3122e34b2f5d21f44ee1123aa3561229875df6e9c67216d971b46d"
    assert info["hash_inferencia_csv"]


def test_falta_concurso_gera_erro(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    src = root / "data/inferencia/sorteios_3075_3099.csv" 
    df = pd.read_csv(src)
    df = df[df["Concurso"] != 3085]
    p = tmp_path / "bad.csv"
    df.to_csv(p, index=False)
    with pytest.raises(InferenciaJanelaError):
        carregar_janela_inferencia(inferencia_csv=p)


def test_dataset_congelado_nao_muda() -> None:
    from lstm_virada.data import carregar_dataset_processado
    root = Path(__file__).resolve().parents[2]
    df, h = carregar_dataset_processado(root / "data/processed/dataset_megasena_virada_processed.csv")
    assert int(df["concurso"].max()) == 3074
    assert h == "d040c0d07b3122e34b2f5d21f44ee1123aa3561229875df6e9c67216d971b46d"
