from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_main_treino_nao_regenera_e_chama_walkforward(tmp_path, monkeypatch):
    """Regressão B1: main() deve carregar dados congelados e chamar walk-forward."""
    pytest.importorskip("tensorflow")
    import importlib.util

    repo = Path(__file__).resolve().parents[1]
    script = repo / "scripts" / "run_treino.py"
    spec = importlib.util.spec_from_file_location("run_treino_tested", script)
    assert spec and spec.loader
    rt = importlib.util.module_from_spec(spec)
    # Evita execução de bloco __main__
    sys.modules[spec.name] = rt
    spec.loader.exec_module(rt)

    dados = {
        "concursos": np.array([1, 2, 3], dtype=np.int32),
        "dezenas": np.array([[1, 2, 3, 4, 5, 6]] * 3, dtype=np.int32),
        "is_virada": np.array([0, 0, 0], dtype=np.int32),
        "virada_ano": np.array([0, 0, 0], dtype=np.int32),
        "hash_dataset": "d040c0d07b3122e34b2f5d21f44ee1123aa3561229875df6e9c67216d971b46d",
    }

    chamadas = {}

    def fake_carregar_dados():
        chamadas["carregou"] = True
        return dados

    def fake_treinar_walkforward_modelo(**kwargs):
        chamadas["wf"] = kwargs
        return SimpleNamespace(
            modelo_nome=kwargs["modelo_nome"],
            variacao="",
            n_folds=1,
            perda_media=0.1,
            perda_desvio=0.0,
            seeds_usadas=kwargs["seeds"],
            fold_results=[],
        )

    monkeypatch.setattr(rt, "carregar_dados", fake_carregar_dados)
    monkeypatch.setattr(rt, "verificar_ambiente", lambda: None)
    # treinar_walkforward_modelo é importado dentro de main(); patch no módulo alvo.
    import lstm_virada.train_walkforward as tw

    monkeypatch.setattr(tw, "treinar_walkforward_modelo", fake_treinar_walkforward_modelo)

    out_modelos = tmp_path / "modelos"
    out_res = tmp_path / "resultados"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_treino.py",
            "--modelo",
            "M1",
            "--epocas",
            "1",
            "--seeds",
            "42",
            "--output-dir",
            str(out_modelos),
            "--resultados-dir",
            str(out_res),
        ],
    )

    rc = rt.main()
    assert rc == 0
    assert chamadas.get("carregou") is True
    assert chamadas["wf"]["modelo_nome"] == "M1"
    assert chamadas["wf"]["epocas"] == 1
    assert chamadas["wf"]["seeds"] == [42]
    # nenhum arquivo fora do tmp_path
    arquivos = list(out_res.glob("*.json"))
    assert len(arquivos) == 1
    payload = json.loads(arquivos[0].read_text(encoding="utf-8"))
    assert payload["hash_dataset"] == dados["hash_dataset"]
