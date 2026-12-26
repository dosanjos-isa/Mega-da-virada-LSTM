from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lstm_virada.generation import (
    GenerationError,
    Generator,
    export_generation,
    generate_from_model,
)
from lstm_virada.models import LSTMSeisCabecas, PlackettLuce, VARIANTE_SET


def _validar_jogo(jogo: list[int]) -> None:
    assert len(jogo) == 6
    assert len(set(jogo)) == 6
    assert all(isinstance(x, (int, np.integer)) for x in jogo)
    assert all(1 <= int(x) <= 60 for x in jogo)
    assert jogo == sorted(jogo)


def _P_duas_opcoes(p: float = 0.8) -> np.ndarray:
    P = np.full((6, 60), 1e-6, dtype=np.float64)
    P[0, 0] = p
    P[0, 1] = 1.0 - p
    for j in range(1, 6):
        P[j, j + 1] = 1.0
    P = P / P.sum(axis=1, keepdims=True)
    return P


def test_same_seed_reproducible_uniform() -> None:
    r1 = generate_from_model(model=None, model_name="M0", K=10, seed=123, max_shared_numbers=4)
    r2 = generate_from_model(model=None, model_name="M0", K=10, seed=123, max_shared_numbers=4)
    assert r1.games == r2.games


def test_different_seeds_produce_diversity() -> None:
    r1 = generate_from_model(model=None, model_name="M0", K=10, seed=1, max_shared_numbers=6)
    r2 = generate_from_model(model=None, model_name="M0", K=10, seed=2, max_shared_numbers=6)
    # extremamente improv?vel serem id?nticos
    assert r1.games != r2.games


def test_generated_games_respect_megasena_rules() -> None:
    r = generate_from_model(model=None, model_name="M0", K=20, seed=99, max_shared_numbers=5)
    assert len(r.games) == 20
    seen = set()
    for jogo in r.games:
        _validar_jogo(jogo)
        t = tuple(jogo)
        assert t not in seen
        seen.add(t)


def test_weights_influence_sampling_m1() -> None:
    # peso extremo na dezena 1..6
    m = PlackettLuce()
    pesos = {i: 1.0 for i in range(1, 61)}
    for i in range(1, 7):
        pesos[i] = 1000.0
    m.ajustar_pesos(pesos)
    r = generate_from_model(model=m, model_name="M1", K=30, seed=7, max_shared_numbers=6)
    # deve aparecer muito mais as dezenas 1..6
    counts = {i: 0 for i in range(1, 61)}
    for jogo in r.games:
        _validar_jogo(jogo)
        for d in jogo:
            counts[d] += 1
    top6 = sorted(counts, key=lambda d: counts[d], reverse=True)[:6]
    assert set(top6) == set(range(1, 7))


def test_no_training_during_inference(monkeypatch) -> None:
    called = {"fit": 0, "treinar": 0}

    def boom(*args, **kwargs):
        called["fit"] += 1
        raise AssertionError("treino n?o deveria ser chamado na infer?ncia")

    monkeypatch.setattr("tensorflow.keras.Model.fit", boom, raising=False)
    # tamb?m guarda em n?vel de API do projeto
    monkeypatch.setattr(PlackettLuce, "treinar_mle", lambda *a, **k: (_ for _ in ()).throw(AssertionError("treino chamado")), raising=False)

    m = PlackettLuce()
    m.ajustar_pesos({i: 1.0 for i in range(1, 61)})
    r = generate_from_model(model=m, model_name="M1", K=5, seed=42, max_shared_numbers=4)
    assert len(r.games) == 5
    assert called["fit"] == 0


def test_m3v_requires_trained_checkpoint_no_silent_fallback() -> None:
    modelo = LSTMSeisCabecas(variante=VARIANTE_SET)
    # sem weights/treino e sem monkeypatch: deve falhar (na constru??o, sem fallback silencioso)
    with pytest.raises(GenerationError):
        Generator(model_name="M3-V", model=modelo, seed=1, janela_inferencia=np.zeros((1, 20, 61), dtype=np.float32))


def test_m3v_loads_and_executes_lstm(tmp_path: Path) -> None:
    tf = pytest.importorskip("tensorflow")
    # cria modelo pequeno, salva e carrega
    modelo = LSTMSeisCabecas(variante=VARIANTE_SET, window_size=20)
    modelo._obter_ou_construir_rede()  # constr?i rede
    # "treino" fake: apenas marca como ajustado e salva pesos/rede
    modelo._esta_ajustado = True
    ckpt = tmp_path / "m3v.keras"
    modelo.save(ckpt)

    loaded = LSTMSeisCabecas.load(ckpt, variante=VARIANTE_SET, window_size=20)
    assert loaded.esta_ajustado is True
    assert loaded.rede is not None

    janela = np.zeros((1, 20, 61), dtype=np.float32)
    r = generate_from_model(model=loaded, model_name="M3-V", K=5, seed=123, max_shared_numbers=6,
                            janela_inferencia={"x_seq": janela, "x_static": np.ones((1,1), dtype=np.float32)},
                            checkpoint=str(ckpt))
    assert len(r.games) == 5
    for jogo in r.games:
        _validar_jogo(jogo)
    assert r.metadata.model_name == "M3-V"
    assert r.metadata.checkpoint == str(ckpt)


def test_export_csv_and_json(tmp_path: Path) -> None:
    r = generate_from_model(model=None, model_name="M0", K=3, seed=5, max_shared_numbers=4)
    paths = export_generation(r, tmp_path, formats=("json", "csv"))
    assert paths["json"].exists()
    assert paths["csv"].exists()
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["modelo"] == "M0"
    assert data["seed"] == 5
    csv = paths["csv"].read_text(encoding="utf-8").strip().splitlines()
    assert csv[0].startswith("jogo,d1,d2,d3,d4,d5,d6")
    assert len(csv) == 4
