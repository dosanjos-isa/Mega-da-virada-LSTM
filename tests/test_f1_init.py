from __future__ import annotations

import numpy as np

from lstm_virada.models import PlackettLuce


def _dados(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return [tuple(int(x) for x in np.sort(rng.choice(np.arange(1, 61), size=6, replace=False))) for _ in range(n)]


def test_m1_init_nao_usa_validacao() -> None:
    # Mesmo prefixo de treino, validações diferentes => mesmos pesos após 1 época.
    base = _dados(100, seed=1)
    val_a = _dados(20, seed=2)
    val_b = _dados(20, seed=3)
    dados_a = base + val_a
    dados_b = base + val_b

    m1 = PlackettLuce()
    m1.treinar_mle(dados=dados_a, epocas=1, paciencia=10, fracao_validacao=20/120, seed=42, verbose=0)
    w1 = m1._w.copy()

    m2 = PlackettLuce()
    m2.treinar_mle(dados=dados_b, epocas=1, paciencia=10, fracao_validacao=20/120, seed=42, verbose=0)
    w2 = m2._w.copy()

    np.testing.assert_allclose(w1, w2, rtol=0, atol=1e-12)


def test_m2_init_nao_usa_validacao() -> None:
    from lstm_virada.models.fisher import FisherModel
    base = _dados(100, seed=1)
    val_a = _dados(20, seed=2)
    val_b = _dados(20, seed=3)
    dados_a = base + val_a
    dados_b = base + val_b

    m1 = FisherModel()
    m1.treinar_mle(dados=dados_a, epocas=1, paciencia=10, fracao_validacao=20/120, seed=42, verbose=0)
    w1 = m1._w.copy()

    m2 = FisherModel()
    m2.treinar_mle(dados=dados_b, epocas=1, paciencia=10, fracao_validacao=20/120, seed=42, verbose=0)
    w2 = m2._w.copy()

    np.testing.assert_allclose(w1, w2, rtol=0, atol=1e-12)
