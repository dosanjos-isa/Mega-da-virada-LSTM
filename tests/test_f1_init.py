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


def test_m1_sem_validacao_usa_ultima_epoca() -> None:
    # Auditoria G1 / D5: sem validação, usar pesos da ÚLTIMA época (não menor loss de treino).
    dados = _dados(120, seed=7)
    m = PlackettLuce()
    hist = m.treinar_mle(dados=dados, epocas=5, paciencia=10, fracao_validacao=0.0, seed=42, verbose=0)
    assert hist["melhor_epoca"] == 4
    assert len(hist["loss"]) == 5


def test_m1v_alpha005_mesma_proporcao_que_repetir_virada_20x() -> None:
    # F2: alpha=0.05 => mesmas proporções iniciais que repetir cada Virada 20 vezes.
    dados = _dados(30, seed=7)
    is_virada = np.zeros(30, dtype=int)
    is_virada[3] = 1
    is_virada[17] = 1

    # contagem ponderada (alpha=0.05)
    freq_w = np.zeros(60, dtype=np.float64)
    for row, iv in zip(dados, is_virada):
        w = 1.0 if iv == 1 else 0.05
        for d in row:
            freq_w[int(d)-1] += w
    p_w = freq_w / freq_w.sum()

    # contagem por repetição (virada repetida 20x)
    freq_r = np.zeros(60, dtype=np.float64)
    for row, iv in zip(dados, is_virada):
        reps = 20 if iv == 1 else 1
        for _ in range(reps):
            for d in row:
                freq_r[int(d)-1] += 1.0
    p_r = freq_r / freq_r.sum()

    np.testing.assert_allclose(p_w, p_r, rtol=0, atol=1e-12)


def test_m1_init_nao_usa_validacao_nem_avaliacao() -> None:
    # Treino fixo; cauda (validação+avaliação) diferente => init/peso após 1 época iguais.
    treino = _dados(100, seed=10)
    val_a = _dados(20, seed=20)
    aval_a = _dados(30, seed=30)
    val_b = _dados(20, seed=40)
    aval_b = _dados(30, seed=50)
    dados_a = treino + val_a + aval_a
    dados_b = treino + val_b + aval_b

    m1 = PlackettLuce()
    m1.treinar_mle(dados=dados_a, epocas=1, paciencia=10, fracao_validacao=50/150, seed=42, verbose=0)
    w1 = m1._w.copy()

    m2 = PlackettLuce()
    m2.treinar_mle(dados=dados_b, epocas=1, paciencia=10, fracao_validacao=50/150, seed=42, verbose=0)
    w2 = m2._w.copy()

    np.testing.assert_allclose(w1, w2, rtol=0, atol=1e-12)
