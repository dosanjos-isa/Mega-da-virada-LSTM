"""Testes do pipeline do Teste A (planejamento, execução, avaliação).

Cobrem:

- congelamento do recorte e recusa de snapshots divergentes;
- persistência JSON (plano, resultado, relatório) sem sobrescrita;
- cálculo de log-score por concurso (modelos estáticos e neurais);
- alinhamento causal das janelas neurais (janela termina no concurso anterior);
- comparação pareada descritiva;
- recusas metodológicas (M5-CCE, pontuais em NLL, log-p não finito);
- ausência de veredito/inferência até a Fase 2.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from lstm_virada.evaluation import (
    EFEITO_MINIMO_RELEVANCIA,
    VERSAO_ESQUEMA,
    EvaluationError,
    PlanoTesteA,
    acertos_do_modelo_pontual,
    carregar_plano,
    carregar_relatorio,
    carregar_resultado,
    comparar_par,
    executar_teste_a,
    hash_arquivo,
    log_p_conjuntos,
    montar_plano_teste_a,
    resumir_teste_a,
    salvar_plano,
    salvar_relatorio,
    salvar_resultado,
)

_CSV_PROCESSADO = (
    Path(__file__).resolve().parent.parent.parent
    / "data"
    / "processed"
    / "dataset_megasena_virada_processed.csv"
)

LOG_UNIFORME = -np.log(50_063_860)  # log(1 / C(60, 6))


# ---------------------------------------------------------------------------
# Fixtures e modelos falsos (sem TensorFlow)
# ---------------------------------------------------------------------------
def _historico(n: int = 900, viradas: tuple[int, ...] = ()) -> pd.DataFrame:
    rng = np.random.default_rng(23)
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


def _plano_sintetico(n: int = 900, window_size: int = 20) -> PlanoTesteA:
    """Plano com recorte derivado (sem exigir o snapshot pré-registrado)."""
    return montar_plano_teste_a(
        _historico(n), window_size=window_size, exigir_referencia=False
    )


class ModeloEstaticoFalso:
    """Modelo com log-score de conjunto controlado."""

    def __init__(self, valor: float) -> None:
        self.valor = float(valor)
        self.chamadas: list[np.ndarray] = []

    def log_score_conjunto(self, dezenas: np.ndarray) -> np.ndarray:
        dezenas = np.asarray(dezenas)
        self.chamadas.append(dezenas)
        return np.full(dezenas.shape[0], self.valor, dtype=np.float64)


class ModeloNeuralFalso:
    """Modelo neural que registra as janelas recebidas.

    Devolve ``log p = -1.0`` para todos os concursos, mas guarda
    ``(S, x_seq)`` para que o teste verifique o alinhamento causal.
    """

    def __init__(self, valor: float = -1.0) -> None:
        self.valor = float(valor)
        self.recebidos: list[tuple[tuple[int, ...], np.ndarray]] = []

    def log_prob_conjunto(
        self,
        conjunto: tuple[int, ...],
        janela_x_seq: np.ndarray,
        janela_x_static: np.ndarray,
    ) -> float:
        self.recebidos.append((tuple(conjunto), np.asarray(janela_x_seq)))
        return self.valor


class ModeloPontualFalso:
    def __init__(self, conjunto: tuple[int, ...]) -> None:
        self._conjunto = conjunto

    def conjunto_predito(self) -> tuple[int, ...]:
        return self._conjunto

    def predizer_para_concurso(self, concurso: int) -> tuple[int, ...]:
        return self._conjunto


# ---------------------------------------------------------------------------
# 1. Plano
# ---------------------------------------------------------------------------
def test_plano_sintetico_campos_e_tamanhos() -> None:
    plano = _plano_sintetico()

    assert plano.n_teste == 300
    assert plano.n_val == 300
    assert plano.inicio_teste == 601
    assert plano.fim_teste == 900
    assert plano.inicio_val == 301
    assert plano.fim_val == 600
    assert plano.n_treino == 600
    assert len(plano.concursos_teste) == 300
    assert plano.versao_esquema == VERSAO_ESQUEMA


def test_plano_recusa_recorte_divergente_do_preregistro() -> None:
    with pytest.raises(EvaluationError, match="pré-registrado"):
        montar_plano_teste_a(_historico(900))


def test_plano_roundtrip_json(tmp_path: Path) -> None:
    plano = _plano_sintetico()
    caminho = salvar_plano(plano, tmp_path / "plano.json")
    carregado = carregar_plano(caminho)

    assert carregado.to_dict() == plano.to_dict()


def test_plano_nao_sobrescreve(tmp_path: Path) -> None:
    plano = _plano_sintetico()
    caminho = tmp_path / "plano.json"
    salvar_plano(plano, caminho)
    with pytest.raises(EvaluationError, match="não será sobrescrito"):
        salvar_plano(plano, caminho)


def test_plano_versao_de_esquema_invalida(tmp_path: Path) -> None:
    dados = _plano_sintetico().to_dict()
    dados["versao_esquema"] = 99
    caminho = tmp_path / "plano.json"
    caminho.write_text(json.dumps(dados), encoding="utf-8")
    with pytest.raises(EvaluationError, match="esquema"):
        carregar_plano(caminho)


@pytest.mark.skipif(
    not _CSV_PROCESSADO.exists(), reason="dataset processado ausente"
)
def test_plano_snapshot_real_preregistrado() -> None:
    df = pd.read_csv(_CSV_PROCESSADO)
    plano = montar_plano_teste_a(df, dataset_hash=hash_arquivo(_CSV_PROCESSADO))

    assert plano.inicio_teste == 2773
    assert plano.fim_teste == 3074
    assert plano.inicio_val == 2471
    assert plano.n_teste == 300
    assert plano.fim_val == 2772
    assert plano.dataset_hash is not None
    assert len(plano.dataset_hash) == 64
    assert 2810 not in plano.concursos_teste
    assert 2955 not in plano.concursos_teste


# ---------------------------------------------------------------------------
# 2. Execução
# ---------------------------------------------------------------------------
def test_log_p_conjuntos_modelo_estatico() -> None:
    modelo = ModeloEstaticoFalso(-3.0)
    dezenas = np.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    log_p = log_p_conjuntos(modelo, "B0", dezenas)

    assert log_p.shape == (2,)
    assert np.allclose(log_p, -3.0)
    assert len(modelo.chamadas) == 1


def test_log_p_conjuntos_shape_invalido() -> None:
    with pytest.raises(EvaluationError, match="shape"):
        log_p_conjuntos(ModeloEstaticoFalso(0.0), "B0", np.zeros((3, 5)))


def test_log_p_conjuntos_nao_finito_erro() -> None:
    class ModeloRuim(ModeloEstaticoFalso):
        def log_score_conjunto(self, dezenas: np.ndarray) -> np.ndarray:
            return np.array([-np.inf] * len(dezenas))

    with pytest.raises(EvaluationError, match="não finitos"):
        log_p_conjuntos(ModeloRuim(0.0), "B2a", np.ones((2, 6), dtype=np.int32))


def test_execucao_estatica_gera_log_p_por_concurso() -> None:
    df = _historico()
    plano = _plano_sintetico()
    modelos = {"M1": ModeloEstaticoFalso(-5.0), "B0": ModeloEstaticoFalso(LOG_UNIFORME)}

    resultado = executar_teste_a(df, plano, modelos, hashes={"M1": "abc"})

    assert set(resultado.modelos) == {"M1", "B0"}
    assert resultado.modelos["M1"].tipo == "probabilistico"
    assert resultado.modelos["M1"].artefato_hash == "abc"
    assert len(resultado.modelos["M1"].log_p or ()) == plano.n_teste
    assert resultado.modelos["M1"].acertos is None


def test_execucao_neural_alinhamento_causal() -> None:
    """A janela do concurso c deve terminar no concurso c-1 (sem vazamento)."""
    df = _historico().reset_index(drop=True)
    plano = _plano_sintetico(window_size=20)
    neural = ModeloNeuralFalso(-2.0)

    executar_teste_a(df, plano, {"M5-SET": neural})

    assert len(neural.recebidos) == plano.n_teste
    pos = {int(c): i for i, c in enumerate(df["concurso"])}
    dezenas = df[[f"d{i}" for i in range(1, 7)]].to_numpy()

    for concurso, (conjunto, x_seq) in zip(plano.concursos_teste, neural.recebidos):
        linha_anterior = pos[concurso] - 1
        multihot_esperado = np.zeros(61, dtype=np.float32)
        multihot_esperado[dezenas[linha_anterior] - 1] = 1.0
        assert x_seq.shape == (1, 20, 61)
        assert np.array_equal(x_seq[0, -1], multihot_esperado), concurso
        # O alvo (conjunto) é o sorteio do próprio concurso.
        assert conjunto == tuple(int(d) for d in sorted(dezenas[pos[concurso]]))


def test_execucao_neural_sem_janela_erro() -> None:
    df = _historico()
    plano = _plano_sintetico()
    with pytest.raises(EvaluationError, match="janela"):
        log_p_conjuntos(ModeloNeuralFalso(), "M5-SET", np.ones((2, 6), dtype=np.int32))


def test_execucao_recusa_m5_cce() -> None:
    df = _historico()
    plano = _plano_sintetico()
    with pytest.raises(EvaluationError, match="pseudo-likelihood"):
        executar_teste_a(df, plano, {"M5-CCE": ModeloEstaticoFalso(0.0)})


def test_execucao_pontual_gera_acertos() -> None:
    df = _historico()
    plano = _plano_sintetico()
    primeira = tuple(int(d) for d in df.iloc[0][[f"d{i}" for i in range(1, 7)]])
    resultado = executar_teste_a(
        df, plano, {"B1": ModeloPontualFalso(primeira)}
    )

    av = resultado.modelos["B1"]
    assert av.tipo == "pontual"
    assert av.log_p is None
    assert len(av.acertos or ()) == plano.n_teste
    assert all(0 <= a <= 6 for a in av.acertos or ())


def test_acertos_pontual_shape_invalido() -> None:
    with pytest.raises(EvaluationError, match="shape"):
        acertos_do_modelo_pontual(
            ModeloPontualFalso((1, 2, 3, 4, 5, 6)),
            "B1",
            np.ones((2, 5), dtype=np.int32),
            [1, 2],
        )


def test_acertos_para_modelo_nao_pontual_erro() -> None:
    with pytest.raises(EvaluationError, match="não é modelo pontual"):
        acertos_do_modelo_pontual(
            ModeloPontualFalso((1, 2, 3, 4, 5, 6)),
            "M1",
            np.ones((1, 6), dtype=np.int32),
            [1],
        )


def test_execucao_e_roundtrip_json(tmp_path: Path) -> None:
    df = _historico()
    plano = _plano_sintetico()
    resultado = executar_teste_a(
        df, plano, {"M1": ModeloEstaticoFalso(-5.0), "B0": ModeloEstaticoFalso(LOG_UNIFORME)}
    )
    caminho = salvar_resultado(resultado, tmp_path / "resultado.json")
    carregado = carregar_resultado(caminho)

    assert carregado.to_dict() == resultado.to_dict()
    with pytest.raises(EvaluationError, match="não será sobrescrito"):
        salvar_resultado(resultado, caminho)


# ---------------------------------------------------------------------------
# 3. Avaliação descritiva
# ---------------------------------------------------------------------------
def test_comparacao_par_valores_analiticos() -> None:
    df = _historico()
    plano = _plano_sintetico()
    resultado = executar_teste_a(
        df,
        plano,
        {"M1": ModeloEstaticoFalso(LOG_UNIFORME + 0.08), "B0": ModeloEstaticoFalso(LOG_UNIFORME)},
    )
    comparacao = comparar_par(resultado, "M1", "B0")

    assert comparacao["n"] == 300
    assert comparacao["delta_medio"] == pytest.approx(0.08)
    assert comparacao["delta_mediana"] == pytest.approx(0.08)
    assert comparacao["delta_dp"] == pytest.approx(0.0)
    assert comparacao["razao_verossimilhanca_geometrica"] == pytest.approx(
        np.exp(0.08)
    )
    assert comparacao["fracao_concursos_favoraveis"] == pytest.approx(1.0)
    assert comparacao["atinge_efeito_minimo"] is True
    assert comparacao["efeito_minimo_relevancia"] == EFEITO_MINIMO_RELEVANCIA


def test_comparacao_abaixo_do_efeito_minimo() -> None:
    df = _historico()
    plano = _plano_sintetico()
    resultado = executar_teste_a(
        df,
        plano,
        {"M1": ModeloEstaticoFalso(LOG_UNIFORME + 0.01), "B0": ModeloEstaticoFalso(LOG_UNIFORME)},
    )
    comparacao = comparar_par(resultado, "M1", "B0")
    assert comparacao["atinge_efeito_minimo"] is False


def test_comparacao_recusa_modelo_pontual() -> None:
    df = _historico()
    plano = _plano_sintetico()
    resultado = executar_teste_a(df, plano, {"B1": ModeloPontualFalso((1, 2, 3, 4, 5, 6))})
    with pytest.raises(EvaluationError, match="pontual"):
        comparar_par(resultado, "B1", "B1")


def test_comparacao_modelo_ausente() -> None:
    df = _historico()
    plano = _plano_sintetico()
    resultado = executar_teste_a(df, plano, {"M1": ModeloEstaticoFalso(-5.0)})
    with pytest.raises(EvaluationError, match="ausente"):
        comparar_par(resultado, "M1", "B0")


def test_relatorio_nao_emite_veredito(tmp_path: Path) -> None:
    df = _historico()
    plano = _plano_sintetico()
    resultado = executar_teste_a(
        df, plano, {"M1": ModeloEstaticoFalso(-5.0), "B0": ModeloEstaticoFalso(LOG_UNIFORME)}
    )
    relatorio = resumir_teste_a(resultado, [("M1", "B0")])
    dados = relatorio.to_dict()

    assert dados["veredito"] is None
    assert dados["inferencia"]["status"] == "pendente"
    assert "Fase 2" in dados["inferencia"]["motivo"]
    assert len(dados["comparacoes"]) == 1

    caminho = salvar_relatorio(relatorio, tmp_path / "relatorio.json")
    assert carregar_relatorio(caminho)["veredito"] is None
    with pytest.raises(EvaluationError, match="não será sobrescrito"):
        salvar_relatorio(relatorio, caminho)


def test_relatorio_exige_comparacoes() -> None:
    df = _historico()
    plano = _plano_sintetico()
    resultado = executar_teste_a(df, plano, {"M1": ModeloEstaticoFalso(-5.0)})
    with pytest.raises(EvaluationError, match="par"):
        resumir_teste_a(resultado, [])


def test_hash_arquivo_arquivo_ausente() -> None:
    with pytest.raises(EvaluationError, match="não encontrado"):
        hash_arquivo("caminho/inexistente.json")


def test_mediana_melhor_epoca_m1_walkforward_c7() -> None:
    from lstm_virada.evaluation import mediana_melhor_epoca_m1_walkforward, EvaluationError
    import pytest

    ajustes = [{"modelo": "M1", "melhor_epoca": i} for i in [5] * 16 + [7] * 17]  # 33
    assert len(ajustes) == 33
    assert mediana_melhor_epoca_m1_walkforward(ajustes) == 7

    ajustes2 = [{"modelo": "M1", "melhor_epoca": e} for e in ([2] * 17 + [3] * 16)]
    assert mediana_melhor_epoca_m1_walkforward(ajustes2) == 2  # median 2.0 -> ceil 2

    with pytest.raises(EvaluationError, match="exatamente 33"):
        mediana_melhor_epoca_m1_walkforward(ajustes[:10])
    with pytest.raises(EvaluationError, match="modelo"):
        mediana_melhor_epoca_m1_walkforward([{"modelo": "M2", "melhor_epoca": 1}] * 33)
    with pytest.raises(EvaluationError, match="melhor_epoca"):
        mediana_melhor_epoca_m1_walkforward([{"modelo": "M1", "melhor_epoca": 0}] * 33)
