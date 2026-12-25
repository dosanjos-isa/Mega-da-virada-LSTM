"""Testes do pipeline de geração (unidade 1.2).

Cobre:
- seleção de modelos/baselines pelo CLI;
- contrato da janela de inferência (x_seq/x_static);
- aplicação real da temperatura;
- amostragem exata (B2a/M3/M5 por DP; M4 sequencial; M1/B2b PL; M2 Fisher);
- exigência de artefato/modelo ajustado;
- estrutura das saídas e metadados persistidos.
"""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from lstm_virada.baselines import (
    B1MaisFrequentes,
    B2aProdutoPosicional,
    B2bPLFrequenciaEmpirica,
    B3ConcursoAnterior,
)
from lstm_virada.generation import (
    MODELOS_GERACAO,
    GenerationError,
    Generator,
    load_generation,
    save_generation,
)
from lstm_virada.models import (
    VARIANTE_CCE,
    VARIANTE_SET,
    FisherModel,
    LSTMSeisCabecas,
    PlackettLuce,
    SeqPLModel,
)

TF_DISPONIVEL = importlib.util.find_spec("tensorflow") is not None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _janela(window_size: int = 20) -> dict[str, np.ndarray]:
    return {
        "x_seq": np.zeros((1, window_size, 61), dtype=np.float32),
        "x_static": np.zeros((1, 1), dtype=np.float32),
        "expected_target_concurso": 9999,
    }


def _validar_jogo(jogo: list[int]) -> None:
    assert len(jogo) == 6
    assert len(set(jogo)) == 6
    assert all(1 <= int(d) <= 60 for d in jogo)
    assert jogo == sorted(jogo)


def _dataset(n: int = 120, seed: int = 7):
    rng = np.random.default_rng(seed)
    dezenas = np.sort(
        np.array(
            [rng.choice(np.arange(1, 61), 6, replace=False) for _ in range(n)]
        ),
        axis=1,
    ).astype(np.int32)
    concursos = np.arange(1, n + 1, dtype=np.int64)
    return concursos, dezenas


def _P_dois_conjuntos(p_a: float = 0.7) -> np.ndarray:
    """Matriz P em que apenas {1,3,4,5,6,7} e {2,3,4,5,6,7} têm massa.

    P_1(1)=p_a, P_1(2)=1-p_a; P_j(j+2)=1 para j=1..5.
    """
    P = np.zeros((6, 60), dtype=np.float64)
    P[0, 0] = p_a
    P[0, 1] = 1.0 - p_a
    for j in range(1, 6):
        P[j, j + 1] = 1.0
    return P


def _p_temperado(p: float, T: float) -> float:
    if T == 1.0:
        return p
    a = p ** (1.0 / T)
    b = (1.0 - p) ** (1.0 / T)
    return a / (a + b)


def _frequencias(gen: Generator, n: int) -> Counter:
    contagem: Counter = Counter()
    for _ in range(n):
        contagem[tuple(gen._sample_one_game())] += 1
    return contagem


# ---------------------------------------------------------------------------
# 1. CLI
# ---------------------------------------------------------------------------
def test_parser_aceita_todos_os_modelos_de_geracao() -> None:
    import run_generation

    parser = run_generation.construir_parser()
    for nome in MODELOS_GERACAO:
        args = parser.parse_args(["--modelo", nome])
        assert args.modelo == nome


def test_parser_rejeita_modelo_fora_do_contrato() -> None:
    import run_generation

    parser = run_generation.construir_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--modelo", "M9"])


def test_parser_temperatura_e_janela() -> None:
    import run_generation

    parser = run_generation.construir_parser()
    args = parser.parse_args(["--modelo", "M1", "--temperatura", "0.7"])
    assert args.temperatura == pytest.approx(0.7)
    with pytest.raises(SystemExit):
        parser.parse_args(["--modelo", "M1", "--window-size", "25"])


# ---------------------------------------------------------------------------
# 2. Validação de combinações inválidas
# ---------------------------------------------------------------------------
def test_modelo_invalido_erro_explicito() -> None:
    with pytest.raises(GenerationError, match="não suportado"):
        Generator(model_name="M9")


def test_temperatura_invalida() -> None:
    with pytest.raises(GenerationError, match="temperatura"):
        Generator(model_name="M0", temperature=0.0)
    with pytest.raises(GenerationError, match="temperatura"):
        Generator(model_name="M0", temperature=float("nan"))
    with pytest.raises(GenerationError, match="não é definida"):
        Generator(model_name="M0", temperature=0.5)
    with pytest.raises(GenerationError, match="não é definida"):
        Generator(model_name="B1", model=B1MaisFrequentes(), temperature=0.5)


def test_modelo_ausente_erro() -> None:
    with pytest.raises(GenerationError, match="exige um objeto"):
        Generator(model_name="M1")
    with pytest.raises(GenerationError, match="exige um objeto"):
        Generator(model_name="B2a")


def test_neural_sem_janela_erro() -> None:
    modelo = LSTMSeisCabecas(variante=VARIANTE_SET)
    with pytest.raises(GenerationError, match="janela_inferencia"):
        Generator(model_name="M5-SET", model=modelo)


def test_janela_shape_invalida() -> None:
    modelo = LSTMSeisCabecas(variante=VARIANTE_SET)
    with pytest.raises(GenerationError, match="x_seq deve ter shape"):
        Generator(
            model_name="M5-SET",
            model=modelo,
            janela_inferencia=np.zeros((2, 20, 61), dtype=np.float32),
        )
    with pytest.raises(GenerationError, match="x_static deve ter shape"):
        Generator(
            model_name="M5-SET",
            model=modelo,
            janela_inferencia={
                "x_seq": np.zeros((1, 20, 61), dtype=np.float32),
                "x_static": np.zeros((3, 1), dtype=np.float32),
            },
        )


def test_k_e_diversidade_invalidos() -> None:
    gen = Generator(model_name="M0", seed=1)
    with pytest.raises(GenerationError, match="K deve"):
        gen.generate(K=0)
    with pytest.raises(GenerationError, match="max_shared_numbers"):
        gen.generate(K=2, max_shared_numbers=7)


def test_m3_rejeita_positional_empirico() -> None:
    """E-001: M3 é neural; o produto posicional empírico é B2a."""
    from lstm_virada.models import PositionalModel

    with pytest.raises(GenerationError, match="LSTMSeisCabecas"):
        Generator(
            model_name="M3",
            model=PositionalModel(),
            janela_inferencia=_janela(),
        )


# ---------------------------------------------------------------------------
# 3. Uniforme e estrutura
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("nome", ["M0", "B0"])
def test_uniforme_estrutura(nome: str) -> None:
    gen = Generator(model_name=nome, seed=42)
    resultado = gen.generate(K=20, max_shared_numbers=4)
    assert len(resultado.games) == 20
    for jogo in resultado.games:
        _validar_jogo(jogo)
    assert resultado.metadata.model_name == nome
    assert resultado.metadata.temperature == 1.0


# ---------------------------------------------------------------------------
# 4. Amostragem exata (B2a e neural)
# ---------------------------------------------------------------------------
def test_b2a_amostragem_exata_dois_conjuntos() -> None:
    P = _P_dois_conjuntos(0.7)
    b2a = B2aProdutoPosicional()
    b2a._P_j = P

    gen = Generator(model_name="B2a", model=b2a, seed=11)
    contagem = _frequencias(gen, 4000)

    conjunto_a = (1, 3, 4, 5, 6, 7)
    conjunto_b = (2, 3, 4, 5, 6, 7)
    assert set(contagem) == {conjunto_a, conjunto_b}
    freq_a = contagem[conjunto_a] / 4000
    assert freq_a == pytest.approx(0.7, abs=0.03)
    assert contagem[conjunto_b] / 4000 == pytest.approx(0.3, abs=0.03)


def test_b2a_temperatura_muda_distribuicao_analiticamente() -> None:
    P = _P_dois_conjuntos(0.7)
    b2a = B2aProdutoPosicional()
    b2a._P_j = P

    conjunto_a = (1, 3, 4, 5, 6, 7)
    for T in (0.5, 2.0):
        gen = Generator(
            model_name="B2a", model=b2a, seed=13, temperature=T
        )
        contagem = _frequencias(gen, 4000)
        esperado = _p_temperado(0.7, T)
        assert contagem[conjunto_a] / 4000 == pytest.approx(
            esperado, abs=0.035
        )


def _modelo_lstm_com_P(P: np.ndarray) -> LSTMSeisCabecas:
    modelo = LSTMSeisCabecas(variante=VARIANTE_SET)
    modelo._obter_P_para_janela = lambda x_seq, x_static: P  # type: ignore[method-assign]
    return modelo


def test_m5_set_aceita_janela_dict_e_amostra_dois_conjuntos() -> None:
    P = _P_dois_conjuntos(0.7)
    modelo = _modelo_lstm_com_P(P)

    gen = Generator(
        model_name="M5-SET",
        model=modelo,
        seed=17,
        janela_inferencia=_janela(),
    )
    contagem = _frequencias(gen, 3000)
    assert set(contagem) == {(1, 3, 4, 5, 6, 7), (2, 3, 4, 5, 6, 7)}
    assert contagem[(1, 3, 4, 5, 6, 7)] / 3000 == pytest.approx(0.7, abs=0.035)


def test_m3_alias_gera_identico_ao_m5_set() -> None:
    P = _P_dois_conjuntos(0.6)
    janela = _janela()

    gen_m3 = Generator(
        model_name="M3",
        model=_modelo_lstm_com_P(P),
        seed=23,
        janela_inferencia=janela,
    )
    gen_m5 = Generator(
        model_name="M5-SET",
        model=_modelo_lstm_com_P(P),
        seed=23,
        janela_inferencia=janela,
    )

    r3 = gen_m3.generate(K=10, max_shared_numbers=6)
    r5 = gen_m5.generate(K=10, max_shared_numbers=6)
    assert r3.games == r5.games
    assert r3.metadata.model_name == "M3"
    assert r3.metadata.strategy == "M5-SET"
    assert r5.metadata.strategy == "M5-SET"


def test_m5_cce_usa_mesmo_sampler_posicional() -> None:
    P = _P_dois_conjuntos(0.8)
    modelo = LSTMSeisCabecas(
        variante=VARIANTE_CCE, window_size=20
    )
    modelo._obter_P_para_janela = lambda x_seq, x_static: P  # type: ignore[method-assign]
    gen = Generator(
        model_name="M5-CCE",
        model=modelo,
        seed=29,
        janela_inferencia=_janela(),
    )
    resultado = gen.generate(K=5, max_shared_numbers=6)
    assert len(resultado.games) == 5
    for jogo in resultado.games:
        _validar_jogo(jogo)


def test_m5_set_temperatura_analitica() -> None:
    """A temperatura deve alterar a distribuição também no caminho neural.

    Regressão: o caminho posicional neural aplicava o DP sobre ``P`` sem
    temperar, ao contrário de B2a. Com dois conjuntos possíveis, a
    probabilidade do conjunto A segue ``p^(1/T) / (p^(1/T) + (1-p)^(1/T))``.
    """
    P = _P_dois_conjuntos(0.7)
    conjunto_a = (1, 3, 4, 5, 6, 7)

    for T in (0.4, 2.5):
        gen = Generator(
            model_name="M5-SET",
            model=_modelo_lstm_com_P(P),
            seed=19,
            temperature=T,
            janela_inferencia=_janela(),
        )
        contagem = _frequencias(gen, 4000)
        esperado = _p_temperado(0.7, T)
        assert contagem[conjunto_a] / 4000 == pytest.approx(
            esperado, abs=0.035
        )

    # T = 1 deve reproduzir a distribuição não temperada.
    gen_t1 = Generator(
        model_name="M5-SET",
        model=_modelo_lstm_com_P(P),
        seed=19,
        temperature=1.0,
        janela_inferencia=_janela(),
    )
    contagem_t1 = _frequencias(gen_t1, 3000)
    assert contagem_t1[conjunto_a] / 3000 == pytest.approx(0.7, abs=0.04)


def test_m4_amostragem_sequencial_bate_com_probabilidade_analitica() -> None:
    """M4 deve amostrar a PL sequencial, não o DP posicional.

    Assinatura matemática da PL sequencial (spec §21.2):

        P_ord(a, b) = w_0[a] / S_0 * w_1[b] / (S_1 - w_1[a])

    O denominador do passo 1 **subtrai** a massa da dezena já usada. Para
    tornar esse efeito dominante, o passo 1 concentra peso 100 na dezena 1 e
    peso 1 nas dezenas 2-4 (S_1 = 103). Se a dezena 1 sai no passo 0, a massa
    restante cai de 103 para 3 e cada dezena restante fica ~33x mais provável.

    Ignorar a subtração (produto de marginais / DP posicional) levaria
    ``P({1, b})`` a ~0.245 em vez de ~0.328, ou seja, o teste tem poder real
    para detectar o caminho de amostragem errado.
    """
    w0 = np.ones(4, dtype=np.float64)
    w1 = np.array([100.0, 1.0, 1.0, 1.0], dtype=np.float64)
    soma0 = float(w0.sum())
    soma1 = float(w1.sum())

    # Passos 2-5 fixam as dezenas 5-8 (índices 4-7), garantindo ordem
    # crescente em relação às dezenas 1-4 e mantendo a massa concentrada.
    W = np.zeros((6, 60), dtype=np.float64)
    W[0, :4] = w0
    W[1, :4] = w1
    for j in range(2, 6):
        W[j, j + 2] = 1.0

    modelo = SeqPLModel(window_size=20)
    modelo._obter_pesos_para_janela = lambda x_seq, x_static: W  # type: ignore[method-assign]

    def _conjunto(a: int, b: int) -> tuple[int, ...]:
        return tuple(sorted([a + 1, b + 1, 5, 6, 7, 8]))

    analitico: dict[tuple[int, ...], float] = {}
    sem_subtracao: dict[tuple[int, ...], float] = {}
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            p_ord = (w0[a] / soma0) * (w1[b] / (soma1 - w1[a]))
            analitico[_conjunto(a, b)] = (
                analitico.get(_conjunto(a, b), 0.0) + float(p_ord)
            )
            # Alternativa errada: denominador sem remover a massa já usada.
            p_errado = (w0[a] / soma0) * (w1[b] / soma1)
            sem_subtracao[_conjunto(a, b)] = (
                sem_subtracao.get(_conjunto(a, b), 0.0) + float(p_errado)
            )

    # A distribuição analítica é uma pmf sobre os C(4,2) = 6 conjuntos possíveis.
    assert sum(analitico.values()) == pytest.approx(1.0)
    assert len(analitico) == 6

    # O teste só tem poder se as duas distribuições forem bem diferentes.
    assert (
        max(
            abs(analitico[k] - sem_subtracao[k]) for k in analitico
        )
        > 0.05
    )

    gen = Generator(
        model_name="M4",
        model=modelo,
        seed=31,
        janela_inferencia=_janela(),
    )
    n = 10000
    contagem = _frequencias(gen, n)

    assert set(contagem) <= set(analitico)
    for conjunto, prob in analitico.items():
        observado = contagem.get(conjunto, 0) / n
        assert observado == pytest.approx(prob, abs=0.02), conjunto


# ---------------------------------------------------------------------------
# 5. Baselines e modelos estáticos
# ---------------------------------------------------------------------------
def test_m1_pl_estrutura_e_temperatura() -> None:
    modelo = PlackettLuce()
    modelo.ajustar_pesos({i: float(i) for i in range(1, 61)})

    gen = Generator(model_name="M1", model=modelo, seed=37)
    resultado = gen.generate(K=15, max_shared_numbers=4)
    assert len(resultado.games) == 15
    for jogo in resultado.games:
        _validar_jogo(jogo)

    # T < 1 concentra nas dezenas de maior peso.
    frio = Generator(model_name="M1", model=modelo, seed=41, temperature=0.2)
    contagem = Counter()
    for _ in range(500):
        contagem.update(frio._sample_one_game())
    assert contagem[60] > contagem[1]


def test_m2_fisher_estrutura() -> None:
    modelo = FisherModel()
    modelo.ajustar_pesos({i: 1.0 + i / 60.0 for i in range(1, 61)})
    gen = Generator(model_name="M2", model=modelo, seed=43)
    resultado = gen.generate(K=10, max_shared_numbers=4)
    assert len(resultado.games) == 10
    for jogo in resultado.games:
        _validar_jogo(jogo)


def test_m2_amostragem_recursiva_exata_por_enumeracao() -> None:
    """Verifica a exatidão do amostrador de Fisher contra enumeração completa.

    Com 7 dezenas e k = 6 há apenas C(7,6) = 7 conjuntos possíveis, então a
    distribuição de Fisher pode ser calculada exatamente:
    ``P(S) = prod_{i em S} w_i / e_6(w)``. O amostrador recursivo
    (spec §21.2) deve reproduzi-la.
    """
    from itertools import combinations
    from math import prod

    w7 = np.array([7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float64)
    k = 6
    e6 = sum(prod(w7[i] for i in comb) for comb in combinations(range(7), k))
    exato = {
        tuple(i + 1 for i in comb): prod(w7[i] for i in comb) / e6
        for comb in combinations(range(7), k)
    }
    assert sum(exato.values()) == pytest.approx(1.0)

    modelo = FisherModel()
    modelo.ajustar_pesos({i: 1.0 for i in range(1, 61)})
    gen = Generator(model_name="M2", model=modelo, seed=101)

    n = 8000
    contagem: Counter = Counter(tuple(gen._sample_fisher(w7)) for _ in range(n))

    assert set(contagem) == set(exato)
    for conjunto, prob in exato.items():
        assert contagem[conjunto] / n == pytest.approx(prob, abs=0.01), conjunto


def test_b2b_usa_pesos_empiricos() -> None:
    _, dezenas = _dataset()
    b2b = B2bPLFrequenciaEmpirica()
    b2b.ajustar(dezenas)
    gen = Generator(model_name="B2b", model=b2b, seed=47)
    resultado = gen.generate(K=10, max_shared_numbers=3)
    assert len(resultado.games) == 10
    for jogo in resultado.games:
        _validar_jogo(jogo)


def test_b1_pontual_gera_um_unico_e_satura() -> None:
    _, dezenas = _dataset()
    b1 = B1MaisFrequentes()
    b1.ajustar(dezenas)

    gen = Generator(model_name="B1", model=b1, seed=53)
    resultado = gen.generate(K=10, max_shared_numbers=4)
    assert len(resultado.games) == 1
    assert resultado.games[0] == list(b1.conjunto_predito())
    assert resultado.metadata.saturated is True


def test_b1_nao_ajustado_erro() -> None:
    with pytest.raises(GenerationError, match="não foi ajustado"):
        Generator(model_name="B1", model=B1MaisFrequentes())


def test_b3_pontual_concurso_anterior() -> None:
    concursos, dezenas = _dataset()
    b3 = B3ConcursoAnterior()
    b3.ajustar(concursos, dezenas)

    gen = Generator(
        model_name="B3", model=b3, seed=59, concurso_alvo=50
    )
    resultado = gen.generate(K=5, max_shared_numbers=4)
    assert len(resultado.games) == 1
    assert resultado.games[0] == [int(d) for d in dezenas[48]]
    assert resultado.metadata.saturated is True


def test_b3_sem_concurso_alvo_erro() -> None:
    concursos, dezenas = _dataset()
    b3 = B3ConcursoAnterior()
    b3.ajustar(concursos, dezenas)
    with pytest.raises(GenerationError, match="concurso alvo"):
        Generator(model_name="B3", model=b3)


# ---------------------------------------------------------------------------
# 6. Carregamento de artefatos e persistência
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("nome", ["M1", "M2"])
def test_carregar_artefato_estatico_e_gerar(nome: str, tmp_path: Path) -> None:
    import run_generation

    modelo = PlackettLuce() if nome == "M1" else FisherModel()
    modelo.ajustar_pesos({i: 1.0 for i in range(1, 61)})
    caminho = tmp_path / f"{nome}.json"
    modelo.save(caminho)

    carregado = run_generation._carregar_modelo_treinado(nome, str(caminho), 20)
    gen = Generator(model_name=nome, model=carregado, seed=61)
    resultado = gen.generate(K=5, max_shared_numbers=4)
    assert len(resultado.games) == 5
    for jogo in resultado.games:
        _validar_jogo(jogo)


@pytest.mark.skipif(not TF_DISPONIVEL, reason="TensorFlow não instalado")
@pytest.mark.parametrize("nome", ["M3", "M4", "M5-SET", "M5-CCE"])
def test_carregar_artefato_neural_e_gerar(nome: str, tmp_path: Path) -> None:
    import run_generation

    if nome == "M4":
        modelo = SeqPLModel(window_size=20)
    else:
        variante = VARIANTE_CCE if nome == "M5-CCE" else VARIANTE_SET
        modelo = LSTMSeisCabecas(variante=variante, window_size=20)
    caminho = tmp_path / f"{nome}.keras"
    modelo._obter_ou_construir_rede().save(str(caminho))

    carregado = run_generation._carregar_modelo_treinado(nome, str(caminho), 20)
    gen = Generator(
        model_name=nome,
        model=carregado,
        seed=67,
        janela_inferencia=_janela(),
    )
    resultado = gen.generate(K=3, max_shared_numbers=4)
    assert len(resultado.games) == 3
    for jogo in resultado.games:
        _validar_jogo(jogo)


def test_artefato_inexistente_erro() -> None:
    import run_generation

    with pytest.raises(GenerationError, match="não encontrado"):
        run_generation._carregar_modelo_treinado(
            "M1", "caminho/que/nao/existe.json", 20
        )


def test_metadados_persistidos_roundtrip(tmp_path: Path) -> None:
    gen = Generator(model_name="M0", seed=71, temperature=1.0)
    resultado = gen.generate(
        K=5,
        max_shared_numbers=2,
        dataset_hash="abc",
        config_hash="def",
        commit="123",
        model_hash="hash-modelo",
    )
    caminho = save_generation(resultado, tmp_path)
    carregado = load_generation(caminho)

    assert carregado.games == resultado.games
    assert carregado.metadata.model_name == "M0"
    assert carregado.metadata.seed == 71
    assert carregado.metadata.dataset_hash == "abc"
    assert carregado.metadata.config_hash == "def"
    assert carregado.metadata.commit == "123"
    assert carregado.metadata.model_hash == "hash-modelo"
    assert carregado.metadata.temperature == 1.0
