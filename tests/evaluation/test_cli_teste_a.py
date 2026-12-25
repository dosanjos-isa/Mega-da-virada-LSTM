"""Testes do CLI do Teste A (etapas separadas e códigos de erro)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import run_teste_a
from lstm_virada.evaluation import EvaluationError


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def test_parser_exige_etapa() -> None:
    with pytest.raises(SystemExit):
        run_teste_a.construir_parser().parse_args([])


@pytest.mark.parametrize("etapa", ["preparar", "executar", "avaliar"])
def test_parser_aceita_etapas(etapa: str) -> None:
    parser = run_teste_a.construir_parser()
    exigidos = {
        "preparar": ["--saida", "x.json"],
        "executar": ["--plano", "p.json", "--saida", "r.json"],
        "avaliar": ["--resultado", "r.json", "--saida", "a.json"],
    }[etapa]
    args = parser.parse_args([etapa, *exigidos])
    assert args.etapa == etapa


def test_parser_janela_invalida() -> None:
    with pytest.raises(SystemExit):
        run_teste_a.construir_parser().parse_args(
            ["preparar", "--saida", "x.json", "--window-size", "25"]
        )


def test_parser_modelo_repetivel() -> None:
    args = run_teste_a.construir_parser().parse_args(
        [
            "executar",
            "--plano",
            "p.json",
            "--saida",
            "r.json",
            "--modelo",
            "B0=auto",
            "--modelo",
            "M1=x.json",
        ]
    )
    assert args.modelo == ["B0=auto", "M1=x.json"]


def test_parser_comparacao_repetivel() -> None:
    args = run_teste_a.construir_parser().parse_args(
        [
            "avaliar",
            "--resultado",
            "r.json",
            "--saida",
            "a.json",
            "--comparar",
            "M1:B0",
            "--comparar",
            "B2a:M5-SET",
        ]
    )
    assert args.comparar == ["M1:B0", "B2a:M5-SET"]


# ---------------------------------------------------------------------------
# Parsers auxiliares
# ---------------------------------------------------------------------------
def test_parse_especificacao_ok() -> None:
    assert run_teste_a.parse_especificacao("m1=artefatos/m1.json") == (
        "M1",
        "artefatos/m1.json",
    )
    assert run_teste_a.parse_especificacao("b2a=auto") == ("B2a", "auto")
    assert run_teste_a.parse_especificacao("m5-set=x.keras") == ("M5-SET", "x.keras")


@pytest.mark.parametrize("entrada", ["M1", "M1=", "=auto", "=", "M9=x.json"])
def test_parse_especificacao_invalida(entrada: str) -> None:
    with pytest.raises(EvaluationError):
        run_teste_a.parse_especificacao(entrada)


def test_parse_comparacao_ok() -> None:
    assert run_teste_a.parse_comparacao("m1:b0") == ("M1", "B0")
    assert run_teste_a.parse_comparacao("B2A:M5-set") == ("B2a", "M5-SET")


@pytest.mark.parametrize("entrada", ["M1", "M1:", ":B0", "A:B:C", "M1:M9"])
def test_parse_comparacao_invalida(entrada: str) -> None:
    with pytest.raises(EvaluationError):
        run_teste_a.parse_comparacao(entrada)


# ---------------------------------------------------------------------------
# Fluxo com arquivos
# ---------------------------------------------------------------------------
def _resultado_json_minimo(tmp_path: Path) -> Path:
    """Escreve um resultado sintético válido (2 modelos, n=3)."""
    import json

    log_uniforme = float(-np.log(50_063_860))
    dados = {
        "versao_esquema": 1,
        "criado_em": "2026-01-01T00:00:00Z",
        "plano": {
            "versao_esquema": 1,
            "criado_em": "2026-01-01T00:00:00Z",
            "dataset_hash": "x" * 64,
            "window_size": 20,
            "n_treino": 100,
            "n_val": 300,
            "n_teste": 3,
            "inicio_teste": 701,
            "fim_teste": 703,
            "inicio_val": 401,
            "fim_val": 700,
            "concursos_teste": [701, 702, 703],
        },
        "modelos": {
            "M1": {
                "tipo": "probabilistico",
                "artefato_hash": None,
                "log_p": [log_uniforme + 0.10, log_uniforme + 0.20, log_uniforme],
                "acertos": None,
            },
            "B0": {
                "tipo": "probabilistico",
                "artefato_hash": None,
                "log_p": [log_uniforme, log_uniforme, log_uniforme],
                "acertos": None,
            },
        },
    }
    caminho = tmp_path / "resultado.json"
    caminho.write_text(json.dumps(dados), encoding="utf-8")
    return caminho


def test_executar_recusa_artefato_sem_metadados(tmp_path: Path) -> None:
    # C1/E-003: artefato de arquivo sem sidecar .meta.json deve ser recusado.
    from scripts.run_teste_a import _carregar_modelo
    from lstm_virada.evaluation import EvaluationError
    import pytest

    artefato = tmp_path / "M1_seed0.json"
    artefato.write_text("{}", encoding="utf-8")
    with pytest.raises(EvaluationError, match="metadados"):
        _carregar_modelo("M1", str(artefato), 20)


def test_recusa_metadados_treino_casos_c1(tmp_path: Path) -> None:
    # C1/E-003: recusar campo ausente, >=2773 treino/val, finalidade errada, hash/seed inválidos.
    import pytest
    from lstm_virada.artifacts import validar_metadados_treino

    base = {
        "finalidade": "teste-a",
        "ultimo_concurso_treino": 2470,
        "ultimo_concurso_validacao": 2772,
        "seed": 0,
        "epoca_escolhida": 10,
        "hash_dataset": "d" * 64,
        "commit": "a" * 40,
    }
    assert validar_metadados_treino(base, finalidade_esperada="teste-a")["valido"] is True

    sem_campo = dict(base)
    del sem_campo["seed"]
    assert validar_metadados_treino(sem_campo, finalidade_esperada="teste-a")["valido"] is False

    vazamento_treino = dict(base, ultimo_concurso_treino=2773)
    r = validar_metadados_treino(vazamento_treino, finalidade_esperada="teste-a")
    assert r["valido"] is False and any(">= 2773" in e for e in r["erros"])

    vazamento_val = dict(base, ultimo_concurso_validacao=2773)
    r = validar_metadados_treino(vazamento_val, finalidade_esperada="teste-a")
    assert r["valido"] is False and any(">= 2773" in e for e in r["erros"])

    finalidade_errada = dict(base, finalidade="walk-forward")
    assert validar_metadados_treino(finalidade_errada, finalidade_esperada="teste-a")["valido"] is False

    hash_ruim = dict(base, hash_dataset="abc")
    assert validar_metadados_treino(hash_ruim, finalidade_esperada="teste-a")["valido"] is False

    seed_ruim = dict(base, seed="0")
    assert validar_metadados_treino(seed_ruim, finalidade_esperada="teste-a")["valido"] is False

def test_recusa_seeds_pre_registradas_c2() -> None:
    import pytest
    from scripts.run_teste_a import validar_seeds_pre_registradas
    from lstm_virada.evaluation import EvaluationError

    validar_seeds_pre_registradas("M1", [0, 1, 2])  # ok (spec §13.1)
    with pytest.raises(EvaluationError, match="faltantes"):
        validar_seeds_pre_registradas("M3", [0, 1, 2])
    with pytest.raises(EvaluationError, match="repetida"):
        validar_seeds_pre_registradas("M1", [0, 0])
    with pytest.raises(EvaluationError, match="fora da lista"):
        validar_seeds_pre_registradas("M2", [0, 1, 2, 99])


def test_avaliar_grava_relatorio_descritivo(tmp_path: Path) -> None:
    resultado = _resultado_json_minimo(tmp_path)
    saida = tmp_path / "relatorio.json"

    codigo = run_teste_a.main(
        [
            "avaliar",
            "--resultado",
            str(resultado),
            "--saida",
            str(saida),
            "--comparar",
            "M1:B0",
        ]
    )

    assert codigo == 0
    import json

    dados = json.loads(saida.read_text(encoding="utf-8"))
    assert dados["veredito"] is None
    assert dados["inferencia"]["status"] == "pendente"
    comparacao = dados["comparacoes"][0]
    assert comparacao["n"] == 3
    assert comparacao["delta_medio"] == pytest.approx(0.1)
    assert comparacao["razao_verossimilhanca_geometrica"] == pytest.approx(
        np.exp(0.1)
    )
    # Rastreabilidade preenchida pelo CLI.
    assert "commit" in dados
    assert "versao_pacote" in dados


def test_preparar_plano_inexistente_erro(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="não encontrado"):
        run_teste_a.main(
            [
                "executar",
                "--plano",
                str(tmp_path / "nao_existe.json"),
                "--saida",
                str(tmp_path / "r.json"),
                "--modelo",
                "B0=auto",
            ]
        )


def test_executar_sem_modelos_erro(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="--modelo"):
        run_teste_a.main(
            [
                "executar",
                "--plano",
                str(tmp_path / "p.json"),
                "--saida",
                str(tmp_path / "r.json"),
            ]
        )


def _plano_valido(tmp_path: Path) -> Path:
    """Gera um plano JSON válido para os testes que exigem carregamento de plano."""
    import json

    dados = {
        "versao_esquema": 1,
        "criado_em": "2026-01-01T00:00:00Z",
        "dataset_hash": "x" * 64,
        "window_size": 20,
        "n_treino": 600,
        "n_val": 300,
        "n_teste": 3,
        "inicio_teste": 701,
        "fim_teste": 703,
        "inicio_val": 401,
        "fim_val": 700,
        "concursos_teste": [701, 702, 703],
    }
    caminho = tmp_path / "plano.json"
    caminho.write_text(json.dumps(dados), encoding="utf-8")
    return caminho


def test_executar_modelo_treinado_sem_artefato_erro(tmp_path: Path) -> None:
    plano = _plano_valido(tmp_path)
    with pytest.raises(EvaluationError, match="exige um artefato treinado"):
        run_teste_a.main(
            [
                "executar",
                "--plano",
                str(plano),
                "--saida",
                str(tmp_path / "r.json"),
                "--modelo",
                "M1=auto",
            ]
        )


def test_executar_recusa_pontual(tmp_path: Path) -> None:
    plano = tmp_path / "p.json"
    plano.write_text("{}", encoding="utf-8")
    with pytest.raises(EvaluationError, match="pontual"):
        run_teste_a.main(
            [
                "executar",
                "--plano",
                str(plano),
                "--saida",
                str(tmp_path / "r.json"),
                "--modelo",
                "B1=auto",
            ]
        )
