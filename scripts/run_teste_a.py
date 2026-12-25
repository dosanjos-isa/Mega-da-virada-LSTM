"""CLI do Teste A: planejamento, execução e avaliação em etapas separadas.

Uso:
    # 1. Congela o recorte pré-registrado (300 concursos regulares 2773-3074)
    python scripts/run_teste_a.py preparar --saida artifacts/teste_a/plano.json

    # 2. Calcula log-score/acertos por concurso (nada é agregado aqui)
    python scripts/run_teste_a.py executar --plano artifacts/teste_a/plano.json \
        --saida artifacts/teste_a/resultado.json \
        --modelo B0=auto --modelo B2a=auto \
        --modelo M1=artifacts/modelos/M1_seed42_<ts>.json

    # 3. Relatório descritivo (sem p-valor/veredito: Fase 2)
    python scripts/run_teste_a.py avaliar --resultado artifacts/teste_a/resultado.json \
        --saida artifacts/teste_a/relatorio.json --comparar M1:B0 --comparar B2a:M5-SET

`--modelo NOME=auto` ajusta um baseline a partir do histórico processado;
`--modelo NOME=CAMINHO` carrega um artefato treinado (`.json` para M1/M2,
`.keras` para M3/M4/M5).

Este script deve ser executado dentro do ambiente de treino (.venv-treino).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from lstm_virada.evaluation import (
    MODELOS_PONTUAIS,
    EvaluationError,
    carregar_plano,
    carregar_resultado,
    executar_teste_a,
    hash_arquivo,
    montar_plano_teste_a,
    resumir_teste_a,
    salvar_plano,
    salvar_relatorio,
    salvar_resultado,
)
_CSV_PROCESSADO = Path("data/processed/dataset_megasena_virada_processed.csv")
_MODELOS_NEURAIS = ("M4", "M5-SET", "M5-CCE")

_CANONICO: dict[str, str] | None = None


def _mapa_canonico() -> dict[str, str]:
    """Mapa case-insensitive -> nome canônico ("b2a" -> "B2a").

    Import tardio: `lstm_virada.generation` carrega Keras/TF, e as etapas
    `preparar`/`avaliar` não precisam disso.
    """
    global _CANONICO
    if _CANONICO is None:
        from lstm_virada.generation import MODELOS_GERACAO

        _CANONICO = {nome.upper(): nome for nome in MODELOS_GERACAO}
    return _CANONICO


def _canonico(nome: str) -> str:
    """Normaliza um nome de modelo, recusando nomes fora do contrato."""
    mapa = _mapa_canonico()
    canonico = mapa.get(nome.strip().upper())
    if canonico is None:
        raise EvaluationError(
            f"Modelo desconhecido: {nome!r}. Esperado um de {tuple(mapa.values())}."
        )
    return canonico


def construir_parser() -> argparse.ArgumentParser:
    """Constrói o parser do CLI (exposto para testes)."""
    parser = argparse.ArgumentParser(
        description="Teste A: 300 concursos regulares mais recentes (spec §14.2)"
    )
    sub = parser.add_subparsers(dest="etapa", required=True)

    preparar = sub.add_parser(
        "preparar", help="Congela o recorte e grava o plano em JSON"
    )
    preparar.add_argument("--saida", required=True, help="Caminho do plano JSON")
    preparar.add_argument(
        "--window-size", type=int, choices=[10, 20, 40], default=20
    )
    preparar.add_argument("--dataset", default=str(_CSV_PROCESSADO))
    preparar.add_argument(
        "--sem-referencia",
        action="store_true",
        help="Aceita recorte diferente do pré-registrado (apenas para depuração)",
    )

    executar = sub.add_parser(
        "executar", help="Calcula log-score/acertos por concurso de teste"
    )
    executar.add_argument("--plano", required=True)
    executar.add_argument("--saida", required=True)
    executar.add_argument("--dataset", default=str(_CSV_PROCESSADO))
    executar.add_argument(
        "--modelo",
        action="append",
        default=[],
        metavar="NOME=CAMINHO",
        help="Modelo a avaliar; use NOME=auto para ajustar um baseline",
    )

    avaliar = sub.add_parser(
        "avaliar", help="Relatório descritivo dos pares modelo:baseline"
    )
    avaliar.add_argument("--resultado", required=True)
    avaliar.add_argument("--saida", required=True)
    avaliar.add_argument(
        "--comparar",
        action="append",
        default=[],
        metavar="MODELO:BASELINE",
    )
    return parser


def parse_especificacao(especificacao: str) -> tuple[str, str]:
    """Divide ``NOME=CAMINHO`` em (nome canônico, caminho)."""
    if "=" not in especificacao:
        raise EvaluationError(
            f"Especificação inválida {especificacao!r}: use NOME=CAMINHO ou NOME=auto."
        )
    nome, caminho = especificacao.split("=", 1)
    if not nome.strip() or not caminho.strip():
        raise EvaluationError(
            f"Especificação inválida {especificacao!r}: nome e caminho são obrigatórios."
        )
    return _canonico(nome), caminho.strip()


def parse_comparacao(comparacao: str) -> tuple[str, str]:
    """Divide ``MODELO:BASELINE`` em (modelo canônico, baseline canônico)."""
    if comparacao.count(":") != 1:
        raise EvaluationError(
            f"Comparação inválida {comparacao!r}: use MODELO:BASELINE."
        )
    modelo, baseline = comparacao.split(":")
    if not modelo.strip() or not baseline.strip():
        raise EvaluationError(
            f"Comparação inválida {comparacao!r}: modelo e baseline são obrigatórios."
        )
    return _canonico(modelo), _canonico(baseline)


def _carregar_modelo(nome: str, caminho: str, window_size: int):
    """Carrega um artefato treinado ou ajusta um baseline (``auto``)."""
    # C1/E-003: para artefatos de arquivo, exigir metadados de treino.
    if str(caminho).strip().lower() != "auto":
        pmeta = Path(str(caminho) + ".meta.json")
        if not pmeta.exists():
            raise EvaluationError(
                f"Artefato {nome} sem metadados obrigatórios ({pmeta.name}). "
                "Recusado (C1/E-003)."
            )
        import json as _json
        meta = _json.loads(pmeta.read_text(encoding='utf-8'))
        from lstm_virada.artifacts import validar_metadados_treino
        v = validar_metadados_treino(meta, finalidade_esperada="teste-a")
        if not v.get('valido'):
            raise EvaluationError(f"Metadados inválidos para {nome}: {v.get('erros')}")

    import numpy as np

    import run_generation

    if caminho.lower() == "auto":
        if nome.startswith("M"):
            raise EvaluationError(
                f"{nome} exige um artefato treinado (--modelo {nome}=<caminho>)."
            )
        df, _hash = run_generation.carregar_dados(
            str(Path("data/raw/megasena-download-resultados.csv")),
            str(Path("data/raw/mega_da_virada.csv")),
        )
        modelo, _concurso = run_generation._ajustar_baseline(nome, df)
        return modelo

    return run_generation._carregar_modelo_treinado(nome, caminho, window_size)


def _versao_pacote() -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("lstm-virada")
        except PackageNotFoundError:
            return None
    except Exception:  # pragma: no cover - ambiente atípico
        return None


def _commit() -> str | None:
    try:
        saida = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:  # pragma: no cover - git ausente
        return None
    if saida.returncode != 0:
        return None
    return saida.stdout.strip() or None


def _carregar_dataset(caminho: Path):
    import pandas as pd

    if not caminho.exists():
        raise EvaluationError(f"Dataset processado não encontrado: {caminho}")
    return pd.read_csv(caminho)


def _executar_preparar(args: argparse.Namespace) -> int:
    dataset = Path(args.dataset)
    df = _carregar_dataset(dataset)
    plano = montar_plano_teste_a(
        df,
        window_size=args.window_size,
        dataset_hash=hash_arquivo(dataset),
        exigir_referencia=not args.sem_referencia,
    )
    caminho = salvar_plano(plano, args.saida)

    print(f"Plano salvo: {caminho}")
    print(f"  Teste:     {plano.inicio_teste}-{plano.fim_teste} (n={plano.n_teste})")
    print(f"  Validação: {plano.inicio_val}-{plano.fim_val} (n={plano.n_val})")
    print(f"  Treino:    n={plano.n_treino}")
    print(f"  Janela:    W={plano.window_size}")
    print(f"  Dataset:   {plano.dataset_hash[:16]}...")
    return 0


def _executar_executar(args: argparse.Namespace) -> int:
    from lstm_virada.models import resolver_modelo

    if not args.modelo:
        raise EvaluationError("Informe ao menos um --modelo NOME=CAMINHO.")

    # Valida as especificações antes de carregar plano/dados (falha rápida).
    especificacoes: list[tuple[str, str]] = []
    vistos: set[str] = set()
    for especificacao in args.modelo:
        nome, caminho = parse_especificacao(especificacao)
        if nome in vistos:
            raise EvaluationError(f"Modelo repetido: {nome}.")
        if nome in MODELOS_PONTUAIS:
            raise EvaluationError(
                f"{nome} é pontual e não entra nesta execução de log-score "
                "(spec §15.3)."
            )
        efetivo = resolver_modelo(nome) if nome.startswith("M") else nome
        if efetivo in _MODELOS_NEURAIS and caminho.lower() == "auto":
            raise EvaluationError(f"{nome} exige artefato treinado, não 'auto'.")
        vistos.add(nome)
        especificacoes.append((nome, caminho))

    plano = carregar_plano(args.plano)
    df = _carregar_dataset(Path(args.dataset))

    modelos: dict[str, object] = {}
    hashes: dict[str, str | None] = {}
    for nome, caminho in especificacoes:
        modelos[nome] = _carregar_modelo(nome, caminho, plano.window_size)
        hashes[nome] = None if caminho.lower() == "auto" else hash_arquivo(caminho)
        print(
            f"Modelo {nome} pronto "
            f"({'baseline' if caminho.lower() == 'auto' else 'artefato'})."
        )

    resultado = executar_teste_a(df, plano, modelos, hashes=hashes)
    caminho_saida = salvar_resultado(resultado, args.saida)
    print(f"Resultado salvo: {caminho_saida}")
    print(f"  n={plano.n_teste} concursos de teste; modelos: {sorted(resultado.modelos)}")
    return 0


def _executar_avaliar(args: argparse.Namespace) -> int:
    if not args.comparar:
        raise EvaluationError("Informe ao menos um --comparar MODELO:BASELINE.")

    resultado = carregar_resultado(args.resultado)
    pares = [parse_comparacao(c) for c in args.comparar]
    relatorio = resumir_teste_a(
        resultado,
        pares,
        commit=_commit(),
        versao_pacote=_versao_pacote(),
    )
    caminho = salvar_relatorio(relatorio, args.saida)

    print(f"Relatório salvo: {caminho}")
    print()
    print(f"{'modelo':<10}{'baseline':<10}{'delta':>10}{'LR geom':>10}{'favor.':>9}{'min?':>7}")
    for comparacao in relatorio.comparacoes:
        print(
            f"{comparacao['modelo']:<10}"
            f"{comparacao['baseline']:<10}"
            f"{comparacao['delta_medio']:>10.4f}"
            f"{comparacao['razao_verossimilhanca_geometrica']:>10.4f}"
            f"{comparacao['fracao_concursos_favoraveis']:>9.3f}"
            f"{('sim' if comparacao['atinge_efeito_minimo'] else 'não'):>7}"
        )
    print()
    print(
        "Inferência (p-valor, IC, Holm) e veredito: PENDENTES da Fase 2; "
        "este relatório é apenas descritivo."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    if args.etapa == "preparar":
        return _executar_preparar(args)
    if args.etapa == "executar":
        return _executar_executar(args)
    return _executar_avaliar(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except EvaluationError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
