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


def _carregar_modelo(nome: str, caminho: str, window_size: int, *, df_baseline=None):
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
        meta = _json.loads(pmeta.read_text(encoding="utf-8"))
        from lstm_virada.artifacts import validar_metadados_treino
        v = validar_metadados_treino(meta, finalidade_esperada="teste-a")
        if not v.get("valido"):
            raise EvaluationError(f"Metadados inválidos para {nome}: {v.get('erros')}")
        import run_generation
        return run_generation._carregar_modelo_treinado(nome, caminho, window_size), meta

    import run_generation

    if nome.startswith("M"):
        raise EvaluationError(
            f"{nome} exige um artefato treinado (--modelo {nome}=<caminho>)."
        )
    if df_baseline is None:
        df_baseline, _hash = run_generation.carregar_dados(
            str(Path("data/raw/megasena-download-resultados.csv")),
            str(Path("data/raw/mega_da_virada.csv")),
        )
    modelo, concurso_corte = run_generation._ajustar_baseline(nome, df_baseline)
    return modelo, {"finalidade": "teste-a-baseline", "ultimo_concurso_treino": int(concurso_corte), "corte": int(concurso_corte)}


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


# Spec §13.1: M1/M2 usam 3 seeds; neurais usam 10.
SEEDS_PRE_REGISTRADAS = {
    "M1": {0, 1, 2},
    "M2": {0, 1, 2},
    "M3": set(range(10)),
    "M4": set(range(10)),
    "M5-SET": set(range(10)),  # alias de M3 (E-001); não treinar/contar duas vezes
    "M5-CCE": set(range(10)),
}


def validar_seeds_pre_registradas(nome: str, seeds_vistas: list[int]) -> None:
    """C2: faltante/repetida/fora da lista pré-registrada = erro."""
    if len(seeds_vistas) != len(set(seeds_vistas)):
        raise EvaluationError(f"{nome}: seed repetida na lista de artefatos (C2/E-003): {seeds_vistas}")
    esperadas = SEEDS_PRE_REGISTRADAS.get(nome)
    if esperadas is None:
        return
    faltantes = sorted(esperadas - set(seeds_vistas))
    extras = sorted(set(seeds_vistas) - esperadas)
    if faltantes:
        raise EvaluationError(f"{nome}: seeds pré-registradas faltantes (C2/E-003): {faltantes}")
    if extras:
        raise EvaluationError(f"{nome}: seeds fora da lista pré-registrada (C2/E-003): {extras}")


def _executar_executar(args: argparse.Namespace) -> int:
    from lstm_virada.models import resolver_modelo
    import numpy as np

    if not args.modelo:
        raise EvaluationError("Informe ao menos um --modelo NOME=CAMINHO.")

    # C2: aceita vários artefatos por modelo (mesmo nome repetido).
    especificacoes: list[tuple[str, str]] = []
    contagem: dict[str, int] = {}
    for especificacao in args.modelo:
        nome, caminho = parse_especificacao(especificacao)
        if nome in MODELOS_PONTUAIS:
            raise EvaluationError(
                f"{nome} é pontual e não entra nesta execução de log-score (spec §15.3)."
            )
        efetivo = resolver_modelo(nome) if nome.startswith("M") else nome
        if efetivo in _MODELOS_NEURAIS and caminho.lower() == "auto":
            raise EvaluationError(f"{nome} exige artefato treinado, não 'auto'.")
        contagem[nome] = contagem.get(nome, 0) + 1
        especificacoes.append((nome, caminho))

    plano = carregar_plano(args.plano)
    df = _carregar_dataset(Path(args.dataset))
    # C1: baseline ajustado só com dados anteriores a 2773 (início do teste).
    df_baseline = df[df["concurso"].astype(int) < int(plano.inicio_teste)].copy()

    modelos_por_nome: dict[str, list[object]] = {}
    hashes_por_nome: dict[str, list[str | None]] = {}
    meta_por_nome: dict[str, list[dict]] = {}
    for nome, caminho in especificacoes:
        modelo, meta = _carregar_modelo(nome, caminho, plano.window_size, df_baseline=df_baseline)
        if str(caminho).lower() != "auto":
            hd = (meta or {}).get("hash_dataset")
            if hd and plano.dataset_hash and hd != plano.dataset_hash:
                raise EvaluationError(
                    f"{nome}: hash_dataset do artefato ({hd[:16]}...) difere do plano ({plano.dataset_hash[:16]}...)."
                )
        modelos_por_nome.setdefault(nome, []).append(modelo)
        hashes_por_nome.setdefault(nome, []).append(None if caminho.lower() == "auto" else hash_arquivo(caminho))
        meta_por_nome.setdefault(nome, []).append(meta if isinstance(meta, dict) else {})
        print(f"Modelo {nome} pronto ({'baseline' if caminho.lower() == 'auto' else 'artefato'}).")

    # C2: validação de seeds (faltante/repetida/fora da lista pré-registrada = erro)
    for nome, metas in meta_por_nome.items():
        caminhos_nome = [c for n, c in especificacoes if n == nome]
        if all(str(c).lower() == "auto" for c in caminhos_nome):
            continue
        seeds_vistas: list[int] = []
        for m in metas:
            if "seed" not in m:
                raise EvaluationError(f"{nome}: metadado 'seed' ausente (C2/E-003).")
            seeds_vistas.append(int(m["seed"]))
        validar_seeds_pre_registradas(nome, seeds_vistas)

    # C2: média por concurso entre artefatos/seeds do mesmo modelo (300 pares).
    from lstm_virada.evaluation import AvaliacaoModelo, ResultadoTesteA, _janelas_do_teste, log_p_conjuntos, acertos_do_modelo_pontual

    concursos = list(plano.concursos_teste)
    df_ordenado = df.sort_values("concurso").reset_index(drop=True)
    linhas = df_ordenado.set_index("concurso").loc[concursos]
    dezenas_teste = linhas[[f"d{i}" for i in range(1, 7)]].to_numpy(dtype=np.int32)
    janela = None
    avaliacoes: dict[str, AvaliacaoModelo] = {}
    for nome, modelos in modelos_por_nome.items():
        if nome in MODELOS_FORA_DA_COMPARACAO_PRINCIPAL:
            raise EvaluationError(f"{nome} é pseudo-likelihood e não entra na comparação principal (spec §15.3).")
        if nome in MODELOS_PONTUAIS:
            if len(modelos) != 1:
                raise EvaluationError(f"{nome}: modelo pontual não suporta múltiplos artefatos.")
            acertos = acertos_do_modelo_pontual(modelos[0], nome, dezenas_teste, concursos)
            avaliacoes[nome] = AvaliacaoModelo(nome=nome, tipo="pontual", artefato_hash=hashes_por_nome[nome][0], acertos=tuple(int(v) for v in acertos))
            continue
        efetivo = resolver_modelo(nome) if nome.startswith("M") else nome
        if efetivo in _MODELOS_NEURAIS and janela is None:
            janela = _janelas_do_teste(df_ordenado, concursos, plano.window_size)
        matrizes = []
        for modelo in modelos:
            log_p = np.asarray(log_p_conjuntos(modelo, nome, dezenas_teste, janela), dtype=np.float64)
            matrizes.append(log_p)
        media = np.mean(np.stack(matrizes, axis=0), axis=0)
        avaliacoes[nome] = AvaliacaoModelo(
            nome=nome,
            tipo="probabilistico",
            artefato_hash=None if len(modelos) > 1 else hashes_por_nome[nome][0],
            log_p=tuple(float(v) for v in media),
        )

    resultado = ResultadoTesteA(plano=plano, modelos=avaliacoes)
    caminho_saida = salvar_resultado(resultado, args.saida)
    # C1: registrar corte de baselines / metadados de execução
    meta_exec = {
        "corte_baseline_ate_concurso": int(plano.inicio_teste - 1),
        "dataset_hash": plano.dataset_hash,
        "modelos": {nome: metas for nome, metas in meta_por_nome.items()},
    }
    Path(str(caminho_saida) + ".meta.json").write_text(
        json.dumps(meta_exec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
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
