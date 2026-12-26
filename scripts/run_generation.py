"""Script de execução de geração de jogos.

Uso:
    python scripts/run_generation.py --modelo M1 --artefato-modelo artifacts/...json
    python scripts/run_generation.py --modelo B2a --K 10 --seed 42
    python scripts/run_generation.py --modelo M5-SET --artefato-modelo modelo.keras \\
        --window-size 20 --temperatura 1.0

Modelos neurais (M3, M4, M5-SET, M5-CCE) exigem um artefato treinado; este
script não cria pesos não treinados. Baselines (B0-B3) são ajustados a partir
do histórico processado.

Este script deve ser executado dentro do ambiente de treino (.venv-treino).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from lstm_virada.baselines import (
    B1MaisFrequentes,
    B2aProdutoPosicional,
    B2bPLFrequenciaEmpirica,
    B3ConcursoAnterior,
)
from lstm_virada.data import DEZENA_COLS, carregar_dataset_processado
from lstm_virada.encoding import extract_latest_inference_window
from lstm_virada.generation import (
    MODELOS_GERACAO,
    GenerationError,
    generate_from_model,
    save_generation,
)
from lstm_virada.models import (
    VARIANTE_CCE,
    VARIANTE_SET,
    FisherModel,
    LSTMSeisCabecas,
    PlackettLuce,
    SeqPLModel,
    resolver_modelo,
)

DEFAULT_K: int = 10
DEFAULT_MAX_SHARED: int = 4
DEFAULT_SEED: int = 42
DEFAULT_WINDOW_SIZE: int = 20
WINDOW_SIZES: tuple[int, ...] = (10, 20, 40)

_MODELOS_NEURAIS: tuple[str, ...] = ("M3", "M3-V", "M4", "M5-SET", "M5-CCE")
_MODELOS_TREINADOS: tuple[str, ...] = ("M1", "M1-V", "M2", "M3", "M3-V", "M4", "M5-SET", "M5-CCE")


def construir_parser() -> argparse.ArgumentParser:
    """Constrói o parser do CLI (exposto para testes)."""
    parser = argparse.ArgumentParser(
        description="Geração de jogos da Mega da Virada"
    )
    parser.add_argument(
        "--modelo",
        choices=list(MODELOS_GERACAO),
        default="M0",
        help="Modelo a usar para geração (padrão: M0 - uniforme)",
    )
    parser.add_argument(
        "--K",
        type=int,
        default=DEFAULT_K,
        help="Número de jogos a gerar (padrão: 10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Semente aleatória (padrão: 42)",
    )
    parser.add_argument(
        "--diversidade",
        type=int,
        default=DEFAULT_MAX_SHARED,
        help="Máximo de dezenas compartilhadas entre jogos (padrão: 4)",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        choices=list(WINDOW_SIZES),
        default=DEFAULT_WINDOW_SIZE,
        help="Tamanho da janela de inferência para modelos neurais (padrão: 20)",
    )
    parser.add_argument(
        "--raw-megasena",
        type=str,
        default="data/raw/megasena-download-resultados.csv",
        help="Caminho para CSV da Mega-Sena",
    )
    parser.add_argument(
        "--raw-virada",
        type=str,
        default="data/raw/mega_da_virada.csv",
        help="Caminho para CSV da Mega da Virada",
    )
    parser.add_argument(
        "--dataset-hash",
        type=str,
        default=None,
        help="Hash do dataset (opcional, para rastreabilidade)",
    )
    parser.add_argument(
        "--config-hash",
        type=str,
        default=None,
        help="Hash da configuração (opcional, para rastreabilidade)",
    )
    parser.add_argument(
        "--commit",
        type=str,
        default=None,
        help="Hash do commit Git (opcional, para rastreabilidade)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/generations",
        help="Diretório de saída para artefatos de geração",
    )
    parser.add_argument(
        "--temperatura",
        type=float,
        default=1.0,
        help="Temperatura de amostragem (padrão: 1.0)",
    )
    parser.add_argument(
        "--artefato-modelo",
        type=str,
        default=None,
        help=(
            "Caminho do artefato treinado. Obrigatório para M1-M5 "
            "(.json para M1/M2, .keras para M3/M4/M5)."
        ),
    )
    return parser


def carregar_dados(raw_megasena_path: str, raw_virada_path: str):
    """Carrega o dataset processado congelado (sem regenerar)."""
    processed_path = Path("data/processed/dataset_megasena_virada_processed.csv")
    df, hash_dataset = carregar_dataset_processado(processed_path)
    return df, hash_dataset


def _construir_janela(df, window_size: int):
    return extract_latest_inference_window(
        df, window_size=window_size, alvo_virada=1
    )


def _carregar_modelo_treinado(
    modelo: str, artefato: str, window_size: int
):
    """Carrega o modelo efetivo a partir de um artefato treinado."""
    caminho = Path(artefato)
    if not caminho.exists():
        raise GenerationError(
            f"Artefato do modelo não encontrado: {caminho}"
        )

    efetivo = resolver_modelo(modelo)

    if efetivo in ("M1", "M1-V"):
        return PlackettLuce.load(str(caminho))
    if efetivo == "M2":
        return FisherModel.load(str(caminho))

    if efetivo == "M4":
        modelo_obj = SeqPLModel(window_size=window_size)
        modelo_obj._obter_ou_construir_rede()
        try:
            modelo_obj._modelo.load_weights(str(caminho))
        except Exception as exc:
            raise GenerationError(f"Falha ao carregar checkpoint M4: {exc}") from exc
        modelo_obj._esta_ajustado = True
        return modelo_obj

    if efetivo in ("M5-SET", "M5-CCE"):
        variante = VARIANTE_SET if efetivo == "M5-SET" else VARIANTE_CCE
        meta_path = caminho.with_suffix(caminho.suffix + ".meta.json")
        if meta_path.exists():
            try:
                import json as _json
                meta = _json.loads(meta_path.read_text(encoding="utf-8"))
                window_size = int(meta.get("window_size", window_size))
                # variante meta (se houver) não sobrescreve o nome efetivo
            except Exception:
                pass
        return LSTMSeisCabecas.load(
            str(caminho), variante=variante, window_size=window_size
        )

    raise GenerationError(
        f"Modelo {modelo} não exige artefato treinado."
    )


def _ajustar_baseline(modelo: str, df):
    """Ajusta o baseline a partir do histórico processado."""
    dezenas = df[list(DEZENA_COLS)].to_numpy(dtype=np.int32)
    concursos = df["concurso"].to_numpy(dtype=np.int64)

    if modelo == "B0":
        return None, None
    if modelo == "B1":
        b1 = B1MaisFrequentes()
        b1.ajustar(dezenas)
        return b1, None
    if modelo == "B2a":
        b2a = B2aProdutoPosicional()
        b2a.ajustar(dezenas)
        return b2a, None
    if modelo == "B2b":
        b2b = B2bPLFrequenciaEmpirica()
        b2b.ajustar(dezenas)
        return b2b, None
    if modelo == "B3":
        b3 = B3ConcursoAnterior()
        b3.ajustar(concursos, dezenas)
        return b3, int(concursos.max()) + 1

    raise GenerationError(f"Baseline não suportado: {modelo}")


def main() -> int:
    args = construir_parser().parse_args()

    if args.modelo in _MODELOS_TREINADOS and not args.artefato_modelo:
        raise GenerationError(
            f"O modelo {args.modelo} exige --artefato-modelo de um treino "
            "concluído. Geração com pesos não treinados não é permitida."
        )
    if args.modelo not in _MODELOS_TREINADOS and args.artefato_modelo:
        raise GenerationError(
            f"--artefato-modelo não se aplica ao baseline {args.modelo}."
        )

    print("Carregando dados...")
    df, hash_dataset = carregar_dados(args.raw_megasena, args.raw_virada)
    print(f"Dataset carregado: {len(df)} concursos, hash: {hash_dataset[:16]}...")

    if df.empty:
        raise GenerationError("Dataset processado está vazio.")

    modelo = None
    janela = None
    concurso_alvo = None

    efetivo = (
        resolver_modelo(args.modelo)
        if args.modelo in _MODELOS_TREINADOS
        else args.modelo
    )

    if args.modelo in _MODELOS_TREINADOS:
        print(f"Carregando artefato: {args.artefato_modelo}")
        modelo = _carregar_modelo_treinado(
            args.modelo, args.artefato_modelo, args.window_size
        )
        print(f"Modelo {args.modelo} carregado.")
    else:
        modelo, concurso_alvo = _ajustar_baseline(args.modelo, df)
        print(f"Baseline {args.modelo} ajustado no histórico.")

    if efetivo in _MODELOS_NEURAIS:
        janela = _construir_janela(df, args.window_size)
        print(f"Janela construída: x_seq={janela['x_seq'].shape}")

    print(
        f"\nGerando {args.K} jogos com modelo {args.modelo} "
        f"(seed={args.seed}, diversidade={args.diversidade}, "
        f"T={args.temperatura})..."
    )

    resultado = generate_from_model(
        model=modelo,
        model_name=args.modelo,
        K=args.K,
        max_shared_numbers=args.diversidade,
        seed=args.seed,
        dataset_hash=args.dataset_hash or hash_dataset,
        config_hash=args.config_hash,
        commit=args.commit,
        janela_inferencia=janela,
        temperature=args.temperatura,
        concurso_alvo=concurso_alvo,
    )

    caminho_saida = save_generation(resultado, Path(args.output_dir))
    print(f"\nArquivo salvo: {caminho_saida}")
    print(f"Jogos gerados: {len(resultado.games)}")
    print(f"Saturado: {resultado.metadata.saturated}")
    print(f"Tentativas: {resultado.metadata.attempts}")
    print("\nJogos gerados:")
    for i, jogo in enumerate(resultado.games, 1):
        print(f"  Jogo {i:2d}: {jogo}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GenerationError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
