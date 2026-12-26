"""CLI din?mica para gera??o probabil?stica de jogos da Mega-Sena/Virada.

Exemplos:
  python generate.py --model m3-v --games 10
  python generate.py --model m1-v --games 20
  python generate.py --model uniform --games 10
  python generate.py --model m3-v --games 10 --seed 42

N?o executa treinamento. Carrega checkpoints salvos (modelos treinados) ou
usa baseline uniforme.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import subprocess
import sys
from pathlib import Path

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from lstm_virada.data import carregar_dataset_processado
from lstm_virada.encoding import extract_latest_inference_window
from lstm_virada.generation import GenerationError, export_generation, generate_from_model
from lstm_virada.models import PlackettLuce, resolver_modelo

def _lazy_import_neural():
    from lstm_virada.models import LSTMSeisCabecas, VARIANTE_CCE, VARIANTE_SET, SeqPLModel
    return LSTMSeisCabecas, VARIANTE_CCE, VARIANTE_SET, SeqPLModel

def _lazy_import_fisher():
    from lstm_virada.models import FisherModel
    return FisherModel

MODEL_ALIASES = {
    "uniform": "M0",
    "uniforme": "M0",
    "m0": "M0",
    "b0": "B0",
    "m1": "M1",
    "m1-v": "M1-V",
    "m1v": "M1-V",
    "m2": "M2",
    "m3": "M3",
    "m3-v": "M3-V",
    "m3v": "M3-V",
    "m4": "M4",
    "m5-set": "M5-SET",
    "m5-cce": "M5-CCE",
}
TRAINED_MODELS = {"M1", "M1-V", "M2", "M3", "M3-V", "M4", "M5-SET", "M5-CCE"}
NEURAL_MODELS = {"M3", "M3-V", "M4", "M5-SET", "M5-CCE"}

# Checkpoints padr?o (somente modelos com artefato definitivo existente).
DEFAULT_CHECKPOINTS = {
    "M3-V": Path("artifacts/lstm_m3v/final/M3-V_seed0.weights.h5"),
    "M1-V": Path("artifacts/prospectivo_2026/final/M1-V_seed0_20261226_013911.json"),
}
DEFAULT_MODEL_METADATA = {
    "M3-V": {
        "nome": "M3-V (LSTM ponderada por Virada, variante M5-SET)",
        "checkpoint": "artifacts/lstm_m3v/final/M3-V_seed0.weights.h5",
        "sha256": "4cec2177e6fd0150f46e9f15834eb44fd192de5b52d35942b0994f4e84b8460d",
        "janela": "3080-3099",
        "window_size": 20,
        "alpha": 0.05,
        "epocas": 1,
        "seed_treino": 0,
        "hash_dataset": "d040c0d07b3122e34b2f5d21f44ee1123aa3561229875df6e9c67216d971b46d",
    },
    "M1-V": {
        "nome": "M1-V (Plackett-Luce ponderado por Virada)",
        "checkpoint": "artifacts/prospectivo_2026/final/M1-V_seed0_20261226_013911.json",
        "janela": None,
        "alpha": 0.05,
        "seed_treino": 0,
        "hash_dataset": "d040c0d07b3122e34b2f5d21f44ee1123aa3561229875df6e9c67216d971b46d",
    }
}


def _normalize_model(name: str) -> str:
    key = name.strip().lower()
    if key not in MODEL_ALIASES:
        raise GenerationError(
            f"Modelo inv?lido: {name!r}. Op??es: {sorted(set(MODEL_ALIASES.keys()))}"
        )
    return MODEL_ALIASES[key]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1_048_576), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if r.returncode == 0:
            v = r.stdout.strip()
            return v or None
    except Exception:
        return None
    return None


def _find_latest_checkpoint(model_name: str, models_dir: Path) -> Path | None:
    if not models_dir.exists():
        return None
    # procura por meta.json com modelo correspondente e finalidade final/teste-a
    metas = sorted(models_dir.glob("*.meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for meta_path in metas:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("modelo") != model_name:
            continue
        # prefere finalidade final
        art = Path(str(meta_path)[:-10])  # remove .meta.json
        if art.exists():
            return art
    # fallback por nome
    patterns = [f"{model_name}_seed*_*.json", f"{model_name}_seed*_*.keras", f"{model_name}_*.keras", f"{model_name}_*.json"]
    candidates: list[Path] = []
    for pat in patterns:
        candidates.extend(models_dir.glob(pat))
    candidates = [c for c in candidates if not c.name.endswith('.meta.json')]
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]


def _load_trained_model(model_name: str, checkpoint: Path, window_size: int):
    efetivo = resolver_modelo(model_name)
    if not checkpoint.exists():
        raise GenerationError(f"Checkpoint não encontrado: {checkpoint}")
    if efetivo in ("M1", "M1-V"):
        return PlackettLuce.load(str(checkpoint))
    if efetivo == "M2":
        FisherModel = _lazy_import_fisher()
        return FisherModel.load(str(checkpoint))
    if efetivo == "M4":
        LSTMSeisCabecas, VARIANTE_CCE, VARIANTE_SET, SeqPLModel = _lazy_import_neural()
        m = SeqPLModel(window_size=window_size)
        m._obter_ou_construir_rede()
        try:
            m._modelo.load_weights(str(checkpoint))
        except Exception as exc:
            raise GenerationError(f"Falha ao carregar checkpoint M4: {exc}") from exc
        m._esta_ajustado = True
        return m
    if efetivo in ("M5-SET", "M5-CCE"):
        LSTMSeisCabecas, VARIANTE_CCE, VARIANTE_SET, SeqPLModel = _lazy_import_neural()
        variante = VARIANTE_SET if efetivo == "M5-SET" else VARIANTE_CCE
        meta_path = checkpoint.with_suffix(checkpoint.suffix + ".meta.json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                window_size = int(meta.get("window_size", window_size))
            except Exception:
                pass
        return LSTMSeisCabecas.load(str(checkpoint), variante=variante, window_size=window_size)
    raise GenerationError(f"Modelo treinado não suportado para carregamento: {model_name}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gerador probabil?stico Mega-Sena/Virada (din?mico)")
    p.add_argument("--model", required=True, help="Modelo: uniform, m1, m1-v, m3, m3-v (aceita aliases)")
    p.add_argument("--games", type=int, default=10, help="Quantidade de jogos (padr?o: 10)")
    p.add_argument("--seed", type=int, default=None, help="Seed expl?cita (padr?o: aleat?ria)")
    p.add_argument("--checkpoint", type=str, default=None, help="Caminho do checkpoint do modelo treinado")
    p.add_argument("--models-dir", type=str, default="artifacts/modelos", help="Diret?rio para auto-descoberta de checkpoint")
    p.add_argument("--output-dir", type=str, default="artifacts/generations", help="Diret?rio de sa?da")
    p.add_argument("--window-size", type=int, default=20, choices=[10, 20, 40], help="Janela para modelos neurais")
    p.add_argument("--temperatura", type=float, default=1.0, help="Temperatura de amostragem")
    p.add_argument("--max-shared", type=int, default=4, help="M?ximo de dezenas compartilhadas entre jogos")
    p.add_argument("--formats", type=str, default="json,csv", help="Formatos de exporta??o separados por v?rgula")
    p.add_argument("--no-csv", action="store_true", help="N?o exportar CSV")
    return p


def main() -> int:
    args = build_parser().parse_args()
    model_name = _normalize_model(args.model)
    seed = args.seed if args.seed is not None else secrets.randbelow(2**32)
    formats = tuple(f.strip().lower() for f in args.formats.split(",") if f.strip())
    if args.no_csv:
        formats = tuple(f for f in formats if f != "csv")

    # dataset (congelado) - usado para hash/janela
    processed_path = Path("data/processed/dataset_megasena_virada_processed.csv")
    if not processed_path.exists():
        # fallback: relativo ? raiz do repo (onde est? este script)
        processed_path = Path(__file__).resolve().parent / "data" / "processed" / "dataset_megasena_virada_processed.csv"
    df, dataset_hash = carregar_dataset_processado(processed_path)

    checkpoint_path = None
    model = None
    janela = None
    janela_inicio = None
    janela_fim = None
    hash_inferencia_csv = None
    alvo_concurso = None
    if model_name in TRAINED_MODELS:
        repo_root = Path(__file__).resolve().parent
        if args.checkpoint:
            checkpoint_path = Path(args.checkpoint)
        else:
            # Usa checkpoint padr?o definitivo quando existir (ex.: M3-V).
            default_rel = DEFAULT_CHECKPOINTS.get(model_name)
            if default_rel is not None:
                cand = (repo_root / default_rel)
                checkpoint_path = cand if cand.exists() else None
            else:
                checkpoint_path = _find_latest_checkpoint(model_name, Path(args.models_dir))
        if checkpoint_path is None:
            raise GenerationError(
                f"Modelo {model_name} requer checkpoint treinado. Informe --checkpoint. "
                f"Checkpoint padr?o conhecido: {DEFAULT_CHECKPOINTS.get(model_name)}"
            )
        model = _load_trained_model(model_name, checkpoint_path, args.window_size)
        if model_name in NEURAL_MODELS:
            from lstm_virada.inferencia import carregar_janela_inferencia
            repo_root = Path(__file__).resolve().parent
            info = carregar_janela_inferencia(
                processed_path=repo_root / "data/processed/dataset_megasena_virada_processed.csv",
                inferencia_csv=repo_root / "data/inferencia/sorteios_3075_3099.csv",
                window_size=args.window_size,
            )
            janela = {"x_seq": info["x_seq"], "x_static": info["x_static"]}
            janela_inicio = info["janela_inicio"]
            janela_fim = info["janela_fim"]
            hash_inferencia_csv = info["hash_inferencia_csv"]
            alvo_concurso = info["expected_target_concurso"]
    else:
        # uniform (M0/B0)
        model = None

    config = {
        "model": model_name,
        "games": args.games,
        "seed": seed,
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "window_size": args.window_size,
        "temperatura": args.temperatura,
        "max_shared": args.max_shared,
        "janela_inicio": janela_inicio,
        "janela_fim": janela_fim,
        "hash_inferencia_csv": hash_inferencia_csv,
        "alvo_concurso": alvo_concurso,
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    model_hash = _sha256_file(checkpoint_path) if checkpoint_path else None
    commit = _git_commit()

    result = generate_from_model(
        model=model,
        model_name=model_name,
        K=args.games,
        max_shared_numbers=args.max_shared,
        seed=seed,
        dataset_hash=dataset_hash,
        config_hash=config_hash,
        commit=commit,
        model_hash=model_hash,
        janela_inferencia=janela,
        temperature=args.temperatura,
        checkpoint=str(checkpoint_path) if checkpoint_path else None,
        janela_inicio=janela_inicio,
        janela_fim=janela_fim,
        hash_inferencia_csv=hash_inferencia_csv,
        alvo_concurso=alvo_concurso,
    )

    out_paths = export_generation(result, Path(args.output_dir), formats=formats)

    print(f"Modelo: {model_name}")
    print(f"Seed: {seed}")
    print(f"Checkpoint: {checkpoint_path}")
    if janela_inicio and janela_fim:
        print(f"Janela de infer?ncia: {janela_inicio}-{janela_fim} (alvo {alvo_concurso}, Virada=1)")
        print(f"SHA-256 infer?ncia CSV: {hash_inferencia_csv}")
    print(f"Jogos: {len(result.games)} (saturado={result.metadata.saturated}, tentativas={result.metadata.attempts})")
    for fmt, path in out_paths.items():
        print(f"Arquivo {fmt.upper()}: {path}")
    print("Jogos:")
    for i, jogo in enumerate(result.games, 1):
        print(f"  Jogo {i:2d}: {' '.join(f'{int(d):02d}' for d in jogo)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GenerationError as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        raise SystemExit(2)
