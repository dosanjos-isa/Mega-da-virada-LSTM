"""Exporta a distribuição posicional P (6x60) da M3-V definitiva para uso estático.

Uso (no ambiente Python do projeto):
  python scripts/export_m3v_distribution.py

Saídas:
  - artifacts/lstm_m3v/final/m3v_distribution_3080_3099.json (fonte)
  - public_app/public/model/m3v_distribution_3080_3099.json (cópia para app)

Não retreina. Usa apenas checkpoint definitivo + janela 3080-3099 (E-006).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lstm_virada.inferencia import carregar_janela_inferencia  # noqa: E402
from lstm_virada.models.lstm_seis_cabecas import LSTMSeisCabecas, VARIANTE_SET  # noqa: E402

DEFAULT_CKPT = ROOT / "artifacts/lstm_m3v/final/M3-V_seed0.weights.h5"
DEFAULT_OUT = ROOT / "artifacts/lstm_m3v/final/m3v_distribution_3080_3099.json"
DEFAULT_PUBLIC = ROOT / "public_app/public/model/m3v_distribution_3080_3099.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_payload_hash(payload: dict) -> str:
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--public-out", type=Path, default=DEFAULT_PUBLIC)
    ap.add_argument("--window-size", type=int, default=20)
    args = ap.parse_args()

    ckpt = args.checkpoint
    meta_path = Path(str(ckpt) + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_sha = meta.get("sha256")
    actual_sha = sha256_file(ckpt)
    if expected_sha and actual_sha != expected_sha:
        raise SystemExit(f"SHA-256 do checkpoint divergente: esperado {expected_sha}, obtido {actual_sha}")

    model = LSTMSeisCabecas.load(ckpt, variante=VARIANTE_SET, window_size=meta["window_size"])
    info = carregar_janela_inferencia(
        processed_path=ROOT / "data/processed/dataset_megasena_virada_processed.csv",
        inferencia_csv=ROOT / "data/inferencia/sorteios_3075_3099.csv",
        window_size=args.window_size,
    )
    P = np.asarray(model._obter_P_para_janela(info["x_seq"], info["x_static"]), dtype=np.float64)
    if P.shape != (6, 60):
        raise SystemExit(f"Shape inesperado: {P.shape}")
    if not np.isfinite(P).all() or (P < 0).any():
        raise SystemExit("P contém valores inválidos")

    payload = {
        "schema_version": "1.0",
        "model": "M3-V",
        "model_effective": "M5-SET",
        "checkpoint_sha256": actual_sha,
        "dataset_hash": meta["hash_dataset"],
        "window_start": info["janela_inicio"],
        "window_end": info["janela_fim"],
        "target_concurso": info["expected_target_concurso"],
        "target_is_virada": info["target_is_virada"],
        "inference_csv_sha256": info["hash_inferencia_csv"],
        "window_size": args.window_size,
        "temperature_default": 1.0,
        "positions": 6,
        "classes": 60,
        "P": [[float(x) for x in row] for row in P],
    }
    payload["payload_sha256_canonical"] = canonical_payload_hash(payload)
    # hash do arquivo gravado (pretty JSON) é diferente do canônico; registramos ambos.
    pretty = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    payload["file_sha256"] = hashlib.sha256(pretty.encode("utf-8")).hexdigest()
    pretty = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(pretty, encoding="utf-8")
    args.public_out.parent.mkdir(parents=True, exist_ok=True)
    args.public_out.write_text(pretty, encoding="utf-8")

    print("checkpoint_sha256:", actual_sha)
    print("payload_sha256_canonical:", payload["payload_sha256_canonical"])
    print("file_sha256:", payload["file_sha256"])
    print("saved:", args.out)
    print("saved:", args.public_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
