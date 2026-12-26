"""Montagem da janela de infer?ncia para gera??o (complemento E-006).

Usa APENAS para montar a janela de entrada na gera??o.
Treino, walk-forward e sanidades continuam no dataset congelado (1-3074).
"""
from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from lstm_virada.data import DEZENA_COLS, carregar_dataset_processado
from lstm_virada.encoding import FEATURES_PER_DRAW, ALLOWED_WINDOW_SIZES, draw_to_multihot

INFERENCIA_CSV_DEFAULT = Path("data/inferencia/sorteios_3075_3099.csv")
JANELA_INICIO = 3080
JANELA_FIM = 3099
ALVO_CONCURSO = 3100
ALVO_IS_VIRADA = 1


class InferenciaJanelaError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1_048_576), b""):
            h.update(chunk)
    return h.hexdigest()


def carregar_janela_inferencia(
    *,
    processed_path: Path = Path("data/processed/dataset_megasena_virada_processed.csv"),
    inferencia_csv: Path = INFERENCIA_CSV_DEFAULT,
    window_size: int = 20,
) -> dict:
    """Junta ?ltimos 20 concursos (3080-3099) e valida. Sem fallback silencioso."""
    if not inferencia_csv.exists():
        raise InferenciaJanelaError(f"Arquivo de infer?ncia n?o encontrado: {inferencia_csv}")
    df_proc, hash_dataset = carregar_dataset_processado(processed_path)

    # Validar dataset congelado esperado
    max_proc = int(df_proc["concurso"].max())
    if max_proc != 3074:
        raise InferenciaJanelaError(
            f"Dataset congelado esperado termina em 3074, mas termina em {max_proc}. N?o alterar data/processed."
        )

    inf = pd.read_csv(inferencia_csv, dtype={"Concurso": int})
    required = {"Ano", "Concurso", "Data", "N1", "N2", "N3", "N4", "N5", "N6"}
    missing = required - set(inf.columns)
    if missing:
        raise InferenciaJanelaError(f"CSV de infer?ncia sem colunas: {sorted(missing)}")

    inf = inf.sort_values("Concurso").reset_index(drop=True)
    concursos = inf["Concurso"].astype(int).tolist()

    # sequ?ncia sem falha a partir de 3074
    expected = list(range(3075, 3100))
    if concursos != expected:
        raise InferenciaJanelaError(
            f"Sequ?ncia inv?lida: esperado {expected[0]}..{expected[-1]} sem falhas; recebido {concursos[:3]}...{concursos[-3:]}"
        )

    # nenhum concurso repetido
    if len(set(concursos)) != len(concursos):
        raise InferenciaJanelaError("Concurso repetido no CSV de infer?ncia.")

    # datas crescentes e v?lidas
    datas = []
    for d in inf["Data"].astype(str).tolist():
        try:
            datas.append(datetime.strptime(d.strip(), "%d/%m/%Y"))
        except Exception as exc:
            raise InferenciaJanelaError(f"Data inv?lida no CSV de infer?ncia: {d!r}") from exc
    if any(datas[i] >= datas[i + 1] for i in range(len(datas) - 1)):
        raise InferenciaJanelaError("Datas n?o est?o estritamente crescentes no CSV de infer?ncia.")

    # dezenas v?lidas
    dezenas_cols = ["N1", "N2", "N3", "N4", "N5", "N6"]
    dezenas = inf[dezenas_cols].astype(int)
    for i, row in dezenas.iterrows():
        nums = [int(x) for x in row.tolist()]
        if len(set(nums)) != 6:
            raise InferenciaJanelaError(f"Concurso {concursos[i]} tem dezenas repetidas.")
        if any(n < 1 or n > 60 for n in nums):
            raise InferenciaJanelaError(f"Concurso {concursos[i]} tem dezena fora de 1..60.")
        if nums != sorted(nums):
            # normaliza ordem, mas n?o falha; o dado de entrada pode vir ordenado
            pass

    # montar dataframe combinado apenas em mem?ria (n?o grava em data/processed)
    proc_tail = df_proc[df_proc["concurso"] <= 3074].copy()
    if int(proc_tail["concurso"].max()) != 3074:
        raise InferenciaJanelaError("Dataset congelado n?o cont?m o concurso 3074.")

    inf_df = pd.DataFrame({
        "concurso": inf["Concurso"].astype(int),
        "d1": dezenas["N1"].astype(int),
        "d2": dezenas["N2"].astype(int),
        "d3": dezenas["N3"].astype(int),
        "d4": dezenas["N4"].astype(int),
        "d5": dezenas["N5"].astype(int),
        "d6": dezenas["N6"].astype(int),
        "is_virada": 0,
        "virada_ano": 0,
    })

    combined = pd.concat([proc_tail[["concurso","d1","d2","d3","d4","d5","d6","is_virada","virada_ano"]], inf_df], ignore_index=True)
    combined = combined.sort_values("concurso").reset_index(drop=True)

    # valida continuidade total 1..3099 sem buracos (pelo menos na jun??o cr?tica)
    # checa especificamente a jun??o 3074->3075
    concursos_all = combined["concurso"].astype(int).tolist()
    if 3074 not in concursos_all or 3075 not in concursos_all:
        raise InferenciaJanelaError("Jun??o 3074->3075 inv?lida.")
    # sem repetidos
    if len(set(concursos_all)) != len(concursos_all):
        raise InferenciaJanelaError("Concurso repetido na jun??o de infer?ncia.")
    # garantir ordem estrita
    if concursos_all != sorted(concursos_all):
        raise InferenciaJanelaError("Concursos fora de ordem na jun??o de infer?ncia.")
    # valida que n?o h? buraco no trecho final 3074..3099
    tail_needed = list(range(3074, 3100))
    got_tail = [c for c in concursos_all if 3074 <= c <= 3099]
    if got_tail != tail_needed:
        raise InferenciaJanelaError(f"Buraco na sequ?ncia 3074..3099: {got_tail[:5]}...{got_tail[-5:]}")

    window = combined.tail(window_size).copy()
    window_concursos = window["concurso"].astype(int).tolist()
    if window_concursos != list(range(JANELA_INICIO, JANELA_FIM + 1)):
        raise InferenciaJanelaError(
            f"Janela inv?lida: esperado {JANELA_INICIO}-{JANELA_FIM}, obtido {window_concursos[0]}-{window_concursos[-1]}"
        )

    if window_size not in ALLOWED_WINDOW_SIZES:
        raise InferenciaJanelaError(f"window_size deve ser um de {ALLOWED_WINDOW_SIZES}, recebido: {window_size}.")

    dezenas = window[list(DEZENA_COLS)].to_numpy(dtype=np.int32)
    features = np.zeros((window_size, FEATURES_PER_DRAW), dtype=np.float32)
    for r in range(window_size):
        for dez in dezenas[r]:
            features[r, int(dez) - 1] = 1.0
        # ?ndice 60 (is_virada por passo) permanece 0.0 (contrato P0-06)

    x_seq = np.expand_dims(features, axis=0)
    x_static = np.array([[float(ALVO_IS_VIRADA)]], dtype=np.float32)

    inferencia_hash = sha256_file(inferencia_csv)
    return {
        "x_seq": x_seq,
        "x_static": x_static,
        "expected_target_concurso": ALVO_CONCURSO,
        "target_is_virada": ALVO_IS_VIRADA,
        "janela_inicio": JANELA_INICIO,
        "janela_fim": JANELA_FIM,
        "janela_label": f"{JANELA_INICIO}-{JANELA_FIM}",
        "inferencia_csv": str(inferencia_csv),
        "hash_inferencia_csv": inferencia_hash,
        "hash_dataset_congelado": hash_dataset,
        "dataset_max_concurso": max_proc,
    }
