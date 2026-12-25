from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lstm_virada.sanity_c6 import (
    _permuta_alvos,
    _split,
    _logp_b0,
    _score_m1_eval,
    _venceu,
    _run_one_m1,
    _load_done,
    SanityC6Error,
    BLOCO_EVAL_FIM,
)
from lstm_virada.data import carregar_dataset_processado
from lstm_virada.models import PlackettLuce


def _df_real() -> pd.DataFrame:
    df, _ = carregar_dataset_processado(Path("data/processed/dataset_megasena_virada_processed.csv"))
    return df.sort_values("concurso").reset_index(drop=True)


def test_permuta_seeds_diferentes_mudam_eval_mas_preservam_multiset() -> None:
    df = _df_real()
    conc, dezenas, _, tr_mask, val_mask, eval_mask = _split(df)
    block_mask = conc <= BLOCO_EVAL_FIM
    block_idx = np.where(block_mask)[0]

    d1000 = _permuta_alvos(dezenas.copy(), block_mask, 1000)
    d1001 = _permuta_alvos(dezenas.copy(), block_mask, 1001)
    d1002 = _permuta_alvos(dezenas.copy(), block_mask, 1002)

    # blocos de avaliação diferentes
    assert not np.array_equal(d1000[eval_mask], d1001[eval_mask])
    assert not np.array_equal(d1000[eval_mask], d1002[eval_mask])
    # conjunto total de sorteios 1-2470 preservado
    for dperm in (d1000, d1001, d1002):
        assert np.array_equal(np.sort(dezenas[block_idx], axis=0), np.sort(dperm[block_idx], axis=0))


def test_vazamento_plantado_m1_vence() -> None:
    # Treino e validação = bloco de avaliação => deve vencer B0 no mesmo bloco.
    df = _df_real()
    conc, dezenas, _, tr_mask, val_mask, eval_mask = _split(df)
    eval_dezenas = dezenas[eval_mask]
    dados = [tuple(int(d) for d in row) for row in eval_dezenas]
    # usa mesmo bloco como treino e validação explícita (cauda = metade)
    n_val = max(1, len(dados) // 5)
    model = PlackettLuce()
    model.treinar_mle(
        dados=dados,
        epocas=100,
        taxa_aprendizado=1e-2,
        paciencia=10,
        fracao_validacao=n_val / len(dados),
        seed=0,
        verbose=0,
    )
    lp_model = _score_m1_eval(model, eval_dezenas)
    lp_b0 = _logp_b0(eval_dezenas)
    delta = lp_model - lp_b0
    w = _venceu(delta)
    assert w["vence"] is True
    assert w["delta_medio"] > 0
    assert w["p_valor"] < 0.05


@pytest.mark.slow
def test_vazamento_plantado_m3_vence() -> None:
    # Alvo inserido na última posição da janela => vazamento plantado. Deve vencer B0.
    from lstm_virada.sanity_c6 import _build_windows_from_arrays, _score_neural_eval, BLOCO_EVAL_INICIO, BLOCO_EVAL_FIM, BLOCO_TREINO_FIM, BLOCO_VAL_INICIO, BLOCO_VAL_FIM
    from lstm_virada.models import LSTMSeisCabecas, VARIANTE_SET, NUM_CLASSES, NUM_DEZENAS_JOGO

    df = _df_real()
    conc, dezenas, is_virada, tr_mask, val_mask, eval_mask = _split(df)
    X_all, y_idx, y_v, tgt_idx = _build_windows_from_arrays(dezenas, is_virada, window_size=20)
    tr_set = set(int(i) for i in np.where(tr_mask)[0])
    val_set = set(int(i) for i in np.where(val_mask)[0])

    tr_sel = np.array([i for i, t in enumerate(tgt_idx) if int(t) in tr_set], dtype=np.int32)
    val_sel = np.array([i for i, t in enumerate(tgt_idx) if int(t) in val_set], dtype=np.int32)
    X_tr, v_tr = X_all[tr_sel].copy(), y_v[tr_sel]
    X_val, v_val = X_all[val_sel].copy(), y_v[val_sel]

    # Plant leak: put target into last position of window (multihot)
    def plantar(X, sel):
        X2 = X.copy()
        for j, idx in enumerate(sel):
            alvo = dezenas[int(tgt_idx[idx])].astype(int) - 1
            X2[j, -1, :] = 0.0
            for a in alvo:
                X2[j, -1, int(a)] = 1.0
        return X2

    X_tr = plantar(X_tr, tr_sel)
    X_val = plantar(X_val, val_sel)

    model = LSTMSeisCabecas(variante=VARIANTE_SET, num_classes=NUM_CLASSES, num_dezenas_jogo=NUM_DEZENAS_JOGO, window_size=20)
    np.random.seed(0)
    dados_tr_list = [tuple(int(x) for x in dezenas[int(tgt_idx[i])]) for i in tr_sel]
    model.treinar(
        dados=dados_tr_list,
        janelas=X_tr,
        alvos_virada=v_tr,
        epocas=10,
        taxa_aprendizado=1e-3,
        paciencia=10,
        validacao_split=0.0,
        x_val=X_val,
        y_val=y_idx[val_sel],
        verbose=0,
    )

    # Avaliar com leak também (sinal de que modelo aprendeu a usar a janela)
    X_eval_all = X_all.copy()
    eval_sel = np.array([i for i, t in enumerate(tgt_idx) if int(t) in set(np.where(eval_mask)[0])], dtype=np.int32)
    for j, idx in enumerate(eval_sel):
        alvo = dezenas[int(tgt_idx[idx])].astype(int) - 1
        X_eval_all[idx, -1, :] = 0.0
        for a in alvo:
            X_eval_all[idx, -1, int(a)] = 1.0
    lp_model = _score_neural_eval(model, X_eval_all, tgt_idx, dezenas, eval_mask)
    eval_indices = [int(i) for i in np.where(eval_mask)[0] if int(i) >= 20]
    lp_b0 = _logp_b0(dezenas[np.array(eval_indices, dtype=np.int32)])
    n = min(len(lp_model), len(lp_b0))
    delta = lp_model[:n] - lp_b0[:n]
    w = _venceu(delta)
    assert w["vence"] is True


def test_retomada_recusa_outro_commit_ou_config(tmp_path: Path) -> None:
    combo = "M1_rotulos_permutados"
    d = tmp_path / combo
    d.mkdir(parents=True)
    rep = {
        "rep": 0, "commit": "a" * 40, "hash_dataset": "b" * 64, "config_hash": "c" * 64,
        "vence": False, "delta_medio": 0.0, "p_valor": 1.0,
    }
    (d / "rep_00.json").write_text(json.dumps(rep), encoding="utf-8")

    done = _load_done(tmp_path, combo, esperado_commit="a" * 40, esperado_hash="b" * 64, esperado_config="c" * 64)
    assert 0 in done

    with pytest.raises(SanityC6Error, match="commit"):
        _load_done(tmp_path, combo, esperado_commit="d" * 40, esperado_hash="b" * 64, esperado_config="c" * 64)
    with pytest.raises(SanityC6Error, match="hash_dataset"):
        _load_done(tmp_path, combo, esperado_commit="a" * 40, esperado_hash="e" * 64, esperado_config="c" * 64)
    with pytest.raises(SanityC6Error, match="config"):
        _load_done(tmp_path, combo, esperado_commit="a" * 40, esperado_hash="b" * 64, esperado_config="f" * 64)
