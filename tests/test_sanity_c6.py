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


def _fake_rep(rep: int, vence: bool, delta: float = 0.01) -> dict:
    return {
        "combo": "X", "rep": rep, "tipo": "rotulos_permutados", "modelo": "M1",
        "seed_perm": 1000 + rep, "seed_modelo": rep, "seed_eval": 2000 + rep,
        "delta_medio": float(delta if vence else -abs(delta)),
        "p_valor": 0.01 if vence else 0.9,
        "vence": bool(vence),
        "commit": "a" * 40, "hash_dataset": "b" * 64, "config_hash": "fake",
        "elapsed_s": 0.01,
    }


def _patch_sanity_fast(monkeypatch, tmp_path: Path, run_one_side_effect):
    import lstm_virada.sanity_c6 as s6
    df = pd.DataFrame({"concurso": list(range(1, 31)), "d1":[1]*30,"d2":[2]*30,"d3":[3]*30,"d4":[4]*30,"d5":[5]*30,"d6":[6]*30,"is_virada":[0]*30})
    monkeypatch.setattr(s6, "carregar_dataset_processado", lambda p: (df, "b" * 64))
    monkeypatch.setattr(s6, "_git_commit", lambda: "a" * 40)
    monkeypatch.setattr(s6, "_run_one", run_one_side_effect)
    monkeypatch.setattr(s6, "REPS", 5)
    monkeypatch.setattr(s6, "COMBOS_A", [{"nome": "M1_rotulos_permutados", "modelo": "M1", "tipo": "rotulos_permutados", "grupo": "A"}])
    return s6


def test_exit_0_quando_sem_falhas(monkeypatch, tmp_path: Path) -> None:
    s6 = _patch_sanity_fast(monkeypatch, tmp_path, lambda df, combo, rep, sp, sm, lp: _fake_rep(rep, vence=False))
    res = s6.executar_sanidades_c6(output_dir=tmp_path / "out", grupo="A", max_reps=5)
    assert res["status"] == "ok"
    assert res["exit_code"] == 0


def test_exit_1_falha_real_mas_sintetico_passou(monkeypatch, tmp_path: Path) -> None:
    # 0 vitórias no follow-up => atenção (exit 1)
    import lstm_virada.sanity_c6 as s6
    calls = {"n": 0}

    def fake_run_one(df, combo, rep, sp, sm, log_path):
        calls["n"] += 1
        vence = calls["n"] <= 5  # 5 reais vencem; 20 sintéticos perdem
        return _fake_rep(rep, vence=vence)

    _patch_sanity_fast(monkeypatch, tmp_path, fake_run_one)
    res = s6.executar_sanidades_c6(output_dir=tmp_path / "out", grupo="A", max_reps=5)
    assert res["status"] == "atencao"
    assert res["exit_code"] == 1
    assert res["falhas"] == ["M1_rotulos_permutados"]
    assert res["followup_sintetico_vitorias"]["M1_rotulos_permutados"] == 0
    assert res["followup_sintetico_falhas"] == []


def test_exit_1_followup_4_vitorias_limite(monkeypatch, tmp_path: Path) -> None:
    # Auditoria: 4 vitórias em 20 no follow-up => atenção (exit 1).
    import lstm_virada.sanity_c6 as s6
    calls = {"n": 0}

    def fake_run_one(df, combo, rep, sp, sm, log_path):
        calls["n"] += 1
        if calls["n"] <= 5:
            return _fake_rep(rep, vence=True)
        sint_idx = calls["n"] - 5
        return _fake_rep(rep, vence=(sint_idx <= 4))

    _patch_sanity_fast(monkeypatch, tmp_path, fake_run_one)
    res = s6.executar_sanidades_c6(output_dir=tmp_path / "out", grupo="A", max_reps=5)
    assert res["status"] == "atencao"
    assert res["exit_code"] == 1
    assert res["followup_sintetico_vitorias"]["M1_rotulos_permutados"] == 4
    assert res["followup_sintetico_falhas"] == []


def test_exit_2_followup_5_vitorias_limite(monkeypatch, tmp_path: Path) -> None:
    # Auditoria: 5 vitórias em 20 no follow-up => vazamento (exit 2).
    import lstm_virada.sanity_c6 as s6
    calls = {"n": 0}

    def fake_run_one(df, combo, rep, sp, sm, log_path):
        calls["n"] += 1
        if calls["n"] <= 5:
            return _fake_rep(rep, vence=True)
        sint_idx = calls["n"] - 5
        return _fake_rep(rep, vence=(sint_idx <= 5))

    _patch_sanity_fast(monkeypatch, tmp_path, fake_run_one)
    res = s6.executar_sanidades_c6(output_dir=tmp_path / "out", grupo="A", max_reps=5)
    assert res["status"] == "erro_vazamento"
    assert res["exit_code"] == 2
    assert res["followup_sintetico_vitorias"]["M1_rotulos_permutados"] == 5
    assert res["followup_sintetico_falhas"] == ["M1_rotulos_permutados"]


def test_exit_2_falha_real_e_sintetico_tambem(monkeypatch, tmp_path: Path) -> None:
    # 20/20 vitórias no follow-up => vazamento (exit 2)
    def fake_run_one(df, combo, rep, sp, sm, log_path):
        return _fake_rep(rep, vence=True)
    s6 = _patch_sanity_fast(monkeypatch, tmp_path, fake_run_one)
    res = s6.executar_sanidades_c6(output_dir=tmp_path / "out", grupo="A", max_reps=5)
    assert res["status"] == "erro_vazamento"
    assert res["exit_code"] == 2
    assert len(res["followup_sintetico_falhas"]) > 0


def test_m1v_followup_sintetico_usa_pesos_m1v(monkeypatch, tmp_path: Path) -> None:
    # Garante que o combo M1-V (inclusive no follow-up sintético) passa pesos Virada.
    import lstm_virada.sanity_c6 as s6
    from lstm_virada.models import PlackettLuce

    df = _df_real()
    captured = {}

    real_treinar = PlackettLuce.treinar_mle
    def spy(self, *args, **kwargs):
        captured['pesos_concurso'] = kwargs.get('pesos_concurso')
        captured['called'] = True
        # retorna rápido sem treino real: seta pesos uniformes
        w = np.ones(60, dtype=np.float64) / 60.0
        self._w = w
        self._log_w = np.log(w)
        return {"loss": [1.0], "val_loss": [1.0], "melhor_epoca": 0}

    monkeypatch.setattr(PlackettLuce, "treinar_mle", spy)
    combo = {"nome": "M1-V_rotulos_permutados", "modelo": "M1-V", "tipo": "rotulos_permutados", "grupo": "A"}
    rec = s6._run_one(df, combo, rep=0, seed_perm=1000, seed_modelo=0, log_file=None)
    assert captured.get('called') is True
    pesos = captured['pesos_concurso']
    assert pesos is not None
    # deve conter apenas 1.0 e 0.05
    uniq = set(np.unique(np.round(pesos, 6)).tolist())
    assert uniq.issubset({0.05, 1.0})
    assert 1.0 in uniq and 0.05 in uniq


def test_followup_excecao_e_erro_operacional(monkeypatch, tmp_path: Path) -> None:
    # Auditoria G1: exceção no follow-up => erro operacional (exit 3), não vazamento.
    import lstm_virada.sanity_c6 as s6
    calls = {"n": 0}

    def fake_run_one(df, combo, rep, sp, sm, log_path):
        calls["n"] += 1
        if calls["n"] <= 5:
            return _fake_rep(rep, vence=True)  # falha real
        raise RuntimeError("falha sintética")

    _patch_sanity_fast(monkeypatch, tmp_path, fake_run_one)
    res = s6.executar_sanidades_c6(output_dir=tmp_path / "out", grupo="A", max_reps=5)
    assert res["status"] == "erro_operacional"
    assert res["exit_code"] == 3
    assert len(res["followup_sintetico_erros"]) > 0


def test_exit_3_erro_operacional_cli(monkeypatch, tmp_path: Path) -> None:
    # Auditoria G1: chamar main() real; exceção operacional => exit 3.
    import sys
    import lstm_virada.sanity_c6 as s6

    def boom(*a, **k):
        raise RuntimeError("boom operacional")

    monkeypatch.setattr(s6, "executar_sanidades_c6", boom)
    monkeypatch.setattr(sys, "argv", [
        "run_treino.py", "--testes-sanidade", "--grupo", "A",
        "--output-dir", str(tmp_path / "out"),
    ])
    from scripts.run_treino import main
    code = main()
    assert code == 3
