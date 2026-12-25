from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from lstm_virada.baselines import B0Uniforme
from lstm_virada.data import carregar_dataset_processado
from lstm_virada.models import (
    LSTMSeisCabecas,
    NUM_CLASSES,
    NUM_DEZENAS_JOGO,
    PlackettLuce,
    VARIANTE_CCE,
    VARIANTE_SET,
)

BLOCO_TREINO_FIM = 1870
BLOCO_VAL_INICIO = 1871
BLOCO_VAL_FIM = 2170
BLOCO_EVAL_INICIO = 2171
BLOCO_EVAL_FIM = 2470
REPS = 20
SEEDS_PERM = list(range(1000, 1020))
SEEDS_MODELO = list(range(0, 20))

# Combinações E-003/E-005 (ordem de execução)
COMBOS_A = [
    {"nome": "M1_rotulos_permutados", "modelo": "M1", "tipo": "rotulos_permutados", "grupo": "A"},
    {"nome": "M1-V_rotulos_permutados", "modelo": "M1-V", "tipo": "rotulos_permutados", "grupo": "A"},
]
COMBOS_B = [
    {"nome": "M3_rotulos_permutados", "modelo": "M3", "tipo": "rotulos_permutados", "grupo": "B"},
    {"nome": "M3_entradas_aleatorias", "modelo": "M3", "tipo": "entradas_aleatorias", "grupo": "B"},
    {"nome": "M5-CCE_entradas_aleatorias", "modelo": "M5-CCE", "tipo": "entradas_aleatorias", "grupo": "B"},
]
COMBOS = COMBOS_A + COMBOS_B


class SanityC6Error(RuntimeError):
    pass


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:
        return None


def _config_hash() -> str:
    cfg = {
        "blocos": [BLOCO_TREINO_FIM, BLOCO_VAL_INICIO, BLOCO_VAL_FIM, BLOCO_EVAL_INICIO, BLOCO_EVAL_FIM],
        "reps": REPS,
        "seeds_perm": SEEDS_PERM,
        "seeds_modelo": SEEDS_MODELO,
        "combos": [c["nome"] for c in COMBOS],
        "epocas": 100,
        "paciencia": 10,
        "lr_m1": 1e-2,
        "lr_neural": 1e-3,
        "window_size": 20,
    }
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(msg: str, log_file: Path | None = None) -> None:
    line = f"[{_now()}] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _carregar() -> tuple[pd.DataFrame, str]:
    df, h = carregar_dataset_processado(Path("data/processed/dataset_megasena_virada_processed.csv"))
    df = df.sort_values("concurso").reset_index(drop=True)
    return df, h


def _split(df: pd.DataFrame):
    conc = df["concurso"].astype(int).values
    dezenas = df[["d1", "d2", "d3", "d4", "d5", "d6"]].astype(int).values
    is_virada = df["is_virada"].astype(int).values
    tr_mask = conc <= BLOCO_TREINO_FIM
    val_mask = (conc >= BLOCO_VAL_INICIO) & (conc <= BLOCO_VAL_FIM)
    eval_mask = (conc >= BLOCO_EVAL_INICIO) & (conc <= BLOCO_EVAL_FIM) & (is_virada == 0)
    return conc, dezenas, is_virada, tr_mask, val_mask, eval_mask


def _logp_b0(dezenas: np.ndarray) -> np.ndarray:
    b0 = B0Uniforme()
    return np.asarray(b0.log_score_conjunto(np.asarray(dezenas, dtype=np.int32)), dtype=np.float64)


def _wilcoxon_unilateral(delta: np.ndarray) -> dict[str, Any]:
    d = np.asarray(delta, dtype=np.float64)
    d = d[np.abs(d) > 1e-15]
    if len(d) == 0:
        return {"p_valor": 1.0, "estatistica": 0.0, "n": 0}
    try:
        res = stats.wilcoxon(d, alternative="greater", method="approx")
        return {"p_valor": float(res.pvalue), "estatistica": float(res.statistic), "n": int(len(d))}
    except Exception as e:
        return {"p_valor": 1.0, "estatistica": 0.0, "n": int(len(d)), "erro": str(e)}


def _venceu(delta: np.ndarray) -> dict[str, Any]:
    w = _wilcoxon_unilateral(delta)
    mean_diff = float(np.mean(delta)) if len(delta) else 0.0
    vence = bool((w["p_valor"] < 0.05) and (mean_diff > 0.0))
    w["delta_medio"] = mean_diff
    w["vence"] = vence
    return w


def _permuta_alvos(dezenas: np.ndarray, mask_fit: np.ndarray, seed: int) -> np.ndarray:
    # Permuta alvos dentro do bloco 1-2470 (fit) mantendo posições.
    out = dezenas.copy()
    idx = np.where(mask_fit)[0]
    rng = np.random.default_rng(seed)
    perm = idx.copy()
    rng.shuffle(perm)
    out[idx] = dezenas[perm]
    return out


def _aleatoriza_entradas_multihot(X: np.ndarray, seed: int) -> np.ndarray:
    # Mantém shape (n, window, 61) e nº de uns por linha (=6) mas aleatoriza posições.
    rng = np.random.default_rng(seed)
    out = np.zeros_like(X)
    n, w, c = X.shape
    for i in range(n):
        for t in range(w):
            ones = np.where(X[i, t] > 0)[0]
            k = len(ones)
            if k <= 0:
                continue
            escolha = rng.choice(c, size=k, replace=False)
            out[i, t, escolha] = 1.0
    return out


def _build_windows_from_arrays(dezenas: np.ndarray, is_virada: np.ndarray, window_size: int = 20):
    n = len(dezenas)
    multihot = np.zeros((n, 61), dtype=np.float32)
    for r in range(n):
        for d in dezenas[r]:
            v = int(d) - 1
            if 0 <= v < 61:
                multihot[r, v] = 1.0
    X, y_idx, y_v, tgt = [], [], [], []
    for t in range(window_size, n):
        X.append(multihot[t - window_size:t])
        y_idx.append(dezenas[t].astype(np.int32) - 1)
        y_v.append(float(is_virada[t]))
        tgt.append(t)
    if not X:
        return (np.zeros((0, window_size, 61), np.float32), np.zeros((0, 6), np.int32),
                np.zeros((0,), np.float32), np.zeros((0,), np.int32))
    return np.asarray(X, np.float32), np.asarray(y_idx, np.int32), np.asarray(y_v, np.float32), np.asarray(tgt, np.int32)


def _score_m1_eval(model: PlackettLuce, dezenas_eval: np.ndarray) -> np.ndarray:
    out = np.empty(len(dezenas_eval), dtype=np.float64)
    for i, row in enumerate(dezenas_eval):
        out[i] = float(model.log_prob_conjunto(tuple(int(x) for x in row)))
    return out


def _score_neural_eval(model, X_all: np.ndarray, tgt_idx: np.ndarray, dezenas: np.ndarray, eval_mask: np.ndarray) -> np.ndarray:
    eval_set = set(int(i) for i in np.where(eval_mask)[0])
    scores = []
    for j, orig_idx in enumerate(tgt_idx):
        oi = int(orig_idx)
        if oi in eval_set:
            alvo = tuple(int(x) for x in dezenas[oi])
            try:
                lp = float(model.log_prob_conjunto(alvo, X_all[j:j+1]))
            except TypeError:
                lp = float(model.log_prob_conjunto(alvo))
            scores.append(lp)
    return np.asarray(scores, dtype=np.float64)


def _run_one_m1(df: pd.DataFrame, combo: dict[str, Any], rep: int, seed_perm: int, seed_modelo: int, log_file: Path | None) -> dict[str, Any]:
    conc, dezenas, is_virada, tr_mask, val_mask, eval_mask = _split(df)
    # E-003: permutar alvos no conjunto 1-2470 inteiro, ANTES de separar os blocos,
    # e usar os permutados nos três (treino/val/avaliação).
    block_mask = conc <= BLOCO_EVAL_FIM
    dezenas_perm = dezenas.copy()
    if combo["tipo"] == "rotulos_permutados":
        dezenas_perm = _permuta_alvos(dezenas_perm, block_mask, seed_perm)

    dados_tr = [tuple(int(d) for d in row) for row in dezenas_perm[tr_mask]]
    dados_val = [tuple(int(d) for d in row) for row in dezenas_perm[val_mask]]
    dados_fit = dados_tr + dados_val
    frac_val = len(dados_val) / max(1, len(dados_fit))

    pesos_concurso = None
    if combo["modelo"] == "M1-V":
        is_v_fit = is_virada[tr_mask | val_mask]
        pesos_concurso = np.where(is_v_fit == 1, 1.0, 0.05).astype(np.float64)

    model = PlackettLuce()
    t0 = time.time()
    hist = model.treinar_mle(
        dados=dados_fit,
        epocas=100,
        taxa_aprendizado=1e-2,
        paciencia=10,
        fracao_validacao=frac_val,  # explícito: cauda = 1871-2170
        seed=seed_modelo,
        verbose=0,
        pesos_concurso=pesos_concurso,
    )
    dt = time.time() - t0
    _log(f"{combo['nome']} rep={rep} seed_perm={seed_perm} seed_modelo={seed_modelo} epocas={len(hist.get('loss',[]))} tempo_s={dt:.2f}", log_file)

    eval_dezenas = dezenas_perm[eval_mask]  # permutado (E-003: usar permutados nos três blocos)
    lp_model = _score_m1_eval(model, eval_dezenas)
    lp_b0 = _logp_b0(eval_dezenas)
    delta = lp_model - lp_b0
    w = _venceu(delta)
    return {
        "combo": combo["nome"], "modelo": combo["modelo"], "tipo": combo["tipo"],
        "rep": rep, "seed_permutacao": seed_perm, "seed_modelo": seed_modelo,
        "n_eval": int(len(eval_dezenas)), "epocas_executadas": len(hist.get("loss", [])),
        "tempo_s": round(dt, 3), **w,
    }


def _run_one_neural(df: pd.DataFrame, combo: dict[str, Any], rep: int, seed_perm: int, seed_modelo: int, log_file: Path | None) -> dict[str, Any]:
    conc, dezenas, is_virada, tr_mask, val_mask, eval_mask = _split(df)
    # E-003: permutar alvos no conjunto 1-2470 inteiro, ANTES de separar os blocos,
    # e usar os permutados nos três (treino/val/avaliação).
    block_mask = conc <= BLOCO_EVAL_FIM
    dezenas_perm = dezenas.copy()
    if combo["tipo"] == "rotulos_permutados":
        dezenas_perm = _permuta_alvos(dezenas_perm, block_mask, seed_perm)

    # Monta janelas sobre série completa (com alvos possivelmente permutados no bloco 1-2470).
    X_all, y_idx, y_v, tgt_idx = _build_windows_from_arrays(dezenas_perm, is_virada, window_size=20)
    # separar treino/val por alvo
    tr_set = set(int(i) for i in np.where(tr_mask)[0])
    val_set = set(int(i) for i in np.where(val_mask)[0])

    tr_sel = np.array([i for i, t in enumerate(tgt_idx) if int(t) in tr_set], dtype=np.int32)
    val_sel = np.array([i for i, t in enumerate(tgt_idx) if int(t) in val_set], dtype=np.int32)
    if len(tr_sel) == 0 or len(val_sel) == 0:
        raise SanityC6Error("Janelas insuficientes para treino/validação no bloco C6.")

    X_tr, y_tr, v_tr = X_all[tr_sel], y_idx[tr_sel], y_v[tr_sel]
    X_val, y_val, v_val = X_all[val_sel], y_idx[val_sel], y_v[val_sel]

    if combo["tipo"] == "entradas_aleatorias":
        # Aleatoriza entradas mantendo alvos reais (janelas de treino/val; avaliação usa janelas reais)
        X_tr = _aleatoriza_entradas_multihot(X_tr, seed_perm)
        X_val = _aleatoriza_entradas_multihot(X_val, seed_perm + 99991)

    np.random.seed(seed_modelo)
    if combo["modelo"] == "M3":
        model = LSTMSeisCabecas(variante=VARIANTE_SET, num_classes=NUM_CLASSES, num_dezenas_jogo=NUM_DEZENAS_JOGO, window_size=20)
    elif combo["modelo"] == "M5-CCE":
        model = LSTMSeisCabecas(variante=VARIANTE_CCE, num_classes=NUM_CLASSES, num_dezenas_jogo=NUM_DEZENAS_JOGO, window_size=20)
    else:
        raise SanityC6Error(f"Modelo neural não suportado no C6: {combo['modelo']}")

    dados_tr_list = [tuple(int(x) for x in dezenas_perm[int(tgt_idx[i])]) for i in tr_sel]
    y_val_list = [tuple(int(x) for x in dezenas_perm[int(tgt_idx[i])]) for i in val_sel]
    t0 = time.time()
    model.treinar(
        dados=dados_tr_list,
        janelas=X_tr,
        alvos_virada=v_tr,
        epocas=100,
        taxa_aprendizado=1e-3,
        paciencia=10,
        validacao_split=0.0,
        x_val=X_val,
        y_val=y_val,
        verbose=0,
    )
    dt = time.time() - t0
    _log(f"{combo['nome']} rep={rep} seed_perm={seed_perm} seed_modelo={seed_modelo} tempo_s={dt:.2f}", log_file)

    # Avaliação: usa mesmos alvos do bloco 1-2470 (permutados se tipo=rotulos_permutados).
    X_eval, _, _, tgt_eval = _build_windows_from_arrays(dezenas_perm, is_virada, window_size=20)
    if combo["tipo"] == "entradas_aleatorias":
        # F3: usar janelas aleatórias também na avaliação, com seed própria.
        eval_sel_all = np.array([i for i, t in enumerate(tgt_eval) if int(t) in set(np.where(eval_mask)[0])], dtype=np.int32)
        X_eval = X_eval.copy()
        X_eval[eval_sel_all] = _aleatoriza_entradas_multihot(X_eval[eval_sel_all], seed_perm + 77777)
    lp_model = _score_neural_eval(model, X_eval, tgt_eval, dezenas_perm, eval_mask)
    eval_indices = [int(i) for i in np.where(eval_mask)[0] if int(i) >= 20]
    lp_b0 = _logp_b0(dezenas_perm[np.array(eval_indices, dtype=np.int32)])
    if len(lp_model) != len(lp_b0):
        n = min(len(lp_model), len(lp_b0))
        lp_model = lp_model[:n]
        lp_b0 = lp_b0[:n]
    delta = lp_model - lp_b0
    w = _venceu(delta)
    return {
        "combo": combo["nome"], "modelo": combo["modelo"], "tipo": combo["tipo"],
        "rep": rep, "seed_permutacao": seed_perm, "seed_modelo": seed_modelo,
        "n_eval": int(len(delta)), "tempo_s": round(dt, 3), **w,
    }


def _run_one(df: pd.DataFrame, combo: dict[str, Any], rep: int, seed_perm: int, seed_modelo: int, log_file: Path | None) -> dict[str, Any]:
    if combo["modelo"] in ("M1", "M1-V"):
        return _run_one_m1(df, combo, rep, seed_perm, seed_modelo, log_file)
    return _run_one_neural(df, combo, rep, seed_perm, seed_modelo, log_file)


def _combo_dir(out_dir: Path, combo_nome: str) -> Path:
    return out_dir / combo_nome


def _rep_path(out_dir: Path, combo_nome: str, rep: int) -> Path:
    return _combo_dir(out_dir, combo_nome) / f"rep_{rep:02d}.json"


def _load_done(out_dir: Path, combo_nome: str, *, esperado_commit: str | None, esperado_hash: str | None, esperado_config: str) -> dict[int, dict[str, Any]]:
    done: dict[int, dict[str, Any]] = {}
    d = _combo_dir(out_dir, combo_nome)
    if not d.exists():
        return done
    for p in sorted(d.glob("rep_*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        # Recusa retomada de outro commit/config/hash
        for k, esperado, rotulo in [
            ("commit", esperado_commit, "commit"),
            ("hash_dataset", esperado_hash, "hash_dataset"),
            ("config_hash", esperado_config, "config"),
        ]:
            if esperado is not None and obj.get(k) not in (None, esperado):
                raise SanityC6Error(f"Retomada recusada: {p.name} tem {rotulo}={obj.get(k)!r} != esperado {esperado!r}")
        done[int(obj["rep"])] = obj
    return done


def _resumo_combo(combo_nome: str, reps: list[dict[str, Any]]) -> dict[str, Any]:
    vitorias = sum(1 for r in reps if r.get("vence"))
    return {
        "combo": combo_nome,
        "n": len(reps),
        "vitorias": vitorias,
        "falhou": vitorias >= 5,
        "delta_medio_medio": float(np.mean([r.get("delta_medio", 0.0) for r in reps])) if reps else 0.0,
    }


def executar_sanidades_c6(
    output_dir: str | Path = "artifacts/sanidade_c6",
    *,
    max_reps: int | None = None,
    only_combos: list[str] | None = None,
    log_file: str | Path | None = None,
    grupo: str | None = None,
) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_file) if log_file else (out_dir / "sanidade_c6.log")
    df, hash_ds = _carregar()
    commit = _git_commit()
    cfg_hash = _config_hash()
    _log(f"Sanidade C6 iniciando. hash_dataset={hash_ds} commit={commit} config_hash={cfg_hash}", log_path)
    _log(f"Blocos: treino<= {BLOCO_TREINO_FIM}, val {BLOCO_VAL_INICIO}-{BLOCO_VAL_FIM}, eval {BLOCO_EVAL_INICIO}-{BLOCO_EVAL_FIM} (sem Viradas)", log_path)

    combos_base = COMBOS
    if grupo == "A":
        combos_base = COMBOS_A
    elif grupo == "B":
        combos_base = COMBOS_B
    combos = [c for c in combos_base if (only_combos is None or c["nome"] in set(only_combos))]
    total_reps = len(combos) * (max_reps or REPS)
    feitos = 0
    t_global = time.time()
    resultados: dict[str, Any] = {"hash_dataset": hash_ds, "commit": commit, "config_hash": cfg_hash, "grupo": grupo, "inicio": _now(), "combos": {}}

    for combo in combos:
        combo_nome = combo["nome"]
        done = _load_done(out_dir, combo_nome, esperado_commit=commit, esperado_hash=hash_ds, esperado_config=cfg_hash)
        reps_out: list[dict[str, Any]] = [done[k] for k in sorted(done)]
        n_target = max_reps or REPS
        _log(f"Combo {combo_nome}: {len(done)}/{n_target} reps já salvas (retomada).", log_path)
        for rep in range(n_target):
            if rep in done:
                feitos += 1
                continue
            seed_perm = SEEDS_PERM[rep]
            seed_modelo = SEEDS_MODELO[rep]
            _log(f"Combo {combo_nome} rep {rep+1}/{n_target} INICIO (seed_perm={seed_perm}, seed_modelo={seed_modelo})", log_path)
            rec = _run_one(df, combo, rep, seed_perm, seed_modelo, log_path)
            rec["hash_dataset"] = hash_ds
            rec["commit"] = commit
            rec["config_hash"] = cfg_hash
            rec["timestamp"] = _now()
            p = _rep_path(out_dir, combo_nome, rep)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(p)
            reps_out.append(rec)
            feitos += 1
            elapsed = time.time() - t_global
            rate = elapsed / max(1, feitos)
            eta = rate * (total_reps - feitos)
            _log(f"Combo {combo_nome} rep {rep+1}/{n_target} FIM vence={rec['vence']} delta_medio={rec['delta_medio']:.6f} p={rec['p_valor']:.6g} | progresso {feitos}/{total_reps} ETA_s={eta:.0f}", log_path)

        resumo = _resumo_combo(combo_nome, reps_out)
        resultados["combos"][combo_nome] = {"resumo": resumo, "reps": reps_out}
        _log(f"Combo {combo_nome} RESUMO vitorias={resumo['vitorias']}/{resumo['n']} falhou={resumo['falhou']}", log_path)

    # decisão
    falhas = [nome for nome, c in resultados["combos"].items() if c["resumo"]["falhou"]]
    resultados["falhas"] = falhas
    resultados["fim"] = _now()
    if falhas:
        # E-003: repetir com 20 históricos sintéticos uniformes
        _log(f"Falha detectada {falhas}. Iniciando follow-up sintético uniforme (20 históricos).", log_path)
        sint_dir = out_dir / "followup_sintetico"
        sint_dir.mkdir(parents=True, exist_ok=True)
        followup_erros: list[dict[str, Any]] = []
        followup_vitorias: dict[str, int] = {nome: 0 for nome in falhas}
        followup_total: dict[str, int] = {nome: 0 for nome in falhas}
        for i in range(20):
            rng = np.random.default_rng(10000 + i)
            df_s = df.copy()
            vals = np.zeros((len(df_s), 6), dtype=np.int32)
            for r in range(len(df_s)):
                vals[r] = np.sort(rng.choice(np.arange(1, 61), size=6, replace=False))
            for k in range(6):
                df_s[f"d{k+1}"] = vals[:, k]
            # rodar combos falhos apenas, 1 histórico = 1 "repetição" equivalente por combo
            for combo in [c for c in COMBOS if c["nome"] in falhas]:
                combo_nome = combo["nome"] + f"__sint_{i:02d}"
                try:
                    rec = _run_one(df_s, combo, i, 1000 + i, i, log_path)
                    rec["synthetic"] = True
                    rec["synthetic_index"] = i
                    pth = sint_dir / f"{combo['nome']}_sint_{i:02d}.json"
                    pth.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    followup_total[combo["nome"]] += 1
                    if rec.get("vence"):
                        followup_vitorias[combo["nome"]] += 1
                except Exception as e:
                    _log(f"Follow-up sintético ERRO OPERACIONAL combo={combo['nome']} i={i}: {e}", log_path)
                    followup_erros.append({"combo": combo["nome"], "synthetic_index": i, "erro": str(e)})
        resultados["followup_sintetico_vitorias"] = followup_vitorias
        resultados["followup_sintetico_total"] = followup_total
        resultados["followup_sintetico_erros"] = followup_erros
        # Critério igual ao principal: >=5 vitórias em 20 => falha/vazamento (auditoria G1).
        falhas_sint = [nome for nome, v in followup_vitorias.items() if v >= 5]
        resultados["followup_sintetico_falhas"] = falhas_sint
        if followup_erros:
            resultados["status"] = "erro_operacional"
            resultados["exit_code"] = 3
        elif falhas_sint:
            resultados["status"] = "erro_vazamento"
            resultados["exit_code"] = 2
        else:
            resultados["status"] = "atencao"
            resultados["exit_code"] = 1
    else:
        resultados["status"] = "ok"
        resultados["exit_code"] = 0

    (out_dir / "resultado.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _log(f"Sanidade C6 FIM status={resultados['status']} exit_code={resultados['exit_code']} falhas={falhas}", log_path)
    return resultados
