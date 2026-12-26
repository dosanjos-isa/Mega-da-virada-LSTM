"""Script de execução de treino — rodar apenas dentro do .venv-treino.

Uso:
    python scripts/run_treino.py --modelo M1 --epocas 100 --seeds 42 43 44
    python scripts/run_treino.py --modelo M4 --epocas 100 --seeds 42 43 44 45 46 47 48 49 50 51

Este script:
1. Carrega e prepara os dados históricos.
2. Executa o treinamento walk-forward para o modelo especificado.
3. Salva os modelos treinados em artifacts/modelos/.
4. Registra os resultados em artifacts/resultados/.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Adiciona src ao path
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

try:
    import tensorflow as tf

    TF_DISPONIVEL = True
except ImportError:  # pragma: no cover
    TF_DISPONIVEL = False

# Importações tardias: os módulos de treino carregam TensorFlow.
# Eles serão importados dentro das funções que necessitam, permitindo
# que o CLI funcione sem TF quando solicitado apenas os testes de sanidade.


def verificar_ambiente() -> None:
    """Verifica se o TensorFlow está disponível no ambiente atual."""
    if not TF_DISPONIVEL:
        print("=" * 60)
        print("  ERRO: TensorFlow não encontrado neste ambiente.")
        print("=" * 60)
        print()
        print("  Este script deve ser executado dentro do venv de treino.")
        print()
        sys.exit(1)

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"[INFO] {len(gpus)} GPU(s) detectada(s):")
        for gpu in gpus:
            print(f"         - {gpu.name}")
    else:
        print("[INFO] Nenhuma GPU detectada. Treino em CPU.")


def carregar_dados() -> dict:
    """Carrega o dataset processado congelado (sem regenerar).

    Returns:
        Dicionário com "concursos", "dezenas", "is_virada", "virada_ano",
        "hash_dataset".
    """
    from lstm_virada.data import carregar_dataset_processado

    print("Carregando dataset processado congelado...")
    processed_path = Path("data/processed/dataset_megasena_virada_processed.csv")
    df, hash_dataset = carregar_dataset_processado(processed_path)

    print(f"  Dataset: {len(df)} concursos, hash: {hash_dataset[:16]}...")

    dezenas_cols = ["d1", "d2", "d3", "d4", "d5", "d6"]
    dezenas = df[dezenas_cols].values.astype(np.int32)
    concursos = df["concurso"].values.astype(np.int32)
    is_virada = df["is_virada"].values.astype(np.int32)
    virada_ano = df["virada_ano"].values.astype(np.int32)

    return {
        "concursos": concursos,
        "dezenas": dezenas,
        "is_virada": is_virada,
        "virada_ano": virada_ano,
        "hash_dataset": hash_dataset,
    }


def salvar_modelo_estatico(
    modelo: PlackettLuce | FisherModel,
    modelo_nome: str,
    seed: int,
    output_dir: Path,
) -> Path:
    """Salva um modelo estático (M1/M2) em arquivo JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{modelo_nome}_seed{seed}_{timestamp}.json"
    filepath = output_dir / filename
    modelo.save(filepath)
    return filepath


def salvar_modelo_neural(
    modelo: SeqPLModel | LSTMSeisCabecas,
    modelo_nome: str,
    seed: int,
    output_dir: Path,
) -> Path:
    """Salva pesos do modelo neural (M4/M5) + sidecar meta."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{modelo_nome}_seed{seed}_{timestamp}.weights.h5"
    filepath = output_dir / filename
    rede = modelo._obter_ou_construir_rede()
    rede.save_weights(str(filepath))
    return filepath


def main() -> int:
    # Valor temporário - será substituído após importação tardia
    _MAX_EPOCHS_TEMP = 100

    parser = argparse.ArgumentParser(
        description="Treino de modelos para a Mega da Virada"
    )
    parser.add_argument(
        "--modelo",
        choices=["M1", "M1-V", "M2", "M3", "M3-V", "M4", "M5-SET", "M5-CCE"],
        default="M1",
        help="Modelo a treinar (padrão: M1)",
    )
    parser.add_argument(
        "--epocas",
        type=int,
        default=_MAX_EPOCHS_TEMP,
        help=f"Número máximo de épocas (padrão: {_MAX_EPOCHS_TEMP})",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Sementes para o treino (padrão: 3 para estático, 10 para neural)",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        choices=[10, 20, 40],
        default=20,
        help="Tamanho da janela W (padrão: 20)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Diretório para salvar modelos treinados (default: artifacts/modelos; sanidade: artifacts/sanidade_c6/<grupo>)",
    )
    parser.add_argument(
        "--resultados-dir",
        type=str,
        default="artifacts/resultados",
        help="Diretório para salvar resultados do walk-forward",
    )
    parser.add_argument(
        "--modo",
        choices=["walk-forward", "teste-a", "final"],
        default="walk-forward",
        help="Modo: walk-forward (avaliação), teste-a (treino 1-2470/val 2471-2772), final (1-3074 sem val).",
    )
    parser.add_argument(
        "--testes-sanidade",
        action="store_true",
        help="Executar os 5 testes de sanidade em conjunto",
    )
    parser.add_argument("--sanidade-max-reps", type=int, default=None, help="(Teste) limitar repetições por combo C6.")
    parser.add_argument("--sanidade-combos", type=str, default=None, help="(Teste) combos C6 separados por vírgula.")
    parser.add_argument("--grupo", choices=["A", "B"], default=None, help="Grupo de sanidade C6: A (M1,M1-V) ou B (M3,M5-CCE).")
    parser.add_argument(
        "--teste-sanidade",
        type=str,
        choices=[
            "rotulos-permutados",
            "entradas-aleatorias",
            "sentinela-vazamento",
            "paridade-k",
            "normalizacao",
        ],
        help="Executar um teste de sanidade individual",
    )

    args = parser.parse_args()

    # Se solicitado execução individual de teste de sanidade, pular verificação
    # de ambiente TensorFlow e carregamento de dados pesados
    if not args.testes_sanidade and not args.teste_sanidade:
        verificar_ambiente()

    # Executar testes de sanidade C6 (E-003)
    if args.testes_sanidade:
        from lstm_virada.sanity_c6 import executar_sanidades_c6
        out = args.output_dir or f"artifacts/sanidade_c6/{args.grupo or 'A'}"
        only = [x.strip() for x in args.sanidade_combos.split(",") if x.strip()] if args.sanidade_combos else None
        try:
            resultado = executar_sanidades_c6(output_dir=out, max_reps=args.sanidade_max_reps, only_combos=only, grupo=args.grupo)
            return int(resultado.get("exit_code", 2))
        except Exception as e:
            print(f"[C6] ERRO OPERACIONAL: {e}")
            return 3
    # testes individuais legados (sentinela etc.) seguem abaixo
    if args.teste_sanidade:

        resultado = executar_teste_sanidade_individual(args.teste_sanidade)
        print()
        print("=" * 60)
        print(f"  Teste de sanidade: {args.teste_sanidade.replace('-', ' ').title()}")
        print("=" * 60)
        print()
        if resultado["sucesso"]:
            print("RESULTADO: PASSOU")
            print(f"VEREDITO: {resultado['veredito_global'].upper()}")
            return 0
        else:
            print("RESULTADO: FALHOU")
            print(f"VEREDITO: {resultado['veredito_global'].upper()}")
            # Determinar código de saída baseado no veredito
            if resultado["veredito_global"] == "erro_vazamento":
                return 2
            elif resultado["veredito_global"] in ("atenção", "erro operacional"):
                return 3
            else:
                return 1
    elif args.testes_sanidade:
        # Execução conjunta (existing functionality)
        from lstm_virada.evaluation import (
            testar_rotulos_permutados,
            testar_entradas_aleatorias,
            testar_sentinela_vazamento,
            testar_paridade_k,
            testar_normalizacao,
            executar_testes_sanidade,
        )
        resultados = executar_testes_sanidade_conjunta()
        print()
        print("=" * 60)
        print("  Executando 5 testes de sanidade")
        print("=" * 60)
        print()
        for i, (nome, resultado) in enumerate(resultados.items(), 1):
            status = "PASSOU" if resultado["sucesso"] else "FALHOU"
            print(f"  [{i}/5] {nome.replace('_', ' ').title():30s} - {status}")
        print()
        # Determinar veredito global
        falhas = sum(1 for r in resultados.values() if not r["sucesso"])
        if falhas == 0:
            print("VEREDITO GLOBAL: PASSADO")
            print("Código de saída: 0")
            return 0
        elif falhas == 1:
            print("VEREDITO GLOBAL: ATENÇÃO")
            print("Código de saída: 1")
            return 1
        else:
            print("VEREDITO GLOBAL: ERRO_VAZAMENTO")
            print("Código de saída: 2")
            return 2

    # Importações tardias para execução de treino (evita bloqueio TF no CLI)
    from lstm_virada.train_walkforward import (
        treinar_walkforward_modelo,
        MAX_EPOCHS,
        EARLY_STOPPING_PACIENCIA,
        SEEDS_MODELO_ESTATICO,
        SEEDS_MODELO_NEURAL,
    )
    from lstm_virada.models import (
        PlackettLuce,
        FisherModel,
        PositionalModel,
        SeqPLModel,
        LSTMSeisCabecas,
        VARIANTE_SET,
        VARIANTE_CCE,
        NUM_CLASSES,
        NUM_DEZENAS_JOGO,
    )

    # Determinar seeds após importação
    if args.seeds is None:
        if args.modelo in ("M1", "M1-V", "M2"):
            seeds = list(range(SEEDS_MODELO_ESTATICO))
        else:
            seeds = list(range(SEEDS_MODELO_NEURAL))
    else:
        seeds = args.seeds

    print()
    print("=" * 60)
    print("  Iniciando treino walk-forward")
    print("=" * 60)
    print(f"  Modelo:        {args.modelo}")
    print(f"  Épocas:        {args.epocas}")
    print(f"  Sementes:      {seeds}")
    print(f"  Janela (W):    {args.window_size}")
    print("=" * 60)
    print()

        # Carregar dados (congelados; sem regenerar)
    dados = carregar_dados()

    import subprocess
    _commit = None
    try:
        _r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        _commit = _r.stdout.strip() or None if _r.returncode == 0 else None
    except Exception:
        _commit = None

    # Resolver saída padrão (auditoria G1)
    if args.output_dir is None:
        args.output_dir = "artifacts/modelos"
    output_dir = Path(args.output_dir)
    resultados_dir = Path(args.resultados_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resultados_dir.mkdir(parents=True, exist_ok=True)

    from lstm_virada.artifacts import construir_metadados_treino

    def _salvar_meta(artefato: Path, **meta_kwargs) -> None:
        meta = construir_metadados_treino(**meta_kwargs)
        artefato.with_suffix(artefato.suffix + ".meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    if args.modo == "walk-forward":
        # Auditoria G1: walk-forward só no modo walk-forward.
        print(f"Executando walk-forward para {args.modelo}...")
        resultado_wf = treinar_walkforward_modelo(
            modelo_nome=args.modelo,
            dados=dados,
            epocas=args.epocas,
            seeds=seeds,
            window_size=args.window_size,
            hash_dataset=dados.get("hash_dataset"),
            commit=_commit,
        )

        print()
        print("=" * 60)
        print("  Resultados do walk-forward")
        print("=" * 60)
        print(f"  Modelo:        {resultado_wf.modelo_nome}")
        print(f"  Variação:      {resultado_wf.variacao}")
        print(f"  N folds:       {resultado_wf.n_folds}")
        print(f"  Perda média:   {resultado_wf.perda_media:.6f}")
        print(f"  Perda desvio:  {resultado_wf.perda_desvio:.6f}")
        print(f"  Seeds:         {resultado_wf.seeds_usadas}")
        print("=" * 60)
        print()
        # C1/E-003: walk-forward não salva modelo final treinado em 1-3074.
        print("Modo walk-forward: artefatos de modelo final NÃO são salvos (C1/E-003).")
    elif args.modo == "teste-a":
        # C1: treino 1-2470, validação 2471-2772 (early stopping), teste 2773-3074 reservado.
        concursos = dados["concursos"]
        dezenas = dados["dezenas"]
        mask_treino = concursos <= 2470
        mask_val = (concursos >= 2471) & (concursos <= 2772)
        treino_dados = [tuple(int(d) for d in row) for row in dezenas[mask_treino]]
        val_dados = [tuple(int(d) for d in row) for row in dezenas[mask_val]]
        dados_fit = treino_dados + val_dados
        n_val = len(val_dados)
        for seed in seeds:
            np.random.seed(seed)
            if args.modelo in ("M1", "M1-V", "M2"):
                modelo = FisherModel() if args.modelo == "M2" else PlackettLuce()
                pesos_concurso = None
                meta_extra = {}
                if args.modelo == "M1-V":
                    is_v = dados.get("is_virada")
                    mask_fit = mask_treino | mask_val
                    pesos_concurso = np.where(is_v[mask_fit] == 1, 1.0, 0.05).astype(np.float64)
                    # Metadados sobre bloco de TREINO efetivo (1-2470), não validação (2471-2772).
                    is_v_treino = is_v[mask_treino]
                    pesos_treino = np.where(is_v_treino == 1, 1.0, 0.05).astype(np.float64)
                    n_vir = int(np.sum(is_v_treino == 1))
                    total = float(np.sum(pesos_treino))
                    meta_extra = {
                        "alpha": 0.05,
                        "n_viradas_treino": n_vir,
                        "participacao_efetiva_viradas": float(n_vir * 1.0 / total) if total > 0 else 0.0,
                        "n_efetivo": float((total ** 2) / np.sum(pesos_treino ** 2)),
                    }
                historico = modelo.treinar_mle(
                    dados=dados_fit,
                    epocas=args.epocas,
                    taxa_aprendizado=1e-2,
                    paciencia=EARLY_STOPPING_PACIENCIA,
                    fracao_validacao=max(0.01, n_val / max(1, len(dados_fit))),
                    seed=seed,
                    verbose=0,
                    pesos_concurso=pesos_concurso,
                )
                filepath = salvar_modelo_estatico(modelo, args.modelo, seed, output_dir)
                ep_escolhida = int(np.argmin(historico["val_loss"])) + 1 if historico.get("val_loss") else None
                meta = {
                    "finalidade": "teste-a",
                    "ultimo_concurso_treino": 2470,
                    "ultimo_concurso_validacao": 2772,
                    "seed": seed,
                    "epoca_escolhida": ep_escolhida,
                    "hash_dataset": dados["hash_dataset"],
                    "commit": _commit,
                    "modelo": args.modelo,
                }
                meta.update(meta_extra)
                filepath.with_suffix(filepath.suffix + ".meta.json").write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                print(f"  Salvado: {filepath}")
            else:
                print(f"  AVISO: modo teste-a para {args.modelo} requer implementação neural dedicada (não executado nesta fase).")
                break
    elif args.modo == "final":
        # Treino final em 1..N sem valida??o/early stopping (C7/E-005 para estáticos).
        # Para neurais, produz checkpoint persistente para gera??o din?mica.
        todos_dados = [tuple(int(d) for d in row) for row in dados["dezenas"]]
        concursos = dados["concursos"]
        dezenas = dados["dezenas"]
        is_virada = dados.get("is_virada")
        for seed in seeds:
            np.random.seed(seed)
            if args.modelo in ("M1", "M1-V", "M2"):
                modelo = FisherModel() if args.modelo == "M2" else PlackettLuce()
                pesos_concurso = None
                meta_extra = {}
                if args.modelo == "M1-V":
                    pesos_concurso = np.where(is_virada == 1, 1.0, 0.05).astype(np.float64)
                    n_vir = int(np.sum(is_virada == 1))
                    total = float(np.sum(pesos_concurso))
                    meta_extra = {
                        "alpha": 0.05,
                        "n_viradas_treino": n_vir,
                        "participacao_efetiva_viradas": float(n_vir * 1.0 / total) if total > 0 else 0.0,
                        "n_efetivo": float((total ** 2) / np.sum(pesos_concurso ** 2)),
                    }
                historico = modelo.treinar_mle(
                    dados=todos_dados,
                    epocas=args.epocas,
                    taxa_aprendizado=1e-2,
                    paciencia=args.epocas,  # sem early stopping
                    fracao_validacao=0.0,
                    seed=seed,
                    verbose=0,
                    pesos_concurso=pesos_concurso,
                )
                filepath = salvar_modelo_estatico(modelo, args.modelo, seed, output_dir)
                ep_escolhida = args.epocas
                meta = {
                    "finalidade": "final",
                    "modelo": args.modelo,
                    "ultimo_concurso_treino": int(concursos.max()),
                    "ultimo_concurso_validacao": None,
                    "seed": seed,
                    "epoca_escolhida": ep_escolhida,
                    "hash_dataset": dados["hash_dataset"],
                    "commit": _commit,
                }
                meta.update(meta_extra)
                filepath.with_suffix(filepath.suffix + ".meta.json").write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                print(f"  Salvado: {filepath}")
            elif args.modelo in ("M3", "M3-V", "M4", "M5-SET", "M5-CCE"):
                from lstm_virada.models import resolver_modelo, LSTMSeisCabecas, SeqPLModel, VARIANTE_SET, VARIANTE_CCE
                efetivo = resolver_modelo(args.modelo)
                window_size = args.window_size
                # monta janelas em todos os dados (treino final sem valida??o)
                from lstm_virada.train_walkforward import _criar_janela_treino
                janelas, alvos = _criar_janela_treino(dezenas, concursos, window_size)
                if len(janelas) == 0:
                    raise SystemExit("Sem janelas suficientes para treino neural final.")
                alpha = 0.05 if args.modelo == "M3-V" else 1.0
                sample_weight = np.where(is_virada[window_size:] == 1, 1.0, alpha).astype(np.float32)
                sample_weight = sample_weight[:len(janelas)]
                if efetivo in ("M5-SET", "M5-CCE"):
                    variante = VARIANTE_SET if efetivo == "M5-SET" else VARIANTE_CCE
                    modelo = LSTMSeisCabecas(variante=variante, window_size=window_size)
                    modelo.treinar(
                        dados=todos_dados[window_size:],
                        janelas=janelas,
                        alvos_virada=is_virada[window_size:window_size+len(janelas)],
                        epocas=args.epocas,
                        taxa_aprendizado=1e-3,
                        paciencia=args.epocas,  # sem early stopping
                        validacao_split=0.0,
                        sample_weight=sample_weight,
                        verbose=1,
                    )
                    filepath = salvar_modelo_neural(modelo, args.modelo, seed, output_dir)
                    meta_extra = {
                        "variante": variante,
                        "window_size": window_size,
                        "alpha": alpha if args.modelo == "M3-V" else None,
                    }
                elif efetivo == "M4":
                    modelo = SeqPLModel(window_size=window_size)
                    modelo.treinar(
                        dados=todos_dados[window_size:],
                        janelas=janelas,
                        alvos_virada=is_virada[window_size:window_size+len(janelas)],
                        epocas=args.epocas,
                        taxa_aprendizado=1e-3,
                        paciencia=args.epocas,
                        sample_weight=sample_weight,
                        verbose=1,
                    )
                    filepath = salvar_modelo_neural(modelo, args.modelo, seed, output_dir)
                    meta_extra = {"window_size": window_size}
                else:
                    raise SystemExit(f"Modelo final não suportado: {args.modelo}")
                n_vir = int(np.sum(is_virada == 1))
                total = float(np.sum(np.where(is_virada == 1, 1.0, alpha)))
                meta = {
                    "finalidade": "final",
                    "modelo": args.modelo,
                    "modelo_efetivo": efetivo,
                    "ultimo_concurso_treino": int(concursos.max()),
                    "ultimo_concurso_validacao": None,
                    "seed": seed,
                    "epoca_escolhida": args.epocas,
                    "hash_dataset": dados["hash_dataset"],
                    "commit": _commit,
                    "n_viradas_treino": n_vir,
                    "participacao_efetiva_viradas": float(n_vir * 1.0 / total) if total > 0 else 0.0,
                }
                meta.update(meta_extra)
                filepath.with_suffix(filepath.suffix + ".meta.json").write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                print(f"  Salvado: {filepath}")
            else:
                raise SystemExit(f"Modo final não suportado para {args.modelo}")

    # Salvar resultados do walk-forward em JSON (somente no modo walk-forward)
    if args.modo == "walk-forward":
        resultados = {
            "modelo_nome": resultado_wf.modelo_nome,
            "variacao": resultado_wf.variacao,
            "n_folds": resultado_wf.n_folds,
            "perda_media": resultado_wf.perda_media,
            "perda_desvio": resultado_wf.perda_desvio,
            "seeds_usadas": resultado_wf.seeds_usadas,
            "epocas": args.epocas,
            "window_size": args.window_size,
            "hash_dataset": dados["hash_dataset"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "commit": _commit,
            "folds": [
                {
                    "virada_ano": f.virada_ano,
                    "concurso_alvo": f.concurso_alvo,
                    "n_treino": f.n_treino,
                    "n_teste": f.n_teste,
                    "loss": f.loss,
                    "seed": f.seed,
                    "epocas_executadas": f.epocas_executadas,
                    "melhor_epoca": f.melhor_epoca,
                    "ultimo_concurso_treino": f.ultimo_concurso_treino,
                    "ultimo_concurso_validacao": f.ultimo_concurso_validacao,
                    "hash_dataset": f.hash_dataset,
                    "commit": f.commit,
                    "alpha": f.alpha,
                    "n_viradas_treino": f.n_viradas_treino,
                    "participacao_efetiva_viradas": f.participacao_efetiva_viradas,
                    "n_efetivo": f.n_efetivo,
                }
                for f in resultado_wf.fold_results
            ],
        }

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        resultados_file = resultados_dir / f"{args.modelo}_{timestamp}.json"
        with open(resultados_file, "w", encoding="utf-8") as f:
            json.dump(resultados, f, indent=2, ensure_ascii=False)
        print(f"Resultados salvos em: {resultados_file}")

    print()
    print("Treino concluído com sucesso!")
    return 0


def _preparar_dados_sanidade() -> dict:
    """Preparar dados mínimos para testes de sanidade sem TensorFlow.

    Importa tardio para evitar bloqueio TF. Retorna dados sintéticos ou
    carregados do dataset processado se disponível.
    """
    from lstm_virada.evaluation import (
        testar_rotulos_permutados,
        testar_entradas_aleatorias,
        testar_paridade_k,
        testar_normalizacao,
        ResultadoTesteA,
        PlanoTesteA,
        executar_teste_a,
    )
    from lstm_virada.splits import TesteASplitter
    from lstm_virada.data import carregar_dataset_processado

    # Carregar dataset processado congelado (sem regenerar)
    csv_processado = Path("data/processed/dataset_megasena_virada_processed.csv")
    df, _hash_dataset = carregar_dataset_processado(csv_processado)
    df = df.sort_values("concurso").reset_index(drop=True)

    # Montar plano de teste A usando modelos sintéticos (sem TensorFlow)
    from lstm_virada.evaluation import montar_plano_teste_a

    plano = montar_plano_teste_a(df, window_size=20, exigir_referencia=False)

    # Usar modelos sintéticos que não requerem TensorFlow
    # (idênticos aos usados nos testes unitários; evita import de resolver_modelo)
    import numpy as np

    class _ModeloSintetico:
        """Modelo sintético que obeya o contrato AvaliacaoModelo."""

        def __init__(self, nome: str, log_p_mean: float) -> None:
            self.nome = nome
            self.tipo = "probabilistico"
            self.artefato_hash = None
            self.log_p = tuple(np.full(300, log_p_mean, dtype=np.float64))
            self.acertos = None

    modelos: dict[str, object] = {
        "M1": _ModeloSintetico("M1", -5.0),
        "B0": _ModeloSintetico("B0", -np.log(50_063_860)),  # log-uniforme
    }

    from lstm_virada.evaluation import ResultadoTesteA

    resultado = ResultadoTesteA(plano=plano, modelos=modelos)  # type: ignore[arg-type]

    return {
        "df": df,
        "resultado": resultado,
        "plano": plano,
        "splitter_class": TesteASplitter,
    }


def executar_teste_sanidade_individual(nome_teste: str) -> dict:
    """Executar um teste de sanidade individual.

    Args:
        nome_teste: nome do teste ("rotulos-permutados", "entradas-aleatorias",
                    "sentinela-vazamento", "paridade-k", "normalizacao")

    Returns:
        dicionário com "sucesso", "veredito_global" e detalhes
    """
    from lstm_virada.evaluation import (
        testar_rotulos_permutados,
        testar_entradas_aleatorias,
        testar_sentinela_vazamento,
        testar_paridade_k,
        testar_normalizacao,
        executar_testes_sanidade,
        ResultadoTesteA,
        PlanoTesteA,
    )
    from lstm_virada.splits import TesteASplitter
    from pathlib import Path
    import numpy as np
    import pandas as pd

    preparacao = _preparar_dados_sanidade()
    df = preparacao["df"]
    resultado = preparacao["resultado"]
    splitter_class = preparacao["splitter_class"]

    # Mapear nome do teste para função
    testes_map = {
        "rotulos-permutados": testar_rotulos_permutados,
        "entradas-aleatorias": testar_entradas_aleatorias,
        "sentinela-vazamento": testar_sentinela_vazamento,
        "paridade-k": testar_paridade_k,
        "normalizacao": testar_normalizacao,
    }

    if nome_teste not in testes_map:
        return {
            "sucesso": False,
            "veredito_global": "erro operacional",
            "detalhes": [f"Teste desconhecido: {nome_teste}"],
        }

    funcao_teste = testes_map[nome_teste]

    # Preparar argumentos baseado no teste
    if nome_teste == "sentinela-vazamento":
        # Requer df e splitter_class
        teste_resultado = funcao_teste(df, splitter_class)
    else:
        # Requer ResultadoTesteA
        teste_resultado = funcao_teste(resultado)

    # Determinar veredito global baseado no resultado do teste individual
    if teste_resultado["sucesso"]:
        veredito_global = "passado"
        codigo_saida = 0
    else:
        # Verificar se é vazamento ou erro operacional
        detalhes = teste_resultado.get("detalhes", [])
        tem_vazamento = any("vazamento" in str(d).lower() or "Vazamento" in str(d) for d in detalhes)

        if tem_vazamento:
            veredito_global = "erro_vazamento"
            codigo_saida = 2
        else:
            # Verificar se tem detalhes de atenção
            if detalhes and any("aten" in str(d).lower() for d in detalhes):
                veredito_global = "atenção"
                codigo_saida = 1
            else:
                veredito_global = "erro operacional"
                codigo_saida = 3

    return {
        "sucesso": teste_resultado["sucesso"],
        "veredito_global": veredito_global,
        "codigo_saida": codigo_saida,
        "detalhes": teste_resultado.get("detalhes", []),
    }


def executar_testes_sanidade_conjunta() -> dict:
    """Executar os 5 testes de sanidade em conjunto (funcionalidade existente).

    Returns:
        dicionário com resultados de cada teste e veredito global
    """
    from lstm_virada.evaluation import (
        testar_rotulos_permutados,
        testar_entradas_aleatorias,
        testar_sentinela_vazamento,
        testar_paridade_k,
        testar_normalizacao,
        executar_testes_sanidade,
        executar_teste_a,
        ResultadoTesteA,
        PlanoTesteA,
    )
    from lstm_virada.splits import TesteASplitter

    preparacao = _preparar_dados_sanidade()
    df = preparacao["df"]
    resultado = preparacao["resultado"]
    splitter_class = preparacao["splitter_class"]

    # Executar todos os testes usando a função oficial
    resultado_completo = executar_testes_sanidade(
        resultado=resultado,
        df=df,
        splitter_class=splitter_class,
        window_size=20,
    )

    # Converter para dicionário de resultados por teste
    resultados = {}
    for nome, res in resultado_completo["resultados"].items():
        resultados[nome] = {
            "sucesso": res["sucesso"],
            "detalhes": res.get("detalhes", []),
        }

    return resultados


if __name__ == "__main__":
    sys.exit(main())
