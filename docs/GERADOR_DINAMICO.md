# Gerador Dinâmico (reutilizável)

Este modo gera jogos sob demanda a partir de modelos treinados/carregados, sem re-treinar na inferência.

## Separação de modos

- **Prospectivo (congelado)**: `artifacts/prospectivo_2026/` — geração única, rastreável (seed 42, M1-V). **Não alterar.**
- **Dinâmico**: `generate.py` / `scripts/web_generate.py` — gera novas combinações a cada execução; por padrão usa seed aleatória.

## Modelos

- `uniform` (M0/B0): controle aleatório uniforme.
- `m1-v`: Plackett-Luce com peso 20 para concursos da Virada (`alpha=0.05` para regulares). Checkpoint padrão: `artifacts/prospectivo_2026/final/M1-V_seed0_20261226_013911.json`.
- `m3-v`: LSTM/posicional ponderada pela Virada (variante M5-SET, `alpha=0.05` regulares / 1.0 Virada), treinada com protocolo E-006. Checkpoint padrão: `artifacts/lstm_m3v/final/M3-V_seed0.weights.h5` (SHA-256 `4cec2177e6fd0150f46e9f15834eb44fd192de5b52d35942b0994f4e84b8460d`).
- `m1` / `m3`: exigem `--checkpoint` explícito (sem fallback silencioso).

**Sem evidência de vantagem sobre jogos aleatórios.** O walk-forward M3-V não demonstrou vantagem média sobre o acaso (resultado descritivo registrado no log de treino).

## CLI

```bash
python generate.py --model uniform --games 10
python generate.py --model m1-v --games 10 --seed 42
python generate.py --model m3-v --games 10
python generate.py --model m3-v --games 10 --seed 42
```

Opções principais:
- `--model`: `uniform`, `m1-v`, `m3-v` (ou aliases; `m1`/`m3` requerem checkpoint)
- `--games`: quantidade de jogos (padrão 10)
- `--seed`: seed explícita (padrão: aleatória)
- `--checkpoint`: caminho do checkpoint (opcional para M1-V/M3-V, obrigatório para M1/M3)
- `--output-dir`: diretório de saída (padrão `artifacts/generations`)
- `--formats`: `json,csv` (padrão ambos)

Saída: JSON + CSV com metadados (modelo, checkpoint, hash dataset/config, seed, timestamp, janela/hash_inferencia_csv quando neural).

## Janela de inferência (LSTM)

Modelos neurais (M3/M3-V/M4/M5-*) usam janela validada de 20 concursos: **3080–3099** (alvo 3100, Virada=1), construída por `src/lstm_virada/inferencia.py` a partir de:
- `data/processed/dataset_megasena_virada_processed.csv` (congelado, 1–3074)
- `data/inferencia/sorteios_3075_3099.csv` (somente inferência; SHA-256 registrado no JSON/CSV)

Treino/walk-forward/sanidades permanecem no dataset congelado 1–3074.

## UI web local

```bash
python scripts/web_generate.py
# abre http://127.0.0.1:8765
```

Ou no Windows: duplo clique em `iniciar_gerador.bat`.

## Observações

- Geração probabilística; não determinística.
- Sem treino durante inferência.
- Não substitui os jogos congelados em `artifacts/prospectivo_2026/`.
- Não há evidência de vantagem sobre o acaso.
