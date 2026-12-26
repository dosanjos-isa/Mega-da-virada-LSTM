# Arquitetura

## Camadas

### 1) Científica (reprodução/histórico)
- `src/lstm_virada/` — código de dados, modelos (Plackett-Luce, LSTM/M5-SET), treino, avaliação, geração.
- `scripts/` — treino/geração/diagnósticos.
- `spec/PROJECT_SPEC.md` — metodologia e emendas (E-001..E-006).
- `tests/` — suíte Python.
- `data/raw`, `data/processed`, `data/inferencia` — dados congelados/inferência.
- `artifacts/prospectivo_2026/` — prospectivo congelado (não alterar).
- `artifacts/lstm_m3v/` — checkpoint M3-V e artefatos de treino (ignorados no git por regra de `artifacts/`).

### 2) Exportação (ponte ciência -> produto)
- `scripts/export_m3v_distribution.py` — carrega checkpoint definitivo, calcula P (6x60) para janela 3080–3099, valida SHA-256 e grava JSON.
- Saída: `artifacts/lstm_m3v/final/m3v_distribution_3080_3099.json` + cópia `public_app/public/model/m3v_distribution_3080_3099.json`.

### 3) Produto público (static site)
- `public_app/` — Vite + React + TS.
- `src/lib/sampler.ts` — port do DP backward sampling (Python `generation.py::_backward_sample`).
- `public/model/m3v_distribution_3080_3099.json` — distribuição congelada.
- Sem Python/TF/backend em runtime.

## Fluxo
Checkpoint M3-V + janela 3080-3099 -> `export_m3v_distribution.py` -> P(6x60) JSON -> navegador carrega JSON -> `sampler.ts` amostra jogos.

## Decisão chave
Inferência pré-computada (janela/alvo congelados) para permitir Render Static Site, mantendo amostragem dinâmica e fidelidade ao algoritmo DP.
