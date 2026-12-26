# Governança e Limpeza

## Backup
- Bundle git + snapshot em `C:\Users\Matheus Pinheiro\AppData\Local\MegaViradaLSTM_backups\release1_round2_20261226_120500\` (fora do OneDrive/Temp).
- Conteúdo: `repo.bundle` (complete history), `git_status.txt`, `git_diff.patch`, cópias de `artifacts/prospectivo_2026`, `artifacts/lstm_m3v`, `data`, `spec`, `docs`, `public_app/public/model`, `manifest_sha256.txt`.
- Restauração git: `git clone repo.bundle <dir>`. Restauração de worktree: aplicar `git_diff.patch` e copiar snapshot.

## Classificação (resumo)
- **KEEP-PUBLIC:** `public_app/`, `render.yaml`, `scripts/export_m3v_distribution.py`, `MODEL_CARD.md`, docs de arquitetura/publicação.
- **KEEP-RESEARCH:** `src/`, `scripts/` (treino/geração), `spec/`, `tests/`, `data/`, `artifacts/prospectivo_2026/`, `artifacts/lstm_m3v/`, `generate.py`.
- **ARCHIVE (histórico, não ativo):** `O_QUE_FOI_FEITO.md`, relatórios Unit3/diagnósticos (não rastreados), logs antigos.
- **REMOVE-SAFE (executado):** caches `__pycache__/.pytest_cache/.ruff_cache`, `public_app/tsconfig.tsbuildinfo`, outputs temporários `pytest_* eval_test_* test_results.txt run_treino_diff.txt`.
- **UNKNOWN (preservado):** `Unit3_Finalization_Report.txt`, `requirements-baseline.txt`, `scripts/diagnostics/`, docs não rastreados antigos, `.venv-*`/`python311` (ambientes locais; recriáveis mas não removidos sem confirmação).

## Política
- Não apagar `data/raw`, `data/processed`, `artifacts/prospectivo_2026`, checkpoint M3-V.
- Remoção somente com backup validado e classificação.
- Não usar `git clean -fdx`.
