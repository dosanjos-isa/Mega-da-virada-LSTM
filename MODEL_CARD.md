# Model Card — M3-V (Mega da Virada)

## Identidade
- **Modelo:** M3-V (ponderado por Virada)
- **Arquitetura efetiva:** LSTM de múltiplas cabeças, variante M5-SET (implementação `LSTMSeisCabecas`).
- **Checkpoint definitivo:** `artifacts/lstm_m3v/final/M3-V_seed0.weights.h5`
- **SHA-256 checkpoint:** `4cec2177e6fd0150f46e9f15834eb44fd192de5b52d35942b0994f4e84b8460d`
- **Metadados:** `artifacts/lstm_m3v/final/M3-V_seed0.weights.h5.meta.json`

## Dados e janela
- **Treino:** dataset congelado `data/processed/dataset_megasena_virada_processed.csv` (concursos 1–3074, hash `d040c0d0...`).
- **Ponderação:** Virada = 1.0, regular = 0.05 (20:1), normalizado para média 1 no treino. Validação/avaliação sem peso.
- **Janela de inferência (produção pública):** concursos 3080–3099, alvo 3100, `is_virada=1`. Fonte: `data/inferencia/sorteios_3075_3099.csv` (hash `9791fdd0...`).
- **Distribuição exportada:** `public_app/public/model/m3v_distribution_3080_3099.json` (P 6x60; `payload_sha256_canonical=d312036d...`).

## Treinamento/validação (resumo)
- Épocas selecionadas: 1 (mediana do protocolo walk-forward).
- Walk-forward: 110 ajustes (11 anos × 10 seeds).
- Sanidades negativas: 40/40 aprovadas (0 vitórias).
- Vazamentos plantados: 3/3 detectados.
- Resultado walk-forward: diferença média para o acaso -0.0847; melhor que o acaso em 4/11 anos.

## Uso pretendido
- Geração probabilística de combinações (6 dezenas 1–60) para uso experimental/educacional.

## Uso inadequado
- Não usar como previsão garantida, aposta recomendada, ou sistema com vantagem comprovada.

## Limitações
- **Sem evidência de vantagem preditiva sobre jogos aleatórios.**
- Distribuição pública congelada para a janela 3080–3099 (inferência pré-computada); amostragem é dinâmica no navegador.
- PRNG do frontend (mulberry32) é reproduzível por seed na mesma versão, mas não idêntico ao NumPy.

## Rastreabilidade
- Commits: `e88eb90` (correções/E-006), `47de018` (integração), `9e10a03` (export versionado), `e4a8e99` (public_app).
- Spec: `spec/PROJECT_SPEC.md` (E-006).
