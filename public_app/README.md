# Public App — Mega da Virada (M3-V)

Aplicação estática (Render Static Site) que gera combinações por amostragem probabilística usando a distribuição pré-computada da LSTM M3-V.

## O que faz
- Carrega `public/model/m3v_distribution_3080_3099.json` (distribuição 6x60 exportada do checkpoint M3-V).
- Amostra jogos no navegador (sem backend/Python/GPU).
- Seed opcional (reprodutível na mesma versão do frontend; PRNG mulberry32, não NumPy).

## Limitação
Projeto experimental independente. **Sem evidência de vantagem preditiva sobre jogos aleatórios.** Não é produto oficial da Caixa.

## Rodar local
```bash
cd public_app
npm ci
npm run dev
```

## Build
```bash
npm run build
npm run preview
```

## Testes
```bash
npm run test
```

## Atualizar artefato do modelo
Regenerar a distribuição a partir do checkpoint definitivo (ambiente Python do repo) e copiar para `public/model/m3v_distribution_3080_3099.json`. Não retreinar.

## Render
- Root Directory: `public_app`
- Build Command: `npm ci && npm run build`
- Publish Directory: `dist` (ver `render.yaml`)
