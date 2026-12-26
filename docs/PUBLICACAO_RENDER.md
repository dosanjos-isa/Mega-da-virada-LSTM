# Publicação (Render) e Rollback

## Render (Static Site)
- Service Type: Static Site
- Root Directory: `public_app`
- Build Command: `npm ci && npm run build`
- Publish Directory: `dist`
- Blueprint: `render.yaml`

## Pré-requisitos
- `public_app/package-lock.json` versionado.
- `public_app/public/model/m3v_distribution_3080_3099.json` presente.

## Validação local antes de publicar
```bash
cd public_app
npm ci
npm run test
npm run build
npx vite preview --host 127.0.0.1 --port 4173
```
Ou servir `dist/` por HTTP estático.

## Rollback
- Reverter para commit anterior (git revert/novo deploy do commit anterior). Não force-push.
- Artefato de modelo é arquivo estático versionado; rollback = redeploy do commit anterior.

## Segurança/publicação
- Publicar apenas `public_app/dist` (ou via Render a partir de `public_app`).
- Não publicar `.venv*`, `data/raw` bruto desnecessário, checkpoints, logs, `artifacts/prospectivo_2026`.
- Revisar histórico Git antes de tornar repo público (pode conter artefatos grandes/histórico científico).
