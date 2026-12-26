"""UI web local para o gerador dinâmico Mega-Sena/Virada.

Uso:
  python scripts/web_generate.py
Abre http://127.0.0.1:8765
"""
from __future__ import annotations

import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

MODELOS = [
    ("uniforme", "Uniforme (controle aleatório)"),
    ("m1-v", "M1-V (Plackett-Luce ponderado por Virada) — checkpoint definitivo"),
    ("m3-v", "M3-V (LSTM ponderada por Virada) — checkpoint definitivo"),
    ("m1", "M1 (Plackett-Luce) — sem checkpoint padrão"),
    ("m3", "M3 (LSTM) — indisponível sem checkpoint"),
]

HTML = """<!doctype html>
<html lang="pt-br"><head><meta charset="utf-8"><title>Gerador Mega-Sena / Virada</title>
<style>
body{font-family:Arial,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;line-height:1.4}
label{display:block;margin:.6rem 0} input,select{padding:.35rem}
button{padding:.5rem 1rem;margin-top:.5rem}
pre{background:#f6f6f6;padding:1rem;overflow:auto}
table{border-collapse:collapse;margin-top:.5rem}
td,th{border:1px solid #ccc;padding:.35rem .5rem;text-align:center}
.warn{background:#fff8e1;border:1px solid #f0d77a;padding:.75rem;margin:1rem 0}
.muted{color:#555}
</style></head><body>
<h1>Gerador Probabilístico (Mega-Sena / Virada)</h1>
<div class="warn"><strong>Aviso:</strong> Sem vantagem demonstrada sobre jogos aleatórios. Uso experimental/probabilístico.</div>
<form method="get" action="/generate">
  <label>Modelo
    <select name="model">
      __OPTIONS__
    </select>
  </label>
  <label>Quantidade de jogos <input name="games" type="number" value="__GAMES__" min="1" max="200"></label>
  <label>Seed (opcional, vazio = aleatória) <input name="seed" type="text" value="__SEED__" placeholder="ex.: 42"></label>
  <button type="submit">Gerar jogos</button>
</form>
<p class="muted">Cada clique gera uma nova amostragem probabilística (sem retreinar). Modelos neurais usam a janela de inferência 3080-3099 (alvo 3100, Virada=1), conforme E-006.</p>
__RESULT__
</body></html>"""


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            self._html(self._render())
            return
        if u.path == "/generate":
            q = parse_qs(u.query)
            model = q.get("model", ["uniforme"])[0]
            games = q.get("games", ["10"])[0]
            seed = q.get("seed", [""])[0].strip()
            self._handle_generate(model, games, seed)
            return
        self.send_error(404)

    def _handle_generate(self, model: str, games: str, seed: str) -> None:
        cmd = [
            PY,
            str(ROOT / "generate.py"),
            "--model",
            model,
            "--games",
            games,
            "--output-dir",
            str(ROOT / "artifacts" / "generations"),
            "--formats",
            "json,csv",
        ]
        if seed:
            cmd += ["--seed", seed]
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        dt = time.time() - t0
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")

        games_rows: list[list[int]] = []
        for line in (proc.stdout or "").splitlines():
            line = line.strip()
            if line.lower().startswith("jogo ") and ":" in line:
                try:
                    nums = [int(x) for x in line.split(":", 1)[1].strip().split()]
                    if len(nums) == 6:
                        games_rows.append(nums)
                except Exception:
                    pass

        json_path = csv_path = None
        meta: dict[str, str] = {}
        for line in (proc.stdout or "").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
            if line.startswith("Arquivo JSON:"):
                json_path = line.split(":", 1)[1].strip()
            if line.startswith("Arquivo CSV:"):
                csv_path = line.split(":", 1)[1].strip()

        parts: list[str] = []
        parts.append("<h2>Resultado</h2>")
        parts.append(
            f"<p><strong>Modelo:</strong> {_esc(meta.get('Modelo', model))}"
            f" | <strong>Seed:</strong> {_esc(meta.get('Seed', seed or '(aleatória)'))}"
            f" | <strong>Tempo:</strong> {dt:.2f}s</p>"
        )
        if meta.get("Checkpoint"):
            parts.append(f"<p><strong>Checkpoint:</strong> {_esc(meta.get('Checkpoint', ''))}</p>")
        janela = meta.get("Janela de inferência") or meta.get("Janela de infer?ncia")
        if janela:
            parts.append(f"<p><strong>Janela de inferência:</strong> {_esc(janela)}</p>")
        hcsv = meta.get("SHA-256 inferência CSV") or meta.get("SHA-256 infer?ncia CSV")
        if hcsv:
            parts.append(f"<p><strong>SHA-256 CSV inferência:</strong> <code>{_esc(hcsv)}</code></p>")

        if games_rows:
            parts.append("<table><tr><th>Jogo</th><th>D1</th><th>D2</th><th>D3</th><th>D4</th><th>D5</th><th>D6</th></tr>")
            for i, g in enumerate(games_rows, 1):
                tds = "".join(f"<td>{int(n):02d}</td>" for n in g)
                parts.append(f"<tr><td>{i}</td>{tds}</tr>")
            parts.append("</table>")

        if json_path or csv_path:
            exp = "<p><strong>Exportação:</strong> "
            if json_path:
                exp += f"JSON: <code>{_esc(json_path)}</code> "
            if csv_path:
                exp += f"| CSV: <code>{_esc(csv_path)}</code>"
            exp += "</p>"
            parts.append(exp)

        if proc.returncode != 0:
            parts.append(f"<p style='color:#a00'><strong>Erro (exit {proc.returncode}).</strong></p>")
        parts.append(f"<h3>Saída</h3><pre>{_esc(out)}</pre>")
        self._html(self._render(model=model, games=games, seed=seed, result="\n".join(parts)))

    def _render(self, model: str = "m3-v", games: str = "10", seed: str = "", result: str = "") -> str:
        opts = []
        for val, label in MODELOS:
            sel = " selected" if val == model else ""
            opts.append(f'<option value="{val}"{sel}>{_esc(label)}</option>')
        return (
            HTML.replace("__OPTIONS__", "\n      ".join(opts))
            .replace("__GAMES__", _esc(str(games)))
            .replace("__SEED__", _esc(seed))
            .replace("__RESULT__", result)
        )

    def _html(self, body: str) -> None:
        b = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def main() -> None:
    port = 8765
    server = HTTPServer(("127.0.0.1", port), Handler)
    print(f"Gerador web local em http://127.0.0.1:{port}")
    print("Ctrl+C para parar.")
    server.serve_forever()


if __name__ == "__main__":
    main()
