import { useEffect, useMemo, useState } from "react";
import {
  type DistributionArtifact,
  generateGames,
  gamesToCsv,
  formatGame,
} from "./lib/sampler";

const MODEL_URL = "/model/m3v_distribution_3080_3099.json";

export default function App() {
  const [artifact, setArtifact] = useState<DistributionArtifact | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [count, setCount] = useState(6);
  const [seedInput, setSeedInput] = useState("");
  const [games, setGames] = useState<number[][]>([]);
  const [seedUsed, setSeedUsed] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState("");

  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const res = await fetch(MODEL_URL, { cache: "no-store" });
        if (!res.ok) throw new Error(`Falha ao carregar artefato (${res.status}).`);
        const data = (await res.json()) as DistributionArtifact;
        if (!alive) return;
        if (!data?.P || data.positions !== 6 || data.classes !== 60) {
          throw new Error("Artefato de distribuição inválido.");
        }
        setArtifact(data);
      } catch (e: any) {
        if (!alive) return;
        setError(e?.message || "Erro ao carregar artefato.");
      } finally {
        if (alive) setLoading(false);
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  const meta = useMemo(() => {
    if (!artifact) return null;
    return {
      model: artifact.model,
      seedUsed: seedUsed ?? 0,
      window: `${artifact.window_start}-${artifact.window_end}`,
      checkpointSha256: artifact.checkpoint_sha256,
    };
  }, [artifact, seedUsed]);

  function onGenerate() {
    if (!artifact) return;
    setBusy(true);
    setCopied("");
    setError(null);
    try {
      const seed = seedInput.trim() === "" ? null : Number(seedInput.trim());
      if (seedInput.trim() !== "" && (!Number.isFinite(seed) || !Number.isInteger(seed))) {
        throw new Error("Seed deve ser um número inteiro (ou vazia para aleatória).");
      }
      const out = generateGames(artifact.P, count, seed);
      setGames(out.games);
      setSeedUsed(out.seedUsed);
      if (out.saturated) {
        setError("Não foi possível gerar toda a quantidade com a diversidade solicitada. Tente menos jogos.");
      }
    } catch (e: any) {
      setError(e?.message || "Erro ao gerar jogos.");
    } finally {
      setBusy(false);
    }
  }

  async function copyText(text: string, label: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(label);
      setTimeout(() => setCopied(""), 1500);
    } catch {
      setCopied("Não foi possível copiar.");
    }
  }

  function exportCsv() {
    if (!artifact || games.length === 0 || !meta) return;
    const csv = gamesToCsv(games, meta);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `jogos-m3v-${seedUsed ?? "seed"}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="page">
      <header className="hero">
        <p className="eyebrow">Projeto experimental independente</p>
        <h1>Gerador Mega da Virada</h1>
        <p className="subtitle">
          Combinações geradas por amostragem probabilística a partir da distribuição da LSTM M3-V (treinada).
          <span className="muted"> Sem vantagem demonstrada sobre jogos aleatórios.</span>
        </p>
      </header>

      <main className="card">
        <div className="controls">
          <label className="field">
            <span>Quantidade de jogos</span>
            <input
              type="number"
              min={1}
              max={50}
              value={count}
              onChange={(e) => setCount(Math.max(1, Math.min(50, Number(e.target.value) || 1)))}
              aria-label="Quantidade de jogos"
            />
          </label>

          <details className="advanced">
            <summary>Opções avançadas</summary>
            <label className="field">
              <span>Seed (opcional, inteiro)</span>
              <input
                type="text"
                inputMode="numeric"
                placeholder="vazia = aleatória"
                value={seedInput}
                onChange={(e) => setSeedInput(e.target.value)}
                aria-label="Seed opcional"
              />
            </label>
            <p className="hint">Mesma seed + mesma versão = mesmo resultado (PRNG do navegador, não do NumPy).</p>
          </details>

          <div className="actions">
            <button className="primary" onClick={onGenerate} disabled={loading || busy || !artifact}>
              {busy ? "Gerando..." : "Gerar jogos"}
            </button>
            <button className="secondary" onClick={() => games.length && copyText(games.map((g, i) => `Jogo ${i + 1}: ${formatGame(g)}`).join("\n"), "Todos copiados")} disabled={games.length === 0}>
              Copiar todos
            </button>
            <button className="secondary" onClick={exportCsv} disabled={games.length === 0}>
              Exportar CSV
            </button>
          </div>
        </div>

        {loading && <p className="status" role="status">Carregando distribuição do modelo…</p>}
        {error && <p className="error" role="alert">{error}</p>}
        {copied && <p className="status" role="status">{copied}</p>}

        {games.length > 0 && (
          <section className="results" aria-label="Jogos gerados">
            <div className="results-head">
              <h2>Seus jogos</h2>
              <p className="muted">Seed usada: {seedUsed}</p>
            </div>
            <div className="games">
              {games.map((g, i) => (
                <div className="game-row" key={i}>
                  <div className="game-label">Jogo {i + 1}</div>
                  <div className="balls" aria-label={`Jogo ${i + 1}: ${formatGame(g)}`}>
                    {g.map((n) => (
                      <span className="ball" key={n}>{String(n).padStart(2, "0")}</span>
                    ))}
                  </div>
                  <button className="ghost" onClick={() => copyText(formatGame(g), `Jogo ${i + 1} copiado`)} aria-label={`Copiar jogo ${i + 1}`}>
                    Copiar
                  </button>
                </div>
              ))}
            </div>
          </section>
        )}
      </main>

      <section className="card info">
        <h2>Como funciona</h2>
        <ul>
          <li>O modelo M3-V (LSTM) foi treinado com dados históricos (1–3074), com ponderação 20:1 para a Mega da Virada.</li>
          <li>A geração usa uma <strong>distribuição probabilística produzida previamente</strong> pela LSTM treinada (janela 3080–3099, alvo 3100), com amostragem dinâmica no navegador.</li>
          <li>Novas combinações não exigem treinamento. Os resultados não constituem previsão garantida.</li>
        </ul>
        <p className="disclaimer">
          Projeto experimental independente. Não há evidência de vantagem preditiva sobre jogos aleatórios. Não afiliado à Caixa.
        </p>
        {artifact && (
          <p className="meta muted">
            Modelo: {artifact.model} ({artifact.model_effective}) · Janela: {artifact.window_start}–{artifact.window_end} · Checkpoint: {artifact.checkpoint_sha256.slice(0, 12)}…
          </p>
        )}
      </section>

      <footer className="footer muted">
        <span>Gerador M3-V — amostragem local no navegador.</span>
      </footer>
    </div>
  );
}
