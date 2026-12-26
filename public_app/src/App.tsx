import { useEffect, useState } from "react";
import { type DistributionArtifact, generateGames, formatGame } from "./lib/sampler";

const MODEL_URL = "/model/m3v_distribution_3080_3099.json";
const QUICK = [1, 5, 10, 20];

export default function App() {
  const [artifact, setArtifact] = useState<DistributionArtifact | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [count, setCount] = useState(5);
  const [custom, setCustom] = useState(false);
  const [games, setGames] = useState<number[][]>([]);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState("");

  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const res = await fetch(MODEL_URL, { cache: "no-store" });
        if (!res.ok) throw new Error(`Não foi possível carregar o gerador (${res.status}).`);
        const data = (await res.json()) as DistributionArtifact;
        if (!alive) return;
        if (!data?.P || data.positions !== 6 || data.classes !== 60) {
          throw new Error("Arquivo do gerador inválido.");
        }
        setArtifact(data);
      } catch (e: any) {
        if (!alive) return;
        setError(e?.message || "Erro ao carregar o gerador.");
      } finally {
        if (alive) setLoading(false);
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  function onGenerate() {
    if (!artifact) return;
    setBusy(true);
    setCopied("");
    setError(null);
    try {
      const n = Math.max(1, Math.min(50, Math.trunc(Number(count) || 1)));
      setCount(n);
      const out = generateGames(artifact.P, n); // seed aleatória interna
      setGames(out.games);
      if (out.saturated) {
        setError("Não foi possível gerar todos os jogos pedidos. Tente uma quantidade menor.");
      }
    } catch (e: any) {
      setError(e?.message || "Não foi possível gerar os jogos.");
    } finally {
      setBusy(false);
    }
  }

  async function copyText(text: string, label: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(label);
      setTimeout(() => setCopied(""), 1800);
    } catch {
      // fallback
      try {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        setCopied(label);
        setTimeout(() => setCopied(""), 1800);
      } catch {
        setCopied("Não foi possível copiar.");
      }
    }
  }

  function allGamesText() {
    const lines = ["🍀 Mega da Virada", ""];
    games.forEach((g, i) => {
      const n = String(i + 1).padStart(2, "0");
      lines.push(`Jogo ${n}: ${g.map((x) => String(x).padStart(2, "0")).join(" - ")}`);
    });
    return lines.join("\n");
  }

  function pickQuick(n: number) {
    setCustom(false);
    setCount(n);
  }

  return (
    <div className="page">
      <header className="hero">
        <p className="eyebrow">Boa sorte 🍀</p>
        <h1>Mega da Virada</h1>
        <p className="subtitle">Gerador de jogos com inteligência artificial</p>
      </header>

      <main className="card main-card">
        <div className="section-block">
          <p className="question">Quantos jogos você quer gerar?</p>
          <div className="quick-picks" aria-label="Opções de quantidade">
            {QUICK.map((n) => (
              <button
                key={n}
                type="button"
                className={`pick ${!custom && count === n ? "active" : ""}`}
                onClick={() => pickQuick(n)}
                aria-pressed={!custom && count === n}
              >
                {n} {n === 1 ? "jogo" : "jogos"}
              </button>
            ))}
            <button
              type="button"
              className={`pick ${custom ? "active" : ""}`}
              onClick={() => setCustom(true)}
              aria-pressed={custom}
            >
              Outra quantidade
            </button>
          </div>

          {custom && (
            <label className="field custom-field">
              <span>Quantidade (1 a 50)</span>
              <input
                type="number"
                min={1}
                max={50}
                value={count}
                onChange={(e) => setCount(Math.max(1, Math.min(50, Number(e.target.value) || 1)))}
                aria-label="Quantidade de jogos"
              />
            </label>
          )}
        </div>

        <div className="actions-main">
          <button className="primary" onClick={onGenerate} disabled={loading || busy || !artifact}>
            {busy ? "Gerando..." : games.length > 0 ? "Gerar novamente" : "Gerar jogos"}
          </button>
        </div>

        {loading && <p className="status" role="status">Carregando gerador…</p>}
        {error && <p className="error" role="alert">{error}</p>}
        {copied && <p className="status success" role="status">{copied}</p>}

        {games.length > 0 && (
          <section className="results" aria-label="Jogos gerados">
            <div className="results-head">
              <h2>Seus jogos</h2>
              <button className="secondary small" onClick={() => copyText(allGamesText(), "Jogos copiados!")}>
                Copiar todos os jogos
              </button>
            </div>

            <div className="games">
              {games.map((g, i) => (
                <div className="game-row" key={i}>
                  <div className="game-label">Jogo {String(i + 1).padStart(2, "0")}</div>
                  <div className="balls" aria-label={`Jogo ${i + 1}: ${formatGame(g)}`}>
                    {g.map((n) => (
                      <span className="ball" key={`${i}-${n}`}>{String(n).padStart(2, "0")}</span>
                    ))}
                  </div>
                  <button
                    className="ghost"
                    onClick={() => copyText(`Jogo ${String(i + 1).padStart(2, "0")}: ${g.map((x) => String(x).padStart(2, "0")).join(" - ")}`, "Jogo copiado!")}
                    aria-label={`Copiar jogo ${i + 1}`}
                  >
                    Copiar
                  </button>
                </div>
              ))}
            </div>
          </section>
        )}
      </main>

      <section className="card info">
        <details className="how">
          <summary>Como funciona a inteligência artificial?</summary>
          <div className="how-body">
            <h3>O que é uma LSTM?</h3>
            <p>
              Uma LSTM é um tipo de rede neural capaz de analisar sequências de informações e aprender relações entre dados ao longo do tempo.
              Neste projeto, ela foi utilizada para analisar o histórico dos sorteios da Mega-Sena.
            </p>

            <h3>Como o modelo foi treinado?</h3>
            <p>
              A inteligência artificial foi treinada com o histórico de 3.074 concursos da Mega-Sena, incluindo 17 edições da Mega da Virada.
              Durante o treinamento, o modelo analisou sequências de 20 concursos anteriores e deu peso maior para as edições da Mega da Virada.
              O treinamento foi realizado com uma placa de vídeo NVIDIA RTX 4050.
            </p>

            <h3>Como os jogos são gerados?</h3>
            <p>
              Após o treinamento, a rede neural produziu uma distribuição de probabilidades usada pelo gerador.
              Sempre que você toca em “Gerar jogos”, o sistema faz uma nova seleção aleatória baseada nessa distribuição,
              formando combinações de seis dezenas diferentes.
            </p>

            <h3>A inteligência artificial consegue prever o resultado?</h3>
            <p>
              Não há evidência de que o modelo consiga prever os números sorteados ou aumentar as chances de ganhar.
              Os testes feitos com dados históricos não mostraram vantagem sobre a geração aleatória comum.
              Este projeto tem finalidade experimental e educativa.
            </p>

            <p className="disclaimer">
              Projeto experimental independente. Não há garantia de prêmio e não há vínculo com a Caixa.
            </p>
          </div>
        </details>
      </section>

      <footer className="footer muted">
        <span>Feito para gerar jogos de forma simples e rápida.</span>
      </footer>
    </div>
  );
}
