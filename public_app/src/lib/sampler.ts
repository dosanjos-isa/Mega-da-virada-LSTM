/**
 * Amostragem M3-V (M5-SET) — port fiel do algoritmo Python.
 * Fonte: src/lstm_virada/generation.py (_backward_sample + DP posicional).
 *
 * - PRNG: mulberry32 (seed uint32) para reprodutibilidade no frontend.
 * - Mesma seed + mesma versão + mesmo artefato => mesmo resultado.
 * - NÃO promete igualdade com o RNG do NumPy.
 */

export type PMatrix = number[][]; // shape [6][60]

export interface DistributionArtifact {
  schema_version: string;
  model: string;
  model_effective: string;
  checkpoint_sha256: string;
  dataset_hash: string;
  window_start: number;
  window_end: number;
  target_concurso: number;
  target_is_virada: number;
  inference_csv_sha256: string;
  window_size: number;
  positions: number;
  classes: number;
  P: PMatrix;
  artifact_sha256?: string;
}

export interface GameResult {
  dezenas: number[]; // 6 números 1..60, ordenados
}

export interface GenerationOutput {
  games: number[][];
  seedUsed: number;
  attempts: number;
  saturated: boolean;
}

// PRNG reproduzível (mulberry32). Retorna função que gera floats em [0, 1).
export function mulberry32(seed: number): () => number {
  let t = seed >>> 0;
  return function () {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), t | 1);
    r ^= r + Math.imul(r ^ (r >>> 7), r | 61);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

export function normalizeSeed(seed: number | undefined | null): number {
  if (seed === undefined || seed === null || Number.isNaN(seed)) {
    const g: any = globalThis as any;
    if (g.crypto && typeof g.crypto.getRandomValues === "function") {
      const a = new Uint32Array(1);
      g.crypto.getRandomValues(a);
      return a[0] >>> 0;
    }
    return (Math.floor(Math.random() * 2 ** 32) >>> 0);
  }
  if (!Number.isFinite(seed)) throw new Error("Seed inválida.");
  return (Math.trunc(seed) >>> 0);
}

function weightedChoiceIndices(indices: number[], probs: number[], rng: () => number): number {
  // probs devem somar ~1 e ter mesmo tamanho de indices
  const r = rng();
  let cum = 0;
  for (let i = 0; i < indices.length; i++) {
    cum += probs[i];
    if (r < cum) return indices[i];
  }
  return indices[indices.length - 1];
}

function weightedChoiceCount(n: number, probs: number[], rng: () => number): number {
  const r = rng();
  let cum = 0;
  for (let i = 0; i < n; i++) {
    cum += probs[i];
    if (r < cum) return i;
  }
  return n - 1;
}

export function validateP(P: PMatrix): void {
  if (!Array.isArray(P) || P.length !== 6) throw new Error("P deve ter 6 posições.");
  for (let j = 0; j < 6; j++) {
    const row = P[j];
    if (!Array.isArray(row) || row.length !== 60) throw new Error(`P[${j}] deve ter 60 classes.`);
    let sum = 0;
    for (let c = 0; c < 60; c++) {
      const v = row[c];
      if (typeof v !== "number" || !Number.isFinite(v) || v < 0) throw new Error(`P[${j}][${c}] inválido.`);
      sum += v;
    }
    if (!(sum > 0)) throw new Error(`P[${j}] soma zero.`);
  }
}

export function backwardSample(P: PMatrix, rng: () => number): number[] {
  const k = P.length; // 6
  const N = P[0].length; // 60

  // DP table F[j][c]
  const F: number[][] = Array.from({ length: k }, () => Array(N).fill(0));

  const maxC0 = N - k;
  for (let c = 0; c <= maxC0; c++) {
    F[0][c] = P[0][c];
  }

  for (let j = 1; j < k; j++) {
    const minC = j;
    const maxC = N - (k - j);
    let prefix = 0;
    for (let c = minC; c <= maxC; c++) {
      prefix += F[j - 1][c - 1];
      F[j][c] = P[j][c] * prefix;
    }
  }

  let Z = 0;
  for (let c = 0; c < N; c++) Z += F[k - 1][c];
  if (!(Z > 0)) throw new Error("Z calculado é zero; não é possível amostrar.");

  const lastProbs: number[] = [];
  const lastValid: number[] = [];
  for (let c = 0; c < N; c++) {
    const p = F[k - 1][c] / Z;
    if (p > 0) {
      lastValid.push(c);
      lastProbs.push(p);
    }
  }
  if (lastValid.length === 0) throw new Error("Nenhuma dezena válida para a última posição.");
  // renormalize lastProbs
  const lastSum = lastProbs.reduce((a, b) => a + b, 0);
  for (let i = 0; i < lastProbs.length; i++) lastProbs[i] /= lastSum;
  const chosenC = weightedChoiceIndices(lastValid, lastProbs, rng);
  const chosen: number[] = [chosenC + 1];

  for (let j = k - 2; j >= 0; j--) {
    const limiteSuperior = chosen[chosen.length - 1] - 2; // previous chosen is 1-based
    const cMin = j;
    const cMax = Math.min(limiteSuperior, N - (k - j));
    if (cMax < cMin) throw new Error(`DP posicional sem candidatos válidos na posição ${j + 1}.`);
    const slice: number[] = [];
    for (let c = cMin; c <= cMax; c++) slice.push(F[j][c]);
    const total = slice.reduce((a, b) => a + b, 0);
    if (!(total > 0)) throw new Error(`DP posicional com massa nula na posição ${j + 1}.`);
    for (let i = 0; i < slice.length; i++) slice[i] /= total;
    const idx = weightedChoiceCount(slice.length, slice, rng);
    chosen.push(cMin + idx + 1);
  }

  chosen.sort((a, b) => a - b);
  return chosen;
}

export function isValidGame(game: number[]): boolean {
  if (game.length !== 6) return false;
  const s = new Set(game);
  if (s.size !== 6) return false;
  for (const n of game) if (!Number.isInteger(n) || n < 1 || n > 60) return false;
  for (let i = 1; i < game.length; i++) if (game[i] <= game[i - 1]) return false;
  return true;
}

function isDiverse(candidate: number[], existing: number[][], maxShared: number): boolean {
  const c = new Set(candidate);
  for (const g of existing) {
    let shared = 0;
    for (const n of g) if (c.has(n)) shared++;
    if (shared > maxShared) return false;
  }
  return true;
}

export function generateGames(
  P: PMatrix,
  count: number,
  seed?: number | null,
  maxShared = 4,
  maxAttemptsFactor = 2000,
): GenerationOutput {
  validateP(P);
  if (!Number.isInteger(count) || count <= 0) throw new Error("Quantidade deve ser maior que zero.");
  if (count > 200) throw new Error("Quantidade máxima por lote é 200.");
  if (!Number.isInteger(maxShared) || maxShared < 0 || maxShared > 6) throw new Error("maxShared inválido.");

  const seedUsed = normalizeSeed(seed);
  const rng = mulberry32(seedUsed);

  const games: number[][] = [];
  const seen = new Set<string>();
  let attempts = 0;
  const maxAttempts = Math.max(count * maxAttemptsFactor, 1000);

  while (games.length < count && attempts < maxAttempts) {
    attempts++;
    const g = backwardSample(P, rng);
    if (!isValidGame(g)) continue;
    const key = g.join(",");
    if (seen.has(key)) continue;
    if (!isDiverse(g, games, maxShared)) continue;
    seen.add(key);
    games.push(g);
  }

  return { games, seedUsed, attempts, saturated: games.length < count };
}

export function formatGame(game: number[]): string {
  return game.map((n) => String(n).padStart(2, "0")).join(" ");
}

export function gamesToCsv(games: number[][], meta: { model: string; seedUsed: number; window: string; checkpointSha256: string }): string {
  const header = ["jogo", "d1", "d2", "d3", "d4", "d5", "d6", "modelo", "seed", "janela", "checkpoint_sha256"];
  const lines = [header.join(",")];
  games.forEach((g, i) => {
    lines.push([i + 1, ...g, meta.model, meta.seedUsed, meta.window, meta.checkpointSha256].join(","));
  });
  return lines.join("\n") + "\n";
}
