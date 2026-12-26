import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import {
  backwardSample,
  generateGames,
  isValidGame,
  validateP,
  mulberry32,
} from "../src/lib/sampler";

// RNG determinístico compatível com a fixture Python (sequência de floats [0,1)).
function seqRng(seq: number[]): () => number {
  let i = 0;
  return () => {
    const v = seq[Math.min(i, seq.length - 1)];
    i++;
    return v;
  };
}

const fixturesPath = path.resolve(__dirname, "fixtures_sampler.json");
const fixtures = JSON.parse(fs.readFileSync(fixturesPath, "utf-8"));

const realPPath = path.resolve(__dirname, "../public/model/m3v_distribution_3080_3099.json");
const realArtifact = JSON.parse(fs.readFileSync(realPPath, "utf-8"));

describe("sampler - equivalência com DP Python (fixtures)", () => {
  it("reproduz jogos esperados para a P real com RNG controlado", () => {
    const P = realArtifact.P as number[][];
    validateP(P);
    for (const fx of fixtures.fixtures_real_P) {
      const got = backwardSample(P, seqRng(fx.rng_seq));
      expect(got).toEqual(fx.expected_game);
      expect(isValidGame(got)).toBe(true);
    }
  });

  it("reproduz fixture toy (3 de 10)", () => {
    const fx = fixtures.fixtures_toy[0];
    const got = backwardSample(fx.P_toy, seqRng(fx.rng_seq));
    expect(got).toEqual(fx.expected_game);
  });
});

describe("sampler - propriedades", () => {
  it("gera jogos válidos, únicos e reproduzíveis por seed", () => {
    const P = realArtifact.P as number[][];
    const a = generateGames(P, 10, 42);
    const b = generateGames(P, 10, 42);
    const c = generateGames(P, 10, 99);
    expect(a.games).toEqual(b.games);
    expect(a.games).not.toEqual(c.games);
    expect(a.games).toHaveLength(10);
    const keys = new Set(a.games.map((g) => g.join(",")));
    expect(keys.size).toBe(10);
    for (const g of a.games) expect(isValidGame(g)).toBe(true);
  });

  it("rejeita entradas inválidas", () => {
    const P = realArtifact.P as number[][];
    expect(() => generateGames(P, 0, 1)).toThrow();
    expect(() => generateGames(P, -1, 1)).toThrow();
    expect(() => generateGames(P, 201, 1)).toThrow();
  });
});
