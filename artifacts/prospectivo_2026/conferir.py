import glob, hashlib, itertools, json, math, os, statistics, sys
from pathlib import Path
out, commit, h = Path(os.environ["OUT"]), os.environ["COMMIT"], os.environ["HASH"]
def exigir(c, msg):
    if not c: sys.exit("ERRO: " + msg)
def epocas(m):
    a = glob.glob(f"{out}/wf/{m}/{m}_*.json")
    exigir(len(a) == 1, f"{m}: {len(a)} resultados, esperado 1")
    f = json.load(open(a[0], encoding="utf-8"))["folds"]
    exigir(sorted((x["virada_ano"], x["seed"]) for x in f) == [(y, s) for y in range(2015, 2026) for s in (0, 1, 2)], m + ": ajustes incompletos")
    exigir(all(math.isfinite(x["loss"]) and x["melhor_epoca"] >= 1 and x["commit"] == commit and x["hash_dataset"] == h for x in f), m + ": ajuste invalido")
    exigir(m == "M1" or all(x["alpha"] == 0.05 for x in f), "alpha errado")
    return math.ceil(statistics.median(x["melhor_epoca"] for x in f))
if sys.argv[1] == "wf":
    print(epocas(sys.argv[2])); sys.exit()
from lstm_virada.generation import generate_from_model, save_generation
from lstm_virada.models import PlackettLuce
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ep, metas = epocas("M1-V"), glob.glob(f"{out}/final/*.meta.json")
exigir(len(metas) == 1, "esperado 1 modelo final")
art, meta = metas[0][:-10], json.load(open(metas[0], encoding="utf-8"))
for k, v in dict(modelo="M1-V", finalidade="final", alpha=0.05, seed=0, ultimo_concurso_treino=3074, epoca_escolhida=ep,
                 hash_dataset=h, commit=commit, n_viradas_treino=17).items():
    exigir(meta.get(k) == v, f"modelo final: {k}={meta.get(k)!r}, esperado {v!r}")
cfg = hashlib.sha256(json.dumps(dict(modelo="M1-V", alpha=0.05, epocas=ep, seed_modelo=0, seed=42, K=10, diversidade=4), sort_keys=True).encode()).hexdigest()
prontos = glob.glob(f"{out}/jogos/*.json")
exigir(len(prontos) <= 1, "mais de uma geracao")
if not prontos:
    r = generate_from_model(model=PlackettLuce.load(art), model_name="M1-V", K=10, max_shared_numbers=4, seed=42,
                            dataset_hash=h, config_hash=cfg, commit=commit, model_hash=sha(art))
    exigir(len(r.games) == 10 and not r.metadata.saturated, "geracao incompleta")
    prontos = [str(save_generation(r, out / "jogos"))]
g = json.load(open(prontos[0], encoding="utf-8")); J = g["jogos"]
exigir((g["hash_modelo"], g["hash_config"], g["hash_dataset"], g["commit"], g["seed"]) == (sha(art), cfg, h, commit, 42), "metadados nao conferem")
exigir(len(J) == 10 and all(len(set(j)) == 6 and 1 <= min(j) and max(j) <= 60 for j in J), "jogo invalido")
exigir(all(len(set(a) & set(b)) <= 4 for a, b in itertools.combinations(J, 2)), "jogos parecidos demais")
print("===== JOGOS DA VIRADA 2026 (M1-V, peso 20) =====")
for i, j in enumerate(J, 1): print(f"Jogo {i:2d}: " + " ".join(f"{d:02d}" for d in j))
print("Gerado em:", g["criado_em"]); print("SHA-256:", sha(prontos[0]))
