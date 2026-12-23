#!/usr/bin/env python3
"""Compara os modelos de new_experiment.py, par a par e por dataset (só lê os predictions.jsonl; não usa GPU).

  - concordância de argmax: % de claims em que os modelos dão o mesmo rótulo; kappa de Cohen desconta o acaso
  - erro | iguais: entre os claims em que concordam, % em que o rótulo comum está errado
  - KL(P||Q) em nats, por claim, nas duas direções (média e mediana), e JS (simétrica, máximo ln 2 = 0.693)

As distribuições usam a precisão completa (softmax de `logprobs` nos LLMs, `probabilities_raw` no Open-Jev), não o
campo `probabilities`, arredondado em 6 casas: os zeros do arredondamento tornariam a KL infinita.

    python scripts/compare_label_probs.py      # grava results/label_probs/comparison.json
"""
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent / "results" / "label_probs"
MODELS = ["qwen3-8b", "gemma4-e4b", "open-jev-9b"]
DATASETS = {"averitec": "dev", "fever": "test", "liar": "test", "scifact": "dev", "climatefever": "test"}


def log_dist(r):
    if "logprobs" in r:
        lp = r["logprobs"]
    else:
        raw = r["probabilities_raw"]
        assert min(raw.values()) > 0, f"probabilidade zero em {r['id']}"
        lp = {k: math.log(v) for k, v in raw.items()}
    m = max(lp.values())
    z = m + math.log(sum(math.exp(v - m) for v in lp.values()))
    return {k: v - z for k, v in lp.items()}


def kl(p, q):
    return sum(math.exp(p[k]) * (p[k] - q[k]) for k in p)


def js(p, q):
    m = {k: math.log((math.exp(p[k]) + math.exp(q[k])) / 2) if max(p[k], q[k]) > -700 else p[k] for k in p}
    return (kl(p, m) + kl(q, m)) / 2


def load(model, ds):
    path = ROOT / model / ds / DATASETS[ds] / "predictions.jsonl"
    rows = [json.loads(l) for l in path.open()]
    out = {r["id"]: r for r in rows}
    assert len(out) == len(rows), f"ids repetidos em {path}"
    return out


def agreement(rows):
    """rows: lista de tuplas (uma linha por modelo) do mesmo claim."""
    same = [t for t in rows if len({r["pred"] for r in t}) == 1]
    wrong = sum(t[0]["pred"] != t[0]["gold"] for t in same)
    return {"n": len(rows), "n_agree": len(same), "agreement": len(same) / len(rows),
            "n_wrong_agree": wrong, "error_given_agree": wrong / len(same) if same else None}


def main():
    res = {}
    for ds in DATASETS:
        data = {m: load(m, ds) for m in MODELS}
        ids = list(data[MODELS[0]])
        for m in MODELS:
            assert set(data[m]) == set(ids), f"{ds}: claims diferentes em {m}"
        for i in ids:
            assert len({data[m][i]["gold"] for m in MODELS}) == 1
            assert len({frozenset(data[m][i]["probabilities"]) for m in MODELS}) == 1
        dist = {m: {i: log_dist(data[m][i]) for i in ids} for m in MODELS}
        res[ds] = {"pairs": {}, "all": agreement([tuple(data[m][i] for m in MODELS) for i in ids])}
        print(f"\n== {ds} (n={len(ids)})")
        print(f"{'A x B':<26}{'iguais%':>8}{'kappa':>7}{'erro|iguais%':>14}{'KL(A||B)':>10}{'KL(B||A)':>10}"
              f"{'med A||B':>10}{'med B||A':>10}{'JS':>7}")
        for a, b in combinations(MODELS, 2):
            r = agreement([(data[a][i], data[b][i]) for i in ids])
            labels = {data[m][i]["pred"] for m in (a, b) for i in ids}
            pe = sum(mean(data[a][i]["pred"] == l for i in ids) * mean(data[b][i]["pred"] == l for i in ids)
                     for l in labels)
            ab = [kl(dist[a][i], dist[b][i]) for i in ids]
            ba = [kl(dist[b][i], dist[a][i]) for i in ids]
            r.update(kappa=(r["agreement"] - pe) / (1 - pe), kl_ab=mean(ab), kl_ba=mean(ba), kl_ab_median=median(ab),
                     kl_ba_median=median(ba), js=mean(js(dist[a][i], dist[b][i]) for i in ids))
            res[ds]["pairs"][f"{a}|{b}"] = r
            print(f"{a + ' x ' + b:<26}{100 * r['agreement']:8.1f}{r['kappa']:7.2f}"
                  f"{100 * r['error_given_agree']:8.1f} ({r['n_wrong_agree']}/{r['n_agree']})"
                  f"{r['kl_ab']:8.3f}{r['kl_ba']:10.3f}{r['kl_ab_median']:10.4f}{r['kl_ba_median']:10.4f}{r['js']:7.3f}")
        t = res[ds]["all"]
        print(f"{'os 3 modelos':<26}{100 * t['agreement']:8.1f}{'':7}{100 * t['error_given_agree']:8.1f} "
              f"({t['n_wrong_agree']}/{t['n_agree']})")
    out = ROOT / "comparison.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
