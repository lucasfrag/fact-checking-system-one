"""Experimento: probabilidade de cada rótulo, com o MESMO prompt mínimo para LLMs e para o Jev (Open-Jev-9B).

Prompt (sem tarefa, sem regras do guia, sem metadados):

    Claim: <claim>
    Evidences: <evidência original do dataset>
    Based on the evidences the claim is:
    - <rótulo>: <definição>
    ...

  - Jev / Open-Jev-9B (backends "System One"): a mesma informação vai como pergunta Choice:
      state = {"claim", "evidences"}, instructions = "Based on the evidences the claim is:",
      criteria = {rótulo: definição}. Guardamos as probabilidades que o modelo devolve.
  - LLMs (Qwen3-8B, Gemma-4-E4B): o prompt vai na mensagem do usuário e PONTUAMOS cada rótulo como início da resposta
    do assistente, sem gerar texto:
        log P(rótulo) = soma dos log-probs dos tokens do rótulo + log P(fim de turno | rótulo)
    - Os tokens de cada rótulo saem do tokenizer do próprio modelo, tokenizando prompt+rótulo juntos (o BPE pode
      juntar a fronteira de outro jeito que o rótulo sozinho). Ficam em tokens.json, em cada pasta de resultado.
    - Os rótulos têm vários tokens e alguns compartilham o primeiro (LIAR: "MOSTLY TRUE" / "MOSTLY FALSE"), por isso
      não basta olhar o 1º token: usamos a sequência inteira.
    - O token de fim de turno (<|im_end|>, <end_of_turn>...) entra na conta para "TRUE" não ser só o começo de outra
      resposta (ex.: "TRUE, but..."): pontuamos a resposta completa "TRUE".
    - Normalização: softmax sobre os log P dos rótulos -> `probabilities` (somam 1). `label_mass` = soma das
      probabilidades NÃO normalizadas, ou seja, quanto da massa do modelo foi para respostas válidas.

Uso (no env do projeto, ex.: envs/jev/bin/python; rode `source scripts/env.sh` antes):

    python new_experiment.py                                    # MODELS x DATASETS daqui
    python new_experiment.py --models qwen3-8b --datasets scifact --limit 20
    python new_experiment.py --models open-jev-9b --quantization 8bit
    python new_experiment.py --show-prompt --datasets averitec --models qwen3-8b open-jev-9b

Saída em results/label_probs/<modelo>/<dataset>/<split>[_n<limit>]/:
  predictions.jsonl  uma linha por claim: gold, pred (argmax), probabilities, logprobs... (retomável)
  metrics.json       acurácia, macro-F1 + métricas das probabilidades (NLL, Brier, ECE, P(gold))
  prompt_example.txt o 1º prompt (texto renderizado para LLMs; requisição JSON para o Jev)
  tokens.json        (LLMs) tokens de cada rótulo e do fim de turno
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import time
from datetime import datetime
from typing import Dict, List, Optional

from main import MODELS as ALL_MODELS   # importa primeiro: define HF_HOME e os caches dentro do projeto

from benchmarks import REGISTRY, get_benchmark
from core.benchmark import Benchmark, Example
from core.metrics import compute_metrics

ROOT = os.path.dirname(os.path.abspath(__file__))

# ====================================================================== CONFIGURAÇÃO
MODELS = ["qwen3-8b", "gemma4-e4b", "open-jev-9b"]      # chaves de MODELS em main.py
DATASETS = ["averitec", "fever", "liar", "scifact", "climatefever"]
SPLITS = None            # None = split padrão de cada dataset; "dev"; ou {"fever": "dev"}
LIMIT = None             # None = split inteiro; N = amostra aleatória de N claims (semente SEED)
SEED = 0
RESULTS_DIR = os.path.join(ROOT, "results", "label_probs")

CLAIM_PREFIX = "Claim:"
EVIDENCE_PREFIX = "Evidences:"
QUESTION = "Based on the evidences the claim is:"
# Só para os LLMs: sem isto o modelo tende a começar com outra frase e a massa nos rótulos fica pequena.
# "" = prompt literal, sem esta linha (as probabilidades normalizadas continuam valendo; veja label_mass).
ANSWER_INSTRUCTION = "Answer with the label only, written exactly as above."
# ====================================================================================

STRUCTURED_BACKENDS = ("jev", "laya", "lev", "decider", "clef", "open-jev")


# ---------------------------------------------------------------------- prompts
def build_prompt(bench: Benchmark, ex: Example, answer_instruction: str = ANSWER_INSTRUCTION) -> str:
    labels = "\n".join(f"- {l.name}: {l.definition}" for l in bench.labels)
    parts = [f"{CLAIM_PREFIX} {ex.claim}",
             f"{EVIDENCE_PREFIX}\n{bench.format_evidence(ex)}",
             f"{QUESTION}\n{labels}"]
    if answer_instruction:
        parts.append(answer_instruction)
    return "\n\n".join(parts)


def build_request(bench: Benchmark, ex: Example) -> dict:
    """A mesma informação do prompt, como pergunta Choice do Jev (formato de Benchmark.build_structured)."""
    return {"state": {"claim": ex.claim, "evidences": bench.format_evidence(ex)},
            "instructions": QUESTION,
            "criteria": {l.name: l.definition for l in bench.labels}}


# ---------------------------------------------------------------------- LLMs: pontuação dos rótulos
class LabelScorer:
    """Carrega o modelo como o HFBackend do main.py (mesmo template de chat, quantização etc.) e, em vez de gerar,
    calcula log P(rótulo + fim de turno | prompt) para cada rótulo. Um claim por vez: o prompt passa uma vez pelo
    modelo e o KV cache é reaproveitado para cada rótulo (com `kv_cache=False`, prompt+rótulo inteiro por rótulo)."""

    structured = False

    def __init__(self, cfg: dict, kv_cache: bool = True, answer_instruction: str = ANSWER_INSTRUCTION):
        from core.models import HFBackend
        cfg = {k: v for k, v in cfg.items() if k != "backend"}
        self.hf = HFBackend(**cfg)
        self.torch, self.tok, self.model = self.hf.torch, self.hf.tok, self.hf.model
        self.kv_cache, self.answer_instruction = kv_cache, answer_instruction
        self.end_ids = self._end_ids()
        print(f"  fim de turno: {self.end_ids} = {self.tok.convert_ids_to_tokens(self.end_ids)}", flush=True)

    def _end_ids(self) -> List[int]:
        """Tokens que encerram a resposta: eos do generation_config (Qwen3: <|im_end|>, Gemma: <end_of_turn>...)."""
        ids = set()
        eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if eos is not None:
            ids.update(eos if isinstance(eos, (list, tuple)) else [eos])
        if self.tok.eos_token_id is not None:
            ids.add(self.tok.eos_token_id)
        vocab = self.tok.get_vocab()
        for t in ("<|im_end|>", "<end_of_turn>", "<turn|>", "<|eot_id|>", "<|end|>"):
            if t in vocab:
                ids.add(vocab[t])
        if not ids:
            raise RuntimeError("não achei o token de fim de turno do modelo")
        return sorted(ids)

    def render(self, bench: Benchmark, ex: Example) -> str:
        return self.hf.render([{"role": "user", "content": build_prompt(bench, ex, self.answer_instruction)}])

    def label_tokens(self, prompt_text: str, prompt_ids: List[int], label: str) -> List[int]:
        """Tokens do rótulo como aparecem DEPOIS do prompt (tokenizando juntos). Se o BPE juntar a fronteira
        (raro: os templates terminam em \\n), usa o rótulo tokenizado sozinho."""
        full = self.tok(prompt_text + label, add_special_tokens=False)["input_ids"]
        if len(full) > len(prompt_ids) and full[:len(prompt_ids)] == prompt_ids:
            return full[len(prompt_ids):]
        return self.tok(label, add_special_tokens=False)["input_ids"]

    def describe_tokens(self, bench: Benchmark, ex: Example) -> dict:
        text = self.render(bench, ex)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        labels = {}
        for name in bench.label_names:
            t = self.label_tokens(text, ids, name)
            labels[name] = {"ids": t, "tokens": self.tok.convert_ids_to_tokens(t)}
        return {"labels": labels, "end_of_turn": {"ids": self.end_ids,
                                                  "tokens": self.tok.convert_ids_to_tokens(self.end_ids)}}

    def _score(self, prompt_ids: List[int], label_ids: Dict[str, List[int]]) -> Dict[str, tuple]:
        """{rótulo: (log P só dos tokens do rótulo, log P do fim de turno depois dele)}."""
        torch, model = self.torch, self.model
        dev, P = model.device, len(prompt_ids)
        end = torch.tensor(self.end_ids, device=dev)
        res = {}
        with torch.inference_mode():
            if self.kv_cache:
                out = model(input_ids=torch.tensor([prompt_ids], device=dev), use_cache=True, logits_to_keep=1)
                first = out.logits[0, -1].float().log_softmax(-1)
                cache = out.past_key_values
            for name, lids in label_ids.items():
                L = len(lids)
                if self.kv_cache:
                    o = model(input_ids=torch.tensor([lids], device=dev), past_key_values=copy.deepcopy(cache),
                              use_cache=True, attention_mask=torch.ones(1, P + L, dtype=torch.long, device=dev),
                              cache_position=torch.arange(P, P + L, device=dev))
                    # linha k prevê o token k+1 do rótulo; a última prevê o fim de turno
                    logp = torch.cat([first[None], o.logits[0].float().log_softmax(-1)])
                else:
                    o = model(input_ids=torch.tensor([prompt_ids + lids], device=dev), logits_to_keep=L + 1)
                    logp = o.logits[0].float().log_softmax(-1)                  # posições P-1 .. P+L-1
                lab = sum(logp[k, lids[k]].item() for k in range(L))
                res[name] = (lab, torch.logsumexp(logp[L, end], 0).item())
        return res

    def predict(self, bench: Benchmark, exs: List[Example]) -> List[Optional[dict]]:
        outs = []
        for ex in exs:
            text = self.render(bench, ex)
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            lids = {n: self.label_tokens(text, ids, n) for n in bench.label_names}
            try:
                s = self._score(ids, lids)
            except self.torch.cuda.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                print(f"    aviso: OOM no claim {ex.id} ({len(ids)} tokens); fica para a próxima execução", flush=True)
                outs.append(None)
                continue
            logprobs = {n: a + b for n, (a, b) in s.items()}             # resposta completa: rótulo + fim
            outs.append({"probabilities": softmax(logprobs),
                         "logprobs": {n: round(v, 6) for n, v in logprobs.items()},
                         "logprobs_label_only": {n: round(a, 6) for n, (a, _) in s.items()},
                         "label_mass": sum(math.exp(v) for v in logprobs.values()),
                         "prompt_tokens": len(ids)})
        return outs


# ---------------------------------------------------------------------- Jev / Open-Jev-9B
class StructuredScorer:
    """Qualquer backend "System One" do main.py (open-jev, jev, clef...) recebendo a pergunta Choice de build_request."""

    structured = True

    def __init__(self, cfg: dict):
        from core.models import load_backend
        self.backend = load_backend(cfg)

    def predict(self, bench: Benchmark, exs: List[Example]) -> List[Optional[dict]]:
        outs = []
        for ex, o in zip(exs, self.backend.generate_structured([build_request(bench, ex) for ex in exs])):
            if o is None or not o.get("probabilities"):
                outs.append(None)
                continue
            raw = {n: float(o["probabilities"].get(n, 0.0)) for n in bench.label_names}
            tot = sum(raw.values())
            r = {"probabilities": {n: p / tot for n, p in raw.items()} if tot > 0 else raw,
                 "probabilities_raw": raw, "choice": o.get("choice"), "confidence": o.get("confidence"),
                 "model_version": o.get("model")}
            r.update(o.get("extra") or {})                     # ex.: Open-Jev informa se cortou a evidência
            outs.append(r)
        return outs


# ---------------------------------------------------------------------- métricas
def softmax(logps: Dict[str, float]) -> Dict[str, float]:
    m = max(logps.values())
    e = {k: math.exp(v - m) for k, v in logps.items()}
    z = sum(e.values())
    return {k: v / z for k, v in e.items()}


def prob_metrics(rows: List[dict], labels: List[str], bins: int = 10) -> dict:
    """NLL e Brier (multiclasse) das probabilidades normalizadas, ECE da confiança do argmax e P(gold) média."""
    n = len(rows)
    if not n:
        return {}
    eps = 1e-12
    nll = brier = pgold = 0.0
    conf_bins = [[0, 0.0, 0] for _ in range(bins)]          # [n, soma da confiança, acertos]
    for r in rows:
        p = r["probabilities"]
        pgold += p[r["gold"]]
        nll -= math.log(max(p[r["gold"]], eps))
        brier += sum((p[l] - (l == r["gold"])) ** 2 for l in labels)
        conf = max(p.values())
        b = conf_bins[min(bins - 1, int(conf * bins))]
        b[0] += 1
        b[1] += conf
        b[2] += r["pred"] == r["gold"]
    ece = sum(abs(s - c) for k, s, c in conf_bins if k) / n
    out = {"mean_p_gold": round(pgold / n, 4), "nll": round(nll / n, 4), "brier": round(brier / n, 4),
           "ece": round(ece, 4)}
    masses = [r["label_mass"] for r in rows if "label_mass" in r]
    if masses:
        out["mean_label_mass"] = round(sum(masses) / len(masses), 4)
        out["median_label_mass"] = round(sorted(masses)[len(masses) // 2], 4)
    return out


# ---------------------------------------------------------------------- loop
def run_dataset(scorer, model_tag: str, model_cfg: dict, dataset: str, split: Optional[str], limit: Optional[int],
                seed: int, chunk_size: int, overwrite: bool, results_dir: str) -> dict:
    bench = get_benchmark(dataset)
    split = split or bench.default_split
    exs = bench.load(split, limit=limit, seed=seed)
    out_dir = os.path.join(results_dir, model_tag, dataset, split + (f"_n{limit}" if limit else ""))
    os.makedirs(out_dir, exist_ok=True)
    pred_path = os.path.join(out_dir, "predictions.jsonl")
    if overwrite and os.path.exists(pred_path):
        os.remove(pred_path)

    done: Dict[str, dict] = {}
    if os.path.exists(pred_path):
        with open(pred_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("probabilities"):
                    done[r["id"]] = r
    todo = [e for e in exs if e.id not in done]
    print(f"\n== {model_tag} | {dataset}/{split}: {len(exs)} claims, {len(done)} já feitos, {len(todo)} a fazer "
          f"-> {out_dir}", flush=True)

    with open(os.path.join(out_dir, "prompt_example.txt"), "w", encoding="utf-8") as f:
        if scorer.structured:
            f.write(json.dumps(build_request(bench, exs[0]), indent=2, ensure_ascii=False))
        else:
            f.write(scorer.render(bench, exs[0]))
    if not scorer.structured:
        with open(os.path.join(out_dir, "tokens.json"), "w", encoding="utf-8") as f:
            json.dump(scorer.describe_tokens(bench, exs[0]), f, indent=2, ensure_ascii=False)

    t0 = time.time()
    for b in range(0, len(todo), chunk_size):
        chunk = todo[b:b + chunk_size]
        outs = scorer.predict(bench, chunk)
        with open(pred_path, "a", encoding="utf-8") as f:
            for e, o in zip(chunk, outs):
                r = {"id": e.id, "gold": e.label, "pred": None, "probabilities": None}
                if o is not None:
                    o["probabilities"] = {k: round(v, 6) for k, v in o["probabilities"].items()}
                    r.update(o, pred=max(o["probabilities"], key=o["probabilities"].get))
                    done[e.id] = r
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"   {min(b + chunk_size, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)

    scored = [done[e.id] for e in exs if e.id in done]
    metrics = compute_metrics([r["gold"] for r in scored], [r["pred"] for r in scored], bench.label_names)
    metrics.update(prob_metrics(scored, bench.label_names))
    metrics.update({"model": model_tag, "model_config": model_cfg, "dataset": dataset, "split": split,
                    "limit": limit, "seed": seed, "missing": len(exs) - len(scored),
                    "prompt": {"claim_prefix": CLAIM_PREFIX, "evidence_prefix": EVIDENCE_PREFIX,
                               "question": QUESTION,
                               "answer_instruction": None if scorer.structured else scorer.answer_instruction},
                    "timestamp": datetime.now().isoformat(timespec="seconds")})
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"   acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} nll={metrics.get('nll')} "
          f"P(gold)={metrics.get('mean_p_gold')} massa={metrics.get('mean_label_mass', '-')} "
          f"faltando={metrics['missing']}", flush=True)
    return metrics


def load_scorer(cfg: dict, kv_cache: bool, answer_instruction: str):
    if cfg["backend"] == "hf":
        return LabelScorer(cfg, kv_cache=kv_cache, answer_instruction=answer_instruction)
    if cfg["backend"] in STRUCTURED_BACKENDS:
        return StructuredScorer(cfg)
    raise ValueError(f"backend '{cfg['backend']}' não suportado aqui (só hf e os System One)")


def free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser(description="Probabilidade de cada rótulo (LLMs e Jev) com o mesmo prompt mínimo")
    ap.add_argument("--models", nargs="+", default=MODELS, help=f"opções: {', '.join(ALL_MODELS)}")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, help=f"opções: {', '.join(REGISTRY)}")
    ap.add_argument("--split", default=None, help="mesmo split para todos (padrão: o de cada dataset)")
    ap.add_argument("--limit", type=int, default=LIMIT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--quantization", choices=["4bit", "8bit"], default=None,
                    help="modelos locais (hf, open-jev...): bitsandbytes; resultados em <modelo>-<quant>/")
    ap.add_argument("--no-kv-cache", action="store_true",
                    help="LLMs: passa prompt+rótulo inteiro por rótulo (mais lento; se o cache do modelo der erro)")
    ap.add_argument("--literal-prompt", action="store_true",
                    help="LLMs: sem a linha ANSWER_INSTRUCTION no fim do prompt")
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--results-dir", default=RESULTS_DIR)
    ap.add_argument("--show-prompt", action="store_true", help="imprime 1 prompt por modelo/dataset e sai")
    args = ap.parse_args()

    splits = args.split or SPLITS
    split_of = (lambda d: splits.get(d)) if isinstance(splits, dict) else (lambda d: splits)
    answer_instruction = "" if args.literal_prompt else ANSWER_INSTRUCTION
    for m in args.models:
        if m not in ALL_MODELS:
            ap.error(f"modelo '{m}' não está em MODELS do main.py")

    if args.show_prompt:
        for m in args.models:
            structured = ALL_MODELS[m]["backend"] in STRUCTURED_BACKENDS
            for d in args.datasets:
                b = get_benchmark(d)
                ex = b.load(split_of(d), limit=1, seed=args.seed)[0]
                print(f"\n{'=' * 25} {m} | {d} (gold: {ex.label}) {'=' * 25}")
                print(json.dumps(build_request(b, ex), indent=2, ensure_ascii=False) if structured
                      else build_prompt(b, ex, answer_instruction))
        return

    for d in args.datasets:            # falha cedo se faltar dado, antes de carregar qualquer modelo
        get_benchmark(d).load(split_of(d), limit=1)

    summary = []
    for m in args.models:
        cfg, tag = dict(ALL_MODELS[m]), m
        if args.quantization:
            if cfg["backend"] not in ("hf", "clef", "open-jev"):
                ap.error(f"--quantization não vale para {m} (backend {cfg['backend']})")
            cfg["quantization"], tag = args.quantization, f"{m}-{args.quantization}"
        print(f"\n######## carregando {tag}", flush=True)
        scorer = load_scorer(cfg, kv_cache=not args.no_kv_cache, answer_instruction=answer_instruction)
        if not scorer.structured and args.literal_prompt:
            tag += "-literal"
        for d in args.datasets:
            summary.append(run_dataset(scorer, tag, cfg, d, split_of(d), args.limit, args.seed,
                                       args.chunk_size, args.overwrite, args.results_dir))
        scorer = None                  # solta o modelo antes de carregar o próximo
        free_gpu()

    print("\nResumo")
    print(f"{'modelo':22s} {'dataset':13s} {'n':>6s} {'acc':>7s} {'macroF1':>8s} {'NLL':>7s} {'P(gold)':>8s} "
          f"{'massa':>7s}")
    for r in summary:
        mass = r.get("mean_label_mass")
        print(f"{r['model']:22s} {r['dataset']:13s} {r['n']:6d} {r['accuracy']:7.4f} {r['macro_f1']:8.4f} "
              f"{r.get('nll', float('nan')):7.4f} {r.get('mean_p_gold', float('nan')):8.4f} "
              f"{'-' if mass is None else f'{mass:.4f}':>7s}")


if __name__ == "__main__":
    main()
