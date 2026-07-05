#!/usr/bin/env python3
"""G5 per-domain serve bench for gemma4-31b (one serve session -> one summary).

Reads g15f_prompts.json (4 domains x 24), sends each prompt via chat.completions
(all 4 domains, including toolcall, are plain chat prompts here -- no pre-rendered
/v1/completions path is needed, unlike the 27B inc3_bench), and per domain records:

  tok_s       = sum(usage.completion_tokens) / wall     (TRUE tokens, NOT SSE chunks)
  accept_rate = d_accepted / d_draft   (from /metrics spec-decode counter delta)
  accept_len  = d_gen / (d_gen - d_accepted)            (hardware-independent)
  toks        = sum(usage.completion_tokens)

Writes inc3_summary_<tag>.json in the SAME schema the 27B bench_abba_analyze.py
consumes ({domain: {tok_s, accept_rate, toks, ...}}), so analysis is reused verbatim.

Regimes:
  --temp 0.0  greedy (sub-verdict / lossless-greedy)
  --temp 1.0  sampling (DSpark designed regime; --seed for reproducible A/B)

tok_s is GPU-dependent, so it is only comparable A vs B on the SAME GPU (which the
ABBA driver guarantees by alternating arms on one GPU). accept_* are hw-independent.
"""
import argparse
import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

METRIC_KEYS = (
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
    "generation_tokens_total",
)


def read_metrics(port):
    txt = urllib.request.urlopen(
        f"http://localhost:{port}/metrics", timeout=30).read().decode()
    out = {k: 0.0 for k in METRIC_KEYS}
    for line in txt.splitlines():
        if line.startswith("#") or not line:
            continue
        for key in METRIC_KEYS:
            if f"vllm:{key}{{" in line or f"vllm:{key} " in line:
                try:
                    out[key] = float(line.rsplit(" ", 1)[1])
                except (IndexError, ValueError):
                    pass
    return out


def check_served_model(port, expected):
    data = json.load(urllib.request.urlopen(
        f"http://localhost:{port}/v1/models", timeout=30))
    ids = [m["id"] for m in data.get("data", [])]
    if expected not in ids:
        raise SystemExit(
            f"FATAL: zombie/mismatched serve on :{port}. expected model "
            f"'{expected}', /v1/models has {ids}")


def chat(port, model, prompt, max_tokens, temp, seed):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temp, "stream": False}
    if temp > 0:
        body["seed"] = seed
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    return r["usage"]["completion_tokens"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompts", default=os.path.join(HERE, "g15f_prompts.json"))
    ap.add_argument("--per-cat", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--domains", default="math,code,chat,toolcall")
    a = ap.parse_args()

    check_served_model(a.port, a.model)
    with open(a.prompts) as f:
        pdata = json.load(f)
    domains = [d for d in a.domains.split(",") if d]

    # single warmup (the ABBA driver already discards 2 cold requests; this is a
    # cheap belt-and-suspenders so the first timed domain is warm)
    chat(a.port, a.model, "hi", 4, a.temp, a.seed)

    summary = {}
    for dom in domains:
        prompts = pdata.get(dom, [])[:a.per_cat]
        if not prompts:
            continue
        m0 = read_metrics(a.port)
        t0 = time.perf_counter()
        toks = 0
        for p in prompts:
            toks += chat(a.port, a.model, p, a.max_tokens, a.temp, a.seed)
        wall = time.perf_counter() - t0
        m1 = read_metrics(a.port)
        dd = m1["spec_decode_num_draft_tokens_total"] - m0["spec_decode_num_draft_tokens_total"]
        da = m1["spec_decode_num_accepted_tokens_total"] - m0["spec_decode_num_accepted_tokens_total"]
        dg = m1["generation_tokens_total"] - m0["generation_tokens_total"]
        summary[dom] = {
            "tok_s": round(toks / wall, 1) if wall > 0 else 0.0,
            "accept_rate": round(da / dd, 4) if dd > 0 else 0.0,
            "accept_len": round(dg / (dg - da), 4) if (dg - da) > 0 else None,
            "toks": toks,
            "n_prompts": len(prompts),
        }
        s = summary[dom]
        print(f"  {dom:9s} tok/s={s['tok_s']:7.1f}  accept_rate={s['accept_rate']:.4f}  "
              f"accept_len={s['accept_len']}  toks={toks}")

    dst = os.path.join(HERE, f"inc3_summary_{a.tag}.json")
    with open(dst, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[{a.tag}] (temp={a.temp} seed={a.seed}) wrote {dst}")


if __name__ == "__main__":
    main()
