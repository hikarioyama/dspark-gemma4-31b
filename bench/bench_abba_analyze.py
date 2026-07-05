#!/usr/bin/env python3
"""Analyze a bench_abba.sh manifest: paired (A - B) per round + bootstrap CI.

Reads the manifest jsonl (one line per serve run: round/pos/slot/name/summary)
and each referenced inc3_summary_*.json, then:

  * per run -> aggregate tok/s (token-weighted: sum(toks)/sum(toks/tok_s)) and
    token-weighted accept_rate over the requested --domains, plus per-domain.
  * per ROUND -> A_metric(round) = mean of that round's two A slots (pos 0,3),
    B_metric(round) = mean of the two B slots (pos 1,2). The ABBA slot layout
    makes A's and B's time-centroids equal, so linear drift cancels in A - B.
  * paired diff over rounds -> mean(A_round - B_round) with a paired bootstrap CI
    (resample ROUNDS with replacement; same round index draws A and B together).
    Reports tok/s and accept_rate, aggregate and per-domain.

Run: .venv-vllm/bin/python bench_abba_analyze.py --manifest <manifest.jsonl> \
        --domains code,chat,math[,toolcall]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load_summary(path):
    full = path if os.path.isabs(path) else os.path.join(HERE, path)
    if not os.path.exists(full):
        return None
    with open(full) as f:
        return json.load(f)


def agg_over_domains(summary, domains):
    """Token-weighted aggregate tok/s + accept over the requested domains.

    tok/s aggregate = sum(toks) / sum(toks / tok_s)   (== total_toks / total_time)
    accept aggregate = sum(accept_rate * toks) / sum(toks)  (token-weighted)
    Returns (agg_tok_s, agg_accept, per_domain{dom: (tok_s, accept, toks)}).
    """
    tot_toks = 0.0
    tot_time = 0.0
    acc_num = 0.0
    per_dom = {}
    for dom in domains:
        d = summary.get(dom)
        if not d:
            continue
        toks = float(d.get("toks", 0) or 0)
        tps = float(d.get("tok_s", 0) or 0)
        acc = float(d.get("accept_rate", 0) or 0)
        if toks <= 0 or tps <= 0:
            continue
        tot_toks += toks
        tot_time += toks / tps
        acc_num += acc * toks
        per_dom[dom] = (tps, acc, toks)
    agg_tps = (tot_toks / tot_time) if tot_time > 0 else float("nan")
    agg_acc = (acc_num / tot_toks) if tot_toks > 0 else float("nan")
    return agg_tps, agg_acc, per_dom


def paired_bootstrap_rounds(a, b, iters=10000, seed=0, ci=0.95):
    """Paired bootstrap on mean(a - b), resampling ROUND indices together."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = len(a)
    if n == 0:
        return {"mean_a": float("nan"), "mean_b": float("nan"), "mean_diff": float("nan"),
                "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0,
                "excludes_zero": False, "sign": "tie", "per_round_diff": []}
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    boot = diff[idx].mean(axis=1)
    lo = float(np.percentile(boot, 100 * (1 - ci) / 2))
    hi = float(np.percentile(boot, 100 * (1 - (1 - ci) / 2)))
    exc = (lo > 0) or (hi < 0)
    sign = ("A>B" if lo > 0 else "B>A") if exc else "tie"
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "mean_diff": float(diff.mean()), "ci_lo": lo, "ci_hi": hi, "n": n,
            "excludes_zero": bool(exc), "sign": sign,
            "per_round_diff": diff.tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="bench_abba.sh manifest jsonl")
    ap.add_argument("--domains", default="code,chat,math",
                    help="comma list of domains to aggregate (must exist in summaries)")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output JSON (default: <manifest>.analysis.json)")
    args = ap.parse_args()

    domains = [d for d in args.domains.split(",") if d]
    mpath = args.manifest if os.path.isabs(args.manifest) else os.path.join(HERE, args.manifest)
    runs = []
    with open(mpath) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                runs.append(json.loads(ln))
    if not runs:
        raise SystemExit(f"empty manifest {mpath}")

    name_a = next((r["name"] for r in runs if r["slot"] == "A"), "A")
    name_b = next((r["name"] for r in runs if r["slot"] == "B"), "B")

    # per-run aggregate metrics
    for r in runs:
        s = load_summary(r["summary"])
        if s is None:
            r["_missing"] = True
            r["_tps"] = float("nan"); r["_acc"] = float("nan"); r["_perdom"] = {}
            print(f"[warn] missing summary {r['summary']} (round {r['round']} {r['slot']})")
            continue
        tps, acc, pdom = agg_over_domains(s, domains)
        r["_tps"] = tps; r["_acc"] = acc; r["_perdom"] = pdom

    rounds = sorted({r["round"] for r in runs})

    def round_slot_mean(rnd, slot, key):
        vals = [r[key] for r in runs if r["round"] == rnd and r["slot"] == slot
                and np.isfinite(r.get(key, float("nan")))]
        return float(np.mean(vals)) if vals else float("nan")

    def round_slot_dom(rnd, slot, dom, which):  # which: 0=tps,1=acc
        vals = [r["_perdom"][dom][which] for r in runs
                if r["round"] == rnd and r["slot"] == slot and dom in r.get("_perdom", {})]
        return float(np.mean(vals)) if vals else float("nan")

    # aggregate paired series over rounds
    a_tps = [round_slot_mean(rd, "A", "_tps") for rd in rounds]
    b_tps = [round_slot_mean(rd, "B", "_tps") for rd in rounds]
    a_acc = [round_slot_mean(rd, "A", "_acc") for rd in rounds]
    b_acc = [round_slot_mean(rd, "B", "_acc") for rd in rounds]

    tps_boot = paired_bootstrap_rounds(a_tps, b_tps, args.bootstrap, args.seed)
    acc_boot = paired_bootstrap_rounds(a_acc, b_acc, args.bootstrap, args.seed)

    per_dom_res = {}
    for dom in domains:
        ad = [round_slot_dom(rd, "A", dom, 0) for rd in rounds]
        bd = [round_slot_dom(rd, "B", dom, 0) for rd in rounds]
        aa = [round_slot_dom(rd, "A", dom, 1) for rd in rounds]
        ba = [round_slot_dom(rd, "B", dom, 1) for rd in rounds]
        per_dom_res[dom] = {
            "tok_s": paired_bootstrap_rounds(ad, bd, args.bootstrap, args.seed),
            "accept": paired_bootstrap_rounds(aa, ba, args.bootstrap, args.seed),
        }

    res = {
        "manifest": args.manifest, "domains": domains, "rounds": rounds,
        "name_a": name_a, "name_b": name_b,
        "aggregate": {"tok_s": tps_boot, "accept_rate": acc_boot},
        "per_domain": per_dom_res,
        "per_round_raw": [
            {"round": rd,
             f"{name_a}_tps": round_slot_mean(rd, "A", "_tps"),
             f"{name_b}_tps": round_slot_mean(rd, "B", "_tps"),
             f"{name_a}_acc": round_slot_mean(rd, "A", "_acc"),
             f"{name_b}_acc": round_slot_mean(rd, "B", "_acc")}
            for rd in rounds],
    }

    out = args.out or (mpath + ".analysis.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)

    # ---- human summary ----
    print("\n================= ABBA PAIRED A/B =================")
    print(f"A = {name_a}   B = {name_b}   rounds={rounds}   domains={domains}")
    print("per-round aggregate tok/s (A vs B):")
    for row in res["per_round_raw"]:
        print(f"  round {row['round']}: {name_a}={row[f'{name_a}_tps']:.1f}  "
              f"{name_b}={row[f'{name_b}_tps']:.1f}  "
              f"diff={row[f'{name_a}_tps'] - row[f'{name_b}_tps']:+.1f}")

    def show(tag, boot, unit):
        print(f"{tag}: {name_a}={boot['mean_a']:.3f}{unit} {name_b}={boot['mean_b']:.3f}{unit}  "
              f"diff={boot['mean_diff']:+.3f}{unit} "
              f"CI95=[{boot['ci_lo']:+.3f},{boot['ci_hi']:+.3f}] "
              f"{'EXCLUDES 0 -> '+boot['sign'] if boot['excludes_zero'] else 'TIE (CI straddles 0)'}"
              f"  (n_rounds={boot['n']})")

    print("\naggregate (token-weighted over domains):")
    show("  tok/s ", tps_boot, "")
    show("  accept", acc_boot, "")
    print("\nper-domain tok/s:")
    for dom in domains:
        show(f"  {dom:9s}", per_dom_res[dom]["tok_s"], "")
    print(f"\n[saved] {out}")
    if tps_boot["n"] < 3:
        print("[note] n_rounds<3: bootstrap CI is unstable; run more ROUNDS for a real verdict.")


if __name__ == "__main__":
    main()
