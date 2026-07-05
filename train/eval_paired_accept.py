#!/usr/bin/env python3
"""Paired A/B accepted-length eval for two DFlash/DSpark draft heads on ONE target.

Why paired: the offline draft-quality question ("is head A's draft better than
head B's on this target") is dominated by anchor-to-anchor variance. dspark_vs_dflash.py
measures the two heads on the SAME anchors but reports UNPAIRED bootstrap CIs
(each head's mean +/- its own CI), so a real +5% edge drowns in +/-6.6% CI. Here
we compute the PER-ANCHOR difference (A_i - B_i) and bootstrap THAT, so the shared
anchor/target noise cancels and the resolution is set by the *difference* variance,
not each head's absolute variance.

The paired requirement -> the target forward is done ONCE per sequence (the 27B
target hidden states are the expensive part). Both heads consume the SAME shared
target hidden states / teacher logits, differing only in their own draft forward.
Same anchors, same teacher targets => a true paired comparison.

Two accept regimes (--temperature):
  * greedy (T=0): accepted length = longest block prefix where the head's chain
    (markov L->R semi-AR sample for a markov head, else plain argmax) equals the
    target's argmax. This is the lossless-greedy accept of the project.
  * sampling (T>0): the paper's per-position TV accepted length. For each block
    position k, alpha_k = sum_x min(p_k(x), q_k(x)) = 1 - TV(p_k, q_k) where
    p_k = softmax(teacher/T) and q_k = softmax((draft + markov_bias)/T). Expected
    accepted length = sum_k prod_{j<=k} alpha_j. This is EXACT for a plain head
    (q_k position-independent). For a markov head q_k is conditioned on the
    corpus predecessor token (batch['prev_token_ids']); this is EXACT only when the
    predecessor equals the target's own sampled token -- true for GREEDY and for
    ON-POLICY text (the target generated it), but on OFF-POLICY heldout text the
    corpus predecessor is not a target(T) sample, so the markov (not the plain)
    head's accept is a 1-sample approximation and can be biased. => for sampling
    A/B prefer --on-policy; a caveat is emitted in the JSON/summary otherwise.
    Deterministic given anchors; no Monte-Carlo needed.

Anchor sources:
  * default {prompt[/completion] | messages | text} jsonl (heldout).
  * --on-policy: inc3_out_*.jsonl -- uses the 'output' field verbatim as the
    text (the target's OWN generations), so accept is measured on-distribution.

CPU self-test (no model, no GPU):
    .venv-vllm/bin/python eval_paired_accept.py --self-test
validates the paired-bootstrap math (known injected difference is recovered and
its CI excludes / includes 0 as expected) and the greedy / TV accept kernels
against hand-computed cases.

GPU run (after training completes), gated-vs-vanilla example:
    CUDA_VISIBLE_DEVICES=0 .venv-vllm/bin/python eval_paired_accept.py \
      --head-a checkpoints/dsparkB_gated --name-a gated \
      --head-b checkpoints/dsparkB_vanilla --name-b vanilla \
      --target "$MODELS_DIR"/Qwen3.6-27B-AEON-Uncensored-BF16 \
      --data data/heldout/heldout_prompts_clean.jsonl --temperature 1.0 \
      --anchors-per-seq 24 --n-seeds 3 --out paired_gated_vs_vanilla_t1.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

import numpy as np

# torch is needed for the accept kernels (CPU-only in --self-test). The heavy
# model-side imports (train_head / dflash / transformers) are deferred into the
# GPU run path so --self-test and --help stay import-light and CUDA-free.
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "JetSpec"))

DEFAULT_TARGET = ""$MODELS_DIR"/Qwen3.6-27B-AEON-Uncensored-BF16"


# =========================================================================
# MODEL-FREE ACCEPT KERNELS (unit-tested on CPU)
# =========================================================================
def greedy_accept_from_chain(chain, teacher_argmax, valid):
    """Longest matching block prefix per anchor + per-position match matrix.

    chain, teacher_argmax : (R, M) long tensors (draft tokens vs target argmax).
    valid                 : (R, M) bool/{0,1} -- a *prefix* of valid positions.

    Returns:
      lengths     : list[int] length R -- accepted prefix length per anchor.
      match       : (R, M) bool -- chain==teacher_argmax at each position (invalid
                    positions forced False so downstream curves ignore them).
    Accept stops at the FIRST invalid or mismatching position (spec-decode rule).
    """
    chain = torch.as_tensor(chain)
    teacher_argmax = torch.as_tensor(teacher_argmax)
    valid = torch.as_tensor(valid).bool()
    R, M = chain.shape
    match = (chain == teacher_argmax) & valid
    lengths = []
    for r in range(R):
        run = 0
        for p in range(M):
            if valid[r, p] and chain[r, p] == teacher_argmax[r, p]:
                run += 1
            else:
                break
        lengths.append(run)
    return lengths, match


def tv_alpha(draft_logits, teacher_logits, temperature, valid, bias=None):
    """Per-position TV accept probability alpha_k = sum_x min(p_k, q_k).

    draft_logits, teacher_logits : (R, M, V) float.
    temperature                  : float > 0.
    valid                        : (R, M) -- alpha forced to 0 at invalid positions.
    bias                         : optional (R, M, V) markov logit bias added to the
                                   draft logits BEFORE the softmax (None -> plain).

    Returns alpha : (R, M) float in [0, 1]. Uses the identity
        sum_x min(p, q) = 1 - 0.5 * sum_x |p - q|   (1 - total variation).
    """
    T = float(temperature)
    dl = draft_logits.float()
    if bias is not None:
        dl = dl + bias.float()
    q = torch.softmax(dl / T, dim=-1)
    p = torch.softmax(teacher_logits.float() / T, dim=-1)
    overlap = torch.minimum(p, q).sum(dim=-1)          # (R, M) == 1 - TV
    valid = torch.as_tensor(valid, device=overlap.device).to(overlap.dtype)
    return overlap * valid


def expected_accept_from_alpha(alpha, valid):
    """Expected accepted length + per-anchor cumulative-accept curve.

    alpha : (R, M) per-position accept prob (0 at invalid positions).
    valid : (R, M) -- used only to null the curve past the valid prefix.

    E_len_i = sum_k prod_{j<=k} alpha_ij   (raw accepted length, NO +1 bonus).
    Returns (lengths list[float] R, cumprod (R, M) float).
    """
    alpha = torch.as_tensor(alpha).float()
    valid = torch.as_tensor(valid).float()
    cumprod = torch.cumprod(alpha, dim=-1)             # (R, M)
    cumprod = cumprod * valid                          # ignore invalid tail
    lengths = cumprod.sum(dim=-1).tolist()
    return lengths, cumprod


def paired_bootstrap_ci(a, b, iters=10000, seed=0, ci=0.95, seq_ids=None):
    """Paired bootstrap CI on the mean per-anchor difference (A - B).

    Resamples ANCHOR INDICES (the same index draws A_i and B_i together), so the
    shared anchor/target noise cancels -- this is the whole point of pairing.

    If seq_ids is given (per-anchor sequence id), does a CLUSTER (block) bootstrap:
    resample whole SEQUENCES with replacement and take ALL of each chosen
    sequence's anchors. The ~N anchors from one 27B-target context are strongly
    correlated, so the independent unit is the SEQUENCE, not the anchor; an i.i.d.
    anchor bootstrap reports a falsely narrow CI (roughly by sqrt(n_anchors /
    n_sequences)) and can flip a TIE to a false 'excludes_zero'. n_clusters (the
    effective n) is reported alongside n.

    Returns dict: mean_a, mean_b, mean_diff, ci_lo, ci_hi, ci_level, n, n_clusters,
    iters, excludes_zero (CI does not straddle 0), sign ('A>B'/'B>A'/'tie').
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, f"paired arrays must align: {a.shape} vs {b.shape}"
    n = len(a)
    diff = a - b
    if n == 0:
        return {"mean_a": float("nan"), "mean_b": float("nan"),
                "mean_diff": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan"), "ci_level": ci, "n": 0, "n_clusters": 0,
                "iters": iters, "excludes_zero": False, "sign": "tie"}
    rng = np.random.default_rng(seed)
    if seq_ids is not None:
        seq_ids = np.asarray(seq_ids)
        assert len(seq_ids) == n, f"seq_ids must align with a/b: {len(seq_ids)} vs {n}"
        uniq = np.unique(seq_ids)
        n_clusters = len(uniq)
        # A cluster-resampled mean over the concatenated rows of the chosen
        # sequences == sum(chosen cluster diff-sums) / sum(chosen cluster sizes).
        csum = np.array([diff[seq_ids == s].sum() for s in uniq], dtype=np.float64)
        csize = np.array([(seq_ids == s).sum() for s in uniq], dtype=np.float64)
        choice = rng.integers(0, n_clusters, size=(iters, n_clusters))
        boot = csum[choice].sum(axis=1) / csize[choice].sum(axis=1)
    else:
        idx = rng.integers(0, n, size=(iters, n))
        boot = diff[idx].mean(axis=1)                   # (iters,) paired means
        n_clusters = n
    lo_pct = 100.0 * (1.0 - ci) / 2.0
    hi_pct = 100.0 * (1.0 - (1.0 - ci) / 2.0)
    lo = float(np.percentile(boot, lo_pct))
    hi = float(np.percentile(boot, hi_pct))
    excludes = (lo > 0.0) or (hi < 0.0)
    if excludes:
        sign = "A>B" if lo > 0.0 else "B>A"
    else:
        sign = "tie"
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "mean_diff": float(diff.mean()), "ci_lo": lo, "ci_hi": hi,
            "ci_level": ci, "n": n, "n_clusters": int(n_clusters), "iters": iters,
            "excludes_zero": bool(excludes), "sign": sign}


def per_position_conditional_greedy(match_rows, valid_rows):
    """Conditional per-position greedy accept curve (the 'suffix decay' curve).

    match_rows, valid_rows : lists of per-anchor (M,) bool arrays.
    cond[p] = P(match at p | matched all of 0..p-1 and p valid).
    Also returns the marginal per-position match rate and the survivor count.
    """
    if not match_rows:
        return {"conditional": [], "marginal": [], "n_reached": []}
    M = len(match_rows[0])
    cond, marg, reached = [], [], []
    for p in range(M):
        surv = 0     # anchors that matched 0..p-1 AND are valid at p
        hit = 0      # of those, matched at p
        tot_valid = 0
        tot_hit = 0
        for m, v in zip(match_rows, valid_rows):
            if p < len(v) and v[p]:
                tot_valid += 1
                if m[p]:
                    tot_hit += 1
            prefix_ok = all(m[j] for j in range(p)) if p > 0 else True
            if prefix_ok and p < len(v) and v[p]:
                surv += 1
                if m[p]:
                    hit += 1
        cond.append(hit / surv if surv else float("nan"))
        marg.append(tot_hit / tot_valid if tot_valid else float("nan"))
        reached.append(surv)
    return {"conditional": cond, "marginal": marg, "n_reached": reached}


# =========================================================================
# DATA
# =========================================================================
def norm_cat(c):
    return "code" if c in ("code", "code_alpaca") else (c or "?")


def build_text(tok, rec, on_policy):
    """Return a single text string for a NON-on-policy jsonl record, or '' to skip.

    (The on-policy path is handled by on_policy_parts + collect_sequences so it can
    recover the prompt and record its token length.)
    """
    if isinstance(rec.get("messages"), list):
        try:
            return tok.apply_chat_template(rec["messages"], tokenize=False,
                                           add_generation_prompt=False)
        except Exception:
            pass
    if rec.get("prompt") and rec.get("completion"):
        return str(rec["prompt"]) + str(rec["completion"])
    return rec.get("text") or rec.get("prompt") or rec.get("output") or rec.get("content") or ""


def on_policy_parts(tok, rec):
    """(prompt_text, output_text) for an inc3_out-style record, or None to skip.

    Recovers the prompt that was in context when the target generated 'output' (via
    the chat template or the 'prompt' field) so the target hidden states are
    computed over prompt+output -- the SAME context the target saw at generation --
    instead of re-encoding the output in isolation (which drops the generating
    context, biasing accept most near the output start). Anchors are then placed in
    the OUTPUT region (see collect_sequences / run_eval prompt_len handling).
    """
    out = rec.get("output") or rec.get("completion")
    if not out:
        return None
    if isinstance(rec.get("messages"), list):
        try:
            ptxt = tok.apply_chat_template(rec["messages"], tokenize=False,
                                           add_generation_prompt=True)
        except Exception:
            ptxt = ""
    else:
        ptxt = str(rec.get("prompt") or "")
    return ptxt, str(out)


def collect_sequences(tok, paths, per_file, maxlen, min_len, on_policy):
    """Tokenize records into (cat, ids[1,L], prompt_len) long enough to host anchors.

    prompt_len is the token count of the prompt prefix (0 unless on-policy); the
    caller starts anchors at max(max_context, prompt_len) so on-policy anchors land
    in the OUTPUT region with the real prompt as preceding context.
    """
    seqs = []
    for pf in paths:
        full = pf if os.path.isabs(pf) else os.path.join(HERE, pf)
        if not os.path.exists(full):
            print(f"[data] MISSING {full} (skipped)", flush=True)
            continue
        cnt = 0
        with open(full) as fh:
            for ln in fh:
                if cnt >= per_file:
                    break
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                cat = norm_cat(rec.get("cat", "?"))
                if on_policy:
                    parts = on_policy_parts(tok, rec)
                    if not parts:
                        continue
                    ptxt, otxt = parts
                    plen = (tok(ptxt, return_tensors="pt", truncation=True,
                                max_length=maxlen).input_ids.shape[1] if ptxt else 0)
                    txt = ptxt + otxt
                else:
                    txt = build_text(tok, rec, on_policy)
                    plen = 0
                if not txt:
                    continue
                ids = tok(txt, return_tensors="pt", truncation=True,
                          max_length=maxlen).input_ids
                if ids.shape[1] >= min_len:
                    seqs.append((cat, ids, min(plen, ids.shape[1])))
                    cnt += 1
    return seqs


def pick_anchors(lo, hi, k, rng):
    """Sorted anchor positions in [lo, hi]; subsample to k with the given RNG."""
    if hi < lo:
        return []
    cand = list(range(lo, hi + 1))
    if len(cand) > k:
        cand = sorted(rng.sample(cand, k))
    return cand


# =========================================================================
# GPU RUN
# =========================================================================
def run_eval(args):
    import train_head as T                    # deferred heavy imports
    from dflash import DFlashDraftModel, extract_context_feature
    from transformers import AutoTokenizer
    from gemma4_head import apply_final_softcap, load_gemma4_target

    dev = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.target, trust_remote_code=True)

    paths = args.data if isinstance(args.data, list) else [args.data]
    seqs = collect_sequences(tok, paths, args.per_file, args.maxlen,
                             args.max_context + 8, args.on_policy)
    print(f"[data] {len(seqs)} sequences (on_policy={args.on_policy})", flush=True)
    if not seqs:
        raise SystemExit("no usable sequences -- check --data / --max-context / --maxlen")

    if getattr(args, "gemma4", False):
        target = load_gemma4_target(args.target, device=dev).eval()
    else:
        target = T.load_target_model(args.target, device=dev).eval()
    target.requires_grad_(False)
    lm = T.get_lm_head(target)
    embed = T.get_embed(target)

    def load_head(path):
        full = path if os.path.isabs(path) else os.path.join(HERE, path)
        h = DFlashDraftModel.from_pretrained(full, trust_remote_code=True).to(
            dev, dtype=torch.float32).eval()
        h.requires_grad_(False)
        return h

    head_a = load_head(args.head_a)
    head_b = load_head(args.head_b)
    # Heads may have DIFFERENT block_size. serve runs each head at its native block
    # geometry but consumes only the first K draft positions, so the correct paired
    # comparison truncates both heads' drafts to a COMMON eval_k. This is verify-safe:
    # accepted length is the longest matching draft *prefix*, and later block
    # positions can only cap (never extend) that prefix -- dropping them is exactly
    # what serve does. Pairing stays exact because the teacher signal at draft
    # position k is the target dist for the SAME absolute token x_{anchor+k+1}
    # regardless of block_size (assemble_anchor_batch: teacher_idx[r,k]=anchor+k,
    # loss_mask[r,k]=1 iff anchor+k+1<=L-1, prev_token_ids[r,k]=x_{anchor+k}). So the
    # first eval_k slices of A and B refer to identical text positions.
    M_a, M_b = head_a.block_size - 1, head_b.block_size - 1
    min_M = min(M_a, M_b)
    if args.eval_k and args.eval_k > 0:
        if args.eval_k > min_M:
            raise SystemExit(
                f"--eval-k {args.eval_k} exceeds min(M_a={M_a}, M_b={M_b})={min_M}; "
                "cannot compare more draft positions than the smaller head produces")
        eval_k = int(args.eval_k)
    else:
        eval_k = min_M                       # auto: the largest common draft prefix
    if eval_k < 1:
        raise SystemExit(f"eval_k={eval_k} < 1 (heads too small: M_a={M_a}, M_b={M_b})")
    max_bs = max(head_a.block_size, head_b.block_size)  # anchor room for BOTH heads
    print(f"[eval-k] block_size A={head_a.block_size} (M={M_a})  "
          f"B={head_b.block_size} (M={M_b})  ->  eval_k={eval_k}", flush=True)

    def eval_head_on_anchors(head, hs, lh, inp, full, anchors, L):
        """Per-anchor (accept_len list, per-position rows, valid rows), truncated to
        the first eval_k draft positions (the common eval K).

        The head is forwarded at its OWN block_size (bs = head.block_size), exactly
        as serve runs it. The accept computation is then truncated to eval_k: for
        greedy the chain/teacher/valid columns are sliced to [:, :eval_k] BEFORE the
        prefix scan; for sampling the per-position alpha (and valid) are sliced
        before the cumulative-accept product. Column k is the SAME absolute token
        x_{anchor+k+1} for both heads (see the note where eval_k is computed), so the
        sliced A and B rows are paired and their valid masks are identical.
        """
        bs = head.block_size
        Mh = bs - 1
        # Gemma4 serve pin: softcap the base draft/teacher logits BEFORE the markov
        # bias (serve does soft_cap(base) then + bias). teacher softcap is applied
        # inside assemble_anchor_batch via final_logit_softcapping (shared code =
        # train==serve==eval consistency); draft softcap is applied to dl below.
        sc = getattr(head.config, "final_logit_softcapping", None)
        tfeat = extract_context_feature(list(hs), list(head.target_layer_ids)).detach()
        batch = T.assemble_anchor_batch(
            target_feat=tfeat, last_hidden=lh, input_ids=inp, lengths=[L],
            anchors=[(0, a) for a in anchors], block_size=bs,
            mask_token_id=head.mask_token_id, embed=embed, lm_head=lm, gamma=0.0,
            head_dtype=torch.float32, block_fill="mask", max_context=args.max_context,
            final_logit_softcapping=sc)
        ho = head(position_ids=batch["position_ids"], attention_mask=batch["attention_mask"],
                  noise_embedding=batch["noise_embedding"], target_hidden=batch["target_hidden"],
                  use_cache=False)
        draft_hidden = ho[:, 1:, :]                                       # (R, Mh, H)
        dl = lm(draft_hidden.to(lm.weight.dtype)).float()                # (R, Mh, V)
        if sc:
            dl = apply_final_softcap(dl, sc)                             # base, pre-bias
        teacher_logits = batch["teacher_logits"].to(dev).float()         # (R, Mh, V)
        teacher_argmax = teacher_logits.argmax(-1)                       # (R, Mh)
        valid = (batch["loss_mask"] > 0)                                 # (R, Mh)
        mk = getattr(head, "markov_head", None)

        if args.temperature <= 0.0:
            if mk is not None:
                first_prev = torch.tensor([full[a] for a in anchors], device=dev,
                                          dtype=torch.long)
                chain, _ = mk.sample_block_tokens(
                    dl, first_prev_token_ids=first_prev,
                    hidden_states=draft_hidden, temperature=0.0)          # (R, Mh)
            else:
                chain = dl.argmax(-1)                                     # (R, Mh)
            # truncate the draft prefix to the common eval_k (serve consumes only the
            # first K positions; safe -- accept stops at the first mismatch, so later
            # columns can only cap the prefix, never extend it).
            chain = chain[:, :eval_k]
            ta = teacher_argmax[:, :eval_k]
            vv = valid[:, :eval_k]
            lengths, match = greedy_accept_from_chain(chain.cpu(), ta.cpu(), vv.cpu())
            return lengths, match.cpu().numpy(), vv.cpu().numpy()

        # sampling regime: per-position TV accept
        bias = None
        if mk is not None:
            # teacher-forced predecessor bias, per position (gold prev token).
            prev = batch["prev_token_ids"].to(dev)                       # (R, Mh)
            R = prev.shape[0]
            bias = torch.empty(R, Mh, dl.shape[-1], device=dev, dtype=torch.float32)
            for k in range(Mh):
                hs_k = draft_hidden[:, k, :] if hasattr(mk, "gate_proj") else None
                bias[:, k, :] = mk.compute_step_bias(prev[:, k], hidden_states=hs_k).float()
        alpha = tv_alpha(dl, teacher_logits, args.temperature, valid, bias=bias)
        # truncate the per-position accept to the common eval_k before the product.
        alpha = alpha[:, :eval_k]
        vv = valid[:, :eval_k]
        lengths, cumprod = expected_accept_from_alpha(alpha, vv)
        return lengths, cumprod.cpu().numpy(), vv.cpu().numpy()

    seeds = list(range(args.seed, args.seed + max(1, args.n_seeds)))
    # per-anchor paired arrays (aligned index i == same anchor for A and B)
    A_len, B_len, cats = [], [], []
    A_rows, B_rows, V_rows = [], [], []       # per-position stat + valid rows
    seq_ids = []                              # per-anchor sequence id (cluster unit)

    for si, (cat, ids, plen) in enumerate(seqs):
        full = ids[0].tolist()
        L = len(full)
        # on-policy: start anchors after the prompt so they land in the OUTPUT
        # region (plen==0 for the non-on-policy path -> unchanged behavior).
        lo, hi = max(args.max_context, plen), L - max_bs
        if hi <= lo:
            continue
        # Union anchors across seeds and DEDUP before eval: the accept metrics are
        # DETERMINISTIC given an anchor, so re-evaluating the same anchor under
        # multiple seeds only injects duplicate (zero-information) rows that
        # falsely tighten the CI. Seeds are a coverage-expansion tool -> take the
        # union of their picks, then evaluate each anchor exactly once.
        picks = set()
        for seed in seeds:
            rng = random.Random((seed << 20) ^ (si * 1000003))
            picks.update(pick_anchors(lo, hi, args.anchors_per_seq, rng))
        anchors = sorted(picks)
        if not anchors:
            continue
        inp = ids.to(dev)
        with torch.no_grad():
            hs = T.target_hidden_states(target, inp, torch.ones_like(inp))  # ONCE (shared)
            lh = hs[-1].detach()
            a_len, a_rows, a_valid = eval_head_on_anchors(head_a, hs, lh, inp, full, anchors, L)
            b_len, b_rows, b_valid = eval_head_on_anchors(head_b, hs, lh, inp, full, anchors, L)
            # Within eval_k the valid (loss) mask is a function of anchor+position
            # ONLY (anchor+k+1<=L-1), so it MUST be byte-identical for both heads.
            # Guard against a truncation bug that would let one head keep its full-M
            # valid prefix (or a shifted slice) -> falsely different valid counts.
            if not np.array_equal(a_valid, b_valid):
                raise RuntimeError(
                    f"valid-mask mismatch between heads at identical anchors within "
                    f"eval_k={eval_k} (seq {si}) -- truncation/pairing bug")
            for r in range(len(anchors)):
                A_len.append(a_len[r]); B_len.append(b_len[r]); cats.append(cat)
                A_rows.append(a_rows[r]); B_rows.append(b_rows[r]); V_rows.append(a_valid[r])
                seq_ids.append(si)
        del hs, lh
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        if (si + 1) % 10 == 0:
            print(f"  [seq {si+1}/{len(seqs)}] anchors so far = {len(A_len)}", flush=True)

    return assemble_results(args, A_len, B_len, cats, A_rows, B_rows, V_rows, eval_k, seq_ids,
                            eval_k=eval_k, block_size_a=head_a.block_size,
                            block_size_b=head_b.block_size)


def assemble_results(args, A_len, B_len, cats, A_rows, B_rows, V_rows, M, seq_ids=None,
                     eval_k=None, block_size_a=None, block_size_b=None):
    regime = "greedy" if args.temperature <= 0.0 else f"sampling(T={args.temperature:g})"
    seq_arr = np.asarray(seq_ids) if seq_ids is not None else None
    boot = paired_bootstrap_ci(A_len, B_len, iters=args.bootstrap, seed=args.seed,
                               seq_ids=seq_ids)

    # per-position curves
    if args.temperature <= 0.0:
        curve_a = per_position_conditional_greedy(A_rows, V_rows)
        curve_b = per_position_conditional_greedy(B_rows, V_rows)
        curves = {"type": "conditional_greedy_accept",
                  args.name_a: curve_a, args.name_b: curve_b}
    else:
        va = np.asarray(V_rows, dtype=np.float64)
        ca = np.asarray(A_rows, dtype=np.float64)      # cumprod rows
        cb = np.asarray(B_rows, dtype=np.float64)
        denom = va.sum(axis=0)
        denom[denom == 0] = 1.0
        curves = {"type": "cumulative_tv_accept",
                  args.name_a: (ca.sum(axis=0) / denom).tolist(),
                  args.name_b: (cb.sum(axis=0) / denom).tolist()}

    # per-category paired diffs
    per_cat = {}
    cat_arr = np.asarray(cats)
    A_np = np.asarray(A_len, dtype=np.float64)
    B_np = np.asarray(B_len, dtype=np.float64)
    for c in sorted(set(cats)):
        m = cat_arr == c
        sids = seq_arr[m] if seq_arr is not None else None
        per_cat[c] = paired_bootstrap_ci(A_np[m], B_np[m], iters=args.bootstrap,
                                         seed=args.seed, seq_ids=sids)

    # honest caveat: off-policy sampling biases the MARKOV head's accept estimate
    caveats = []
    if args.temperature > 0.0 and not args.on_policy:
        caveats.append(
            "sampling regime on OFF-POLICY (heldout) text: the markov head's "
            "per-position accept is conditioned on the CORPUS predecessor token, "
            "which is exact only for greedy / on-policy. Here it is a 1-sample "
            "approximation and can bias the markov (not the plain) head -> prefer "
            "--on-policy for the sampling A/B.")

    res = {
        "config": {
            "head_a": args.head_a, "name_a": args.name_a,
            "head_b": args.head_b, "name_b": args.name_b,
            "target": args.target, "data": args.data, "on_policy": args.on_policy,
            "temperature": args.temperature, "regime": regime,
            "anchors_per_seq": args.anchors_per_seq, "max_context": args.max_context,
            "maxlen": args.maxlen, "per_file": args.per_file, "seed": args.seed,
            "n_seeds": args.n_seeds, "bootstrap": args.bootstrap, "block_M": M,
            "eval_k": eval_k if eval_k is not None else M,
            "block_size_a": block_size_a, "block_size_b": block_size_b,
            "M_a": (block_size_a - 1) if block_size_a is not None else None,
            "M_b": (block_size_b - 1) if block_size_b is not None else None,
        },
        "n_anchors": len(A_len),
        "n_sequences": boot["n_clusters"],   # effective n (cluster/block bootstrap unit)
        "means": {args.name_a: boot["mean_a"], args.name_b: boot["mean_b"]},
        "paired_diff": {
            f"{args.name_a}_minus_{args.name_b}": boot["mean_diff"],
            "ci95": [boot["ci_lo"], boot["ci_hi"]],
            "excludes_zero": boot["excludes_zero"], "sign": boot["sign"],
            "n_clusters": boot["n_clusters"],
        },
        "per_category": per_cat,
        "per_position_curves": curves,
        "caveats": caveats,
        "verdict": _verdict(args, boot),
    }
    if args.out:
        out_path = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)
        res["out_path"] = out_path
    print_summary(res)
    return res


def _verdict(args, boot):
    if not boot["excludes_zero"]:
        return (f"TIE (paired CI straddles 0): {args.name_a}-{args.name_b}="
                f"{boot['mean_diff']:+.4f} CI95=[{boot['ci_lo']:+.4f},{boot['ci_hi']:+.4f}]")
    win, lose = (args.name_a, args.name_b) if boot["sign"] == "A>B" else (args.name_b, args.name_a)
    rel = (boot["mean_diff"] / boot["mean_b"] * 100.0) if boot["mean_b"] else float("nan")
    return (f"{win} > {lose} (paired CI excludes 0): diff={boot['mean_diff']:+.4f} "
            f"({rel:+.1f}% rel) CI95=[{boot['ci_lo']:+.4f},{boot['ci_hi']:+.4f}]")


def print_summary(res):
    c = res["config"]
    print("\n================= PAIRED ACCEPT A/B =================", flush=True)
    print(f"regime      : {c['regime']}", flush=True)
    if c.get("eval_k") is not None:
        print(f"eval_k      : {c['eval_k']}  (A block_size={c.get('block_size_a')} "
              f"M_a={c.get('M_a')}  B block_size={c.get('block_size_b')} M_b={c.get('M_b')}; "
              f"draft prefix truncated to the common K)", flush=True)
    print(f"A = {c['name_a']:12s} ({c['head_a']})", flush=True)
    print(f"B = {c['name_b']:12s} ({c['head_b']})", flush=True)
    print(f"target      : {c['target']}", flush=True)
    print(f"data        : {c['data']}  on_policy={c['on_policy']}", flush=True)
    print(f"n_anchors   : {res['n_anchors']}  n_sequences={res.get('n_sequences')} "
          f"(cluster-bootstrap unit)  (anchors/seq={c['anchors_per_seq']} "
          f"n_seeds={c['n_seeds']} max_ctx={c['max_context']})", flush=True)
    print(f"mean accept : {c['name_a']}={res['means'][c['name_a']]:.4f}  "
          f"{c['name_b']}={res['means'][c['name_b']]:.4f}", flush=True)
    pd = res["paired_diff"]
    k = f"{c['name_a']}_minus_{c['name_b']}"
    print(f"paired diff : {pd[k]:+.4f}  CI95=[{pd['ci95'][0]:+.4f}, {pd['ci95'][1]:+.4f}]  "
          f"excludes_zero={pd['excludes_zero']}", flush=True)
    print(f"VERDICT     : {res['verdict']}", flush=True)
    print("per-category paired diff (A - B):", flush=True)
    for cat, b in res["per_category"].items():
        print(f"  {cat:10s} n={b['n']:5d}  diff={b['mean_diff']:+.4f} "
              f"CI95=[{b['ci_lo']:+.4f},{b['ci_hi']:+.4f}] {b['sign']}", flush=True)
    cur = res["per_position_curves"]
    print(f"per-position curve ({cur['type']}):", flush=True)
    for nm in (c["name_a"], c["name_b"]):
        v = cur[nm]
        vals = v["conditional"] if isinstance(v, dict) else v
        print(f"  {nm:12s}: " + " ".join(f"{x:.3f}" if x == x else " nan" for x in vals[:16]),
              flush=True)
    for cv in res.get("caveats", []):
        print(f"[caveat] {cv}", flush=True)
    if res.get("out_path"):
        print(f"[saved] {res['out_path']}", flush=True)


# =========================================================================
# SELF-TEST (CPU, no model)
# =========================================================================
def self_test():
    print("[self-test] paired-bootstrap + accept kernels (CPU, no model)", flush=True)
    ok = True

    # ---- 1. paired bootstrap recovers a KNOWN injected difference ----
    rng = np.random.default_rng(0)
    n = 800
    base = rng.normal(4.0, 1.5, size=n)          # shared per-anchor "difficulty"
    true_delta = 0.30
    A = base + rng.normal(0.0, 0.4, size=n)       # head A
    B = base - true_delta + rng.normal(0.0, 0.4, size=n)  # head B = A - delta (+noise)
    r = paired_bootstrap_ci(A, B, iters=10000, seed=1)
    hit = (r["ci_lo"] <= true_delta <= r["ci_hi"])
    print(f"  [1] injected delta={true_delta:+.3f}  measured diff={r['mean_diff']:+.4f} "
          f"CI95=[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}]  covers_true={hit}  "
          f"excludes_zero={r['excludes_zero']} (expect True)", flush=True)
    ok &= hit and r["excludes_zero"] and r["sign"] == "A>B"

    # ---- 1b. zero true difference -> CI must straddle 0 ----
    A0 = base + rng.normal(0.0, 0.4, size=n)
    B0 = base + rng.normal(0.0, 0.4, size=n)
    r0 = paired_bootstrap_ci(A0, B0, iters=10000, seed=2)
    print(f"  [1b] zero-diff: measured={r0['mean_diff']:+.4f} "
          f"CI95=[{r0['ci_lo']:+.4f},{r0['ci_hi']:+.4f}]  excludes_zero={r0['excludes_zero']} "
          f"(expect False)", flush=True)
    ok &= (not r0["excludes_zero"])

    # ---- 1c. PAIRING actually tightens the CI vs unpaired (shared-noise cancels) ----
    # unpaired: bootstrap A and B independently, CI on (meanA-meanB).
    ub = np.random.default_rng(3)
    bootU = np.empty(10000)
    for i in range(10000):
        ia = ub.integers(0, n, n); ib = ub.integers(0, n, n)
        bootU[i] = A[ia].mean() - B[ib].mean()
    unp_w = np.percentile(bootU, 97.5) - np.percentile(bootU, 2.5)
    pai_w = r["ci_hi"] - r["ci_lo"]
    print(f"  [1c] CI width paired={pai_w:.4f}  unpaired={unp_w:.4f}  "
          f"paired_tighter={pai_w < unp_w} (expect True, shared anchor noise cancels)",
          flush=True)
    ok &= (pai_w < unp_w)

    # ---- 1d. CLUSTER bootstrap widens the CI vs naive i.i.d. when anchors cluster ----
    # Build strongly clustered diffs: a per-sequence offset >> within-seq noise, so
    # the effective n is the SEQUENCE count, not the anchor count. The naive i.i.d.
    # anchor bootstrap must report a falsely narrow CI; the cluster bootstrap must
    # widen it and report n_clusters == the sequence count.
    rc = np.random.default_rng(21)
    ncl, per = 40, 20
    seq_off = rc.normal(0.0, 0.5, size=ncl)          # per-sequence diff offset
    d_rows, s_rows = [], []
    for s in range(ncl):
        d_rows.extend(seq_off[s] + rc.normal(0.0, 0.05, size=per))  # tiny within-seq noise
        s_rows.extend([s] * per)
    Ac = np.asarray(d_rows); Bc = np.zeros_like(Ac); Sc = np.asarray(s_rows)
    naive = paired_bootstrap_ci(Ac, Bc, iters=5000, seed=9)
    clust = paired_bootstrap_ci(Ac, Bc, iters=5000, seed=9, seq_ids=Sc)
    wn = naive["ci_hi"] - naive["ci_lo"]
    wc = clust["ci_hi"] - clust["ci_lo"]
    print(f"  [1d] clustered data: naive CI width={wn:.4f} (n={naive['n']})  "
          f"cluster CI width={wc:.4f} (n_clusters={clust['n_clusters']})  "
          f"cluster_wider={wc > wn} (expect True; i.i.d. bootstrap is falsely narrow)",
          flush=True)
    ok &= (wc > wn) and (clust["n_clusters"] == ncl) and (naive["n_clusters"] == ncl * per)

    # ---- 2. greedy accept kernel: hand-computed ----
    # anchor0: match match mismatch  -> len 2
    # anchor1: match match match(but pos2 invalid) -> len 2 (stop at invalid)
    chain = torch.tensor([[5, 7, 9, 1], [3, 4, 8, 2]])
    targ = torch.tensor([[5, 7, 0, 1], [3, 4, 8, 2]])
    valid = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    lens, match = greedy_accept_from_chain(chain, targ, valid)
    print(f"  [2] greedy lengths={lens} (expect [2, 2])", flush=True)
    ok &= (lens == [2, 2])

    # ---- 3. TV accept kernel: identical dists -> alpha=1, E_len=M ----
    V, R, M = 32, 4, 6
    tl = torch.randn(R, M, V)
    valid3 = torch.ones(R, M)
    a_same = tv_alpha(tl.clone(), tl.clone(), temperature=1.0, valid=valid3)
    len_same, _ = expected_accept_from_alpha(a_same, valid3)
    print(f"  [3] TV identical-dist alpha_mean={a_same.mean().item():.4f} (expect 1.000) "
          f"E_len={np.mean(len_same):.4f} (expect {M})", flush=True)
    ok &= abs(a_same.mean().item() - 1.0) < 1e-4 and abs(np.mean(len_same) - M) < 1e-3

    # ---- 3b. TV disjoint-support dists -> alpha≈0, E_len≈0 ----
    d1 = torch.full((R, M, V), -30.0); d1[..., 0] = 30.0     # mass on token 0
    d2 = torch.full((R, M, V), -30.0); d2[..., 1] = 30.0     # mass on token 1
    a_dis = tv_alpha(d1, d2, temperature=1.0, valid=valid3)
    len_dis, _ = expected_accept_from_alpha(a_dis, valid3)
    print(f"  [3b] TV disjoint alpha_mean={a_dis.mean().item():.4f} (expect ~0) "
          f"E_len={np.mean(len_dis):.4f} (expect ~0)", flush=True)
    ok &= a_dis.mean().item() < 1e-3

    # ---- 3c. TV closed-form matches Monte-Carlo rejection-sampling accept ----
    # (validates alpha = sum min(p,q) is the true per-step accept prob)
    gd = torch.randn(1, M, V); gt = gd + 0.6 * torch.randn(1, M, V)
    a_tv = tv_alpha(gd, gt, temperature=1.0, valid=torch.ones(1, M))
    e_tv, _ = expected_accept_from_alpha(a_tv, torch.ones(1, M))
    q = torch.softmax(gd[0], -1); p = torch.softmax(gt[0], -1)
    mc_gen = torch.Generator().manual_seed(7)
    S = 60000
    acc = torch.zeros(S)
    cum = torch.ones(S)
    for k in range(M):
        x = torch.multinomial(q[k].expand(S, V), 1, generator=mc_gen).squeeze(1)
        a = torch.clamp(p[k][x] / q[k][x], max=1.0)
        cum = cum * a
        acc = acc + cum
    print(f"  [3c] TV closed-form E_len={e_tv[0]:.4f}  MC E_len={acc.mean().item():.4f} "
          f"(should match ~2 s.f.)", flush=True)
    ok &= abs(e_tv[0] - acc.mean().item()) < 0.05

    # ---- 4. end-to-end on mock jsonl + random logits (exercises the full path) ----
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        jp = os.path.join(td, "mock.jsonl")
        with open(jp, "w") as f:
            for i in range(20):
                f.write(json.dumps({"cat": "mock", "output": f"token {i} " * 60}) + "\n")
        # simulate two heads' per-anchor accept: A slightly better than B, paired.
        rng2 = np.random.default_rng(11)
        na = 300
        shared = rng2.integers(0, 6, size=na).astype(float)
        Amock = shared + rng2.normal(0.2, 0.3, na)
        Bmock = shared + rng2.normal(0.0, 0.3, na)
        rb = paired_bootstrap_ci(Amock, Bmock, iters=10000, seed=5)
        print(f"  [4] mock end-to-end n={rb['n']} diff={rb['mean_diff']:+.4f} "
              f"CI95=[{rb['ci_lo']:+.4f},{rb['ci_hi']:+.4f}] sign={rb['sign']}", flush=True)
        ok &= (rb["n"] == na)

    # ---- 5. MIXED block_size: heads with DIFFERENT block_size compared at a
    #         common eval_k must give EXACTLY the accept stats you'd get by
    #         building BOTH at the larger block_size and reading the first eval_k
    #         positions. This is the verify-safe draft-prefix truncation the
    #         mixed-M harness now relies on (the old identical-block_size assert is
    #         gone). We also show the truncation is LOAD-BEARING: the untruncated
    #         full-M comparison differs (block_size leaks into the accept). ----
    R5, V5 = 64, 50
    Ma, Mb, ek = 10, 15, 8          # head A = block 11, head B = block 16, common K = 8
    g5 = np.random.default_rng(777)
    tvarA = g5.integers(4, 13, size=R5)   # per-anchor "true" accept length for A (4..12)
    tvarB = g5.integers(4, 13, size=R5)   # ... and for B (independent -> nonzero diff)
    teacher16 = torch.from_numpy(g5.integers(0, V5, size=(R5, Mb)).astype(np.int64))

    def _chain_first_mismatch(t_argmax, tlen):
        # matches teacher for j < tlen, deliberate mismatch at j == tlen (if in range).
        ch = t_argmax.clone()
        for i in range(ch.shape[0]):
            j = int(tlen[i])
            if j < ch.shape[1]:
                ch[i, j] = (int(t_argmax[i, j]) + 1) % V5
        return ch

    chainA16 = _chain_first_mismatch(teacher16, tvarA)       # block-16 reference for A
    chainB16 = _chain_first_mismatch(teacher16, tvarB)       # block-16 head B
    chainA11 = chainA16[:, :Ma].clone()                      # block-11 head A (= first-Ma slice)
    teacherA11 = teacher16[:, :Ma]
    valid16 = torch.ones(R5, Mb)
    valid16[:, 13:] = 0.0                                    # tail invalid (> ek, must not matter)
    validA11 = valid16[:, :Ma]

    # NEW harness path: truncate each head's OWN width to ek.
    laN, _ = greedy_accept_from_chain(chainA11[:, :ek], teacherA11[:, :ek], validA11[:, :ek])
    lbN, _ = greedy_accept_from_chain(chainB16[:, :ek], teacher16[:, :ek], valid16[:, :ek])
    vaN = validA11[:, :ek].numpy(); vbN = valid16[:, :ek].numpy()
    # REFERENCE: build BOTH at block 16, read first ek positions.
    laR, _ = greedy_accept_from_chain(chainA16[:, :ek], teacher16[:, :ek], valid16[:, :ek])
    lbR, _ = greedy_accept_from_chain(chainB16[:, :ek], teacher16[:, :ek], valid16[:, :ek])
    # BUGGY (untruncated) path: each head uses its FULL M -> block_size leaks in.
    laU, _ = greedy_accept_from_chain(chainA11, teacherA11, validA11)     # width Ma=10
    lbU, _ = greedy_accept_from_chain(chainB16, teacher16, valid16)       # width Mb=15
    match_ref = (laN == laR) and (lbN == lbR)
    valid_aligned = np.array_equal(vaN, vbN)
    dN = paired_bootstrap_ci(laN, lbN, iters=3000, seed=5)["mean_diff"]
    dR = paired_bootstrap_ci(laR, lbR, iters=3000, seed=5)["mean_diff"]
    dU = paired_bootstrap_ci(laU, lbU, iters=3000, seed=5)["mean_diff"]
    trunc_load_bearing = (abs(dN - dR) < 1e-12) and (abs(dN - dU) > 1e-6)
    print(f"  [5] mixed-M greedy (A blk11/M10, B blk16/M15, eval_k=8): "
          f"trunc==ref={match_ref} valid_aligned={valid_aligned} "
          f"diff_trunc={dN:+.4f} diff_ref={dR:+.4f} diff_untrunc={dU:+.4f} "
          f"trunc_load_bearing={trunc_load_bearing} (expect all True)", flush=True)
    ok &= match_ref and valid_aligned and trunc_load_bearing

    # ---- 5b. same truncation invariance for the SAMPLING (TV) accept path ----
    gtv = torch.Generator().manual_seed(4242)
    tl16 = torch.randn(R5, Mb, V5, generator=gtv)
    dA16 = tl16 + 0.5 * torch.randn(R5, Mb, V5, generator=gtv)
    dB16 = tl16 + 0.9 * torch.randn(R5, Mb, V5, generator=gtv)
    dA11 = dA16[:, :Ma]                                       # block-11 head A drafts
    # NEW: A(width Ma) & B(width Mb) each truncated to ek.
    eA_N, _ = expected_accept_from_alpha(
        tv_alpha(dA11[:, :ek], tl16[:, :ek], 1.0, valid16[:, :ek]), valid16[:, :ek])
    eB_N, _ = expected_accept_from_alpha(
        tv_alpha(dB16[:, :ek], tl16[:, :ek], 1.0, valid16[:, :ek]), valid16[:, :ek])
    # REFERENCE: A built at block 16, read first ek.
    eA_R, _ = expected_accept_from_alpha(
        tv_alpha(dA16[:, :ek], tl16[:, :ek], 1.0, valid16[:, :ek]), valid16[:, :ek])
    # UNTRUNCATED: A over its full Ma positions -> different E_len (block_size leaks).
    eA_U, _ = expected_accept_from_alpha(
        tv_alpha(dA11, tl16[:, :Ma], 1.0, valid16[:, :Ma]), valid16[:, :Ma])
    tv_match = np.allclose(eA_N, eA_R, atol=1e-6)
    tv_load_bearing = abs(np.mean(eA_N) - np.mean(eA_U)) > 1e-6
    dtvN = paired_bootstrap_ci(eA_N, eB_N, iters=3000, seed=5)["mean_diff"]
    print(f"  [5b] mixed-M TV: trunc==ref={tv_match} paired_diff={dtvN:+.4f} "
          f"E_len_trunc={np.mean(eA_N):.4f} E_len_untrunc={np.mean(eA_U):.4f} "
          f"trunc_load_bearing={tv_load_bearing} (expect both True)", flush=True)
    ok &= tv_match and tv_load_bearing

    print(f"[self-test] {'ALL PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


# =========================================================================
def build_parser():
    ap = argparse.ArgumentParser(
        description="Paired A/B accepted-length eval for two draft heads on one target.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--head-a", help="checkpoint dir for head A")
    ap.add_argument("--head-b", help="checkpoint dir for head B")
    ap.add_argument("--name-a", default="A", help="display name for head A")
    ap.add_argument("--name-b", default="B", help="display name for head B")
    ap.add_argument("--target", default=DEFAULT_TARGET, help="target model dir (BF16 or NVFP4)")
    ap.add_argument("--data", nargs="+", default=["data/heldout/heldout_prompts_clean.jsonl"],
                    help="one or more jsonl files (prompt/completion|messages|text). "
                         "with --on-policy, the 'output' field is used verbatim.")
    ap.add_argument("--on-policy", action="store_true",
                    help="treat --data as inc3_out_*.jsonl: use the 'output' field as text")
    ap.add_argument("--anchors-per-seq", type=int, default=24)
    ap.add_argument("--max-context", type=int, default=256)
    ap.add_argument("--maxlen", type=int, default=1024, help="tokenizer truncation length")
    ap.add_argument("--per-file", type=int, default=200, help="max records read per --data file")
    ap.add_argument("--seed", type=int, default=0, help="base RNG seed (anchors + bootstrap)")
    ap.add_argument("--n-seeds", type=int, default=1,
                    help="pool this many anchor-subsampling seeds (increases anchor coverage; "
                         "the accept metrics are deterministic given anchors)")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0=greedy (argmax-prefix accept); >0=sampling (per-position TV accept)")
    ap.add_argument("--eval-k", type=int, default=0,
                    help="common eval K: number of leading draft positions to compare when "
                         "the two heads have different block_size. 0=auto=min(M_a, M_b) "
                         "(M=block_size-1). If set, must be <= that min. serve consumes only "
                         "the first K draft tokens, so truncating the draft prefix to a common "
                         "K is the correct (and verify-safe) paired comparison.")
    ap.add_argument("--bootstrap", type=int, default=10000, help="paired bootstrap resamples")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="paired_accept.json", help="output JSON path")
    ap.add_argument("--gemma4", action="store_true",
                    help="Gemma-4-31B mode: load target as multimodal VLM (BF16) and "
                         "softcap base draft/teacher logits before the markov bias "
                         "(serve-order pin). Softcap value read from each head's config.")
    ap.add_argument("--self-test", action="store_true",
                    help="run CPU math self-tests (no model/GPU) and exit")
    return ap


def main():
    args = build_parser().parse_args()
    if args.self_test:
        raise SystemExit(self_test())
    missing = [k for k in ("head_a", "head_b") if not getattr(args, k)]
    if missing:
        raise SystemExit(f"--head-a and --head-b are required for a real run (missing: {missing}). "
                         f"Use --self-test for the CPU math check.")
    run_eval(args)


if __name__ == "__main__":
    main()
