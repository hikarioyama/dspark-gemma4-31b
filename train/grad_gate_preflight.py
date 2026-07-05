#!/usr/bin/env python3
"""Pre-launch grad gate (LESSONS #1 systematized).

Build the EXACT gemma4 head that a training run will use (same markov config)
and run one CPU batch through the production forward + softcap + markov bias +
loss + backward. Assert every trainable head param (backbone + markov_w1/w2
[+ gate_proj]) receives a nonzero grad. Exit 1 on any failure so the launch
script can abort BEFORE burning GPU hours on a head with a dead grad path.

Run (from launch script, CPU): python train/grad_gate_preflight.py \
    --markov-rank 256 --markov-head-type vanilla
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dflash import DFlashDraftModel  # noqa: E402
from gemma4_head import (  # noqa: E402
    build_gemma4_head_config, apply_final_softcap, GEMMA4_SOFTCAP,
)


def grad_gate(markov_rank: int, markov_head_type: str, confidence_head: bool) -> bool:
    torch.manual_seed(0)
    cfg = build_gemma4_head_config(
        markov_rank=markov_rank, markov_head_type=markov_head_type,
        confidence_head=confidence_head,
    )
    cfg._attn_implementation = "eager"
    head = DFlashDraftModel(cfg).float().train()

    H, V = cfg.hidden_size, cfg.vocab_size
    n_tlid = len(cfg.dflash_config["target_layer_ids"])
    block, max_ctx, R = cfg.block_size, 8, 2
    kv_len = max_ctx + block

    noise_embedding = torch.randn(R, block, H)
    target_hidden = torch.randn(R, max_ctx, n_tlid * H)
    position_ids = torch.arange(kv_len).unsqueeze(0).expand(R, kv_len).contiguous()

    lm_head = torch.nn.Linear(H, V, bias=False)
    for p in lm_head.parameters():
        p.requires_grad_(False)

    head_out = head(position_ids=position_ids, attention_mask=None,
                    noise_embedding=noise_embedding, target_hidden=target_hidden,
                    use_cache=False)
    draft_hidden = head_out[:, 1:, :]
    base = apply_final_softcap(lm_head(draft_hidden), GEMMA4_SOFTCAP)
    if head.markov_head is not None:
        prev = torch.randint(0, V, (R, base.shape[1]))
        logits = head.markov_head.apply_block_logits(
            base, token_ids=prev, hidden_states=draft_hidden)
    else:
        logits = base
    tgt = torch.randint(0, V, (R, logits.shape[1]))
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
    loss.backward()

    none_g, zero_g, ok = [], [], 0
    for n, p in head.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            none_g.append(n)
        elif float(p.grad.abs().sum()) == 0.0:
            zero_g.append(n)
        else:
            ok += 1
    want_markov = markov_rank > 0
    has_w1 = any("markov_w1" in n for n, _ in head.named_parameters())
    has_w2 = any("markov_w2" in n for n, _ in head.named_parameters())
    # markov gate specifically (NOT the qwen MLP's mlp.gate_proj)
    has_gate = any("markov_head.gate_proj" in n for n, _ in head.named_parameters())
    markov_ok = (not want_markov) or (has_w1 and has_w2 and
                                      (markov_head_type != "gated" or has_gate))
    ok_all = (not none_g) and (not zero_g) and markov_ok and torch.isfinite(loss)
    print(f"[grad-gate] loss={float(loss):.3f} grad>0 on {ok} params; "
          f"none={none_g[:2]} zero={zero_g[:2]}; "
          f"markov(rank={markov_rank},{markov_head_type}): w1={has_w1} w2={has_w2} "
          f"gate={has_gate} -> {'PASS' if ok_all else 'FAIL'}")
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markov-rank", type=int, default=0)
    ap.add_argument("--markov-head-type", choices=["vanilla", "gated"], default="vanilla")
    ap.add_argument("--confidence-head", action="store_true")
    a = ap.parse_args()
    ok = grad_gate(a.markov_rank, a.markov_head_type, a.confidence_head)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
