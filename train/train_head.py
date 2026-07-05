"""Training script for a JetSpec / DFlash *causal* draft head.

=============================================================================
DESIGN NOTE  (read before changing anything)
=============================================================================

We train ``DFlashDraftModel`` (see ./dflash.py, copied verbatim from
dflash_reference.py) as a *causal* speculative draft head for a frozen target
LM.  The head shares the target's ``embed_tokens`` and ``lm_head`` (it has no
embedding / output weights of its own), and conditions on fused hidden
features tapped from the frozen target.

----------------------------------------------------------------------------
Anchor / block layout  (mirrors spec_generate, dflash.py lines 382-431)
----------------------------------------------------------------------------
For a tokenized sequence x_0 .. x_{L-1}:

  1. Run the frozen target ONCE (inference_mode, bf16, output_hidden_states):
       - target_feat[t] = concat_{lid in target_layer_ids} hidden_states[lid+1][t]
         (extract_context_feature, dflash.py:255-264 -- note the +1 offset;
         hidden_states[0] is the embedding layer).  We pass the RAW concat to
         the head; the head itself applies fc + hidden_norm (dflash.py:322).
       - last_hidden[t] = hidden_states[-1][t]  -> teacher logits via lm_head.

  2. Sample anchor positions `a` inside the supervised (completion) region.
     For each anchor we build ONE block of length `block_size`:
       - block position 0 is the ANCHOR token x_a (kept as context, EXCLUDED
         from the loss -- it is the already-verified token, just like
         output_ids[start] in spec_generate, dflash.py:386,402).
       - block positions 1 .. block_size-1 are filled with the MASK token
         (mask_token_id), NOT the ground-truth future tokens.  This matches
         spec_generate exactly: on the first pass of every block the future
         slots of output_ids are still mask_token_id (dflash.py:351-356,386),
         and the head predicts all of them in parallel.  Appendix D of the
         paper states the same ("replaces the remaining positions with
         mask-token embeddings ... predicts all masked future tokens in
         parallel").
         >>> See AMBIGUITY #1 in the file footer: the task prompt described a
         >>> teacher-forced variant.  Mask-filling is the inference-matching,
         >>> leak-free, paper-faithful default; teacher-forcing is offered via
         >>> --block-fill teacher but is NOT recommended (train/inference skew
         >>> + label leak under the [:, -block_size+1:] slice).

  3. Context (K/V) for the block = the verified prefix features
     target_feat[0 .. a-1]  (length ctx_len = a).  In the attention the head
     concatenates K/V from the context THEN from the block noise
     (dflash.py:139-150), applies rotary (dflash.py:33-39,151-152), and -- for
     a causal head -- builds the block-causal additive mask so block query i
     attends to ALL context + block positions <= i (dflash.py:60-73,158-169).
     Position ids are a contiguous arange of length ctx_len + block_size, so
     the rope offset between a block query and the context is identical to the
     un-batched case (left-padding the context preserves relative offsets).

  4. The head output for block position p (p = 1 .. block_size-1) predicts the
     absolute token x_{a+p}.  spec_generate takes self(...)[:, -block_size+1:]
     (== [:, 1:]) and feeds it to lm_head (dflash.py:399).  We do the same:
        draft_logits[p-1] = lm_head( head_out[:, 1:, :] )[p-1]   -> x_{a+p}
     The matching teacher distribution for x_{a+p} is the target's next-token
     distribution at position a+p-1:
        teacher_logits[p-1] = lm_head( last_hidden[a+p-1] )

----------------------------------------------------------------------------
Loss  (paper eq. 8-9, forward-KL distillation)
----------------------------------------------------------------------------
For each active block position m (anchor excluded, padding excluded):
    p~ = softmax(z_target / T_KD),  q~ = softmax(z_draft / T_KD)
    L_m = KL( p~ || q~ )                              (forward KL)
    L   = T_KD^2 * sum_m w_m L_m / sum_m w_m
Per-position weight w_i = exp(-max(i - i_anchor, 0) / gamma); gamma=0 is the
uniform limit (w=1, no decay).  Default gamma=0, T_KD=1.0.

----------------------------------------------------------------------------
Batching choice (v1, correctness > speed)
----------------------------------------------------------------------------
One block per sampled anchor.  We run the target once per *sequence* (batched),
then assemble one head-input ROW per (sequence, anchor) pair; the head forward
is batched over all anchor-rows.  Contexts of different length are LEFT-padded
to the batch max and the padding keys are masked with an additive -inf mask
(combined with the head's own block-causal mask inside the attention).

The core (`run_training_step`) is importable and is exercised on CPU by
test_train_smoke.py with a tiny toy head + a tiny fake target.
=============================================================================
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import shutil
from dataclasses import dataclass
from typing import Iterator, Optional

import torch
import torch.nn.functional as F
from torch import nn

# dflash.py sits next to this file (copied from dflash_reference.py).
from dflash import DFlashDraftModel, extract_context_feature
# Gemma4 adaptation: softcap (30*tanh(x/30)) applied to teacher + draft base
# logits BEFORE the markov bias, pinning train==serve (qwen3_dflash soft_cap-
# then-add-bias). apply_final_softcap(x, None) is identity -> the 27B path
# (final_logit_softcapping=None) stays byte-identical.
from gemma4_head import (
    apply_final_softcap, build_gemma4_head_config, gemma4_config_to_json_dict,
    load_gemma4_target, GEMMA4_HEAD,
)

try:
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config
except Exception:  # pragma: no cover - import guard
    Qwen3Config = None


# ---------------------------------------------------------------------------
# Head configuration
# ---------------------------------------------------------------------------
# Capacity A/B presets for the transformer block dims. Both are *causal/chain*
# heads (same head TYPE, same taps/block_size/causal flags) -- only the per-
# block dims differ, so this is a pure capacity test:
#   "ours" -> the ~1.39B head trained through v4_final (current default).
#   "zlab" -> matches the published z-lab-dflash-head/config.json block dims
#             (~1.73B head). Only num_attention_heads (40->32) and
#             intermediate_size (12288->17408) actually differ from "ours";
#             the rest are listed for completeness so each preset fully pins
#             the block. NOTE: z-lab's config also uses sliding-window
#             attention (sliding_window=2048, 4/5 layers sliding) -- that is an
#             arch-TYPE difference and is intentionally NOT applied here (we
#             hold full_attention + causal_head constant). See AMBIGUITY #7.
HEAD_ARCH_PRESETS = {
    "ours": {
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "intermediate_size": 12288,
        "num_hidden_layers": 5,
        "head_dim": 128,
    },
    "zlab": {
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 17408,
        "num_hidden_layers": 5,
        "head_dim": 128,
    },
}


def build_head_config(
    *,
    hidden_size: int = 5120,
    num_hidden_layers: int = 5,
    num_attention_heads: int = 40,
    num_key_value_heads: int = 8,
    head_dim: int = 128,
    intermediate_size: int = 12288,
    vocab_size: int = 248320,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 1e7,
    max_position_embeddings: int = 8192,
    block_size: int = 16,
    num_target_layers: int = 64,
    target_layer_ids: Optional[list[int]] = None,
    mask_token_id: int = 248070,
    causal_head: bool = True,
    attn_implementation: str = "eager",
    head_arch: Optional[str] = None,
    markov_rank: int = 0,
    markov_head_type: str = "vanilla",
    confidence_head: bool = False,
    confidence_head_with_markov: bool = False,
):
    """Build a Qwen3Config-like config carrying every attribute that
    dflash.DFlashDraftModel touches (block_size, num_target_layers,
    dflash_config, head_dim, layer_types, rope_theta, ...).

    head_arch (None|"ours"|"zlab"): when given, overrides the transformer
    block dims with the matching HEAD_ARCH_PRESETS entry (capacity A/B).
    None keeps the explicit kwargs (== "ours" defaults) so existing callers
    -- e.g. the smoke test -- are byte-identical."""
    if Qwen3Config is None:
        raise RuntimeError("transformers Qwen3Config unavailable")
    if head_arch is not None:
        preset = HEAD_ARCH_PRESETS.get(head_arch)
        if preset is None:
            raise ValueError(
                f"unknown head_arch {head_arch!r}; "
                f"choices: {sorted(HEAD_ARCH_PRESETS)}"
            )
        num_attention_heads = preset["num_attention_heads"]
        num_key_value_heads = preset["num_key_value_heads"]
        intermediate_size = preset["intermediate_size"]
        num_hidden_layers = preset["num_hidden_layers"]
        head_dim = preset["head_dim"]
    if target_layer_ids is None:
        target_layer_ids = [1, 16, 31, 46, 61]
    layer_types = ["full_attention"] * num_hidden_layers
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=max_position_embeddings,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        attention_bias=False,
        attention_dropout=0.0,
        tie_word_embeddings=False,
        hidden_act="silu",
    )
    # extra attrs the head reads
    cfg.block_size = block_size
    cfg.num_target_layers = num_target_layers
    cfg.dflash_config = {
        "causal_head": bool(causal_head),   # read by dflash.py head model (training/HF eval)
        "causal": bool(causal_head),        # read by vLLM v1/spec_decode/dflash.py (inference) -- MUST match causal_head
        "mask_token_id": mask_token_id,
        "target_layer_ids": list(target_layer_ids),
    }
    cfg.layer_types = layer_types
    cfg.use_sliding_window = False
    cfg.sliding_window = None
    cfg.max_window_layers = 0
    # Optional DSpark Markov head knobs. markov_rank == 0 (default) -> the head
    # builds markov_head=None and is byte-identical to plain DFlash. Always set
    # on the in-memory cfg so DFlashDraftModel reads a defined value;
    # config_to_json_dict only SERIALIZES them when >0 (keeps rank-0 config.json
    # byte-identical for existing/restarting runs).
    cfg.markov_rank = int(markov_rank)
    cfg.markov_head_type = str(markov_head_type)
    # Optional DSpark confidence (accept-rate) head knobs. Like markov_rank,
    # always set on the in-memory cfg so DFlashDraftModel reads a defined value;
    # config_to_json_dict only SERIALIZES them when confidence_head is True
    # (keeps a confidence-OFF config.json byte-identical to pre-confidence runs).
    cfg.confidence_head = bool(confidence_head)
    cfg.confidence_head_with_markov = bool(confidence_head_with_markov)
    # NOTE: do not touch cfg.rope_scaling / cfg.rope_parameters here -- in
    # transformers 5.x they are aliased and the constructor already populated
    # rope_parameters from rope_theta; overwriting nukes it.
    cfg._attn_implementation = attn_implementation
    return cfg


def config_to_json_dict(cfg) -> dict:
    """Serialize the head config to a vLLM-loadable config.json dict."""
    rope_params = getattr(cfg, "rope_parameters", None) or {}
    rope_theta = rope_params.get("rope_theta", getattr(cfg, "rope_theta", None))
    out = {
        "architectures": ["DFlashDraftModel"],
        "auto_map": {"AutoModel": "dflash.DFlashDraftModel"},
        "model_type": "qwen3",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "block_size": int(cfg.block_size),
        "dflash_config": dict(cfg.dflash_config),
        "dtype": "bfloat16",
        "eos_token_id": getattr(cfg, "eos_token_id", None),
        "pad_token_id": getattr(cfg, "pad_token_id", None),
        "head_dim": int(cfg.head_dim),
        "hidden_act": "silu",
        "hidden_size": int(cfg.hidden_size),
        "initializer_range": 0.02,
        "intermediate_size": int(cfg.intermediate_size),
        "layer_types": list(cfg.layer_types),
        "max_position_embeddings": int(cfg.max_position_embeddings),
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "num_key_value_heads": int(cfg.num_key_value_heads),
        "num_target_layers": int(cfg.num_target_layers),
        "rms_norm_eps": float(cfg.rms_norm_eps),
        "rope_theta": float(rope_theta) if rope_theta is not None else None,
        "rope_scaling": None,
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": int(cfg.vocab_size),
    }
    # Only emit Markov keys when the head is enabled, so a rank-0 (plain DFlash)
    # checkpoint's config.json stays byte-identical to pre-Markov runs.
    markov_rank = int(getattr(cfg, "markov_rank", 0) or 0)
    if markov_rank > 0:
        out["markov_rank"] = markov_rank
        out["markov_head_type"] = str(getattr(cfg, "markov_head_type", "vanilla"))
    # Only emit confidence keys when the head is enabled, so a confidence-OFF
    # checkpoint's config.json stays byte-identical to pre-confidence runs.
    if bool(getattr(cfg, "confidence_head", False)):
        out["confidence_head"] = True
        out["confidence_head_with_markov"] = bool(
            getattr(cfg, "confidence_head_with_markov", False)
        )
    return out


# ---------------------------------------------------------------------------
# Target accessors (work for HF models AND the smoke-test stub)
# ---------------------------------------------------------------------------
def get_embed(target) -> nn.Module:
    return target.get_input_embeddings()


def get_lm_head(target) -> nn.Module:
    head = target.get_output_embeddings()
    if head is None:  # tied-weights fallback
        head = getattr(target, "lm_head", None)
    if head is None:
        raise RuntimeError("target exposes no output embedding / lm_head")
    return head


def load_target_model(path, dtype=torch.bfloat16, attn_implementation="sdpa", device=None):
    """Load a frozen target model, handling both BF16 text targets and NVFP4
    (compressed-tensors) checkpoints.

    NVFP4 packages here are saved with the multimodal key layout
    (model.language_model.* / model.visual.*) under arch
    Qwen3_5ForConditionalGeneration. AutoModelForCausalLM instantiates the
    text-only Qwen3_5ForCausalLM (expects model.*), so the language-model
    weights are NOT loaded -> the forward returns NaN. Loading via the VLM class
    (AutoModelForImageTextToText) matches the keys, and run_compressed=False
    decompresses nvfp4-pack to plain bf16 Linears (deterministic, no SM120 fp4
    kernel). The text accessors (get_embed/get_lm_head/target_hidden_states)
    work unchanged on the resulting Qwen3_5ForConditionalGeneration (verified:
    65 hidden states, H=5120, all finite). BF16 (non-compressed) targets keep
    the original AutoModelForCausalLM path untouched."""
    import json as _json
    import os as _os
    cfg = {}
    try:
        with open(_os.path.join(path, "config.json")) as _f:
            cfg = _json.load(_f)
    except Exception:
        pass
    quant = (cfg.get("quantization_config") or {}).get("quant_method")
    if quant == "compressed-tensors":
        from transformers import AutoModelForImageTextToText, CompressedTensorsConfig
        m = AutoModelForImageTextToText.from_pretrained(
            path, dtype=dtype, trust_remote_code=True,
            attn_implementation=attn_implementation,
            quantization_config=CompressedTensorsConfig(run_compressed=False),
        )
    else:
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(
            path, dtype=dtype, trust_remote_code=True,
            attn_implementation=attn_implementation,
        )
    if device is not None:
        m = m.to(device)
    return m


def target_hidden_states(target, input_ids, attention_mask):
    """Return the tuple of per-layer hidden states from the frozen target,
    avoiding the full-vocab logits projection when a base backbone exists.

    Tries target.model (text backbone, no lm_head) first to save the
    seq*vocab logits tensor; falls back to calling target directly (used by
    the smoke-test stub, which has no .model attribute)."""
    base = getattr(target, "model", None)
    for fn in (base, target):
        if fn is None:
            continue
        try:
            out = fn(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
        except TypeError:
            continue
        hs = getattr(out, "hidden_states", None)
        if hs is not None:
            return hs
    raise RuntimeError("could not obtain output_hidden_states from target")


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def block_weights(block_size: int, gamma: float, device, dtype) -> torch.Tensor:
    """w_i = exp(-max(i,0)/gamma) for block positions i = 1..block_size-1
    (distance from the anchor). gamma==0 -> uniform (no decay)."""
    idx = torch.arange(1, block_size, device=device, dtype=dtype)
    if gamma is None or gamma == 0:
        return torch.ones_like(idx)
    return torch.exp(-idx / float(gamma))


def forward_kl_loss(
    draft_logits: torch.Tensor,  # (R, M, V) requires grad
    teacher_logits: torch.Tensor,  # (R, M, V) detached
    weight: torch.Tensor,  # (R, M)  combined per-position weight * loss_mask
    tkd: float,
):
    """L = T_KD^2 * sum_m w_m KL(p~ || q~) / sum_m w_m   (forward KL)."""
    lp = F.log_softmax(teacher_logits.float() / tkd, dim=-1)
    lq = F.log_softmax(draft_logits.float() / tkd, dim=-1)
    p = lp.exp()
    kl = (p * (lp - lq)).sum(dim=-1)  # (R, M)
    w = weight.float()
    denom = w.sum().clamp_min(1e-8)
    loss = (tkd * tkd) * (kl * w).sum() / denom
    return loss


def lk_acceptance_loss(
    draft_logits: torch.Tensor,  # (R, M, V) requires grad
    teacher_logits: torch.Tensor,  # (R, M, V) detached
    weight: torch.Tensor,  # (R, M)  combined per-position weight * loss_mask
    eps: float = 1e-6,
):
    """LK acceptance loss (arXiv:2602.23881, "LK Losses"): directly maximize the
    per-position speculative acceptance rate instead of only minimizing KL.

    Acceptance rate (paper eq. 1):
        alpha_i = sum_x min( q(x|...), p(x|...) )           (= 1 - TV(p, q))
    where p = softmax(teacher), q = softmax(draft).

    We use the likelihood / negative-log-acceptance variant (paper Sec. 3,
    L_LK^alpha), the simplest most-cited form:
        L_LK^alpha = -log( sum_x min(p(x), q(x)) ) = -log(alpha)
    Its gradient (paper eq. 6) is  d L / d z_q = (1/alpha) * d TV(p,q) / d z_q,
    i.e. it is TV reweighted by 1/alpha so low-acceptance (hard) positions get
    larger pull -- exactly the small-draft regime where KL and acceptance
    diverge. T=1 throughout to match the serve-time accept metric (no tkd here).

    Returns the weighted scalar  sum_m w_m * (-log alpha_m) / sum_m w_m.

    Alternative (NOT used here): the adaptive blend L_LK^lambda = lambda*KL +
    (1-lambda)*TV with lambda = exp(-eta*sg[alpha]) (paper eq. 4-5). It needs an
    extra eta hyperparameter; the negative-log-acceptance form above is
    hyperparameter-free and composes additively with the existing KL term.
    """
    p = F.softmax(teacher_logits.float(), dim=-1)
    q = F.softmax(draft_logits.float(), dim=-1)
    alpha = torch.minimum(p, q).sum(dim=-1)              # (R, M) in [0, 1]
    lk = -(alpha.clamp_min(eps)).log()                  # (R, M)  >= 0
    w = weight.float()
    denom = w.sum().clamp_min(1e-8)
    return (lk * w).sum() / denom


def l1_distribution_loss(
    draft_logits: torch.Tensor,  # (R, M, V) requires grad
    teacher_logits: torch.Tensor,  # (R, M, V) detached
    weight: torch.Tensor,  # (R, M)  combined per-position weight * loss_mask
):
    """Official DSpark L1 distribution loss (DeepSpec loss.py).

    L1 = |softmax(draft) - softmax(target)|.sum(dim=-1)

    Directly minimizes the L1 (total variation × 2) distance between draft and
    target probability distributions. Acceptance rate = 1 - 0.5 * L1, so this
    loss DIRECTLY optimizes acceptance rate. Linear and stable (unlike
    lk_acceptance_loss which uses -log(alpha) and can diverge).

    Used with ce_loss_alpha=0.1, l1_loss_alpha=0.9 in the official config.
    """
    dp = F.softmax(draft_logits.float(), dim=-1)
    tp = F.softmax(teacher_logits.float(), dim=-1)
    l1_dist = (dp - tp).abs().sum(dim=-1)               # (R, M)
    w = weight.float()
    denom = w.sum().clamp_min(1e-8)
    return (l1_dist * w).sum() / denom


def ce_loss(
    draft_logits: torch.Tensor,  # (R, M, V) requires grad
    teacher_logits: torch.Tensor,  # (R, M, V) detached -- used for target ids
    weight: torch.Tensor,  # (R, M)  combined per-position weight * loss_mask
):
    """Cross-entropy loss against teacher argmax (official DSpark ce_loss).

    CE = F.cross_entropy(draft_logits, teacher_argmax) weighted by position.
    """
    tgt = teacher_logits.argmax(dim=-1)                    # (R, M)
    flat_logits = draft_logits.reshape(-1, draft_logits.shape[-1])
    flat_tgt = tgt.reshape(-1)
    flat_w = weight.reshape(-1).float()
    per_token = F.cross_entropy(flat_logits.float(), flat_tgt, reduction="none")
    denom = flat_w.sum().clamp_min(1e-8)
    return (per_token * flat_w).sum() / denom


# ---------------------------------------------------------------------------
# Anchor sampling + head-input assembly
# ---------------------------------------------------------------------------
def sample_anchors(
    lengths: list[int],
    comp_starts: list[int],
    block_size: int,
    anchors_per_seq: int,
    rng: random.Random,
) -> list[tuple[int, int]]:
    """Pick (seq_idx, anchor_pos) pairs. Anchor a needs ctx (a>=1) and at
    least one supervised future token (a <= length-2). Predicted tokens
    x_{a+1}.. should fall in the completion region (a >= comp_start-1)."""
    anchors: list[tuple[int, int]] = []
    for s, (L, cs) in enumerate(zip(lengths, comp_starts)):
        a_lo = max(1, cs - 1)
        a_hi = L - 2
        if a_hi < a_lo:
            continue
        n = min(anchors_per_seq, a_hi - a_lo + 1)
        chosen = rng.sample(range(a_lo, a_hi + 1), n)
        anchors.extend((s, a) for a in chosen)
    return anchors


def assemble_anchor_batch(
    *,
    target_feat: torch.Tensor,  # (S, L, F) raw concatenated tap features
    last_hidden: torch.Tensor,  # (S, L, H)
    input_ids: torch.Tensor,  # (S, L) long
    lengths: list[int],
    anchors: list[tuple[int, int]],
    block_size: int,
    mask_token_id: int,
    embed: nn.Module,
    lm_head: nn.Module,
    gamma: float,
    head_dtype: torch.dtype,
    block_fill: str = "mask",
    max_context: Optional[int] = None,
    final_logit_softcapping: Optional[float] = None,
):
    """Build batched head inputs for all anchor-rows.

    Returns a dict with: position_ids, attention_mask (additive 4D),
    noise_embedding, target_hidden, teacher_logits (detached),
    weight (R, M), ctx_len, plus the per-row valid-position mask.
    M = block_size - 1.
    """
    device = target_feat.device
    F_dim = target_feat.shape[-1]
    R = len(anchors)
    M = block_size - 1

    ctx_lens = []
    for (s, a) in anchors:
        c = a
        if max_context is not None:
            c = min(c, max_context)
        ctx_lens.append(c)
    max_ctx = max(ctx_lens) if ctx_lens else 0
    kv_len = max_ctx + block_size

    ctx_feat = torch.zeros(R, max_ctx, F_dim, device=device, dtype=target_feat.dtype)
    add_mask = torch.zeros(R, 1, 1, kv_len, device=device, dtype=head_dtype)
    noise_tokens = torch.full(
        (R, block_size), mask_token_id, device=device, dtype=torch.long
    )
    teacher_idx = torch.zeros(R, M, device=device, dtype=torch.long)
    teacher_src = torch.zeros(R, M, device=device, dtype=torch.long)
    loss_mask = torch.zeros(R, M, device=device, dtype=head_dtype)
    # Teacher-forced predecessor token for each predicted draft position. Draft
    # index p-1 predicts x_{a+p}; its predecessor is x_{a+p-1} (p=1 -> the anchor
    # x_a). Always built (cheap, RNG-free, no effect on the loss when the Markov
    # head is off) so the offline sim and the Markov training share it.
    prev_token_ids = torch.zeros(R, M, device=device, dtype=torch.long)

    neg_inf = torch.finfo(head_dtype).min
    for r, (s, a) in enumerate(anchors):
        c = ctx_lens[r]
        pad = max_ctx - c
        # left-pad context: real features occupy the tail
        ctx_feat[r, pad:] = target_feat[s, a - c : a]
        if pad > 0:
            add_mask[r, 0, 0, :pad] = neg_inf  # mask padded context keys
        # block tokens: anchor + (mask | teacher-forced future)
        noise_tokens[r, 0] = input_ids[s, a]
        L = lengths[s]
        for p in range(1, block_size):
            tgt_pos = a + p  # absolute token being predicted (x_{a+p})
            # predecessor x_{a+p-1}; clamp past end (those positions are masked)
            prev_token_ids[r, p - 1] = input_ids[s, min(a + p - 1, L - 1)]
            if tgt_pos <= L - 1:
                loss_mask[r, p - 1] = 1.0
                teacher_idx[r, p - 1] = tgt_pos - 1  # teacher dist for x_{a+p}
                teacher_src[r, p - 1] = s
                if block_fill == "teacher":
                    # teacher-forced ground-truth future token (see AMBIGUITY #1)
                    noise_tokens[r, p] = input_ids[s, tgt_pos]
                elif block_fill == "prev":
                    # EAGLE/MTP-style PREDECESSOR fill: position p (predicting
                    # x_{a+p}) sees the embedding of its predecessor x_{a+p-1}.
                    # Leak-free ONLY with a causal head (block-causal mask), else
                    # later slots' future predecessors are the answers. Lets the
                    # backbone -- not just the markov logit bias -- condition on
                    # the real left context (the lever-B sequential-draft probe).
                    noise_tokens[r, p] = input_ids[s, a + p - 1]
            else:
                teacher_idx[r, p - 1] = max(0, L - 1)
                teacher_src[r, p - 1] = s
                # noise stays mask_token_id; loss_mask 0 -> excluded

    # position ids: contiguous arange over [context | block], shared per row
    position_ids = (
        torch.arange(kv_len, device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(R, kv_len)
        .contiguous()
    )

    # noise embeddings (frozen target embedding, cast to head dtype)
    with torch.no_grad():
        noise_embedding = embed(noise_tokens).to(head_dtype)

    # teacher logits (detached): gather last_hidden then project with lm_head.
    # Gemma4 pin: the target applies final_logit_softcapping inside its own
    # lm_head path, so the teacher distribution the head distills toward must be
    # softcapped too (else the KL target differs from what the target emits).
    with torch.no_grad():
        gathered = last_hidden[teacher_src, teacher_idx]  # (R, M, H)
        teacher_logits = lm_head(gathered.to(last_hidden.dtype)).float()
        if final_logit_softcapping:
            teacher_logits = apply_final_softcap(teacher_logits, final_logit_softcapping)

    weight = block_weights(block_size, gamma, device, head_dtype).unsqueeze(0)  # (1,M)
    weight = weight * loss_mask  # zero out invalid / padding positions

    return {
        "position_ids": position_ids,
        "attention_mask": add_mask,
        "noise_embedding": noise_embedding,
        "target_hidden": ctx_feat.to(head_dtype),
        "teacher_logits": teacher_logits,
        "weight": weight,
        "loss_mask": loss_mask,
        "prev_token_ids": prev_token_ids,  # (R, M) teacher-forced predecessors
    }


# ---------------------------------------------------------------------------
# One training step (importable; used by the smoke test)
# ---------------------------------------------------------------------------
def run_training_step(
    *,
    head: DFlashDraftModel,
    target,
    input_ids: torch.Tensor,  # (S, L) long, right-padded
    attention_mask: torch.Tensor,  # (S, L) {0,1}
    lengths: list[int],
    comp_starts: list[int],
    target_layer_ids: list[int],
    block_size: int,
    mask_token_id: int,
    tkd: float,
    gamma: float,
    anchors_per_seq: int,
    rng: random.Random,
    head_dtype: torch.dtype,
    block_fill: str = "mask",
    max_context: Optional[int] = None,
    lambda_conf: float = 1.0,
    label_mode: str = "tv",
    confidence_only: bool = False,
    lk_weight: float = 0.0,
    l1_weight: float = 0.0,
    ce_weight: float = 0.0,
    final_logit_softcapping: Optional[float] = None,
):
    """Returns (loss, metrics). loss carries grad; target is frozen."""
    device = input_ids.device
    embed = get_embed(target)
    lm_head = get_lm_head(target)
    # Gemma4 softcap: default to the head config's value so callers that just
    # pass a gemma4 head get the train==serve pin automatically; None -> no-op
    # (27B byte-identical).
    softcap = (final_logit_softcapping if final_logit_softcapping is not None
               else getattr(getattr(head, "config", None), "final_logit_softcapping", None))

    # 1) frozen target forward -> hidden states
    with torch.inference_mode():
        hs = target_hidden_states(target, input_ids, attention_mask)
        target_feat = extract_context_feature(list(hs), target_layer_ids)
        last_hidden = hs[-1]
    # detach + clone out of inference_mode so downstream ops are autograd-safe
    target_feat = target_feat.detach().clone()
    last_hidden = last_hidden.detach().clone()

    # 2) sample anchors
    anchors = sample_anchors(lengths, comp_starts, block_size, anchors_per_seq, rng)
    if not anchors:
        raise RuntimeError("no valid anchors in batch (sequences too short?)")

    # 3) assemble head inputs
    batch = assemble_anchor_batch(
        target_feat=target_feat,
        last_hidden=last_hidden,
        input_ids=input_ids,
        lengths=lengths,
        anchors=anchors,
        block_size=block_size,
        mask_token_id=mask_token_id,
        embed=embed,
        lm_head=lm_head,
        gamma=gamma,
        head_dtype=head_dtype,
        block_fill=block_fill,
        max_context=max_context,
        final_logit_softcapping=softcap,
    )

    # 4) head forward (causal head: let is_causal default to config.causal_head)
    head_out = head(
        position_ids=batch["position_ids"],
        attention_mask=batch["attention_mask"],
        noise_embedding=batch["noise_embedding"],
        target_hidden=batch["target_hidden"],
        use_cache=False,
    )  # (R, block_size, H)
    draft_hidden = head_out[:, 1:, :]  # mirror spec_generate [:, -block_size+1:]
    draft_logits = lm_head(draft_hidden.to(last_hidden.dtype))
    # Gemma4 pin: softcap the base logit BEFORE the markov bias, matching serve
    # (vllm qwen3_dflash.py: soft_cap(base) then + bias). argmax(softcap(base)+
    # bias) != argmax(base+bias) even greedily (G0 showed 7/8 flip), so this must
    # precede the markov correction below. None -> no-op (27B byte-identical).
    if softcap:
        draft_logits = apply_final_softcap(draft_logits, softcap)

    # Optional DSpark Markov correction: add the teacher-forced transition bias
    # B(x_{a+p-1}) to the base logit BEFORE distillation, so the KL trains the
    # backbone AND the Markov head jointly to match the teacher conditioned on
    # the correct predecessor. No-op when head.markov_head is None (rank 0).
    #
    # GATED-HEAD FIX: pass the per-position draft hidden (post-final-norm, the
    # SAME tensor lm_head just consumed at line 700) so GatedMarkovHead.gate_proj
    # is actually trained. Passing None (the old bug) fell through the gated
    # fallback -> gate_proj stayed at init. This mirrors the serve path exactly:
    # vllm/.../qwen3_dflash.py::sample_draft_block_semiar feeds
    # mk.compute_step_bias(prev, hidden_states=hs_k) where hs_k comes from
    # last_hidden_states = DFlashQwen3Model.forward() -> self.norm(...) (final
    # RMSNorm). Here draft_hidden = head_out[:, 1:, :] and head_out =
    # DFlashDraftModel.forward() -> self.norm(...) (same final RMSNorm), so the
    # gate sees the same representation in train and serve. VanillaMarkov ignores
    # hidden_states (del), so passing it unconditionally is safe.
    markov_head = getattr(head, "markov_head", None)
    if markov_head is not None:
        draft_logits = markov_head.apply_block_logits(
            draft_logits,
            token_ids=batch["prev_token_ids"],
            hidden_states=draft_hidden,
        )

    # --- Optional DSpark confidence (accept-rate) head -----------------------
    # Trains a single Linear to predict the per-position accept probability from
    # the (frozen) draft features. Grad flows ONLY through conf_head: feats are
    # detached and the TV/hard label is built under no_grad, so the backbone and
    # markov head are never touched by this objective (DESIGN BLOCKER1). No-op
    # (conf_loss=None) when the head was built without a confidence head.
    conf_head = getattr(head, "confidence_head", None)
    conf_loss = None
    conf_pred_mean = None
    conf_label_mean = None
    if conf_head is not None:
        with torch.no_grad():
            feats = draft_hidden.detach()                          # (R, M, H)
            if (
                getattr(head.config, "confidence_head_with_markov", False)
                and markov_head is not None
            ):
                # belt-and-suspenders .detach(): no-op when markov is frozen,
                # but severs grad if markov is ever left trainable.
                prev_emb = markov_head.get_prev_embeddings(
                    batch["prev_token_ids"]
                ).detach()                                         # (R, M, r)
                feats = torch.cat([feats, prev_emb.to(feats.dtype)], dim=-1)
            if label_mode == "hard":
                # hard realized-accept label (greedy top-1 agreement, 0/1)
                accept_rate = (
                    draft_logits.argmax(-1) == batch["teacher_logits"].argmax(-1)
                ).to(feats.dtype)                                  # (R, M)
            else:
                # TV soft accept-rate = 1 - 0.5*||softmax(draft)-softmax(teacher)||_1
                # (official _compute_accept_rate_3d, T=1; markov-corrected draft).
                dp = F.softmax(draft_logits.float(), dim=-1)
                tp = F.softmax(batch["teacher_logits"].float(), dim=-1)
                accept_rate = (1.0 - 0.5 * (dp - tp).abs().sum(-1)).clamp(0.0, 1.0)
        conf_logit = conf_head(feats).squeeze(-1)                  # (R, M)  grad here
        w = batch["loss_mask"]                                     # (R, M) uniform
        conf_err = F.binary_cross_entropy_with_logits(
            conf_logit.float(), accept_rate.float(), reduction="none"
        )
        conf_loss = (conf_err * w).sum() / w.sum().clamp_min(1e-8)
        with torch.no_grad():
            wsum = w.sum().clamp_min(1e-8)
            conf_pred_mean = (
                (torch.sigmoid(conf_logit.float()) * w).sum() / wsum
            ).item()
            conf_label_mean = ((accept_rate.float() * w).sum() / wsum).item()

    lk_loss = None
    if confidence_only:
        # KL skip (official-aligned, DESIGN #5): backbone+markov are frozen
        # constants, so the only trained objective is the confidence BCE.
        if conf_loss is None:
            raise RuntimeError(
                "confidence_only=True but head has no confidence_head "
                "(build the head with --confidence-head / config.confidence_head)"
            )
        loss = lambda_conf * conf_loss
    else:
        # Official DSpark recipe: 0.1*CE + 0.9*L1 (when --ce-loss and --l1-loss set)
        # Legacy recipe: KL (+ optional lk-loss) when neither is set
        if ce_weight > 0.0 or l1_weight > 0.0:
            loss = ce_weight * ce_loss(
                draft_logits, batch["teacher_logits"], batch["weight"]
            ) if ce_weight > 0.0 else draft_logits.new_zeros(())
            if l1_weight > 0.0:
                l1_val = l1_distribution_loss(
                    draft_logits, batch["teacher_logits"], batch["weight"]
                )
                loss = loss + l1_weight * l1_val
            if conf_loss is not None:
                loss = loss + lambda_conf * conf_loss
        else:
            kl_loss = forward_kl_loss(
                draft_logits, batch["teacher_logits"], batch["weight"], tkd
            )
            loss = kl_loss if conf_loss is None else kl_loss + lambda_conf * conf_loss
            # Direct acceptance-rate term (arXiv:2602.23881). Composes ADDITIVELY
            # with the KL/conf loss (does not replace it); no-op when lk_weight==0.
            if lk_weight > 0.0:
                lk_loss = lk_acceptance_loss(
                    draft_logits, batch["teacher_logits"], batch["weight"]
                )
                loss = loss + lk_weight * lk_loss

    # metrics: top-1 agreement over active positions (aggregate + per block-position)
    with torch.no_grad():
        lm = batch["loss_mask"] > 0                       # (R, M)
        match = (draft_logits.argmax(-1) == batch["teacher_logits"].argmax(-1))  # (R, M)
        agree = match & lm
        top1 = (agree.sum().float() / lm.sum().clamp(min=1)).item() if lm.any() else 0.0
        # per-position: index 0 = first predicted token after anchor (most important)
        pos_hit = (match & lm).sum(0).float()             # (M,)
        pos_cnt = lm.sum(0).float().clamp(min=1)          # (M,)
        pos_top1 = (pos_hit / pos_cnt).tolist()
        pos_n = lm.sum(0).tolist()
        # top-K block-position COVERAGE (FREE: reuses the same mask-filled
        # forward, no teacher-forcing leak). cov_K[p] = P(teacher-argmax token
        # is in the head's top-K at block position p) -- the TREE-relevant
        # signal that drives tree accept-length (top-1 only measures the
        # greedy/chain case).
        tgt = batch["teacher_logits"].argmax(-1)              # (R, M)
        topk = draft_logits.topk(8, dim=-1).indices           # (R, M, 8)
        hit_at = (topk == tgt.unsqueeze(-1))                  # (R, M, 8)
        pos_topk = {}
        for Kc in (2, 3, 4, 8):
            cover = hit_at[..., :Kc].any(-1) & lm             # (R, M)
            pos_topk[Kc] = (cover.sum(0).float() / pos_cnt).tolist()
    metrics = {
        "loss": float(loss.detach()),
        "top1": float(top1),
        "pos_top1": pos_top1,        # list length M (block_size-1)
        "pos_n": pos_n,
        "pos_topk": pos_topk,        # {K: list length M} top-K coverage per pos
        "num_anchors": len(anchors),
        "active_positions": int(lm.sum()),
        "conf_loss": (float(conf_loss.detach()) if conf_loss is not None else None),
        "lk_loss": (float(lk_loss.detach()) if lk_loss is not None else None),
        "conf_pred_mean": conf_pred_mean,    # mean sigmoid(conf_logit) over active
        "conf_label_mean": conf_label_mean,  # mean accept-rate label over active
    }
    return loss, metrics


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class Example:
    input_ids: list[int]
    comp_start: int


def iter_jsonl(paths: list[str]) -> Iterator[dict]:
    for path in paths:
        try:
            f = open(path, "r")
        except OSError:
            continue
        with f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue  # tolerate partial / malformed trailing lines
                if not isinstance(obj, dict):
                    continue
                if isinstance(obj.get("prompt"), str) and isinstance(
                    obj.get("completion"), str
                ):
                    yield obj  # legacy {prompt, completion}
                elif isinstance(obj.get("messages"), list) and obj["messages"]:
                    yield obj  # multi-turn tool-call {messages, tools}


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def tokenize_example(tokenizer, prompt: str, completion: str, max_seq_len: int):
    """Apply chat template; supervised region = completion tokens.

    The multimodal Qwen3_5 template returns a BatchEncoding (not a plain id
    list) under tokenize=True, so we render to STRING then tokenize. The
    completion boundary is taken as the common-prefix length between the
    generation-prompt prefix and the full conversation -- this is robust to
    the template inserting a ``<think>`` opener in the generation prompt.
    Returns Example or None if it does not fit / fails."""
    messages_full = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": completion},
    ]
    messages_prefix = [{"role": "user", "content": prompt}]
    try:
        full_txt = tokenizer.apply_chat_template(
            messages_full, tokenize=False, add_generation_prompt=False
        )
        prefix_txt = tokenizer.apply_chat_template(
            messages_prefix, tokenize=False, add_generation_prompt=True
        )
        full_ids = tokenizer(full_txt, add_special_tokens=False)["input_ids"]
        prefix_ids = tokenizer(prefix_txt, add_special_tokens=False)["input_ids"]
    except Exception:
        return None
    comp_start = _common_prefix_len(prefix_ids, full_ids)
    if comp_start >= len(full_ids):
        return None
    full_ids = full_ids[:max_seq_len]
    if len(full_ids) < comp_start + 2:
        return None
    return Example(input_ids=full_ids, comp_start=min(comp_start, len(full_ids) - 1))


def tokenize_conversation(tokenizer, messages: list[dict], tools, max_seq_len: int):
    """Multi-turn tool-call variant of ``tokenize_example``.

    The supervised region is the FINAL assistant turn (think + tool_call /
    answer). The whole multi-turn conversation is rendered WITH ``tools``
    injected (so the head sees the same ``<tools>`` system block + tool_response
    layout it will face at inference). ``comp_start`` is the common-prefix length
    between (conversation up to & including the generation prompt for the final
    assistant turn) and the full conversation -- identical robustness to a
    template-inserted ``<think>`` opener as the single-turn path.
    Returns Example or None if it does not fit / fails / is malformed."""
    if not messages or messages[-1].get("role") != "assistant":
        return None
    prefix_msgs = messages[:-1]
    tools = tools or None
    try:
        full_txt = tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=False
        )
        prefix_txt = tokenizer.apply_chat_template(
            prefix_msgs, tools=tools, tokenize=False, add_generation_prompt=True
        )
        full_ids = tokenizer(full_txt, add_special_tokens=False)["input_ids"]
        prefix_ids = tokenizer(prefix_txt, add_special_tokens=False)["input_ids"]
    except Exception:
        return None
    comp_start = _common_prefix_len(prefix_ids, full_ids)
    if comp_start >= len(full_ids):
        return None
    full_ids = full_ids[:max_seq_len]
    if len(full_ids) < comp_start + 2:
        return None
    return Example(input_ids=full_ids, comp_start=min(comp_start, len(full_ids) - 1))


def collate(examples: list[Example], pad_id: int, device):
    L = max(len(e.input_ids) for e in examples)
    S = len(examples)
    input_ids = torch.full((S, L), pad_id, dtype=torch.long)
    attn = torch.zeros((S, L), dtype=torch.long)
    lengths, comp_starts = [], []
    for i, e in enumerate(examples):
        n = len(e.input_ids)
        input_ids[i, :n] = torch.tensor(e.input_ids, dtype=torch.long)
        attn[i, :n] = 1
        lengths.append(n)
        comp_starts.append(e.comp_start)
    return (
        input_ids.to(device),
        attn.to(device),
        lengths,
        comp_starts,
    )


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------
def lr_lambda_factory(total_steps: int, warmup: int, schedule: str):
    def fn(step: int):
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        if schedule == "constant":
            return 1.0
        prog = (step - warmup) / max(1, total_steps - warmup)
        prog = min(max(prog, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    return fn


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def save_checkpoint(
    head: DFlashDraftModel,
    out_dir: str,
    optimizer=None,
    scheduler=None,
    step: Optional[int] = None,
):
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    # Gemma4 heads carry final_logit_softcapping (+ sliding/tie) -> serialize with
    # the gemma serializer so config.json round-trips to the z-lab layout; plain
    # Qwen heads (softcap absent) use the original serializer unchanged.
    if getattr(head.config, "final_logit_softcapping", None) is not None:
        cfg_json = gemma4_config_to_json_dict(head.config, match_zlab=True)
    else:
        cfg_json = config_to_json_dict(head.config)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg_json, f, indent=2)
    # head weights only (no embed/lm_head -- they live in the target), bf16
    sd = {
        k: v.detach().to(torch.bfloat16).contiguous()
        for k, v in head.state_dict().items()
        if v.is_floating_point()
    }
    save_file(sd, os.path.join(out_dir, "model.safetensors"))
    # copy dflash.py (+ markov_head.py, which dflash.py imports) so auto_map
    # resolves standalone in vLLM / from_pretrained on the checkpoint dir.
    here = os.path.dirname(os.path.abspath(__file__))
    for fname in ("dflash.py", "markov_head.py"):
        src = os.path.join(here, fname)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(out_dir, fname))
    # training_state.pt sibling: lossless resume of optimizer moments + cosine
    # schedule position + step. Written next to model.safetensors so a --resume
    # of this dir continues (not re-warms) the annealed schedule.
    if optimizer is not None and scheduler is not None and step is not None:
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": int(step),
            },
            os.path.join(out_dir, "training_state.pt"),
        )
    print(f"[save] checkpoint written to {out_dir}")


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/regen/regen_gpu*.jsonl",
                    help="glob for training jsonl files")
    ap.add_argument("--out", default="checkpoints/dflash_head")
    ap.add_argument("--target", default=""$MODELS_DIR"/Qwen3.6-27B-AEON-Uncensored-BF16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--tkd", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=2, help="sequences per micro-step (micro batch)")
    ap.add_argument("--grad-accum", type=int, default=8, help="micro-steps accumulated per optimizer step (effective batch = batch_size*grad_accum)")
    ap.add_argument("--anchors-per-seq", type=int, default=512)
    ap.add_argument("--max-context", type=int, default=None,
                    help="cap context length per anchor (default: full prefix)")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--block-fill", choices=["mask", "teacher", "prev"], default="mask",
                    help="future block slots: mask tokens (default, inference-matching), "
                         "teacher-forced ground truth (NOT recommended), or prev = "
                         "EAGLE/MTP predecessor fill (sequential draft; use with --head-type causal)")
    ap.add_argument("--head-dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--attn", choices=["eager", "sdpa", "flash_attention_2"], default="sdpa")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None, help="checkpoint dir to load head weights from (continue training)")
    ap.add_argument("--head-type", choices=["causal","diffusion"], default="causal", help="causal=tree-oriented; diffusion=bidirectional, better for 1-pass chain draft")
    ap.add_argument("--head-arch", choices=["ours","zlab"], default="ours",
                    help="transformer block dims (capacity A/B, see HEAD_ARCH_PRESETS): "
                         "ours=~1.39B (heads40/inter12288); zlab=~1.73B (heads32/inter17408)")
    ap.add_argument("--markov-rank", type=int, default=0,
                    help="DSpark Markov sequential head rank. 0 (DEFAULT) = OFF, "
                         "byte-identical to plain DFlash. Typical when on: 256.")
    ap.add_argument("--markov-head-type", choices=["vanilla", "gated"], default="vanilla",
                    help="Markov head variant: 'vanilla' (memoryless, default) or 'gated' "
                         "(uses hidden state for gate conditioning, official DSpark GatedMarkovHead).")
    ap.add_argument("--freeze-backbone-steps", type=int, default=0,
                    help="warm-start recipe: freeze ALL non-Markov params for the "
                         "first N steps (let the fresh Markov head settle on the "
                         "pretrained backbone), then unfreeze and train jointly. "
                         "0 (DEFAULT) = no freezing (no-op unless markov-rank>0).")
    # --- DSpark confidence (accept-rate) head ---------------------------------
    ap.add_argument("--confidence-head", action="store_true",
                    help="build a DSpark confidence (accept-rate) head: a single "
                         "Linear(H[+markov_rank],1). OFF (DEFAULT) = byte-identical "
                         "to the markov/plain DFlash head.")
    ap.add_argument("--confidence-with-markov",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="concat the markov prev-token embedding into the confidence "
                         "head input (DEFAULT True; --no-confidence-with-markov for "
                         "the hidden-only A/B arm). No effect unless --confidence-head.")
    ap.add_argument("--confidence-only", action="store_true",
                    help="train ONLY the confidence head: freeze backbone AND markov, "
                         "skip the KL loss (loss = lambda_conf*conf_loss), and start a "
                         "FRESH optimizer+schedule (ignore any resumed "
                         "training_state.pt -- the new conf params don't match it).")
    ap.add_argument("--lambda-conf", type=float, default=1.0,
                    help="weight on the confidence BCE loss.")
    ap.add_argument("--lk-loss", type=float, default=0.0,
                    help="weight for the LK direct acceptance-rate loss "
                         "(arXiv:2602.23881): adds lk_weight * -log(sum_x min(p,q)) "
                         "to the existing KL/TV loss. 0 = off (default). Try 1.0.")
    ap.add_argument("--l1-loss", type=float, default=0.0,
                    help="weight for the official DSpark L1 distribution loss "
                         "(DeepSpec loss.py): adds l1_weight * |softmax(draft)-softmax(target)|.sum() "
                         "Directly optimizes acceptance rate. Stable (unlike lk-loss). "
                         "Official config: 0.9. 0 = off (default).")
    ap.add_argument("--ce-loss", type=float, default=0.0,
                    help="weight for the CE loss against teacher argmax (official DSpark ce_loss). "
                         "Official config: 0.1. 0 = off (default). When >0, replaces KL as the "
                         "base term (use with --l1-loss for the official DSpark recipe).")
    ap.add_argument("--label-mode", choices=["tv", "hard"], default="tv",
                    help="confidence target: tv=1-TV soft accept-rate (DEFAULT, T=1), "
                         "hard=greedy top-1 agreement (0/1).")
    ap.add_argument("--gemma4", action="store_true",
                    help="Gemma-4-31B mode: load target as multimodal VLM (BF16), "
                         "build the z-lab gemma head config (softcap 30.0 / 4:1 "
                         "sliding / tie / target_layers [1,12,23,35,46,57]), and "
                         "serialize config.json with the gemma keys. The softcap is "
                         "then auto-applied in run_training_step (train==serve pin).")
    ap.add_argument("--fresh-optimizer", action="store_true",
                    help="resume head WEIGHTS from --resume but start a FRESH AdamW "
                         "optimizer + cosine schedule from step 0 (ignore any "
                         "training_state.pt). Use for JOINT confidence training: the "
                         "fresh confidence_head params change the optimizer param "
                         "groups, so a resumed optimizer state would size-mismatch.")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="enable gradient checkpointing on the head (recompute layer "
                         "activations in backward) to cut activation VRAM. math-identical, "
                         "~30%% slower/step. Used as the DDP memory-fit fallback (A rung).")
    args = ap.parse_args()

    # --- DDP (data-parallel, manual grad allreduce) ---------------------------
    # torchrun sets WORLD_SIZE/RANK/LOCAL_RANK. Each rank holds a full frozen
    # target replica + head replica; only HEAD grads are allreduce-averaged (the
    # target has no grad). We do NOT wrap head in torch DDP: the markov head is
    # applied OUTSIDE head.forward (run_training_step), which DDP's forward-graph
    # reducer would mishandle -- manual all_reduce over head.parameters() after
    # backward is structure-agnostic and correct.
    import torch.distributed as dist
    _world = int(os.environ.get("WORLD_SIZE", "1"))
    _ddp = _world > 1
    if _ddp:
        _local_rank = int(os.environ["LOCAL_RANK"])
        _rank = int(os.environ["RANK"])
        torch.cuda.set_device(_local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{_local_rank}")
    else:
        _local_rank, _rank = 0, 0
        device = torch.device(args.device)
    _is_main = (_rank == 0)

    rng = random.Random(args.seed + _rank)  # per-rank RNG so anchor draws differ
    torch.manual_seed(args.seed)            # SAME weight init/order across ranks
    head_dtype = torch.float32 if args.head_dtype == "float32" else torch.bfloat16

    from transformers import AutoTokenizer

    print(f"[load] tokenizer + frozen target from {args.target}"
          + (" [gemma4 multimodal BF16]" if args.gemma4 else ""))
    tokenizer = AutoTokenizer.from_pretrained(args.target, trust_remote_code=True)
    if args.gemma4:
        target = load_gemma4_target(
            args.target, dtype=torch.bfloat16,
            attn_implementation=args.attn, device=device,
        )
    else:
        target = load_target_model(
            args.target, dtype=torch.bfloat16,
            attn_implementation=args.attn, device=device,
        )
    target.eval()
    target.requires_grad_(False)

    if args.gemma4:
        cfg = build_gemma4_head_config(
            block_size=args.block_size,
            attn_implementation=args.attn,
            causal_head=(args.head_type == "causal"),
            markov_rank=args.markov_rank,
            markov_head_type=args.markov_head_type,
            confidence_head=args.confidence_head,
            confidence_head_with_markov=args.confidence_with_markov,
        )  # softcap 30.0 baked in -> run_training_step auto-pins train==serve
    else:
        cfg = build_head_config(
            block_size=args.block_size,
            attn_implementation=args.attn,
            causal_head=(args.head_type == "causal"),  # diffusion = bidirectional (better for 1-pass chain draft)
            head_arch=args.head_arch,  # capacity A/B: ours (~1.39B) vs zlab (~1.73B) block dims
            markov_rank=args.markov_rank,            # 0 (default) = plain DFlash, byte-identical
            markov_head_type=args.markov_head_type,
            confidence_head=args.confidence_head,    # False (default) = byte-identical config/weights
            confidence_head_with_markov=args.confidence_with_markov,
        )
    cfg.eos_token_id = getattr(tokenizer, "eos_token_id", None)
    cfg.pad_token_id = getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", None)
    head = DFlashDraftModel(cfg).to(device=device, dtype=head_dtype)
    if args.grad_checkpoint:
        try:
            head.gradient_checkpointing_enable()
            if _is_main:
                print("[head] gradient checkpointing ENABLED (activation recompute)")
        except Exception as e:
            if _is_main:
                print(f"[head] gradient_checkpointing_enable failed: {e}")
    if args.resume:
        from safetensors.torch import load_file
        sd = load_file(os.path.join(args.resume, "model.safetensors"))
        missing, unexpected = head.load_state_dict(sd, strict=False)
        # Warm-start relaxation: when adding a Markov head onto a backbone-only
        # checkpoint, the markov_head.* keys are legitimately MISSING (fresh
        # init). Allow ONLY those; still abort on any other missing key or ANY
        # unexpected key (silent strict=False has masked bugs before). When
        # markov-rank==0 there are no markov keys, so this is a no-op and the
        # original exact-match contract holds byte-for-byte.
        # Warm-start relaxation: markov_head.* AND confidence_head.* keys are
        # legitimately MISSING (fresh init) when bolting a markov/confidence head
        # onto a backbone-only (or markov-only) checkpoint. Allow ONLY those;
        # still abort on any other missing key or ANY unexpected key. When
        # neither head is enabled there are no such keys, so this is a no-op and
        # the original exact-match contract holds byte-for-byte.
        _warmstart_prefixes = ("markov_head.", "confidence_head.")
        non_warmstart_missing = [
            k for k in missing if not k.startswith(_warmstart_prefixes)
        ]
        if non_warmstart_missing or unexpected:
            raise RuntimeError(
                f"[resume] head state_dict mismatch loading "
                f"{os.path.join(args.resume, 'model.safetensors')}: "
                f"missing={list(non_warmstart_missing)} unexpected={list(unexpected)} "
                f"(abort: silent strict=False has masked bugs before)"
            )
        if missing:
            print(f"[resume] loaded backbone from {args.resume}; "
                  f"{len(missing)} warm-start key(s) fresh-initialized: "
                  f"{list(missing)}")
        else:
            print(f"[resume] loaded head weights from {args.resume} (exact key match)")
    head.train()
    target_layer_ids = list(head.target_layer_ids)
    mask_token_id = cfg.dflash_config["mask_token_id"]
    pad_id = cfg.pad_token_id or 0

    markov_on = getattr(head, "markov_head", None) is not None
    conf_on = getattr(head, "confidence_head", None) is not None
    confidence_only = bool(args.confidence_only)
    n_markov = sum(p.numel() for p in head.markov_head.parameters()) if markov_on else 0
    n_conf = sum(p.numel() for p in head.confidence_head.parameters()) if conf_on else 0
    print(f"[head] markov_rank={getattr(head,'markov_rank',0)} "
          f"markov_head={'ON' if markov_on else 'OFF'}"
          + (f" ({n_markov/1e6:.1f}M params)" if markov_on else "")
          + f" | confidence_head={'ON' if conf_on else 'OFF'}"
          + (f" (with_markov={getattr(head.config,'confidence_head_with_markov',False)},"
             f" {n_conf} params)" if conf_on else ""))
    if confidence_only and not conf_on:
        raise RuntimeError(
            "--confidence-only requires a confidence head; pass --confidence-head "
            "(and resume a backbone whose markov head matches the frozen serve path)."
        )

    # Warm-start exempt set = params left TRAINABLE while the rest is frozen.
    #   confidence-only -> {confidence_head.}  (markov stays FROZEN == serve path;
    #                       BLOCKER1: keeping markov trainable would let the
    #                       confidence BCE leak grad into markov_w1 and drift the
    #                       TV label / break v7).
    #   joint/markov     -> {markov_head., confidence_head.}  (legacy warm-start).
    if confidence_only:
        warmstart_exempt = ("confidence_head.",)
    else:
        warmstart_exempt = ("markov_head.", "confidence_head.")

    def set_backbone_trainable(flag: bool):
        """Toggle grad on every param EXCEPT the warm-start-exempt head(s)
        (mode-aware: confidence-only keeps the markov head frozen)."""
        for name, p in head.named_parameters():
            if not name.startswith(warmstart_exempt):
                p.requires_grad_(flag)

    freeze_steps = (
        max(0, int(args.freeze_backbone_steps))
        if (markov_on or confidence_only)
        else 0
    )

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda_factory(args.steps, args.warmup, args.schedule)
    )

    # Resume optimizer + scheduler + step IF a training_state.pt sibling exists.
    # Continues the cosine schedule from the saved step (no LR re-warm, no
    # AdamW moment reset). If absent (e.g. a head that predates this fix, like
    # v4_final), weights are loaded but a FRESH schedule starts from step 0.
    resume_step = 0
    if args.resume and (confidence_only or args.fresh_optimizer):
        # Confidence-only OR joint --fresh-optimizer: adding FRESH confidence_head
        # params changes the optimizer's param groups, so a resumed training_state.pt
        # (saved before the head existed) no longer matches and load_state_dict would
        # size-mismatch (MINOR-3). Always start a FRESH optimizer + cosine schedule
        # from step 0 (backbone/markov weights are still warm-loaded above).
        _why = "confidence-only" if confidence_only else "fresh-optimizer (joint)"
        print(
            f"[resume] {_why}: FRESH optimizer + cosine schedule from "
            f"step 0 (ignoring any training_state.pt in {args.resume}; the new "
            f"confidence_head params don't match the resumed optimizer state)"
        )
    elif args.resume:
        ts_path = os.path.join(args.resume, "training_state.pt")
        if os.path.exists(ts_path):
            # our own trusted checkpoint -> weights_only=False (state dicts carry
            # non-tensor python objects in param_groups / scheduler state)
            state = torch.load(ts_path, map_location=device, weights_only=False)
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
            resume_step = int(state["step"])
            print(
                f"[resume] restored optimizer+scheduler+step from {ts_path}: "
                f"CONTINUING cosine schedule from step {resume_step} "
                f"(lr now {sched.get_last_lr()[0]:.2e})"
            )
        else:
            print(
                f"[resume] no training_state.pt in {args.resume}: weights-only "
                f"resume -> FRESH optimizer + cosine schedule from step 0"
            )

    print(f"[data] glob: {args.data} (re-globbed each epoch to pick up growing regen)")

    def example_stream():
        while True:  # loop over data indefinitely
            paths = sorted(glob.glob(args.data))   # re-glob each epoch: picks up new regen files
            any_yielded = False
            for obj in iter_jsonl(paths):
                if "messages" in obj:
                    ex = tokenize_conversation(
                        tokenizer, obj["messages"], obj.get("tools"), args.max_seq_len
                    )
                else:
                    ex = tokenize_example(
                        tokenizer, obj["prompt"], obj["completion"], args.max_seq_len
                    )
                if ex is not None:
                    any_yielded = True
                    yield ex
            if not any_yielded:
                raise RuntimeError("no usable training examples found")

    stream = example_stream()
    if _ddp:
        # rank-sharded consumption: each rank sees a disjoint 1/world slice of the
        # (infinite) example stream, so no example is double-counted across ranks.
        def _rank_shard(gen, rank, world):
            for i, x in enumerate(gen):
                if i % world == rank:
                    yield x
        stream = _rank_shard(stream, _rank, _world)
    buf: list[Example] = []
    step = resume_step
    accum = max(1, args.grad_accum)
    # Apply the warm-start freeze state for the current (possibly resumed) step.
    if freeze_steps > 0 and step < freeze_steps:
        set_backbone_trainable(False)
        print(f"[head] backbone FROZEN until step {freeze_steps} "
              f"(Markov-only warmup), then joint")
    while step < args.steps:
        # Unfreeze the backbone exactly once when the warmup window ends.
        if freeze_steps > 0 and step == freeze_steps:
            set_backbone_trainable(True)
            print(f"[head] step {step}: backbone UNFROZEN -> joint training")
        opt.zero_grad(set_to_none=True)
        micro_losses, micro_top1, micro_active, micro_anchors, n_ok = [], [], [], [], 0
        micro_conf, micro_cpred, micro_clabel = [], [], []
        micro_lk = []
        pos_hit_acc = [0.0]*(args.block_size-1); pos_n_acc = [0.0]*(args.block_size-1)
        cov_hit_acc = {Kc: [0.0]*(args.block_size-1) for Kc in (2,4,8)}
        for _ in range(accum):
            buf.clear()
            for _ in range(args.batch_size):
                buf.append(next(stream))
            input_ids, attn, lengths, comp_starts = collate(buf, pad_id, device)
            try:
                loss, metrics = run_training_step(
                    head=head,
                    target=target,
                    input_ids=input_ids,
                    attention_mask=attn,
                    lengths=lengths,
                    comp_starts=comp_starts,
                    target_layer_ids=target_layer_ids,
                    block_size=args.block_size,
                    mask_token_id=mask_token_id,
                    tkd=args.tkd,
                    gamma=args.gamma,
                    anchors_per_seq=args.anchors_per_seq,
                    rng=rng,
                    head_dtype=head_dtype,
                    block_fill=args.block_fill,
                    max_context=args.max_context,
                    lambda_conf=args.lambda_conf,
                    label_mode=args.label_mode,
                    confidence_only=confidence_only,
                    lk_weight=args.lk_loss,
                    l1_weight=args.l1_loss,
                    ce_weight=args.ce_loss,
                )
            except RuntimeError as e:
                print(f"[skip] step {step} micro: {e}")
                torch.cuda.empty_cache()
                continue
            (loss / accum).backward()
            micro_losses.append(metrics["loss"]); micro_top1.append(metrics["top1"])
            micro_active.append(metrics["active_positions"]); micro_anchors.append(metrics["num_anchors"])
            if metrics.get("conf_loss") is not None:
                micro_conf.append(metrics["conf_loss"])
                micro_cpred.append(metrics["conf_pred_mean"])
                micro_clabel.append(metrics["conf_label_mean"])
            if metrics.get("lk_loss") is not None:
                micro_lk.append(metrics["lk_loss"])
            for i,(h,c) in enumerate(zip(metrics["pos_top1"], metrics["pos_n"])):
                pos_hit_acc[i]+=h*c; pos_n_acc[i]+=c
            for Kc in (2,4,8):
                pk = metrics["pos_topk"][Kc]
                for i,c in enumerate(metrics["pos_n"]):
                    cov_hit_acc[Kc][i] += pk[i]*c
            n_ok += 1

        # DDP: decide skip COLLECTIVELY so all ranks stay in lockstep. If ANY rank
        # had all micro-batches OOM (n_ok==0), every rank skips this step together
        # -- otherwise a partial set of ranks would enter the grad allreduce and
        # deadlock on the collective mismatch.
        if _ddp:
            _nok = torch.tensor([n_ok], device=device, dtype=torch.int32)
            dist.all_reduce(_nok, op=dist.ReduceOp.MIN)
            if int(_nok.item()) == 0:
                if _is_main:
                    print(f"[skip] step {step}: a rank OOM'd all micro-batches")
                continue
        elif n_ok == 0:
            print(f"[skip] step {step}: all micro-batches OOM'd"); continue
        # Average head grads across ranks (target has no grad). Only params with a
        # grad participate; every rank has the same param set (identical head), so
        # the per-parameter allreduces are matched.
        if _ddp:
            for p in head.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad /= _world
        if args.grad_clip > 0:
            nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip)
        opt.step()
        sched.step()
        step += 1

        if step % args.log_every == 0 and _is_main:
            pos = [100*pos_hit_acc[i]/pos_n_acc[i] if pos_n_acc[i]>0 else 0.0 for i in range(len(pos_hit_acc))]
            pos_str = " ".join(f"{p:.0f}" for p in pos[:8])  # first 8 positions (the ones that matter)
            print(
                f"step {step:6d} | loss {sum(micro_losses)/n_ok:.4f} | "
                f"top1 {100*sum(micro_top1)/n_ok:5.1f}% | "
                f"lr {sched.get_last_lr()[0]:.2e} | "
                f"eff_batch {n_ok*args.batch_size*_world} | "
                f"pos1-8% {pos_str}"
            )
            # confidence head diagnostics (honest signal: is the head moving off
            # init? pred vs label mean should track; conf_loss should fall).
            if micro_conf:
                print(
                    f"         conf_loss {sum(micro_conf)/len(micro_conf):.4f} | "
                    f"pred {sum(micro_cpred)/len(micro_cpred):.3f} | "
                    f"label {sum(micro_clabel)/len(micro_clabel):.3f}"
                )
            if micro_lk:
                # mean accept = exp(-lk); higher is better. This is the direct
                # quantity --lk-loss optimizes (T=1 acceptance rate).
                lk_mean = sum(micro_lk)/len(micro_lk)
                print(
                    f"         lk_loss {lk_mean:.4f} | "
                    f"mean_accept(exp-lk) {math.exp(-lk_mean):.3f}"
                )
            # top-K coverage curves (tree-relevant) + coarse tree-len proxy.
            cov = {Kc: [cov_hit_acc[Kc][i]/pos_n_acc[i] if pos_n_acc[i]>0 else 0.0
                        for i in range(len(pos_n_acc))] for Kc in (2,4,8)}
            for Kc in (2,4,8):
                cstr = " ".join(f"{100*c:.0f}" for c in cov[Kc][:8])
                print(f"         cov@{Kc} p1-8% {cstr}")
            # expected_tree_len(4) = sum_p prod_{j<=p} cov4[j] (KILL-only sanity,
            # NOT the gate): cumulative-product proxy for tree accept-length.
            etl=0.0; pr=1.0
            for c in cov[4]:
                pr*=c; etl+=pr
            print(f"         tree_len@4(proxy) {etl:.2f}")
        if step % args.save_every == 0 and _is_main:
            save_checkpoint(head, args.out, opt, sched, step)

    if _is_main:
        save_checkpoint(head, args.out, opt, sched, step)
        print("[done] training complete")
    if _ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()


# =============================================================================
# AMBIGUITIES / ASSUMPTIONS for the reviewer
# =============================================================================
# #1 (BIGGEST) Block fill = mask vs teacher-forced.
#    The task prompt described noise_embedding as the teacher-forced ground
#    truth [x_a, x_{a+1}, ..., x_{a+block_size-2}].  But spec_generate (which
#    the task also says to mirror EXACTLY) fills the non-anchor block slots
#    with mask_token_id on the first pass and slices self(...)[:, -block_size+1:]
#    -- under THAT slice, output position p predicts x_{a+p} while its own
#    input would be x_{a+p} if teacher-forced => label leak, and a train/infer
#    skew because inference always sees masks.  The paper Appendix D also says
#    mask-token embeddings.  => default --block-fill mask (leak-free, paper- and
#    inference-faithful).  --block-fill teacher reproduces the prompt's literal
#    wording for A/B but is not recommended.  PLEASE CONFIRM the mask default.
#
# #2 spec_generate passes is_causal=False; our causal-head TRAINING uses the
#    block-causal mask (is_causal defaults to config.dflash_config.causal_head
#    = True).  The is_causal=False in the reference's generic spec_generate is
#    for the bidirectional DFlash variant; the JetSpec causal head must train
#    causally (paper Fig.5 / Appendix D).  spec_generate is left untouched.
#
# #3 Context = full verified prefix features target_feat[0:a] (anchor excluded
#    from context; it enters via its embedding at block pos 0), matching
#    spec_generate's target_hidden = prefix features and output_ids[start]=anchor.
#    --max-context can cap this for memory; rope relative offsets are preserved
#    by left-padding + contiguous position_ids.
#
# #4 target_layer_ids default [1,16,31,46,61] (from the project spec / z-lab
#    config) rather than build_target_layer_ids(64,5); extract_context_feature
#    uses hidden_states[lid+1], i.e. the OUTPUT of those target layers.
#
# #5 Multimodal target accessor: target_hidden_states tries target.model first
#    (text backbone, skips full-vocab logits).  Verify on the real
#    Qwen3_5ForConditionalGeneration that target.model(input_ids=...) returns
#    text hidden_states; if the text stack is nested deeper (e.g.
#    target.model.language_model), adjust get_*/target_hidden_states.
#
# #6 Head trained in float32 by default for stable KL; weights saved as bf16
#    (model.safetensors) to match the published head / vLLM expectations.
#
# #7 --head-arch zlab is a CAPACITY A/B only: it matches z-lab's transformer
#    block DIMS (num_attention_heads 40->32, intermediate_size 12288->17408;
#    kv_heads/head_dim/num_layers coincide). It deliberately does NOT copy
#    z-lab's sliding-window attention (their config: use_sliding_window=true,
#    sliding_window=2048, layer_types = 4x sliding + 1x full). We hold the head
#    TYPE constant (full_attention + causal_head=true) so the only moving part
#    is parameter count. At our training contexts (max-context<=512 << 2048)
#    SWA would be a no-op anyway, but the saved config.json will say
#    full_attention -- a faithful capacity twin, not a byte-identical clone of
#    z-lab's config.json.
# =============================================================================
