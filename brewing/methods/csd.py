"""Context-Stripped Decoding (CSD) — Information Readiness (Φ_C).

Responsible for: determining at which layer the model can internally decode
the answer from its hidden state alone (without source-code context).

NOT responsible for: hidden state extraction (that's cache_builder),
outcome classification (that's diagnostics/), or model loading.

Model-online, training-free method.
For each sample and each layer:
  1. Use pre-extracted hidden state h^ℓ from source prompt (via HiddenStateCache)
  2. Inject h^ℓ into target prompt (question only, no code context)
  3. Continue forward from layer ℓ+1
  4. Compare output against answer (with baseline subtraction)

Two execution paths:
  - Batch path: uses patchscope_lens (nnsight_ops) — faster, preferred.
  - Per-sample fallback: uses manual HF forward hooks — slower.
    Used when nnsight tracing fails.

Both paths operate in logit space for baseline subtraction.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from brewing.schema import (
    Granularity, HiddenStateCache, MethodConfig, MethodRequirements,
    MethodResult, Sample, SampleMethodResult, SingleTokenRequirement,
)
from brewing.methods.base import ModelOnlineMethod
from brewing.registry import register_method
from brewing.resources import ResourceKey, ResourceManager

logger = logging.getLogger(__name__)

DEFAULT_TARGET_PROMPT = '# The value of x is "'
RESIDUAL_CLASS = "other"
VALID_RESIDUAL_AGGS = ("logmeanexp", "max", "weighted_logsumexp")


def _extract_sample_target_prompt(
    sample: Sample,
    fallback: str = DEFAULT_TARGET_PROMPT,
) -> str:
    """Extract the trailing question suffix from a sample prompt.

    CUE-Bench prompts end with a line such as ``# The value of y is "`` or
    ``# The value of result is "``. Using this suffix as the CSD target
    prompt preserves the queried variable name while stripping all source
    code context.
    """
    lines = [ln.strip() for ln in sample.prompt.splitlines() if ln.strip()]
    if lines and lines[-1].startswith("# The value of "):
        return lines[-1]
    return fallback


def _score_layer_logits(
    full_logits: np.ndarray,
    baseline_full_logits: np.ndarray,
    answer_token_ids: list[int],
    answer_space: list[str],
    answer: str,
    *,
    include_residual: bool = False,
    residual_agg: str = "logmeanexp",
) -> tuple[str, float, np.ndarray, float]:
    """Score a single layer's logits with baseline subtraction.

    Args:
        full_logits: (vocab_size,) patched forward-pass logits.
        baseline_full_logits: (vocab_size,) unpatched target-prompt logits.
        answer_token_ids: Token IDs for the concrete digit classes (0-9).
        answer_space: List of class labels (10 digits, or 10 digits + "other").
        answer: Ground-truth label string for this sample.
        include_residual: If True, compute an 11th non-digit residual logit
            over V \\ D using scale-invariant aggregation so that zero signal
            (full_logits == baseline_full_logits) yields a uniform 1/11
            distribution.
        residual_agg: Aggregation over non-digit baseline-subtracted logits:
            ``"logmeanexp"`` (default), ``"max"``, or ``"weighted_logsumexp"``.

    Returns:
        ``(pred_label, correct, norm_probs, non_digit_prob)``
    """
    full_logits = np.asarray(full_logits, dtype=np.float64)
    baseline_full_logits = np.asarray(baseline_full_logits, dtype=np.float64)

    # Full-vocabulary non-digit probability mass (diagnostic extra)
    full_shifted = full_logits - np.max(full_logits)
    full_exp = np.exp(full_shifted)
    full_sum = float(np.sum(full_exp))
    digit_sum = float(np.sum(full_exp[answer_token_ids]))
    non_digit_prob = 1.0 - (digit_sum / full_sum)

    if not include_residual:
        answer_logits = full_logits[answer_token_ids]
        baseline_answer_logits = baseline_full_logits[answer_token_ids]
        scores = answer_logits - baseline_answer_logits
    else:
        if answer_space[-1] != RESIDUAL_CLASS or len(answer_space) != len(answer_token_ids) + 1:
            raise ValueError(
                f"include_residual=True requires answer_space to be {len(answer_token_ids)} "
                f"digit classes followed by {RESIDUAL_CLASS!r}, got {answer_space}."
            )
        z_csd = full_logits - baseline_full_logits
        digit_scores = z_csd[answer_token_ids]

        non_digit_mask = np.ones(len(z_csd), dtype=bool)
        non_digit_mask[answer_token_ids] = False
        nd_scores = z_csd[non_digit_mask]

        if nd_scores.size == 0:
            residual_score = float("-inf")
        elif residual_agg == "logmeanexp":
            m = float(np.max(nd_scores))
            residual_score = float(m + np.log(np.mean(np.exp(nd_scores - m))))
        elif residual_agg == "max":
            residual_score = float(np.max(nd_scores))
        elif residual_agg == "weighted_logsumexp":
            base_nd = baseline_full_logits[non_digit_mask]
            base_max = float(np.max(base_nd))
            log_p_base_nd = (base_nd - base_max) - np.log(
                np.sum(np.exp(base_nd - base_max))
            )
            combined = log_p_base_nd + nd_scores
            c_max = float(np.max(combined))
            residual_score = float(c_max + np.log(np.sum(np.exp(combined - c_max))))
        else:
            raise ValueError(
                f"Invalid residual_agg={residual_agg!r}. Must be one of {VALID_RESIDUAL_AGGS}."
            )

        scores = np.append(digit_scores, residual_score)

    pred_idx = int(np.argmax(scores))
    pred_label = answer_space[pred_idx]
    correct = float(pred_label == answer)

    exp_adj = np.exp(scores - np.max(scores))
    norm_probs = exp_adj / np.sum(exp_adj)

    return pred_label, correct, norm_probs, non_digit_prob


class CSD(ModelOnlineMethod):
    """Context-Stripped Decoding for information readiness."""

    name = "csd"

    def _requirements(self) -> MethodRequirements:
        return MethodRequirements(
            needs_answer_space=False,
            single_token_answer=SingleTokenRequirement.PREFERRED,
            trained=False,
        )

    def run(
        self,
        config: MethodConfig,
        eval_samples: list[Sample],
        eval_cache: HiddenStateCache,
        resources: ResourceManager,
        model: Any = None,
        train_samples: list[Sample] | None = None,
        train_cache: HiddenStateCache | None = None,
    ) -> MethodResult:
        target_prompt = config.config.get("target_prompt", DEFAULT_TARGET_PROMPT)
        include_residual = bool(config.config.get("include_residual", False))
        residual_agg = config.config.get("residual_agg", "logmeanexp")
        use_sample_target_prompt = bool(config.config.get("use_sample_target_prompt", False))

        if residual_agg not in VALID_RESIDUAL_AGGS:
            raise ValueError(
                f"Invalid residual_agg={residual_agg!r}. Must be one of {VALID_RESIDUAL_AGGS}."
            )

        answer_space = list(config.config.get("answer_space", [str(d) for d in range(10)]))
        if include_residual and RESIDUAL_CLASS not in answer_space:
            answer_space = answer_space + [RESIDUAL_CLASS]
        n_layers = eval_cache.n_layers

        if model is None:
            raise ValueError("CSD requires a model to be loaded (model-online method)")

        # Try batch patchscope_lens first (much faster)
        try:
            sample_results = self._run_batch_patchscope(
                model, eval_samples, eval_cache,
                target_prompt, answer_space, n_layers,
                include_residual=include_residual,
                residual_agg=residual_agg,
                use_sample_target_prompt=use_sample_target_prompt,
            )
        except Exception as e:
            logger.warning("Batch patchscope failed (%s), falling back to per-sample", e, exc_info=True)
            sample_results = self._run_per_sample(
                model, eval_samples, eval_cache,
                target_prompt, answer_space, n_layers,
                include_residual=include_residual,
                residual_agg=residual_agg,
                use_sample_target_prompt=use_sample_target_prompt,
            )

        return MethodResult(
            method=self.name,
            model_id=eval_cache.model_id,
            granularity=Granularity.PER_SAMPLE,
            eval_dataset_id=config.config.get("eval_dataset_id", "unknown"),
            sample_results=sample_results,
        )

    # Batch size for chunked patchscope: balance memory vs speed.
    # With 2×A100-80GB and a 9B model, ~64 samples per chunk is safe.
    PATCHSCOPE_CHUNK_SIZE: int = 64

    def _run_batch_patchscope(
        self,
        model: Any,
        eval_samples: list[Sample],
        eval_cache: HiddenStateCache,
        target_prompt: str,
        answer_space: list[str],
        n_layers: int,
        *,
        include_residual: bool = False,
        residual_agg: str = "logmeanexp",
        use_sample_target_prompt: bool = False,
    ) -> list[SampleMethodResult]:
        """Chunked-batch patchscope_lens: process CHUNK_SIZE samples per call.

        Groups samples by target prompt (1 group when
        ``use_sample_target_prompt=False``, or one group per unique queried
        variable suffix when ``use_sample_target_prompt=True``), computes
        full-vocab baseline logits per group, and restores original sample
        order.
        """
        import torch
        from brewing.nnsight_ops import patchscope_lens, TargetPrompt

        tokenizer = model.tokenizer
        digit_classes = answer_space[:-1] if include_residual else answer_space
        answer_token_ids = self._get_answer_token_ids(tokenizer, digit_classes)

        prompt_groups: dict[str, list[int]] = {}
        for i, sample in enumerate(eval_samples):
            tp = (
                _extract_sample_target_prompt(sample, fallback=target_prompt)
                if use_sample_target_prompt
                else target_prompt
            )
            prompt_groups.setdefault(tp, []).append(i)

        chunk = self.PATCHSCOPE_CHUNK_SIZE
        layers = list(range(n_layers))
        results_by_index: list[SampleMethodResult | None] = [None] * len(eval_samples)

        for tp, indices in prompt_groups.items():
            target = TargetPrompt(tp, -1)
            baseline_full_logits = self._get_baseline_full_logits_nnsight(model, tp)

            for start in range(0, len(indices), chunk):
                chunk_indices = indices[start:start + chunk]
                h_batch = eval_cache.hidden_states[chunk_indices]  # (B, L, D)
                latents = torch.tensor(
                    h_batch, dtype=torch.float32
                ).permute(1, 0, 2)  # (L, B, D)

                logits_all = patchscope_lens(
                    nn_model=model,
                    source_prompts=None,
                    target_patch_prompts=target,
                    layers=layers,
                    latents=latents,
                    return_logits=True,
                )
                batch_logits_np = logits_all.detach().cpu().float().numpy()

                for b, sample_idx in enumerate(chunk_indices):
                    sample = eval_samples[sample_idx]
                    logits_np = batch_logits_np[b]  # (n_layers, vocab_size)

                    layer_vals = np.zeros(n_layers)
                    layer_preds: list[str] = []
                    layer_confs = np.zeros((n_layers, len(answer_space)))
                    layer_non_digit = np.zeros(n_layers)

                    for layer_idx in range(n_layers):
                        pred_label, correct, norm_probs, nd_prob = _score_layer_logits(
                            logits_np[layer_idx],
                            baseline_full_logits,
                            answer_token_ids,
                            answer_space,
                            sample.answer,
                            include_residual=include_residual,
                            residual_agg=residual_agg,
                        )
                        layer_vals[layer_idx] = correct
                        layer_preds.append(pred_label)
                        layer_confs[layer_idx] = norm_probs
                        layer_non_digit[layer_idx] = nd_prob

                    results_by_index[sample_idx] = SampleMethodResult(
                        sample_id=sample.id,
                        layer_values=layer_vals,
                        layer_predictions=layer_preds,
                        layer_confidences=layer_confs,
                        extras={
                            "layer_non_digit_probs": layer_non_digit.tolist(),
                            "target_prompt": tp,
                        },
                    )

        return [r for r in results_by_index if r is not None]

    def _run_per_sample(
        self,
        model: Any,
        eval_samples: list[Sample],
        eval_cache: HiddenStateCache,
        target_prompt: str,
        answer_space: list[str],
        n_layers: int,
        *,
        include_residual: bool = False,
        residual_agg: str = "logmeanexp",
        use_sample_target_prompt: bool = False,
    ) -> list[SampleMethodResult]:
        """Fallback: per-sample, per-layer patchscope using manual hook injection."""
        import torch

        tokenizer = model.tokenizer
        digit_classes = answer_space[:-1] if include_residual else answer_space
        answer_token_ids = self._get_answer_token_ids(tokenizer, digit_classes)

        baseline_cache: dict[str, np.ndarray] = {}
        sample_results: list[SampleMethodResult] = []

        param = next(model.parameters())
        device, dtype = param.device, param.dtype

        for i, sample in enumerate(eval_samples):
            tp = (
                _extract_sample_target_prompt(sample, fallback=target_prompt)
                if use_sample_target_prompt
                else target_prompt
            )
            if tp not in baseline_cache:
                baseline_cache[tp] = self._get_baseline_full_logits_manual(
                    model, tokenizer, tp
                )
            baseline_full_logits = baseline_cache[tp]

            h_all = eval_cache.hidden_states[i]  # (L, D)
            layer_vals = np.zeros(n_layers)
            layer_preds: list[str] = []
            layer_confs = np.zeros((n_layers, len(answer_space)))
            layer_non_digit = np.zeros(n_layers)

            for layer_idx in range(n_layers):
                h = torch.tensor(
                    h_all[layer_idx], dtype=dtype
                ).to(device)

                target_inputs = tokenizer(
                    tp, return_tensors="pt"
                ).to(h.device)
                patch_pos = target_inputs.input_ids.shape[1] - 1

                def make_hook(h_src, pos):
                    def hook_fn(module, input, output):
                        hidden = output[0] if isinstance(output, tuple) else output
                        if hidden.shape[1] > pos:
                            hidden[0, pos, :] = h_src
                        return (hidden,) + output[1:] if isinstance(output, tuple) else hidden
                    return hook_fn

                hook = model.model.layers[layer_idx].register_forward_hook(
                    make_hook(h, patch_pos)
                )
                try:
                    with torch.no_grad():
                        outputs = model(**target_inputs)
                    logits = outputs.logits[0, -1].cpu().float().numpy()
                finally:
                    hook.remove()

                pred_label, correct, norm_probs, nd_prob = _score_layer_logits(
                    logits,
                    baseline_full_logits,
                    answer_token_ids,
                    answer_space,
                    sample.answer,
                    include_residual=include_residual,
                    residual_agg=residual_agg,
                )

                layer_vals[layer_idx] = correct
                layer_preds.append(pred_label)
                layer_confs[layer_idx] = norm_probs
                layer_non_digit[layer_idx] = nd_prob

            sample_results.append(SampleMethodResult(
                sample_id=sample.id,
                layer_values=layer_vals,
                layer_predictions=layer_preds,
                layer_confidences=layer_confs,
                extras={
                    "layer_non_digit_probs": layer_non_digit.tolist(),
                    "target_prompt": tp,
                },
            ))

        return sample_results

    def _get_baseline_full_logits_nnsight(
        self,
        model: Any,
        target_prompt: str,
    ) -> np.ndarray:
        """Get full-vocabulary baseline logits using nnsight tracing."""
        from brewing.nnsight_ops import get_logits as _get_logits
        with model.trace(target_prompt) as tracer:
            logits = _get_logits(model)[:, -1, :].cpu().save()
        return logits[0].detach().cpu().float().numpy()  # (vocab_size,)

    def _get_baseline_full_logits_manual(
        self,
        model: Any,
        tokenizer: Any,
        target_prompt: str,
    ) -> np.ndarray:
        """Get full-vocabulary baseline logits using direct HF forward pass."""
        import torch
        inputs = tokenizer(target_prompt, return_tensors="pt").to(
            next(model.parameters()).device
        )
        with torch.no_grad():
            outputs = model(**inputs)
        return outputs.logits[0, -1].cpu().float().numpy()  # (vocab_size,)

    def _get_baseline_logits_nnsight(
        self,
        model: Any,
        target_prompt: str,
        answer_token_ids: list[int],
    ) -> np.ndarray:
        """Get baseline answer logits using nnsight tracing."""
        logits_np = self._get_baseline_full_logits_nnsight(model, target_prompt)
        return np.array([logits_np[tid] for tid in answer_token_ids])

    def _get_baseline_logits_manual(
        self,
        model: Any,
        tokenizer: Any,
        target_prompt: str,
        answer_token_ids: list[int],
    ) -> np.ndarray:
        """Get baseline answer logits using direct HF forward pass."""
        logits = self._get_baseline_full_logits_manual(model, tokenizer, target_prompt)
        return np.array([logits[tid] for tid in answer_token_ids])

    @staticmethod
    def _get_answer_token_ids(tokenizer: Any, answer_space: list[str]) -> list[int]:
        """Get token IDs for each answer in the answer space."""
        ids = []
        for ans in answer_space:
            tids = tokenizer.encode(ans, add_special_tokens=False)
            ids.append(tids[-1] if tids else 0)
        return ids


# Register
register_method("csd", CSD)
