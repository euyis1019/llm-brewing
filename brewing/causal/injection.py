"""Same-prompt injection experiments (paper Appendix E.2 and E.3).

  - fjc_injection:    Overprocessed samples, FJC state injected at FJC + k
  - fpcl_reinjection: Unresolved samples, FPCL state injected at layer L - k

The injected state is (1 - alpha) * h_target + alpha * h_source. Resolved
samples receive the same intervention as a control.
"""

from __future__ import annotations

from typing import Any

from brewing.schema import (
    CausalValidationResult, DiagnosticResult, HiddenStateCache, Outcome,
    Sample, SampleCausalResult,
)
from .backend import InterventionBackend, InterventionRequest
from .base import CausalValidator, register_validator

DIGITS = [str(d) for d in range(10)]


class _SamePromptInjection(CausalValidator):
    source: str            # diagnostic field giving the source layer
    outcome: Outcome       # failure type being tested
    default_layers: list[int]

    def target_layer(self, source_layer: int, k: int, n_layers: int) -> int:
        raise NotImplementedError

    def run(
        self,
        samples: list[Sample],
        cache: HiddenStateCache,
        diagnostics: DiagnosticResult,
        backend: InterventionBackend,
        *,
        config: dict | None = None,
        **kwargs: Any,
    ) -> CausalValidationResult:
        config = config or {}
        ks = config.get("layers", self.default_layers)
        mode = config.get("injection_mode", "alpha_blend")
        alpha = config.get("alpha", 0.3)
        initially_incorrect_only = config.get("initially_incorrect_only", False)
        answer_space = config.get("answer_space", DIGITS)
        limits = {
            self.outcome: config.get("max_samples", 50),
            Outcome.RESOLVED: config.get("max_controls", 25),
        }

        by_id = {s.id: s for s in samples}
        index = {sid: i for i, sid in enumerate(cache.sample_ids)}
        picked = []
        for outcome, limit in limits.items():
            group = [
                d for d in diagnostics.sample_diagnostics
                if d.outcome == outcome and getattr(d, self.source) is not None
                and d.sample_id in by_id and d.sample_id in index
                and (
                    not initially_incorrect_only
                    or outcome == Outcome.RESOLVED
                    or d.model_output != by_id[d.sample_id].answer
                )
            ]
            picked += group[:limit]

        results: list[SampleCausalResult] = []
        summary: dict[str, Any] = {}
        for k in ks:
            requests, chosen = [], []
            for d in picked:
                src = getattr(d, self.source)
                tgt = self.target_layer(src, k, cache.n_layers)
                if not 0 <= tgt < cache.n_layers:
                    continue
                states = cache.hidden_states[index[d.sample_id]]
                prompt = by_id[d.sample_id].prompt
                requests.append(InterventionRequest(
                    sample_id=d.sample_id,
                    source_prompt=prompt,
                    target_prompt=prompt,
                    source_hidden=states[src],
                    target_layer=tgt,
                    target_position=-1,
                    answer_space=answer_space,
                    baseline_subtract=False,
                    injection_mode=mode,
                    injection_alpha=alpha,
                    target_original_hidden=states[tgt],
                ))
                chosen.append((d, src, tgt))

            counts = {o: [0, 0] for o in limits}
            for (d, src, tgt), r in zip(chosen, backend.run_interventions(requests)):
                correct = r.intervened_output == by_id[d.sample_id].answer
                counts[d.outcome][0] += correct
                counts[d.outcome][1] += 1
                results.append(SampleCausalResult(
                    sample_id=d.sample_id, selected=True,
                    source_layer=src, target_layer=tgt,
                    original_output=r.original_output,
                    intervened_output=r.intervened_output,
                    intervened_correct=correct,
                    extras={"k": k, "outcome": d.outcome.value},
                ))
            summary[f"k_{k}"] = {
                o.value: {"correct": c, "n": n, "rate": c / n if n else None}
                for o, (c, n) in counts.items()
            }

        return CausalValidationResult(
            experiment=self.name,
            model_id=cache.model_id,
            eval_dataset_id=diagnostics.eval_dataset_id,
            benchmark=diagnostics.benchmark,
            subset=diagnostics.subset,
            sample_results=results,
            summary=summary,
        )


@register_validator
class FJCInjection(_SamePromptInjection):
    name = "fjc_injection"
    source = "fjc"
    outcome = Outcome.OVERPROCESSED
    default_layers = [2, 4, 6]

    def target_layer(self, source_layer: int, k: int, n_layers: int) -> int:
        return source_layer + k


@register_validator
class FPCLReinjection(_SamePromptInjection):
    name = "fpcl_reinjection"
    source = "fpcl"
    outcome = Outcome.UNRESOLVED
    default_layers = [4, 3, 2]

    def target_layer(self, source_layer: int, k: int, n_layers: int) -> int:
        return n_layers - k
