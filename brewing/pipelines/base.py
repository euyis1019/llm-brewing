"""PipelineBase — shared S0/S1 logic for all pipeline modes.

Extracts the resolve-or-build patterns for datasets and hidden-state
caches from the former Orchestrator, so pipeline subclasses can reuse
them without copy-paste.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from brewing.schema import (
    DatasetManifest,
    DatasetPurpose,
    HiddenStateCache,
    RunConfig,
    Sample,
)
from brewing.registry import get_benchmark
from brewing.resources import ResourceKey, ResourceManager

logger = logging.getLogger(__name__)


class PipelineBase(ABC):
    """Abstract base for all pipeline modes."""

    def __init__(
        self,
        config: RunConfig,
        resources: ResourceManager,
        benchmark: Any,
    ):
        self.config = config
        self.resources = resources
        self.benchmark = benchmark
        self.subsets = config.subsets or benchmark.subset_names

    @abstractmethod
    def run(self, model: Any = None, tokenizer: Any = None) -> dict[str, Any]:
        """Execute this pipeline mode. Returns a summary dict."""
        ...

    # -----------------------------------------------------------------
    # Shared helpers
    # -----------------------------------------------------------------

    def make_key(self, task: str, split: str, **overrides: Any) -> ResourceKey:
        """Build a ResourceKey from config + task/split."""
        return ResourceKey(
            benchmark=self.config.benchmark_path_safe,
            split=split,
            task=task,
            seed=self.config.seed,
            model_id=overrides.get("model_id", self.config.model_id),
            method=overrides.get("method"),
        )

    # -----------------------------------------------------------------
    # S0: Resolve/build dataset
    # -----------------------------------------------------------------

    def resolve_dataset(
        self,
        subset_name: str,
        key: ResourceKey,
        purpose: DatasetPurpose = DatasetPurpose.EVAL,
    ) -> tuple[DatasetManifest, list[Sample]]:
        """S0: Resolve or build a dataset (eval or train)."""
        existing = self.resources.resolve_dataset(key)
        if existing is not None:
            return existing

        if self.config.use_fixture:
            from brewing.benchmarks.cue_bench import FIXTURE_SAMPLES
            samples = [s for s in FIXTURE_SAMPLES if s.subset == subset_name]
        elif self.config.data_dir:
            from brewing.benchmarks.cue_bench import load_generated_dataset
            split = purpose.value if purpose != DatasetPurpose.CALIBRATION else None
            samples = load_generated_dataset(
                Path(self.config.data_dir), subset_name, split=split,
            )
        else:
            try:
                from brewing.benchmarks.cue_bench import generate_and_convert
                samples = generate_and_convert(
                    subset_name,
                    seed=self.config.seed,
                    samples_per_config=self.config.samples_per_config,
                )
            except ImportError as e:
                raise RuntimeError(
                    f"datagen module not available for '{subset_name}': {e}"
                ) from e
            except ValueError as e:
                raise RuntimeError(
                    f"datagen failed for '{subset_name}': {e}"
                ) from e

        manifest = DatasetManifest(
            dataset_id=key.dataset_id,
            purpose=purpose,
            benchmark=self.config.benchmark,
            subset=subset_name,
            sample_ids=[s.id for s in samples],
            generation_config={
                "seed": self.config.seed,
                "samples_per_config": self.config.samples_per_config,
            },
            seed=self.config.seed,
        )

        self.resources.save_dataset(key, manifest, samples)
        return manifest, samples

    def resolve_residual_dataset(
        self,
        subset_name: str,
        key: ResourceKey,
        samples_per_config: int | None = None,
    ) -> tuple[DatasetManifest, list[Sample]]:
        """S0: Resolve or generate the multi-digit residual ('other') training split."""
        existing = self.resources.resolve_dataset(key)
        if existing is not None:
            return existing

        from brewing.benchmarks.cue_bench.datagen.residual import (
            DEFAULT_SAMPLES_PER_CONFIG,
            RESIDUAL_CLASS,
            generate_residual_samples,
        )

        spc = samples_per_config or DEFAULT_SAMPLES_PER_CONFIG
        samples = generate_residual_samples(
            subset_name,
            seed=self.config.seed,
            samples_per_config=spc,
        )
        manifest = DatasetManifest(
            dataset_id=key.dataset_id,
            purpose=DatasetPurpose.TRAIN,
            benchmark=self.config.benchmark,
            subset=subset_name,
            sample_ids=[s.id for s in samples],
            generation_config={
                "seed": self.config.seed,
                "samples_per_config": spc,
                "split": "train_residual",
                "residual_class": RESIDUAL_CLASS,
            },
            seed=self.config.seed,
        )
        self.resources.save_dataset(key, manifest, samples)
        return manifest, samples

    # -----------------------------------------------------------------
    # S1: Resolve/build hidden-state cache
    # -----------------------------------------------------------------

    def resolve_hidden_cache(
        self,
        key: ResourceKey,
        samples: list[Sample],
        model: Any,
        tokenizer: Any,
    ) -> HiddenStateCache:
        """S1: Resolve or build hidden state cache."""
        existing = self.resources.resolve_cache(key)
        if existing is not None:
            return existing

        if model is not None and tokenizer is not None:
            from brewing.cache_builder import build_hidden_cache
            cache = build_hidden_cache(
                model=model,
                tokenizer=tokenizer,
                samples=samples,
                model_id=self.config.model_id,
                batch_size=self.config.batch_size,
                device=self.config.device,
            )
        else:
            raise RuntimeError(
                "Model and tokenizer are required to build hidden state cache "
                f"but were not provided. model={model}, tokenizer={tokenizer}"
            )

        self.resources.save_cache(key, cache)
        return cache
