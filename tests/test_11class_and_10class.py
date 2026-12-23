"""Unit tests covering both the 11-class (paper-aligned) and 10-class pipelines."""

from __future__ import annotations

import importlib.util
import json
import py_compile
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from brewing.benchmarks.cue_bench.datagen.base import exec_verify
from brewing.benchmarks.cue_bench.datagen.residual import (
    DEFAULT_SAMPLES_PER_CONFIG,
    RESIDUAL_CLASS,
    generate_residual_samples,
)
from brewing.causal.backend import FakeInterventionBackend
from brewing.causal.injection import FPCLReinjection
from brewing.cli import _all_caches_exist, load_config
from brewing.diagnostics.metrics import compute_csd_tail_confidence
from brewing.diagnostics.outcome import classify_outcome
from brewing.methods.csd import (
    CSD,
    DEFAULT_TARGET_PROMPT,
    _extract_sample_target_prompt,
    _score_layer_logits,
)
from brewing.methods.linear_probing import (
    DIGIT_CLASSES,
    ELEVEN_CLASSES,
    LinearProbing,
    SklearnLinearProbe,
)
from brewing.pipelines.eval import EvalPipeline
from brewing.pipelines.train import TrainPipeline
from brewing.registry import get_benchmark
from brewing.resources import ResourceKey, ResourceManager
from brewing.schema import (
    DiagnosticResult,
    FitArtifact,
    FitPolicy,
    HiddenStateCache,
    MethodConfig,
    Outcome,
    RunConfig,
    Sample,
    SampleDiagnostic,
    SampleMethodResult,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


class _FakeClf:
    """Minimal pickleable sklearn-like linear classifier for torch/sklearn-free tests."""

    def __init__(self, classes: np.ndarray, weights: np.ndarray):
        self.classes_ = np.asarray(classes, dtype=np.int64)
        self.weights = np.asarray(weights, dtype=np.float64)  # (C, D)
        self.n_iter_ = np.array([7])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = X @ self.weights.T
        logits = logits - logits.max(axis=1, keepdims=True)
        exps = np.exp(logits)
        return exps / exps.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def _make_synthetic_samples(
    n_per_class: int,
    classes: list[str],
    prefix: str = "s",
) -> list[Sample]:
    samples: list[Sample] = []
    idx = 0
    for cls in classes:
        for _ in range(n_per_class):
            samples.append(
                Sample(
                    id=f"{prefix}_{idx}",
                    benchmark="CUE-Bench",
                    subset="value_tracking",
                    prompt=f'x = {cls}\n# The value of x is "',
                    answer=cls,
                )
            )
            idx += 1
    return samples


def _make_separable_cache(
    samples: list[Sample],
    answer_space: list[str],
    n_layers: int = 3,
    hidden_dim: int = 16,
    seed: int = 0,
) -> HiddenStateCache:
    rng = np.random.default_rng(seed)
    n_samples = len(samples)
    h = rng.normal(0.0, 0.1, size=(n_samples, n_layers, hidden_dim)).astype(np.float32)
    cls_to_idx = {c: i for i, c in enumerate(answer_space)}
    for i, s in enumerate(samples):
        c_idx = cls_to_idx[s.answer]
        h[i, :, c_idx] += 5.0
    return HiddenStateCache(
        model_id="test/model",
        sample_ids=[s.id for s in samples],
        hidden_states=h,
        model_predictions=[s.answer for s in samples],
    )


# ---------------------------------------------------------------------------
# 1. Residual multi-digit datagen
# ---------------------------------------------------------------------------

ALL_TASKS = [
    "value_tracking",
    "computing",
    "conditional",
    "function_call",
    "loop",
    "loop_unrolled",
]


def test_residual_datagen_all_tasks_valid_and_disjoint():
    data_dir = REPO_ROOT / "brewing" / "benchmarks" / "cue_bench" / "data"
    for task in ALL_TASKS:
        samples = generate_residual_samples(
            task, seed=42, samples_per_config=DEFAULT_SAMPLES_PER_CONFIG
        )
        assert len(samples) == 27 * DEFAULT_SAMPLES_PER_CONFIG == 324

        existing_prompts: set[str] = set()
        for split in ("train", "eval"):
            split_path = data_dir / split / f"{task}.json"
            assert split_path.exists()
            for item in json.loads(split_path.read_text()):
                existing_prompts.add(item["prompt"])

        seen_prompts: set[str] = set()
        for s in samples:
            assert s.answer == RESIDUAL_CLASS
            assert s.subset == task
            assert s.metadata is not None
            raw_ans = int(s.metadata["raw_answer"])
            assert raw_ans >= 10
            assert s.prompt not in seen_prompts
            assert s.prompt not in existing_prompts
            seen_prompts.add(s.prompt)

            # Re-verify execution on a deterministic subset (every 15th sample)
            if int(s.id.rsplit("_", 1)[-1]) % 15 == 0:
                lines = [ln for ln in s.prompt.splitlines() if ln.strip()]
                query_line = lines[-1]
                assert query_line.startswith("# The value of ") and query_line.endswith(' is "')
                query_var = query_line[len("# The value of "):-len(' is "')]
                code = "\n".join(lines[:-1])
                assert exec_verify(code, query_var) == raw_ans


# ---------------------------------------------------------------------------
# 2. CSD 10-class and 11-class scoring & per-sample target prompt
# ---------------------------------------------------------------------------


def test_extract_sample_target_prompt():
    s1 = Sample(
        id="1",
        benchmark="CUE-Bench",
        subset="value_tracking",
        prompt='y = 3\n# The value of y is "',
        answer="3",
    )
    assert _extract_sample_target_prompt(s1) == '# The value of y is "'

    s2 = Sample(
        id="2",
        benchmark="CUE-Bench",
        subset="value_tracking",
        prompt="custom prompt without suffix",
        answer="3",
    )
    assert _extract_sample_target_prompt(s2) == DEFAULT_TARGET_PROMPT


def test_csd_10class_scoring():
    vocab = 50
    digit_ids = list(range(10))
    base = np.zeros(vocab, dtype=np.float64)
    base[3] = 5.0  # strong baseline bias toward "3"
    logits = base.copy()
    logits[7] += 2.5  # patched signal for "7"

    pred, correct, probs, nd_prob = _score_layer_logits(
        logits, base, digit_ids, DIGIT_CLASSES, "7", include_residual=False
    )
    assert pred == "7"
    assert correct == 1.0
    assert probs.shape == (10,)
    assert np.isclose(probs.sum(), 1.0)
    assert 0.0 <= nd_prob <= 1.0


@pytest.mark.parametrize("agg", ["logmeanexp", "max", "weighted_logsumexp"])
def test_csd_11class_zero_signal_and_dominance(agg: str):
    vocab = 1000
    digit_ids = list(range(10))
    rng = np.random.default_rng(123)
    base = rng.normal(0.0, 1.0, size=vocab)

    # Zero signal: full_logits == base => exact uniform 1/11 distribution
    _, _, probs_zero, _ = _score_layer_logits(
        base.copy(),
        base,
        digit_ids,
        ELEVEN_CLASSES,
        "4",
        include_residual=True,
        residual_agg=agg,
    )
    assert probs_zero.shape == (11,)
    assert np.allclose(probs_zero, np.full(11, 1.0 / 11.0), atol=1e-7)

    # Strong digit signal => digit wins
    logits_digit = base.copy()
    logits_digit[4] += 4.0
    pred_d, corr_d, probs_d, _ = _score_layer_logits(
        logits_digit,
        base,
        digit_ids,
        ELEVEN_CLASSES,
        "4",
        include_residual=True,
        residual_agg=agg,
    )
    assert pred_d == "4"
    assert corr_d == 1.0
    assert probs_d[4] > 0.8

    # Strong non-digit signal across non-digit vocab => "other" wins
    logits_other = base.copy()
    logits_other[10:] += 4.0
    pred_o, corr_o, probs_o, _ = _score_layer_logits(
        logits_other,
        base,
        digit_ids,
        ELEVEN_CLASSES,
        "4",
        include_residual=True,
        residual_agg=agg,
    )
    assert pred_o == RESIDUAL_CLASS
    assert corr_o == 0.0
    assert probs_o[10] > 0.8


# ---------------------------------------------------------------------------
# 3. Diagnostics: 11-class CSD tail confidence must exclude "other"
# ---------------------------------------------------------------------------


def test_csd_tail_confidence_excludes_residual_column():
    n_layers = 10
    # 11 columns: digits 0-9 have 0.005 each, residual column 10 ("other") has 0.95
    confs = np.full((n_layers, 11), 0.005, dtype=np.float64)
    confs[:, 10] = 0.95
    sr = SampleMethodResult(
        sample_id="s0",
        layer_values=np.zeros(n_layers),
        layer_predictions=[RESIDUAL_CLASS] * n_layers,
        layer_confidences=confs,
    )
    tail_conf = compute_csd_tail_confidence(sr, n_layers)
    assert np.isclose(tail_conf, 0.005)
    outcome = classify_outcome(
        fpcl=2, fjc=None, model_output="3", answer="5", csd_tail_confidence=tail_conf
    )
    assert outcome == Outcome.UNRESOLVED

    # When a concrete digit dominates (>= 0.5), it should be Misresolved
    confs_mis = np.full((n_layers, 11), 0.01, dtype=np.float64)
    confs_mis[:, 3] = 0.90
    sr_mis = SampleMethodResult(
        sample_id="s1",
        layer_values=np.zeros(n_layers),
        layer_predictions=["3"] * n_layers,
        layer_confidences=confs_mis,
    )
    tail_mis = compute_csd_tail_confidence(sr_mis, n_layers)
    assert np.isclose(tail_mis, 0.90)
    assert (
        classify_outcome(
            fpcl=2, fjc=None, model_output="3", answer="5", csd_tail_confidence=tail_mis
        )
        == Outcome.MISRESOLVED
    )


# ---------------------------------------------------------------------------
# 4. Causal intervention: FPCLReinjection initially_incorrect_only
# ---------------------------------------------------------------------------


def test_fpcl_reinjection_initially_incorrect_only_filter():
    samples = [
        Sample(id="u_wrong", benchmark="CUE-Bench", subset="loop", prompt="p1", answer="5"),
        Sample(id="u_right", benchmark="CUE-Bench", subset="loop", prompt="p2", answer="5"),
        Sample(id="res_ok", benchmark="CUE-Bench", subset="loop", prompt="p3", answer="5"),
    ]
    cache = HiddenStateCache(
        model_id="test/model",
        sample_ids=[s.id for s in samples],
        hidden_states=np.zeros((3, 8, 4), dtype=np.float32),
        model_predictions=["2", "5", "5"],
    )
    diagnostics = DiagnosticResult(
        model_id="test/model",
        eval_dataset_id="ds",
        benchmark="CUE-Bench",
        subset="loop",
        sample_diagnostics=[
            SampleDiagnostic(
                sample_id="u_wrong", fpcl=1, fjc=None, delta_brew=None,
                outcome=Outcome.UNRESOLVED, model_output="2", csd_tail_confidence=0.1,
            ),
            SampleDiagnostic(
                sample_id="u_right", fpcl=1, fjc=None, delta_brew=None,
                outcome=Outcome.UNRESOLVED, model_output="5", csd_tail_confidence=0.1,
            ),
            SampleDiagnostic(
                sample_id="res_ok", fpcl=1, fjc=4, delta_brew=3,
                outcome=Outcome.RESOLVED, model_output="5", csd_tail_confidence=0.9,
            ),
        ],
    )
    backend = FakeInterventionBackend(
        predictions={"u_wrong": "5", "u_right": "5", "res_ok": "5"},
        baseline_output="2",
    )
    validator = FPCLReinjection()

    res_legacy = validator.run(
        samples, cache, diagnostics, backend,
        config={"layers": [2], "initially_incorrect_only": False},
    )
    assert res_legacy.summary["k_2"]["unresolved"]["n"] == 2
    assert res_legacy.summary["k_2"]["resolved"]["n"] == 1

    res_filtered = validator.run(
        samples, cache, diagnostics, backend,
        config={"layers": [2], "initially_incorrect_only": True},
    )
    assert res_filtered.summary["k_2"]["unresolved"]["n"] == 1
    assert res_filtered.summary["k_2"]["unresolved"]["correct"] == 1
    assert res_filtered.summary["k_2"]["resolved"]["n"] == 1


# ---------------------------------------------------------------------------
# 5. LinearProbing artifact roundtrip, SklearnLinearProbe, and mismatch guard
# ---------------------------------------------------------------------------


def test_sklearn_probe_wrapper_subset_classes_and_eval_roundtrip(tmp_path: Path):
    # Test subset of classes expands predict_proba to full 11 columns
    W = np.zeros((2, 16), dtype=np.float64)
    W[0, 3] = 5.0   # class 3 ("3")
    W[1, 10] = 5.0  # class 10 ("other")
    probe = SklearnLinearProbe(
        in_features=16,
        n_classes=11,
        clf=_FakeClf(classes=np.array([3, 10]), weights=W),
    )

    x_digit = np.zeros((1, 16), dtype=np.float64)
    x_digit[0, 3] = 2.0
    x_other = np.zeros((1, 16), dtype=np.float64)
    x_other[0, 10] = 2.0

    probs = probe.predict_proba(np.vstack([x_digit, x_other]))
    assert probs.shape == (2, 11)
    assert probe.predict(x_digit)[0] == 3
    assert probe.predict(x_other)[0] == 10

    # End-to-end LinearProbing.run() with 11-class saved artifact
    rm = ResourceManager(tmp_path)
    artifact_key = ResourceKey(
        benchmark="cuebench", split="artifact", task="value_tracking",
        seed=42, model_id="test/model", method="linear_probing",
    )
    artifact = FitArtifact(
        artifact_id="test_11class",
        method="linear_probing",
        model_id="test/model",
        train_dataset_id="ds",
        metadata={
            "n_classes": 11,
            "answer_space": ELEVEN_CLASSES,
            "probe_type": "linear",
            "backend": "sklearn_lbfgs",
        },
    )
    rm.save_artifact(artifact_key, artifact, [probe, probe])

    eval_samples = [
        Sample(id="e0", benchmark="CUE-Bench", subset="value_tracking", prompt="p", answer="3"),
        Sample(id="e1", benchmark="CUE-Bench", subset="value_tracking", prompt="p", answer="3"),
    ]
    h = np.zeros((2, 2, 16), dtype=np.float32)
    h[0, :, 3] = 2.0   # predicts "3" -> correct
    h[1, :, 10] = 2.0  # predicts "other" -> incorrect for digit sample
    eval_cache = HiddenStateCache(
        model_id="test/model",
        sample_ids=["e0", "e1"],
        hidden_states=h,
    )

    prober = LinearProbing()
    mc_11 = MethodConfig(
        method="linear_probing",
        benchmark="CUE-Bench",
        config={
            "eval_dataset_id": "eval_ds",
            "answer_space": DIGIT_CLASSES,
            "include_residual": True,
            "fit_policy": FitPolicy.EVAL_ONLY.value,
            "resource_key_benchmark": "cuebench",
            "resource_key_task": "value_tracking",
            "resource_key_seed": 42,
        },
    )
    res = prober.run(mc_11, eval_samples, eval_cache, rm)
    assert res.sample_results[0].layer_predictions == ["3", "3"]
    assert res.sample_results[0].layer_values.tolist() == [1.0, 1.0]
    assert res.sample_results[1].layer_predictions == ["other", "other"]
    assert res.sample_results[1].layer_values.tolist() == [0.0, 0.0]
    assert res.sample_results[0].layer_confidences.shape == (2, 11)

    # Mismatched 10-class config against 11-class artifact must fail loudly
    mc_10 = MethodConfig(
        method="linear_probing",
        benchmark="CUE-Bench",
        config={
            "eval_dataset_id": "eval_ds",
            "answer_space": DIGIT_CLASSES,
            "include_residual": False,
            "fit_policy": FitPolicy.EVAL_ONLY.value,
            "resource_key_benchmark": "cuebench",
            "resource_key_task": "value_tracking",
            "resource_key_seed": 42,
        },
    )
    with pytest.raises(ValueError, match="answer_space"):
        prober.run(mc_10, eval_samples, eval_cache, rm)


@pytest.mark.skipif(not HAS_SKLEARN, reason="scikit-learn not installed")
def test_linear_probing_sklearn_lbfgs_11class_end_to_end(tmp_path: Path):
    train_samples = _make_synthetic_samples(6, ELEVEN_CLASSES, prefix="tr")
    train_cache = _make_separable_cache(train_samples, ELEVEN_CLASSES, n_layers=2)
    eval_samples = _make_synthetic_samples(2, DIGIT_CLASSES, prefix="ev")
    eval_cache = _make_separable_cache(eval_samples, ELEVEN_CLASSES, n_layers=2, seed=1)

    rm = ResourceManager(tmp_path)
    key = ResourceKey(
        benchmark="cuebench", split="artifact", task="value_tracking",
        seed=42, model_id="test/model", method="linear_probing",
    )
    prober = LinearProbing()
    artifact, probes = prober.train(
        resources=rm,
        train_samples=train_samples,
        train_cache=train_cache,
        artifact_key=key,
        answer_space=ELEVEN_CLASSES,
        backend="sklearn_lbfgs",
    )
    assert artifact.metadata["backend"] == "sklearn_lbfgs"
    assert artifact.metadata["n_classes"] == 11
    assert len(probes) == 2

    mc = MethodConfig(
        method="linear_probing",
        benchmark="CUE-Bench",
        config={
            "eval_dataset_id": "ev",
            "answer_space": ELEVEN_CLASSES,
            "fit_policy": FitPolicy.EVAL_ONLY.value,
            "resource_key_benchmark": "cuebench",
            "resource_key_task": "value_tracking",
            "resource_key_seed": 42,
        },
    )
    res = prober.run(mc, eval_samples, eval_cache, rm)
    mean_acc = np.mean([sr.layer_values.mean() for sr in res.sample_results])
    assert mean_acc > 0.9


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_linear_probing_torch_adam_10class_backward_compat(tmp_path: Path):
    train_samples = _make_synthetic_samples(6, DIGIT_CLASSES, prefix="tr10")
    train_cache = _make_separable_cache(train_samples, DIGIT_CLASSES, n_layers=2)
    rm = ResourceManager(tmp_path)
    key = ResourceKey(
        benchmark="cuebench", split="artifact", task="value_tracking",
        seed=42, model_id="test/model", method="linear_probing",
    )
    prober = LinearProbing()
    artifact, probes = prober.train(
        resources=rm,
        train_samples=train_samples,
        train_cache=train_cache,
        artifact_key=key,
        probe_params={"lr": 1e-2, "epochs": 30, "batch_size": 32, "weight_decay": 0.01, "patience": 10},
        answer_space=DIGIT_CLASSES,
        backend="torch_adam",
    )
    assert artifact.metadata["backend"] == "torch_adam"
    assert artifact.metadata["n_classes"] == 10
    assert len(probes) == 2


# ---------------------------------------------------------------------------
# 6. Configs, CLI cache checks, and syntax compilation
# ---------------------------------------------------------------------------


def test_all_yaml_configs_load_cleanly():
    config_dir = REPO_ROOT / "configs"
    expected = {
        "cache.yaml",
        "train.yaml",
        "eval.yaml",
        "diagnostics.yaml",
        "causal.yaml",
        "cache_11class.yaml",
        "train_11class.yaml",
        "eval_11class.yaml",
        "diagnostics_11class.yaml",
        "causal_11class.yaml",
    }
    found = {p.name for p in config_dir.glob("*.yaml")}
    assert expected.issubset(found)

    for name in sorted(expected):
        cfg = load_config(config_dir / name)
        if "11class" in name:
            assert cfg.output_root == "brewing_output_11class"
            if name != "diagnostics_11class.yaml":
                assert cfg.dtype == "bfloat16"
        else:
            assert cfg.output_root == "brewing_output"
            assert cfg.dtype == "float16"


def test_cli_all_caches_exist_checks_train_residual(tmp_path: Path):
    rm = ResourceManager(tmp_path)
    dummy_cache = HiddenStateCache(
        model_id="test/model",
        sample_ids=["s0"],
        hidden_states=np.zeros((1, 2, 4), dtype=np.float32),
    )
    train_key = ResourceKey(
        benchmark="cuebench", split="train", task="value_tracking",
        seed=42, model_id="test/model",
    )
    rm.save_cache(train_key, dummy_cache)

    cfg_10 = RunConfig(
        mode="train_probing",
        subsets=["value_tracking"],
        model_id="test/model",
        data_dir="dummy",
        output_root=str(tmp_path),
    )
    assert _all_caches_exist(cfg_10) is True

    cfg_11 = RunConfig(
        mode="train_probing",
        subsets=["value_tracking"],
        model_id="test/model",
        data_dir="dummy",
        output_root=str(tmp_path),
        method_configs={"linear_probing": {"include_residual": True}},
    )
    assert _all_caches_exist(cfg_11) is False

    res_key = ResourceKey(
        benchmark="cuebench", split="train_residual", task="value_tracking",
        seed=42, model_id="test/model",
    )
    rm.save_cache(res_key, dummy_cache)
    assert _all_caches_exist(cfg_11) is True


def test_train_pipeline_concatenates_residual_without_mutating_train_cache(tmp_path: Path):
    import brewing.benchmarks  # noqa: F401

    cfg = RunConfig(
        mode="train_probing",
        subsets=["value_tracking"],
        model_id="test/model",
        data_dir="dummy",
        output_root=str(tmp_path),
        method_configs={
            "linear_probing": {
                "backend": "sklearn_lbfgs",
                "include_residual": True,
                "residual_samples_per_config": 1,
            }
        },
    )
    rm = ResourceManager(tmp_path)
    bench = get_benchmark("CUE-Bench")
    pipe = TrainPipeline(cfg, rm, bench)

    # Pre-populate train & train_residual datasets and caches on disk
    tr_samples = _make_synthetic_samples(1, DIGIT_CLASSES, prefix="tr")
    tr_key = pipe.make_key("value_tracking", "train")
    from brewing.schema import DatasetManifest, DatasetPurpose
    rm.save_dataset(
        tr_key,
        DatasetManifest(dataset_id=tr_key.dataset_id, purpose=DatasetPurpose.TRAIN, benchmark="CUE-Bench"),
        tr_samples,
    )
    rm.save_cache(tr_key, _make_separable_cache(tr_samples, ELEVEN_CLASSES, n_layers=2))

    res_samples = _make_synthetic_samples(3, [RESIDUAL_CLASS], prefix="res")
    res_key = pipe.make_key("value_tracking", "train_residual")
    rm.save_dataset(
        res_key,
        DatasetManifest(dataset_id=res_key.dataset_id, purpose=DatasetPurpose.TRAIN, benchmark="CUE-Bench"),
        res_samples,
    )
    rm.save_cache(res_key, _make_separable_cache(res_samples, ELEVEN_CLASSES, n_layers=2))

    captured: dict = {}

    def fake_train(self_prober, resources, train_samples, train_cache, **kwargs):
        captured["n_samples"] = len(train_samples)
        captured["cache_shape"] = train_cache.hidden_states.shape
        captured["answer_space"] = kwargs["answer_space"]
        captured["backend"] = kwargs["backend"]
        art = FitArtifact(
            artifact_id="mock_art",
            method="linear_probing",
            model_id="test/model",
            train_dataset_id="ds",
        )
        return art, []

    with patch.object(LinearProbing, "train", fake_train):
        summary = pipe.run()

    sub = summary["subsets"]["value_tracking"]
    assert sub["n_train_samples"] == 10
    assert sub["n_residual_samples"] == 3
    assert sub["backend"] == "sklearn_lbfgs"
    assert sub["n_classes"] == 11
    assert captured["n_samples"] == 13
    assert captured["cache_shape"] == (13, 2, 16)
    assert captured["answer_space"] == ELEVEN_CLASSES
    assert captured["backend"] == "sklearn_lbfgs"
    # Original on-disk train cache remains strictly 10 samples
    assert rm.resolve_cache(tr_key).n_samples == 10


def test_eval_pipeline_answer_space_expansion(tmp_path: Path):
    import brewing.benchmarks  # noqa: F401

    bench = get_benchmark("CUE-Bench")
    rm = ResourceManager(tmp_path)
    eval_samples = _make_synthetic_samples(1, DIGIT_CLASSES[:2], prefix="ev")
    eval_cache = _make_separable_cache(eval_samples, ELEVEN_CLASSES, n_layers=2)

    captured_spaces: dict[str, list[str]] = {}

    def fake_run(self_method, config, eval_samples, eval_cache, resources, model=None, **kw):
        captured_spaces[self_method.name] = list(config.config["answer_space"])
        return None

    cfg_11 = RunConfig(
        mode="eval",
        subsets=["value_tracking"],
        model_id="test/model",
        output_root=str(tmp_path),
        methods=["linear_probing", "csd"],
        method_configs={
            "linear_probing": {"include_residual": True},
            "csd": {"include_residual": True},
        },
    )
    pipe = EvalPipeline(cfg_11, rm, bench)
    ek = pipe.make_key("value_tracking", "eval")
    with patch.object(LinearProbing, "run", fake_run), patch.object(CSD, "run", fake_run):
        pipe._run_method("linear_probing", "value_tracking", ek, eval_samples, eval_cache, None, None)
        pipe._run_method("csd", "value_tracking", ek, eval_samples, eval_cache, None, None)

    assert captured_spaces["linear_probing"] == ELEVEN_CLASSES
    assert captured_spaces["csd"] == ELEVEN_CLASSES


def test_all_python_files_compile():
    for py_file in (REPO_ROOT / "brewing").rglob("*.py"):
        py_compile.compile(str(py_file), doraise=True)
