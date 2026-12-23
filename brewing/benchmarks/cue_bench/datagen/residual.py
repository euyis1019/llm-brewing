"""Multi-digit residual class generator for 11-class probing.

Generates short, deterministic Python programs following the same structural
families and difficulty dimensions as CUE-Bench, with the single-digit
constraint relaxed so that every executed answer is a multi-digit integer
(>= 10, outside D = {0..9}).

All generated samples are verified via ``exec_verify`` and assigned the
residual class label ``RESIDUAL_CLASS`` (``"other"``), while the exact
executed integer is recorded in ``metadata["raw_answer"]``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from brewing.schema import Sample
from .base import NamePool, exec_verify, make_prompt

RESIDUAL_CLASS = "other"
DEFAULT_RESIDUAL_SEED_OFFSET = 10000
DEFAULT_SAMPLES_PER_CONFIG = 12  # 27 configs * 12 = 324 (~ 3240 / 10)


def _rand_multidigit(lo: int = 10, hi: int = 99) -> int:
    return random.randint(lo, hi)


# ---------------------------------------------------------------------------
# Per-task multi-digit generators (same structure, multi-digit answers >= 10)
# ---------------------------------------------------------------------------

def _gen_value_tracking(mechanism: str, depth: int, distractors: int) -> dict[str, Any] | None:
    names = NamePool()
    val = _rand_multidigit(10, 99)
    res_var = names.var()

    if mechanism == "function_chain":
        fns = [names.func() for _ in range(depth)]
        lines: list[str] = []
        for idx, fn in enumerate(fns):
            p = names.param()
            d_params = [names.distractor() for _ in range(distractors)]
            sig = ", ".join([p] + d_params)
            lines.append(f"def {fn}({sig}):")
            if idx == 0:
                lines.append(f"    return {p}")
            else:
                prev_args = ", ".join([p] + [str(_rand_multidigit(10, 99)) for _ in d_params])
                lines.append(f"    return {fns[idx - 1]}({prev_args})")
            lines.append("")
        call_args = ", ".join([str(val)] + [str(_rand_multidigit(10, 99)) for _ in range(distractors)])
        lines.append(f"{res_var} = {fns[-1]}({call_args})")
    elif mechanism == "container":
        cur_var = names.var()
        lines = [f"{cur_var} = {val}"]
        for _ in range(depth):
            nxt = names.var()
            key = names.key()
            extras = [f'"{names.key()}": {_rand_multidigit(10, 99)}' for _ in range(distractors)]
            entries = [f'"{key}": {cur_var}'] + extras
            random.shuffle(entries)
            lines.append(f"{nxt} = {{{', '.join(entries)}}}")
            cur_var = f'{nxt}["{key}"]'
        lines.append(f"{res_var} = {cur_var}")
    else:  # method_chain
        cls = names.cls()
        attr = names.var()
        init_p = names.param()
        methods = [names.method() for _ in range(depth)]
        lines = [
            f"class {cls}:",
            f"    def __init__(self, {init_p}):",
            f"        self.{attr} = {init_p}",
        ]
        for m in methods:
            d_params = [names.distractor() for _ in range(distractors)]
            sig = ", ".join(["self"] + d_params)
            lines.append(f"    def {m}({sig}):")
            lines.append("        return self")
        obj = names.var()
        lines.append("")
        lines.append(f"{obj} = {cls}({val})")
        chain = obj
        for m in methods:
            args = ", ".join(str(_rand_multidigit(10, 99)) for _ in range(distractors))
            chain += f".{m}({args})"
        lines.append(f"{res_var} = {chain}.{attr}")

    code = "\n".join(lines)
    return {
        "prompt": make_prompt(code, res_var),
        "code": code,
        "answer": str(val),
        "metadata": {
            "mechanism": mechanism,
            "depth": depth,
            "distractors": distractors,
            "result_var": res_var,
        },
    }


def _gen_computing(structure: str, steps: int, operators: str) -> dict[str, Any] | None:
    names = NamePool()
    res_var = names.var()
    op_choices = {
        "add": ["+"],
        "add_sub": ["+", "-"],
        "add_mul": ["+", "*"],
    }[operators]

    for _ in range(100):
        init = random.randint(10, 25)
        ops = [random.choice(op_choices) for _ in range(steps)]
        vals = [random.randint(2, 9) if op == "*" else random.randint(2, 15) for op in ops]
        cur = init
        for op, v in zip(ops, vals):
            cur = cur + v if op == "+" else (cur - v if op == "-" else cur * v)
        if not (10 <= cur <= 999):
            continue

        if structure == "func_arithmetic":
            fn = names.func()
            p = names.param()
            acc = names.var()
            lines = [f"def {fn}({p}):", f"    {acc} = {p}"]
            for op, v in zip(ops, vals):
                lines.append(f"    {acc} = {acc} {op} {v}")
            lines.extend([f"    return {acc}", "", f"{res_var} = {fn}({init})"])
        elif structure == "chained_calls":
            fns = [names.func() for _ in range(steps)]
            lines = []
            for fn, op, v in zip(fns, ops, vals):
                p = names.param()
                lines.append(f"def {fn}({p}):")
                lines.append(f"    return {p} {op} {v}")
                lines.append("")
            expr = str(init)
            for fn in fns:
                expr = f"{fn}({expr})"
            lines.append(f"{res_var} = {expr}")
        else:  # accumulator
            acc = names.var()
            lines = [f"{acc} = {init}"]
            for op, v in zip(ops, vals):
                lines.append(f"{acc} = {acc} {op} {v}")
            lines.append(f"{res_var} = {acc}")

        code = "\n".join(lines)
        return {
            "prompt": make_prompt(code, res_var),
            "code": code,
            "answer": str(cur),
            "metadata": {
                "structure": structure,
                "steps": steps,
                "operators": operators,
                "result_var": res_var,
            },
        }
    return None


def _gen_conditional(branch_type: str, depth: int, condition_type: str) -> dict[str, Any] | None:
    names = NamePool()
    fn = names.func()
    p = names.param()
    res_var = names.var()
    outs = [_rand_multidigit(10, 99) for _ in range(depth + 1)]

    if condition_type == "numeric":
        thresholds = sorted(random.sample(range(10, 90), depth))
        inp = random.randint(5, 95)
        conds = [f"{p} < {t}" for t in thresholds]
        inp_repr = str(inp)
    elif condition_type == "membership":
        groups = [sorted(random.sample(range(10, 99), 3)) for _ in range(depth)]
        inp = random.choice([g[0] for g in groups] + [random.randint(10, 99)])
        conds = [f"{p} in {g}" for g in groups]
        inp_repr = str(inp)
    else:  # boolean_flag
        flags = [names.param() for _ in range(depth)]
        vals = [random.choice([True, False]) for _ in range(depth)]
        p = ", ".join(flags)
        conds = [f"{f}" for f in flags]
        inp_repr = ", ".join(str(v) for v in vals)

    lines = [f"def {fn}({p}):"]
    if branch_type == "elif_chain":
        for i, (c, o) in enumerate(zip(conds, outs[:-1])):
            kw = "if" if i == 0 else "elif"
            lines.append(f"    {kw} {c}:")
            lines.append(f"        return {o}")
        lines.append("    else:")
        lines.append(f"        return {outs[-1]}")
    elif branch_type == "guard_clause":
        for c, o in zip(conds, outs[:-1]):
            lines.append(f"    if {c}:")
            lines.append(f"        return {o}")
        lines.append(f"    return {outs[-1]}")
    else:  # sequential_if
        out_v = names.var()
        lines.append(f"    {out_v} = {outs[-1]}")
        for c, o in zip(conds, outs[:-1]):
            lines.append(f"    if {c}:")
            lines.append(f"        {out_v} = {o}")
        lines.append(f"    return {out_v}")

    lines.extend(["", f"{res_var} = {fn}({inp_repr})"])
    code = "\n".join(lines)
    actual = exec_verify(code, res_var)
    if not (isinstance(actual, int) and actual >= 10):
        return None
    return {
        "prompt": make_prompt(code, res_var),
        "code": code,
        "answer": str(actual),
        "metadata": {
            "branch_type": branch_type,
            "depth": depth,
            "condition_type": condition_type,
            "result_var": res_var,
        },
    }


def _gen_function_call(mechanism: str, depth: int, distractors: int) -> dict[str, Any] | None:
    names = NamePool()
    fns = [names.func() for _ in range(depth)]
    res_var = names.var()
    start_val = random.randint(10, 40)
    lines: list[str] = []

    for idx, fn in enumerate(fns):
        p = names.param()
        d_params = [names.distractor() for _ in range(distractors)]
        sig = ", ".join([p] + d_params)
        lines.append(f"def {fn}({sig}):")
        delta = random.randint(1, 5)
        if idx == 0:
            if mechanism == "conditional_return":
                t = random.randint(15, 35)
                lines.append(f"    if {p} >= {t}:")
                lines.append(f"        return {p} + {delta}")
                lines.append(f"    return {p} + {delta + 2}")
            elif mechanism == "container_relay":
                box = names.var()
                lines.append(f"    {box} = [{p}, {p} + {delta}]")
                lines.append(f"    return {box}[1]")
            else:
                lines.append(f"    return {p} + {delta}")
        else:
            tmp = names.var()
            prev_args = ", ".join([p] + [str(_rand_multidigit(10, 99)) for _ in d_params])
            lines.append(f"    {tmp} = {fns[idx - 1]}({prev_args})")
            lines.append(f"    return {tmp} + {delta}")
        lines.append("")

    call_args = ", ".join([str(start_val)] + [str(_rand_multidigit(10, 99)) for _ in range(distractors)])
    lines.append(f"{res_var} = {fns[-1]}({call_args})")
    code = "\n".join(lines)
    actual = exec_verify(code, res_var)
    if not (isinstance(actual, int) and actual >= 10):
        return None
    return {
        "prompt": make_prompt(code, res_var),
        "code": code,
        "answer": str(actual),
        "metadata": {
            "mechanism": mechanism,
            "depth": depth,
            "distractors": distractors,
            "result_var": res_var,
        },
    }


def _gen_loop_variant(body_type: str, iterations: int, init_offset: str, unrolled: bool) -> dict[str, Any] | None:
    names = NamePool()
    names.reserve("i")
    fn = names.func()
    res_var = names.var()
    base = {"0": 10, "low": random.randint(15, 25), "high": random.randint(30, 50)}[init_offset]

    if body_type == "simple_acc":
        acc = names.var()
        if not unrolled:
            n_p, s_p = names.param(), names.param()
            lines = [
                f"def {fn}({n_p}, {s_p}):",
                f"    {acc} = {s_p}",
                f"    for i in range({n_p}):",
                f"        {acc} = {acc} + i + 1",
                f"    return {acc}",
                "",
                f"{res_var} = {fn}({iterations}, {base})",
            ]
        else:
            lines = [f"def {fn}():", f"    {acc} = {base}"]
            for i in range(iterations):
                lines.append(f"    {acc} = {acc} + {i + 1}")
            lines.extend([f"    return {acc}", "", f"{res_var} = {fn}()"])
    elif body_type == "filter_count":
        counter = names.var()
        items = [random.randint(0, 9) for _ in range(iterations)]
        thr = random.randint(2, 7)
        if not unrolled:
            it_p, th_p, s_p, iv = names.param(), names.param(), names.param(), names.param()
            lines = [
                f"def {fn}({it_p}, {th_p}, {s_p}):",
                f"    {counter} = {s_p}",
                f"    for {iv} in {it_p}:",
                f"        if {iv} >= {th_p}:",
                f"            {counter} = {counter} + 1",
                f"    return {counter}",
                "",
                f"{res_var} = {fn}({items}, {thr}, {base})",
            ]
        else:
            lines = [f"def {fn}():", f"    {counter} = {base}"]
            for x in items:
                lines.append(f"    if {x} >= {thr}:")
                lines.append(f"        {counter} = {counter} + 1")
            lines.extend([f"    return {counter}", "", f"{res_var} = {fn}()"])
    else:  # dual_var
        va, vb = names.param(), names.param()
        init_a = base
        init_b = base + random.randint(1, 5)
        if not unrolled:
            n_p, sa, sb = names.param(), names.param(), names.param()
            lines = [
                f"def {fn}({n_p}, {sa}, {sb}):",
                f"    {va} = {sa}",
                f"    {vb} = {sb}",
                f"    for i in range({n_p}):",
                f"        {va}, {vb} = {vb}, {va} + 2",
                f"    return {va}",
                "",
                f"{res_var} = {fn}({iterations}, {init_a}, {init_b})",
            ]
        else:
            lines = [f"def {fn}():", f"    {va} = {init_a}", f"    {vb} = {init_b}"]
            for _ in range(iterations):
                lines.append(f"    {va}, {vb} = {vb}, {va} + 2")
            lines.extend([f"    return {va}", "", f"{res_var} = {fn}()"])

    code = "\n".join(lines)
    actual = exec_verify(code, res_var)
    if not (isinstance(actual, int) and actual >= 10):
        return None
    return {
        "prompt": make_prompt(code, res_var),
        "code": code,
        "answer": str(actual),
        "metadata": {
            "body_type": body_type,
            "iterations": iterations,
            "init_offset": init_offset,
            "result_var": res_var,
        },
    }


_TASK_SPECS: dict[str, tuple[list[tuple[str, list[Any]]], Any]] = {
    "value_tracking": (
        [("mechanism", ["function_chain", "container", "method_chain"]),
         ("depth", [1, 2, 3]), ("distractors", [0, 1, 2])],
        _gen_value_tracking,
    ),
    "computing": (
        [("structure", ["func_arithmetic", "chained_calls", "accumulator"]),
         ("steps", [2, 3, 4]), ("operators", ["add", "add_sub", "add_mul"])],
        _gen_computing,
    ),
    "conditional": (
        [("branch_type", ["elif_chain", "guard_clause", "sequential_if"]),
         ("depth", [1, 2, 3]), ("condition_type", ["numeric", "membership", "boolean_flag"])],
        _gen_conditional,
    ),
    "function_call": (
        [("mechanism", ["arithmetic", "container_relay", "conditional_return"]),
         ("depth", [1, 2, 3]), ("distractors", [0, 1, 2])],
        _gen_function_call,
    ),
    "loop": (
        [("body_type", ["simple_acc", "filter_count", "dual_var"]),
         ("iterations", [2, 3, 4]), ("init_offset", ["0", "low", "high"])],
        lambda bt, it, off: _gen_loop_variant(bt, it, off, unrolled=False),
    ),
    "loop_unrolled": (
        [("body_type", ["simple_acc", "filter_count", "dual_var"]),
         ("iterations", [2, 3, 4]), ("init_offset", ["0", "low", "high"])],
        lambda bt, it, off: _gen_loop_variant(bt, it, off, unrolled=True),
    ),
}


def generate_residual_samples(
    subset_name: str,
    *,
    seed: int = 42,
    samples_per_config: int = DEFAULT_SAMPLES_PER_CONFIG,
    residual_label: str = RESIDUAL_CLASS,
) -> list[Sample]:
    """Generate exec-verified multi-digit residual training samples for a task.

    Produces ``27 * samples_per_config`` samples (default 324, balanced
    against the mean per-digit count of the 3,240-sample training split).
    Each sample's ``answer`` is set to *residual_label* (``"other"``), and
    its exact executed multi-digit integer is stored in ``metadata["raw_answer"]``.
    """
    if subset_name not in _TASK_SPECS:
        raise ValueError(f"Unknown CUE-Bench subset for residual generation: {subset_name!r}")

    dims, gen_fn = _TASK_SPECS[subset_name]
    rng_state = random.getstate()
    random.seed(seed + DEFAULT_RESIDUAL_SEED_OFFSET)
    samples: list[Sample] = []
    seen_prompts: set[str] = set()
    idx_global = 0

    try:
        (_, vals0), (_, vals1), (_, vals2) = dims
        for v0 in vals0:
            for v1 in vals1:
                for v2 in vals2:
                    collected = 0
                    for _attempt in range(samples_per_config * 50):
                        if collected >= samples_per_config:
                            break
                        raw = gen_fn(v0, v1, v2)
                        if raw is None or raw["prompt"] in seen_prompts:
                            continue
                        rv = raw["metadata"]["result_var"]
                        actual = exec_verify(raw["code"], rv)
                        if not (isinstance(actual, int) and actual >= 10 and str(actual) == raw["answer"]):
                            continue
                        seen_prompts.add(raw["prompt"])
                        meta = dict(raw["metadata"])
                        meta["raw_answer"] = raw["answer"]
                        meta["residual"] = True
                        difficulty = {dims[0][0]: v0, dims[1][0]: v1, dims[2][0]: v2}
                        samples.append(Sample(
                            id=f"{subset_name}_residual_{idx_global:04d}",
                            benchmark="CUE-Bench",
                            subset=subset_name,
                            prompt=raw["prompt"],
                            answer=residual_label,
                            difficulty=difficulty,
                            metadata=meta,
                        ))
                        idx_global += 1
                        collected += 1
                    if collected < samples_per_config:
                        raise RuntimeError(
                            f"Could only generate {collected}/{samples_per_config} "
                            f"residual samples for {subset_name} ({v0}, {v1}, {v2})"
                        )
    finally:
        random.setstate(rng_state)

    return samples


def save_residual_split(
    output_dir: Path | str,
    *,
    seed: int = 42,
    samples_per_config: int = DEFAULT_SAMPLES_PER_CONFIG,
) -> dict[str, int]:
    """Generate and save multi-digit residual JSON files for all 6 tasks."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for task_name in _TASK_SPECS:
        samples = generate_residual_samples(
            task_name, seed=seed, samples_per_config=samples_per_config,
        )
        records = [
            {
                "id": s.id,
                "prompt": s.prompt,
                "answer": s.answer,
                "metadata": {**(s.difficulty or {}), **(s.metadata or {})},
            }
            for s in samples
        ]
        (out / f"{task_name}.json").write_text(
            json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        counts[task_name] = len(samples)
    return counts
