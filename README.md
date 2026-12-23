# Brewing

[![arXiv](https://img.shields.io/badge/arXiv-2606.17648-b31b1b)](https://arxiv.org/abs/2606.17648)

Core code and data for the Brewing paper ([arXiv 2606.17648](https://arxiv.org/abs/2606.17648)).

![Brewing: the interval between Availability and Readiness](assets/brewing.png)

An answer often becomes linearly readable in a hidden state several layers before
the model itself can decode it. Brewing measures that interval with two readouts:

- **Availability**, measured by linear probing: is the answer readable from the hidden state?
- **Readiness**, measured by Context-Stripped Decoding (CSD): can the model's remaining
  layers decode it without the source context?

FPCL is the first layer where the probe is correct; FJC is the first layer where
probe and CSD are both correct. Brewing is the interval [FPCL, FJC).

## Four outcomes

| Outcome | Reaches FJC? | What happens |
|---|---|---|
| Resolved | yes | the correct answer is kept to the output |
| Overprocessed | yes | later layers move the output away from the correct answer |
| Misresolved | no | late layers settle on one wrong digit |
| Unresolved | no | late layers settle on no answer |

Samples whose probe is never correct are labelled No Brewing.

## Findings

Results as reported in the paper. Unless noted, they are for Qwen2.5-Coder-7B.

**1. Brewing appears in all six task families and all sixteen models.**
It lasts 10.7 layers on average, about 38% of model depth. Across models the average
ranges from 24% to 42% of depth.

**2. Similar accuracy drops can have different internal causes.**
With more arithmetic steps (2 to 4), Computing falls from 42.6% to 12.6% Resolved, mostly
because Overprocessed rises from 25.4% to 47.5%: the answer gets ready, then is lost.
With deeper calls (1 to 3), Function Call falls from 61.1% to 2.5% Resolved, while
Unresolved rises from 19.1% to 57.4%: the answer never gets ready.

<p align="center"><img src="assets/fingerprint.png" width="720" alt="Outcome shares per task and Resolved rate by difficulty"></p>

**3. Loops and their unrolled versions diverge after Availability.**
Both forms reach FPCL at similar layers, but unrolled code more often fails to reach FJC.
The gap is largest when each step updates two coupled variables (34% vs. 15% Resolved);
in some other settings it is small or reversed.
In that two-variable setting, copying the loop run's MLP outputs at layers 25 and 26 into
the unrolled run closes 82.6% of the correct-answer logit gap (69 pairs) and corrects
13 of 70 wrong outputs.

![Resolved rate for matched Loop and Unrolled programs](assets/loop_vs_unrolled.png)

**4. The stages respond differently to intervention.**

| Intervention | Result |
|---|---|
| Move the hidden state into a neutral prompt | correct-answer rate rises from 3–18% before FJC to 20–44% at FJC |
| Overprocessed: blend the FJC state back in two layers later | 47.8% recovered on average |
| Unresolved: blend the FPCL state in near the output | 22–38% recovered, depending on the task |

The programs are short and deterministic, with single-digit answers. See the paper for
controls, full tables and limitations.

## Contents

```text
brewing/
  methods/                    linear probing and CSD
  diagnostics/                FPCL, FJC and outcome labels
  causal/                     FJC transfer, FJC injection, FPCL re-injection
  benchmarks/cue_bench/data/  CUE-Bench: 6 tasks, 4,050 instances each (3,240 train / 810 held-out eval, disjoint)
  benchmarks/cue_bench/datagen/  data generators
  cache_builder.py            hidden-state extraction
configs/                      one config per stage
```

## Usage

Install the package from the repository root:

```bash
pip install -e .
```

### 11-class paper configuration (L-BFGS + residual class, `bfloat16`)

Matches the paper specification: 11-class target space (`0`–`9` plus a multi-digit
residual class `"other"`), `scikit-learn` multinomial logistic regression (`lbfgs`,
L2 `C=1.0`, `max_iter=1000`), 11-class CSD with per-sample question suffixes, and
`bfloat16` precision. Outputs go to `brewing_output_11class/`.

```bash
python -m brewing --config configs/cache_11class.yaml        # extract hidden states (train, train_residual, eval)
python -m brewing --config configs/train_11class.yaml        # train 11-class L-BFGS probes
python -m brewing --config configs/eval_11class.yaml         # run 11-class probing and CSD
python -m brewing --config configs/diagnostics_11class.yaml  # FPCL, FJC, outcomes
python -m brewing --config configs/causal_11class.yaml       # interventions
```

### 10-class configuration (PyTorch Adam, `float16`)

Fits 10-class (`0`–`9`) PyTorch linear probes with Adam and an internal 10% holdout
within `train` for early stopping, paired with 10-class digit-only CSD. Outputs go
to `brewing_output/`.

```bash
python -m brewing --config configs/cache.yaml        # extract hidden states
python -m brewing --config configs/train.yaml        # train 10-class Adam probes
python -m brewing --config configs/eval.yaml         # run 10-class probing and CSD
python -m brewing --config configs/diagnostics.yaml  # FPCL, FJC, outcomes
python -m brewing --config configs/causal.yaml       # interventions
```

In both configurations, probes are trained strictly on the `train` split (plus the
disjoint multi-digit `train_residual` split in 11-class mode); the `eval` split is
never accessed during training, and all diagnostics are computed exclusively on the
held-out `eval` split. Trained probes are not included.

Run from the repository root. Change `model_id` in the configs to use another model.

## Citation

```bibtex
@misc{chen2026brewingresolutiontracinginternal,
  title={From Brewing into Resolution: Tracing Internal Reasoning Trajectories in LLMs},
  author={Siyue Chen and Yifu Guo and Yuquan Lu and Zishan Xu and Jiaye Lin and
          Jianbo Lin and Siyu Zhang and Cheng Yang and Junxin Li and Yujia Li and
          Yu Huo and Ruixuan Wang},
  year={2026},
  eprint={2606.17648},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2606.17648},
}
```
