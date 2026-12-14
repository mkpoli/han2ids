# Cross-Corpus IDS Agreement Ceiling & Component-Family Policy v3

Empirical audit of inter-corpus agreement across **CHISE-UCS**, **BabelStone**, and **`yi-bai/ids` (`lv1`, `lv2`)** using `benchmark.ids_evaluator`. Reproducible via:

```sh
python scripts/audit_cross_corpus.py --json-out docs/cross-corpus-eval.json
```

## Inter-Corpus Agreement Ceilings

Even a noiseless oracle predicting one corpus's primary decomposition scores 81–85% raw exact against another major corpus. Measuring the progression from `raw_exact` → `structural_match` → `family_v1` → `family_v2` → `family_v3` isolates radical-codepoint notation noise from genuine glyph-shape and granularity disagreement.

| Corpus Pair | Parseable / Shared | Raw Exact | Structural | Family v1 (6 rules) | Family v2 (31 rules) | **Family v3 (44 rules)** | Ref-Set v2 | **Ref-Set v3** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BabelStone vs CHISE-UCS** | 92,925 / 97,679 | 81.24% | 81.70% | 86.17% | 86.59% | **90.76%** (+4.17 pp) | 86.61% | **90.78%** |
| **BabelStone vs `yibai-lv1`** | 95,102 / 97,680 | 84.82% | 85.11% | 89.73% | 91.91% | **91.93%** (+0.02 pp) | 92.89% | **92.89%** |
| **CHISE-UCS vs `yibai-lv1`** | 97,656 / 101,996 | 83.15% | 83.61% | 83.83% | 85.65% | **89.68%** (+4.03 pp) | 87.49% | **90.93%** |
| **`yibai-lv1` vs `yibai-lv2`** | 100,951 / 102,033 | 97.53% | 97.53% | 97.53% | 97.53% | **97.53%** | 97.60% | **97.60%** |

## What `component-families-v3.json` Adds

Mining single-leaf top-level mismatches uncovered by `v2` surfaced four large CJK Radical Supplement / Extension-B codepoint splits totaling **6,590** characters, plus nine smaller positional radical-codepoint pairs:

- `竹` (`U+7AF9`) ↔ `𥫗` (`U+25AD7`) and `⺮` ↔ `𥫗` at `(V, 0)` (3,070 chars)
- `⻖` (`U+2ED6`) ↔ `阝` (`U+961D`) at `(H, 0)` (1,304 chars)
- `⻏` (`U+2ECF`) ↔ `阝` (`U+961D`) at `(H, 1)` (1,185 chars)
- `⺼` (`U+2EBC`) ↔ `月` (`U+6708`) at `(H, 0)`, `(V, 1)`, `(V, 2)` (1,031 chars)
- `⺲`/`⺫` ↔ `罒` at `(V, 0)`; `⺃` ↔ `乚` at `(H, 1)`/`(V, 1)`; `⺜` ↔ `冃` at `(V, 0)`; `⻠` ↔ `饣` at `(H, 0)`; `⺇` ↔ `几`/`𠘨` at `(⿵, 0)`; `⺰` ↔ `纟` at `(H, 0)`

## Remaining Disagreement Floor (~7–9%)

After `v3`, every remaining single-leaf positional substitution falls below 95 characters and represents genuine regional or UCV glyph differences (`叱↔𠮟` 93, `戶↔户` 79, `黃↔黄` 66/45, `小↔𡭔` 64, `吕↔呂` 49, `日↔曰` 45, `兌↔兑` 41, `夂↔夊` 38, `內↔内` 38). Keeping these out of `v3` preserves sensitivity to actual glyph-form variation while lifting cross-corpus radical-codepoint agreement to **90.8–92.9%**.

## Effect on Published Benchmark Scores

Rescoring the 31 published runs in `benchmark/results/` under `v3` changes two labels, both the `⺼`↔`月` rule at `(H, 0)`: `𦚳` (`⿰⺼充`) and `𦝿` (`⿰⺼点`) in Jigmo. Image-macro component-family agreement moves by at most 0.02 pp on the 8,730-image tracks and 0.21 pp on the 477-image candidates track; the reviewed and styles tracks are unchanged. Reader rankings are identical under `v2` and `v3`.

```sh
python scripts/rescore_family_policies.py --json-out docs/family-policy-rescore.json
```

| Track | Images | Runs | Largest `v3` − `v2` | Changed samples per run | Characters |
| :--- | ---: | ---: | ---: | ---: | :--- |
| clean | 8,730 | 7 | +0.02 pp | 1–2 | `𦚳` `𦝿` |
| legacy | 8,730 | 3 | +0.02 pp | 1–2 | `𦚳` `𦝿` |
| reviewed | 181 | 7 | 0 | 0 | |
| styles | 1,346 | 7 | 0 | 0 | |
| candidates | 477 | 7 | +0.21 pp | 1 | `𦚳` |

## References

- `benchmark/PROTOCOL.md` — evaluator grammar, family-policy rules, and selective expansion bounds.
- `benchmark/component-families-v3.json` — 44-rule positional policy file.
- `docs/cross-corpus-eval.json` — machine-readable audit output.
- `docs/family-policy-rescore.json` — per-run `v2` and `v3` scores for the published bundles.
- [IDS Workshop: 10-Corpus IDS Database Survey](https://ids.mkpo.li/ids-databases) — companion 10-corpus coverage and UPGMA clustering analysis.
