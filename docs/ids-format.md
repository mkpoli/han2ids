# Atlas IDS Format (`atlas`) Specification

**Status:** Draft v0.1 (`han2ids` dialect `atlas`, planned decoder prefix `<atlas>` for v0.16+)

Atlas IDS is the project's canonical Ideographic Description Sequence format across `han2ids` (OCR), `ids-input` (search and editing), and `han-compose` (outline synthesis). It builds on the clean structural subset of `zi.tools` (白式 IDS), pairs it with the project's append-only `&X-NNNNN;` custom component ledger (`ids-input/data/custom-ids.tsv`), and preserves Unicode IVS/SVS variation selectors while excluding BabelStone `{N}`, CHISE `&CDP-...;`/`&GT-...;` entities, and `zi.tools` level-0 ad-hoc letter suffixes.

## 1. Design goals

- **Single shared representation:** Every valid `atlas` sequence parses unambiguously in `han2ids`, resolves in `ids-input`, and renders directly in `han-compose`.
- **No external opaque IDs:** BabelStone `{N}` and CHISE `&CDP-...;` / `&GT-...;` / `&U-i...;` entities are disallowed. Recurring unencoded components use the append-only `&X-NNNNN;` ledger; novel or unlisted unencoded components use `#(...)` stroke chains.
- **Explicit glyph-form fidelity:** Encoded components may carry Unicode Variation Selectors (`U+FE00..U+FE0F`, `U+E0100..U+E01EF`) to distinguish regional or UCV glyph shapes when needed.
- **Strict prefix grammar:** Every sequence satisfies Unicode IDC operand arity with zero dangling operands, zero unencoded placeholders (`？`), and zero `zi.tools` level-0 letter suffixes.

## 2. Formal Grammar (ISO/IEC 14977 EBNF)

```ebnf
(* Atlas IDS v0.1 grammar in ISO/IEC 14977 EBNF *)

ids = stroke_chain
    | unary_op, component
    | binary_op, component, component
    | parameterized_op, [ op_modifier ], component, component
    | ternary_op, component, component, component ;

component = ids
          | encoded_component
          | atlas_entity
          | stroke_chain ;

(* Operators: Unicode 18.0.0 Ideographic Description Characters *)
unary_op         = "⿾" | "⿿" | "〾" ;
binary_op        = "⿰" | "⿱" | "⿸" | "⿹" | "⿺" | "⿽" ;
parameterized_op = "⿴" | "⿵" | "⿶" | "⿷" | "⿼" | "⿻" | "㇯" ;
ternary_op       = "⿲" | "⿳" ;

(* Operator modifier adopted from zi.tools / 白式 IDS *)
op_modifier = "[", mod_char, { mod_char }, "]" ;
mod_char    = digit | ":" | "," | "." | "_" | "-" | "|"
            | "x" | "a" | "b" | "c" | "d" | "l" | "r" ;

(* Encoded component: canonical Unicode ideograph, radical, or CJK stroke + optional selector *)
encoded_component = base_char, [ variation_selector ] ;
variation_selector = ? U+FE00..U+FE0F ? | ? U+E0100..U+E01EF ? ;

(* Append-only project component ledger: ids-input/data/custom-ids.tsv *)
atlas_entity = "&X-", digit, digit, digit, digit, digit, ";" ;

(* Inline stroke chain for novel/unlisted unencoded components *)
stroke_chain = "#(", stroke_body, ")" ;
stroke_body  = stroke_atom, { stroke_atom } ;
stroke_atom  = ? CJK stroke U+31C0..U+31E5 ? | "-" | "/" | "\\" | "|" | "," | "." ;

digit = "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" ;
```

## 3. Canonicalization Rules

1. **CJK Radical Supplement folding:** Non-canonical radical tokens that collide with standard components (the `ZITOOLS_CANONICAL_COMPONENTS` table in `src/han2ids/dialects.py`, such as `𤣩 → 王`, `⺮ → 𥫗`, `⻌/⻍/⻎ → 辶`, `⺡ → 氵`, `⺾ → 艹`) are folded to their canonical forms.
2. **Variation selector preservation:** Explicit IVS/SVS variation selectors attached to a base component are preserved in `atlas` output; orphan selectors (at index 0, after an operator, or after another selector) are invalid.
3. **Custom component entities (`&X-NNNNN;`):**
   - Must match `^&X-\d{5};$` (exactly five decimal digits, zero-padded, e.g. `&X-00053;`).
   - Identifiers are minted once in `ids-input/data/custom-ids.tsv` and map to PUA `U+F0000 + N` for font synthesis in `han-compose`.
   - Retired/merged identifiers should be normalized to their surviving target before training.
4. **Disallowed constructs:**
   - BabelStone numbered components `{53}`
   - CHISE entities `&CDP-8964;`, `&GT-K00877;`, `&U-i001+...;`
   - Unknown placeholder `？` (rejected by `validate_atlas_ids`; used only as non-strict fallback in `convert_dialect`)
   - `zi.tools` level-0 suffix notes (`.`, `d`, `t`, `H`, `T`, `(.)`, `(H,K)`)

## 4. Python API and CLI

```python
from han2ids.dialects import convert_dialect, validate_atlas_ids

convert_dialect("⿰𤣩&X-00053;", "atlas")       # "⿰王&X-00053;"
convert_dialect("⿰亻{53}", "atlas", strict=True)  # raises ValueError

ok, errors = validate_atlas_ids("⿱&X-00067;灬")   # (True, [])
```

```sh
han2ids glyph.png --checkpoint models/han2ids-v0.15-zitools-soup.pt --dialect atlas
```

## 5. Training & Decoder Roadmap (v0.16+)

- **Prefix token:** Reserve `<atlas>` alongside `<zitools>` in the tokenizer vocabulary so dual-head or fine-tuned checkpoints can target `atlas` directly without breaking existing `zi.tools` weights.
- **Label compilation:** Combine `ids-input/data/zi-tools-rows.tsv.gz` (levels 1–2), `ids-input/data/ids-project.tsv`, and `ids-input/data/custom-forms.tsv` (substituting verified `&X-NNNNN;` equivalents where attested).
- **Grammar masking:** Existing `_token_arities` in `src/han2ids/grammar.py` already treats `&X-NNNNN;` and `#(...)` as single leaf tokens (`arity = 0`) and parameterized IDCs as operators (`arity = 2` or `3`), so no decoder architecture change is required.

## 6. Sources

- `ids-input`: `data/baishi-ids.ebnf` (ISO/IEC 14977 EBNF for `zi.tools` / 白式 IDS, MIT), `docs/custom-components.md`, and `data/custom-ids.tsv` (`&X-NNNNN;` ledger).
- Unicode Standard 18.0.0, Chapter 18 (Ideographic Description Sequences, `U+2FF0..U+2FFF`, `U+31EF`, `U+303E`).
