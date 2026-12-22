# Atlas IDS Format (`atlas`) Specification

**Status:** Draft v0.1 (`han2ids` dialect `atlas`, planned decoder prefix `<atlas>` for v0.16+)

Atlas IDS is a database-backed, ultra-fine Ideographic Description Sequence format shared by `han2ids` (OCR), `ids-input` (search and editing), `han-compose` (outline synthesis), and `glyph-atlas` / `unencoded-db`. It is designed to be **finer than `zi.tools` level 0**, capable of distinguishing any attested glyphic, regional, UCV, positional, or sub-stroke variant recorded in the project databases, while projecting deterministically down to coarse structural IDS (`zitools`, `unicode`) when needed.

## 1. Design goals

- **Finer than `zi.tools` lv0, backed by databases:** Instead of `zi.tools` level-0's ad-hoc single-letter suffixes (`.`, `d`, `t`, `H`, `T`, `b`, `z`), every component leaf may carry typed, database-backed `[namespace:value,...]` qualifiers addressing UCV rules, named component forms, positional cuts, regional designs, or compendium records.
- **Project-owned custom components:** Recurring unencoded components use the append-only `&X-NNNNN;` ledger (`ids-input/data/custom-ids.tsv`, mapped to PUA `U+F0000 + N` and prerendered in `han-compose`). Novel or unlisted unencoded components use `#(...)` stroke chains. BabelStone `{N}` and CHISE `&CDP-...;` / `&GT-...;` / `&U-i...;` entities are disallowed.
- **Deterministic multi-tier projection:**
  - **Ultra-fine (`atlas`):** Retains operator `[...]` geometry, component `[ns:val,...]` database qualifiers, Unicode IVS/SVS selectors, `&X-NNNNN;` entities, and `#(...)` stroke chains.
  - **Structural (`zitools` / `unicode`):** Deterministically strips component `[ns:val,...]` qualifiers (and selectors) for coarse search, indexing, and cross-variant equivalence.
- **Strict prefix grammar:** Every sequence satisfies Unicode IDC operand arity with zero dangling operands and zero unknown placeholders (`？`).

## 2. Formal Grammar (ISO/IEC 14977 EBNF)

```ebnf
(* Atlas IDS v0.1 grammar in ISO/IEC 14977 EBNF *)

ids = stroke_chain, [ comp_qualifier ]
    | unary_op, component
    | binary_op, component, component
    | parameterized_op, [ op_modifier ], component, component
    | ternary_op, component, component, component ;

component = ids
          | encoded_component, [ comp_qualifier ]
          | atlas_entity, [ comp_qualifier ]
          | stroke_chain, [ comp_qualifier ] ;

(* Operators: Unicode 18.0.0 Ideographic Description Characters *)
unary_op         = "⿾" | "⿿" | "〾" ;
binary_op        = "⿰" | "⿱" | "⿸" | "⿹" | "⿺" | "⿽" ;
parameterized_op = "⿴" | "⿵" | "⿶" | "⿷" | "⿼" | "⿻" | "㇯" ;
ternary_op       = "⿲" | "⿳" ;

(* Operator geometry modifier (adopted from zi.tools / 白式 IDS) *)
op_modifier = "[", mod_char, { mod_char }, "]" ;
mod_char    = digit | ":" | "," | "." | "_" | "-" | "|"
            | "x" | "a" | "b" | "c" | "d" | "l" | "r" ;

(* Database-backed component variant qualifier *)
comp_qualifier = "[", qual_pair, { ",", qual_pair }, "]" ;
qual_pair      = qual_ns, ":", qual_val ;
qual_ns        = lower, { lower | digit | "_" | "-" } ;
qual_val       = val_char, { val_char } ;
val_char       = letter | digit | "." | "_" | "+" | "-" ;

(* Encoded component: canonical Unicode ideograph, radical, or CJK stroke + optional selector *)
encoded_component  = base_char, [ variation_selector ] ;
variation_selector = ? U+FE00..U+FE0F ? | ? U+E0100..U+E01EF ? ;

(* Append-only project component ledger: ids-input/data/custom-ids.tsv *)
atlas_entity = "&X-", digit, digit, digit, digit, digit, ";" ;

(* Inline stroke chain for novel/unlisted unencoded components *)
stroke_chain = "#(", stroke_body, ")" ;
stroke_body  = stroke_atom, { stroke_atom } ;
stroke_atom  = ? CJK stroke U+31C0..U+31E5 ? | "-" | "/" | "\\" | "|" | "," | "." ;

lower  = "a".."z" ;
letter = "A".."Z" | "a".."z" ;
digit  = "0".."9" ;
```

## 3. Standard Component Qualifier Namespaces

Qualifiers attach directly to any component leaf (`艹[ucv:152.2]`, `木[form:hookless,pos:L]`, `&X-00067;[var:2]`) and never collide with operator modifiers because operators and component leaves occupy distinct grammar positions:

| Namespace | Example | Backing database |
| --- | --- | --- |
| `ucv` | `艹[ucv:152.2]` | Unicode UCV rule & sub-form (`ids-input/data/ucv-forms.json.gz`) |
| `form` | `木[form:hookless]` | Named component form (`ids-input/data/component-forms.tsv`, `custom-forms.tsv`) |
| `pos` | `示[pos:L]`, `辶[pos:⿺0]` | Positional cut class (`han-compose` / `han-decompose` `(class, style, place)`) |
| `region` | `骨[region:J]` | Regional printed design (`G`, `H`, `T`, `J`, `K`, `V`, `U`, `S`) |
| `var` | `&X-00067;[var:2]` | Sub-variant index within a custom component entry |
| `src` | `𬻌[src:R+0831]` | Compendium / IVD / Glyph Atlas attestation ID |

## 4. Canonicalization Rules

1. **CJK Radical Supplement folding:** Non-canonical radical tokens that collide with standard components (`ZITOOLS_CANONICAL_COMPONENTS` in `src/han2ids/dialects.py`, such as `𤣩 → 王`, `⺮ → 𥫗`, `⻌/⻍/⻎ → 辶`, `⺡ → 氵`, `⺾ → 艹`) are folded to their canonical base while preserving any attached IVS/SVS selector and `[...]` qualifier.
2. **Variation selector preservation:** Explicit IVS/SVS selectors attached to a base component are preserved; orphan selectors (at index 0, after an operator, or after another selector) are rejected.
3. **Custom component entities (`&X-NNNNN;`):**
   - Must match `^&X-\d{5};$` (five zero-padded decimal digits, e.g. `&X-00053;`).
   - Retired/merged identifiers normalize to their surviving target before training.
4. **Disallowed constructs:**
   - BabelStone numbered components `{53}`
   - CHISE entities `&CDP-8964;`, `&GT-K00877;`, `&U-i001+...;`
   - Unknown placeholder `？` (rejected by `validate_atlas_ids`; used only as non-strict fallback in `convert_dialect`)
   - Unqualified `zi.tools` level-0 suffix letters (`.`, `d`, `t`, `H`, `T`, `(.)`, `(H,K)`)

## 5. Python API and CLI

```python
from han2ids.dialects import convert_dialect, validate_atlas_ids

convert_dialect("⿱艹[ucv:152.2,pos:T]早", "atlas")    # "⿱艹[ucv:152.2,pos:T]早"
convert_dialect("⿱艹[ucv:152.2,pos:T]早", "zitools")  # "⿱艹早"
convert_dialect("⿰𤣩[form:hookless]里", "atlas")      # "⿰王[form:hookless]里"

ok, errors = validate_atlas_ids("⿱&X-00067;[var:2]灬")  # (True, [])
```

```sh
han2ids glyph.png --checkpoint models/han2ids-v0.15-zitools-soup.pt --dialect atlas
```

## 6. Training & Decoder Roadmap (v0.16+)

- **Prefix token:** Reserve `<atlas>` alongside `<zitools>` in the tokenizer vocabulary so checkpoints can decode either structural `zi.tools` or ultra-fine `atlas` sequences.
- **Database-backed label compilation:** Build training targets from `ids-input` (`zi-tools-rows.tsv.gz`, `ids-project.tsv`, `custom-forms.tsv`, `ucv-forms.json.gz`, `component-forms.tsv`) and `han-compose` positional cuts so every visual distinction rendered in synthetic or real glyphs carries an explicit database qualifier.
- **Grammar masking:** `src/han2ids/tokenizer.py` already tokenizes `component[ns:val,...]`, `&X-NNNNN;[...]`, and `#(...)[...]` as single leaf tokens (`arity = 0`), so existing grammar-constrained beam decoding in `src/han2ids/grammar.py` works without architectural changes.

## 7. Sources

- `ids-input`: `data/baishi-ids.ebnf` (ISO/IEC 14977 EBNF for `zi.tools` / 白式 IDS, MIT), `docs/custom-components.md`, `data/custom-ids.tsv`, `data/ucv-forms.json.gz`, and `data/component-forms.tsv`.
- `han-compose`: structure-conditioned `(class, style, place)` positional cut library.
- Unicode Standard 18.0.0, Chapter 18 (Ideographic Description Sequences, `U+2FF0..U+2FFF`, `U+31EF`, `U+303E`).
