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

ids = strokeChain, [ compQualifier ]
    | unaryOp, component
    | binaryOp, component, component
    | parameterizedOp, [ opModifier ], component, component
    | ternaryOp, component, component, component ;

component = ids
          | encodedComponent, [ compQualifier ]
          | atlasEntity, [ compQualifier ]
          | strokeChain, [ compQualifier ] ;

(* Operators: Unicode 18.0.0 Ideographic Description Characters *)
unaryOp         = "⿾" | "⿿" | "〾" ;
binaryOp        = "⿰" | "⿱" | "⿸" | "⿹" | "⿺" | "⿽" ;
parameterizedOp = "⿴" | "⿵" | "⿶" | "⿷" | "⿼" | "⿻" | "㇯" ;
ternaryOp       = "⿲" | "⿳" ;

(* Operator geometry modifier (adopted from zi.tools / 白式 IDS) *)
opModifier = "[", modChar, { modChar }, "]" ;
modChar    = digit | ":" | "," | "." | "_" | "-" | "|"
           | "x" | "a" | "b" | "c" | "d" | "l" | "r" ;

(* Database-backed component variant qualifier *)
compQualifier = "[", qualPair, { ",", qualPair }, "]" ;
qualPair      = qualNs, ":", qualVal ;
qualNs        = lower, { lower | digit | "_" | "-" } ;
qualVal       = valChar, { valChar } ;
valChar       = letter | digit | "." | "_" | "+" | "-" ;

(* Encoded component: canonical Unicode ideograph, radical, or CJK stroke + optional selector *)
encodedComponent  = baseChar, [ variationSelector ] ;
baseChar          = ? Unicode CJK unified/compatibility ideograph, Kangxi/CJK radical, CJK stroke, or CJK symbol (excluding IDC operators and placeholders) ? ;
variationSelector = ? U+FE00 to U+FE0F ? | ? U+E0100 to U+E01EF ? ;

(* Append-only project component ledger: ids-input/data/custom-ids.tsv *)
atlasEntity = "&X-", digit, digit, digit, digit, digit, ";" ;

(* Inline stroke chain for novel/unlisted unencoded components *)
strokeChain = "#(", strokeBody, ")" ;
strokeBody  = strokeAtom, { strokeAtom } ;
strokeAtom  = ? CJK stroke U+31C0 to U+31E5 or single-stroke CJK ideograph/radical such as 𠃌 (U+200CC) ?
            | "-" | "/" | "\\" | "|" | "," | "." ;

lower  = ? ASCII lowercase letter a to z ? ;
letter = ? ASCII letter A to Z or a to z ? ;
digit  = ? ASCII decimal digit 0 to 9 ? ;
```

## 3. Database-Backed Variant Identity (Beyond UCV)

Unicode UCV only covers ~400 IRG print-unification rules and misses historical, woodblock, manuscript, calligraphic, and fine sub-stroke variants. In Atlas IDS, **external standards (`ucv`, `ivd`, `region`) are secondary metadata/relations on database entries, never the primary identity of a variant** (matching `ids-input/docs/custom-components.md`).

Qualifiers attach directly to any component leaf (`木[f:03]`, `示[f:02,pos:L]`, `&X-00067;[f:02]`) and never collide with operator modifiers because operators and component leaves occupy distinct grammar positions:

| Tier | Namespace | Example | Role & backing database |
| --- | --- | --- | --- |
| **Primary** | `f` / `form` | `木[f:03]`, `木[form:hookless]` | Open-ended, append-only component form ID from our own component atlas (`ids-input/data/component-forms.tsv`, `han-decompose` cuts) — covers any historical, regional, or sub-stroke variant regardless of UCV |
| **Primary** | `&X-NNNNN;` | `&X-00067;`, `&X-00067;[f:02]` | Append-only custom component ledger (`ids-input/data/custom-ids.tsv`) for unencoded components |
| **Primary** | `#(...)` | `#(-𠃌㇉)` | Inline stroke chain for novel or unlisted unencoded components |
| **Structural** | `pos` | `示[pos:L]`, `辶[pos:bl0]` | Positional cut class (`han-compose` / `han-decompose` `(class, style, place)`) |
| **Micro-feature** | `stroke` / traits | `木[hook:0]`, `口[open:bottom]` | Composable sub-stroke / connection / hook traits finer than `zi.tools` lv0, usable directly or to index forms in the DB |
| **Attestation** | `src` | `𬻌[src:R+0831]` | Direct reference to a Rare Character Compendium (`R+XXXX`) or Glyph Atlas sighting |
| **Cross-ref (optional)** | `ucv`, `region` | `艹[ucv:152.2]`, `骨[region:J]` | Optional external cross-references when a form happens to align with an IRG UCV rule or regional standard |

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

convert_dialect("⿱艹[f:02,pos:T]早", "atlas")       # "⿱艹[f:02,pos:T]早"
convert_dialect("⿱艹[f:02,pos:T]早", "zitools")     # "⿱艹早"
convert_dialect("⿰𤣩[form:hookless]里", "atlas")    # "⿰王[form:hookless]里"
convert_dialect("⿰木[hook:0]日", "atlas")           # "⿰木[hook:0]日"

ok, errors = validate_atlas_ids("⿱&X-00067;[f:02]灬")  # (True, [])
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
