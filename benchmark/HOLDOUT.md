# IDS OCR v2 · private pilot

The [public competition](LEADERBOARD.md) uses v1. The v2 pilot tests an offline review and scoring process with previously evaluated source pools. Its images, labels and scores stay private.

## Screening audit · 2026-12-15

Two independent automated screenings compared each glyph with its proposed IDS, without model predictions. Both had to accept the component choices, order and layout. Human review is pending.

| Track | Source | Screened | Accepted | Characters in the public development set |
| --- | --- | ---: | ---: | ---: |
| Rare | [Extension J renders in Jigmo3](RESULTS.md#expanded-tracks-extension-j-irg-ws2024-unencoded-sightings-and-6-unseen-styles) | 32 | 22 | 0 |
| Historical | [Historical glyph crops](RESULTS.md#historical-manuscripts-and-steles), two source IDs represented after screening | 32 | 19 | 0 |
| Scan | Simulated scan and camera defects, six conditions | 32 | 26 | 26 |
| Handwriting | CASIA-HWDB1.1 test pool, one glyph per writer | 32 | 9 | 9 |
| **Total** | | **128** | **76** | **35** |

The pilot has 76 distinct characters outside both v1 competition tracks and the reviewed subset. None of its normalized images match the public clean or style archives. The [development archive](results/clean/dataset/) includes other images of 35 characters, so this pilot cannot establish character-level generalization.

The moderator's source manifests and review forms document these counts. The scan and handwriting descriptions rely on internal dataset labels, with independent source verification pending. Selection favors legible glyphs, particularly in handwriting, where one decision changes the track score by 11.11 percentage points.

Pilot commitment SHA-256

```text
f2624cc470a5314920320cd79ebf2c8723dbfb42316060d7ac30e49a54f9c395
```

## Prepare a new packet

Run from the repository root on Linux with the [benchmark dependencies](README.md). Keep all data outside Git in a restricted directory. Check source permissions, writer and training splits before sampling.

Each of `rare`, `historical`, `scan` and `handwriting` under `sources/` needs the [input and reference manifests](PROTOCOL.md) and matching PNGs. The moderator supplies these track assignments. The sampler checks IDs, image hashes, distinct characters and pixels, IDS syntax and the scorer's tree size limit.

```sh
umask 077
root="$HOME/.local/share/han2ids/new-holdout"
python -m benchmark.holdout prepare --source "$root/sources" \
  --per-track 32 --out "$root/packet"
```

The default excludes all public development characters. The pilot used the exception available through `--allow-development-characters` on both preparation and sealing. Public competition characters and duplicate pixels remain excluded.

## Independent review

Give each authorized reviewer a separate copy of only `images/`, `review.jsonl` and `form.json` from the packet. The review pairs each opaque image ID with one proposed IDS. Keep the full packet, original source manifests and completed forms for audit because each draw is randomized.

- Assign a different `reviewer-` ID followed by 8–64 lowercase hexadecimal digits to each reviewer. Record `kind` as `human` or `screening`.
- Enter `accept`, `reject` or `uncertain` for every ID without consulting predictions or the other reviewer. Preserve the packet digest.
- After verifying two people's identities and independence outside the tool, the moderator may pass their IDs to `--human-reviewers` when sealing. Both forms must declare `human` and match the roster. All other seals default to `screened`.

```sh
python -m benchmark.holdout seal --packet "$root/packet" \
  --reviews "$root/first.json" "$root/second.json" --out "$root/sealed"
```

Store the printed commitment digest separately before accepting predictions. It binds the reviewed packet, selection record, two forms, accepted inputs, private references and scoring code. Keep the matching code revision for replay.

## Moderator scoring

Run inference with read-only access to `sealed/blind/` alone. Keep participant code isolated from the moderator's filesystem. Use one locked submission per entry and withhold feedback until the round closes, since repeated aggregate scores can reveal individual answers.

Supply one uncompressed JSONL row per input with exactly `sample_id`, `status` and `candidates`. An `ok` row has one to five objects with consecutive `rank` values starting at 1 and nonblank `text` up to 512 code points. An `error` row has an empty list and scores zero.

```sh
python -m benchmark.holdout score --dataset "$root/sealed" \
  --commitment "$TRUSTED_SHA256" --predictions "$root/predictions.jsonl"
```

The file limit averages 32 KiB per image. The [frozen scorer](score.py) reports exact spelling and same-axis structure at ranks 1 and 1–5, plus top-1 component F1 and tree similarity. Each track averages by character, then each of the four tracks contributes 25% to the overall score before rounding.
