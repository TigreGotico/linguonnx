# Contributing
<!-- agent-hint
covers: how to add a model to the registry, what `scripts/sync_registry.py --check` does, and the tests to run
source: scripts/sync_registry.py, AGENTS.md
generated: no
verify: python scripts/sync_registry.py --help | grep -qxF "$(sed -n 's/^# \(usage: sync_registry.py .*\)/\1/p' docs/contributing.md)" && ! grep -oE '(scripts|test|benchmarks|linguonnx)/[a-zA-Z0-9_/.]*[a-zA-Z0-9_/]' docs/contributing.md | sort -u | while read -r f; do test -e "$f" || echo "$f"; done | grep .
see: models.md
-->

A model enters the registry when its repo exists in the `OpenVoiceOS-Model-Exports`
HuggingFace org and the registry generator reads it. Nobody writes a registry
entry by hand. The org also holds speech and voice exports, so the generator
reads only the repos whose model card carries one of the Hub tags `translation`,
`language-identification` or `dialect-identification` (for example through
`pipeline_tag: translation`). A repo without one of these tags does not enter
the registry, and `--check` does not report it.

```bash
python scripts/sync_registry.py --help
# usage: sync_registry.py [-h] [--check] [--offline]
```

`--check` writes nothing. It exits 1 when the committed registry differs from
the Hub.

## Add a model

1. Export the model to ONNX. `scripts/export/` holds the quantisation scripts
   and the IndicTrans2 export recipe.
2. Publish it as a repo in the `OpenVoiceOS-Model-Exports` org. The card or its YAML front
   matter must state the licence. The generator skips a repo whose licence it
   cannot read.
3. Run `python scripts/sync_registry.py`. It crawls the org and rewrites
   `linguonnx/model_index/translate.json` and `lid.json`. It also writes
   `skipped.json`, `translate_overruled.json` and `lid_overruled.json` in the
   same folder, and `test/data/hub_card_languages.json`. It needs network
   access.
4. Read the diff. The entry must show the languages, the licence and the size
   you expect. A repo that the script refuses is listed in
   `linguonnx/model_index/skipped.json`, with the reason.
5. If the registry counts change, update the constants in
   `test/test_translate_registry_numbers.py`. `test/test_docs.py` then checks
   the "What ships" table in [index.md](index.md).
6. Run `pytest test/ -m "not network"`, and open a pull request.

Curated fields (`notes`, `quality`, `language_flags`) are never overwritten by
the generator. See [models.md](models.md#keeping-it-in-sync) for the merge
rules and the fields that the generator derives from the Hub.

## What `--check` does

`python scripts/sync_registry.py --check` crawls the Hub, builds the registry
in memory, and compares it with the committed JSON. It writes nothing. It
exits 1 when they differ, and it prints the entries that are missing and the
entries that are stale. It also fails when the value that the generator
wanted for a curated field changed (`model_index/<kind>_overruled.json`).

The check reads each repo at the commit in the `revision` field of its
entries. A push to a repo after the sync is not drift. To move a model to a
newer commit, run the sync without `--check`: it writes the new `revision`.
`python scripts/sync_registry.py --check --offline` needs no network. It
fails when an entry that has an `hf_repo` lacks a 40-character hex `revision`,
or when `test/data/hub_revisions.json` differs from the registry.

No CI workflow runs it, because it needs the network and a crawl of every repo
in the org. A maintainer runs it. CI runs the offline registry tests, such as
`test/test_registry_sync.py` and `test/test_registry_invariants.py`.

## Check the docs

```bash
python scripts/docs_reference.py --check    # reference.md equals the public names
pytest -q test/test_docs.py                 # docs numbers equal benchmarks/results.json
python scripts/check_docs.py docs/routing.md   # runs the examples of one page
```

`scripts/check_docs.py` without an argument downloads models. A number in the
docs comes from `benchmarks/results.json` or from the registry. A printed value
in an example has its output in a `# ` comment, and `check_docs.py` compares
it.

## Measure translation on NTREX-128

`ntrex.py` measures translation quality on [NTREX-128](https://github.com/MicrosoftTranslator/NTREX).
Give it the path of a git clone of the NTREX repository and an output TSV file.
`speed.py` measures the time per sentence; [speed.md](speed.md) gives the method and the result.

```bash
python benchmarks/ntrex.py NTREX_DIR benchmarks/ntrex.tsv --rows 100   # chrF, old and new model of each pair
LINGUONNX_THREADS=1 python benchmarks/speed.py               # writes benchmarks/speed.json
```

- `ntrex.py` pins each model with `load_translator(models=[...])`. Its default
  pairs are the pairs of the NTREX tables in [routing.md](routing.md).
  The `route` column holds the model id. The `linguonnx_version` and
  `ntrex_commit` columns record the installed linguonnx and the commit of the
  NTREX clone.
- The Indic models need `linguonnx[indic]`. Without it, each IndicTrans2 row
  fails and scores 0.0.
- `test/test_ntrex_docs.py` compares each NTREX number in routing.md with
  `benchmarks/ntrex.tsv`. After a new run, change the docs to the new numbers.
- `ntrex.py` prints `rows in N, rows out M`. A row that fails counts in
  `errors` and not in `rows out`. In the score it counts as an empty
  hypothesis.
- The score is chrF2 over the corpus: `sacrebleu`, character order 6, word
  order 0, beta 2.
- Each measurement translates one warm-up row before the timer starts, so a
  model load or download is not in `ms_per_row`.
- chrF needs `sacrebleu`. linguonnx does not depend on `sacrebleu` or on
  argos-translate. Install them yourself.

## Rules

- `linguonnx/` never imports `torch`, `transformers` or `optimum`.
- Runnability and coverage are registry data. Do not put a list of
  architecture names in `graph.py`.

---
[← Prev](reference.md) · [Home](index.md)
