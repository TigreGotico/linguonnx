# Translation speed
<!-- agent-hint
covers: the time per sentence of the default route for five pairs from English
source: benchmarks/speed.json
generated: no
verify: pytest -q test/test_docs_precision_speed.py test/test_benchmark_scripts.py
see: translate.md
note: `benchmarks/speed.py` writes the result file
-->

This page gives the time per sentence of the default route for five pairs
from English: en→pt-PT, en→pt-BR, en→es, en→fr and en→de.

![Median ms per sentence of each pair, precision and beam count, with argos-translate as a reference](img/speed.png)

`img/plot_speed.py` makes this figure from `benchmarks/speed.json`.

## Method

- The input is 50 fixed English sentences in `benchmarks/speed_sentences.en.txt`:
  lines 1 to 50 of `NTREX-128/newstest2019-src.eng.txt` in
  [MicrosoftTranslator/NTREX](https://github.com/MicrosoftTranslator/NTREX)
  at commit `468c6b69c7f6a75d31d4743d9daba2af566cc18d` (CC-BY-SA-4.0).
- For each precision, the script calls `load_translator(precision=...)` and
  measures the route that `route("en", tgt)` returns. The `Models` column
  gives the model ids of that route.
- Each setting runs with `num_beams` 1 (greedy) and 4.
- `LINGUONNX_THREADS=1` sets one intra-op thread for each ONNX Runtime session.
- One untimed warm-up sentence loads the models first. The script then times
  each sentence. The p90 is the nearest-rank 90th percentile.
- `speed.json` records the linguonnx version, the CPU model, the thread count
  and the run date in each row.
- The CPU is an Intel Core i9-11900H. The runs used one thread on a shared
  laptop with other load, under `nice -n 19`. The row groups ran at different
  times. The numbers apply only to that machine and that load.
- For pt-PT and pt-BR, the int8 rows and the fp32 rows use different models:
  `opus-mt-en-pt-int8` and `nos-coda_iacobus-en-pt`. Thus the difference
  between these rows is not only the precision.
- argos-translate is a reference only. It is not a dependency of linguonnx.
  It ran in a separate virtual environment with `ARGOS_INTER_THREADS=1` and
  `ARGOS_INTRA_THREADS=1`, and its default beam size of 4. It has one en→pt
  package, so its pt-PT and pt-BR rows use the same model.

To measure again:

```bash
LINGUONNX_THREADS=1 python benchmarks/speed.py
# in a virtual environment that has argos-translate:
ARGOS_INTER_THREADS=1 ARGOS_INTRA_THREADS=1 python benchmarks/speed.py --argos
python docs/img/plot_speed.py
```

## Result

| Package | Pair | Precision | Beams | Models | Median ms | p90 ms |
| --- | --- | --- | --- | --- | ---: | ---: |
| linguonnx | en→pt-PT | fp32 | 1 | `nos-coda_iacobus-en-pt`, `desacordo-pt-PT` | 622 | 1121 |
| linguonnx | en→pt-PT | fp32 | 4 | `nos-coda_iacobus-en-pt`, `desacordo-pt-PT` | 721 | 1273 |
| linguonnx | en→pt-PT | int8 | 1 | `opus-mt-en-pt-int8`, `desacordo-pt-PT` | 1515 | 2634 |
| linguonnx | en→pt-PT | int8 | 4 | `opus-mt-en-pt-int8`, `desacordo-pt-PT` | 2941 | 5052 |
| linguonnx | en→pt-BR | fp32 | 1 | `nos-coda_iacobus-en-pt` | 709 | 1251 |
| linguonnx | en→pt-BR | fp32 | 4 | `nos-coda_iacobus-en-pt` | 822 | 1392 |
| linguonnx | en→pt-BR | int8 | 1 | `opus-mt-en-pt-int8` | 1666 | 2864 |
| linguonnx | en→pt-BR | int8 | 4 | `opus-mt-en-pt-int8` | 2636 | 4570 |
| linguonnx | en→es | fp32 | 1 | `opus-mt-en-es` | 572 | 1020 |
| linguonnx | en→es | fp32 | 4 | `opus-mt-en-es` | 673 | 1195 |
| linguonnx | en→es | int8 | 1 | `opus-mt-en-es-int8` | 909 | 1591 |
| linguonnx | en→es | int8 | 4 | `opus-mt-en-es-int8` | 1867 | 3457 |
| linguonnx | en→fr | fp32 | 1 | `opus-mt-en-fr` | 585 | 1130 |
| linguonnx | en→fr | fp32 | 4 | `opus-mt-en-fr` | 769 | 1351 |
| linguonnx | en→fr | int8 | 1 | `opus-mt-en-fr-int8` | 1249 | 2121 |
| linguonnx | en→fr | int8 | 4 | `opus-mt-en-fr-int8` | 2279 | 4407 |
| linguonnx | en→de | fp32 | 1 | `opus-mt-en-de` | 588 | 1052 |
| linguonnx | en→de | fp32 | 4 | `opus-mt-en-de` | 708 | 1265 |
| linguonnx | en→de | int8 | 1 | `opus-mt-en-de-int8` | 852 | 1589 |
| linguonnx | en→de | int8 | 4 | `opus-mt-en-de-int8` | 1514 | 2991 |
| argos-translate | en→pt-PT | default | 4 | `translate-en_pt-1.9` | 264 | 475 |
| argos-translate | en→pt-BR | default | 4 | `translate-en_pt-1.9` | 244 | 423 |
| argos-translate | en→es | default | 4 | `translate-en_es-1.0` | 165 | 303 |
| argos-translate | en→fr | default | 4 | `translate-en_fr-1.9` | 292 | 558 |
| argos-translate | en→de | default | 4 | `translate-en_de-1.3` | 264 | 497 |

## Why the time differs

On this machine, the default route (int8, 4 beams) takes 5.7 to 11.3 times the
median time of argos-translate. The fastest linguonnx setting (fp32, 1 beam)
takes 2.0 to 3.5 times as long. Two settings change the time of linguonnx:

- **Beam count.** Going from 1 beam to 4 multiplies the median time by 1.6 to
  2.1 for int8 and by 1.2 to 1.3 for fp32.
- **Precision.** For en→es, en→fr and en→de, where both precisions use the
  same model, int8 takes 1.4 to 2.1 times as long as fp32 with 1 beam and 2.1
  to 3.0 times as long with 4 beams. Dynamic quantization may cost more per
  decoder step than it saves when each step generates one token. No test in
  this repository measured that explanation.

argos-translate runs 4 beams. With 4 beams in both packages, fp32 still takes
2.6 to 4.1 times as long as argos-translate. The section "Where the decode time
goes" gives the time inside the graph runs for one model. No test in this
repository compares that model with argos-translate.

The time also differs between the linguonnx pairs. The en→pt route uses
`opus-mt-en-pt-int8`, which has 441 MB in the registry. The en→es route uses
`opus-mt-en-es-int8`, which has 172 MB. The published `config.json` of
`opus-mt-en-pt-onnx` (in `int8/`) sets `d_model` 1024 and `encoder_ffn_dim`
4096. The one of `opus-mt-en-es-onnx` sets 512 and 2048. The larger model may
explain part of the higher en→pt times with 1 beam. No test isolates it.

The caveats of the method apply to all of these numbers: one thread, a shared
laptop, one run for each row, and different models for pt-PT and pt-BR in
the int8 and fp32 rows.

## Where the decode time goes

`benchmarks/decode_profile.py` times each part of the decode loop for
`opus-mt-en-da` in fp32 with one thread. It translates the 50 sentences of the
method above with 1 and 4 beams, repeats each setting 3 times, and writes the
median repeat to `benchmarks/decode_profile.json`. The model ships three graphs:
`encoder_model.onnx`, `decoder_model.onnx` and `decoder_with_past_model.onnx`.
The decoder runs the first for the source, the second for step 0 and the third
for every later step. The with-past graph takes 24 cache inputs and returns
12 of them: only the self-attention entries. A beam reorder gathers those 12. To measure again, run
`LINGUONNX_THREADS=1 python benchmarks/decode_profile.py`.

| Part | 1 beam | 4 beams |
| --- | ---: | ---: |
| Time per sentence | 413.6 ms | 472.1 ms |
| Graph runs of ONNX Runtime | 99.2 % | 88.7 % |
| Feeds and cache dict of each step | 0.1 % | 0.1 % |
| Beam reorder | 0.0 % | 1.1 % |
| Log-softmax | 0.0 % | 3.9 % |
| Other Python (tokenizer, loop, beam bookkeeping) | 0.7 % | 6.1 % |
| Graph time alone (median run time times the run count) | 95.0 % | 87.1 % |

A sentence takes 30.0 decoder steps with 1 beam and 32.2 with 4 beams. The
median run of the with-past graph takes 12.1 ms with 1 beam and 11.9 ms with
4 beams, so one run costs about the same for 1 row and for 4 rows. For `opus-mt-en-da`, the graph runs are 88.7 % or
more of the time in both settings. The copy of the cache dict in each step costs 0.1 %, because it
copies references and not tensors. The with-past graph of this model takes no
`encoder_hidden_states` input. The only copy of the hidden states is one
`np.repeat` for each sentence in beam search, which is part of the other
Python. For this model, the Python outside the graph runs takes at most
11.3 % of the time, and most of the time is inside the graph runs.

These shares are for `opus-mt-en-da` only. They can differ for a larger model,
such as the en→pt Transformer-big with `d_model` 1024.

---
[← Prev](language-tags.md) · [Home](index.md) · [Next →](models.md)
