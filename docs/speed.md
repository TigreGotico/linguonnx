# Translation speed
<!-- agent-hint: `benchmarks/speed.py` writes `benchmarks/speed.json`; `test/test_benchmark_scripts.py` compares the table below with that file. -->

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
