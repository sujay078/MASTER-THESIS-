# Checking the published results

This guide follows the [70-page dissertation](Dissertation.pdf). Chapter 4 (printed pages 11–25) describes the approach. Section 4.7 covers the paired analysis on page 15, and Section 4.8 discusses prior use of the benchmark on page 16. Chapter 5 (printed pages 26–42) reports and interprets the results. Appendix E gives the replication protocol on printed pages 55–57 (PDF pages 65–67).

Download and extract the repository. From its root, run these commands with Python 3.11 or later.

~~~sh
python verify.py
python -B -m unittest -v
~~~

Both commands work offline with the standard library. The first reads Scores.zip directly and checks 72 sets of summary values against Aggregates.json. The second runs tests on small constructed examples and reference values. Neither command starts a model or runs a benchmark experiment.

## Reading the data

The export contains 500 question indices, two history views, 16 policy and budget combinations and three searches. The uncapped store appears once at budget 50 and is shared across the three allowances. S denotes S-Cleaned. Fusion denotes hybrid search. The main table and verifier use S-Cleaned at half storage.

| Group | Histories included | Eligible for evidence means |
|---|---:|---:|
| Full benchmark | 500 | 470 |
| Development, indices 0–119 | 120 | 116 |
| Remaining, indices 120–499 | 380 | 354 |
| Retrospective eligible subset of the remaining group | 219 | 219 |

Join cases.csv and M599_380_Question_Map.csv on index. For Section 5.4 select evidence_eligible equal to 1, earlier_Relay_130 equal to 0 and initial_pilot_5 equal to 0. The archive contains 354 eligible remaining questions. Removing 130 prior Relay cases and five initial pilots leaves 219. Membership on an earlier sampling list alone does not establish a Relay evaluation. The 219 are included in the benchmark totals.

Storage savings use pooled byte totals. A blank evidence field denotes an abstention. Each eligible question contributes once to the mean, including observed zero scores. The before column measures retrieval. The after column assigns zero to oversized requests. Refused counts in the verifier refer to eligible cases only. Values in Aggregates.json are percentages except for counts.

Appendix_G_summary.txt preserves the original supplementary output. The labels age and speaker refer to turn FIFO and user-first FIFO respectively. Individual supplementary control scores were unavailable in this archive. The verifier checks the six main policies only.

## Implementation scope

The frozen numerical export is the source for Table 5 and the dashboard. The portable implementation covers the full store, FIFO, Smart, Relay Core and Relay Credit. Dream V2, prompt construction, model weights and raw conversations are outside this adaptation. The links on page iii and in Section 1.5 (printed page 3) open the current repository. Appendix E links to the scores and guide at the [original full-benchmark release](https://github.com/sujay078/MASTER-THESIS-/tree/bddb1439fd34ca318b510dfe3ee11baed0ab1a3d). Use the current guide for the six-chapter edition.

Obtain the [benchmark files](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) separately. Keep data and generated files outside the public repository.

```sh
python memory_study.py ../data/longmemeval_s_cleaned.json --policy Core --budget 50 --mode BM25
```

For MiniLM and Fusion, install NumPy and Hugging Face tokenizers. Supply a local [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) directory containing the F32 model.safetensors and tokenizer.json. The script makes no network requests.

```sh
python -m pip install numpy tokenizers
python memory_study.py ../data/longmemeval_s_cleaned.json --policy Credit --mode Fusion --budget 50 --model ../models/MiniLM
```

## Additional checks for the final edition

The development median in Table 14 uses all 120 hybrid Core inputs, including abstentions. The 30 reserved questions in Section 5.18 (printed page 41) belong to the retrospective set of 219 in Section 5.4. They are distinct from the 30 earlier Relay pilots. All 30 have evidence. The following code runs from the repository root with NumPy installed and uses only the archived scores. The intervals in Appendix E are exploratory percentile intervals in percentage points.

~~~python
import csv
import io
import statistics
import zipfile
import numpy as np
from verify import load, ROOT

rows, subset = load()
with zipfile.ZipFile(ROOT / "Scores.zip") as z:
    with z.open("M599_380_Question_Map.csv") as f:
        flags = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
        reserved = {int(r["index"]) for r in flags if r["reserved_from_earlier_Relay_30"] == "1"}
assert len(reserved) == 30 and reserved <= subset
for mode in ("BM25", "MiniLM", "Fusion"):
    pairs = {}
    for policy in ("Core", "Store"):
        group = [r for r in rows if r["source"] == "S" and r["budget"] == "50"
                 and r["method"] == policy and r["mode"] == mode]
        if policy == "Core" and mode == "Fusion":
            assert statistics.median(int(r["tokens"]) for r in group
                                     if int(r["index"]) < 120) == 13222.5
        pairs[policy] = {int(r["index"]): r for r in group if r["retrieved"] != ""}
    ids = sorted(pairs["Core"])
    assert len(ids) == 470 and ids == sorted(pairs["Store"])
    for after in (False, True):
        def score(row):
            return 0.0 if after and row["overflow"] == "True" else 100 * float(row["retrieved"])
        if mode == "BM25" and after:
            for name in ("Store", "Core"):
                print(name, "reserved", np.mean([score(pairs[name][i]) for i in reserved]))
        delta = [score(pairs["Core"][i]) - score(pairs["Store"][i]) for i in ids]
        means = np.random.default_rng(42).choice(delta, (10000, 470)).mean(axis=1)
        print(mode, "after" if after else "before", np.percentile(means, [2.5, 97.5]))
~~~
