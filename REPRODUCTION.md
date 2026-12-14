# Reproducing the retention and retrieval analysis

Use Python 3.11 or later. Run the following in a local copy of this folder.

```sh
python -B -m unittest -v
python memory_study.py --help
```

The tests use constructed fixtures and the aggregate export. The lexical route needs only the Python standard library. Obtain the [benchmark files](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) separately. Keep data and generated files outside the public repository.

```sh
python memory_study.py ../data/longmemeval_s_cleaned.json --policy Core --budget 50 --mode BM25
```

For MiniLM and Fusion, install NumPy and Hugging Face tokenizers. Supply a local [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) directory containing the F32 model.safetensors and tokenizer.json. The script makes no network requests.

```sh
python -m pip install numpy tokenizers
python memory_study.py ../data/longmemeval_s_cleaned.json --policy Credit --mode Fusion --budget 50 --model ../models/MiniLM
```

## Scope

This is a portable adaptation of the frozen retention, coverage and search functions. It omits private file locations, raw records, model answering, prompt construction and scoring keys. It reads a JSON array, processes one configuration and prints aggregate percentages. It does not modify inputs. The lexical and dense searches select up to ten surviving session groups. The hybrid method uses an 18-session shortlist and a 64-token excerpt encoder. Direct MiniLM uses 256 tokens.

Pass `--subset path/to/ids.json` with a locally held JSON array of unique identifiers to evaluate a specified sample. Without that option the script evaluates the complete input. The original fixed list is private. A newly sampled run cannot be expected to match the dissertation point estimates exactly. The public aggregates allow inspection of all reported combinations without the confidential research archive.

## Matching rules

1. Match the same question identifiers in each input view. Check category, question and reference equality. Keep the date provided by each source.
2. Use Store once and FIFO, Smart, Core and Credit at each of 25, 50 and 75 per cent. For every store run BM25, MiniLM and Fusion. A budget argument is ignored for Store.
3. For each of 120 questions per view there are 13 distinct storage configurations and three searches. Across the two views this gives 9,360 retrieval rows. Repeating Store for comparison in a dashboard does not add observations.
4. Calculate saving from pooled byte totals. Average annotated text shares across eligible questions. Exclude abstention cases from evidence denominators. Do not silently drop zero recovery.
5. For each paired comparison subtract on the same question. Sample the vector of differences with replacement 10,000 times using NumPy default_rng(42). Take the 2.5th and 97.5th percentiles of the means. Interpret intervals as exploratory.
6. Reproducing the reader timing or human judgements requires the restricted environment and review protocol. The public code performs no automatic human scoring.

## Aggregate schema

Keys in `metrics` follow view, category, budget, search and policy separated by vertical bars. S denotes S-Cleaned. Recovery before checking prompt length is `got`. The retained share is `ret`. The sensitivity measure `fitgot` sets evidence to zero for requests exceeding 32,256 input tokens. Values use percentage units. The fields `whole`, `zero`, `empty` and `over` count cases. The array in `diff` contains mean difference, lower limit, upper limit, higher count, tie count and lower count. The array in `histo` records changed selections, gains, ties, losses and the mean change when switching from MiniLM to hybrid search.

See Chapters 3–5 and Appendices A–E in the [dissertation](Dissertation.pdf) for measurement definitions and limitations.
