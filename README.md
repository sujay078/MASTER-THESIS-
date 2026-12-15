# Smart Data Minimisation for Memory-Enabled AI Assistants

**Sujay Pari** · MSc Data Science, Artificial Intelligence and Digital Business · GISMA University of Applied Sciences · December 2026

How much of a conversation can an assistant discard before it knows the next question? This study tracks the evidence that survives a storage limit, the evidence that search finds, and the requests that fit the reader.

[Dissertation PDF](Dissertation.pdf) · [Editable Word document](Dissertation.docx) · [Dashboard preview](Dashboard.png) · [Interactive dashboard file](index.html) · [Research code](memory_study.py) · [Replication guide](REPRODUCTION.md)

The illustrated edition includes 24 figures and 21 numbered tables. See pages 16 and 22–31 for the experimental design, architecture and decision paths. The dashboard appears on page 39 and in Appendix D.

## Explore the dashboard

[Download the standalone dashboard](https://raw.githubusercontent.com/sujay078/MASTER-THESIS-/main/index.html). Save the page as **index.html** and open the saved file in a browser. If GitHub shows the HTML source, use the download button in [the file view](https://github.com/sujay078/MASTER-THESIS-/blob/main/index.html). The dashboard needs no server, sign-in or remote data.

![S-Cleaned results under hybrid search at half storage](Dashboard.png)

Start with S-Cleaned and the 50% cap. Read down the rows to compare policies. Change the search method to compare rankers on the same store. Oracle has at most six sessions, so every surviving session is selected under the ten-session rule.

Use the question filter to see how the denominator changes across tasks. The Relay Neural shortcut selects Relay Credit with hybrid search at 50%. The reader table is a processing snapshot from 15 December 2026. A pending request has no answer rating.

## Findings

The original whole-session comparison covered 500 S-Cleaned histories. At half storage, Smart retained 59.81% of annotated text and FIFO retained 56.03% on 470 eligible histories. Both answered 26 of the same 106 valid questions correctly in the earlier assisted researcher review.

The matched extension uses the same 120 question identifiers in each view, including four abstention cases. The following percentages are mean annotated evidence recovered across the 116 eligible S-Cleaned questions at the main limit, before checking context length.

| Policy | BM25 | MiniLM | Hybrid |
| --- | ---: | ---: | ---: |
| Full store (uncapped) | 94.32% | 91.94% | 97.87% |
| Static FIFO | 57.06% | 56.65% | 58.79% |
| Smart | 54.90% | 53.62% | 54.49% |
| Relay Core | 86.13% | 87.28% | 85.93% |
| Relay Credit | 81.66% | 77.92% | 83.59% |

Relay Neural is Relay Credit with hybrid search. Core is the leading restricted candidate for a fresh answer review in this comparison. The extension measures evidence availability and reader feasibility. It has no new human accuracy scores.

## Materials

- [Aggregates.json](Aggregates.json) contains grouped metrics, paired differences and question counts.
- [memory_study.py](memory_study.py) implements the five retention policies and three searches for local benchmark files.
- [test_memory.py](test_memory.py) uses constructed fixtures and checks aggregate consistency.
- [REPRODUCTION.md](REPRODUCTION.md) explains the controls, dependencies, denominators and limits on exact replication.

The public edition omits the student identifier. No source transcripts, formatted requests, generated answers, individual ratings or private review keys are distributed. The original dataset is available from [LongMemEval-Cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned).
