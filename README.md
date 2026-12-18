# Smart Data Minimisation for Memory-Enabled AI Assistants

**Sujay Pari** · M599 MSc dissertation · GISMA University of Applied Sciences · December 2026

[Read the dissertation](Dissertation.pdf) · [Word edition](Dissertation.docx) · [Interactive dashboard](index.html) · [Verify the results](REPRODUCTION.md)

How much evidence remains available when a conversation must be shortened before the next question is known? Six retention policies were evaluated on the same 500 LongMemEval questions. Storage was measured across all histories. Evidence was scored on the 470 questions with annotated text.

## Main finding

Under a 50% storage allowance on S-Cleaned, Relay Core saved **50.19% of bytes** and retained **96.24% of annotated evidence**. The full store recovered the most evidence before the input check. Core led when requests exceeding 32,256 input tokens were refused and scored zero.

| Search | Full store before | Core before | Full store after | Core after |
|---|---:|---:|---:|---:|
| BM25 | 95.14% | 90.38% | 87.59% | 90.38% |
| MiniLM | 92.38% | 90.85% | 89.62% | 90.85% |
| Hybrid | 97.19% | 91.66% | 89.20% | 91.66% |

These scores measure evidence coverage. Answer correctness was outside the evaluation.

The [Word](Dissertation.docx) and [PDF](Dissertation.pdf) editions report exploratory paired intervals in Appendix E. After refusal, the intervals for Core minus the full store include zero for all three searches. The observed lead therefore does not establish a general advantage. The [replication guide](REPRODUCTION.md) gives the calculation and identifies the 30 reserved questions discussed in Section 6.6.

## Explore the results

Download [index.html](index.html) using the raw file download button and open it locally in a browser. This is the standalone dashboard named in Appendix D, published here as index.html. It works offline. The initial view corresponds to Table 5, with hybrid search selected.

![Half-storage S-Cleaned results across the full benchmark](Dashboard.png)

## How the sample was used

The 120 development questions and 380 other questions make up the same benchmark. Section 5.4 examines 219 eligible questions after excluding known Relay comparisons and initial pilots. Core retained 98.17% of evidence in this retrospective check. Previous benchmark-wide analyses limit claims about independent validation.

## Research materials

- [Scores.zip](Scores.zip) contains 48,000 numerical records, a question allocation map and the archived summary for the supplementary controls. No conversation text is distributed.
- [Aggregates.json](Aggregates.json) reports the full and subset results for S-Cleaned at half storage. [verify.py](verify.py) reconstructs them from the archive.
- [memory_study.py](memory_study.py) contains the portable five-policy implementation described in Appendix E. The six-policy numerical archive includes Dream V2. [test_memory.py](test_memory.py) checks constructed examples and reference values.
- [Reproduction guide](REPRODUCTION.md) explains the metrics, dependencies and limits of the public materials.
