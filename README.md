# Smart Data Minimisation for Memory-Enabled AI Assistants

**Sujay Pari** · M599 MSc dissertation · GISMA University of Applied Sciences · December 2026

[Final dissertation · 70-page PDF](Dissertation.pdf) · [Editable Word edition](Dissertation.docx) · [Interactive dashboard](index.html) · [Verify the results](REPRODUCTION.md)

How much evidence remains available when a conversation must be shortened before the next question is known? Six retention policies were evaluated on the same 500 LongMemEval questions. Storage was measured across all histories. Evidence was scored on the 470 questions with annotated text.

## Dissertation guide

The six chapters contain 15,557 words, including headings, captions and tables. The PDF opens with ten preliminary pages, so printed page 1 is PDF page 11.

| Chapter | Title | Printed pages | PDF pages |
|---|---|---:|---:|
| 1 | Introduction | 1–3 | 11–13 |
| 2 | Foundations | 4–7 | 14–17 |
| 3 | Related Work | 8–10 | 18–20 |
| 4 | Approach | 11–25 | 21–35 |
| 5 | Evaluation and Results | 26–42 | 36–52 |
| 6 | Conclusion | 43–44 | 53–54 |

References occupy printed pages 45–48 (PDF pages 55–58). Appendices A–G cover printed pages 49–60 (PDF pages 59–70), including the dashboard in Appendix D, the replication protocol in Appendix E and the exploratory controls in Appendix G.

## Main finding

Under a 50% storage allowance on S-Cleaned, Relay Core saved **50.19% of bytes** and retained **96.24% of annotated evidence**. The full store recovered the most evidence before the input check. Core led when requests exceeding 32,256 input tokens were refused and scored zero.

| Search | Full store before | Core before | Full store after | Core after |
|---|---:|---:|---:|---:|
| BM25 | 95.14% | 90.38% | 87.59% | 90.38% |
| MiniLM | 92.38% | 90.85% | 89.62% | 90.85% |
| Hybrid | 97.19% | 91.66% | 89.20% | 91.66% |

These scores measure evidence coverage. Answer correctness was outside the evaluation.

Section 5.1 reports the main comparison. Section 4.7 describes the paired analysis and Appendix E reports the exploratory intervals. After refusal, the intervals for Core minus the full store include zero for all three searches. The observed lead therefore does not establish a general advantage. The [replication guide](REPRODUCTION.md) gives the calculation and identifies the 30 reserved questions discussed in Section 5.18.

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
