# BABILong: reasoning-in-a-haystack up to 10M tokens (wmbench data card)

## What it is and where it comes from

BABILong (Kuratov et al., arXiv 2406.10149; corpus key arxiv-2406.10149) hides bAbI facts (card wmbench-babi) inside long background text from PG19 and asks the bAbI questions, so it tests whether a model can find and combine facts across a long context. Code: https://github.com/booydar/babilong; data: https://huggingface.co/datasets/RMT-team/babilong.

## Size

Tasks qa1 to qa20 at 0k context; qa1 to qa10 from 1k to 1M tokens; qa1 to qa5 up to 10M. Context lengths: 0, 1, 2, 4, 8, 16, 32, 64, 128, 256 and 512 thousand, 1 million and 10 million tokens. Evaluation sets of 100 and 1,000 samples per task and length.

## Metric and headline findings

Accuracy per task and context length. The abstract reports that popular LLMs effectively use only 10 to 20% of their context, that retrieval-augmented generation reaches about 60% on single-fact questions, and that fine-tuned recurrent memory transformers process up to 50 million tokens. This is the main published benchmark for comparing long-context attention, retrieval, and recurrent memory (agenda WM-2).

## License

Code: Apache-2.0. The Hugging Face data card declares no license; the README says its inputs come from PG-19 (Apache 2.0) and bAbI. In wmbench: wb.benchmark("babilong").
