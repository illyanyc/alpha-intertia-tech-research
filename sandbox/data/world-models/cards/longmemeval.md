# LongMemEval: long-term interactive memory of chat assistants (wmbench data card)

## What it is and where it comes from

LongMemEval (Wu et al., arXiv 2410.10813; corpus key arxiv-2410.10813) tests memory across many chat sessions: 500 questions over five abilities, namely information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and abstention (knowing when the answer was never given). Code: https://github.com/xiaowu0162/LongMemEval; data: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned.

## Settings

LongMemEval_S: about 115,000 tokens of history per question (roughly 40 sessions). LongMemEval_M: 500 sessions, about 1.5 million tokens. An oracle setting gives only the evidence sessions.

## Metric and headline finding

QA accuracy. The abstract reports a 30% accuracy drop for commercial chat assistants and long-context LLMs on sustained interactions; the paper body reports 30 to 60% drops for long-context LLMs. It is the closest published test of episodic memory with knowledge updates (agenda WM-2).

## License

MIT (repository and data card). In wmbench: wb.benchmark("longmemeval").
