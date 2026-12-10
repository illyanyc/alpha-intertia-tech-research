# bAbI: 20 prerequisite toy tasks for reasoning (wmbench data card)

## What it is and where it comes from

bAbI (Weston et al., arXiv 1502.05698; corpus key arxiv-1502.05698) is a set of 20 synthetic question-answering tasks, each isolating one reasoning skill: single, two and three supporting facts (fact chaining), argument relations, yes/no questions, counting, lists and sets, simple negation, indefinite knowledge, coreference, conjunction, time reasoning, basic deduction and induction, positional and size reasoning, path finding (task 19), and agent motivations (task 20). Dataset: https://huggingface.co/datasets/facebook/babi_qa.

## Size and pass criterion

1,000 training and 1,000 test questions per task, plus a 10,000-example training version per task (the en-10k configs). A task is passed at 95% test accuracy or more; the paper calls the threshold arbitrary. BABILong (card wmbench-babilong) reuses these tasks inside long distractor text.

## License

Data: CC-BY-3.0. Generator code (github.com/facebookarchive/bAbI-tasks): Facebook's BSD-style license with a PATENTS file. In wmbench: wb.benchmark("babi").
