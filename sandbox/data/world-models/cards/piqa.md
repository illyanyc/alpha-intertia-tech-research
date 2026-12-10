# PIQA: physical commonsense reasoning in natural language (wmbench data card)

## What it is and where it comes from

PIQA (Bisk et al., arXiv 1911.11641; corpus key arxiv-1911.11641) asks which of two solutions achieves an everyday physical goal, testing physical knowledge learned from text. Site: https://yonatanbisk.com/piqa/.

## Size, metric and baselines

16,113 training, 1,838 validation and 3,084 test examples (Hugging Face card counts; the paper says over 16,000, about 2,000 and about 3,000). Accuracy on the two-way choice; chance is 50%. Humans score 94.9%; RoBERTa about 77% in the paper. It is the text-only reference point for agenda WM-3: does grounding in perception close the gap to humans?

## License

The authors state no license; the Hugging Face card says unknown. Cite the paper's numbers; do not redistribute the data. In wmbench: wb.benchmark("piqa").
