# LoCoMo: very long-term conversational memory (wmbench data card)

## What it is and where it comes from

LoCoMo (Maharana et al., arXiv 2402.17753; corpus key arxiv-2402.17753) evaluates memory over very long multi-session conversations with three tasks: question answering, event summarization, and multimodal dialogue generation. Repository: https://github.com/snap-research/locomo.

## Size

The paper's 50 conversations average about 300 turns and 9,209 tokens, 19.3 sessions per conversation and 15.8 turns per session, over up to 35 sessions. The released set (data/locomo10.json) has 10 conversations, sampled as the longest and highest quality; its own statistics are not stated. The paper's 7,512 questions: single-hop 2,705 (36%), multi-hop 1,104 (14.6%), temporal 1,547 (20.6%), open-domain knowledge 285 (3.9%), adversarial 1,871 (24.9%).

## License

CC-BY-NC-4.0 (LICENSE.txt): non-commercial use. In wmbench: wb.benchmark("locomo").
