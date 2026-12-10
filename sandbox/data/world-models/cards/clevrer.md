# CLEVRER: collision events for video representation and reasoning (wmbench data card)

## What it is and where it comes from

CLEVRER (Yi et al., arXiv 1910.01442; corpus key arxiv-1910.01442) is a video question-answering benchmark on rendered scenes of colliding objects, built to separate perception from causal reasoning. Site: http://clevrer.csail.mit.edu/; data: http://data.csail.mit.edu/clevrer/; evaluation server: EvalAI challenge 667.

## Size and question types

20,000 videos (10,000 train, 5,000 validation, 5,000 test), each 5 s and 128 frames. Over 300,000 questions: descriptive 219,918, explanatory 33,811, predictive 14,298, counterfactual 37,253. Descriptive questions ask what happened; explanatory ask what caused an event; predictive ask what happens next; counterfactual ask what would happen if an object were removed.

## Metric

Descriptive: answer accuracy. Explanatory, predictive and counterfactual are multiple choice, scored per option and per question (a question counts only when every option is right). The paper does not state a human baseline.

## License

The dataset README states CC0 (CC0-1.0). The code repository's license is not stated. In wmbench: wb.benchmark("clevrer").
