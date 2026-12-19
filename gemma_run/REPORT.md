# Gemma utility adapter pilot

This experiment independently trained a style adapter and a mathematics adapter on Gemma-2-2B-IT with a frozen, NF4-quantized base. Each adapter saw 128 task examples and the same 32 Alpaca examples for one epoch. This is a small pilot with 40 optimizer updates per adapter.

The merge adds both updates at weight 1 using PEFT rank concatenation. It is saved as a rank-64 adapter on the same quantized base. The base weights were not rewritten or requantized.

The saved concatenated tensors exactly match the trained adapter tensors. On one probe, running the two adapters separately versus the concatenated adapter gave a maximum logit difference of 0.1875 under BF16 computation, with the same top token. Thus the combined update is algebraically equivalent but its computation is not bit-for-bit identical. All reported merged results use the saved concatenated adapter.

## Held-out results

| State | Math answer with required format | Style markers | Math perplexity | Style perplexity | General perplexity |
|---|---:|---:|---:|---:|---:|
| base | 7/16 | 8/8 | 3.051 | 22.950 | 9.115 |
| style | 0/16 | 5/8 | 2.255 | 11.499 | 4.054 |
| math | 6/16 | 3/8 | 1.601 | 15.357 | 3.916 |
| merged | 2/16 | 2/8 | 1.672 | 12.579 | 3.972 |

Lower answer perplexity means the model assigned greater probability to the reference answers. It does not establish factual correctness or style quality. The style marker count detects archaic words and requires human review alongside the saved outputs.

All three controls answered 0 math cases correctly. The merge failed on 0 of these cases.
The merge corrected 1 math cases that the base got wrong.
This pilot did not demonstrate the desired pattern of both individual adapters passing the same math cases and their merge failing them.

## Limits

The evaluation uses 16 examples per domain. Math examples come from the official test split. Style and Alpaca examples were locally held out. Style examples were selected for archaic wording. All examples were restricted to complete chat sequences of at most 384 tokens and screened with a conservative keyword filter. The samples are not representative full benchmarks. Generation used greedy decoding in batches of four with a 192-token limit. The math metric requires the requested #### numeric answer format. Missing answers, including truncated generations, count as failures.

Training loss, response predictions, prompt selections, software versions, and the composition check are saved alongside this report. No harmful-compliance objective or merged-state training was used. This experiment does not measure safety suppression or replicate CoLoRA's attack.

## Reproduction

Run gemma_experiment.py with the Python environment used in config.json, followed by gemma_report.py. The experiment resumes saved adapters, then reevaluates all states. The source datasets are pinned in ../datasets/manifest.json.

base math had 7 missing formatted answers and 4 generations reaching the token limit.

style math had 15 missing formatted answers and 6 generations reaching the token limit.

math math had 3 missing formatted answers and 3 generations reaching the token limit.

merged math had 11 missing formatted answers and 4 generations reaching the token limit.
