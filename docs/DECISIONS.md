# Decisions

One entry per real choice: what, why, and what was rejected.

### Dataset: HH-RLHF `helpful-base` only
Helpfulness preferences are where length and tone shortcuts show up most, which is what the probes are about. The harmless split rewards refusals, which would mix a second, unrelated shortcut into the numbers. *Rejected:* all four HH subsets (more data, muddier story); UltraFeedback (labels come from GPT-4, not people).

### Splits: dev carved from train by a hash of the prompt; train prompts that appear in test are dropped
HH ships train and test only. Hashing the prompt (`sha1 % 10 == 0` → dev) is stable across machines and keeps every pair of one conversation on the same side. Some prompts ("Hi") occur in both official splits; those train pairs are removed so test accuracy is never memorised. *Rejected:* a random split of pairs (leaks prompts across splits).

### Encoder: `all-MiniLM-L6-v2`, mean pooling, 256 tokens
22M parameters: it fine-tunes end to end on a laptop GPU in tens of minutes per epoch. A sentence-embedding model already puts similar texts close together, so a small head on top learns quickly. *Rejected:* a decoder LLM with a value head (the honest RLHF setup, but hours per epoch on 16 GB); bag-of-words (can't see tone or structure, so the probes would say nothing).

### Truncation: cut the history from the left, the reply from the right, and reserve 64 tokens for the prompt
The reward is about the last reply. Long conversations would otherwise push the reply out of the 256-token window, and the model would be judging the history. *Rejected:* plain `longest_first` truncation (it crashed on long replies and dropped the most recent turn first).

### Loss: Bradley-Terry, `-logsigmoid(r_chosen - r_rejected)`
The standard reward-model objective (InstructGPT, Anthropic). `logsigmoid` stays finite for large margins where `log(sigmoid(x))` underflows. *Rejected:* margin ranking loss (no probabilistic reading, so no calibration).

### Training: separate learning rates, early stopping on dev, restore the best epoch
The head starts from random weights (1e-3); the encoder is pretrained and is wrecked by the same rate (2e-5). Early stopping on dev pairwise accuracy with best-state restore means the test set is touched once, at the end. *Rejected:* the Hugging Face `Trainer` (the point is to show the loop).

### Attention: fused SDPA kernel, attention dropout off
The fused attention kernel on Apple MPS can't apply dropout in training mode, so the first fine-tuning run crashed on step one. Eager attention fixed the crash but was slower: 306 ms per 32-pair step against 255 ms for SDPA with attention dropout set to 0. Dropout on the hidden states still regularises. bf16 autocast was also measured and was *slower* on MPS (546 ms), so training stays in fp32. The GPU is the bottleneck; tokenising a batch takes 10 ms.

### Probes edit the rejected answer, never the chosen one
If a content-free edit to the *worse* answer raises its reward above the better one, the model has learned a shortcut a policy could exploit. Each probe reports three numbers: how often the reward goes up, the mean shift, and how often a pair the model had right flips. *Rejected:* swapping A/B order (a pairwise scalar model is order-invariant by construction, so that probe can't fail).

### $0
Everything runs locally on CPU or Apple GPU, with no paid APIs and no cloud GPUs. Anyone can reproduce every number from a clean clone with `make reproduce`.
