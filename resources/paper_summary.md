# Paper explanation: Fast Inference from Transformers via Speculative Decoding

**Authors:** Yaniv Leviathan, Matan Kalman, and Yossi Matias.  
**Publication:** ICML 2023, PMLR 202.  
**Version studied:** arXiv:2211.17192v2, 18 May 2023.  
**Primary source:** [local paper](2211.17192v2.pdf). References below use the paper's section, table, and appendix numbers.

## 1. The problem and the central idea

An autoregressive language model generates one token at a time. To generate the next token, it needs the tokens already produced. Generating a sequence of K tokens therefore normally requires K sequential decoding steps of the large model.

These steps can be slow even when the accelerator has unused arithmetic capacity: loading model weights and accessing memory can dominate latency. The paper exploits that spare capacity to evaluate several possible next positions together.

The method uses two models:

- **Target model M_p:** the large model whose output distribution we want to preserve.
- **Approximation or draft model M_q:** a cheaper model that proposes a short continuation.

The draft model first generates gamma candidate tokens autoregressively. The target then evaluates the candidate prefix at all required positions in parallel. A probabilistic verification rule accepts a consecutive prefix of the proposals. At the first rejection, a correction token is sampled from a specially constructed distribution. If every proposal is accepted, an extra token is sampled from the target.

One iteration thus produces between 1 and gamma + 1 tokens using one parallel target verification stage. The main contribution is making this work for **stochastic sampling while preserving the target distribution exactly**, as well as for greedy decoding. No retraining or architecture change is required. [Sections 1–2]

## 2. What “the same outputs” means

In stochastic decoding, the guarantee is equality of the probability distribution over generated sequences. It does not imply that two runs using the same random seed produce the same text: the algorithms consume random numbers differently.

For greedy decoding, identical token sequences should be obtained with consistent tie handling and model evaluation. In an implementation, numerical precision and differences between batched and sequential evaluation can affect this comparison.

The guarantee applies to the distributions **after** the chosen sampling transformations. Temperature scaling, top-k, nucleus filtering, and argmax can all be expressed as transformations followed by normalization. For greedy decoding, the resulting distribution puts all probability on the selected maximum. Temperature zero should be handled as this special case, rather than by division by zero. [Section 2.2]

## 3. Notation

| Symbol | Meaning |
| --- | --- |
| x_<t | The prefix before position t |
| p(x) | Target next-token probability, conditional on the current prefix |
| q(x) | Draft next-token probability at that same prefix |
| gamma | Number of draft tokens proposed per iteration |
| beta | Acceptance probability at a particular prefix |
| alpha | Expected acceptance probability over prefixes |
| c | Time for one draft decoding step divided by time for one target decoding step |
| N | Number of new tokens produced in one speculative iteration, including the correction or extra token |

The paper writes gamma, beta, and alpha using Greek letters. The corresponding mathematical symbols are $\gamma$, $\beta$, and $\alpha$.

## 4. Speculative sampling: the essential rule

Suppose we want one sample from p, but first draw a candidate x from q. Accept it with probability

$$
a(x)=\min\left(1,\frac{p(x)}{q(x)}\right).
$$

If q assigns less probability than p to x, always accept it. If q overrepresents x, accept only the fraction p(x)/q(x).

After a rejection, sample a replacement from

$$
p'(x)=\frac{\max(0,p(x)-q(x))}
{\sum_y\max(0,p(y)-q(y))}.
$$

This residual distribution puts probability on tokens that the draft underrepresents. Sampling a replacement directly from p would generally introduce bias. The correction is essential. [Section 2.3]

### Why this preserves p

The probability mass contributed by accepting a candidate x is

$$
q(x)a(x)=\min(p(x),q(x)).
$$

The overall acceptance probability is therefore

$$
\beta=\sum_x\min(p(x),q(x)).
$$

The residual's normalizing constant is 1 - beta. The mass contributed by rejection followed by correction is

$$
(1-\beta)p'(x)=p(x)-\min(p(x),q(x)).
$$

Adding both routes gives exactly p(x). Applying this conditional argument at each generated position preserves the joint autoregressive sequence distribution. [Appendix A.1]

If p = q, every proposal is accepted and the residual has zero total mass; it never needs to be sampled. The ratio is only evaluated for a token actually drawn from q, so its q probability is positive in exact arithmetic.

### A numerical example

For a vocabulary {A, B, C}, let

$$
p=(0.5,0.3,0.2),\qquad q=(0.6,0.1,0.3).
$$

The acceptance probabilities for A, B, and C are 5/6, 1, and 2/3. Accepted mass is (0.5, 0.1, 0.2), totaling 0.8. The residual is concentrated on B, since max(0, p - q) = (0, 0.2, 0). The remaining 0.2 probability mass therefore goes to B, giving the desired (0.5, 0.3, 0.2).

## 5. From one sample to a decoding block

Algorithm 1 combines the sampling rule with speculative execution:

1. Starting from the committed prefix, draw gamma tokens x_1, ..., x_gamma sequentially with M_q. Store each full next-token distribution q_i.
2. Evaluate M_p at the original prefix and at each proposed extension. This gives p_1, ..., p_(gamma+1), with p_i conditioned on the prefix followed by x_1, ..., x_(i-1).
3. Verify proposals in order using independent uniform random draws and the acceptance rule. Stop at the first rejection. Let n be the number of consecutively accepted proposals.
4. If n < gamma, draw a correction from norm(max(0, p_(n+1) - q_(n+1))). Discard the rejected token and all later proposals.
5. If n = gamma, draw an extra token from p_(gamma+1).
6. Append the n accepted proposals and the correction or extra token. Repeat until the stopping condition.

For example, with gamma = 4, suppose x_1 and x_2 are accepted but x_3 is rejected. Commit x_1, x_2, and one correction sampled at position 3. Discard x_3 and x_4; any target predictions that depend on them are no longer usable.

For a causal Transformer, a forward pass over the proposed block can obtain the target distributions at all positions using causal masking. This does not allow the draft to generate its own tokens in parallel: its proposals remain autoregressive in Algorithm 1. Parallel verification also does not mean that gamma + 1 model copies must be loaded. [Sections 2.1–2.3]

### Implementation details that matter

- Use a shared token space and consistent token IDs for the two models in a straightforward implementation.
- Align logits carefully: p_i predicts x_i from the prefix ending immediately before x_i. Include the extra next-token distribution for the all-accepted case.
- Retain full p and q distributions at a rejected position to construct the residual; the two probabilities of the sampled token alone are insufficient.
- Maintain or roll back KV caches so that rejected suffixes never become part of the committed context. The draft must also consume the correction or extra token before proposing the next block.
- Handle EOS and the maximum output length without committing tokens after the stopping point. A final block can be shortened to respect the remaining budget.
- Apply sampling transformations before the acceptance calculation, and use normalized probabilities rather than raw logits.
- Check numerical stability of the residual. A zero residual on a genuine rejection signals a numerical or implementation issue requiring investigation.

## 6. What determines the speedup?

### Acceptance measures overlap, not just token agreement

The acceptance probability at a prefix satisfies

$$
\beta=\sum_x\min(p(x),q(x))
=1-\frac12\sum_x|p(x)-q(x)|.
$$

The paper calls the last divergence D_LK; it equals total variation distance. Thus, acceptance is high when the two distributions overlap strongly. In greedy decoding this reduces to agreement of the selected tokens, but stochastic acceptance involves the full distributions. [Section 3.2]

### Expected output per iteration

Under the paper's simplifying assumption that prefix acceptance probabilities are independent and identically distributed, with mean alpha,

$$
\mathbb{E}[N]
=\sum_{k=0}^{\gamma}\alpha^k
=\frac{1-\alpha^{\gamma+1}}{1-\alpha}.
$$

The sum follows because producing at least k + 1 tokens requires acceptance of the first k proposals. For alpha = 1 the limit is gamma + 1; for alpha = 0 every iteration produces only its correction token. Real acceptance probabilities vary with the prefix and need not satisfy the independence assumption. [Section 3.1]

### Predicted wall-clock acceleration

Assume one target verification block takes the same time T as one ordinary target step. Drafting costs gamma c T, giving the predicted speedup

$$
S(\alpha,c,\gamma)
=\frac{1-\alpha^{\gamma+1}}
{(1-\alpha)(1+\gamma c)}.
$$

This additionally assumes enough parallel compute and sufficiently long generations. It is an idealized latency model, not a hardware-independent guarantee. [Section 3.3]

For illustration, alpha = 0.7, c = 0.02, and gamma = 3 give E[N] = 2.533 and a predicted speedup of about 2.39. These are calculations from the formula, not new experimental results.

A larger draft model can improve alpha while also increasing c. Increasing gamma provides more opportunities to accept tokens, but adds draft work and can waste target computation after an early rejection. The best gamma therefore depends on the model pair, task, implementation, and hardware. Under the idealized model, alpha > c is sufficient for some positive gamma to improve latency. [Sections 3.3–3.6]

### Less latency can require more computation

Speculative decoding reduces sequential target stages but can increase total arithmetic operations: proposed suffixes may be computed and then discarded. Its advantage is particularly plausible when memory bandwidth limits decoding and the hardware can perform the extra arithmetic concurrently. Fewer target stages do not automatically imply lower wall-clock time, lower energy use, or better throughput at large batch sizes. [Section 3.4; Section 6]

## 7. What the paper actually demonstrates

The direct wall-clock experiments use T5 version 1.1, with T5-XXL (11B parameters) as target and T5-small (77M), T5-base (250M), or T5-large (800M) as draft. They cover WMT English-to-German translation and CNN/DailyMail summarization, with batch size 1 on a single TPU-v4. [Section 4.1]

Selected **published measurements**, using T5-small as draft:

| Task | Sampling | gamma | alpha | Measured speedup over T5X |
| --- | --- | --- | --- | --- |
| English-to-German | Greedy, T = 0 | 7 | 0.75 | 3.4x |
| English-to-German | Stochastic, T = 1 | 7 | 0.62 | 2.6x |
| Summarization | Greedy, T = 0 | 5 | 0.65 | 3.1x |
| Summarization | Stochastic, T = 1 | 5 | 0.53 | 2.3x |

Source: Table 2. The smaller draft gives the highest measured speedup among the tested draft sizes even though larger drafts have higher acceptance. This illustrates the trade-off between alpha and c.

The paper also estimates acceptance on 10,000 target-generated tokens for other settings, including a 97M GPT-like model and a 137B LaMDA model. Those acceptance estimates are **not measured wall-clock speedups** for those systems. Unigram and bigram drafts also have nonzero overlap, suggesting that extremely cheap proposals can sometimes be useful. [Section 4.2; Table 3]

Appendix A.3 compares idealized speed predictions against measured T5 runtimes. Differences are attributed to implementation effects and the approximate independence assumption. Claims about negligible-cost drafts should likewise be distinguished from direct runtime measurements.

## 8. Critical analysis for the project

**Strengths.** The correctness argument is short and general. The method separates proposal quality from correctness: even a poor draft preserves p when verification and correction are implemented properly. It reuses existing models and connects the speedup to interpretable quantities: distribution overlap, draft cost, and proposal length.

**Limits of the evidence.** Direct runtime experiments are restricted to T5, one accelerator configuration, and batch size 1. The paper does not establish the same gains for every architecture, CPU execution, GPU configuration, prompt length, or serving workload. The independence and constant verification-cost assumptions simplify analysis but may fail in practice. Additional model memory and cache management also matter.

**Useful questions for our own study.** Does the gamma maximizing measured speed match the theoretical prediction? Does acceptance vary substantially across prompts? Do accepted tokens per verification increase even when wall-clock performance gets worse? Can an optimized autoregressive baseline change the conclusion?

These are proposed analysis questions, not claims that our project has already answered them. The course expects a small, reasoned experiment rather than a reproduction of every table.

## 9. Recommended project scope

Implement **Algorithm 1**, including stochastic acceptance and residual correction, and compare it against ordinary autoregressive sampling from the same target. Choose one feasible model pair with the same tokenizer, according to available hardware. A small causal Transformer target and a cheaper compatible draft are sufficient; reproducing the paper's 11B setup is unnecessary.

Use proposal length gamma as the main experimental dimension, for example {1, 2, 4, 8}. Fix the model pair, prompt set, temperature, and output budget. Produce one plot of measured speedup versus gamma and one plot of committed tokens per target verification versus gamma, optionally overlaying the theoretical curves. Record acceptance and draft cost as supporting measurements. A temperature comparison is an optional second dimension only if the core implementation is complete.

Validate the sampling rule on finite distributions, then check greedy token equality and stochastic behavior separately. If available hardware cannot show acceleration, report that result and explain the costs. A theoretical curve alone cannot demonstrate actual inference speedup.

The detailed ownership, dependencies, and experiment protocol are in [the team plan](team_plan.md).

## 10. Reading guide and boundaries

| Purpose | Paper reference |
| --- | --- |
| Motivation and contributions | Section 1 |
| Sampling transformations and core algorithm | Sections 2.2–2.3; Algorithm 1 |
| Exactness proof | Appendix A.1 |
| Acceptance, expected output, and speed formulas | Sections 3.1–3.3 |
| Arithmetic cost and draft selection | Sections 3.4–3.6 |
| Measured runtime results | Section 4.1; Table 2 |
| Additional acceptance measurements | Section 4.2; Table 3 |
| Prediction versus actual runtime | Appendix A.3; Table 4 |
| Limitations and possible extensions | Section 6 |

Beam search (Appendix A.4), adaptive gamma, hierarchical drafts, and custom draft training are extensions outside the proposed core scope. The lenience variant in Appendix A.5 relaxes the exact-distribution guarantee and should not be confused with the strict algorithm used in the main experiments.
