# Revision guide

`sections/` holds the team's text from the Google Docs PDF. Only three things have been changed
in it so far: your name, "verifier" to "supervisor" for our own model, and the added citations
listed under point 6.

- **Red tags** are changes your supervisor asked for. We do these.
- **Blue tags** are factual errors she did **not** mention. Nothing has been changed. Show her
  Part 2 and let her decide.

Send me your paragraph with its tag (for example "I1: ...") and I will put it in, check the facts
and the LaTeX, and remove the tag.

---

# Part 1: what she asked for (red)

| Her point | Tag | What to do | Status |
|---|---|---|---|
| 1. Abstract has too many numbers | A1, A2 | Problem, method, setting, one or two results, conclusion. Move the "data center" sentence out. | **you write** |
| 1. Define the research gap | I3 | Say what earlier work leaves open. | **you write** |
| 2. Seven sections into 3 or 4 | L1 | Join A+F+G (small models), B+E (sampling and self-correction), C (cascades), D (verification). I can do this by moving paragraphs without rewording them. | waiting for your OK |
| 3. Compact Figs. 1 and 2 | M1 | New versions are in the draft. | **you edit in Canva** |
| 3. Pseudocode | M6 | Algorithm 1 is ready in `../main.tex`. | waiting for your OK |
| 3. How confidence is obtained | M3 | Facts below. | **you write** |
| 4. Fig. 1: device or external | M1 | Two coloured zones. | done in the template |
| 4. Fig. 2: simplify | M6 | Simplified, with the pseudocode nearby. | done in the template |
| 4. Fig. 3: correct and incorrect counts | M7 | Counts are in. The caption should say what the ticks and crosses mean. | **caption: you write** |
| 4. Fig. 4: remove or simplify | M8 | Removed. | done |
| 4. Fig. 5: grouped bar chart | R4 | Chart is in. The caption should define recall and false-rejection rate, and say that the 2B bars come from 30 questions. | **caption: you write** |
| 4. Table VII: accuracy against cost | R8 | Plot is in. Facts for the caption below. | **caption: you write** |
| 4. Table IX: latency, hardware, sample size | R10, R12 | Chart is in. Facts below. See R11 first. | **caption: you write** |
| 6. Cite sources for claims | I1 | The "data center" claim needs 3 to 4 citations. | **you write** |
| 6. Cite sources for claims | | Added: Qwen2.5 (scope), GSM8K, Gemma 4, QLoRA, LoRA, llama.cpp (method), self-consistency, McNemar, Qwen3.5, GLM-4.7 (results). | done |

### Facts to use

**M3, confidence**
- It uses the first (greedy) answer, which is already written.
- The question and that answer go through the solver once more. No new text is generated.
- Confidence is the **mean log-probability of the tokens from the `####` marker to the end**.
- Near 0 means certain. More negative means less certain.
- The probabilities are the raw ones, without the repetition penalty.

**R8, cost plot.** Hollow markers are the cascade instead of the vote, filled markers are the cascade
on top of it. (a) GLM, disagreement gate; (b) GLM, combined gate; (c) GLM, 37.3% budget; (d) Qwen,
combined gate.

**R10 and R12, latency.** RTX 4080 SUPER, 16 GB. The solver and Qwen were timed on 40 questions, GLM on
729 requests. The chart is calculated from these means and was not measured end to end.

---

# Part 2: errors to show your supervisor (blue)

She did not ask for these, but a reviewer could find them. None has been changed.

### Changes a result

| Tag | The paper says | The data says |
|---|---|---|
| A3, R2, X1, C1 | 72.93% is a hard limit that no supervisor can pass, and we reach 93.9% of it | 77 correct answers in the best run are on questions where none of the three samples was right, so it is not a limit |
| L10 | Our model needs 2.39 GB and is the smallest | About 6.2 GB by my estimate. The embedding tables are not stored in 4 bits |
| R11, C2 | 49.47 s mean, 59.05 s escalated, 3.3 times, 91.7 / 7.7 / 0.6% | 52.6 s, 69.3 s, 3.5 times, 86.3 / 12.6 / 1.0%. The second retries were left out. **The new latency chart already uses the corrected numbers, so it disagrees with Table IX until this is settled** |
| R1 | Blind retry fixed 141 and broke 229 | 138 and 217 for the run that scored 49.89% |
| M9 | The vote corrects 81 answers | It changes 81: 54 fixed, 12 broken, 15 still wrong. Net 42 |
| R9 | 190 against 24 is the best balance of any option | It is the largest net gain. The unstacked Qwen run (136 against 12) has the better ratio |

### Says the opposite of what was meant

| Tag | Problem |
|---|---|
| I4 | "The qualifier rarely matters". The word "rarely" is exactly what matters |
| M4 | Confidence can never reorder *disagreement*, and there is no *weight* to tune |
| E2 | The repeat was on **training** questions, not test. The prompt was calibrated, not the model. The old prompt scored **-3.2** |

### Wrong about other papers

| Tag | Problem |
|---|---|
| L5 | The closest work is missing: Yue et al., ICLR 2024 (`yue2024mot`). They also sample a weak model several times, keep the majority answer when it agrees, and otherwise call a stronger model |
| L4 | FrugalGPT reports up to 98%, not 90% |
| L3 | "We do not observe that trend" answers Loo, not Snell. Loo was [22] and was never cited |
| L6 | "Not all votes count" turns solutions into programs and filters them. It does not weight votes by confidence |
| L8 | I could not find the "90 to 95%" claim in the source |
| L9 | "1,600 times the size of our models" should be "of our training data" |

### Small slips in numbers or words

| Tag | Problem |
|---|---|
| I6 | "All of the tested domains", but only one dataset was tested |
| L7 | "55/88%" should be 55.88%, and "form their own reasoning" should be "correct" |
| R3 | "No extra cost" should be "1 forward pass" |
| R5 | 51 *fewer* correct answers broken. The file sizes mix units: 6.0 GB and 17.5 GB |
| X4 | The limit was 200 *tokens*, not words |

### Already corrected
`references.bib`: several old entries had wrong authors or arXiv numbers, including [5], [10], [13] and
[20].

---

# Suggested segments, part 1: abstract and introduction

These are starting points for your own paragraphs.

### For A1, A2, A3: abstract

```latex
\begin{abstract}
Small language models can run on a personal device, but they make many mistakes on multi-step
math problems. Sending every question to a larger model fixes many of these mistakes, but it
costs money and moves private data off the device. We ask whether a small model can do most of the
work locally and ask for outside help only rarely. We fine-tune a 4-bit Gemma-4-E2B model on GSM8K
and let it answer each question three times. A majority vote settles most questions. For the rest,
an on-device gate chooses which ones to send to a larger supervisor model. The supervisor never gives the
answer. It marks the reasoning and returns a short hint, and the small model tries again. On the
full test set, the cascade raises the accuracy of the fine-tuned model from 55.88\% to 68.46\%, and
70\% of the questions never leave the device. We also find that this cascade should be added on top of majority voting and not replace
it, and that a 9B supervisor works better than a 30B one.
\end{abstract}
```

### For I1: opening paragraph

```latex
Language models that do well on math reasoning are usually very large. Chain-of-thought prompting
only helped at around 100B parameters~\cite{wei2022cot}, and recent strong models have 405B
parameters~\cite{llama3} or 671B~\cite{deepseekv3}. Personal devices are much smaller. A 7B model
at half precision already needs more than 14\,GB of memory, which most edge devices do not
have~\cite{alizadeh2024flash}. Large models are therefore used through data centers, and three
costs repeat with every query: the user pays a fee~\cite{chen2024frugalgpt}, private data leaves
the device, and the answer depends on an internet connection~\cite{qu2025mobile}.
```

### For I3: research gap

```latex
\subsection{Research Gap}
Earlier cascades reduce cost by sending only hard questions to a larger
model~\cite{chen2024frugalgpt,yue2024mot,gupta2024cascades}. Three points remain unclear. First, in
these systems the larger model writes the final answer. We know less about a larger model that may
only check the work and give a hint. Second, a gate that samples the small model several times has
already paid for a majority vote. The cascade should be compared with this free vote, and we did not
find a study that does so for a verify-and-retry cascade. Third, earlier work shows that small
models need a strong verifier~\cite{zhang2024strongverifiers}, but it does not measure what happens
when the verifier rejects correct answers.
```

Before using the third point, check in Zhang et al. that they do not report this rate.

### For I4

```latex
The word ``rarely'' is important here. A cascade that forwards every question is not really a
cascade.
```
