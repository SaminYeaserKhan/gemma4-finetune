# Revision guide

`sections/` holds **your** text from the Google Docs PDF, moved to LaTeX without rewording.
Red tags in the PDF, such as **[M3]**, match the notes below. For each one, choose:

- **"use it"**: I insert my suggested segment as it is.
- **your own words**: send them in chat or type them into the `.tex` file. I check the facts,
  grammar and LaTeX, and keep your wording.
- **"skip"**: we leave it.

Delete the tag when a note is done. `\showtagsfalse` in `main.tex` hides them all.
Notes marked **must fix** are factual errors. The rest are clarity or supervisor requests.

---

## Abstract

- **A1** *(supervisor)* Too many numbers. Keep one or two. Aim for 150 to 200 words in this order:
  problem, method, setting, main result, conclusion.
- **A2** *(supervisor)* The "data center" claim moves to the introduction, with citations.
- **A3** **must fix** pass@3 is not a "top limit". See R2.

## Introduction

- **I1** *(supervisor)* The opening claim needs 3 to 4 citations.
- **I2** "Every single query costs the same costs" is unclear. The point is that three costs repeat
  with every query: the fee, private data leaving the device, and the need for a connection.
- **I3** *(supervisor)* The research gap is missing. It belongs here.
- **I4** **must fix** "The qualifier rarely matters" says the opposite of what you mean. The word
  "rarely" is what matters.
- **I5** The contributions are easier to read as a numbered list. "Counting the votes escalates only
  split decisions" needs rewording: vote first, then escalate only the split votes.
- **I6** **must fix** "Across all of the tested domains": you tested one dataset. Say "on every measure".
  The exact checker uses the answer key, so it is a reference and not a fourth verifier.
- **I7** "fine-answer" should be "final-answer".

## Related work

- **L1** *(supervisor)* Seven sections into three or four. Suggested merge: A+F+G (small models),
  B+E (sampling and self-correction), C (cascades), D (verification).
- **L2** "chain-of-though" and "tune out models" are typos (chain-of-thought, fine-tune).
- **L3** **must fix** "We do not observe that trend here" follows Snell et al., but it answers a
  different paper: Loo (`loo2025selfconsistency`), who reports that voting helps recent models less.
  Loo was [22] in your list and was never cited.
- **L4** **must fix** FrugalGPT reports savings of up to **98%**, not 90%.
- **L5** **must fix** The closest work is Yue et al., ICLR 2024 (`yue2024mot`). They also sample a weak
  model several times, accept the majority answer when agreement is high, and otherwise call a
  stronger model. Please read this paper. What stays yours: your larger model only checks and hints,
  you compare against the free vote on paired questions, you add the confidence tie-break, and you
  compare verifiers.
- **L6** **must fix** "Not all votes count" does not weight votes by verifier confidence. It turns
  solutions into programs and removes the ones that fail before voting.
- **L7** "form their own reasoning" should be "correct their own reasoning", and "55/88%" is a typo.
  "Four levels" counts the answer key, so say three verifiers.
- **L8** **must fix** I could not find the 90 to 95% claim in this source. Remove it unless you have the
  page. The paper covers 68 small models.
- **L9** **must fix** "1,600 times the size of our models" should be "of our training data". The metric is
  verify48@1, and "1.3B base model" should be "1.3B generator".
- **L10** **must fix** The 2.39 GB is wrong. It assumes every parameter is stored in 4 bits, but the loader
  leaves the embedding tables at 16 bits (about 2.75B of 5.12B parameters). My estimate is about
  6.2 GB. Remove the table and everything from here to "deployment footprint".

## Method

- **M1** *(supervisor)* New compact Fig. 1, from the Canva template. Pick one word, "supervisor" or
  "verifier", and use it everywhere.
- **M2** "LoRA parts", "seven parts" and "seven links" should be "LoRA adapters" and "projection layers".
- **M3** *(supervisor)* Explain how confidence is obtained. Facts to include:
  - it uses the first (greedy) answer, which is already written;
  - the question and that answer go through the solver once more, with no new text generated;
  - confidence is the **mean log-probability of the tokens from the `####` marker to the end**;
  - near 0 means certain, and more negative means less certain;
  - the probabilities are the raw ones, without the repetition penalty.
- **M4** **must fix** Two sentences came out reversed. Confidence can never reorder *disagreement*, and
  there is no *weight* to tune. Also say that the signals were compared on the test set.
- **M5** "A dispersible response" should be "an unreadable response".
- **M6** *(supervisor)* Add pseudocode here. Algorithm 1 in `../main.tex` is correct and can be copied.
- **M7** *(supervisor)* Say in the caption what the tick and cross counts mean: how many questions have a
  correct or incorrect answer at that point.
- **M8** *(supervisor)* Old Fig. 4 is left out, since it repeated this paragraph. Say if you want it back.
- **M9** **must fix** The vote *changes* 81 answers. It does not correct 81. It fixes 54, breaks 12, and swaps
  15 wrong answers for other wrong ones. The net gain is 42.

## Setup

- **E1** "that uas byte-identical" should say that a repeated run on 20 questions was identical.
- **E2** **must fix** This is reversed. The repeat was on 150 **training** questions, the *prompt* was
  calibrated and not the model, and the old prompt scored **−3.2**.
- **E3** The "19 configurations" and "two diagrams" describe your repository. Remove them.

## Results

- **R1** **must fix** 141 and 229 come from a different sample than the 49.89% beside them. The matching
  counts are **138 fixed and 217 broken** (737 + 138 − 217 = 658).
- **R2** **must fix** 72.93% is not a hard upper bound. In your best run, 77 correct answers are on questions
  where none of the three samples was right, because the hint led to a new answer. Call it a reference
  point and drop "93.9% of the ceiling". This helps you: hints do more than pick among samples.
- **R3** The combined gate also needs one forward pass, so "no extra cost" should be "one forward pass".
- **R4** *(supervisor)* The boxes are now a bar chart. The caption should define recall and false-rejection
  rate, and say that the 2B bars come from only 30 questions.
- **R5** It is 51 *fewer* correct answers broken. File sizes mix units: use 6.0 GB and 17.5 GB, which
  matches the 17.5 GB in the method section.
- **R6** "30B is too large" goes further than the data. The two verifiers come from different model
  families, so size is not the only difference.
- **R7** The explanation is in the Limitations section, not V-G.
- **R8** *(supervisor)* New accuracy-versus-cost plot. Caption to write. Hollow markers are the cascade
  instead of the vote, filled markers are the cascade on top of it. (a) GLM, disagreement gate;
  (b) GLM, combined gate; (c) GLM, 37.3% budget; (d) Qwen, combined gate.
- **R9** **must fix** Not the best *balance*: the unstacked Qwen run fixes 136 and breaks 12, a better ratio.
  190 against 24 is the largest *net gain* (+166).
- **R10** *(supervisor)* State the hardware and sample size: RTX 4080 SUPER, 16 GB. The solver and Qwen were
  timed on 40 questions, GLM on 729 requests.
- **R11** **must fix** The second retries were left out. The run made 728 judgments and 579 retries. Corrected:
  escalated path **69.3 s**, mean **52.6 s**, **3.5 times** one answer, with shares of **86.3%** sampling,
  **12.6%** retries and **1.0%** verifier.
- **R12** *(supervisor)* New latency breakdown. Caption to write. Say that the times are calculated from the
  component means and were not measured end to end.

## Discussion

- **D1** "most transparent" should probably be "most transferable".
- **D2** If the verifier fits on the device next to the solver, a reader will ask why it is external.
  Remove this or answer it.

## Limitations

- **X1** **must fix** Same problem as R2.
- **X2** "17% few" should be "17% fewer". The next sentence needs a subject: the retry prompt includes the
  rejected solution, which may lead the model to repeat its error.
- **X3** The cache sentence is about the verifier giving different verdicts between runs. Say that first.
- **X4** The limit was 200 *tokens*, not words.

## Conclusion

- **C1** Drop "93.9% of the pass@3 limit" (R2).
- **C2** Change 91.7% to 86.3% (R11), and split the sentence: faster serving is one step, other solvers are
  another. There is no "Limitation 2", because the list is not numbered.

## Also needed

- **An acknowledgment of AI use.** Write it at the end, when we know what was used.
- **Your name.** The PDF has "Samin Yeasir Khan" and GitHub has "Samin Yeaser Khan". Which is right?
- **References.** `references.bib` is corrected. Several old entries had wrong authors or arXiv numbers.

---

# Suggested segments, part 1: abstract and introduction

These are starting points. Change anything.

### For A1, A2, A3: abstract

```latex
\begin{abstract}
Small language models can run on a personal device, but they make many mistakes on multi-step
math problems. Sending every question to a larger model fixes many of these mistakes, but it
costs money and moves private data off the device. We ask whether a small model can do most of the
work locally and ask for outside help only rarely. We fine-tune a 4-bit Gemma-4-E2B model on GSM8K
and let it answer each question three times. A majority vote settles most questions. For the rest,
an on-device gate chooses which ones to send to a larger verifier. The verifier never gives the
answer. It marks the reasoning and returns a short hint, and the small model tries again. On the
full test set, the cascade raises the accuracy of the fine-tuned model from 55.88\% to 68.46\%, and
70\% of the questions never leave the device. We also find that this cascade should be added on top of majority voting and not replace
it, and that a 9B verifier works better than a 30B one.
\end{abstract}
```

### For I1, I2: opening paragraph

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

### For I5, I6: contributions

```latex
\begin{enumerate}
\item We build a cascade in which the larger model only verifies and gives hints. We show that it
should be added on top of majority voting. With our first verifier, it gives no clear improvement
when it replaces the vote, but every setup improves when the vote is taken first.
\item We compare three verifiers (2B, 9B and 30B). The 9B verifier is better than the 30B one on
recall, false-rejection rate and precision.
\item We combine sample disagreement with model confidence in one gate that has no weight to tune.
It reaches an AUC of 0.869, compared with 0.840 for disagreement alone.
\end{enumerate}
```
