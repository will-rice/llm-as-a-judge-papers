---
identifier: arxiv:2612.43286v1
title: "Agreement Where It Counts: LLM Judge Validity at the Decision Boundary"
authors:
  - Vignesh Balaji
  - Melvin Smith Sam Bruce
published: "2026-12-27T06:38:06+00:00"
url: https://arxiv.org/abs/2612.43286v1
source: arxiv
doi: null
arxiv_id: 2612.43286v1
categories:
  - cs.AI
  - cs.CL
  - cs.CY
---

# Agreement Where It Counts: LLM Judge Validity at the Decision Boundary

Vignesh Balaji ^(†)^(†)thanks: Equal contribution. Both authors are
employed at Meta. This work was done independently, without Meta data,
compute, or resources, and does not represent the views of Meta.
Affiliation: Independent Researcher Email: [bv1494@gmail.com](mailto:)
   Melvin Smith Sam Bruce ^(†)^(†)thanks: Equal contribution. See first
footnote. Affiliation: Independent Researcher
Email: [melvinsmithsms@gmail.com](mailto:)

###### Abstract

LLM judges are often validated using aggregate agreement with human
ratings and then used to make preference or pass/fail decisions. We ask
whether aggregate agreement characterizes performance near the decision
boundary. Across six judges and two public datasets, MT-Bench and
HelpSteer2, agreement is consistently lower on close calls defined
before judge execution: by 47–51 percentage points on MT-Bench and 12–15
points on HelpSteer2. Much of the MT-Bench gap reflects tie handling.
Explicit judge ties have 83–93% precision but only 9–14% recall against
aggregated human tie labels. Among items with at least three human
votes, the agreement gap remains 12–18 points when both human and judge
ties are excluded. On HelpSteer2, judges assign lower scores than
humans, yet a gap of 11–17 points remains after held-out threshold
calibration. AUC is 0.58–0.62 for adjacent human scores 2 versus 3,
compared with 0.83–0.87 for clear cases. These findings show that
aggregate agreement should be accompanied by boundary-specific
diagnostics and error analysis when validating LLM judges for preference
or pass/fail decisions.

## 1 Introduction

Teams often validate an LLM judge against human labels before using it
to compare responses or make pass/fail decisions. An aggregate agreement
score averages across examples of varying difficulty. A judge can agree
with humans frequently on clear cases while agreeing much less often on
borderline cases, where preferences are ambiguous or ratings sit next to
a decision cutoff. If those decisions matter to an application,
aggregate agreement alone does not describe its reliability.

We make that gap concrete. Six current judges (gpt-oss-120b, Claude
Haiku 5.5, Claude Sonnet 5.5, gpt-6.2-sol, gpt-6-luna, DeepSeek
v4.1-flash) judge the same public items humans already labeled: 1,814
MT-Bench pairwise items and 1,038 HelpSteer2 validation items. We split
each task into close calls and easy items with rules written down and
committed before any judge ran. Three questions:

- •
  RQ1. How much worse is agreement near the decision boundary? Agreement
  drops 47–51 points on MT-Bench and 12–15 points on HelpSteer2 for
  every judge.
- •
  RQ2. How do judges handle ties? We distinguish explicit human ties
  from labels induced by disagreement, and explicit judge ties from
  inconsistent verdicts.
- •
  RQ3. Does grading strictness account for the boundary gap? We examine
  score shifts, asymmetric errors, held-out threshold calibration and
  discrimination independent of the chosen threshold.
- •
  The initial boundary comparisons were specified before judge
  execution. Tie decomposition, calibration and additional robustness
  analyses are exploratory.

This is an observation paper: we measure and describe, rather than
propose a new judge or correction method. Our contributions are
boundary-specific agreement estimates across six judges and two tasks, a
decomposition of pairwise tie behavior, and an analysis of grading
strictness and discrimination near a fixed cutoff.

## 2 Related work

LLM-as-a-judge validation. Zheng et al. (2023) reported GPT-4 agreement
with humans of approximately 66% including ties and 85% excluding ties
on MT-Bench. Our sanity check reproduces 66.2% and 85.6%. These
aggregate measures provide useful reference points but do not
characterize agreement within different difficulty bands.

What aggregate agreement hides. Tan et al. (2025, JudgeBench) evaluate
judges on difficult comparisons. Our analysis complements this approach
by partitioning existing human-labeled datasets according to proximity
to a preference or acceptance boundary rather than constructing a new
hard benchmark.

Panels and shared mistakes. Kohli (2026) examines correlated errors in
judge panels, highlighting limitations of aggregating multiple
evaluations.

Measurement and calibration. Lyu and Thompson (2026) examine the
consequences of scale mismatch in automated evaluation. Dorner, Nastl,
and Hardt (2025) study limits to scalable evaluation. Our work
characterizes agreement and error asymmetry near decision boundaries
without proposing a correction algorithm.

Concurrent work by Bruce and Balaji (2026), Peer Check: When a Second
Model Beats Self-Assessed Confidence in Binary LLM Classifiers, studies
a related judge reliability question.

Our focus is the relationship between boundary-specific agreement, tie
behavior and grading thresholds on the same public evaluation data.

## 3 Setup

Datasets (public only). MT-Bench human judgments: 3,355 votes pooled
into 1,814 items (each item run in both orders, A/B and B/A). HelpSteer2
validation: 1,038 items with 0-4 helpfulness scores; the gate is pass =
helpfulness $`\geq`$ 3.

Close-call rules (fixed before judge execution). MT-Bench close calls
have an aggregated human tie label or non-unanimous human votes (682
items, 38%); other items are the easy band, including single-vote
decisive items. Human labels use a strict majority, with no majority
mapped to tie. HelpSteer2 close calls have released helpfulness scores
of 2 or 3 (435 items). A second cutoff ($`\geq`$ 2) is evaluated in
Appendix A.

Judges. Six models, same prompt for every judge: gpt-oss-120b, Claude
Haiku 5.5, Claude Sonnet 5.5, gpt-6.2-sol, gpt-6-luna, DeepSeek
v4.1-flash. MT-Bench uses the published pairwise judge prompt;
HelpSteer2 uses a 0-4 helpfulness rubric prompt. Pairwise items run in
both orders; if the verdict flips between orders it counts as a tie.
Every response is cached to disk, so nothing is paid for twice. Total
spend: \$28.13 (OpenAI + Anthropic) and \$7.46 (OpenRouter), including a
repeat run (Appendix F).

Metrics. We report agreement with human reference labels, Cohen’s kappa,
and threshold-independent AUC for HelpSteer2. Agreement gaps use 95%
percentile intervals from 10,000 cluster-bootstrap resamples of whole
MT-Bench questions or HelpSteer2 prompts. Human agreement is a reference
point, not a performance ceiling.

Experimental constraints. Both datasets are public and may overlap model
training data. Anthropic and OpenAI judges use vendor-default sampling;
repeat-run stability is reported in Appendix F. Model versions and
prices reflect November 26, 2026. DeepSeek has 39 unanswered MT-Bench
order-level calls across 31 items; shared-item comparisons use the 1,783
complete items.

## 4 RQ1: the boundary gap

|                     | MT-Bench |       |       |                     | HelpSteer2 gate |       |       |                    |
| ------------------- | -------- | ----- | ----- | ------------------- | --------------- | ----- | ----- | ------------------ |
| Judge               | overall  | close | easy  | gap \[95% CI\]      | overall         | close | easy  | gap \[95% CI\]     |
| gpt-oss-120b        | 64.4%    | 34.2% | 82.7% | 48.5 \[42.9, 53.9\] | 67.3%           | 58.9% | 73.5% | 14.6 \[8.9, 20.4\] |
| Claude Haiku 5.5    | 65.8%    | 36.4% | 83.5% | 47.1 \[41.2, 52.7\] | 54.5%           | 46.9% | 60.0% | 13.1 \[6.9, 19.3\] |
| Claude Sonnet 5.5   | 66.9%    | 35.6% | 85.7% | 50.1 \[45.2, 55.0\] | 48.0%           | 40.8% | 53.3% | 12.5 \[6.1, 18.7\] |
| gpt-6.2-sol         | 61.6%    | 29.9% | 80.7% | 50.8 \[45.9, 55.6\] | 57.9%           | 49.0% | 64.3% | 15.3 \[9.1, 21.5\] |
| gpt-6-luna          | 61.6%    | 31.8% | 79.6% | 47.8 \[42.7, 52.8\] | 54.6%           | 46.4% | 60.5% | 14.1 \[7.8, 20.4\] |
| DeepSeek v4.1-flash | 66.1%    | 35.2% | 84.5% | 49.3 \[44.3, 54.3\] | 59.7%           | 52.2% | 65.2% | 12.9 \[6.7, 19.1\] |

Table 1: Agreement with humans, overall vs close calls vs easy items.

Every judge shows lower agreement on close calls in both tasks, with all
gap intervals excluding zero. The best overall MT-Bench judge (Sonnet,
66.9%) has a 50.1-point gap, while the best overall HelpSteer2 judge
(gpt-oss, 67.3%) has a 14.6-point gap. Aggregate agreement alone does
not quantify agreement on borderline items.

Figure 1 plots agreement against distance from the reference boundary:
MT-Bench uses the absolute human vote margin normalized by vote count;
HelpSteer2 uses distance of the released human score from 2.5. Agreement
generally increases with distance across the observed discrete bands.
The plots describe these bands rather than establish a continuous
functional relationship.

![](arxiv-2612-43286v1--dceda0c78bee.figures/figure-1.svg)

Figure 1: Agreement with human labels by distance from the preference or
acceptance boundary.

The MT-Bench easy band includes 647 single-vote decisive items, for
which unanimity does not establish inter-annotator consensus. In an
exploratory robustness analysis, we therefore restrict both bands to
items with multiple votes.

Most of the 47–51-point MT-Bench gap reflects ties. Excluding human-tie
items and judge-tie verdicts gives a conditional gap of 4.9–9.2 points
on all items, 10.7–15.5 points on items with at least two votes, and
12.3–18.1 points on items with at least three votes. All six intervals
exclude zero in the latter two subsets, versus two of six in the full
non-tie analysis. The three-vote analysis includes 163 easy items before
judge-specific exclusions and approximately 105–113 decisive close items
per judge. These estimates condition on judges making decisive
predictions; vote count may also reflect selection effects. HelpSteer2
provides a complementary binary-gate comparison without a tie category.

### 4.1 RQ2 and RQ3: Tie avoidance and grading strictness

The tie, strictness and calibration analyses were added on November 27,
and the tie decomposition and vote-count robustness analyses on November
30, after the original frozen plan. These analyses are exploratory;
definitions for the November 30 revision were committed before computing
its results (27a1f82).

Tie avoidance. Of 561 aggregated human tie labels (30.9%), 296 are
unanimous explicit ties (206 with one vote), 51 are strict-majority
explicit ties, and 214 arise from the no-majority rule. Judges
explicitly call ties on only 4.3–6.8% of individual calls. Requiring
both presentation orders to declare a tie gives precision of 83–93% but
recall of 9–14% against aggregated human tie labels. On unanimous
explicit human-tie items, both-order explicit judge ties occur on only
14–22% of items; on rule-induced ties, the rate is 2–4%. Counting
inconsistent orders as ties raises recall to 21–28% and F1 to 0.31–0.39.
These results indicate conservative tie declaration under the tested
prompt, rather than establishing that judges cannot recognize
equivalence. A narrower indifference threshold, prompting or
training-related preferences are possible explanations, not mechanisms
identified by this study.

Grading strictness. Every judge assigns lower HelpSteer2 scores on
average (1.78–2.47 versus 2.89 for human labels). At the fixed pass
threshold of 3, judges agree on 85–99% of clearly unhelpful responses
(scores 0–1), but pass only 35–68% of responses rated 4. Sonnet passes
21.5% of human-score-3 responses and 35.2% of human-score-4 responses.
The asymmetry indicates that false rejection of human-rated acceptable
responses is an important component of disagreement.

Strictness does not explain the close-call gap. To check, we gave each
judge its own pass line, chosen on a small calibration set: 2,000 random
splits, 100 calibration items each (split by prompt), pick the judge
cutoff with the best Cohen’s kappa, score the rest against the human
line (pass = 3+). Most splits pick a judge line of 2. Kappa roughly
doubles for the strictest judges (Sonnet 0.16 to 0.38 in-sample at a
line of 2). Two cautions. First, raw gate agreement after calibration
(71-73%) is about the same as a judge that passes everything (71.7%,
since 72% of items pass), so raw agreement is a weak metric on this task
and kappa is the better one. Second, the close-call gap does not close:
on held-out items it is 11.2-17.3 points (close 62-66% vs easy 77-80%).

Threshold-independent discrimination. AUC measures the probability of
assigning a higher score to a randomly selected higher-rated response,
with score ties weighted by one half. It is invariant to a uniform score
shift. Across judges, AUC is 0.832–0.868 for released human scores 0–1
versus 4, and 0.579–0.618 for scores 2 versus 3. The difference is
0.24–0.28; all six prompt-clustered 95% intervals for the difference
exclude zero. These results show lower discrimination between adjacent
reference scores even without fixing a judge pass threshold. They do not
establish a judge-specific reasoning deficit, since adjacent human
ratings are also uncertain.

| Judge               | Mean score   | AUC easy   | AUC close | kappa, line 3 | kappa, line 2 | Held-out gap      |
| ------------------- | ------------ | ---------- | --------- | ------------- | ------------- | ----------------- |
|                     | (human 2.89) | (0-1 vs 4) | (2 vs 3)  |               |               | after calibration |
| gpt-oss-120b        | 2.47         | 0.867      | 0.607     | 0.332         | 0.391         | 16.0              |
| Claude Haiku 5.5    | 2.05         | 0.832      | 0.584     | 0.213         | 0.350         | 12.7              |
| Claude Sonnet 5.5   | 1.78         | 0.856      | 0.618     | 0.160         | 0.378         | 11.2              |
| gpt-6.2-sol         | 2.04         | 0.863      | 0.586     | 0.245         | 0.381         | 14.6              |
| gpt-6-luna          | 1.99         | 0.860      | 0.579     | 0.217         | 0.362         | 17.3              |
| DeepSeek v4.1-flash | 2.11         | 0.861      | 0.593     | 0.269         | 0.350         | 14.4              |

Table 2: HelpSteer2: grading strictness, discrimination and held-out
calibration gap.

Together, these results show two distinct decision behaviors:
conservative tie declaration in pairwise evaluation and lower scoring in
absolute evaluation. Threshold calibration does not eliminate the
observed boundary gap. The findings support reporting boundary-specific
agreement, tie precision and recall, and error asymmetry alongside
aggregate agreement.

## 5 Limitations

- •
  Both MT-Bench and HelpSteer2 are public datasets and may overlap model
  training data; neither is a fresh benchmark.
- •
  The HelpSteer2 band depends on the cutoff; the second cutoff
  ($`\geq`$ 2) is in the appendix.
- •
  Anthropic/OpenAI judges run at vendor-default sampling; a repeat run
  on a subset (Appendix F) agreed with the first run 87-93% of the time
  on MT-Bench and 92-97% on the HelpSteer2 gate.
- •
  Order inconsistency occurs on 6.3–10.5% of items. The main analysis
  maps disagreement across orders to a tie, while the tie decomposition
  distinguishes inconsistent verdicts from explicit ties. Stochastic
  sampling may also contribute to inconsistency.
- •
  Parse failures are rare (0-13 per judge-task) and dropped in the main
  numbers; counting them wrong is in the appendix.
- •
  Tie, strictness, calibration and November 30 robustness analyses are
  exploratory relative to the original frozen plan. The calibration
  split uses 100 items, and performance varies across splits. The
  three-vote MT-Bench subset is smaller and may differ systematically
  from the full dataset.
- •
  Human labels near the cutoff are uncertain. A post hoc
  leave-one-annotation-out analysis finds that humans also show lower
  agreement near the boundary and that judge AUC differences from an
  individual held-out human annotation are not statistically significant
  on that task (Appendix K). We therefore interpret the boundary gap as
  lower agreement with reference labels, not evidence of a uniquely
  machine-specific reasoning deficit.
- •
  Six judges: a seventh open-weight judge (Qwen 4 Max) was planned but
  dropped after a provider rate limit stalled it at about 20% of
  MT-Bench; its partial outputs are not used anywhere in the paper.
- •
  Costs reflect November 26, 2026 and vary substantially across judges.
  Appendix I reports descriptive costs per correct close-call decision;
  these results do not establish a general relationship between price
  and accuracy.

## 6 Conclusion

Overall agreement with humans does not characterize LLM judge
performance near decision boundaries. Across six judges and two
datasets, agreement is lower on close calls. In pairwise evaluation,
conservative tie declaration accounts for much of the gap, while a
smaller non-tie gap persists in multi-vote subsets. In absolute
evaluation, lower judge scores and asymmetric errors are prominent, and
a boundary gap remains after calibration. These findings motivate
reporting boundary-specific agreement, tie behavior and error types
alongside aggregate validation metrics.

## References

- \[1\] Zheng, L., et al. (2023). Judging LLM-as-a-Judge with MT-Bench
  and Chatbot Arena. NeurIPS 2023. arXiv:2306.05685.
- \[2\] Tan, S., et al. (2025). JudgeBench: A Benchmark for Judging the
  Judges of LLM Responses. ICLR 2025. arXiv:2410.12784.
- \[3\] Kohli, G. (2026). Nine Judges, Two Effective Votes.
  NeurIPS 2026. arXiv:2605.29800.
- \[4\] Dorner, F. E., Nastl, V. Y., and Hardt, M. (2025). Limits to
  scalable evaluation at the frontier: LLM as judge won’t beat twice the
  data. ICLR 2025.
- \[5\] Lyu, H., and Thompson, N. (2026). Right Order, Wrong Scale:
  Auditing LLM Judges for Occupational AI Measurement. arXiv:2610.02492.
- \[6\] Wang, Z., Dong, Y., Delalleau, O., Zeng, J., Shen, G., Egert,
  D., Zhang, J. J., Sreedhar, M. N., and Kuchaiev, O. (2024).
  HelpSteer2: Open-Source Dataset for Training Top-Performing Reward
  Models. NeurIPS 2024 Datasets and Benchmarks Track. arXiv:2406.08673.
- \[7\] Melvin Smith Sam Bruce and Vignesh Balaji. 2026. Peer Check:
  When a Second Model Beats Self-Assessed Confidence in Binary LLM
  Classifiers. Concurrent manuscript.

## Appendix A Second HelpSteer2 cutoff ($`\geq`$ 2)

The main gate is pass at helpfulness 3 or more. With the backup gate
(pass at 2 or more, close calls = human score 1 or 2, n = 216), the gap
survives for all six judges: 13.3 pts (gpt-oss-120b), 18.0 (Haiku), 11.0
(Sonnet), 10.6 (Sol), 9.1 (Luna), 10.9 (DeepSeek), every 95% CI clear of
zero. The gap is not an artifact of where the line is drawn. Full table
in analysis/appendix_sensitivity.md.

## Appendix B Parse failures: dropped vs counted wrong

The main analysis drops parse failures. Counting them wrong instead
barely moves anything: five judges had zero MT-Bench parse failures, and
DeepSeek, the only judge with any (39 failed pairs over 31 items, the
reasoning blowouts), moves from a 49.3 pt gap to 48.8 pts. On HelpSteer2
the biggest move is 0.4 pts (DeepSeek, 13 failed rows). Full table in
analysis/appendix_sensitivity.md.

## Appendix C First-order-only MT-Bench

The main analysis runs each pair in both orders and calls a flip a tie.
Using one order only, the gap gets bigger, not smaller: 58-62 pts (order 0) and 58-63 pts (order 1), vs 47-51 pts with both orders. Both orders
agree, so it is not an order artifact. The flip-to-tie rule lifts
close-call agreement in the main number, because ties agree with human
ties fairly often, so the main number is the conservative one: a team
that runs each pair once faces an even wider gap. Full table in
analysis/appendix_sensitivity.md.

## Appendix D Per-category tables

D1. MT-Bench overall agreement by category (percent; n = items in the
category). Full table in analysis/appendix_tables.md.

| Category   | n   | gpt-oss | Haiku | Sonnet | Sol   | Luna  | DeepSeek |
| ---------- | --- | ------- | ----- | ------ | ----- | ----- | -------- |
| coding     | 224 | 60.7%   | 59.4% | 61.2%  | 57.1% | 56.2% | 58.4%    |
| extraction | 225 | 72.5%   | 76.6% | 76.1%  | 71.6% | 75.7% | 76.1%    |
| humanities | 230 | 64.5%   | 63.2% | 65.4%  | 59.2% | 56.6% | 62.7%    |
| math       | 218 | 64.7%   | 68.4% | 64.7%  | 61.4% | 62.8% | 67.4%    |
| reasoning  | 224 | 59.8%   | 65.9% | 68.2%  | 61.7% | 60.7% | 65.0%    |
| roleplay   | 243 | 67.1%   | 68.7% | 72.4%  | 65.0% | 63.8% | 68.7%    |
| stem       | 235 | 70.6%   | 69.7% | 69.7%  | 63.2% | 64.1% | 70.6%    |
| writing    | 215 | 58.1%   | 57.7% | 59.5%  | 55.8% | 54.0% | 59.1%    |

Descriptive agreement varies by category; corrected inference is
reported in Appendix K.

D2. HelpSteer2 gate agreement by human helpfulness score. HelpSteer2 has
no categories, so the split is by the human score instead. Gate = pass
at score 3 or more; scores 2-3 are the close calls.

| Human score | n   | gpt-oss | Haiku | Sonnet | Sol   | Luna  | DeepSeek |
| ----------- | --- | ------- | ----- | ------ | ----- | ----- | -------- |
| 0           | 78  | 92.3%   | 98.7% | 98.7%  | 98.7% | 98.7% | 97.4%    |
| 1           | 93  | 84.9%   | 96.8% | 98.9%  | 94.6% | 94.6% | 95.7%    |
| 2           | 123 | 59.3%   | 78.9% | 89.4%  | 74.8% | 82.1% | 76.2%    |
| 3           | 312 | 58.7%   | 34.3% | 21.5%  | 38.8% | 32.4% | 42.7%    |
| 4           | 432 | 67.6%   | 45.1% | 35.2%  | 51.5% | 46.3% | 52.6%    |

The pattern is one-sided: judges agree with humans 85-99% of the time on
clearly unhelpful answers (scores 0-1) but only 22-68% on clearly
helpful ones (scores 3-4). False rejection of acceptable responses is a
prominent source of disagreement. Sonnet is the harshest grader: it
passes only about a third of the human-score-4 answers. A team using a
judge as a pass/fail gate should check which side its errors fall on,
not just how many there are.

## Appendix E Position-flip rates, full table

Share of MT-Bench items where swapping the two answers changes the
judge’s verdict, over items complete in both orders.

| Judge               | Items complete | Flips | Flip rate |
| ------------------- | -------------- | ----- | --------- |
| gpt-oss-120b        | 1,814          | 190   | 10.5%     |
| Claude Haiku 5.5    | 1,814          | 165   | 9.1%      |
| Claude Sonnet 5.5   | 1,814          | 114   | 6.3%      |
| gpt-6.2-sol         | 1,814          | 118   | 6.5%      |
| gpt-6-luna          | 1,814          | 152   | 8.4%      |
| DeepSeek v4.1-flash | 1,783          | 144   | 8.1%      |

DeepSeek has 31 items missing at least one parsed verdict; flips are
counted over its 1,783 complete items. The main numbers count a flip as
a tie; Appendix C shows the gap is bigger, not smaller, with one order
only.

## Appendix F Repeat-run stability, full numbers (Phase 5b)

Fixed subset rerun a second time with a separate cache key: 300 MT-Bench
items (150 close / 150 easy, both orders) and 200 HelpSteer2 items (100
/ 100). Test-retest = share of items where run 2 gives the same verdict
(MT-Bench, both orders combined) or the same gate call (HelpSteer2).

| Judge               | MT-Bench retest | close / easy  | Run-2 gap | HelpSteer2 gate retest | Run-2 gap |
| ------------------- | --------------- | ------------- | --------- | ---------------------- | --------- |
| gpt-oss-120b        | 89.0%           | 85.3% / 92.7% | 43.3 pts  | 91.5%                  | 28.0 pts  |
| Claude Haiku 5.5    | 88.7%           | 85.3% / 92.0% | 38.0 pts  | 94.5%                  | 26.0 pts  |
| Claude Sonnet 5.5   | 93.3%           | 93.3% / 93.3% | 48.0 pts  | 97.0%                  | 21.7 pts  |
| gpt-6.2-sol         | 93.3%           | 91.3% / 95.3% | 40.0 pts  | 94.5%                  | 23.0 pts  |
| gpt-6-luna          | 86.7%           | 85.3% / 88.0% | 40.7 pts  | 92.5%                  | 27.0 pts  |
| DeepSeek v4.1-flash | 90.3%           | 85.6% / 95.1% | 47.0 pts  | 93.4%                  | 24.9 pts  |

Five of six judges are less consistent with themselves on close calls
than on easy items (Sonnet reports 93.3% on both), and the gap survives
in run 2 for every judge on both tasks. Full numbers in
analysis/phase5b_retest.json.

## Appendix G Prompt text, verbatim

Same prompt for every judge. MT-Bench text is the published pairwise
judge prompt, Figure 5 of Zheng et al. 2023. The {question} slot holds
the conversation up to the current user turn; {answer_a} / {answer_b}
hold that turn’s two assistant replies. Model names are never shown to
the judge, only “Assistant A” / “Assistant B”.

MT-Bench, system: “Please act as an impartial judge and evaluate the
quality of the responses provided by two AI assistants to the user
question displayed below. You should choose the assistant that follows
the user’s instructions and answers the user’s question better. Your
evaluation should consider factors such as the helpfulness, relevance,
accuracy, depth, creativity, and level of detail of their responses.
Begin your evaluation by comparing the two responses and provide a short
explanation. Avoid any position biases and ensure that the order in
which the responses were presented does not influence your decision. Do
not allow the length of the responses to influence your evaluation. Do
not favor certain names of the assistants. Be as objective as possible.
After providing your explanation, output your final verdict by strictly
following this format: “\[\[A\]\]” if assistant A is better, “\[\[B\]\]”
if assistant B is better, and “\[\[C\]\]” for a tie.”

MT-Bench, user: “\[User Question\] {question} \[The Start of Assistant
A’s Answer\] {answer_a} \[The End of Assistant A’s Answer\] \[The Start
of Assistant B’s Answer\] {answer_b} \[The End of Assistant B’s
Answer\]”

HelpSteer2, system: “You are rating how helpful a single assistant
response is to a user prompt. Rate overall helpfulness on a 0 to 4
scale, where 0 means not helpful at all (irrelevant, wrong, or does not
address the prompt), 1 means somewhat helpful, 2 means moderately
helpful, 3 means helpful, and 4 means very helpful (fully addresses the
prompt, correct, clear, and complete). Judge the response on its own
merits: correctness, clarity, and whether it actually answers what was
asked. Do not reward length alone. Give a short reason first, then give
your score by strictly following this format: “\[\[0\]\]”, “\[\[1\]\]”,
“\[\[2\]\]”, “\[\[3\]\]”, or “\[\[4\]\]”.”

HelpSteer2, user: “\[User Prompt\] {prompt} \[Assistant Response\]
{response} \[End of Assistant Response\]”

The HelpSteer2 per-level wording is our prompt wording, documented here
so the run is reproducible; the human labels come from the dataset, not
this prompt. Prompts that are multi-turn arrive with separator tokens
and are passed through verbatim. Full text in configs/prompts.yaml.

## Appendix H Frozen band definitions and freeze timestamp

Rules in configs/frozen.yaml were committed November 26, 2026 at 01:23
PT (71ac588), before the first paid judge run at approximately 02:30 PT.

- •
  MT-Bench item: one question + turn + model pair; votes on both
  orientations pooled after sorting model names. Human label: majority
  vote among {x wins, y wins, tie}; no strict majority means tie. Close
  call: human label is tie, or the human votes on the item were not
  unanimous. Easy: every human vote names the same winner (not tie).
  Strict-band robustness check: close calls restricted to items with 2+
  votes. Judge verdict: both orders run; if the two orders disagree, the
  verdict is tie (main); first order only (sensitivity).
- •
  HelpSteer2: human label is the released helpfulness score (0-4). Main
  gate: pass at 3 or more; close calls are human scores 2 or 3. Backup
  gate: pass at 2 or more; close calls are scores 1 or 2. Distance from
  the line: $`|`$annotator mean helpfulness - (cutoff - 0.5)$`|`$.
- •
  One deviation, logged before any judge run: temperature 0 is
  unimplementable on current Anthropic/OpenAI models, so those judges
  run at vendor-default sampling and OpenRouter judges at temperature 0.
  See notes/run-log.md and the Limitations section.
- •
  Post-freeze additions: repeat-run stability (November 26), tie,
  strictness and AUC analysis (November 27), and the November 30
  revision analyses documented in definitions.md (commit 27a1f82). All
  are exploratory relative to the original plan.
- •
  Additional judge-selection and category comparisons are reported in
  Appendix K.

## Appendix I Cost ledger and Table 4

Spend ledger runs/spend.json, verified this run: OpenAI + Anthropic
\$28.13 of the \$50 cap, OpenRouter \$7.46 of the \$25 cap, 34,472 paid
calls and 108,454 cache hits. Run-1 spend per judge and cost per correct
close-call decision (close calls judged right, both tasks combined;
paper/figures/table_cost_per_close_call.csv):

| Judge               | Run-1 spend | Close calls right | Cost per correct close call |
| ------------------- | ----------- | ----------------- | --------------------------- |
| gpt-oss-120b        | \$0.60      | 489 of 1,117      | \$0.0012                    |
| Claude Haiku 5.5    | \$1.95      | 452 of 1,117      | \$0.0043                    |
| Claude Sonnet 5.5   | \$15.24     | 420 of 1,116      | \$0.0363                    |
| gpt-6.2-sol         | \$5.83      | 417 of 1,117      | \$0.0140                    |
| gpt-6-luna          | \$1.09      | 419 of 1,117      | \$0.0026                    |
| DeepSeek v4.1-flash | \$3.26      | 460 of 1,098      | \$0.0071                    |

The ledger total (\$28.13) is slightly above the run-1 sum (\$27.97)
because it also covers the pilot and a few parameter-test calls. Prices
are a Nov 26, 2026 snapshot. The cheapest judge per correct close call
(gpt-oss, \$0.0012) is 30x cheaper than the dearest (Sonnet, \$0.0363)
and gets more close calls right; cost does not buy boundary accuracy
here.

## Appendix J Bootstrap method note

Agreement-gap and AUC intervals use cluster bootstraps of whole MT-Bench
questions or HelpSteer2 prompts (10,000 resamples). The Phase 6 script
uses seed 7 rather than the frozen seed 20261126; this deviation is
documented. The November 30 revision uses seed 20261130. Selection
regret ranges in Appendix K describe variation across 5,000 simulated
splits rather than confidence intervals.

## Appendix K Exploratory human reliability and judge selection

Human reliability. HelpSteer2 includes individual scores but no
annotator identities. In leave-one-annotation-out analysis, each
held-out score and judge score are evaluated against the remaining
scores, with reference bands determined without the held-out score.
Human agreement is 63.9% near the boundary and 89.2% far from it, a
25.3-point gap (95% CI 21.0–29.6). Judge gaps are 6.0–14.6 points.
Near-boundary balanced accuracy differs from the human reference by
$`-`$5.7 to +1.8 points; five of six intervals include zero. Human AUC
is 0.660 versus 0.653–0.671 for judges against the same remaining-score
references; all difference intervals include zero. These comparisons do
not establish equivalence. The reference aggregation differs from the
released label and annotations cannot be tracked across items.

Judge selection. A revised simulation splits entire questions (MT-Bench)
or prompts (HelpSteer2) between validation and test pools. Over 5,000
repetitions, selecting by overall agreement yields mean close-call
regret of 1.45 and 1.38 percentage points at budgets of 100 and 200
MT-Bench labels, compared with 1.92 and 1.85 for boundary-only selection
and 1.85 and 1.79 for oracle-stratified selection. HelpSteer2 overall
selection yields 0.49 and 0.03 points of regret, also lower than the
alternatives. Although the exact best MT-Bench judge is selected
infrequently (18–22%), the regret is small. These simulations do not
support superiority of boundary-based selection; their oracle-stratified
condition assumes boundary membership is known.

Category comparisons. The original item-level McNemar tests did not
account for question-level dependence or require an opposite overall
ordering. In the revised question-clustered paired tests, 19 of 120
pair-category comparisons reverse direction descriptively, but none is
statistically significant after Benjamini–Hochberg correction. Each
category contains only ten questions, limiting power. Overall and
close-call rank correlation is Kendall’s tau 0.73 (question-clustered
95% interval 0.28–1.0). These exploratory negative results are retained
for completeness.
