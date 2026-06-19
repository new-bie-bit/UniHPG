# Auto Review Log — UniHPG

## Round 20 (2026-06-12)

### Assessment (Summary)
- **Score: 7.0/10**
- **Verdict: Almost, but not ready yet**
- **Reviewer: GPT-5.5 (via happycode.vip)**

### Key Criticisms (Ranked)

1. **DIAMOND comparison destabilizing** — DIAMOND 0.878/0.962/1.000 crushes UniHPG on covered subset. Need coverage-stratified evaluation.
2. **Nonstandard Fmax** — macro-averaged vs CAFA micro. Reviewers will expect CAFA-style.
3. **Leakage risk not fully closed** — need explicit leakage-control subsection.
4. **Modest novelty** — frame as practical contribution, not novel ML.
5. **No uncertainty estimates** — need bootstrap CIs, ideally multi-seed.
6. **BP weaker** — need BP-specific analysis.
7. **Baseline fairness** — need a fairness table showing inputs/coverage per method.

### Top 3 Fixes Before Submission

1. **Re-evaluate DIAMOND by coverage subset** (all-test, covered-only, uncovered-only, hybrid)
2. **Add CAFA-style evaluation + bootstrap 95% CI**
3. **Add leakage/ablation evidence for text/KG contributions**

### Reviewer Raw Response

<details>
<summary>Click to expand full GPT-5.5 response</summary>

**Score: 7.0/10 for Bioinformatics**

This is stronger than Round 19 and now looks like a potentially publishable Bioinformatics paper, but not yet a clean submission. The 80K checkpoint materially improves UniHPG, and the inductive setting is much more credible now that all 2338 test proteins have embeddings. However, the current table still creates a serious interpretability problem: DIAMOND is vastly better on the covered subset or evaluation as reported, with CC Fmax = 1.000, while UniHPG is being positioned as the graph-completion method. A Bioinformatics reviewer will not ignore that.

My current verdict: **Almost, but not ready yet.**

The paper is close enough that the remaining work is mostly evaluation hygiene and framing, not core method rebuilding.

---

**Critical Weaknesses Ranked By Severity**

**1. DIAMOND comparison is currently destabilizing the main claim**

DIAMOND scoring 0.878 / 0.962 / 1.000 is so high that it will dominate the reader's interpretation, even with only 76-80% coverage. The paper cannot simply say "DIAMOND needs homologs" and move on. In protein function prediction, homology transfer is not a side baseline; it is the baseline. If it crushes UniHPG on matched proteins, then the actual claim becomes narrower: UniHPG helps when homologs are unavailable or coverage is incomplete.

Minimum fix:
Report DIAMOND and UniHPG under matched evaluation regimes:
- **All test proteins**, with DIAMOND assigning empty/no predictions for uncovered proteins.
- **DIAMOND-covered subset only**, comparing DIAMOND, UniHPG, and possibly ensemble/union.
- **DIAMOND-uncovered subset only**, where UniHPG's value should be clearest.
- Optionally, **hybrid DIAMOND + UniHPG**, where DIAMOND handles covered proteins and UniHPG handles uncovered proteins.

This is the single most important fix. It can turn DIAMOND from a threat into a useful story: "UniHPG complements homology transfer in the low/no-homology regime."

**2. Evaluation metric is still nonstandard for the target venue**

Macro Fmax can materially change conclusions, especially with sparse GO labels and uneven ontology distributions. It may overemphasize rare terms or behave differently from established CAFA metrics.

Minimum fix:
Add standard CAFA-style evaluation: protein-centric Fmax, Smin if feasible, precision-recall curves by ontology, clarify whether predictions and ground truth are ancestor-propagated, report both macro Fmax and CAFA-style Fmax.

**3. Leakage risk is improved but not fully closed**

Minimum fix:
Add a leakage-control subsection with explicit answers about text fields embedded, annotation leakage, temporal vs random split, homologous protein sharing, GO ancestor handling.

**4. Methodological novelty remains modest**

Frame the contribution carefully: avoid overclaiming architectural novelty, emphasize biological/benchmarking contribution, show inductive generalization, show value in DIAMOND-uncovered subset.

**5. No uncertainty estimates or statistical testing**

Minimum fix: Add bootstrap confidence intervals over test proteins for each ontology and method.

**6. BP remains relatively weaker**

Add BP-specific analysis: performance by GO term frequency, information content bucket, common failure cases.

**7. Baseline fairness still needs tightening**

Add a baseline fairness table showing inputs, coverage, and training data per method.

---

**Readiness Verdict: Almost. Not ready for submission yet.**

**Top 3 Things To Add/Fix Before Submission:**
1. Re-evaluate DIAMOND properly by coverage subset
2. Add CAFA-style evaluation with confidence intervals
3. Add leakage and ablation evidence for text/KG contributions

</details>

### Status: continuing to Round 21
