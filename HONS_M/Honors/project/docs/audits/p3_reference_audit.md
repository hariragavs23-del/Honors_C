# P3 item D — Reference and literature-claim audit

Every entry in `ICSCA2027_v3.tex` checked against arXiv's API (author list, exact
title, date) and Crossref (venue, volume, issue, pages, DOI). Verification was
done programmatically against the canonical metadata record, not from memory and
not from a search-result snippet.

**Result: 23 of 23 references VERIFIED as real and correctly identified. Four
defects found in how they were cited, one of them a misattribution. One
literature claim in the paper is NOT supportable and is rewritten (§D3).**

---

## D1 — Per-reference verification

| # | key | identifier checked | status | defect found |
|---|---|---|---|---|
| 1 | sisinni2018 | DOI 10.1109/TII.2018.2852491 | VERIFIED | — |
| 2 | mcmahan2017 | arXiv 1602.05629 | VERIFIED | — |
| 3 | dwork2014 | DOI 10.1561/0400000042 | VERIFIED | **pages wrong: 211–487, not 211–407** |
| 4 | shokri2017 | arXiv 1610.05820 | VERIFIED | — |
| 5 | nasr2019 | arXiv 1812.00910 | VERIFIED | title truncated; full title has the subtitle *Passive and Active White-box Inference Attacks* |
| 6 | abadi2016 | arXiv 1607.00133, journal-ref ACM CCS 2016 pp. 308–318 | VERIFIED | — |
| 7 | mironov2017 | arXiv 1702.07476, journal-ref IEEE CSF 2017 pp. 263–275 | VERIFIED | — |
| 8 | mironov2019 | arXiv 1908.10530 | VERIFIED | — |
| 9 | yousefpour2021 | arXiv 2109.12298 | VERIFIED | — |
| 10 | goodfellow2015 | arXiv 1510.01799 | VERIFIED | — |
| 11 | li2022 | arXiv 2110.05679, ICLR 2022 | VERIFIED | — |
| 12 | geyer2017 | arXiv 1712.07557 | VERIFIED | — |
| 13 | wei2020 | DOI 10.1109/TIFS.2020.2988575, 15:3454–3469 | VERIFIED | — |
| 14 | andrew2021 | arXiv 1905.03871, NeurIPS 2021 | VERIFIED | — |
| 15 | de2022 | arXiv 2204.13650 | VERIFIED | — |
| 16 | papernot2022 | arXiv 2110.03620, ICLR 2022 | VERIFIED | — |
| 17 | ferrag2022 | DOI 10.1109/ACCESS.2022.3165809, 10:40281–40306 | VERIFIED | — |
| 18 | sharafaldin2018 | DOI 10.5220/0006639801080116, ICISSP 2018 pp. 108–116 | VERIFIED | — |
| 19 | dpflsurvey2024 | arXiv 2405.08299 | VERIFIED | **MISATTRIBUTED — cited as "Z. Wang et al."; actual first author is Jie Fu** |
| 20 | mo2025multiobj | arXiv 2503.21159 | VERIFIED | **no authors given**; actual: Ranaweera et al. |
| 21 | aldpfl2025 | DOI 10.1038/s41598-025-12575-6 | VERIFIED | **no authors given**; actual: Lixin Cui, Xu Wu |
| 22 | mdpi2026clip | DOI 10.3390/fi18030148, Future Internet 18(3):148, 2026 | VERIFIED | **no authors given**; actual: Liu, Zeng, Wang, Zhang, Tong |
| 23 | edgeiiot2026artifact | arXiv 2608.15761, DOI 10.48550/arXiv.2608.15761, v1 16 Aug 2026 | VERIFIED | **no author given**; actual: **Mostafa M. Galal** (single author) |

Full author lists now recorded, for the five entries that had none or the wrong
one:

- **[19]** Jie Fu, Yuan Hong, Xinpeng Ling, Leixia Wang, Xun Ran, Zhiyu Sun,
  Wendy Hui Wang, Zhili Chen, Yang Cao. *Differentially Private Federated
  Learning: A Systematic Review.* arXiv:2405.08299, 2024.
- **[20]** Kanishka Ranaweera, David Smith, Pubudu N. Pathirana, Ming Ding,
  Thierry Rakotoarivelo, Aruna Seneviratne. *Multi-Objective Optimization for
  Privacy-Utility Balance in Differentially Private Federated Learning.*
  arXiv:2503.21159, 2025.
- **[21]** Lixin Cui, Xu Wu. *ALDP-FL for adaptive local differential privacy in
  federated learning.* Scientific Reports 15, 2025.
- **[22]** Jianhua Liu, Yanglin Zeng, Zhongmei Wang, Weiqing Zhang, Yao Tong.
  *Differentially Private Federated Learning with Adaptive Clipping
  Thresholds.* Future Internet 18(3):148, 2026.
- **[23]** Mostafa M. Galal. *Provenance, Not Behaviour: A Serialisation
  Artifact in Edge-IIoTset and a Leakage-Free Benchmark for Precision-Agriculture
  Intrusion Detection.* arXiv:2608.15761, 2026.

Nothing had to be removed under D2: no reference failed verification.

---

## D2 — The load-bearing citation [23], and a correction to how we used it

[23] is verified, and reading its abstract shows **we were citing it for
approximately the right conclusion but the wrong mechanism**. The paper does not
report a feature-vector duplication problem. It reports that the preprocessing
recipe distributed with Edge-IIoTset one-hot encodes seven categorical columns,
four of which separate attack from normal traffic **with accuracy 1.0000 on their
own**, through the spelling of a placeholder for an absent protocol field: the
string `"0"` in the normal-traffic branch of the dataset build against `"0.0"` in
the attack branch. The label is recoverable from file provenance with no network
behaviour modelled. Under a corrected protocol the strongest model settles at
**0.9503 ± 0.0011** accuracy.

Three consequences, all of which improve the paper:

1. **It is a different artifact from ours.** Our 3.18% train/test collision rate
   is duplicate *feature vectors* arising from coarse standardisation of flow
   features. Theirs is a *categorical placeholder leak*. Calling theirs
   "related artifacts" was vague; the paper now distinguishes them.
2. **It gives independent evidence that our pipeline does not carry their
   leak.** If our 42 features encoded those categorical columns, a random forest
   would reach ≈1.0000. Ours reaches **0.9347 ± 0.0002**, close to their
   leakage-free ceiling of 0.9503. That is a much stronger use of the citation
   than the one it replaced, and it is checkable.
3. It corroborates our decision to compare against our own measured ceiling
   rather than the published >99% cluster.

---

## D3 — The literature claim about C=1.0 is NOT supportable and is rewritten

### What the paper claimed

Three places asserted, in effect, that comparable work fixes C at 1.0 and that
tuning it is a lever the field is not pulling:

- Abstract: "it has been fixed at 1.0 in comparable work"
- §2: "these methods are motivated by the difficulty of *tuning* C, and are
  usually evaluated against a fixed-C baseline without establishing what a
  properly tuned fixed C achieves"
- §7.1: "The clipping norm in particular is a lever nobody in this application
  area appears to be pulling"
- §6 checklist preamble: the C item was implicitly presented as not part of the
  usual checklist

### Why it fails

The adaptive-clipping literature exists **precisely because** C matters and is
hard to set, and says so explicitly. Andrew et al. [14] open by stating there is
no good a priori setting of the clipping norm across tasks and settings, because
the norm distribution depends on architecture, loss, per-device data volume and
client learning rate. Ranaweera et al. [20] state that selecting an optimal
clipping norm is non-trivial because high values compromise privacy while
restrictive clipping degrades performance — which is the same bias/variance
trade-off our §5.3 measures. Liu et al. [22] and Cui and Wu [21] both set
thresholds from norm statistics for the same reason.

An unqualified claim that the field ignores C is therefore false, and the §7.1
sentence in particular could not survive review.

### A second, separate error found while checking this

§5.2 stated: *"Quantile-based adaptive rules that track the median update norm
[14] would settle two orders of magnitude below the optimum in this setting."*

This conflates two different quantities. Andrew et al. track a quantile of the
**client update norm** distribution under **client-level** DP-FedAvg — one norm
per client per round, over $\Delta_i = \theta_i - \theta$. Our median of $0.077$
is a **per-example gradient norm** under **example-level** DP-SGD — one norm per
training example per step. These are not comparable objects, and our measurement
says nothing about the behaviour of their method. Compounding it, §5.6 of the
same paper shows client-level DP-FedAvg is unusable at $N=10$, so their
mechanism is not even applicable at our scale.

### The scoped claim that replaces it

What our data actually supports, stated without reference to what other authors
do or do not do:

> For example-level DP-SGD on this task the two obvious *static* summary
> statistics of the per-example gradient-norm distribution both fail to locate
> the optimum, and they fail in opposite directions: the mean (7.2) and the
> median (0.077) bracket the measured optimum (8) from above and below by more
> than two orders of magnitude between them. C therefore has to be swept against
> the objective at the target privacy budget; it cannot be read off the gradient
> distribution.

And, separately, what is supportable about the state of the field:

> That C matters is established, and the adaptive-clipping line of work exists
> because a good a priori value is not available [14, 20, 21, 22]. Those methods
> adapt C to the *gradient or update distribution*. Our results add that the
> optimum also depends on the *privacy budget* — it shrinks from 16 to 8 to 4 as
> $\epsilon_t$ tightens — which a rule driven by norm statistics alone does not
> capture, since $\sigma = zC$ makes the cost of a given C a function of $z$.

We make no priority claim on that observation; we report it as measured here.

### Edits required in the paper

| location | change |
|---|---|
| Abstract | "fixed at 1.0 in comparable work" → "fixed at 1.0 throughout this project's own earlier pipelines, and treated as a constant rather than swept against the objective" |
| §2 (Clipping thresholds) | rewrite: acknowledge [14, 20, 21, 22] establish that C matters; scope our contribution to (a) the static-statistic failure and (b) the budget dependence |
| §5.2 | delete the Andrew et al. sentence; replace with the static-heuristic statement, and note explicitly that client-update-norm quantiles are a different quantity |
| §6 checklist item 6 | drop the implication that this is not standard advice; keep the measured magnitudes |
| §7.1 | delete "a lever nobody in this application area appears to be pulling" |
| §1 Introduction | "nothing guarantees the optimum is the C = 1.0 that is conventionally used" → scope to our own prior pipeline |

---

## Bibliographic corrections to apply

1. dwork2014 pages 211–487.
2. nasr2019 full title with subtitle.
3. [19] first author Jie Fu, not Z. Wang.
4. Author lists added for [20], [21], [22], [23].
5. Add DOIs/arXiv identifiers to all entries so the record is checkable.

---

## D2 addendum — we tested our own features for Galal's leak, directly

Citing [23] as corroboration is only safe if our own feature set is free of the
artifact it reports, so we measured it rather than assuming. Script:
`experiments/p3_leakage_probe.py`; output `p3_leakage_probe.csv`.

**Method.** For all 157,800 rows (pool + test) and each of the 42 features, find
the best single-threshold split for (a) attack versus Normal — the split Galal's
placeholder artifact separates perfectly — and (b) each class one-vs-rest.
Thresholds are midpoints between distinct values, quantile-subsampled to at most
256 candidates. A genuine single-column separator of the kind reported in [23]
reaches accuracy 1.0000.

**Result: no leak.**

| target | base rate | best single-feature accuracy | best balanced accuracy |
|---|---|---|---|
| attack vs Normal | 0.8460 | 0.8781 (f32) | 0.6042 |
| DDoS vs rest | 0.6870 | 0.7988 (f18) | 0.7886 |
| MITM vs rest | 0.9923 | 0.6429 (f18) | 0.8201 |
| Malware vs rest | 0.6720 | 0.5984 (f18) | 0.6644 |
| Normal vs rest | 0.8460 | 0.5287 (f18) | 0.6246 |
| Reconnaissance vs rest | 0.8027 | 0.8514 (f6) | 0.6342 |

The maximum balanced accuracy achievable from any single feature and threshold is
**0.8201**, against the 1.0000 that [23] reports for four of the recipe's
one-hot columns. Our 42 features therefore do not encode the categorical
placeholder, and the >0.99 accuracies in the literature are not reachable from
our representation. Our centralized random forest reaches 0.9347, close to [23]'s
leakage-free ceiling of 0.9503 ± 0.0011 — which is now the substantive use of the
citation.

**A false alarm worth recording, because it is the same error pattern as the NaN
detector.** The first version of this probe thresholded *raw accuracy* at 0.99
and flagged 23 (feature, target) pairs as leaks. Every one was a `MITM_vs_rest`
pair with accuracy ≈ 0.9923 and **balanced accuracy ≈ 0.50** — i.e. the
majority-class baseline for a class with 0.77% prevalence, carrying no
information whatever. The criterion, not the data, was wrong. This is the third
time in this project that a threshold placed on the wrong statistic has produced
a confident and false verdict (the others being the NaN-based divergence detector
and siting C by the mean gradient norm), and it belongs in the paper's checklist:
**state the base rate next to any accuracy on an imbalanced target, and use
balanced accuracy for one-vs-rest screens.**
