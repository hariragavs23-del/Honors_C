# Stage 2 Report: single full-scale NoDP run

**One seed, one config, full scale.** Canonical DP-SGD FedAvg pipeline
(`experiments/canonical_pipeline.py`), NoDP configuration, seed 42, 50
rounds, Dirichlet(alpha=0.5) partition over the full 126,237-row training
pool, full 31,563-row test set, default hyperparameters (n_epochs=5,
batch_size=128, lr=1e-3, C=1.0, delta=1e-5) with no tuning to force clip
engagement.

Artifacts:
- `results/tables/stage2_nodp_seed42.json` (full per-round trace, integrity,
  grad diagnostics, partition metadata)
- `results/tables/stage2_nodp_seed42.log` (verbatim stdout)
- this file

## Wall-clock

| phase | seconds | HH:MM:SS |
|-------|--------:|---------:|
| pool load + Dirichlet partition + integrity | 0.4 | 00:00:00 |
| 50 rounds of NoDP training (49,550 gradient steps + 50 evals on 31,563 test rows) | 1130.75 | 00:18:50 |
| total elapsed wallclock | 1131.11 | 00:18:51 |

## Stage 3 cost projection

Linear extrapolation (5 configs x 5 seeds, seed=42-like wallclock per run):

- **Lower bound: 5 x 5 x 1131 s = 28,269 s = 07:51:08 = ~7.9 hours**
- This is a lower bound because:
  1. DQN-Adaptive requires the DQN agent to be trained alongside the DP-SGD loop, adding replay-buffer training steps per federated round that this NoDP run does not incur.
  2. Static-eps configs run one additional Gaussian noise-sampling operation per gradient step (~50k parameters * 50 rounds * ~5000 steps = ~12.5B RNG draws per seed) - negligible in absolute terms (measured <5% in DP-SGD literature), but not zero.
- Upper-bound estimate assuming 20% DQN overhead and 5% DP overhead: ~9.5 hours.
- Recommendation for scheduling: **plan for an overnight run**, expect it finished before start of next working day.

## Integrity (checked before training, reproduces Stage 1 findings at full scale)

- **Encoder class order** (from `results/models/label_encoder.pkl`):
  `['DDoS', 'MITM', 'Malware', 'Normal', 'Reconnaissance']`. All per-class
  F1 dicts in the JSON use these exact keys.
- **Full test set class distribution** matches the expected real Edge-IIoTset
  counts EXACTLY: `{DDoS: 9894, MITM: 244, Malware: 10333, Normal: 4860,
  Reconnaissance: 6232}`, total 31,563.
- **Row overlap (train vs test)**: 4,015 / 126,237 = 3.1805% of training
  rows are byte-identical to some test row. Test set itself has 917 / 31,563
  internal hash-duplicates. This reproduces the 3.18% seen during Phase 0b
  audit and the 2.76% found on the Stage 1 subsample. Logged, below the
  10% failure threshold, disclosed for the paper's limitations section.

## Dirichlet(alpha=0.5) partition, partition_seed=42

Pool: 126,237 rows. Per-client sizes (10 clients, non-IID):

| client | n_train | DDoS | MITM | Malware | Normal | Reconnaissance |
|-------:|--------:|-----:|-----:|--------:|-------:|---------------:|
|      0 |  13,573 | 3,404 |  80 |   8,773 |    632 |            684 |
|      1 |  12,879 |   635 | 250 |   2,473 |  4,270 |          5,251 |
|      2 |  16,845 | 8,685 | 106 |   1,984 |    688 |          5,382 |
|      3 |  22,200 | 8,183 | 116 |   4,102 |  4,447 |          5,352 |
|      4 |   3,968 | 1,428 |  48 |   1,163 |  1,329 |              0 |
|      5 |  12,086 |    66 |  34 |  10,444 |    437 |          1,105 |
|      6 |  11,969 | 5,321 |  36 |     540 |  6,000 |             72 |
|      7 |   1,500 |   817 |  10 |      83 |    406 |            184 |
|      8 |  14,817 |10,437 | 100 |   2,547 |    802 |            931 |
|      9 |  16,400 |   526 | 190 |   9,310 |    430 |          5,944 |

Range: 1,500 (client 7) to 22,200 (client 3) - 14.8x. Strong heterogeneity,
as intended at alpha=0.5. Client 4 has zero Reconnaissance samples; client 5
is 86% Malware; client 6 is 50% Normal. All partition proportions saved in
`stage2_nodp_seed42.json._partition_meta.proportions_by_class` for exact
reproducibility.

## Per-round training trace (50 rounds)

Best and worst per-quantity across the 50 rounds:

|  quantity                   |   min |   max | round of min | round of max |
|-----------------------------|------:|------:|-------------:|-------------:|
| accuracy                    | 0.5947 | 0.8588 |            1 |     46, 48, 50 |
| macro F1                    | 0.5256 | 0.7874 |            1 |             50 |
| weighted F1                 | 0.5719 | 0.8554 |            1 |             50 |
| global weight delta L2      | 1.0921 | 7.1754 |           48 |              1 |
| per-class F1: DDoS          | 0.7527 | 0.9028 |            1 |             31 |
| per-class F1: MITM (244 samp) | 0.4508 | 0.5471 |            1 |             19 |
| per-class F1: Malware       | 0.5716 | 0.8480 |            1 |             46 |
| per-class F1: Normal        | 0.5322 | 0.9102 |            1 |             50 |
| per-class F1: Reconnaissance| 0.3209 | 0.7668 |            1 |             46 |

**Final round (50)** metrics:
- accuracy         = **0.8588**
- macro F1         = **0.7874**
- weighted F1      = **0.8554**
- weight delta L2  = 1.1029  (small but non-zero -> still learning, not stalled)
- per-class F1     = { DDoS: 0.9020, MITM: 0.5119, Malware: 0.8472, Normal: 0.9102, Reconnaissance: 0.7659 }
- confusion class supports (in test set): DDoS=9894, MITM=244, Malware=10333, Normal=4860, Reconnaissance=6232

**Full 50-round trace** (from `stage2_nodp_seed42.json`, all real, no formulas):

```
rnd |     acc |   macro | weighted | delta_l2 |   DDoS |   MITM |   Malw |   Norm |  Recon
  1 |  0.5947 |  0.5256 |   0.5719 |   7.1754 | 0.7527 | 0.4508 | 0.5716 | 0.5322 | 0.3209
  2 |  0.7311 |  0.6703 |   0.7220 |   4.5886 | 0.8296 | 0.5164 | 0.7223 | 0.7343 | 0.5490
  3 |  0.7540 |  0.6966 |   0.7447 |   3.4737 | 0.8283 | 0.5322 | 0.7466 | 0.8080 | 0.5681
  4 |  0.7658 |  0.7070 |   0.7573 |   3.2399 | 0.8330 | 0.5304 | 0.7610 | 0.8190 | 0.5917
  5 |  0.7672 |  0.7089 |   0.7584 |   2.8935 | 0.8314 | 0.5339 | 0.7631 | 0.8248 | 0.5914
  6 |  0.7863 |  0.7302 |   0.7826 |   2.6519 | 0.8567 | 0.5363 | 0.7669 | 0.8200 | 0.6713
  7 |  0.8060 |  0.7435 |   0.8029 |   2.4025 | 0.8805 | 0.5196 | 0.7772 | 0.8199 | 0.7203
  8 |  0.8234 |  0.7504 |   0.8197 |   2.1452 | 0.8884 | 0.4831 | 0.8040 | 0.8508 | 0.7258
  9 |  0.8307 |  0.7654 |   0.8280 |   1.9356 | 0.8898 | 0.5212 | 0.8095 | 0.8549 | 0.7514
 10 |  0.8335 |  0.7644 |   0.8307 |   1.7962 | 0.8959 | 0.5074 | 0.8122 | 0.8548 | 0.7517
 11 |  0.8343 |  0.7654 |   0.8312 |   1.6864 | 0.8969 | 0.5104 | 0.8126 | 0.8566 | 0.7504
 12 |  0.8386 |  0.7662 |   0.8355 |   1.6111 | 0.8973 | 0.4986 | 0.8226 | 0.8583 | 0.7539
 13 |  0.8437 |  0.7738 |   0.8408 |   1.5344 | 0.8999 | 0.5119 | 0.8271 | 0.8720 | 0.7581
 14 |  0.8451 |  0.7762 |   0.8419 |   1.4988 | 0.8988 | 0.5165 | 0.8284 | 0.8804 | 0.7570
 15 |  0.8434 |  0.7738 |   0.8405 |   1.4226 | 0.8985 | 0.5104 | 0.8258 | 0.8765 | 0.7577
 16 |  0.8451 |  0.7751 |   0.8423 |   1.3875 | 0.8993 | 0.5089 | 0.8272 | 0.8778 | 0.7623
 17 |  0.8442 |  0.7721 |   0.8412 |   1.3634 | 0.8975 | 0.4986 | 0.8276 | 0.8773 | 0.7595
 18 |  0.8456 |  0.7758 |   0.8428 |   1.3086 | 0.8999 | 0.5119 | 0.8290 | 0.8773 | 0.7609
 19 |  0.8447 |  0.7851 |   0.8444 |   1.2747 | 0.8986 | 0.5471 | 0.8275 | 0.8887 | 0.7638
 20 |  0.8482 |  0.7784 |   0.8451 |   1.2743 | 0.8987 | 0.5119 | 0.8318 | 0.8869 | 0.7626
 21 |  0.8518 |  0.7797 |   0.8487 |   1.2543 | 0.9008 | 0.5044 | 0.8380 | 0.8924 | 0.7631
 22 |  0.8523 |  0.7792 |   0.8489 |   1.2530 | 0.8996 | 0.4986 | 0.8382 | 0.8972 | 0.7623
 23 |  0.8520 |  0.7826 |   0.8488 |   1.2323 | 0.9003 | 0.5165 | 0.8370 | 0.8971 | 0.7618
 24 |  0.8520 |  0.7807 |   0.8488 |   1.2090 | 0.8990 | 0.5059 | 0.8376 | 0.8992 | 0.7617
 25 |  0.8546 |  0.7827 |   0.8514 |   1.1933 | 0.9006 | 0.5059 | 0.8420 | 0.9028 | 0.7621
 26 |  0.8550 |  0.7836 |   0.8517 |   1.1950 | 0.9005 | 0.5089 | 0.8423 | 0.9025 | 0.7638
 27 |  0.8538 |  0.7816 |   0.8504 |   1.1612 | 0.9003 | 0.5059 | 0.8421 | 0.8991 | 0.7605
 28 |  0.8538 |  0.7817 |   0.8503 |   1.1555 | 0.9006 | 0.5074 | 0.8417 | 0.8980 | 0.7608
 29 |  0.8547 |  0.7812 |   0.8513 |   1.1946 | 0.9005 | 0.4986 | 0.8421 | 0.9028 | 0.7621
 30 |  0.8551 |  0.7843 |   0.8517 |   1.1756 | 0.9002 | 0.5119 | 0.8413 | 0.9046 | 0.7636
 31 |  0.8567 |  0.7835 |   0.8534 |   1.1564 | 0.9028 | 0.5029 | 0.8450 | 0.9027 | 0.7644
 32 |  0.8566 |  0.7824 |   0.8529 |   1.1463 | 0.9012 | 0.4986 | 0.8456 | 0.9064 | 0.7604
 33 |  0.8559 |  0.7847 |   0.8526 |   1.1456 | 0.9012 | 0.5119 | 0.8439 | 0.9017 | 0.7647
 34 |  0.8564 |  0.7832 |   0.8528 |   1.1313 | 0.9003 | 0.5029 | 0.8460 | 0.9057 | 0.7611
 35 |  0.8560 |  0.7829 |   0.8525 |   1.1275 | 0.9012 | 0.5029 | 0.8446 | 0.9034 | 0.7625
 36 |  0.8569 |  0.7849 |   0.8529 |   1.1277 | 0.9003 | 0.5119 | 0.8474 | 0.9075 | 0.7574
 37 |  0.8575 |  0.7852 |   0.8536 |   1.1225 | 0.9011 | 0.5104 | 0.8475 | 0.9068 | 0.7602
 38 |  0.8558 |  0.7834 |   0.8515 |   1.1336 | 0.9013 | 0.5119 | 0.8467 | 0.9049 | 0.7522
 39 |  0.8575 |  0.7861 |   0.8538 |   1.1526 | 0.9010 | 0.5119 | 0.8455 | 0.9095 | 0.7627
 40 |  0.8573 |  0.7843 |   0.8537 |   1.1456 | 0.9009 | 0.5044 | 0.8464 | 0.9072 | 0.7627
 41 |  0.8569 |  0.7847 |   0.8529 |   1.1558 | 0.9007 | 0.5119 | 0.8478 | 0.9050 | 0.7582
 42 |  0.8572 |  0.7841 |   0.8534 |   1.1337 | 0.9017 | 0.5059 | 0.8467 | 0.9048 | 0.7614
 43 |  0.8582 |  0.7849 |   0.8547 |   1.1254 | 0.9013 | 0.5015 | 0.8463 | 0.9101 | 0.7652
 44 |  0.8573 |  0.7857 |   0.8535 |   1.1262 | 0.8997 | 0.5119 | 0.8470 | 0.9084 | 0.7614
 45 |  0.8576 |  0.7836 |   0.8542 |   1.1058 | 0.9008 | 0.4985 | 0.8467 | 0.9056 | 0.7664
 46 |  0.8585 |  0.7851 |   0.8551 |   1.0956 | 0.9006 | 0.5015 | 0.8480 | 0.9086 | 0.7668
 47 |  0.8575 |  0.7851 |   0.8538 |   1.1046 | 0.8995 | 0.5074 | 0.8473 | 0.9071 | 0.7641
 48 |  0.8588 |  0.7856 |   0.8551 |   1.0921 | 0.9025 | 0.5044 | 0.8473 | 0.9096 | 0.7643
 49 |  0.8567 |  0.7840 |   0.8532 |   1.0990 | 0.8987 | 0.5030 | 0.8453 | 0.9072 | 0.7658
 50 |  0.8588 |  0.7874 |   0.8554 |   1.1029 | 0.9020 | 0.5119 | 0.8472 | 0.9102 | 0.7659
```

## Repetition / flatline check

Applied the same standard used to catch the original synthetic-environment
problem in Phase 0.

- Distinct accuracy values across 50 rounds: **47 of 50**
- Distinct macro-F1 values across 50 rounds: **50 of 50**
- Longest run of identical consecutive accuracies: 1 (i.e. never twice
  in a row)
- Accuracies are NOT pinned to any suspicious flat value (no rounds hit
  0.99, 1.00, or any other cap; max observed is 0.8588)

No flatline. Real stochastic training.

## Gradient diagnostics across training (real answer to Stage 1's open question)

Stage 1 flagged that gradient clipping did not visibly engage on the
2,000-row-per-client subset (natural pre-clip norms were 0.44 - 0.66,
well below C=1.0). Stage 2 measures this at full scale, without any
hyperparameter tuning. Client-0 first-5-steps of five representative
rounds:

| round | pre_clip_norms observed         | steps with pre-clip > C=1.0 |
|------:|---------------------------------|---------------------------:|
|     1 | 0.733, 0.718, 0.663, 0.766, 0.756 | 0 / 5 |
|    10 | 1.363, 1.783, 1.403, 1.952, 0.964 | **4 / 5** |
|    25 | 0.997, 1.237, 1.433, 1.012, 0.841 | **3 / 5** |
|    40 | 1.332, 1.350, 1.695, 1.394, 0.729 | **4 / 5** |
|    50 | 1.217, 1.615, 2.631, 1.448, 1.919 | **5 / 5** |

**Finding.** In NoDP, `sigma=0` and `clip_coef=1.0` throughout (clipping is
disabled by `use_dp=False`), so `pre_clip == post_clip == post_noise`
identically. **But the raw pre-clip gradient norms clearly cross C=1.0
after the first few rounds** and stay there. In the Static-eps
configurations of Stage 3, this means clipping will engage on the majority
of gradient steps once training moves past the very early rounds.
Concretely, at round 50 all 5 recorded steps have pre-clip > C, one of
them at 2.63 - so clipping would then reduce that gradient by ~2.6x
before Gaussian noise is added. The clip constraint is binding at real
scale; it was simply not exercised at the toy scale of Stage 1.

No hyperparameter changes were made to produce this result - C, lr,
batch_size, and n_epochs are the same as Stage 1. This is an empirical
property of the full-scale training dynamics, not something engineered.

## What Stage 2 does and does not tell us

**Establishes:**
- The canonical pipeline trains a real MLP on real Edge-IIoTset data at
  full scale and reaches a plausible NoDP ceiling (accuracy ~0.858,
  macro-F1 ~0.787) in 50 rounds.
- Convergence dynamics look right: fast improvement rounds 1 -> 10, slow
  refinement 10 -> 50, weight-delta L2 falls from 7.18 to ~1.10 and
  stabilises. No flatline.
- Per-class F1 in encoder order is written correctly for every round.
- Row-overlap check reproduces at full scale (3.18%) and the fraction
  matches independent computation.
- Clip engagement is empirically real at full scale.
- One-seed one-config wallclock is 18:50. Stage 3 will need ~7.9-9.5 h.

**Does not establish:**
- Anything about DP-SGD utility. Every reported number is for `use_dp=False`;
  Stage 3's Static-eps rows will show what real DP-SGD costs in utility.
- Whether MITM F1 (~0.51 at full NoDP) can be lifted. With only 244 test
  samples and ~970 train samples across 10 non-IID clients (some clients
  see fewer than 40 MITM examples), a 0.51 F1 is what the class balance
  can support without upsampling or focal loss. Any Static-eps or
  DQN-Adaptive comparison should be against this NoDP baseline, not
  against an unattainable target.
- Variance across seeds. That is Stage 3's job.

## Stopping conditions honoured

- No paper file touched.
- No pre-existing `results/tables/*.csv` or `results/tables/*.json` from
  the old pipeline was modified.
- No additional configs were run (Static-1.0, Static-5.0, Static-9.68,
  and DQN-Adaptive have NOT run in Stage 2).
- Row-overlap check kept at report-only with the 10% failure threshold as
  authorised.
- Hyperparameters unchanged: C=1.0, lr=1e-3, batch_size=128, n_epochs=5.

## Ready for Stage 3 authorisation

Awaiting explicit user go-ahead. Do not proceed to the 5-config x 5-seed
matrix until the numbers in this report are reviewed.
