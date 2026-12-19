# D4 — Two data regimes, never mixed in an unlabelled column

**Status:** pre-registered.

## The two regimes

**85% regime.** Each client trains on 85% of its shard. The union of the held-out
15% forms a validation shard of 18,912 rows, used for *all* configuration
selection, so no selection decision touches the test set. The holdout is drawn
inside the unchanged Dirichlet partition and is stratified by class within each
client, so client membership is identical to the other regime.

**100% regime.** Each client trains on its full shard. Used for the attribution
decomposition, so those numbers are not penalised by the holdout.

They differ by one to two utility points, which is large enough to matter and
small enough to be missed. **Every table states which regime it reports.** Mixing
them in one unlabelled column would manufacture or hide a one-to-two point effect.

## Why 15% and not 10%

MITM is 0.77% of the pool. A 10% holdout leaves about 97 MITM rows in the
validation shard, which is too few for a per-class F1 to be stable. 15% is the
smallest fraction that gives the rare class a usable count while leaving the
partition itself untouched.

## The bridge between the regimes

Every run in the 85% regime scores **the same global model** on both the
validation shard and the test set, every round. Comparing two scorings of one
model isolates the scoring set from the data volume: the model and its training
data are identical between them, so any difference is the scoring set alone.

## The audit this made possible

Earlier configuration decisions were ranked on the test set, which risks fitting
the choice to the split. That was checked directly rather than assumed: 64
configuration cells were re-ranked with each trained model scored on both sets.

| quantity | value |
|---|---|
| Spearman rho (validation vs test macro-F1) | 0.9968 (p = 9.9e-70) |
| Kendall tau | 0.9653 |
| mean(validation - test) | -0.0002 |
| privacy levels where the arg max over `C` agrees | 4 of 4 |

The selection was not optimistic. This is reported as a result in the paper
because the audit is cheap, is almost never performed, and a negative outcome
would have invalidated the study.

Validation scores sit marginally below test scores, which is expected: the
validation shard is smaller (18,912 against 31,563 rows) and has a 4.06%
feature-vector collision rate with the training shards against 3.16% for test.
