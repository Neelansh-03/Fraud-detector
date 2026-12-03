# Model card: UPI fraud detector

## Model

- **What:** LightGBM gradient-boosted trees (300 trees, learning rate 0.02, 127 leaves, at least
  200 rows per leaf, subsample 0.85, column sample 0.8, L2 penalty 10), class weights for the
  imbalance, then Platt calibration so the score is a fraud probability.
- **Version:** run `23e3d61268c04f199628535ad6938e02` (identical to the earlier final run
  `f38bf10e...`), saved with its config, metrics and thresholds.
- **Decisions:** block at score >= 0.1988, review at >= 0.0274, otherwise allow.
- **Explanations:** the top three SHAP reasons for each blocked or reviewed payment, in words.

## Intended use

- A teaching and portfolio project: the scoring core of a payment-fraud system, showing how such a
  model is built, chosen, explained, served and monitored.
- **Not for real payment decisions.** It was trained on simulated data only, has few signals, and
  its costs are example values.

## Data

- **PaySim**, a synthetic mobile-money simulator (Kaggle): 6,362,620 transactions over 743 hourly
  steps, 8,213 frauds (0.13%). Fraud occurs only in TRANSFER and CASH_OUT. **Not real UPI data.**
- Split by time, never at random: train steps 1-336, validation 337-384 (calibration 337-360,
  thresholds 361-384), test 385-408 (scored once, in phase 8), live 409-720 for monitoring.
  Step 721 onward is left out: its 272 rows are all fraud, a simulator artefact.
- Inputs: only what is known before the payment: step, type, amount, sender, sender's balance
  before, payee. Balances after the payment are never used.

## Features

Amount (and its log), type, share of the sender's balance sent (capped at 1.0, with a flag for a
zero balance), whether the amount covers the whole balance, how many earlier payments the payee
received, and how many new senders paid the payee in the previous 24 steps. Payee counts use
strictly earlier steps only.

## Performance

**Test set** (steps 385-408, 425,766 payments, 320 frauds, base rate 0.075%), scored once:

| Measure | Value |
|---|---|
| PR-AUC (95% bootstrap range) | 0.359 (0.308-0.414) |
| PR-AUC by type | CASH_OUT 0.449, TRANSFER 0.195 |
| Recall at 90% precision | 0.25 |
| Blocked | 67 payments, all fraud (precision 1.00) |
| Reviewed | 1,999 payments: 125 fraud, 1,874 normal |
| Frauds flagged (blocked or reviewed) | 60% (192 of 320); TRANSFER 76%, CASH_OUT 44% |
| Missed frauds | 128 |
| Cost | 61.3 million, against 636.9 million for allowing everything |
| Simulator's rule on the same rows | 1 fraud caught, cost 632.0 million |
| Calibration | 260 frauds expected, 320 real; Brier score 0.00064 |
| Latency of `predict()` | 12.7 ms median, 16.2 ms 95th percentile (1,000 test rows) |

Validation (steps 361-384, where the thresholds were picked): PR-AUC 0.276, 59.5% of frauds
flagged, cost 36.4 million. Test PR-AUC is higher than validation; the bootstrap ranges are wide
because there are few frauds, so the difference is not evidence of a better model.

## Monitoring

- Live steps 409-720 were replayed through the API. Input drift (PSI) was stable for every feature
  except `payee_new_senders` (2.15, alert): live traffic is about ten times thinner, so payees
  rarely get several new senders a day.
- The live fraud rate rose to 0.92% against 0.08% in training. Input drift does not show this;
  labelled daily results do. Daily PR-AUC 0.35-0.80.
- A challenger retrained on newer steps ranked about the same (PR-AUC 0.548 against 0.543 on steps
  649-720) and cost more under its own thresholds, so it was not promoted.

## Known weaknesses

- **Synthetic artefacts.** In PaySim almost every fraud sends exactly the sender's whole balance
  (383 of 387 sampled frauds; no normal TRANSFER or CASH_OUT does). The share feature is capped so
  this exact value cannot be used, but the remaining signal is still simulator behaviour. Hour of
  day and balances after the payment would score far higher for the same reason and are excluded.
- **Large amounts.** Every blocked payment so far was fraud. They are large CASH_OUTs that empty
  the account, possibly another artefact; not investigated.
- **Review capacity.** Thresholds were tuned when fraud was 0.08%. At about 1% fraud in later
  steps the same thresholds flagged 1.56% of payments, three times the review limit the costs
  assume, while a challenger tuned at that limit missed most frauds. Thresholds must be re-tuned
  when the fraud rate changes; this is not automated.
- **History gap.** Served payee history comes from settled payments reported to `POST /history`.
  The test steps were never reported in monitoring, so payee counts just after them are slightly
  low. On the public API, history is off and counts stop at the model's training data.
- **Few signals.** No device, location, account age, or network features, which real systems use.
- **Example costs.** Missed fraud = its amount, false block = 500, review = 50. Real costs differ.
- **Labels.** Here they are known at once; in a bank they arrive weeks later, so monitoring of
  accuracy always lags.

## Ethical considerations

Blocking a payment harms an honest customer; missing a fraud harms the victim. The model only
recommends: blocks and reviews should go to people who can reverse them. Real data would need
checks for unfair treatment of groups of customers, which synthetic data cannot provide.
