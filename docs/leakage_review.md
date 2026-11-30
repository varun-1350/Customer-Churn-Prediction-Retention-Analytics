
# ChurnIQ - Data Leakage Review

## Objective

Ensure that every model feature is available at the
time the churn prediction is made.

## IBM Telco

Review:

- customerID: Identifier, exclude from model.
- Churn: Target, never use as input.
- Churn-related post-outcome information:
  Investigate before feature selection.
- tenure and billing variables:
  Confirm their observation timing.

## Cell2Cell

Review all columns for:

- Retention campaign outcomes
- Cancellation status
- Post-prediction account activity
- Future billing information
- Features derived from churn labels
- Customer identifiers

## Rules

1. Target variables must never enter X.
2. Customer identifiers must not be predictive features.
3. Post-outcome variables must be excluded.
4. Preprocessing must be fitted only on training data.
5. Train/test splitting must happen before
   model-dependent imputation or scaling.
6. Document every excluded feature and reason.

## Status

Pending manual feature-level review.
