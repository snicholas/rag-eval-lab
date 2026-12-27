# POL-04: AI Model Drift & Re-Validation Policy

## 4.1 Continuous Monitoring Thresholds
Production clinical triage models must be evaluated weekly against a stratified holdout benchmark. A drop of more than **3.0 percentage points** in macro-F1 or any increase in false-negative rate above **1.5%** triggers an automatic deployment freeze.

## 4.2 High-Risk Conformity Re-Assessment
Under EU AI Act high-risk obligations, retraining on a new hospital cohort or changing the retrieval corpus chunking strategy requires a full regression re-validation before promoting the model to production.

## 4.3 Fallback Mode
When a deployment freeze is active, the routing layer must revert to the last signed deterministic rule-based checklist (`RULE-FALLBACK-V2`).
