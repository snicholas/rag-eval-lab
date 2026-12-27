# SOP-08: Subprocessor Onboarding & Data Residency

## 8.1 Geographic Residency Constraint
Primary health record storage and vector embeddings must remain strictly within **EU/EEA** regions. Non-EU subprocessors are disallowed unless an explicit adequacy decision and supplementary encryption-in-use controls are approved by the DPO.

## 8.2 Pre-Onboarding Security Gate
Before any new compute subprocessor is enabled, infrastructure teams must complete:
1. Penetration test remediation verification (no open `Critical` or `High` CVEs older than **14 days**).
2. Confirmation of customer-managed KMS keys (`CMK-EU`) with zero vendor plaintext access.

## 8.3 Annual Re-Certification
Subprocessor compliance posture is re-audited every **12 months**.
