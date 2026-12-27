# SOP-06: Immutable Audit Log Integrity

## 6.1 Required Log Fields
Every query executed against a pseudonymised cohort must record: `permit_id`, `dataset_version`, `query_hash`, `timestamp_utc`, and `row_count_returned`. Raw query payloads containing free-text patient notes must **not** be logged.

## 6.2 Tamper Evidence
Audit logs are batched every **15 minutes** into SHA-256 Merkle trees and anchored to append-only object storage with Object Lock (`COMPLIANCE` mode) for **10 years**.

## 6.3 Auditor Export
External compliance auditors receive read-only Merkle proof bundles; direct database shell access is never granted.
