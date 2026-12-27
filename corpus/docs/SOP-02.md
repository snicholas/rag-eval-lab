# SOP-02: Pseudonymisation & Key Rotation

## 2.1 Three-Tier Identifier Separation
Direct patient identifiers must never enter analytics workspaces. Identifiers are split across three isolated tiers: Global Pseudonym (`GP`), Study-Local Pseudonym (`LP`), and Analytics Export Pseudonym (`AP`).

## 2.2 Key Rotation Cadence
HMAC-SHA256 salt keys used for `LP` generation must rotate every **180 days**. Previous key versions are retained in the Hardware Security Module (HSM) in read-only mode to allow longitudinal cohort linkage without re-exposing raw identities.

## 2.3 Emergency Re-Identification
Re-identification is strictly prohibited inside analytics environments and may only be executed by the Trusted Third Party (TTP) upon a documented patient safety alert (`ALERT-CLIN-01`) within **4 hours** of notification.
