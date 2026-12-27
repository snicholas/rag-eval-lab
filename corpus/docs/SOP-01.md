# SOP-01: Clinical Dataset Retention & Archival

## 1.1 Standard Retention Window
Active clinical study datasets stored in primary object storage must be retained for **15 years** following formal study closeout.

## 1.2 Early Purge Exception
Temporary staging extracts derived from raw DICOM imaging may be purged after **90 days** once checksums are verified in the immutable archive, **except** when a regulatory hold (`HOLD-REG`) is active on the study identifier.

## 1.3 Destruction Sign-Off
Permanent deletion requires dual cryptographic approval from both the Data Protection Officer (DPO) and the Principal Investigator.
