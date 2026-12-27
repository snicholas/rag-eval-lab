# SOP-03: Security Incident Escalation & Notification SLA

## 3.1 Severity Classification
Any unauthorized access attempt against a Secure Processing Environment (SPE) involving pseudonymised health records is classified as **Severity 1 (SEV-1)**.

## 3.2 Mandatory Notification Windows
- **Internal Security Team:** Escalate within **1 hour** of detection.
- **Supervisory Authority (GDPR Art. 33):** Initial breach notification must be filed within **72 hours** of awareness.
- **Data Controller:** Preliminary impact summary due within **24 hours** (note: this is stricter than the 72-hour regulatory window).

## 3.3 Evidence Preservation
Volatile container logs and network flow records must be snapshotted to WORM storage before pod termination.
