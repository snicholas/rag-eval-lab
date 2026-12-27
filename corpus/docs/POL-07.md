# POL-07: Participant Consent Withdrawal Workflow

## 7.1 Propagation SLA
When a participant withdraws consent through the patient portal, downstream analytics indices and vector stores must exclude their records within **48 hours**.

## 7.2 Aggregated Statistics Exception
Previously published, k-anonymous aggregate counts (minimum cell size **k >= 10**) do not need to be retracted, provided no individual-level embeddings or row identifiers remain searchable.

## 7.3 Verification Receipt
Upon completion of index pruning, the orchestrator emits a signed `WITHDRAWAL-ACK` event to the governance ledger.
