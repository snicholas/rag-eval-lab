# POL-05: Access Permit Expiry & Zero-Trust Sessions

## 5.1 Permit Lifetime
Data access permits issued as signed JWTs are valid for a maximum of **12 hours** for interactive research sessions and **30 minutes** for automated batch compute dispatches.

## 5.2 Offline Revocation & Refresh
Refresh tokens are disabled for external guest researchers. If a user's institutional affiliation changes, the identity provider revokes active permit scopes on the next **5-minute** introspection cycle.

## 5.3 Egress Control
Outbound internet egress from compute containers is blocked by default; only signed registry pulls from the internal mirror (`registry.internal.eu`) are permitted.
