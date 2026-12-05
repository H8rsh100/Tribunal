# Threat Model (v1)

## 1. Purpose

The ledger gives a third party evidence that a claim, an analysis plan, and
predictions existed no later than a stated time and were not altered afterward.

## 2. Assets

- Integrity and ordering of registered claims, analysis plans, and logged
  predictions.
- Authenticity of tree heads published by the researcher.

## 3. Actors

- Researcher (the log operator): may want to backdate, delete, or edit entries
  after seeing outcomes.
- Verifier (any third party): wants to check the record independently.
- External attacker: may tamper with stored files or published heads.

## 4. Mechanism

- Append-only Merkle tree following RFC 6962 conventions: leaf hash is
  SHA-256 over a 0x00 prefix plus entry bytes, interior hash is SHA-256 over a
  0x01 prefix plus the two child hashes.
- Entry schema: entry type, claim or plan ID, model hash, data snapshot hash,
  prediction target time (where applicable), payload, sequence number,
  previous tree size.
- Signed tree head: tree size, root hash, timestamp, Ed25519 signature.
- Proofs: inclusion proofs for any entry, consistency proofs between any two
  tree heads.
- External anchoring: each signed tree head is published as a signed git tag
  and timestamped with OpenTimestamps. Heads are written before the
  prediction target time, and before the first corpus run for analysis plans.
- Verifier: a standalone, standard-library-only script that validates
  signatures, inclusion proofs, and consistency proofs, and checks anchors.

## 5. Guarantees (given correct operation and an uncompromised signing key)

- Entries cannot be altered or removed without changing the root, which
  breaks consistency with previously anchored heads.
- An entry is provably present in any tree head that includes it.
- An entry existed no later than the earliest anchor of a head that includes it.

## 6. Non-guarantees

- It does not prove predictions were computed honestly from the declared model
  and data. It proves they were committed.
- It does not prevent a researcher from never registering unfavorable claims.
  Mitigation: claim IDs and the global trial log are published, and the report
  states the registered trial count.
- It does not protect against compromise of the signing key.
- It does not provide a timestamp earlier than the first anchor. Entries made
  between anchors are bounded only by the next anchor.
- A split-view attack (showing different logs to different parties) is
  mitigated only by publishing heads to multiple independent places.

## 7. Operational rules

- Anchor at least once per trading day, before the market opens for the target
  period.
- The signing key is generated offline, never committed, and its public key is
  published in the repository and the report.
- Key rotation, if needed, is itself a logged entry signed by the old key.
- Verifier output is included in the final report.

## 8. Required tests

- Property tests: inclusion and consistency proofs verify for all tree sizes up
  to a declared bound, and fail for any single-bit modification.
- Test vectors from RFC 6962 where applicable.
- Adversarial tests: reordered entries, deleted entries, forked histories, and
  stale heads must each be rejected by the verifier.
