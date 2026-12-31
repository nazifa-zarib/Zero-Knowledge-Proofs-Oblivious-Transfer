"""Quick protocol-only checks; does not download MIT-BIH or train the CNN."""
import hashlib
import json
from assignment3_ecg_zkp_ot import SchnorrUpdateProof, RSAOneOfNTransfer

proof_client = SchnorrUpdateProof()
message_digest = hashlib.sha256(b"example model update").digest()
proof = proof_client.prove(message_digest)
valid_ok = SchnorrUpdateProof.verify(proof_client.public, message_digest, proof)
forged_rejected = not SchnorrUpdateProof.verify(
    proof_client.public, hashlib.sha256(b"tampered update").digest(), proof
)
assert valid_ok and forged_rejected

ot_sender = RSAOneOfNTransfer()
received, transcript = ot_sender.transfer(
    [b"policy-0", b"policy-1", b"policy-2", b"policy-3", b"policy-4"], 3
)
assert received == b"policy-3"
print(json.dumps({
    "valid_schnorr_proof_accepted": valid_ok,
    "tampered_update_proof_rejected": forged_rejected,
    "ot_retrieved_selected_item": received.decode(),
    "ot_choice_count": transcript["choice_count"],
    "ot_estimated_wire_bytes": transcript["wire_bytes_estimate"],
}, indent=2))
