"""Assignment 3: ECG Federated Learning with Schnorr proofs and RSA 1-out-of-N OT.

Educational prototype. See README.md for the exact security scope and limitations.
"""
from __future__ import annotations
import copy, hashlib, json, math, secrets, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric import rsa

import ecg_federated_assignment as base

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
ROUNDS = base.COMMUNICATION_ROUNDS
CLIENTS = base.CLIENT_COUNT
LOCAL_EPOCHS = base.LOCAL_EPOCHS

# A 2048-bit safe-prime subgroup for the Schnorr Sigma proof (educational setup).
# Production systems should use a reviewed library and standardized groups.
_P = int("""FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1\n29024E088A67CC74020BBEA63B139B22514A08798E3404DD\nEF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245\nE485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED\nEE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D\nC2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F\n83655D23DCA3AD961C62F356208552BB9ED529077096966D\n670C354E4ABC9804F1746C08CA237327FFFFFFFFFFFFFFFF""".replace("\n", ""), 16)
_Q = (_P - 1) // 2
_G = 4
_GROUP_WIDTH = (_P.bit_length() + 7) // 8


def _digest_state(state: dict[str, torch.Tensor]) -> bytes:
    h = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(tensor.dtype).encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.numpy().tobytes())
    return h.digest()


class SchnorrUpdateProof:
    """Proof of knowledge of a client secret key, bound to an update digest.

    The proof authenticates/integrity-binds the submitted update. It does NOT
    prove an L2 norm bound or hide the update tensor from the aggregator.
    """
    def __init__(self):
        self.secret = secrets.randbelow(_Q - 1) + 1
        self.public = pow(_G, self.secret, _P)

    def prove(self, update_digest: bytes) -> tuple[int, int]:
        nonce = secrets.randbelow(_Q - 1) + 1
        commitment = pow(_G, nonce, _P)
        challenge = int.from_bytes(hashlib.sha256(
            commitment.to_bytes(_GROUP_WIDTH, 'big') + self.public.to_bytes(_GROUP_WIDTH, 'big') + update_digest
        ).digest(), 'big') % _Q
        response = (nonce + challenge * self.secret) % _Q
        return commitment, response

    @staticmethod
    def verify(public: int, update_digest: bytes, proof: tuple[int, int]) -> bool:
        commitment, response = proof
        challenge = int.from_bytes(hashlib.sha256(
            commitment.to_bytes(_GROUP_WIDTH, 'big') + public.to_bytes(_GROUP_WIDTH, 'big') + update_digest
        ).digest(), 'big') % _Q
        return pow(_G, response, _P) == (commitment * pow(public, challenge, _P)) % _P


def _xor_bytes(left: bytes, right: bytes) -> bytes:
    return bytes(a ^ b for a, b in zip(left, right))


class RSAOneOfNTransfer:
    """Textbook RSA-based 1-out-of-N OT with AES-GCM payload protection.

    Receiver chooses one item; sender forms one encrypted payload per item.
    Receiver can derive only the chosen RSA root under the RSA assumption.
    This is a teaching protocol, not a substitute for audited OT libraries.
    """
    def __init__(self, bits: int = 2048):
        self.private_key = rsa.generate_private_key(public_exponent=65537, key_size=bits)
        nums = self.private_key.private_numbers()
        self.n, self.e, self.d = nums.public_numbers.n, nums.public_numbers.e, nums.d
        self.width = (self.n.bit_length() + 7) // 8

    def transfer(self, choices: list[bytes], selected_index: int) -> tuple[bytes, dict[str, Any]]:
        if not choices or not 0 <= selected_index < len(choices):
            raise ValueError('Invalid OT choice index or empty choice list.')
        v_values = [secrets.randbelow(self.n - 1) + 1 for _ in choices]
        receiver_secret = secrets.randbelow(self.n - 2) + 2
        x_value = (v_values[selected_index] + pow(receiver_secret, self.e, self.n)) % self.n
        ciphertexts, nonces = [], []
        for item_index, item in enumerate(choices):
            root = pow((x_value - v_values[item_index]) % self.n, self.d, self.n)
            key = hashlib.sha256(root.to_bytes(self.width, 'big')).digest()
            nonce = secrets.token_bytes(12)
            ciphertexts.append(AESGCM(key).encrypt(nonce, item, None))
            nonces.append(nonce)
        recovered_root = receiver_secret
        recovered_key = hashlib.sha256(recovered_root.to_bytes(self.width, 'big')).digest()
        selected = AESGCM(recovered_key).decrypt(nonces[selected_index], ciphertexts[selected_index], None)
        wire_bytes = sum(len(c) for c in ciphertexts) + sum(len(n) for n in nonces) + self.width * (len(choices) + 1)
        transcript = {
            'choice_count': len(choices), 'selected_index_private_to_receiver': True,
            'ciphertext_count': len(ciphertexts), 'wire_bytes_estimate': wire_bytes,
            'sender_received_index': False, 'receiver_decrypts_unselected': False,
        }
        return selected, transcript


def _clone_state(model: torch.nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _clip_state_delta(global_state: dict, local_state: dict, radius: float) -> dict:
    delta, sq_norm = {}, 0.0
    for key, global_value in global_state.items():
        local_value = local_state[key]
        if torch.is_floating_point(global_value):
            difference = local_value - global_value
            delta[key] = difference
            sq_norm += float(torch.sum(difference.detach().cpu() ** 2))
        else:
            delta[key] = torch.zeros_like(global_value)
    norm = math.sqrt(sq_norm)
    factor = min(1.0, radius / (norm + 1e-12))
    clipped = {}
    for key, difference in delta.items():
        clipped[key] = difference * factor if torch.is_floating_point(difference) else difference
    return clipped


def _aggregate_deltas(global_state: dict, deltas: list[dict], counts: list[int]) -> dict:
    total = sum(counts)
    result = copy.deepcopy(global_state)
    for key, base_value in global_state.items():
        if torch.is_floating_point(base_value):
            combined = torch.zeros_like(base_value)
            for delta, count in zip(deltas, counts):
                combined += delta[key] * (count / total)
            result[key] = base_value + combined
    return result


def _train_client(global_model, x, y, train_ids, device):
    local_model = base.ECGConvNet().to(device)
    local_model.load_state_dict(global_model.state_dict())
    base.train_local_model(local_model, x[train_ids], y[train_ids], device, epochs=LOCAL_EPOCHS)
    return _clone_state(local_model), len(train_ids)


def _metrics_for(model, test_x, test_y, device):
    raw = base.evaluate_model(model, test_x, test_y, device)
    return {k: v for k, v in raw.items() if k not in {'predictions', 'probabilities'}}


def run_configuration(label, use_zkp, use_ot, train_x, train_y, client_splits, test_x, test_y, device):
    model = base.ECGConvNet().to(device)
    proof_generation, proof_verification, ot_seconds, ot_bytes = [], [], [], []
    invalid_seen = invalid_rejected = 0
    history = []
    # The server offers clipping-policy radii. A client privately obtains one via OT.
    policy_options = [b'0.75', b'1.00', b'1.25', b'1.50', b'2.00']
    rsa_ot = RSAOneOfNTransfer() if use_ot else None
    client_keys = [SchnorrUpdateProof() for _ in range(CLIENTS)] if use_zkp else []

    for round_id in range(1, ROUNDS + 1):
        global_state = _clone_state(model)
        accepted_deltas, accepted_counts = [], []
        for client_id, (train_ids, _val_ids) in enumerate(client_splits):
            if len(train_ids) == 0:
                continue
            local_state, sample_count = _train_client(model, train_x, train_y, train_ids, device)
            clipping_radius = float('inf')  # no clipping in Plain FedAvg / ZKP-only baseline
            if use_ot:
                choice = (client_id + round_id - 1) % len(policy_options)
                started = time.perf_counter()
                chosen_policy, transcript = rsa_ot.transfer(policy_options, choice)
                ot_seconds.append(time.perf_counter() - started)
                ot_bytes.append(transcript['wire_bytes_estimate'])
                clipping_radius = float(chosen_policy.decode())
            clipped_delta = _clip_state_delta(global_state, local_state, clipping_radius)
            candidate_state = {}
            for key, value in global_state.items():
                candidate_state[key] = value + clipped_delta[key] if torch.is_floating_point(value) else value
            if use_zkp:
                digest = _digest_state(candidate_state)
                started = time.perf_counter()
                proof = client_keys[client_id].prove(digest)
                proof_generation.append(time.perf_counter() - started)
                # Test one forged proof per round; the forged update must not be accepted.
                forged_digest = hashlib.sha256(digest + b'forged').digest()
                invalid_seen += 1
                if not SchnorrUpdateProof.verify(client_keys[client_id].public, forged_digest, proof):
                    invalid_rejected += 1
                started = time.perf_counter()
                accepted = SchnorrUpdateProof.verify(client_keys[client_id].public, digest, proof)
                proof_verification.append(time.perf_counter() - started)
                if not accepted:
                    continue
            accepted_deltas.append(clipped_delta)
            accepted_counts.append(sample_count)
        if not accepted_deltas:
            raise RuntimeError('No valid client updates were accepted.')
        model.load_state_dict(_aggregate_deltas(global_state, accepted_deltas, accepted_counts))
        measured = _metrics_for(model, test_x, test_y, device)
        history.append({'round': round_id, **measured})
        print(f'{label:22s} round {round_id:02d}/{ROUNDS} | acc={measured["accuracy"]:.4f} | macro-F1={measured["f1_macro"]:.4f}')

    final = _metrics_for(model, test_x, test_y, device)
    overhead = {
        'zkp_proof_generation_ms_mean': float(np.mean(proof_generation) * 1000) if proof_generation else 0.0,
        'zkp_verification_ms_mean': float(np.mean(proof_verification) * 1000) if proof_verification else 0.0,
        'ot_transfer_ms_mean': float(np.mean(ot_seconds) * 1000) if ot_seconds else 0.0,
        'ot_wire_bytes_mean': float(np.mean(ot_bytes)) if ot_bytes else 0.0,
        'invalid_updates_tested': invalid_seen,
        'invalid_updates_rejected': invalid_rejected,
        'invalid_update_rejection_rate': float(invalid_rejected / invalid_seen) if invalid_seen else 0.0,
    }
    return model, history, {**final, **overhead}


def save_confusion(label, model, x, y, device):
    result = base.evaluate_model(model, x, y, device)
    matrix = base.confusion_matrix(y, result['predictions'], labels=np.arange(base.NUMBER_OF_CLASSES))
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=base.CLASS_NAMES).plot(ax=ax, cmap='Blues', values_format='d', colorbar=False)
    ax.set_title(f'{label} — Confusion Matrix')
    fig.tight_layout(); fig.savefig(OUT / f'{label.lower().replace(" + ", "_").replace(" ", "_")}_confusion_matrix.png', dpi=180); plt.close(fig)


def main():
    base.set_random_seed()
    device = base.choose_device()
    print('Assignment 3 | MIT-BIH ECG | 1D-CNN | 5-client FedAvg')
    all_x, all_y, groups = base.load_mitbih_beats()
    split = base.group_train_validation_test_split(all_x, all_y, groups)
    train_x, train_y = split['train_x'], split['train_y']
    test_x, test_y = split['test_x'], split['test_y']
    client_ids = base.make_non_iid_clients(train_y, CLIENTS, base.DIRICHLET_ALPHA)
    client_splits = base.split_client_train_validation(client_ids, train_y)
    base.print_client_distribution(client_splits, train_y, 'Assignment 3 Non-IID')

    configs = [
        ('Plain FedAvg', False, False),
        ('FedAvg + ZKP', True, False),
        ('FedAvg + ZKP + OT', True, True),
    ]
    rows, histories = {}, {}
    for name, zkp, ot in configs:
        print(f'\nStarting {name} ...')
        model, histories[name], rows[name] = run_configuration(
            name, zkp, ot, train_x, train_y, client_splits, test_x, test_y, device
        )
        save_confusion(name, model, test_x, test_y, device)

    pd.DataFrame(rows).T.to_csv(OUT / 'assignment3_metrics.csv')
    (OUT / 'round_history.json').write_text(json.dumps(histories, indent=2))
    with (OUT / 'protocol_overhead.json').open('w') as handle:
        json.dump({name: {k: v for k, v in values.items() if 'ms_' in k or 'ot_' in k or 'invalid_' in k}
                   for name, values in rows.items()}, handle, indent=2)
    for metric, title in [('accuracy', 'Test Accuracy by Communication Round'), ('f1_macro', 'Macro F1 by Communication Round')]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, values in histories.items():
            ax.plot([v['round'] for v in values], [v[metric] for v in values], marker='o', label=name)
        ax.set_xlabel('Communication round'); ax.set_ylabel(metric.replace('_', ' ').title()); ax.set_title(title)
        ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(OUT / f'{metric}_by_round.png', dpi=180); plt.close(fig)
    print('\nCompleted. Outputs saved in:', OUT.resolve())
    print('Security note: see README.md; this prototype does not provide secure aggregation or hide updates from the aggregator.')

if __name__ == '__main__':
    main()
