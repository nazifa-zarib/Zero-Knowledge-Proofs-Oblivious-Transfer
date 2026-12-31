# Assignment 3 — ZKP and Oblivious Transfer in Federated ECG Learning

## Overview
This project extends the Assignment 2 MIT-BIH Arrhythmia / lightweight 1D-CNN pipeline. It compares:

1. **Plain FedAvg**
2. **FedAvg + Schnorr Sigma proof**
3. **FedAvg + Schnorr Sigma proof + 1-out-of-N RSA OT**

The simulation uses five non-IID clients, record-wise train/validation/test splitting, the same AAMI-style five ECG classes, and the Assignment 2 model/training settings.

## Protocol design

### Schnorr proof module
Each simulated client owns a Schnorr key pair. For every local model update, the client computes a SHA-256 digest of the candidate state and produces a Schnorr proof of knowledge of its secret key. The challenge includes the update digest, so changing the update after proof generation causes verification to fail. The script also tests a forged digest every client-round and measures the rejection rate.

**Precise security scope:** this is a proof-of-knowledge/authentication and integrity-binding demonstration. It proves knowledge of the client secret key bound to the update digest. It does **not** prove that the update norm is within a bound, that the client trained honestly, or that the update is clinically valid. It does not conceal model-update tensors from the simulated aggregator.

### 1-out-of-N OT module
The server prepares five clipping-policy values. A client privately selects one policy using an RSA-based 1-out-of-N OT exchange and uses the returned value as its local update-clipping radius. The sender does not receive the selected index; the receiver decrypts only the selected payload under the RSA assumption. Transfer duration and estimated wire bytes are recorded.

**Precise security scope:** this is a teaching implementation of textbook RSA OT with AES-GCM-encrypted payloads. It is not a formally audited protocol. Production deployments should use a reviewed OT library/protocol and robust key management.

## Important security assumptions and limitations

- Raw ECG beat arrays remain in each simulated client's local training partition; they are not sent to the server.
- The server receives model updates in plaintext to perform ordinary FedAvg. Therefore this project does **not** provide secure aggregation and does not hide client weights from the aggregator.
- Schnorr verification authenticates update integrity/origin; it does not prove a norm/range constraint or honest training.
- The OT choice is private under the RSA hardness assumption in this simplified protocol; traffic analysis, endpoint compromise, malicious protocol deviations, and side channels are out of scope.
- This is a single-machine simulation, not a distributed deployment.
- Results are educational, not clinical evidence.

## Metrics reported
Accuracy, macro/weighted precision, recall and F1, macro one-vs-rest ROC-AUC, macro PR-AUC, mean proof-generation time, mean verification time, mean OT transfer time, estimated OT bytes, invalid-update test count, rejected invalid updates, and invalid-update rejection rate.

## Reproduction
Use Python 3.10–3.13 where possible (PyTorch/WFDB compatibility may vary by platform).

```bash
python -m pip install -r requirements.txt
python assignment3_ecg_zkp_ot.py
```

The first run downloads the MIT-BIH Arrhythmia Database through WFDB. Keep `ecg_federated_assignment.py` beside `assignment3_ecg_zkp_ot.py`; it contains the preprocessing, record-wise split, CNN, local training and FedAvg utilities reused from Assignment 2.

Outputs are written to `results/`:
- `assignment3_metrics.csv`
- `round_history.json`
- `protocol_overhead.json`
- `accuracy_by_round.png`
- `f1_macro_by_round.png`
- three confusion-matrix PNG files

## Reproducibility notes
The base Assignment 2 script fixes the random seed. Cryptographic nonces and keys are intentionally generated with the operating-system secure random source and therefore differ between runs. Model metrics should be broadly reproducible, while measured cryptographic timings and transcript bytes may vary by machine and run.
