# Cyber Threat Detective Framework

A machine learning pipeline that classifies network traffic records as **Normal** or as one of four attack categories — **DoS**, **Probe**, **R2L** (Remote-to-Local), or **U2R** (User-to-Root) — using the NSL-KDD intrusion detection dataset and a Random Forest classifier.

## Project Structure

```
cyber/
├── data/
│   ├── KDDTrain+.txt          # NSL-KDD training set
│   └── KDDTest+.txt           # NSL-KDD test set
├── saved_model/
│   └── threat_detection_model.joblib   # trained model + preprocessing objects
├── train_model.py             # loads data, preprocesses, trains, evaluates, saves model
├── pridict.py                 # loads the saved model and classifies new records
└── training_output.txt        # (log file for training runs)
```

## How It Works

1. **Data loading** — Reads the 41-feature NSL-KDD records (`KDDTrain+.txt` / `KDDTest+.txt`). If the files aren't found, a synthetic dataset of the same shape is generated automatically so the pipeline still runs end-to-end for testing/demo purposes.
2. **Label mapping** — The ~35 raw attack labels (e.g. `neptune`, `satan`, `buffer_overflow`) are collapsed into 5 broad categories: `Normal`, `DoS`, `Probe`, `R2L`, `U2R`.
3. **Preprocessing** — Categorical features (`protocol_type`, `service`, `flag`) are label-encoded; unseen categories in the test set fall back to an `unknown` bucket. Numeric features are standardized with `StandardScaler`.
4. **Model** — A `RandomForestClassifier` (200 trees, max depth 20, `class_weight="balanced"` to help with rare U2R/R2L classes).
5. **Evaluation** — Prints accuracy, precision, recall, F1, a full per-class classification report, a confusion matrix, and the top 10 most important features.
6. **Persistence** — The trained model, scaler, encoders, and feature list are bundled together into `saved_model/threat_detection_model.joblib` so inference is fully reproducible.

## Requirements

```
python >= 3.9
pandas
numpy
scikit-learn
joblib
```

Install with:
```bash
pip install pandas numpy scikit-learn joblib
```

## Usage

### 1. Train the model
```bash
cd cyber
python train_model.py
```
This trains on `data/KDDTrain+.txt`, evaluates on `data/KDDTest+.txt`, prints metrics to the console, and saves the model to `saved_model/threat_detection_model.joblib`.

### 2. Run predictions
```bash
python pridict.py                 # classifies 2 built-in sample records
python pridict.py my_traffic.csv  # classifies rows from your own CSV
```
A custom CSV must contain the same 41 raw NSL-KDD feature columns (no `label` or `difficulty` column required). Output shows each record's predicted category and the model's confidence:

```
Prediction results:
----------------------------------------
Record 1: ✅ Normal   -> Normal   (confidence: 98.50%)
Record 2: ⚠️  THREAT  -> DoS      (confidence: 99.10%)
```

> **Note:** The prediction script is named `pridict.py` (as shipped). Rename it to `predict.py` if you'd prefer conventional spelling — just make sure any commands you run reference the correct filename.

## Attack Categories

| Category | Description | Example raw labels |
|---|---|---|
| Normal | Legitimate traffic | `normal` |
| DoS | Denial of Service | `neptune`, `smurf`, `back`, `teardrop` |
| Probe | Surveillance / port scanning | `satan`, `ipsweep`, `nmap`, `portsweep` |
| R2L | Remote-to-Local unauthorized access | `guess_passwd`, `ftp_write`, `warezmaster` |
| U2R | User-to-Root privilege escalation | `buffer_overflow`, `rootkit`, `perl` |

## Notes

- The dataset (NSL-KDD) is a well-known benchmark for intrusion detection research and is publicly available.
- If you retrain with different data, delete the old `saved_model/threat_detection_model.joblib` first — `pridict.py` always loads whatever file is at that path.
