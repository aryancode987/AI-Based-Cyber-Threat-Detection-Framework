import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
 
# --------------------------------------------------------------------------
# 1. CONFIG
# --------------------------------------------------------------------------
DATA_DIR = "data"
TRAIN_PATH = os.path.join(DATA_DIR, "KDDTrain+.txt")
TEST_PATH = os.path.join(DATA_DIR, "KDDTest+.txt")
MODEL_DIR = "saved_model"
RANDOM_STATE = 42
 
# Official NSL-KDD column names (41 features + label + difficulty score)
COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]
 
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]
 
# Maps every raw NSL-KDD attack label to one of 5 broad categories
ATTACK_CATEGORY_MAP = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "mailbomb": "DoS", "processtable": "DoS", "udpstorm": "DoS",
    "apache2": "DoS", "worm": "DoS",
    # Probe
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L (Remote to Local)
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L", "spy": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L",
    # U2R (User to Root)
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}
 
 
# --------------------------------------------------------------------------
# 2. DATA LOADING (with synthetic fallback so the pipeline always runs)
# --------------------------------------------------------------------------
def _generate_synthetic_dataset(n_rows=4000, seed=RANDOM_STATE):
    """Creates a small NSL-KDD-shaped synthetic dataset for demo/testing
    purposes when the real dataset files aren't available."""
    rng = np.random.default_rng(seed)
    protocols = ["tcp", "udp", "icmp"]
    services = ["http", "ftp", "smtp", "domain_u", "private", "telnet"]
    flags = ["SF", "S0", "REJ", "RSTR"]
    labels = list(ATTACK_CATEGORY_MAP.keys())
 
    df = pd.DataFrame({
        "duration": rng.exponential(50, n_rows).round(2),
        "protocol_type": rng.choice(protocols, n_rows),
        "service": rng.choice(services, n_rows),
        "flag": rng.choice(flags, n_rows),
        "src_bytes": rng.integers(0, 50000, n_rows),
        "dst_bytes": rng.integers(0, 50000, n_rows),
    })
    # remaining numeric columns filled with plausible random values
    numeric_cols = [c for c in COLUMN_NAMES if c not in CATEGORICAL_COLS + ["label", "difficulty"] + list(df.columns)]
    for col in numeric_cols:
        df[col] = rng.random(n_rows) * rng.choice([1, 10, 100])
    df["label"] = rng.choice(labels, n_rows, p=_label_weights(labels))
    df["difficulty"] = rng.integers(1, 21, n_rows)
    return df[COLUMN_NAMES]
 
 
def _label_weights(labels):
    # Keep "normal" the most frequent class, like the real dataset
    weights = np.array([5.0 if l == "normal" else 1.0 for l in labels])
    return weights / weights.sum()
 
 
def load_dataset(path):
    if os.path.exists(path):
        df = pd.read_csv(path, names=COLUMN_NAMES)
        print(f"Loaded {path} -> {df.shape[0]} rows")
        return df
    print(f"[!] {path} not found — generating synthetic data instead.")
    return _generate_synthetic_dataset()
 
 
# --------------------------------------------------------------------------
# 3. PREPROCESSING
# --------------------------------------------------------------------------
def preprocess(train_df, test_df):
    train_df = train_df.copy()
    test_df = test_df.copy()
 
    # Map raw attack labels -> broad category, drop the difficulty score
    for df in (train_df, test_df):
        df["category"] = df["label"].str.lower().map(ATTACK_CATEGORY_MAP).fillna("Normal")
        df.drop(columns=["label", "difficulty"], inplace=True, errors="ignore")
 
    # Encode categorical features (fit on train, reuse on test)
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        train_df[col] = le.fit_transform(train_df[col].astype(str))
        # unseen categories in test -> map to a new "unknown" bucket
        test_df[col] = test_df[col].astype(str).map(
            lambda x: x if x in le.classes_ else "unknown"
        )
        le.classes_ = np.append(le.classes_, "unknown")
        test_df[col] = le.transform(test_df[col])
        encoders[col] = le
 
    # Encode target label
    target_encoder = LabelEncoder()
    train_df["category"] = target_encoder.fit_transform(train_df["category"])
    test_df["category"] = target_encoder.transform(test_df["category"])
 
    feature_cols = [c for c in train_df.columns if c != "category"]
 
    X_train, y_train = train_df[feature_cols], train_df["category"]
    X_test, y_test = test_df[feature_cols], test_df["category"]
 
    # Scale numeric features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
 
    return X_train_scaled, y_train, X_test_scaled, y_test, {
        "feature_cols": feature_cols,
        "encoders": encoders,
        "target_encoder": target_encoder,
        "scaler": scaler,
    }
 
 
# --------------------------------------------------------------------------
# 4. MODEL
# --------------------------------------------------------------------------
def build_model():
    # Random Forest: strong baseline for tabular intrusion-detection data,
    # handles mixed feature scales well, and gives feature importances
    # you can show in your report/viva.
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",  # helps with the rare U2R / R2L classes
    )
 
 
# --------------------------------------------------------------------------
# 5. TRAIN + EVALUATE
# --------------------------------------------------------------------------
def evaluate(model, X_test, y_test, target_encoder):
    y_pred = model.predict(X_test)
    class_names = target_encoder.classes_
 
    print("\n" + "=" * 55)
    print("MODEL EVALUATION")
    print("=" * 55)
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"F1-Score : {f1_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
 
    print("\nPer-class report:")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))
 
    print("Confusion matrix (rows = actual, cols = predicted):")
    cm = confusion_matrix(y_test, y_pred)
    print(pd.DataFrame(cm, index=class_names, columns=class_names))
 
    return y_pred
 
 
def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
 
    print("Loading data...")
    train_df = load_dataset(TRAIN_PATH)
    test_df = load_dataset(TEST_PATH)
 
    print("\nPreprocessing...")
    X_train, y_train, X_test, y_test, artifacts = preprocess(train_df, test_df)
 
    print("\nTraining Random Forest model...")
    model = build_model()
    model.fit(X_train, y_train)
 
    evaluate(model, X_test, y_test, artifacts["target_encoder"])
 
    # Show top 10 most important features — useful for your report
    importances = pd.Series(
        model.feature_importances_, index=artifacts["feature_cols"]
    ).sort_values(ascending=False)
    print("\nTop 10 most important features:")
    print(importances.head(10))
 
    # Persist model + preprocessing objects together so inference is reproducible
    joblib.dump({
        "model": model,
        "scaler": artifacts["scaler"],
        "encoders": artifacts["encoders"],
        "target_encoder": artifacts["target_encoder"],
        "feature_cols": artifacts["feature_cols"],
    }, os.path.join(MODEL_DIR, "threat_detection_model.joblib"))
 
    print(f"\nSaved trained model to {MODEL_DIR}/threat_detection_model.joblib")
 
 
if __name__ == "__main__":
    main()