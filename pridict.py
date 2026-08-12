"""
Cyber Threat Detective Framework - Inference
---------------------------------------------
Loads the trained model and classifies new network traffic records as
Normal, DoS, Probe, R2L, or U2R.
 
Usage:
    python predict.py                 # runs on a couple of built-in sample records
    python predict.py my_traffic.csv  # runs on rows from a CSV (same 41 raw columns,
                                       # no label/difficulty column needed)
"""
 
import sys
import joblib
import numpy as np
import pandas as pd
 
from train_model import COLUMN_NAMES, CATEGORICAL_COLS, MODEL_DIR
 
MODEL_PATH = f"{MODEL_DIR}/threat_detection_model.joblib"
 
# Two example raw records (41 NSL-KDD feature columns, no label) just to
# demonstrate the pipeline end-to-end.
SAMPLE_RECORDS = [
    # A fairly ordinary-looking HTTP session
    {
        "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
        "src_bytes": 215, "dst_bytes": 4000, "land": 0, "wrong_fragment": 0,
        "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 1,
        "num_compromised": 0, "root_shell": 0, "su_attempted": 0, "num_root": 0,
        "num_file_creations": 0, "num_shells": 0, "num_access_files": 0,
        "num_outbound_cmds": 0, "is_host_login": 0, "is_guest_login": 0,
        "count": 1, "srv_count": 1, "serror_rate": 0.0, "srv_serror_rate": 0.0,
        "rerror_rate": 0.0, "srv_rerror_rate": 0.0, "same_srv_rate": 1.0,
        "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0, "dst_host_count": 30,
        "dst_host_srv_count": 30, "dst_host_same_srv_rate": 1.0,
        "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.0,
        "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
        "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
        "dst_host_srv_rerror_rate": 0.0,
    },
    # A burst pattern resembling a SYN-flood / DoS probe
    {
        "duration": 0, "protocol_type": "tcp", "service": "private", "flag": "S0",
        "src_bytes": 0, "dst_bytes": 0, "land": 0, "wrong_fragment": 0,
        "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 0,
        "num_compromised": 0, "root_shell": 0, "su_attempted": 0, "num_root": 0,
        "num_file_creations": 0, "num_shells": 0, "num_access_files": 0,
        "num_outbound_cmds": 0, "is_host_login": 0, "is_guest_login": 0,
        "count": 300, "srv_count": 300, "serror_rate": 1.0, "srv_serror_rate": 1.0,
        "rerror_rate": 0.0, "srv_rerror_rate": 0.0, "same_srv_rate": 1.0,
        "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0, "dst_host_count": 255,
        "dst_host_srv_count": 255, "dst_host_same_srv_rate": 1.0,
        "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.0,
        "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 1.0,
        "dst_host_srv_serror_rate": 1.0, "dst_host_rerror_rate": 0.0,
        "dst_host_srv_rerror_rate": 0.0,
    },
]
 
FEATURE_COLS = [c for c in COLUMN_NAMES if c not in ("label", "difficulty")]
 
 
def load_records(csv_path=None):
    if csv_path:
        df = pd.read_csv(csv_path)
        missing = set(FEATURE_COLS) - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")
        return df[FEATURE_COLS]
    return pd.DataFrame(SAMPLE_RECORDS)[FEATURE_COLS]
 
 
def predict(df):
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    scaler = bundle["scaler"]
    encoders = bundle["encoders"]
    target_encoder = bundle["target_encoder"]
    feature_cols = bundle["feature_cols"]
 
    df = df.copy()
    for col in CATEGORICAL_COLS:
        le = encoders[col]
        df[col] = df[col].astype(str).map(lambda x: x if x in le.classes_ else "unknown")
        df[col] = le.transform(df[col])
 
    X = scaler.transform(df[feature_cols])
    preds = model.predict(X)
    probs = model.predict_proba(X)
 
    labels = target_encoder.inverse_transform(preds)
    confidences = probs.max(axis=1)
    return labels, confidences
 
 
def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else None
    df = load_records(csv_path)
 
    try:
        labels, confidences = predict(df)
    except FileNotFoundError:
        print(f"[!] No trained model found at {MODEL_PATH}. Run `python train_model.py` first.")
        return
 
    print("\nPrediction results:")
    print("-" * 40)
    for i, (label, conf) in enumerate(zip(labels, confidences)):
        flag = "⚠️  THREAT" if label != "Normal" else "✅ Normal"
        print(f"Record {i+1}: {flag} -> {label}  (confidence: {conf:.2%})")
 
 
if __name__ == "__main__":
    main()
 