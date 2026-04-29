"""
SmartDesk — SageMaker Training & Deployment Script
====================================================
Run this in a SageMaker Notebook Instance (ml.t3.medium is fine).

What this script does:
  1. Generates a synthetic IT ticket dataset (500 labelled tickets)
  2. Extracts the same feature vector your Lambda builds
  3. Trains a Random Forest classifier (sklearn)
  4. Evaluates accuracy + prints classification report
  5. Saves the model as model.tar.gz in S3
  6. Deploys a real-time SageMaker endpoint named "smartdesk-rf-endpoint"

After this runs, your Lambda's SageMaker call will succeed.
"""

import boto3
import sagemaker
import pandas as pd
import numpy as np
import json
import os
import tarfile
import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

# ── Config ───────────────────────────────────────────────────────────────────
ENDPOINT_NAME   = "smartdesk-rf-endpoint"
MODEL_LOCAL_DIR = "/tmp/smartdesk_model"
MODEL_FILE      = "model.pkl"
LABEL_FILE      = "label_encoder.pkl"

# Get SageMaker session + S3 bucket
sess        = sagemaker.Session()
BUCKET      = sess.default_bucket()          # SageMaker creates this automatically
PREFIX      = "smartdesk/model"
REGION      = boto3.Session().region_name

print(f"Region  : {REGION}")
print(f"Bucket  : {BUCKET}")
print(f"Endpoint: {ENDPOINT_NAME}")


# ════════════════════════════════════════════════════════════════════════════
#  STEP 1 — Generate Synthetic Training Dataset
# ════════════════════════════════════════════════════════════════════════════

print("\n[1/5] Generating synthetic training dataset...")

# Each entry simulates a Comprehend + feature-builder output from Lambda
# These match EXACTLY the features your Lambda sends to SageMaker

FEATURE_COLUMNS = [
    "kw_network", "kw_hardware", "kw_software", "kw_security", "kw_access",
    "urgency_hits", "desc_len_bucket",
    "positive", "negative", "neutral", "mixed",
    "entity_count", "user_priority_hint"
]

# Category → typical feature profile
PROFILES = {
    "Network": {
        "kw_network": (2, 4), "kw_hardware": (0, 1), "kw_software": (0, 2),
        "kw_security": (0, 1), "kw_access": (0, 1),
        "negative": (0.5, 0.95), "positive": (0.01, 0.1),
    },
    "Hardware": {
        "kw_network": (0, 1), "kw_hardware": (2, 5), "kw_software": (0, 1),
        "kw_security": (0, 0), "kw_access": (0, 0),
        "negative": (0.3, 0.75), "positive": (0.05, 0.2),
    },
    "Software": {
        "kw_network": (0, 1), "kw_hardware": (0, 1), "kw_software": (3, 6),
        "kw_security": (0, 1), "kw_access": (0, 1),
        "negative": (0.4, 0.85), "positive": (0.02, 0.15),
    },
    "Security": {
        "kw_network": (0, 1), "kw_hardware": (0, 0), "kw_software": (0, 1),
        "kw_security": (2, 5), "kw_access": (1, 3),
        "negative": (0.6, 0.98), "positive": (0.01, 0.05),
    },
    "Access & IAM": {
        "kw_network": (0, 1), "kw_hardware": (0, 0), "kw_software": (0, 2),
        "kw_security": (0, 2), "kw_access": (2, 4),
        "negative": (0.35, 0.8), "positive": (0.02, 0.15),
    },
    "General IT": {
        "kw_network": (0, 1), "kw_hardware": (0, 1), "kw_software": (0, 2),
        "kw_security": (0, 0), "kw_access": (0, 1),
        "negative": (0.2, 0.6), "positive": (0.1, 0.4),
    },
}

# Priority per category + urgency logic
def derive_priority(category, urgency_hits, negative_score):
    if category == "Security":
        return "P1" if urgency_hits >= 1 or negative_score > 0.85 else "P2"
    if urgency_hits >= 3 or negative_score > 0.92:
        return "P1"
    if urgency_hits >= 1 or negative_score > 0.70:
        return "P2"
    if negative_score > 0.40:
        return "P3"
    return "P4"

np.random.seed(42)
rows = []
SAMPLES_PER_CATEGORY = 85  # 85 × 6 = 510 total samples

for category, profile in PROFILES.items():
    for _ in range(SAMPLES_PER_CATEGORY):
        def rand_range(key, default=(0, 1)):
            lo, hi = profile.get(key, default)
            if isinstance(lo, float):
                return round(np.random.uniform(lo, hi), 4)
            return int(np.random.randint(lo, hi + 1))

        kw_net  = rand_range("kw_network",  (0, 1))
        kw_hw   = rand_range("kw_hardware", (0, 1))
        kw_sw   = rand_range("kw_software", (0, 2))
        kw_sec  = rand_range("kw_security", (0, 1))
        kw_acc  = rand_range("kw_access",   (0, 1))

        urgency   = int(np.random.randint(0, 4))
        desc_len  = int(np.random.randint(0, 3))

        neg  = rand_range("negative", (0.3, 0.7))
        pos  = rand_range("positive", (0.01, 0.2))
        remaining = round(1.0 - neg - pos, 4)
        neu  = round(remaining * np.random.uniform(0.6, 0.9), 4)
        mix  = round(max(0, remaining - neu), 4)

        entities = int(np.random.randint(0, 5))
        user_p   = int(np.random.randint(1, 5))

        priority = derive_priority(category, urgency, neg)

        rows.append([
            kw_net, kw_hw, kw_sw, kw_sec, kw_acc,
            urgency, desc_len,
            pos, neg, neu, mix,
            entities, user_p,
            category, priority
        ])

df = pd.DataFrame(rows, columns=FEATURE_COLUMNS + ["category", "priority"])
print(f"  Dataset shape : {df.shape}")
print(f"  Category dist :\n{df['category'].value_counts().to_string()}")
print(f"  Priority dist :\n{df['priority'].value_counts().to_string()}")


# ════════════════════════════════════════════════════════════════════════════
#  STEP 2 — Train Random Forest Classifier
# ════════════════════════════════════════════════════════════════════════════

print("\n[2/5] Training Random Forest classifier...")

X = df[FEATURE_COLUMNS].values
y = df["category"].values

# Encode string labels → integers
le = LabelEncoder()
y_enc = le.fit_transform(y)

print(f"  Classes: {list(le.classes_)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

rf = RandomForestClassifier(
    n_estimators=200,       # 200 trees — good accuracy without overfitting
    max_depth=12,           # limit depth to avoid overfitting on small dataset
    min_samples_split=4,
    min_samples_leaf=2,
    class_weight="balanced",# handles any slight class imbalance
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)
print("  Training complete.")


# ════════════════════════════════════════════════════════════════════════════
#  STEP 3 — Evaluate
# ════════════════════════════════════════════════════════════════════════════

print("\n[3/5] Evaluating model...")

y_pred = rf.predict(X_test)
acc    = accuracy_score(y_test, y_pred)

print(f"\n  Accuracy: {acc*100:.1f}%\n")
print(classification_report(
    y_test, y_pred,
    target_names=le.classes_
))

# Feature importances
importances = sorted(
    zip(FEATURE_COLUMNS, rf.feature_importances_),
    key=lambda x: x[1], reverse=True
)
print("  Top 5 most important features:")
for feat, imp in importances[:5]:
    bar = "█" * int(imp * 50)
    print(f"    {feat:<25} {bar} {imp:.3f}")


# ════════════════════════════════════════════════════════════════════════════
#  STEP 4 — Package model for SageMaker
# ════════════════════════════════════════════════════════════════════════════

print("\n[4/5] Packaging and uploading model to S3...")

os.makedirs(MODEL_LOCAL_DIR, exist_ok=True)

# Save model + label encoder
with open(f"{MODEL_LOCAL_DIR}/{MODEL_FILE}", "wb") as f:
    pickle.dump(rf, f)

with open(f"{MODEL_LOCAL_DIR}/{LABEL_FILE}", "wb") as f:
    pickle.dump(le, f)

# Write inference script — SageMaker calls this to serve predictions
inference_script = '''
import pickle, json, os, numpy as np

MODEL_FILE = "model.pkl"
LABEL_FILE = "label_encoder.pkl"

def model_fn(model_dir):
    with open(os.path.join(model_dir, MODEL_FILE), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(model_dir, LABEL_FILE), "rb") as f:
        le = pickle.load(f)
    return {"model": model, "le": le}

def input_fn(request_body, content_type):
    # Accepts CSV row: "1,0,4,1,0,2,0,0.0002,0.9959,0.0037,0.0003,3,2"
    values = [float(x) for x in request_body.strip().split(",")]
    return [values]

def predict_fn(input_data, model_artifacts):
    model = model_artifacts["model"]
    le    = model_artifacts["le"]
    proba = model.predict_proba(input_data)[0]
    idx   = int(np.argmax(proba))
    label = le.inverse_transform([idx])[0]
    score = float(proba[idx])
    return {"predictions": [{"label": label, "score": score}]}

def output_fn(prediction, accept):
    return json.dumps(prediction), "application/json"
'''

with open(f"{MODEL_LOCAL_DIR}/inference.py", "w") as f:
    f.write(inference_script)

# Tar everything up: model.tar.gz
tar_path = "/tmp/model.tar.gz"
with tarfile.open(tar_path, "w:gz") as tar:
    for fname in [MODEL_FILE, LABEL_FILE, "inference.py"]:
        tar.add(f"{MODEL_LOCAL_DIR}/{fname}", arcname=fname)

print(f"  Created {tar_path}")

# Upload to S3
s3_client    = boto3.client("s3")
s3_model_key = f"{PREFIX}/model.tar.gz"
s3_client.upload_file(tar_path, BUCKET, s3_model_key)
s3_model_uri = f"s3://{BUCKET}/{s3_model_key}"

print(f"  Uploaded to {s3_model_uri}")


# ════════════════════════════════════════════════════════════════════════════
#  STEP 5 — Deploy SageMaker Endpoint
# ════════════════════════════════════════════════════════════════════════════

print(f"\n[5/5] Deploying endpoint '{ENDPOINT_NAME}' — this takes ~5 minutes...")

from sagemaker.sklearn.model import SKLearnModel

sklearn_model = SKLearnModel(
    model_data=s3_model_uri,
    role=sagemaker.get_execution_role(),
    entry_point="inference.py",
    source_dir=MODEL_LOCAL_DIR,
    framework_version="1.2-1",   # sklearn 1.2 on Python 3.10
    py_version="py3",
    name="smartdesk-rf-model",
)

predictor = sklearn_model.deploy(
    initial_instance_count=1,
    instance_type="ml.t3.medium",  # cheapest inference instance
    endpoint_name=ENDPOINT_NAME,
    wait=True,                     # blocks until InService
)

print(f"\n  Endpoint '{ENDPOINT_NAME}' is InService!")


# ════════════════════════════════════════════════════════════════════════════
#  QUICK SMOKE TEST
# ════════════════════════════════════════════════════════════════════════════

print("\nRunning smoke test against live endpoint...")

sm_runtime = boto3.client("sagemaker-runtime", region_name=REGION)

# Same feature vector from the Lambda test (VPN crash ticket)
test_csv = "1,0,4,1,0,2,0,0.0002,0.9959,0.0037,0.0003,3,2"

response = sm_runtime.invoke_endpoint(
    EndpointName=ENDPOINT_NAME,
    ContentType="text/csv",
    Accept="application/json",
    Body=test_csv.encode("utf-8"),
)

result = json.loads(response["Body"].read().decode("utf-8"))
print(f"  Input  : {test_csv}")
print(f"  Output : {json.dumps(result, indent=2)}")

pred   = result["predictions"][0]
print(f"\n  Category   : {pred['label']}")
print(f"  Confidence : {pred['score']*100:.1f}%")

print("""
╔══════════════════════════════════════════════════════╗
║   Endpoint is live. Lambda is ready to call it.      ║
║   No changes needed — SAGEMAKER_ENDPOINT env var     ║
║   is already set to: smartdesk-rf-endpoint           ║
╚══════════════════════════════════════════════════════╝
""")
