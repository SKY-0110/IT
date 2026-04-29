"""
SmartDesk – IT Support Ticket Triage
AWS Lambda Function (Python 3.12)

Flow:
  API Gateway POST /ticket
       │
       ▼
  Lambda (this file)
       │
       ├─► Amazon Comprehend  – NLP feature extraction
       │
       ├─► SageMaker Endpoint – Random Forest classification
       │
       ├─► DynamoDB           – Persist ticket + result
       │
       └─► SNS (if P1 / P2)  – Alert on-call engineer

Environment Variables (set in Lambda console):
  SAGEMAKER_ENDPOINT  – name of your SageMaker endpoint
  DYNAMODB_TABLE      – name of your DynamoDB table
  SNS_TOPIC_ARN       – ARN of your SNS topic
  COMPREHEND_LANG     – language code, default "en"
  ALLOWED_ORIGIN      – CORS origin, e.g. https://your-cloudfront-domain.net
"""

import json
import uuid
import os
import logging
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

# ── Logging ─────────────────────────────────────────────────────────────────
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# ── AWS Clients (initialised outside handler for warm-start reuse) ───────────
comprehend  = boto3.client("comprehend")
sagemaker   = boto3.client("sagemaker-runtime")
dynamodb    = boto3.resource("dynamodb")
sns         = boto3.client("sns")

# ── Config from environment ──────────────────────────────────────────────────
SAGEMAKER_ENDPOINT = os.environ["SAGEMAKER_ENDPOINT"]
DYNAMODB_TABLE     = os.environ["DYNAMODB_TABLE"]
SNS_TOPIC_ARN      = os.environ["SNS_TOPIC_ARN"]
COMPREHEND_LANG    = os.environ.get("COMPREHEND_LANG", "en")
ALLOWED_ORIGIN     = os.environ.get("ALLOWED_ORIGIN", "*")

# Priority labels
PRIORITY_LABELS = {
    "P1": "Critical",
    "P2": "High",
    "P3": "Medium",
    "P4": "Low",
}

# ── CORS headers (CloudFront origin) ────────────────────────────────────────
CORS_HEADERS = {
    "Access-Control-Allow-Origin":  ALLOWED_ORIGIN,
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
    "Content-Type":                 "application/json",
}


# ════════════════════════════════════════════════════════════════════════════
#  MAIN HANDLER
# ════════════════════════════════════════════════════════════════════════════

def lambda_handler(event, context):
    """
    Entry point called by API Gateway.
    Supports OPTIONS (pre-flight) and POST.
    """

    http_method = event.get("httpMethod", "POST")

    # ── CORS pre-flight ──────────────────────────────────────────────────────
    if http_method == "OPTIONS":
        return _response(200, {})

    # ── Parse request body ───────────────────────────────────────────────────
    try:
        body = json.loads(event.get("body") or "{}")
    except json.JSONDecodeError as exc:
        logger.error("Bad JSON body: %s", exc)
        return _response(400, {"error": "Invalid JSON body"})

    # ── Validate required fields ─────────────────────────────────────────────
    required = ["name", "email", "department", "title", "description"]
    missing  = [f for f in required if not body.get(f, "").strip()]
    if missing:
        return _response(400, {"error": f"Missing fields: {', '.join(missing)}"})

    ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
    logger.info("Processing %s from %s", ticket_id, body["email"])

    # ── Step 1: Amazon Comprehend ────────────────────────────────────────────
    try:
        nlp_features = extract_nlp_features(body["title"], body["description"])
        logger.info("Comprehend done: %s", nlp_features)
    except ClientError as exc:
        logger.error("Comprehend error: %s", exc)
        return _response(502, {"error": "NLP service unavailable"})

    # ── Step 2: Build feature vector for Random Forest ───────────────────────
    feature_vector = build_feature_vector(body, nlp_features)
    logger.info("Feature vector: %s", feature_vector)

    # ── Step 3: SageMaker – Random Forest inference ──────────────────────────
    try:
        prediction = invoke_sagemaker(feature_vector)
        logger.info("SageMaker prediction: %s", prediction)
    except ClientError as exc:
        logger.error("SageMaker error: %s", exc)
        return _response(502, {"error": "ML model unavailable"})

    # ── Step 4: Assemble full result ─────────────────────────────────────────
    timestamp  = datetime.now(timezone.utc).isoformat()
    ticket_doc = build_ticket_document(
        ticket_id, body, nlp_features, prediction, timestamp
    )

    # ── Step 5: Persist to DynamoDB ─────────────────────────────────────────
    try:
        save_to_dynamodb(ticket_doc)
        logger.info("Saved %s to DynamoDB", ticket_id)
    except ClientError as exc:
        logger.error("DynamoDB write error: %s", exc)
        return _response(502, {"error": "Storage service unavailable"})

    # ── Step 6: SNS alert if P1 or P2 ───────────────────────────────────────
    priority = prediction["priority"]
    if priority in ("P1", "P2"):
        try:
            publish_alert(ticket_doc)
            logger.info("SNS alert sent for %s (%s)", ticket_id, priority)
        except ClientError as exc:
            # Non-fatal – ticket is already stored; just log the failure
            logger.warning("SNS publish failed: %s", exc)

    # ── Return success ───────────────────────────────────────────────────────
    return _response(200, {
        "ticket_id":   ticket_id,
        "category":    prediction["category"],
        "priority":    priority,
        "priority_label": PRIORITY_LABELS[priority],
        "confidence":  prediction["confidence"],
        "sentiment":   nlp_features["sentiment"],
        "key_phrases": nlp_features["key_phrases"][:6],
        "entities":    nlp_features["entities"][:4],
        "timestamp":   timestamp,
        "alert_sent":  priority in ("P1", "P2"),
    })


# ════════════════════════════════════════════════════════════════════════════
#  STEP 1 – Amazon Comprehend
# ════════════════════════════════════════════════════════════════════════════

def extract_nlp_features(title: str, description: str) -> dict:
    """
    Calls Comprehend to get:
      - Key phrases  (what the ticket is about)
      - Named entities (software, error codes, locations)
      - Sentiment     (POSITIVE / NEGATIVE / NEUTRAL / MIXED)
      - Dominant language detection (safety check)
    """
    # Combine title + description; Comprehend handles up to 5,000 bytes
    combined_text = f"{title}. {description}"[:5000]

    # Run all three Comprehend APIs in parallel conceptually
    # (boto3 calls are synchronous; use concurrent.futures for real parallelism)

    phrase_resp    = comprehend.detect_key_phrases(
        Text=combined_text, LanguageCode=COMPREHEND_LANG
    )
    sentiment_resp = comprehend.detect_sentiment(
        Text=combined_text, LanguageCode=COMPREHEND_LANG
    )
    entity_resp    = comprehend.detect_entities(
        Text=combined_text, LanguageCode=COMPREHEND_LANG
    )

    # Extract key phrases above confidence threshold
    key_phrases = [
        p["Text"].lower()
        for p in phrase_resp.get("KeyPhrases", [])
        if p["Score"] >= 0.80
    ]

    # Detect named entities (SOFTWARE, TITLE, ORGANIZATION, etc.)
    entities = [
        {"text": e["Text"], "type": e["Type"]}
        for e in entity_resp.get("Entities", [])
        if e["Score"] >= 0.80
    ]

    # Sentiment scores (used as numeric features for the RF model)
    sentiment_scores = sentiment_resp.get("SentimentScore", {})

    return {
        "key_phrases": key_phrases,
        "entities":    entities,
        "sentiment":   sentiment_resp.get("Sentiment", "NEUTRAL"),
        "sentiment_scores": {
            "positive": round(sentiment_scores.get("Positive", 0.0), 4),
            "negative": round(sentiment_scores.get("Negative", 0.0), 4),
            "neutral":  round(sentiment_scores.get("Neutral",  0.0), 4),
            "mixed":    round(sentiment_scores.get("Mixed",    0.0), 4),
        }
    }


# ════════════════════════════════════════════════════════════════════════════
#  STEP 2 – Feature Vector Builder
# ════════════════════════════════════════════════════════════════════════════

# Keyword maps used to produce numeric features
CATEGORY_KEYWORDS = {
    "network":  ["vpn","wifi","internet","connection","dns","firewall","router","ping","latency","bandwidth"],
    "hardware": ["laptop","printer","monitor","keyboard","battery","charger","screen","hard drive","ssd","webcam"],
    "software": ["crash","error","install","update","application","office","outlook","teams","windows","slow","freeze"],
    "security": ["password","phishing","virus","malware","hack","access","mfa","breach","suspicious","ransomware"],
    "access":   ["permission","access denied","locked","admin","privileges","folder","directory","share"],
}

URGENCY_KEYWORDS = [
    "critical","urgent","down","production","all users","cannot work",
    "not working","completely","stopped","breach","ransomware","immediately",
]

def build_feature_vector(body: dict, nlp: dict) -> dict:
    """
    Builds a flat dict of numeric features sent to SageMaker.
    These must match exactly what the model was trained on.
    """
    text = (body["title"] + " " + body["description"]).lower()
    phrases_blob = " ".join(nlp["key_phrases"])

    features = {}

    # Category keyword hit counts (5 features)
    for cat, keywords in CATEGORY_KEYWORDS.items():
        features[f"kw_{cat}"] = sum(1 for k in keywords if k in text or k in phrases_blob)

    # Urgency signal (1 feature)
    features["urgency_hits"] = sum(1 for k in URGENCY_KEYWORDS if k in text)

    # Description length bucket (1 feature: 0=short, 1=medium, 2=long)
    desc_len = len(body["description"].split())
    features["desc_len_bucket"] = 0 if desc_len < 30 else (1 if desc_len < 100 else 2)

    # Sentiment scores (4 features)
    features.update(nlp["sentiment_scores"])

    # Entity count (1 feature)
    features["entity_count"] = len(nlp["entities"])

    # User-submitted priority as numeric hint (1 feature: P1=1, P2=2, P3=3, P4=4)
    user_priority = body.get("user_priority", "P3")
    features["user_priority_hint"] = int(user_priority[1]) if user_priority[1].isdigit() else 3

    return features


# ════════════════════════════════════════════════════════════════════════════
#  STEP 3 – SageMaker Random Forest Inference
# ════════════════════════════════════════════════════════════════════════════

# Feature order must match training-time column order
FEATURE_ORDER = [
    "kw_network", "kw_hardware", "kw_software", "kw_security", "kw_access",
    "urgency_hits", "desc_len_bucket",
    "positive", "negative", "neutral", "mixed",
    "entity_count", "user_priority_hint",
]

CATEGORY_LABELS = ["Network", "Hardware", "Software", "Security", "Access & IAM", "General IT"]
PRIORITY_MAP    = {
    "Network":      lambda u, hits: "P1" if hits >= 3 else ("P2" if hits >= 1 else "P3"),
    "Hardware":     lambda u, hits: "P2" if hits >= 2 else "P3",
    "Software":     lambda u, hits: "P2" if hits >= 2 else "P3",
    "Security":     lambda u, hits: "P1" if hits >= 1 else "P2",
    "Access & IAM": lambda u, hits: "P2" if hits >= 1 else "P3",
    "General IT":   lambda u, hits: "P3",
}

def invoke_sagemaker(features: dict) -> dict:
    """
    Serialises the feature vector as CSV and calls the SageMaker endpoint.

    SageMaker sklearn Random Forest expects:
      - Content-Type: text/csv
      - One row: comma-separated floats in FEATURE_ORDER

    Returns dict with category, priority, confidence.
    """
    # Build CSV row in training column order
    csv_row = ",".join(str(features.get(f, 0)) for f in FEATURE_ORDER)

    response = sagemaker.invoke_endpoint(
        EndpointName=SAGEMAKER_ENDPOINT,
        ContentType="text/csv",
        Accept="application/json",
        Body=csv_row.encode("utf-8"),
    )

    # SageMaker returns: {"predictions": [{"label": "Software", "score": 0.87}]}
    result_body = json.loads(response["Body"].read().decode("utf-8"))

    predictions = result_body.get("predictions", [{}])
    top = predictions[0] if predictions else {}

    category   = top.get("label", "General IT")
    confidence = round(float(top.get("score", 0.75)) * 100, 1)

    # Derive priority (can also be a second output from the model)
    urgency_hits = features.get("urgency_hits", 0)
    user_p       = features.get("user_priority_hint", 3)
    priority_fn  = PRIORITY_MAP.get(category, PRIORITY_MAP["General IT"])
    priority     = priority_fn(user_p, urgency_hits)

    # Never down-prioritise below what user submitted as P1
    if user_p == 1 and priority not in ("P1",):
        priority = "P1"

    return {
        "category":   category,
        "priority":   priority,
        "confidence": confidence,
    }


# ════════════════════════════════════════════════════════════════════════════
#  STEP 4 – Build ticket document
# ════════════════════════════════════════════════════════════════════════════

def build_ticket_document(ticket_id, body, nlp, prediction, timestamp):
    return {
        # DynamoDB primary key
        "ticket_id":   ticket_id,
        "timestamp":   timestamp,

        # Submitter info
        "name":        body["name"],
        "email":       body["email"],
        "department":  body["department"],
        "device":      body.get("device", ""),

        # Ticket content
        "title":       body["title"],
        "description": body["description"],

        # ML outputs
        "category":    prediction["category"],
        "priority":    prediction["priority"],
        "confidence":  str(prediction["confidence"]),

        # Comprehend outputs
        "sentiment":     nlp["sentiment"],
        "key_phrases":   nlp["key_phrases"][:10],
        "entities":      [e["text"] for e in nlp["entities"]][:6],

        # Status tracking
        "status":      "OPEN",
        "assigned_to": "",
        "resolved_at": "",
    }


# ════════════════════════════════════════════════════════════════════════════
#  STEP 5 – DynamoDB
# ════════════════════════════════════════════════════════════════════════════

def save_to_dynamodb(doc: dict):
    """Write the ticket document to DynamoDB."""
    table = dynamodb.Table(DYNAMODB_TABLE)
    table.put_item(Item=doc)


# ════════════════════════════════════════════════════════════════════════════
#  STEP 6 – SNS Alert
# ════════════════════════════════════════════════════════════════════════════

def publish_alert(doc: dict):
    """
    Publishes a structured alert to SNS for P1/P2 tickets.
    SNS can fan-out to email, SMS, Slack (via Lambda subscriber), etc.
    """
    priority = doc["priority"]
    subject  = f"[SmartDesk {priority}] {doc['title'][:80]}"

    message = (
        f"🚨 NEW {priority} TICKET — SmartDesk Alert\n"
        f"{'='*50}\n"
        f"Ticket ID   : {doc['ticket_id']}\n"
        f"Submitted   : {doc['timestamp']}\n"
        f"From        : {doc['name']} ({doc['email']})\n"
        f"Department  : {doc['department']}\n"
        f"Device      : {doc['device'] or 'N/A'}\n\n"
        f"TITLE       : {doc['title']}\n\n"
        f"DESCRIPTION :\n{doc['description'][:500]}\n\n"
        f"{'─'*50}\n"
        f"AI Triage   : {doc['category']} · {priority}\n"
        f"Sentiment   : {doc['sentiment']}\n"
        f"Key Phrases : {', '.join(doc['key_phrases'][:5])}\n"
        f"Confidence  : {doc['confidence']}%\n"
        f"{'─'*50}\n"
        f"Action: Log into SmartDesk and assign this ticket immediately.\n"
    )

    sns.publish(
        TopicArn=SNS_TOPIC_ARN,
        Subject=subject,
        Message=message,
        MessageAttributes={
            "priority": {
                "DataType": "String",
                "StringValue": priority,
            },
            "category": {
                "DataType": "String",
                "StringValue": doc["category"],
            },
        },
    )


# ════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════════════════════

def _response(status_code: int, body: dict) -> dict:
    """Formats a Lambda Proxy response with CORS headers."""
    return {
        "statusCode": status_code,
        "headers":    CORS_HEADERS,
        "body":       json.dumps(body),
    }
