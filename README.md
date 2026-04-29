# IT-helpdesk ML Random Forest
This project builds a smart IT helpdesk system that automatically classifies and prioritizes support tickets using Amazon Comprehend (NLP) + a Random Forest / Decision Tree model on SageMaker — all wired together with core AWS services.

cat > README.md << 'EOF'
# SmartDesk — AI-Powered IT Support Ticket Triage on AWS

![AWS](https://img.shields.io/badge/AWS-Cloud-orange?logo=amazonaws)
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![ML](https://img.shields.io/badge/ML-Random%20Forest-green)
![Status](https://img.shields.io/badge/Status-Live-brightgreen)

> Automatically classifies and prioritises IT support tickets using Amazon Comprehend (NLP) + a Random Forest classifier on SageMaker.

## Architecture
User → S3 Static Website → API Gateway → Lambda → Comprehend → SageMaker → DynamoDB + SNS

## AWS Services
| Service | Role |
|---|---|
| S3 | Static website hosting |
| API Gateway | REST endpoint POST /prod/ticket |
| Lambda (Python 3.12) | Orchestrator — calls all downstream services |
| Amazon Comprehend | NLP — key phrases, sentiment, entities |
| Amazon SageMaker | Random Forest classifier endpoint |
| DynamoDB | Ticket storage (SmartDeskTickets) |
| SNS | P1/P2 email alerts |
| CloudWatch | Logs & monitoring |

## ML Model
- **Algorithm**: Random Forest Classifier (scikit-learn)
- **Features**: 13 numeric features from Comprehend NLP output
- **Categories**: Network, Hardware, Software, Security, Access & IAM, General IT
- **Priority**: P1 (Critical) → P4 (Low)

## Project Structure
├── frontend/          # S3 static website (index.html)
├── lambda/            # Lambda orchestrator function
├── sagemaker/         # Model training & deployment notebook
├── iam/               # IAM policy for Lambda execution role
└── README.md

## Setup
See the detailed deployment guide in each subfolder.

## Subject
AWS Cloud Support Associate — Academic Project
EOF
