# Polymer Glass Transition Temperature (Tg) Prediction  
### Production-Grade MLOps Pipeline on AWS SageMaker

## Overview

```mermaid
flowchart TD
    EB[Amazon EventBridge<br/>Scheduled Rule]
    L[AWS Lambda<br/>Pipeline Trigger]
    SM[SageMaker Pipeline]
    P[Preprocessing<br/>Processing Job]
    T[Training<br/>Training Job]
    I[Batch Inference<br/>Processing Job]
    S3[(Amazon S3)]

    EB --> L
    L -->|StartPipelineExecution| SM
    SM --> P
    P --> T
    T --> I
    P --> S3
    T --> S3
    I --> S3
```

This repository contains a **production-style machine learning system** for predicting the **glass transition temperature (Tg) of polymers**, implemented using **AWS SageMaker**, **AWS Lambda**, and **Amazon EventBridge**.

The project focuses on **MLOps, cloud-native architecture, and automation**, demonstrating how real-world machine learning systems are built, orchestrated, and operated in production environments.

This is a **portfolio project** designed to showcase skills in:
- AWS machine learning infrastructure
- SageMaker Pipelines
- serverless orchestration
- batch inference workflows
- IAM and security best practices

---

## Key Skills & Technologies (ATS-Optimized)

**Cloud & MLOps**
- AWS SageMaker Pipelines
- SageMaker Processing Jobs
- SageMaker Training Jobs
- AWS Lambda
- Amazon EventBridge
- Amazon S3
- CloudWatch Logs
- IAM (least-privilege roles)

**Machine Learning**
- Batch inference
- Model training pipelines
- XGBoost
- scikit-learn
- Feature preprocessing
- Reproducible ML workflows

**Engineering Practices**
- Script Mode (no notebooks)
- Infrastructure-as-code mindset
- Decoupled orchestration
- Production-safe automation
- Cost-aware ML design

---

## System Architecture
```
EventBridge (Scheduled Rule)
        ↓
AWS Lambda (Orchestration Only)
        ↓
SageMaker Pipeline
        ↓
Preprocessing → Training → Batch Inference
        ↓
Amazon S3 (Artifacts & Predictions)
```

---

## Repository Structure
```
.
├── pipeline.py                # SageMaker Pipeline DAG definition
├── requirements.txt           # Python dependencies
└── source/
    ├── preprocessing.py       # Data preprocessing logic
    ├── train.py               # Model training (XGBoost / scikit-learn)
    └── batch_inference.py     # Batch inference logic
```

### Design Rationale
- `pipeline.py` contains **orchestration only**
- ML logic lives in standalone Python scripts
- Dependencies are defined once via `requirements.txt`
- Scripts can run independently or inside a pipeline
- No notebooks are used in production workflows

---

## SageMaker Pipeline Details

### Pipeline Steps

1. **Preprocessing (SageMaker Processing Job)**
   - Reads raw polymer features from Amazon S3
   - Performs data cleaning and feature preparation
   - Writes processed datasets back to S3

2. **Training (SageMaker Training Job)**
   - Trains an XGBoost regression model
   - Supports spot instances for cost efficiency
   - Outputs a versioned `model.tar.gz` artifact to S3

3. **Batch Inference (SageMaker Processing Job)**
   - Loads trained model artifacts from S3
   - Runs batch predictions on inference datasets
   - Writes prediction outputs to S3

Each step:
- is reusable as a standalone job
- is pipeline-compatible without code changes
- follows SageMaker Script Mode best practices

---

## Automation & Orchestration

### AWS Lambda
- Used strictly for **orchestration**
- Calls `StartPipelineExecution`
- Does not run ML code
- Exits immediately after triggering the pipeline

### Amazon EventBridge
- Triggers Lambda on a fixed schedule (e.g. daily)
- Uses a constant `{}` payload
- Fully decoupled from ML logic

---

## Security & IAM Model

| Component | Purpose |
|---------|--------|
| Lambda Execution Role | Start specific SageMaker pipelines |
| SageMaker Execution Role | Run jobs, access S3, write logs |
| EventBridge Role | Invoke Lambda only |

Security principles:
- Least-privilege IAM
- No shared execution roles
- No dynamic role passing

---

## How to Run

### Create / Update Pipeline
```bash
python pipeline.py

```
---

## Planned Enhancements (Roadmap)

* Inference-only batch jobs (decoupled from training)

* S3-triggered inference automation

* Pipeline parameterization (dataset versions, modes)

* CloudWatch alarms & SNS notifications

* Model registry and lifecycle management

* CI/CD integration

### Author Notes

This project emphasizes engineering rigor over model novelty. Feedback and contributions are welcome. 

