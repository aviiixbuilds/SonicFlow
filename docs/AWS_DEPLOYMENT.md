# SONICFLOW — AWS Deployment, Operations & Cost Runbook (`AWS_DEPLOYMENT.md`)

## 1. Target Region & Prerequisites

- **Target AWS Region**: `ap-south-1` (Mumbai) per PRD §12.2.
- **Required Local Tools for Live Deployment**:
  - AWS CLI v2 (`aws --version`)
  - AWS SAM CLI (`sam --version`)
  - Python 3.11+ (`uv`)
  - Node.js 20+ & npm (`npm --version`)

---

## 2. Automated Single-Command Deployment (`scripts/deploy/deploy_aws.sh`)

Once your local terminal is authenticated to AWS (`aws configure`), you can execute the complete 7-step deployment pipeline (identity check → SHA-256 contract & model verification → lean Lambda staging → `sam validate --lint` → `sam build` → `sam deploy` to `ap-south-1` → S3 model bundle sync → CloudFront S3 frontend sync) with a single command:

```bash
./scripts/deploy/deploy_aws.sh
```

---

## 3. Manual Step-by-Step Deployment Procedure (PRD §19.3)

### Step 1: Verify AWS Account, Region & Cost Guardrails
```bash
.venv/bin/aws sts get-caller-identity --region ap-south-1
```
Ensure the deploying principal has permissions for CloudFormation, IoT Core, SQS, Lambda, DynamoDB, S3, CloudFront, Cognito, API Gateway, CloudWatch, IAM, and Budgets.

### Step 2: Build & Verify the Immutable Model Bundle Locally
```bash
.venv/bin/python scripts/train/train_and_package.py
cd ml/artifacts/v1.0.0 && shasum -a 256 -c manifest.sha256 && cd ../../..
```

### Step 3: Stage Lean Lambda Source, Validate & Build with AWS SAM
```bash
./infrastructure/scripts/stage_lambda_src.sh
cd infrastructure
SAM_CLI_TELEMETRY=0 ../.venv/bin/sam validate --lint --region ap-south-1
SAM_CLI_TELEMETRY=0 ../.venv/bin/sam build --template-file template.yaml
SAM_CLI_TELEMETRY=0 ../.venv/bin/sam deploy --config-file samconfig.toml --region ap-south-1
```

### Step 4: Upload Versioned Model Bundle to Private S3 Model Registry
```bash
MODEL_BUCKET=$(aws cloudformation describe-stacks \
  --stack-name sonicflow-demo \
  --region ap-south-1 \
  --query "Stacks[0].Outputs[?OutputKey=='ModelRegistryBucketName'].OutputValue" \
  --output text)

aws s3 sync ml/artifacts/v1.0.0/ "s3://${MODEL_BUCKET}/artifacts/v1.0.0/" --region ap-south-1
```

### Step 5: Provision X.509 Device Certificate Outside Git Repository
```bash
mkdir -p ~/.sonicflow/certs && chmod 700 ~/.sonicflow/certs
CERT_ARN=$(aws iot create-keys-and-certificate \
  --set-as-active \
  --certificate-pem-outfile ~/.sonicflow/certs/device.pem.crt \
  --public-key-outfile ~/.sonicflow/certs/public.pem.key \
  --private-key-outfile ~/.sonicflow/certs/private.pem.key \
  --region ap-south-1 \
  --query "certificateArn" --output text)
chmod 600 ~/.sonicflow/certs/private.pem.key

aws iot attach-policy \
  --policy-name sonicflow-demo-demo-station-01-edge-01-policy \
  --target "${CERT_ARN}" \
  --region ap-south-1

aws iot attach-thing-principal \
  --thing-name sonicflow-demo-station-01-edge-01 \
  --principal "${CERT_ARN}" \
  --region ap-south-1
```

### Step 6: Build & Deploy React Dashboard to Private S3 Origin (Served via CloudFront OAC)
```bash
cd frontend
npm run build
FRONTEND_BUCKET=$(aws cloudformation describe-stack-resources \
  --stack-name sonicflow-demo \
  --region ap-south-1 \
  --logical-resource-id SonicFlowFrontendBucket \
  --query "StackResources[0].PhysicalResourceId" --output text)

aws s3 sync dist/ "s3://${FRONTEND_BUCKET}/" --delete --region ap-south-1
```

---

## 3. Rollback & Teardown Checklist (PRD §19.5)

- **Model Rollback**: Update `ModelBundleVersion` parameter in `sam deploy` to the previous known-good immutable S3 prefix (`artifacts/v<prev>`). Never overwrite model artifacts in place.
- **Certificate Compromise**: Run `aws iot update-certificate --certificate-id <id> --new-status INACTIVE` and detach from the Thing.
- **Complete Teardown**:
  1. Stop any running Edge Agent replay jobs.
  2. Empty versioned objects in `SonicFlowModelRegistryBucket` and `SonicFlowFrontendBucket`.
  3. Delete stack: `sam delete --stack-name sonicflow-demo --region ap-south-1`.
