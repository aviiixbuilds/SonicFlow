# SONICFLOW — AWS Deployment, Operations & Cost Runbook (`AWS_DEPLOYMENT.md`)

## 1. Target Region & CLI Prerequisites

- **Target AWS Region**: `ap-south-1` (Mumbai) per PRD §12.2.
- **Required Local Tools for Live Deployment**:
  - **AWS CLI v2 (`>= 2.32.0`)** supporting browser-based `aws login` (`/opt/homebrew/bin/aws --version`)
  - **AWS SAM CLI (`>= 1.170.0`)** (`.venv/bin/sam --version`)
  - **Python 3.11+** (`uv`)
  - **Node.js 20+ & npm** (`npm --version`)

---

## 2. Modern Browser-Based Authentication (`aws login`) & Runtime Parameters

Do **not** use permanent IAM access keys with `aws configure`, and **never** commit email addresses, account IDs, or credentials to Git.

### Step 1: Authenticate Using Browser-Based `aws login` (AWS CLI v2 >= 2.32.0)
```bash
/opt/homebrew/bin/aws login
```
Verify your active session in `ap-south-1`:
```bash
/opt/homebrew/bin/aws sts get-caller-identity --region ap-south-1
```

### Step 2: Set Your Budget Notification Email in Your Shell Environment
`infrastructure/template.yaml` has **no default** for `BudgetAlertEmail` and defaults `MonthlyBudgetLimitUsd` to `$1 USD` (with alerts at 50%, 80%, and 100%). Export your notification email in your local shell before running the deployment script:
```bash
export SONICFLOW_BUDGET_ALERT_EMAIL="your-real-email@domain.com"
export SONICFLOW_MONTHLY_BUDGET_USD="1"
```

---

## 3. Interactive Deployment with Change-Set Confirmation (`scripts/deploy/deploy_aws.sh`)

Run the pre-flight and deployment script:
```bash
./scripts/deploy/deploy_aws.sh
```

### What `scripts/deploy/deploy_aws.sh` Enforces Before Any Provisioning
1. **AWS CLI v2 Version Gate**: Verifies `aws-cli` is v2 and `>= 2.32.0`; stops immediately if not met.
2. **Parameter & Placeholder Gate**: Verifies `SONICFLOW_BUDGET_ALERT_EMAIL` is set to a valid email and rejects placeholder domains (`@example.com`, `@test.com`, `@localhost`).
3. **Active Credential Gate**: Runs `aws sts get-caller-identity --region ap-south-1` and stops before building/deploying if unauthenticated.
4. **Contract & Model Checksum Gate**: Verifies `docs/reference/contracts-v2.1/SHA256SUMS` (`8/8`) and `ml/artifacts/v1.0.0/manifest.sha256` (`15/15`).
5. **Template Lint & Build**: Runs `stage_lambda_src.sh`, `sam validate --lint`, and `sam build`.
6. **Mandatory Change-Set Confirmation (`--confirm-changeset`)**: Generates the CloudFormation Change Set and **pauses for your explicit `[y/N]` confirmation** before creating or modifying any AWS resource.

---

## 4. Manual Step-by-Step Deployment Procedure (PRD §19.3)

### Step 1: Stage Lean Lambda Source, Validate & Build with AWS SAM
```bash
./infrastructure/scripts/stage_lambda_src.sh
cd infrastructure
SAM_CLI_TELEMETRY=0 ../.venv/bin/sam validate --lint --region ap-south-1
SAM_CLI_TELEMETRY=0 ../.venv/bin/sam build --template-file template.yaml
```

### Step 2: Deploy CloudFormation Stack with Explicit Change-Set Review
```bash
SAM_CLI_TELEMETRY=0 ../.venv/bin/sam deploy \
  --config-file samconfig.toml \
  --confirm-changeset \
  --region ap-south-1 \
  --parameter-overrides \
    EnvironmentName=demo \
    StationId=demo-station-01 \
    ZoneId=platform-east \
    DeviceId=edge-01 \
    ModelBundleVersion=1.0.0 \
    MonthlyBudgetLimitUsd=1 \
    BudgetAlertEmail="${SONICFLOW_BUDGET_ALERT_EMAIL}"
```

### Step 3: Upload Versioned Model Bundle to Private S3 Model Registry
```bash
MODEL_BUCKET=$(/opt/homebrew/bin/aws cloudformation describe-stacks \
  --stack-name sonicflow-demo \
  --region ap-south-1 \
  --query "Stacks[0].Outputs[?OutputKey=='ModelRegistryBucketName'].OutputValue" \
  --output text)

/opt/homebrew/bin/aws s3 sync ../ml/artifacts/v1.0.0/ "s3://${MODEL_BUCKET}/artifacts/v1.0.0/" --region ap-south-1
```

### Step 4: Provision X.509 Device Certificate Outside Git Repository
```bash
mkdir -p ~/.sonicflow/certs && chmod 700 ~/.sonicflow/certs
CERT_ARN=$(/opt/homebrew/bin/aws iot create-keys-and-certificate \
  --set-as-active \
  --certificate-pem-outfile ~/.sonicflow/certs/device.pem.crt \
  --public-key-outfile ~/.sonicflow/certs/public.pem.key \
  --private-key-outfile ~/.sonicflow/certs/private.pem.key \
  --region ap-south-1 \
  --query "certificateArn" --output text)
chmod 600 ~/.sonicflow/certs/private.pem.key

/opt/homebrew/bin/aws iot attach-policy \
  --policy-name sonicflow-demo-demo-station-01-edge-01-policy \
  --target "${CERT_ARN}" \
  --region ap-south-1

/opt/homebrew/bin/aws iot attach-thing-principal \
  --thing-name sonicflow-demo-station-01-edge-01 \
  --principal "${CERT_ARN}" \
  --region ap-south-1
```

### Step 5: Build & Deploy React Dashboard to Private S3 Origin (Served via CloudFront OAC)
```bash
cd ../frontend && npm run build
FRONTEND_BUCKET=$(/opt/homebrew/bin/aws cloudformation describe-stacks \
  --stack-name sonicflow-demo \
  --region ap-south-1 \
  --query "Stacks[0].Outputs[?OutputKey=='FrontendBucketName'].OutputValue" \
  --output text)

/opt/homebrew/bin/aws s3 sync dist/ "s3://${FRONTEND_BUCKET}/" --delete --region ap-south-1
```

---

## 5. Rollback & Teardown Checklist (PRD §19.5)

- **Model Rollback**: Update `ModelBundleVersion` parameter in `sam deploy --confirm-changeset` to the previous known-good immutable S3 prefix (`artifacts/v<prev>`). Never overwrite model artifacts in place.
- **Certificate Compromise**: Run `aws iot update-certificate --certificate-id <id> --new-status INACTIVE` and detach from the Thing.
- **Complete Teardown**:
  1. Stop any running Edge Agent replay jobs.
  2. Empty versioned objects in `SonicFlowModelRegistryBucket` and `SonicFlowFrontendBucket`.
  3. Delete stack: `sam delete --stack-name sonicflow-demo --region ap-south-1`.
