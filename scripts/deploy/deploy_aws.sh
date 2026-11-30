#!/usr/bin/env bash
# SONICFLOW (PRD v2.2) — Safe, Interactive End-to-End AWS Deployment Script (ap-south-1).
#
# Safeguards enforced before any cloud provisioning occurs:
# 1. Requires AWS CLI v2 (>= 2.32.0) supporting modern browser-based `aws login`.
# 2. Requires `SONICFLOW_BUDGET_ALERT_EMAIL` (set via environment variable at runtime,
#    never hardcoded or committed to Git; placeholder domains like example.com are rejected).
# 3. Verifies active AWS authentication (`aws sts get-caller-identity`) before building/deploying.
# 4. Requires explicit interactive CloudFormation Change Set confirmation (`--confirm-changeset`).
#    Never auto-approves resource creation (`--no-confirm-changeset` is prohibited).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REGION="${AWS_REGION:-ap-south-1}"
STACK_NAME="${STACK_NAME:-sonicflow-demo}"
BUDGET_LIMIT_USD="${SONICFLOW_MONTHLY_BUDGET_USD:-1}"
BUDGET_EMAIL="${SONICFLOW_BUDGET_ALERT_EMAIL:-}"
SAM_BIN="${REPO_ROOT}/.venv/bin/sam"

# Resolve AWS CLI v2 binary (prefer Homebrew /opt/homebrew/bin/aws or system PATH)
if [ -x "/opt/homebrew/bin/aws" ]; then
  AWS_BIN="/opt/homebrew/bin/aws"
elif command -v aws >/dev/null 2>&1; then
  AWS_BIN="$(command -v aws)"
else
  echo "ERROR: AWS CLI v2 is not installed. Install AWS CLI v2 (>= 2.32.0) via 'brew install awscli'." >&2
  exit 1
fi

echo "=== [1/8] Checking AWS CLI v2 Version (Minimum 2.32.0 for 'aws login') ==="
AWS_VER_RAW="$("${AWS_BIN}" --version 2>&1)"
echo "Detected: ${AWS_VER_RAW}"

AWS_VER_NUM="$(echo "${AWS_VER_RAW}" | sed -nE 's|^aws-cli/([0-9]+\.[0-9]+\.[0-9]+).*|\1|p')"
if [ -z "${AWS_VER_NUM}" ]; then
  echo "ERROR: Could not parse aws-cli version from: ${AWS_VER_RAW}" >&2
  exit 1
fi

IFS='.' read -r AWS_MAJOR AWS_MINOR AWS_PATCH <<< "${AWS_VER_NUM}"
if [ "${AWS_MAJOR}" -lt 2 ] || { [ "${AWS_MAJOR}" -eq 2 ] && [ "${AWS_MINOR}" -lt 32 ]; }; then
  echo "ERROR: AWS CLI v${AWS_VER_NUM} is older than the required minimum 2.32.0 for 'aws login'." >&2
  echo "Please upgrade AWS CLI v2 (e.g., 'brew upgrade awscli')." >&2
  exit 1
fi

echo "=== [2/8] Validating Required Runtime Parameters (Budget Alert Email & Threshold) ==="
if [ -z "${BUDGET_EMAIL}" ]; then
  echo "ERROR: Required environment variable SONICFLOW_BUDGET_ALERT_EMAIL is not set." >&2
  echo "Set your notification email in your shell before running this script (never commit it to Git):" >&2
  echo "  export SONICFLOW_BUDGET_ALERT_EMAIL='your-email@domain.com'" >&2
  exit 1
fi

if ! echo "${BUDGET_EMAIL}" | grep -Eq '^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$'; then
  echo "ERROR: SONICFLOW_BUDGET_ALERT_EMAIL ('${BUDGET_EMAIL}') is not a valid email address." >&2
  exit 1
fi

if echo "${BUDGET_EMAIL}" | grep -Eiq '@(example\.(com|org|net)|test\.com|localhost)$'; then
  echo "ERROR: Placeholder email domain rejected ('${BUDGET_EMAIL}'). Provide a real notification email." >&2
  exit 1
fi

if ! echo "${BUDGET_LIMIT_USD}" | grep -Eq '^[0-9]+(\.[0-9]+)?$'; then
  echo "ERROR: SONICFLOW_MONTHLY_BUDGET_USD ('${BUDGET_LIMIT_USD}') must be a positive number." >&2
  exit 1
fi
echo "Budget alert email validated (domain: ${BUDGET_EMAIL#*@}), monthly budget limit: \$${BUDGET_LIMIT_USD} USD."

echo "=== [3/8] Verifying Active AWS Authentication in ${REGION} ==="
if ! "${AWS_BIN}" sts get-caller-identity --region "${REGION}"; then
  echo "ERROR: Local AWS session is not authenticated." >&2
  echo "Authenticate using modern browser-based sign-in before deploying:" >&2
  echo "  ${AWS_BIN} login" >&2
  exit 1
fi

echo "=== [4/8] Verifying Reference Contracts & Model Bundle SHA-256 Checksums ==="
(cd "${REPO_ROOT}/docs/reference/contracts-v2.1" && shasum -a 256 -c SHA256SUMS)
(cd "${REPO_ROOT}/ml/artifacts/v1.0.0" && shasum -a 256 -c manifest.sha256)

echo "=== [5/8] Staging Lean Lambda Source & Running SAM Validate (--lint) ==="
"${REPO_ROOT}/infrastructure/scripts/stage_lambda_src.sh"
(cd "${REPO_ROOT}/infrastructure" && PATH="$(dirname "${AWS_BIN}"):${PATH}" SAM_CLI_TELEMETRY=0 "${SAM_BIN}" validate --lint --region "${REGION}")

echo "=== [6/8] Building SAM Lambda Artifacts (x86_64, python3.12) ==="
(cd "${REPO_ROOT}/infrastructure" && PATH="$(dirname "${AWS_BIN}"):${PATH}" SAM_CLI_TELEMETRY=0 "${SAM_BIN}" build --template-file template.yaml)

echo "=== [7/8] Deploying CloudFormation Stack (${STACK_NAME}) to ${REGION} (Change Set Confirmation Required) ==="
echo "NOTE: Review the proposed CloudFormation Change Set carefully and confirm [y/N] to authorize resource creation."
(cd "${REPO_ROOT}/infrastructure" && PATH="$(dirname "${AWS_BIN}"):${PATH}" SAM_CLI_TELEMETRY=0 "${SAM_BIN}" deploy \
  --config-file samconfig.toml \
  --confirm-changeset \
  --region "${REGION}" \
  --stack-name "${STACK_NAME}" \
  --parameter-overrides \
    "EnvironmentName=demo" \
    "StationId=demo-station-01" \
    "ZoneId=platform-east" \
    "DeviceId=edge-01" \
    "ModelBundleVersion=1.0.0" \
    "MonthlyBudgetLimitUsd=${BUDGET_LIMIT_USD}" \
    "BudgetAlertEmail=${BUDGET_EMAIL}")

echo "=== [8/8] Syncing Verified Model Bundle v1.0.0 & React Dashboard to Private S3 Buckets ==="
MODEL_BUCKET="$("${AWS_BIN}" cloudformation describe-stacks \
  --stack-name "${STACK_NAME}" \
  --region "${REGION}" \
  --query "Stacks[0].Outputs[?OutputKey=='ModelRegistryBucketName'].OutputValue" \
  --output text)"

"${AWS_BIN}" s3 sync "${REPO_ROOT}/ml/artifacts/v1.0.0/" "s3://${MODEL_BUCKET}/artifacts/v1.0.0/" --region "${REGION}"

(cd "${REPO_ROOT}/frontend" && npm run build)
FRONTEND_BUCKET="$("${AWS_BIN}" cloudformation describe-stacks \
  --stack-name "${STACK_NAME}" \
  --region "${REGION}" \
  --query "Stacks[0].Outputs[?OutputKey=='FrontendBucketName'].OutputValue" \
  --output text)"

"${AWS_BIN}" s3 sync "${REPO_ROOT}/frontend/dist/" "s3://${FRONTEND_BUCKET}/" --delete --region "${REGION}"

CLOUDFRONT_URL="$("${AWS_BIN}" cloudformation describe-stacks \
  --stack-name "${STACK_NAME}" \
  --region "${REGION}" \
  --query "Stacks[0].Outputs[?OutputKey=='CloudFrontDashboardHttpsUrl'].OutputValue" \
  --output text)"

API_URL="$("${AWS_BIN}" cloudformation describe-stacks \
  --stack-name "${STACK_NAME}" \
  --region "${REGION}" \
  --query "Stacks[0].Outputs[?OutputKey=='ApiGatewayBaseUrl'].OutputValue" \
  --output text)"

echo "=================================================================="
echo "SONICFLOW AWS Deployment Complete!"
echo "  Region:              ${REGION}"
echo "  Stack Name:          ${STACK_NAME}"
echo "  CloudFront HTTPS UI: ${CLOUDFRONT_URL}"
echo "  API Gateway URL:     ${API_URL}"
echo "=================================================================="
