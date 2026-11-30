#!/usr/bin/env bash
# SONICFLOW (PRD v2.2) — Reproducible End-to-End AWS Deployment Script (ap-south-1).
# Safely validates AWS identity, stages lean Lambda source, builds and deploys the
# CloudFormation stack via AWS SAM, uploads the SHA-256 verified model bundle v1.0.0
# to the private S3 Model Registry, and syncs the React dashboard build to the
# private S3 Frontend Origin served via CloudFront OAC.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REGION="${AWS_REGION:-ap-south-1}"
STACK_NAME="${STACK_NAME:-sonicflow-demo}"
AWS_BIN="${REPO_ROOT}/.venv/bin/aws"
SAM_BIN="${REPO_ROOT}/.venv/bin/sam"

echo "=== [1/7] Verifying AWS Identity in ${REGION} ==="
"${AWS_BIN}" sts get-caller-identity --region "${REGION}"

echo "=== [2/7] Verifying Reference Contracts & Model Bundle SHA-256 Checksums ==="
(cd "${REPO_ROOT}/docs/reference/contracts-v2.1" && shasum -a 256 -c SHA256SUMS)
(cd "${REPO_ROOT}/ml/artifacts/v1.0.0" && shasum -a 256 -c manifest.sha256)

echo "=== [3/7] Staging Lean Lambda Source & Validating SAM Template ==="
"${REPO_ROOT}/infrastructure/scripts/stage_lambda_src.sh"
(cd "${REPO_ROOT}/infrastructure" && SAM_CLI_TELEMETRY=0 "${SAM_BIN}" validate --lint --region "${REGION}")

echo "=== [4/7] Building SAM Lambda Artifacts (x86_64, python3.12) ==="
(cd "${REPO_ROOT}/infrastructure" && SAM_CLI_TELEMETRY=0 "${SAM_BIN}" build --template-file template.yaml)

echo "=== [5/7] Deploying CloudFormation Stack (${STACK_NAME}) to ${REGION} ==="
(cd "${REPO_ROOT}/infrastructure" && SAM_CLI_TELEMETRY=0 "${SAM_BIN}" deploy \
  --config-file samconfig.toml \
  --no-confirm-changeset \
  --region "${REGION}" \
  --stack-name "${STACK_NAME}")

echo "=== [6/7] Uploading Verified Model Bundle v1.0.0 to Private S3 Model Registry ==="
MODEL_BUCKET="$("${AWS_BIN}" cloudformation describe-stacks \
  --stack-name "${STACK_NAME}" \
  --region "${REGION}" \
  --query "Stacks[0].Outputs[?OutputKey=='ModelRegistryBucketName'].OutputValue" \
  --output text)"

"${AWS_BIN}" s3 sync "${REPO_ROOT}/ml/artifacts/v1.0.0/" "s3://${MODEL_BUCKET}/artifacts/v1.0.0/" --region "${REGION}"

echo "=== [7/7] Building & Uploading React Operator Dashboard to Private S3 Origin (CloudFront OAC) ==="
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
