# SONICFLOW — Privacy, Security & Responsible AI Governance (`PRIVACY.md`)

## 1. Local-First Media Privacy (PRD §15.1)
- Raw audio and video remain on the edge device by default and are never uploaded to S3, IoT Core, SQS, Lambda, DynamoDB, CloudWatch logs, or browser storage during normal operation.
- The Edge Agent enforces a strict outgoing payload firewall (`assert_no_raw_media_in_payload`, `<= 32 KB`, `TC-022`) that blocks raw media bytes, base64 frames, PCM buffers, speech transcripts, or biometric identifiers.
- Pedestrian tracklet IDs are ephemeral, session-local integers (maximum 2.0-second unassociated buffer age) and are purged when a session ends.

## 2. Security Controls (PRD §15.2)
- Per-device X.509 certificate authentication to AWS IoT Core with device-scoped topic policies (`infrastructure/policies/iot_device_policy.json`).
- Amazon Cognito JWT authentication on API Gateway HTTP API with server-side station/zone authorization (`backend/api_lambda/auth.py`).
- Private S3 buckets (`BlockPublicAcls: true`, `BlockPublicPolicy: true`) with CloudFront Origin Access Control (OAC).
