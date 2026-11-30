"""CLI entrypoint to generate SONICFLOW-INDIA-PILOT-v1, train models, run ablation, and package v1.0.0 bundle."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.fusion.trainer import train_and_package_model_bundle, verify_model_bundle_integrity


def main() -> None:
    bundle_dir = REPO_ROOT / "ml" / "artifacts" / "v1.0.0"
    report = train_and_package_model_bundle(bundle_dir)
    bundle_meta = verify_model_bundle_integrity(bundle_dir)
    print(f"Successfully packaged & verified model bundle v{bundle_meta['bundleVersion']} at {bundle_dir}")
    print(json.dumps(report["modalityAblation"], indent=2))


if __name__ == "__main__":
    main()
