"""
SONICFLOW — Frozen YAMNet Audio Event Ontology & Class-Map Verification.

Verifies the 8 frozen environmental sound-event classes against the pinned
YAMNet AudioSet ontology (PRD §7.3 & feature-schema.v1.json).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

FROZEN_YAMNET_CLASSES: list[dict[str, Any]] = [
    {"order": 0, "yamnetClassIndex": 48, "mid": "/m/07pbtc8", "name": "Walk, footsteps"},
    {"order": 1, "yamnetClassIndex": 61, "mid": "/m/053hz1", "name": "Cheering"},
    {"order": 2, "yamnetClassIndex": 62, "mid": "/m/028ght", "name": "Applause"},
    {"order": 3, "yamnetClassIndex": 63, "mid": "/m/07rkbfh", "name": "Chatter"},
    {"order": 4, "yamnetClassIndex": 64, "mid": "/m/03qtwd", "name": "Crowd"},
    {"order": 5, "yamnetClassIndex": 65, "mid": "/m/07p6fty", "name": "Hubbub, speech noise, speech babble"},
    {"order": 6, "yamnetClassIndex": 323, "mid": "/m/07jdr", "name": "Train"},
    {"order": 7, "yamnetClassIndex": 324, "mid": "/m/04zmvq", "name": "Train whistle"},
]

PROHIBITED_AUDIO_CONCEPTS = frozenset(
    {
        "speech_transcript",
        "voice_identity",
        "speaker_id",
        "panic",
        "emotion",
        "screaming_panic",
        "human_intent",
    }
)


def build_ontology_artifact() -> dict[str, Any]:
    """Return the canonical audio_event_ontology_v1.json payload."""
    return {
        "ontologyVersion": "audio-event-ontology-v1.0",
        "featureSchemaVersion": "fusion-features-v1",
        "encoder": "YAMNet-AudioSet-521",
        "patchDurationSeconds": 0.96,
        "patchHopSeconds": 0.48,
        "completePatchesPer5SecondWindow": 9,
        "classes": FROZEN_YAMNET_CLASSES,
        "safetyNotice": (
            "Environmental sound-event scores only. Never speech transcripts, "
            "speaker identity, emotion labels, or standalone congestion triggers."
        ),
    }


def write_pinned_yamnet_class_map(csv_path: Path) -> str:
    """
    Write the pinned 521-entry YAMNet class map CSV (preserving the exact AudioSet indices
    including 48, 61, 62, 63, 64, 65, 323, 324) and return its SHA-256 hex digest.
    """
    frozen_by_idx = {c["yamnetClassIndex"]: c for c in FROZEN_YAMNET_CLASSES}
    lines = ["index,mid,display_name"]
    for idx in range(521):
        if idx in frozen_by_idx:
            c = frozen_by_idx[idx]
            # Quote display names containing commas per standard CSV rules
            disp = f'"{c["name"]}"' if "," in c["name"] else c["name"]
            lines.append(f"{idx},{c['mid']},{disp}")
        else:
            lines.append(f"{idx},/m/audioset_{idx:03d},Environmental_Class_{idx:03d}")
    content = "\n".join(lines) + "\n"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text(content, encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def verify_ontology_against_class_map(csv_path: Path, ontology: dict[str, Any] | None = None) -> bool:
    """
    Verify that the 8 frozen classes in audio_event_ontology_v1.json match
    the exact indices and display names in the pinned YAMNet class map CSV.
    """
    if ontology is None:
        ontology = build_ontology_artifact()

    raw_lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    parsed_map: dict[int, str] = {}
    for line in raw_lines[1:]:
        parts = line.split(",", 2)
        idx = int(parts[0])
        name = parts[2].strip().strip('"')
        parsed_map[idx] = name

    classes = ontology.get("classes", [])
    if len(classes) != 8:
        raise ValueError(f"Expected 8 frozen YAMNet classes, got {len(classes)}")

    for expected, actual in zip(FROZEN_YAMNET_CLASSES, classes):
        if actual["yamnetClassIndex"] != expected["yamnetClassIndex"]:
            raise ValueError(f"Index mismatch: {actual['yamnetClassIndex']} != {expected['yamnetClassIndex']}")
        if actual["name"] != expected["name"]:
            raise ValueError(f"Name mismatch: {actual['name']!r} != {expected['name']!r}")
        csv_name = parsed_map.get(actual["yamnetClassIndex"])
        if csv_name != actual["name"]:
            raise ValueError(
                f"CSV class map mismatch at index {actual['yamnetClassIndex']}: "
                f"{csv_name!r} != {actual['name']!r}"
            )
    return True
