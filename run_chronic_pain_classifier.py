#!/usr/bin/env python3
# =========================================================
# Model   10: Chronic Pain Classifier
# Domain : Health & Medicine
# File   : chronic_pain_classifier.onnx
# Output : pain_score
# =========================================================
# Classifies whether a patient's pain profile suggests chronic vs acute pain patterns.
#
# Input features (shape [1, 5]):
#   [0] duration_norm                  — Pain duration in months / 12
#   [1] intensity                      — Pain intensity VAS 0–10 / 10
#   [2] functional_impact              — Functional impairment 0–1
#   [3] sleep_impact                   — Sleep disruption due to pain 0–1
#   [4] mood_impact                    — Mood/emotional impact 0–1
#
# Score < 0.5 → ACUTE / TRANSIENT ✅
# Score ≥ 0.5 → CHRONIC / PERSISTENT ⚠️
#
# Run : py run_chronic_pain_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chronic_pain_classifier.onnx")

print(f"\nLoading chronic_pain_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "CHRONIC / PERSISTENT ⚠️" if score >= 0.5 else "ACUTE / TRANSIENT ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Chronic Pain Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Recent injury", "values": [0.0, 0.6, 0.2, 0.1, 0.1], "expected": "ACUTE"},
    {"label": "Chronic pain patient", "values": [0.9, 0.7, 0.8, 0.8, 0.8], "expected": "CHRONIC"},
    {"label": "Sub-acute borderline", "values": [0.3, 0.5, 0.4, 0.4, 0.4], "expected": "CHRONIC"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: duration_norm, intensity, functional_impact, sleep_impact, mood_impact\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
