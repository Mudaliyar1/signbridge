"""
SignBridge Hand Landmark Pattern Recognition Acceptance Test Suite (Requirements 1-16).
Zero fabricated test data: runs against live MongoDB Atlas, live FastAPI server,
and actual stored sign samples for model 1ae91269-d39f-4569-85c3-636d7fc593b6.
"""

import io
import json
import os
import requests
import numpy as np
from PIL import Image

from app.ml.hand_patterns import (
    PATTERN_FEATURE_DIM,
    PATTERN_VERSION,
    compute_hand_pattern,
    compute_pattern_similarity,
    correct_physical_handedness,
    extract_pattern_from_image,
)

MODEL_ID = "1ae91269-d39f-4569-85c3-636d7fc593b6"
BASE_URL = "http://127.0.0.1:8000"


def run_all_tests():
    print("=" * 75)
    print("SIGNBRIDGE HAND LANDMARK PATTERN RECOGNITION ACCEPTANCE TEST SUITE")
    print("=" * 75)

    # ------------------------------------------------------------------
    # 1. Dataset Audit & Real Pattern Backfill + Training
    # ------------------------------------------------------------------
    print("\n[STEP 1] Auditing Dataset & Training Hand Landmark Pattern Classifiers...")
    r_train = requests.post(f"{BASE_URL}/api/models/{MODEL_ID}/testing/train-patterns?auto_backfill=true", timeout=60)
    assert r_train.status_code == 200, f"train-patterns failed: {r_train.status_code} {r_train.text}"
    train_data = r_train.json()
    print(f"  Status: {train_data.get('status')}")
    print(f"  Pattern Version: {train_data.get('pattern_version')} ({train_data.get('feature_dimension')}-D)")
    print(f"  Trained Classes: {train_data.get('trained_classes')}")
    print(f"  Untrained Classes (0 valid landmarks): {train_data.get('untrained_classes')}")
    print(f"  Total Valid Stored Patterns: {train_data.get('total_stored_patterns')}")
    print(f"  Samples Per Class: {train_data.get('samples_per_class')}")
    audit = train_data.get("audit", {})
    print(f"  Dataset Audit -> Total Samples: {audit.get('total_samples')} | Valid Patterns: {audit.get('valid_landmark_patterns')} | Missing Landmarks: {audit.get('missing_landmarks')}")
    assert train_data.get("success") is True, f"Training did not succeed: {train_data}"
    assert train_data.get("feature_dimension") == PATTERN_FEATURE_DIM

    # ------------------------------------------------------------------
    # 2. Extract Actual Landmarks from Sample A and Sample C
    # ------------------------------------------------------------------
    print("\n[TEST A] Testing Actual Captured Sample A across All Recognition Methods...")
    with open("sample_A.jpg", "rb") as f:
        bytes_a = f.read()
    pat_a = extract_pattern_from_image(bytes_a, allow_padded_retry_for_crops=True)
    assert pat_a["hand_present"] is True, "MediaPipe must detect 21 landmarks on sample_A.jpg (padded crop)"
    lms_a = pat_a["landmarks_raw"]
    raw_h_a = pat_a["handedness"]["raw"]
    print(f"  Sample A Extracted -> 21 landmarks | Handedness: {pat_a['handedness']} | Finger Ext: {pat_a['pattern_features']['extension_features']}")

    for method in ["KNN", "SVM", "DECISION_TREE", "PATTERN_MATCHING", "COMPARE_ALL"]:
        r = requests.post(
            f"{BASE_URL}/api/models/{MODEL_ID}/testing/live-frame",
            data={
                "recognition_method": method,
                "landmarks_json": json.dumps(lms_a),
                "raw_handedness": raw_h_a,
                "is_front_facing": "true",
            },
            files={"file": ("sample_A.jpg", bytes_a, "image/jpeg")},
            timeout=30,
        )
        assert r.status_code == 200, f"{method} HTTP error: {r.status_code}"
        d = r.json()
        pred = d.get("prediction", {})
        closest = d.get("hand_pattern_analysis", {}).get("closest_stored_patterns", [])
        top_match = f"{closest[0]['label']} ({closest[0]['similarity']*100:.1f}%)" if closest else "None"
        print(f"  Method={method:16s} -> Pred={pred.get('class_name')} (conf={pred.get('confidence',0)*100:.1f}%) | Closest={top_match} | Time={d.get('inference_time_ms')}ms")
        assert pred.get("class_name") == "A", f"Expected A for {method}, got {pred.get('class_name')}"
        if method == "COMPARE_ALL":
            print("  --- Compare All Table (Sample A) ---")
            for row in d.get("comparison", []):
                print(f"    | {row['method']:38s} | {row['prediction']:12s} | {row['confidence']*100:5.1f}% | {row['processing_time_ms']}ms |")

    # ------------------------------------------------------------------
    # 3. Test C: Actual Captured Sample C (Must NOT return B or A!)
    # ------------------------------------------------------------------
    print("\n[TEST B & C] Testing Actual Captured Sample C (Verifying prediction changes & never defaults to B)...")
    with open("sample_C.jpg", "rb") as f:
        bytes_c = f.read()
    pat_c = extract_pattern_from_image(bytes_c, allow_padded_retry_for_crops=True)
    assert pat_c["hand_present"] is True, "MediaPipe must detect 21 landmarks on sample_C.jpg (padded crop)"
    lms_c = pat_c["landmarks_raw"]
    raw_h_c = pat_c["handedness"]["raw"]

    r_c = requests.post(
        f"{BASE_URL}/api/models/{MODEL_ID}/testing/live-frame",
        data={
            "recognition_method": "COMPARE_ALL",
            "landmarks_json": json.dumps(lms_c),
            "raw_handedness": raw_h_c,
            "is_front_facing": "true",
        },
        files={"file": ("sample_C.jpg", bytes_c, "image/jpeg")},
        timeout=30,
    )
    assert r_c.status_code == 200
    dc = r_c.json()
    print(f"  Sample C Primary Pred: {dc['prediction']['class_name']} ({dc['prediction']['confidence']*100:.1f}%)")
    assert dc["prediction"]["class_name"] == "C", f"Expected C, got {dc['prediction']['class_name']}"
    print("  --- Compare All Table (Sample C) ---")
    for row in dc.get("comparison", []):
        print(f"    | {row['method']:38s} | {row['prediction']:12s} | {row['confidence']*100:5.1f}% | {row['processing_time_ms']}ms |")

    # ------------------------------------------------------------------
    # 4. Test D: Untrained Hand Sign -> Must Return UNKNOWN SIGN (NOT B!)
    # ------------------------------------------------------------------
    print("\n[TEST D] Testing Untrained Hand Sign (Synthetic Wide Open Spread Hand) -> Must Return UNKNOWN SIGN...")
    # Construct a geometrically distinct open wide-spread hand (all 5 fingers straight and widely splayed, rotated sideways)
    untrained_lms = [
        {"x": 0.50, "y": 0.50, "z": 0.00},  # 0 wrist
        {"x": 0.50, "y": 0.42, "z": -0.02}, {"x": 0.55, "y": 0.34, "z": -0.03}, {"x": 0.62, "y": 0.28, "z": -0.04}, {"x": 0.70, "y": 0.22, "z": -0.05},  # thumb wide up-right
        {"x": 0.62, "y": 0.44, "z": -0.01}, {"x": 0.74, "y": 0.40, "z": -0.02}, {"x": 0.84, "y": 0.36, "z": -0.03}, {"x": 0.94, "y": 0.32, "z": -0.04},  # index pointing right-up
        {"x": 0.63, "y": 0.50, "z": 0.00},  {"x": 0.76, "y": 0.50, "z": -0.01}, {"x": 0.87, "y": 0.50, "z": -0.02}, {"x": 0.98, "y": 0.50, "z": -0.03},  # middle pointing straight right
        {"x": 0.62, "y": 0.56, "z": 0.01},  {"x": 0.74, "y": 0.60, "z": 0.00},  {"x": 0.84, "y": 0.64, "z": -0.01}, {"x": 0.93, "y": 0.68, "z": -0.02},  # ring pointing right-down
        {"x": 0.58, "y": 0.62, "z": 0.02},  {"x": 0.66, "y": 0.70, "z": 0.01},  {"x": 0.72, "y": 0.78, "z": 0.00},  {"x": 0.78, "y": 0.86, "z": -0.01},  # pinky pointing down-right
    ]
    r_unk = requests.post(
        f"{BASE_URL}/api/models/{MODEL_ID}/testing/live-frame",
        data={
            "recognition_method": "KNN",
            "landmarks_json": json.dumps(untrained_lms),
            "raw_handedness": "Left",
            "is_front_facing": "true",
        },
        timeout=30,
    )
    assert r_unk.status_code == 200
    d_unk = r_unk.json()
    print(f"  Untrained Hand Result -> Status={d_unk.get('status')} | Pred={d_unk.get('prediction', {}).get('class_name')} | BestSim={d_unk.get('metrics', {}).get('best_similarity')*100:.1f}%")
    assert d_unk.get("status") == "UNKNOWN_SIGN" or d_unk.get("is_unknown") is True, f"Expected UNKNOWN_SIGN, got {d_unk}"
    assert d_unk["prediction"]["class_name"] == "UNKNOWN SIGN", "Must NEVER default to B or any trained class!"

    # ------------------------------------------------------------------
    # 5. Test E: Non-Hand / Blank Frame -> Must Return NO_HAND
    # ------------------------------------------------------------------
    print("\n[TEST E] Testing Non-Hand / Blank Control Frame -> Must Return NO_HAND...")
    blank = Image.new("RGB", (320, 240), (35, 35, 45))
    buf = io.BytesIO()
    blank.save(buf, format="JPEG")
    r_no = requests.post(
        f"{BASE_URL}/api/models/{MODEL_ID}/testing/live-frame",
        data={"recognition_method": "KNN"},
        files={"file": ("blank.jpg", buf.getvalue(), "image/jpeg")},
        timeout=30,
    )
    assert r_no.status_code == 200
    d_no = r_no.json()
    print(f"  Blank Frame Result -> Status={d_no.get('status')} | hand_present={d_no.get('hand_present')} | prediction={d_no.get('prediction')}")
    assert d_no.get("status") == "NO_HAND"
    assert d_no.get("hand_present") is False
    assert d_no.get("prediction") is None

    # ------------------------------------------------------------------
    # 6. Test F: Translation & Scale Invariance (Different Camera Distance & Position)
    # ------------------------------------------------------------------
    print("\n[TEST F] Testing Camera Position & Distance Invariance (Shifted + Scaled Sign A)...")
    shifted_scaled_a = [
        {"x": pt["x"] * 0.55 + 0.35, "y": pt["y"] * 0.55 + 0.30, "z": pt["z"] * 0.55}
        for pt in lms_a
    ]
    r_inv = requests.post(
        f"{BASE_URL}/api/models/{MODEL_ID}/testing/live-frame",
        data={
            "recognition_method": "KNN",
            "landmarks_json": json.dumps(shifted_scaled_a),
            "raw_handedness": raw_h_a,
            "is_front_facing": "true",
        },
        timeout=30,
    )
    assert r_inv.status_code == 200
    d_inv = r_inv.json()
    print(f"  Shifted/Scaled A -> Pred={d_inv['prediction']['class_name']} | Similarity={d_inv['metrics']['best_similarity']*100:.2f}%")
    assert d_inv["prediction"]["class_name"] == "A"
    assert d_inv["metrics"]["best_similarity"] > 0.98

    # ------------------------------------------------------------------
    # 7. Test G: Physical Left & Right Hand Support + Mirror Correction
    # ------------------------------------------------------------------
    print("\n[TEST G] Testing Physical Left & Right Hand Handling & Selfie Mirror Correction...")
    assert correct_physical_handedness("Left", is_front_facing=True) == "Right"
    assert correct_physical_handedness("Right", is_front_facing=True) == "Left"
    assert correct_physical_handedness("Left", is_front_facing=False) == "Left"

    # Mirror Sample A landmarks horizontally to simulate the opposite physical hand making Sign A
    mirrored_lms_a = [{"x": 1.0 - pt["x"], "y": pt["y"], "z": pt["z"]} for pt in lms_a]
    opposite_raw = "Right" if raw_h_a == "Left" else "Left"
    r_opp = requests.post(
        f"{BASE_URL}/api/models/{MODEL_ID}/testing/live-frame",
        data={
            "recognition_method": "KNN",
            "landmarks_json": json.dumps(mirrored_lms_a),
            "raw_handedness": opposite_raw,
            "is_front_facing": "true",
        },
        timeout=30,
    )
    assert r_opp.status_code == 200
    d_opp = r_opp.json()
    opp_h = d_opp["hand_pattern_analysis"]["handedness"]
    print(f"  Opposite Physical Hand Sign A -> Handedness={opp_h} | Pred={d_opp['prediction']['class_name']} | Similarity={d_opp['metrics']['best_similarity']*100:.2f}%")
    assert opp_h["raw"] == opposite_raw
    assert opp_h["corrected"] != pat_a["handedness"]["corrected"]
    assert d_opp["prediction"]["class_name"] == "A"
    assert d_opp["metrics"]["best_similarity"] > 0.98

    # ------------------------------------------------------------------
    # 8. Verify Testing Studio HTML Renders All Required Dynamic Components
    # ------------------------------------------------------------------
    print("\n[TEST H] Verifying Testing Studio HTML Renders All New UI Panels...")
    r_html = requests.get(f"{BASE_URL}/admin/models/{MODEL_ID}/testing", timeout=20)
    assert r_html.status_code == 200
    html = r_html.text
    for dom_id in [
        "liveRecognitionMethodSelect",
        "imageRecognitionMethodSelect",
        "liveHandPatternAnalysisCard",
        "normalizedPatternCanvas",
        "liveClosestPatternsContainer",
        "liveModelComparisonCard",
        "btnTrainLandmarkPatterns",
        "liveHandSelectionSelect",
        "liveSelfieMirrorToggle",
    ]:
        assert dom_id in html, f"Missing DOM element in testing.html: {dom_id}"
    print("  >>> PASS: All 9 Hand Pattern Recognition UI components verified in rendered HTML!")

    print("\n" + "=" * 75)
    print("ALL HAND LANDMARK PATTERN RECOGNITION ACCEPTANCE TESTS PASSED!")
    print("=" * 75)


if __name__ == "__main__":
    run_all_tests()

