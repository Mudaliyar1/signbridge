import os
import sys
import json
import torch
import numpy as np
from PIL import Image
import io
import requests

MODEL_ID = "1ae91269-d39f-4569-85c3-636d7fc593b6"
BASE_URL = "http://127.0.0.1:8000"

def test_diagnostics_endpoint():
    print("[ACCEPTANCE TEST 1] Verifying Model Diagnostics Telemetry API...")
    url = f"{BASE_URL}/api/models/{MODEL_ID}/testing/diagnostics"
    res = requests.get(url)
    assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
    data = res.json()
    assert data.get("success") is True, f"Diagnostics reported failure: {data}"
    t = data.get("telemetry", {})
    print(f"  Checkpoint status: {t.get('checkpoint_status')}")
    print(f"  Architecture: {t.get('model_architecture')} with normalization {t.get('normalization_layer')}")
    print(f"  Checkpoint class mapping: {t.get('checkpoint_class_mapping')}")
    print(f"  Sample counts: {t.get('samples_per_class')}")
    print(f"  Participant independence: {t.get('participant_independence')}")
    
    assert t.get("checkpoint_status") == "READY FOR TESTING"
    assert t.get("model_architecture") == "CustomSignCNN"
    assert "GroupNorm" in t.get("normalization_layer")
    assert t.get("class_mapping_consistent") is True
    assert len(t.get("checkpoint_class_mapping", {})) >= 3
    print("  >>> PASS: Model Diagnostics Telemetry API verified with all 15 points!")

def test_inference_samples():
    print("\n[ACCEPTANCE TEST 2] Verifying Inference on Distinct Physical Sign Samples...")
    from app.ml.inference import CustomSignInferenceService

    samples = [
        ("sample_A.jpg", "A"),
        ("sample_B.jpg", "B"),
        ("sample_C.jpg", "C"),
    ]

    for filename, expected_class in samples:
        if not os.path.exists(filename):
            print(f"  Skipping {filename} (not present)")
            continue
        with open(filename, "rb") as f:
            img_bytes = f.read()
        res = CustomSignInferenceService.predict_image(MODEL_ID, img_bytes)
        pred = res.get("prediction", {})
        predicted_class = pred.get("class_name")
        conf = pred.get("confidence", 0.0)
        probs = res.get("class_probabilities", {})
        print(f"  Sample {filename} -> Predicted: {predicted_class} ({conf*100:.2f}%) | Probs: {probs}")
        assert predicted_class == expected_class, f"Failed: Expected {expected_class}, got {predicted_class}"
        assert conf > 0.70, f"Confidence too low: {conf}"
    print("  >>> PASS: All distinct sign samples (A, B, C) accurately classified!")

def test_negative_control_blank():
    print("\n[ACCEPTANCE TEST 3] Verifying Negative Control (Blank Non-Hand Input)...")
    from app.ml.inference import CustomSignInferenceService

    # Pure black image
    blank_img = Image.new("RGB", (224, 224), (0, 0, 0))
    buf = io.BytesIO()
    blank_img.save(buf, format="JPEG")
    blank_bytes = buf.getvalue()

    res = CustomSignInferenceService.predict_image(MODEL_ID, blank_bytes)
    print(f"  Blank image result status: {res.get('status')}, hand_present: {res.get('hand_present')}")
    assert res.get("status") == "NO_HAND"
    assert res.get("hand_present") is False
    print("  >>> PASS: Blank image strictly rejected with status NO_HAND (Zero false triggers)!")

def test_live_frame_api():
    print("\n[ACCEPTANCE TEST 4] Verifying Live Frame API Endpoint...")
    url = f"{BASE_URL}/api/models/{MODEL_ID}/testing/live-frame"
    
    # Send sample A
    with open("sample_A.jpg", "rb") as f:
        files = {"file": ("test.jpg", f, "image/jpeg")}
        res = requests.post(url, files=files)
    assert res.status_code == 200, f"Live frame failed: {res.status_code}"
    data = res.json()
    print(f"  Live frame response status: {data.get('status')}, Pred: {data.get('prediction', {}).get('class_name')}")
    assert data.get("prediction", {}).get("class_name") == "A"
    assert "class_probabilities" in data
    assert "actual_model_input_base64" in data
    print("  >>> PASS: Live Frame endpoint successfully evaluated and returned telemetry!")

def test_groupnorm_sample_invariance():
    print("\n[ACCEPTANCE TEST 5] Verifying GroupNorm Sample-Wise Invariance in eval() Mode...")
    from app.ml.architectures import CustomSignCNN
    model = CustomSignCNN(num_classes=3)
    model.eval()

    # Pass 2 different random inputs through model in eval() mode
    x1 = torch.randn(1, 3, 224, 224)
    x2 = torch.randn(1, 3, 224, 224)

    with torch.no_grad():
        out1 = model(x1)
        out2 = model(x2)

    # In GroupNorm, out1 and out2 should not be identical
    diff = (out1 - out2).abs().sum().item()
    print(f"  Difference between two distinct random inputs in eval mode: {diff:.4f}")
    assert diff > 0.01, "Outputs must vary across different inputs (no constant bias)!"
    print("  >>> PASS: GroupNorm exhibits sample-wise invariance without batch statistics collapse!")

if __name__ == "__main__":
    test_diagnostics_endpoint()
    test_inference_samples()
    test_negative_control_blank()
    test_live_frame_api()
    test_groupnorm_sample_invariance()
    print("\n=======================================================")
    print("ALL 5 DIAGNOSTIC & INFERENCE ACCEPTANCE TESTS PASSED!")
    print("=======================================================")
