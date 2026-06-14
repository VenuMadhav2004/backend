"""
CervixScan AI — FastAPI Backend (Auto-Detect Model)
=====================================================
Supports ALL 5 models from the notebook. Automatically detects
which architecture is inside best_cnn.pth and loads it.

Run:  python server.py
"""

import os, io, json, uuid, datetime
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn
from torchvision.models import (
    resnet18, vgg16, densenet121, efficientnet_b0,
)
from torchvision import transforms
from PIL import Image
import google.generativeai as genai
from sqlalchemy import create_engine, Column, String, Float, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
MODEL_PATH      = "best_cnn.pth"
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY", "YOUR_KEY_HERE")
DATABASE_URL    = "sqlite:///./cervixscan.db"
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE      = 96
CHANNEL_MEAN    = [0.575, 0.573, 0.687]
CHANNEL_STD     = [0.217, 0.194, 0.198]

CLASS_NAMES = [
    "Dyskeratotic", "Koilocytotic", "Metaplastic",
    "Parabasal", "Superficial-Intermediate",
]

CLINICAL_MAP = {
    "Dyskeratotic": {
        "category": "Abnormal", "risk_level": "HIGH", "risk_score": 3,
        "clinical_meaning": "Abnormal keratinisation of cervical epithelial cells",
        "hpv_association": "Strong association with high-risk HPV strains",
        "follow_up": ["Colposcopy", "HPV DNA testing", "Cervical biopsy"],
    },
    "Koilocytotic": {
        "category": "Abnormal", "risk_level": "HIGH", "risk_score": 3,
        "clinical_meaning": "Direct cytopathic effect of HPV infection",
        "hpv_association": "Direct indicator of active HPV infection",
        "follow_up": ["Colposcopy", "HPV genotyping", "Follow-up Pap in 6 months"],
    },
    "Metaplastic": {
        "category": "Normal", "risk_level": "LOW", "risk_score": 1,
        "clinical_meaning": "Normal squamous metaplasia in transformation zone",
        "hpv_association": "No direct association",
        "follow_up": ["Routine screening in 3 years"],
    },
    "Parabasal": {
        "category": "Abnormal", "risk_level": "MODERATE", "risk_score": 2,
        "clinical_meaning": "Presence of immature epithelial cells",
        "hpv_association": "Indirect association; may indicate atrophy or dysplasia",
        "follow_up": ["Repeat Pap smear in 6-12 months", "Hormonal evaluation"],
    },
    "Superficial-Intermediate": {
        "category": "Normal", "risk_level": "LOW", "risk_score": 1,
        "clinical_meaning": "Healthy mature squamous epithelial cells",
        "hpv_association": "No association",
        "follow_up": ["Routine screening in 3 years"],
    },
}

TRIAGE_HIGH   = 0.90
TRIAGE_MEDIUM = 0.75

# ═══════════════════════════════════════════════════════════════
# DATABASE
# ═══════════════════════════════════════════════════════════════
engine  = create_engine(DATABASE_URL, echo=False)
Base    = declarative_base()
Session = sessionmaker(bind=engine)

class ScreeningRecord(Base):
    __tablename__ = "screenings"
    id              = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    predicted_class = Column(String, nullable=False)
    confidence      = Column(Float, nullable=False)
    risk_level      = Column(String, nullable=False)
    triage_level    = Column(String, nullable=False)
    category        = Column(String, nullable=False)
    probabilities   = Column(Text)
    gemini_report   = Column(Text)
    timestamp       = Column(DateTime, default=datetime.datetime.utcnow)

Base.metadata.create_all(engine)

# ═══════════════════════════════════════════════════════════════
# ALL 5 MODEL ARCHITECTURES (exact copy from your notebook)
# ═══════════════════════════════════════════════════════════════

class ScratchCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.20),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.30),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 12 * 12, 256), nn.ReLU(), nn.Dropout(0.50),
            nn.Linear(256, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.features(x))


class ResNet18Model(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = resnet18(weights=None)
        in_feat = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_feat, num_classes),
        )
    def forward(self, x):
        return self.backbone(x)


class VGG16Model(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = vgg16(weights=None)
        self.backbone.classifier = nn.Sequential(
            nn.Linear(512 * 3 * 3, 512),
            nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )
        self.backbone.avgpool = nn.AdaptiveAvgPool2d((3, 3))
    def forward(self, x):
        return self.backbone(x)


class DenseNet121Model(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = densenet121(weights=None)
        in_feat = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_feat, num_classes),
        )
    def forward(self, x):
        return self.backbone(x)


class EfficientNetB0Model(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = efficientnet_b0(weights=None)
        in_feat = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_feat, num_classes),
        )
    def forward(self, x):
        return self.backbone(x)


# ═══════════════════════════════════════════════════════════════
# AUTO-DETECT MODEL FROM .pth FILE
# ═══════════════════════════════════════════════════════════════

def load_model():
    """Auto-detect which of the 5 architectures is in best_cnn.pth"""
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    keys = list(state_dict.keys())
    first_key = keys[0]

    # Detect by inspecting state_dict key patterns
    if any("denseblock" in k for k in keys):
        print(">>> Detected: DenseNet-121")
        model = DenseNet121Model(num_classes=5)
    elif any("backbone.classifier.1" in k for k in keys) and "backbone.features.0.0.weight" in keys:
        print(">>> Detected: EfficientNet-B0")
        model = EfficientNetB0Model(num_classes=5)
    elif first_key.startswith("backbone.") and any("backbone.fc" in k for k in keys):
        print(">>> Detected: ResNet-18")
        model = ResNet18Model(num_classes=5)
    elif any("backbone.classifier.0.weight" in k for k in keys) and any("backbone.features.0.weight" in k for k in keys):
        print(">>> Detected: VGG-16")
        model = VGG16Model(num_classes=5)
    elif first_key.startswith("features."):
        print(">>> Detected: Scratch CNN")
        model = ScratchCNN(num_classes=5)
    else:
        raise RuntimeError(
            f"Cannot detect model architecture. First key: {first_key}\n"
            f"Make sure best_cnn.pth is from your Kaggle notebook."
        )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    print(f">>> Model loaded successfully on {DEVICE}")
    return model


# ═══════════════════════════════════════════════════════════════
# PREPROCESSING (must match training)
# ═══════════════════════════════════════════════════════════════

preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=CHANNEL_MEAN, std=CHANNEL_STD),
])

# ═══════════════════════════════════════════════════════════════
# GEMINI REPORT GENERATION
# ═══════════════════════════════════════════════════════════════

genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel("gemini-1.5-flash")


def build_prompt(predicted_class, confidence, risk_level, triage_level):
    clinical = CLINICAL_MAP[predicted_class]

    if clinical["category"] == "Abnormal":
        return f"""You are CervixScan AI, a clinical decision support system for cervical cancer screening.

PREDICTION: {predicted_class} | Confidence: {confidence:.1%} | Risk: {risk_level} | Triage: {triage_level}
CATEGORY: ABNORMAL
CLINICAL MEANING: {clinical['clinical_meaning']}
HPV ASSOCIATION: {clinical['hpv_association']}
FOLLOW-UP: {', '.join(clinical['follow_up'])}

Generate a structured medical report with these sections:
1. **Screening Result Summary** — predicted cell type, confidence, abnormal finding
2. **Clinical Significance** — what {predicted_class} cells indicate in patient-friendly language
3. **Recommended Actions** — specific follow-up tests with brief explanations
4. **Symptoms to Monitor** — 3-5 symptoms to watch for
5. **Important Notice** — AI screening tool disclaimer, consult healthcare professional

Use empathetic, clear language. Keep under 350 words. Mention early detection improves outcomes."""
    else:
        return f"""You are CervixScan AI, a clinical decision support system for cervical cancer screening.

PREDICTION: {predicted_class} | Confidence: {confidence:.1%} | Risk: {risk_level} | Triage: {triage_level}
CATEGORY: NORMAL
CLINICAL MEANING: {clinical['clinical_meaning']}

Generate a structured medical report with these sections:
1. **Screening Result Summary** — predicted cell type, confidence, normal finding
2. **What This Means** — explain in reassuring language
3. **Routine Screening Schedule** — recommend regular Pap smear screening
4. **Preventive Health Tips** — 3-4 cervical health tips
5. **Important Notice** — AI screening tool disclaimer

Use warm, reassuring language. Keep under 250 words."""


async def generate_report(predicted_class, confidence, risk_level, triage_level):
    try:
        prompt = build_prompt(predicted_class, confidence, risk_level, triage_level)
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return (
            f"**Screening Result**: {predicted_class} "
            f"(Confidence: {confidence:.1%}, Risk: {risk_level})\n\n"
            f"AI report generation temporarily unavailable. "
            f"Please consult a healthcare professional.\n\nError: {str(e)}"
        )


# ═══════════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════════

def classify_image(model, image):
    img_tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    pred_idx = probs.argmax()
    predicted_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])
    clinical = CLINICAL_MAP[predicted_class]

    if confidence >= TRIAGE_HIGH:
        triage_level, triage_action = "HIGH_CONFIDENCE", "Auto-generate report"
    elif confidence >= TRIAGE_MEDIUM:
        triage_level, triage_action = "MEDIUM_CONFIDENCE", "Flag for clinical review"
    else:
        triage_level, triage_action = "LOW_CONFIDENCE", "Suggest re-upload"

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": {n: float(p) for n, p in zip(CLASS_NAMES, probs)},
        "category": clinical["category"],
        "risk_level": clinical["risk_level"],
        "risk_score": clinical["risk_score"],
        "triage_level": triage_level,
        "triage_action": triage_action,
        "follow_up": clinical["follow_up"],
    }


# ═══════════════════════════════════════════════════════════════
# FASTAPI APP
# ═══════════════════════════════════════════════════════════════

app = FastAPI(title="CervixScan AI", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

model = None

@app.on_event("startup")
async def startup():
    global model
    model = load_model()


@app.get("/api/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Upload an image file (JPEG, PNG, BMP)")

    try:
        image = Image.open(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(400, "Could not read the uploaded image")

    result = classify_image(model, image)

    if result["triage_level"] != "LOW_CONFIDENCE":
        report = await generate_report(
            result["predicted_class"], result["confidence"],
            result["risk_level"], result["triage_level"])
    else:
        report = ("Confidence below 75%. Please re-upload a clearer image "
                  "or consult a healthcare professional.")

    session = Session()
    try:
        record = ScreeningRecord(
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            risk_level=result["risk_level"],
            triage_level=result["triage_level"],
            category=result["category"],
            probabilities=json.dumps(result["probabilities"]),
            gemini_report=report)
        session.add(record)
        session.commit()
        record_id = record.id
    finally:
        session.close()

    return {**result, "id": record_id, "report": report}


@app.get("/api/history")
async def history(limit: int = 20):
    session = Session()
    try:
        records = (session.query(ScreeningRecord)
                   .order_by(ScreeningRecord.timestamp.desc())
                   .limit(limit).all())
        return [{
            "id": r.id, "predicted_class": r.predicted_class,
            "confidence": r.confidence, "risk_level": r.risk_level,
            "triage_level": r.triage_level, "category": r.category,
            "report": r.gemini_report,
            "timestamp": r.timestamp.isoformat(),
        } for r in records]
    finally:
        session.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)