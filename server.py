"""
CervixScan AI — FastAPI Backend
================================
This server loads the EfficientNet-B0 model (best_cnn.pth) and provides:
  1. Image classification into 5 cervical cell types
  2. Confidence-based clinical triage (HIGH / MEDIUM / LOW)
  3. Risk stratification (3-tier: LOW / MODERATE / HIGH)
  4. Gemini 1.5 Flash AI report generation
  5. SQLite screening history logging

Run:  uvicorn server:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import io
import json
import uuid
import datetime
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0
from torchvision import transforms
from PIL import Image
import google.generativeai as genai
from sqlalchemy import create_engine, Column, String, Float, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker


# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

MODEL_PATH = "best_cnn.pth"                    # Your trained model
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
DATABASE_URL = "sqlite:///./cervixscan.db"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 96
CHANNEL_MEAN = [0.575, 0.573, 0.687]
CHANNEL_STD = [0.217, 0.194, 0.198]

CLASS_NAMES = [
    "Dyskeratotic",
    "Koilocytotic",
    "Metaplastic",
    "Parabasal",
    "Superficial-Intermediate",
]

# ── Clinical mapping ──────────────────────────────────────────
# Maps each cell type to clinical metadata for report generation

CLINICAL_MAP = {
    "Dyskeratotic": {
        "category": "Abnormal",
        "risk_level": "HIGH",
        "risk_score": 3,
        "clinical_meaning": "Abnormal keratinisation of cervical epithelial cells",
        "hpv_association": "Strong association with high-risk HPV strains",
        "follow_up": ["Colposcopy", "HPV DNA testing", "Cervical biopsy"],
    },
    "Koilocytotic": {
        "category": "Abnormal",
        "risk_level": "HIGH",
        "risk_score": 3,
        "clinical_meaning": "Direct cytopathic effect of HPV infection",
        "hpv_association": "Direct indicator of active HPV infection",
        "follow_up": ["Colposcopy", "HPV genotyping", "Follow-up Pap in 6 months"],
    },
    "Metaplastic": {
        "category": "Normal",
        "risk_level": "LOW",
        "risk_score": 1,
        "clinical_meaning": "Normal squamous metaplasia in transformation zone",
        "hpv_association": "No direct association",
        "follow_up": ["Routine screening in 3 years"],
    },
    "Parabasal": {
        "category": "Abnormal",
        "risk_level": "MODERATE",
        "risk_score": 2,
        "clinical_meaning": "Presence of immature epithelial cells",
        "hpv_association": "Indirect association; may indicate atrophy or dysplasia",
        "follow_up": ["Repeat Pap smear in 6-12 months", "Hormonal evaluation"],
    },
    "Superficial-Intermediate": {
        "category": "Normal",
        "risk_level": "LOW",
        "risk_score": 1,
        "clinical_meaning": "Healthy mature squamous epithelial cells",
        "hpv_association": "No association",
        "follow_up": ["Routine screening in 3 years"],
    },
}

# ── Confidence triage thresholds ──────────────────────────────
TRIAGE_HIGH = 0.90      # ≥90% → auto-generate report
TRIAGE_MEDIUM = 0.75    # 75-90% → flag for clinical review
                        # <75% → low confidence, suggest re-upload


# ═══════════════════════════════════════════════════════════════
# DATABASE SETUP
# ═══════════════════════════════════════════════════════════════

engine = create_engine(DATABASE_URL, echo=False)
Base = declarative_base()
Session = sessionmaker(bind=engine)


class ScreeningRecord(Base):
    __tablename__ = "screenings"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    predicted_class = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    risk_level = Column(String, nullable=False)
    triage_level = Column(String, nullable=False)
    category = Column(String, nullable=False)
    probabilities = Column(Text)          # JSON string
    gemini_report = Column(Text)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)


Base.metadata.create_all(engine)


# ═══════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════

class EfficientNetB0Model(nn.Module):
    """Same architecture used during training — must match exactly."""
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = efficientnet_b0(weights=None)  # no download needed
        in_feat = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_feat, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


def load_model():
    """Load the trained EfficientNet-B0 model from best_cnn.pth."""
    model = EfficientNetB0Model(num_classes=5)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    print(f"Model loaded from {MODEL_PATH} on {DEVICE}")
    return model


# ── Preprocessing (must match training) ───────────────────────
preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=CHANNEL_MEAN, std=CHANNEL_STD),
])


# ═══════════════════════════════════════════════════════════════
# GEMINI AI REPORT GENERATION
# ═══════════════════════════════════════════════════════════════

genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel("gemini-3.5-flash")


def build_gemini_prompt(predicted_class: str, confidence: float,
                        risk_level: str, triage_level: str) -> str:
    """
    Structured prompt engineering for clinical report generation.

    The prompt is designed with 4 sections:
      1. CONTEXT — who the AI is and what the prediction was
      2. CLINICAL DATA — structured medical facts about the cell type
      3. OUTPUT FORMAT — exactly what sections the report must contain
      4. CONSTRAINTS — safety guardrails (not a diagnosis, etc.)
    """
    clinical = CLINICAL_MAP[predicted_class]

    # ── Abnormal cell prompt ──
    if clinical["category"] == "Abnormal":
        prompt = f"""You are CervixScan AI, a clinical decision support system for cervical cancer screening.

CONTEXT:
- A cervical cell image was analysed by an EfficientNet-B0 deep learning model
- Predicted cell type: {predicted_class}
- Confidence: {confidence:.1%}
- Risk level: {risk_level}
- Triage level: {triage_level}
- Category: ABNORMAL

CLINICAL DATA:
- Clinical meaning: {clinical['clinical_meaning']}
- HPV association: {clinical['hpv_association']}
- Recommended follow-up: {', '.join(clinical['follow_up'])}

Generate a structured medical report with these EXACT sections:

1. **Screening Result Summary** — State the predicted cell type, confidence, and that this is an ABNORMAL finding requiring attention.

2. **Clinical Significance** — Explain what {predicted_class} cells indicate in simple, patient-friendly language. Mention the HPV association.

3. **Recommended Actions** — List the specific follow-up tests ({', '.join(clinical['follow_up'])}) with a brief explanation of each test and why it's needed.

4. **Symptoms to Monitor** — List 3-5 symptoms the patient should watch for and report immediately.

5. **Important Notice** — State that this is an AI-assisted screening tool for informational purposes only and does not constitute a medical diagnosis. Advise consulting a qualified healthcare professional.

CONSTRAINTS:
- Use empathetic, reassuring but clear language
- Do not minimise the finding — be honest about the abnormality
- Keep the total report under 350 words
- Do not use overly technical medical jargon
- Include a gentle note that early detection greatly improves outcomes"""

    # ── Normal cell prompt ──
    else:
        prompt = f"""You are CervixScan AI, a clinical decision support system for cervical cancer screening.

CONTEXT:
- A cervical cell image was analysed by an EfficientNet-B0 deep learning model
- Predicted cell type: {predicted_class}
- Confidence: {confidence:.1%}
- Risk level: {risk_level}
- Triage level: {triage_level}
- Category: NORMAL

CLINICAL DATA:
- Clinical meaning: {clinical['clinical_meaning']}
- HPV association: {clinical['hpv_association']}
- Recommendation: {clinical['follow_up'][0]}

Generate a structured medical report with these EXACT sections:

1. **Screening Result Summary** — State the predicted cell type, confidence, and that this is a NORMAL finding.

2. **What This Means** — Explain what {predicted_class} cells are in simple, reassuring language.

3. **Routine Screening Schedule** — Recommend continuing regular Pap smear screening (every 3 years for ages 21-65, or as advised by their doctor).

4. **Preventive Health Tips** — Provide 3-4 actionable cervical health tips (HPV vaccination, regular check-ups, healthy lifestyle).

5. **Important Notice** — State that this is an AI-assisted screening tool for informational purposes only. Advise maintaining regular check-ups.

CONSTRAINTS:
- Use warm, reassuring language
- Keep the total report under 250 words
- Be positive but remind about the importance of continued screening"""

    return prompt


async def generate_report(predicted_class: str, confidence: float,
                          risk_level: str, triage_level: str) -> str:
    """Generate a clinical report using Gemini 1.5 Flash."""
    try:
        prompt = build_gemini_prompt(predicted_class, confidence,
                                     risk_level, triage_level)
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return (
            f"**Screening Result**: {predicted_class} "
            f"(Confidence: {confidence:.1%}, Risk: {risk_level})\n\n"
            f"AI report generation temporarily unavailable. "
            f"Please consult a healthcare professional for interpretation.\n\n"
            f"Error: {str(e)}"
        )


# ═══════════════════════════════════════════════════════════════
# INFERENCE FUNCTION
# ═══════════════════════════════════════════════════════════════

def classify_image(model, image: Image.Image) -> dict:
    """
    Run inference on a single cervical cell image.

    Returns:
        dict with keys: predicted_class, confidence, probabilities,
                        risk_level, risk_score, category, triage_level
    """
    # Preprocess
    img_tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    # Inference
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    # Prediction
    pred_idx = probs.argmax()
    predicted_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    # Clinical mapping
    clinical = CLINICAL_MAP[predicted_class]

    # Confidence-based triage
    if confidence >= TRIAGE_HIGH:
        triage_level = "HIGH_CONFIDENCE"
        triage_action = "Auto-generate report"
    elif confidence >= TRIAGE_MEDIUM:
        triage_level = "MEDIUM_CONFIDENCE"
        triage_action = "Flag for clinical review"
    else:
        triage_level = "LOW_CONFIDENCE"
        triage_action = "Suggest re-upload or manual review"

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": {name: float(p) for name, p in zip(CLASS_NAMES, probs)},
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

app = FastAPI(
    title="CervixScan AI",
    description="LLM-Augmented Cervical Cancer Screening API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model at startup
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
    """
    Main prediction endpoint.

    Accepts: multipart/form-data with 'file' (image)
    Returns: classification, confidence, risk, triage, and Gemini report
    """
    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload an image file (JPEG, PNG, BMP)")

    # Read and preprocess image
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(400, "Could not read the uploaded image")

    # Run classification
    result = classify_image(model, image)

    # Generate Gemini report (only for HIGH and MEDIUM confidence)
    if result["triage_level"] != "LOW_CONFIDENCE":
        report = await generate_report(
            result["predicted_class"],
            result["confidence"],
            result["risk_level"],
            result["triage_level"],
        )
    else:
        report = (
            "The model's confidence is below 75% for this image. "
            "We recommend re-uploading a clearer image or consulting "
            "a healthcare professional for manual screening."
        )

    # Save to database
    session = Session()
    try:
        record = ScreeningRecord(
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            risk_level=result["risk_level"],
            triage_level=result["triage_level"],
            category=result["category"],
            probabilities=json.dumps(result["probabilities"]),
            gemini_report=report,
        )
        session.add(record)
        session.commit()
        record_id = record.id
    finally:
        session.close()

    return {
        "id": record_id,
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "category": result["category"],
        "risk_level": result["risk_level"],
        "risk_score": result["risk_score"],
        "triage_level": result["triage_level"],
        "triage_action": result["triage_action"],
        "probabilities": result["probabilities"],
        "follow_up": result["follow_up"],
        "report": report,
    }


@app.get("/api/history")
async def history(limit: int = 20):
    """Return recent screening records."""
    session = Session()
    try:
        records = (
            session.query(ScreeningRecord)
            .order_by(ScreeningRecord.timestamp.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "predicted_class": r.predicted_class,
                "confidence": r.confidence,
                "risk_level": r.risk_level,
                "triage_level": r.triage_level,
                "category": r.category,
                "report": r.gemini_report,
                "timestamp": r.timestamp.isoformat(),
            }
            for r in records
        ]
    finally:
        session.close()


# ── Run directly ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
