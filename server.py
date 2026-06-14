"""
CervixScan AI — FastAPI Backend v3
Longer Gemini reports, lower confidence thresholds, pros/cons included
"""
import os, io, json, uuid, datetime
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch, torch.nn as nn
from torchvision.models import resnet18, vgg16, densenet121, efficientnet_b0
from torchvision import transforms
from PIL import Image
import google.generativeai as genai
from sqlalchemy import create_engine, Column, String, Float, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

MODEL_PATH = "best_cnn.pth"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_KEY_HERE")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 96
CHANNEL_MEAN = [0.575, 0.573, 0.687]
CHANNEL_STD = [0.217, 0.194, 0.198]
CLASS_NAMES = ["Dyskeratotic","Koilocytotic","Metaplastic","Parabasal","Superficial-Intermediate"]

CLINICAL_MAP = {
    "Dyskeratotic": {"category":"Abnormal","risk_level":"HIGH","risk_score":3,
        "clinical_meaning":"Abnormal keratinisation of cervical epithelial cells indicating potential precancerous squamous cell changes",
        "hpv_association":"Strong association with high-risk HPV strains (HPV-16, HPV-18)",
        "follow_up":["Colposcopy within 2-4 weeks","HPV DNA genotyping","Cervical biopsy if indicated","Follow-up Pap in 3-6 months"]},
    "Koilocytotic": {"category":"Abnormal","risk_level":"HIGH","risk_score":3,
        "clinical_meaning":"Cells showing perinuclear halos — direct cytopathic effect of active HPV infection",
        "hpv_association":"Direct indicator of active HPV infection; perinuclear clearing is pathognomonic",
        "follow_up":["HPV genotyping","Colposcopy examination","Follow-up Pap in 6 months","Consider HPV vaccination"]},
    "Metaplastic": {"category":"Normal","risk_level":"LOW","risk_score":1,
        "clinical_meaning":"Normal squamous metaplasia in the cervical transformation zone — healthy physiological process",
        "hpv_association":"No direct association",
        "follow_up":["Routine Pap every 3 years","Annual gynaecological check-up","HPV co-testing every 5 years (30-65)"]},
    "Parabasal": {"category":"Abnormal","risk_level":"MODERATE","risk_score":2,
        "clinical_meaning":"Immature epithelial cells; may indicate atrophy, inflammation, or early dysplastic changes",
        "hpv_association":"Indirect; may warrant further investigation",
        "follow_up":["Repeat Pap in 6-12 months","Hormonal evaluation","Gynaecological consultation"]},
    "Superficial-Intermediate": {"category":"Normal","risk_level":"LOW","risk_score":1,
        "clinical_meaning":"Healthy mature squamous epithelial cells indicating normal well-estrogenised cervix",
        "hpv_association":"No association",
        "follow_up":["Routine screening every 3 years","Regular wellness check-ups","Stay current with HPV vaccination"]},
}

TRIAGE_HIGH = 0.70
TRIAGE_MEDIUM = 0.40

engine = create_engine("sqlite:///./cervixscan.db", echo=False)
Base = declarative_base()
Session = sessionmaker(bind=engine)

class ScreeningRecord(Base):
    __tablename__ = "screenings"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    predicted_class = Column(String); confidence = Column(Float)
    risk_level = Column(String); triage_level = Column(String)
    category = Column(String); probabilities = Column(Text)
    gemini_report = Column(Text)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
Base.metadata.create_all(engine)

# Models
class ScratchCNN(nn.Module):
    def __init__(s,n=5):
        super().__init__()
        s.features=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),nn.Dropout(.2),nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),nn.Dropout(.3),nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(),nn.MaxPool2d(2))
        s.classifier=nn.Sequential(nn.Flatten(),nn.Linear(128*12*12,256),nn.ReLU(),nn.Dropout(.5),nn.Linear(256,n))
    def forward(s,x): return s.classifier(s.features(x))
class ResNet18Model(nn.Module):
    def __init__(s,n=5):
        super().__init__(); s.backbone=resnet18(weights=None); s.backbone.fc=nn.Sequential(nn.Dropout(.5),nn.Linear(s.backbone.fc.in_features,n))
    def forward(s,x): return s.backbone(x)
class VGG16Model(nn.Module):
    def __init__(s,n=5):
        super().__init__(); s.backbone=vgg16(weights=None); s.backbone.classifier=nn.Sequential(nn.Linear(512*3*3,512),nn.ReLU(),nn.Dropout(.5),nn.Linear(512,256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,n)); s.backbone.avgpool=nn.AdaptiveAvgPool2d((3,3))
    def forward(s,x): return s.backbone(x)
class DenseNet121Model(nn.Module):
    def __init__(s,n=5):
        super().__init__(); s.backbone=densenet121(weights=None); f=s.backbone.classifier.in_features; s.backbone.classifier=nn.Sequential(nn.Dropout(.4),nn.Linear(f,n))
    def forward(s,x): return s.backbone(x)
class EfficientNetB0Model(nn.Module):
    def __init__(s,n=5):
        super().__init__(); s.backbone=efficientnet_b0(weights=None); f=s.backbone.classifier[1].in_features; s.backbone.classifier=nn.Sequential(nn.Dropout(.4),nn.Linear(f,n))
    def forward(s,x): return s.backbone(x)

def load_model():
    sd=torch.load(MODEL_PATH,map_location=DEVICE,weights_only=True); keys=list(sd.keys())
    if any("denseblock" in k for k in keys): print(">>> DenseNet-121"); m=DenseNet121Model()
    elif "backbone.features.0.0.weight" in keys: print(">>> EfficientNet-B0"); m=EfficientNetB0Model()
    elif any("backbone.fc" in k for k in keys): print(">>> ResNet-18"); m=ResNet18Model()
    elif any("backbone.classifier.0.weight" in k for k in keys): print(">>> VGG-16"); m=VGG16Model()
    else: print(">>> Scratch CNN"); m=ScratchCNN()
    m.load_state_dict(sd); m.to(DEVICE); m.eval(); print(f">>> Loaded on {DEVICE}"); return m

preprocess = transforms.Compose([transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),transforms.ToTensor(),transforms.Normalize(CHANNEL_MEAN,CHANNEL_STD)])

# Gemini
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel("gemini-1.5-flash")

def build_prompt(pc, conf, rl, tl):
    cl = CLINICAL_MAP[pc]
    if cl["category"] == "Abnormal":
        return f"""You are CervixScan AI, an advanced clinical decision support system for cervical cancer screening.
Generate a DETAILED, COMPREHENSIVE medical report (600-800 words minimum).

PREDICTION: {pc} | Confidence: {conf:.1%} | Risk: {rl} | Category: ABNORMAL
Clinical Meaning: {cl['clinical_meaning']}
HPV Association: {cl['hpv_association']}
Follow-up: {', '.join(cl['follow_up'])}

Write ALL these sections with detailed content:

1. **📊 Screening Result Summary** — Cell type, confidence meaning, risk level explanation, why this needs attention

2. **🔬 Clinical Significance & Pathology** — What {pc} cells are, cellular morphology details, HPV connection, Bethesda classification relevance, progression pathway (Normal → LSIL → HSIL → Cancer), typical timeframe if untreated

3. **⚠️ Detailed Risk Assessment** — Why {rl} risk, consequences of ignoring, survival statistics for early detection (>90% for stage I), importance of early intervention

4. **🏥 Recommended Medical Actions** — For each test ({', '.join(cl['follow_up'])}): what it is, why needed, what to expect, preparation instructions, timeline

5. **🩺 Symptoms to Monitor** — List 6-7 symptoms with explanations: abnormal bleeding, unusual discharge, pelvic pain, pain during intercourse, post-coital bleeding, unexplained weight loss, persistent fatigue

6. **💊 Treatment Options Overview** — Observation, LEEP procedure, cryotherapy, cone biopsy, laser therapy — brief explanation and recovery time for each

7. **🛡️ Prevention & Lifestyle** — HPV vaccination (Gardasil 9), smoking cessation (2-3x risk), nutrition (folate, vitamin C, beta-carotene), exercise, sexual health, screening schedule

8. **⚖️ Pros and Cons of AI-Assisted Screening**
   PROS: Rapid results (seconds vs days), consistent reproducible analysis, accessible in resource-limited settings, cost-effective, pre-screening prioritisation
   CONS: Requires pathologist confirmation, cannot replace clinical exam, image quality affects accuracy, no patient history context, complementary tool not standalone

9. **⚠️ Medical Disclaimer** — AI tool for informational purposes only, not a diagnosis, consult gynaecologist/oncologist, don't delay medical attention, early detection saves lives

Use emojis for section headers. Write in empathetic, patient-friendly language. Be thorough and detailed. Minimum 600 words."""
    else:
        return f"""You are CervixScan AI, an advanced clinical decision support system.
Generate a DETAILED medical report (400-500 words minimum).

PREDICTION: {pc} | Confidence: {conf:.1%} | Risk: {rl} | Category: NORMAL
Clinical Meaning: {cl['clinical_meaning']}

Write ALL these sections with detailed content:

1. **📊 Screening Result Summary** — Cell type, confidence, reassurance this is NORMAL and healthy

2. **🔬 Detailed Explanation** — What {pc} cells are, why they indicate healthy cervix, role in cervical anatomy, transformation zone significance

3. **📅 Screening Guidelines** — Pap every 3 years (21-29), HPV co-testing every 5 years (30-65), when to reduce frequency, importance of continued screening even with normal results

4. **🛡️ Preventive Health** — HPV vaccination check (Gardasil 9, up to age 45), nutrition (folate, vitamin C, beta-carotene), exercise, smoking avoidance, sexual health, annual wellness exam

5. **⚖️ Pros and Cons of AI Screening**
   PROS: Instant peace of mind, consistent analysis, accessible and cost-effective, encourages screening habits, detects subtle patterns
   CONS: Needs clinical confirmation, cannot assess other health aspects, image quality matters, doesn't replace pelvic exam, complementary tool

6. **⚠️ Important Notice** — AI tool for informational purposes, continue regular check-ups, report unusual symptoms promptly

Use emojis for headers. Warm, reassuring language. Minimum 400 words. Celebrate the normal finding while emphasising prevention."""

async def generate_report(pc, conf, rl, tl):
    try:
        r = gemini_model.generate_content(build_prompt(pc, conf, rl, tl))
        return r.text
    except Exception as e:
        return f"**Result**: {pc} ({conf:.1%}, {rl})\n\nReport unavailable. Consult a healthcare professional.\nError: {e}"

def classify_image(model, image):
    t = preprocess(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        p = torch.softmax(model(t), dim=1).squeeze().cpu().numpy()
    idx = p.argmax(); pc = CLASS_NAMES[idx]; conf = float(p[idx]); cl = CLINICAL_MAP[pc]
    if conf >= TRIAGE_HIGH: tl, ta = "HIGH_CONFIDENCE", "Auto-generate report"
    elif conf >= TRIAGE_MEDIUM: tl, ta = "MEDIUM_CONFIDENCE", "Flag for review"
    else: tl, ta = "LOW_CONFIDENCE", "Suggest re-upload"
    return {"predicted_class":pc,"confidence":conf,"probabilities":{n:float(v) for n,v in zip(CLASS_NAMES,p)},
            "category":cl["category"],"risk_level":cl["risk_level"],"risk_score":cl["risk_score"],
            "triage_level":tl,"triage_action":ta,"follow_up":cl["follow_up"]}

app = FastAPI(title="CervixScan AI", version="3.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
model = None

@app.on_event("startup")
async def startup():
    global model; model = load_model()

@app.get("/api/health")
async def health(): return {"status":"healthy","model_loaded":model is not None}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"): raise HTTPException(400,"Upload an image")
    try: image = Image.open(io.BytesIO(await file.read()))
    except: raise HTTPException(400,"Cannot read image")
    result = classify_image(model, image)
    report = await generate_report(result["predicted_class"], result["confidence"], result["risk_level"], result["triage_level"])
    if result["triage_level"] == "LOW_CONFIDENCE":
        report = f"⚠️ LOW CONFIDENCE ({result['confidence']:.1%}): Results need extra caution. Consider a clearer image.\n\n{report}"
    session = Session()
    try:
        rec = ScreeningRecord(predicted_class=result["predicted_class"],confidence=result["confidence"],
            risk_level=result["risk_level"],triage_level=result["triage_level"],category=result["category"],
            probabilities=json.dumps(result["probabilities"]),gemini_report=report)
        session.add(rec); session.commit(); rid = rec.id
    finally: session.close()
    return {**result,"id":rid,"report":report}

@app.get("/api/history")
async def history(limit:int=20):
    session = Session()
    try:
        recs = session.query(ScreeningRecord).order_by(ScreeningRecord.timestamp.desc()).limit(limit).all()
        return [{"id":r.id,"predicted_class":r.predicted_class,"confidence":r.confidence,"risk_level":r.risk_level,
                "triage_level":r.triage_level,"category":r.category,"report":r.gemini_report,"timestamp":r.timestamp.isoformat()} for r in recs]
    finally: session.close()

if __name__=="__main__":
    import uvicorn; uvicorn.run(app, host="0.0.0.0", port=8000)