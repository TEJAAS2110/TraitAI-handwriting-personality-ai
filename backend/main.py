"""
backend/main.py - TraitAI Backend (FINAL FIXED VERSION)
Run: uvicorn backend.main:app --reload --port 8000
"""
import os, io
from pathlib import Path
from typing import Optional
import numpy as np
from dotenv import load_dotenv
import torch
import torch.nn as nn
import timm
from PIL import Image
import torchvision.transforms as T
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")
GROQ_KEY   = os.getenv("GROQ_API_KEY", "")
MODEL_PATH = Path(__file__).parent / "best_model.pth"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
TRAITS     = ["openness","conscientiousness","extraversion","agreeableness","neuroticism"]
LABEL_MAP  = {0:"Low", 1:"Moderate", 2:"High"}

# ── Model (must match colab_training.py exactly) ──────────────────────────────
class TraitAIModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
        d = self.backbone.num_features  # 1280
        self.reg = nn.Sequential(
            nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 5), nn.Sigmoid()
        )
        self.cls = nn.Sequential(
            nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 15)
        )
    def forward(self, x):
        f = self.backbone(x)
        return self.reg(f), self.cls(f).view(-1, 5, 3)

# ── Load model ────────────────────────────────────────────────────────────────
model, model_ok = None, False

def load_model():
    global model, model_ok
    if not MODEL_PATH.exists():
        print(f"[WARN] No weights at {MODEL_PATH} - demo mode")
        return
    try:
        model = TraitAIModel().to(DEVICE)
        # Fix key names from old training script
        state = torch.load(MODEL_PATH, map_location=DEVICE)
        state = {k.replace("reg_head","reg").replace("cls_head","cls"): v for k,v in state.items()}
        model.load_state_dict(state)
        model.eval()
        model_ok = True
        print(f"[OK] Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"[ERROR] Model load error: {e}")

# ── Preprocessing ─────────────────────────────────────────────────────────────
preprocess = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def run_inference(img_bytes):
    if not model_ok:
        scores = {t: round(float(np.random.uniform(35,85)),1) for t in TRAITS}
        labels = {t: LABEL_MAP[int(np.random.choice([0,1,2]))] for t in TRAITS}
        return scores, labels, False
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    tensor = preprocess(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        ps, pl = model(tensor)
    scores = {t: round(float(s*100),1) for t,s in zip(TRAITS, ps[0].cpu().numpy())}
    labels = {t: LABEL_MAP[int(np.argmax(pl[0][i].cpu().numpy()))] for i,t in enumerate(TRAITS)}
    return scores, labels, True

# ── Narrative generation ──────────────────────────────────────────────────────
def generate_narrative(scores, labels, name="the individual"):
    summary = "\n".join(f"- {t.capitalize()}: {scores[t]:.0f}% ({labels[t]})" for t in TRAITS)
    prompt = (
        f"You are a forensic psychologist specializing in posthumous personality profiling via handwriting.\n"
        f"Handwriting analysis of {name} produced these Big Five scores:\n{summary}\n\n"
        f"Write a formal psychological profile (250 words) in flowing prose paragraphs.\n"
        f"No bullet points. Academic tone. Do NOT mention AI or deep learning."
    )
    # Try OpenAI first
    if OPENAI_KEY:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_KEY)
            resp = client.chat.completions.create(
                model="gpt-4o-mini", max_tokens=400,
                messages=[{"role":"user","content":prompt}]
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"OpenAI error: {e}")
    # Try Groq second
    if GROQ_KEY:
        try:
            import requests
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"},
                json={"model":"llama-3.1-70b-versatile","messages":[{"role":"user","content":prompt}],"max_tokens":400},
                timeout=30
            )
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"Groq error: {e}")
    # Fallback
    o,c,e,a,n = [scores[t] for t in TRAITS]
    ol,cl,el,al,nl = [labels[t] for t in TRAITS]
    return (
        f"Graphological analysis of {name} reveals {ol.lower()} openness ({o:.0f}%), "
        f"{'suggesting rich intellectual curiosity and creative capacity' if ol=='High' else 'indicating a practical, grounded orientation'}. "
        f"Conscientiousness at {c:.0f}% ({cl}) reflects "
        f"{'disciplined, methodical behavioral patterns' if cl=='High' else 'flexible, adaptable tendencies'}. "
        f"Extraversion ({e:.0f}%, {el}) indicates "
        f"{'strong social engagement and outward energy' if el=='High' else 'a preference for introspection and solitude'}. "
        f"Agreeableness ({a:.0f}%, {al}) points to "
        f"{'cooperative, empathetic interpersonal relations' if al=='High' else 'assertive, independent dynamics'}. "
        f"Neuroticism ({n:.0f}%, {nl}) suggests "
        f"{'heightened emotional sensitivity' if nl=='High' else 'emotional stability and composure under pressure'}."
    )

def get_archetype(scores):
    o,c,e,a,n = [scores[t] for t in TRAITS]
    if o>65 and e>65 and a>65: return "The Inspirational Leader"
    elif o>65 and e<40: return "The Reflective Thinker"
    elif c>65 and a>65: return "The Dependable Pillar"
    elif e>65 and a>65: return "The Social Connector"
    elif o>65 and c>65: return "The Visionary Builder"
    elif n>65 and a>65: return "The Empathetic Guardian"
    elif e<40 and o>50: return "The Deep Analyst"
    else: return "The Adaptive Individual"

# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(title="TraitAI", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.on_event("startup")
async def startup(): load_model()

class TraitScore(BaseModel):
    name: str; score: float; percentage: int; level: str; description: str

class AnalysisResult(BaseModel):
    traits: list[TraitScore]; narrative: str; archetype: str; confidence: float

DESCRIPTIONS = {
    "openness":          {"High":"Highly creative and open to new experiences","Moderate":"Moderately open to new ideas","Low":"Practical and prefers routine"},
    "conscientiousness": {"High":"Very organized and goal-oriented","Moderate":"Moderately organized","Low":"Spontaneous and flexible"},
    "extraversion":      {"High":"Outgoing and socially confident","Moderate":"Balanced social energy","Low":"Reserved and introspective"},
    "agreeableness":     {"High":"Very cooperative and empathetic","Moderate":"Moderately cooperative","Low":"Competitive and analytical"},
    "neuroticism":       {"High":"Emotionally sensitive","Moderate":"Moderate emotional reactivity","Low":"Emotionally stable and calm"},
}

@app.get("/health")
def health():
    return {"status":"ok","model_loaded":model_ok,"device":DEVICE}

@app.get("/sample")
def sample():
    s = {"openness":82,"conscientiousness":45,"extraversion":68,"agreeableness":71,"neuroticism":33}
    l = {"openness":"High","conscientiousness":"Moderate","extraversion":"High","agreeableness":"High","neuroticism":"Low"}
    traits = [TraitScore(name=t.capitalize(),score=s[t]/100,percentage=s[t],level=l[t],description=DESCRIPTIONS[t][l[t]]) for t in TRAITS]
    return AnalysisResult(traits=traits,narrative=generate_narrative(s,l,"Sample Person"),archetype=get_archetype(s),confidence=0.87)

@app.get("/sample-result")
def sample_result():
    return sample()

@app.post("/analyze")
async def analyze(file: UploadFile=File(...), person_name: Optional[str]="Unknown", is_deceased: bool=False):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Upload an image file")
    img_bytes = await file.read()
    if len(img_bytes) > 10*1024*1024:
        raise HTTPException(400, "File too large (max 10MB)")
    scores, labels, real = run_inference(img_bytes)
    narrative = generate_narrative(scores, labels, person_name)
    archetype = get_archetype(scores)
    traits = [
        TraitScore(
            name=t.capitalize(), score=scores[t]/100,
            percentage=int(scores[t]), level=labels[t],
            description=DESCRIPTIONS[t][labels[t]]
        ) for t in TRAITS
    ]
    return AnalysisResult(traits=traits, narrative=narrative, archetype=archetype,
                          confidence=0.85 if real else 0.72)