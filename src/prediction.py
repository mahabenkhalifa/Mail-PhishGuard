import os
import re
import joblib

MODEL_PATH = os.path.join("models", "phishguard_pipeline.joblib")
_model = None

SUSPICIOUS_PHRASES = [
    "urgent", "verify your account", "click here", "reset your password",
    "suspended", "unusual activity", "confirm your identity", "bank account",
    "credit card", "social security", "wire transfer", "act now",
    "limited time", "exclusive offer", "winner", "prize", "congratulations",
    "claim now", "unauthorized", "update your information", "validate",
]

SHORTENERS = ["bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly"]
SUSPICIOUS_TLDS = [".xyz", ".top", ".ru", ".cn", ".tk", ".ml", ".ga", ".cf", ".gq"]

def load_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Model not found. Run `python -m src.train_model` first.")
        _model = joblib.load(MODEL_PATH)
    return _model

def find_suspicious_phrases(text: str) -> list:
    lowered = text.lower()
    found = [phrase for phrase in SUSPICIOUS_PHRASES if phrase in lowered]
    return list(dict.fromkeys(found))

def extract_headers(text: str) -> dict:
    from_match = re.search(r'(?i)^from:\s*(.+)$', text, re.MULTILINE)
    subj_match = re.search(r'(?i)^subject:\s*(.+)$', text, re.MULTILINE)
    return {
        "from": from_match.group(1).strip() if from_match else "Not found",
        "subject": subj_match.group(1).strip() if subj_match else "Not found"
    }

def analyze_urls(text: str) -> list:
    url_pattern = re.compile(r'(https?://[^\s]+|www\.[^\s]+)')
    urls = list(set(re.findall(url_pattern, text)))
    analyzed_urls = []
    for url in urls:
        threat_level, reason = "Low", "Normal link"
        lowered = url.lower()
        if re.search(r'https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', lowered):
            threat_level, reason = "High", "IP address used instead of domain name"
        elif any(short in lowered for short in SHORTENERS):
            threat_level, reason = "Medium", "URL shortener hides destination"
        elif any(lowered.split('/')[2].endswith(tld) if len(lowered.split('/')) > 2 else False for tld in SUSPICIOUS_TLDS):
            threat_level, reason = "High", "Suspicious Top-Level Domain (TLD)"
        analyzed_urls.append({"url": url, "threat": threat_level, "reason": reason})
    return analyzed_urls

def detect_obfuscation(text: str) -> dict:
    """Detect heuristic text manipulation (ALL CAPS, excessive punctuation)."""
    words = text.split()
    if not words: return {"caps_ratio": 0, "excessive_punct": False}
    
    # Calculate percentage of ALL CAPS words (length > 3)
    caps_words = sum(1 for w in words if w.isupper() and len(w) > 3)
    caps_ratio = caps_words / len(words)
    
    # Check for excessive exclamation marks or question marks
    excessive_punct = bool(re.search(r'[!?]{3,}', text))
    
    return {"caps_ratio": caps_ratio, "excessive_punct": excessive_punct}

def calculate_danger_score(ml_probability: float, urls: list, obfuscation: dict) -> dict:
    """Calculate a composite 0-100 Danger Score based on ML + Heuristics."""
    score = int(ml_probability * 100) # Base score from ML
    
    # Add points for high/medium threat URLs
    for u in urls:
        if u["threat"] == "High": score += 15
        elif u["threat"] == "Medium": score += 5
        
    # Add points for obfuscation
    if obfuscation["caps_ratio"] > 0.3: score += 10
    if obfuscation["excessive_punct"]: score += 5
    
    # Cap at 100
    score = min(score, 100)
    
    if score >= 80: level = "Critical"
    elif score >= 60: level = "High"
    elif score >= 30: level = "Medium"
    else: level = "Low"
    
    return {"score": score, "level": level}

def predict_email(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Email text cannot be empty.")

    model = load_model()
    probabilities = model.predict_proba([text])[0]
    prediction = model.predict([text])[0]

    label = "Phishing" if prediction == 1 else "Legitimate"
    confidence = float(max(probabilities))
    
    phishing_probability = 0.0
    if hasattr(model, "classes_"):
        classes = list(model.classes_)
        if 1 in classes:
            phishing_probability = float(probabilities[classes.index(1)])

    urls = analyze_urls(text)
    obfuscation = detect_obfuscation(text)
    danger = calculate_danger_score(phishing_probability, urls, obfuscation)

    return {
        "label": label,
        "confidence": confidence,
        "phishing_probability": phishing_probability,
        "suspicious_phrases": find_suspicious_phrases(text),
        "headers": extract_headers(text),
        "urls": urls,
        "obfuscation": obfuscation,
        "danger": danger
    }