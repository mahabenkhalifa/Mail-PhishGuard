import html
import os
import json
import joblib
import pandas as pd
import streamlit as st

from src.prediction import predict_email

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Mail-PhishGuard | AI Cyber Defense",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# Custom CSS (Aggressive Hiding of Top Bar, Colorful Theme, White Header)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    /* --- HIDE STREAMLIT TOP HEADER & DEPLOY BUTTON (Aggressive) --- */
    header { visibility: hidden !important; display: none !important; }
    [data-testid="stHeader"] { visibility: hidden !important; display: none !important; }
    [data-testid="stToolbar"] { visibility: hidden !important; display: none !important; }
    [data-testid="stDecoration"] { visibility: hidden !important; display: none !important; }
    [data-testid="stStatusWidget"] { visibility: hidden !important; display: none !important; }
    #MainMenu { visibility: hidden !important; display: none !important; }
    .stDeployButton { display: none !important; }
    button[kind="header"] { display: none !important; }
    
    /* Remove top padding added by Streamlit */
    .block-container { padding-top: 2rem !important; }

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    
    /* Colorful subtle background */
    .stApp {
        background: linear-gradient(135deg, #F4F7FC 0%, #E8F0FE 100%);
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E0E6ED;
        box-shadow: 4px 0 15px rgba(0,0,0,0.03);
    }
    
    /* Top Header White Band */
    .top-header-band {
        background: #FFFFFF;
        padding: 1.5rem 2rem;
        border-radius: 12px;
        border-bottom: 5px solid #0A66C2;
        box-shadow: 0 10px 25px -5px rgba(10, 102, 194, 0.15);
        display: flex;
        align-items: center;
        margin-bottom: 2rem;
    }
    .top-header-band h1 {
        color: #0B1F3A;
        margin: 0;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .top-header-band p {
        color: #0A66C2;
        margin: 0;
        font-weight: 600;
        margin-left: 1rem;
        padding-left: 1rem;
        border-left: 2px solid #E0E6ED;
    }

    /* Modern Cards & Color Variants */
    .pg-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px -3px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        border: 1px solid #F0F4F8;
    }
    .pg-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.1);
    }
    
    /* Colored Borders for Metric Cards */
    .card-blue { border-top: 5px solid #0A66C2; }
    .card-green { border-top: 5px solid #2E7D32; }
    .card-red { border-top: 5px solid #D32F2F; }
    .card-purple { border-top: 5px solid #8E24AA; }
    .card-amber { border-top: 5px solid #F57F17; }
    
    .pg-title { color: #0B1F3A; font-weight: 800; margin-bottom: 0.5rem; }
    .pg-subtitle { color: #5A6B7E; font-size: 0.95rem; font-weight: 400; }
    
    /* Threat Level Boxes */
    .pg-critical { background: linear-gradient(135deg, #FFEBEE 0%, #FFCDD2 100%); border-left: 6px solid #B71C1C; color: #B71C1C; padding: 1.5rem; border-radius: 8px; box-shadow: 0 4px 12px rgba(211, 47, 47, 0.15); }
    .pg-high { background: linear-gradient(135deg, #FFF3E0 0%, #FFE0B2 100%); border-left: 6px solid #E65100; color: #E65100; padding: 1.5rem; border-radius: 8px; box-shadow: 0 4px 12px rgba(230, 81, 0, 0.15); }
    .pg-medium { background: linear-gradient(135deg, #FFFDE7 0%, #FFF59D 100%); border-left: 6px solid #F57F17; color: #F57F17; padding: 1.5rem; border-radius: 8px; box-shadow: 0 4px 12px rgba(245, 127, 23, 0.15); }
    .pg-low { background: linear-gradient(135deg, #F0FDF4 0%, #DCFCE7 100%); border-left: 6px solid #2E7D32; color: #1B5E20; padding: 1.5rem; border-radius: 8px; box-shadow: 0 4px 12px rgba(46, 125, 50, 0.15); }
    
    /* Tags */
    .pg-pill { display: inline-block; background: #E3F2FD; color: #0A66C2; border-radius: 999px; padding: 0.3rem 1rem; margin: 0.2rem; font-size: 0.85rem; font-weight: 600; }
    .pg-pill-danger { background: #FFEBEE; color: #D32F2F; border: 1px solid #FFCDD2; }
    .pg-pill-warning { background: #FFF3E0; color: #E65100; border: 1px solid #FFE0B2; }
    .pg-pill-success { background: #E8F5E9; color: #2E7D32; border: 1px solid #C8E6C9; }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #0A66C2 0%, #084A8F 100%);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        box-shadow: 0 4px 10px rgba(10, 102, 194, 0.3);
        transition: all 0.2s ease;
    }
    .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 6px 15px rgba(10, 102, 194, 0.4); }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Helpers & Session State
# ---------------------------------------------------------------------------
MODEL_DIR = "models"
EVAL_PATH = os.path.join(MODEL_DIR, "evaluation_results.joblib")

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

@st.cache_resource
def load_evaluation():
    if not os.path.exists(EVAL_PATH): return None
    return joblib.load(EVAL_PATH)

def metric_card(label: str, value: str, color_class: str = "card-blue"):
    st.markdown(f"""
        <div class="pg-card {color_class}" style="text-align:center; padding: 1.2rem;">
            <div style="font-size:1.8rem; font-weight:800; color:#0B1F3A;">{value}</div>
            <div style="color:#5A6B7E; font-size:0.8rem; text-transform:uppercase; letter-spacing:0.05em; margin-top:0.3rem;">{label}</div>
        </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Top Header White Band
# ---------------------------------------------------------------------------
st.markdown("""
    <div class="top-header-band">
        <h1>🛡️ Mail-PhishGuard</h1>
        <p>Enterprise AI Threat Detection</p>
    </div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    "<h2 style='color:#0B1F3A; margin-bottom:0; font-weight:800;'>🛡️ Mail-PhishGuard</h2>"
    "<p style='color:#0A66C2; font-size:0.85rem; font-weight:600;'>AI Cyber Defense System</p>",
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home Dashboard", "📧 Email Scanner", "📁 Batch Analysis", "📊 Model Performance", "ℹ️ About"],
)

st.sidebar.markdown("---")
st.sidebar.info("🔒 **Privacy First:** Emails are processed locally in memory. No data is sent to external servers.")

# ---------------------------------------------------------------------------
# PAGE: HOME
# ---------------------------------------------------------------------------
if page == "🏠 Home Dashboard":
    st.markdown("""<div class="pg-card" style="background: linear-gradient(135deg, #0B1F3A 0%, #1E3A8A 100%); color: white; padding: 3rem; border: none;"><h1 style="color: white; font-size: 2.5rem; margin-bottom: 0.5rem; font-weight:800;">Welcome to Mail-PhishGuard</h1><p style="font-size: 1.1rem; opacity: 0.9; font-weight:400;">Empowering security teams with machine learning to detect phishing attacks in real-time.</p></div>""", unsafe_allow_html=True)
    
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Detection Engine", "TF-IDF + ML", "card-blue")
    with c2: metric_card("Heuristics", "URL & Text", "card-purple")
    with c3: metric_card("Privacy", "100% Local", "card-green")
    
    st.markdown("""<div class="pg-card"><h3 class="pg-title">Why Phishing Detection is Critical</h3><p class="pg-subtitle">Phishing remains the #1 entry point for cyber attacks. Attackers use psychological manipulation and urgent language to steal credentials. Mail-PhishGuard analyzes the linguistic patterns of an email to provide a fast, second-opinion verdict before a user clicks a malicious link.</p></div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# PAGE: EMAIL SCANNER
# ---------------------------------------------------------------------------
elif page == "📧 Email Scanner":
    st.markdown("<h2 class='pg-title'>📧 Analyze Single Email</h2>", unsafe_allow_html=True)
    st.markdown("<p class='pg-subtitle'>Paste an email body to instantly detect phishing patterns and threat indicators.</p>", unsafe_allow_html=True)
    
    email_text = st.text_area("Email Content", height=200, placeholder="Paste the raw email text here...")

    if st.button("🚀 Run Threat Analysis", type="primary"):
        if not email_text.strip():
            st.warning("⚠️ Please provide email text.")
        else:
            with st.spinner("Analyzing linguistic patterns and threat intel..."):
                try:
                    res = predict_email(email_text)
                    st.session_state.scan_history.append({"subject": res["headers"]["subject"], "danger": res["danger"]["level"]})

                    # Danger Score Box
                    level = res["danger"]["level"]
                    score = res["danger"]["score"]
                    box_class = f"pg-{level.lower()}"
                    st.markdown(f"""
                        <div class="{box_class}">
                            <h2 style="margin:0; font-weight:800;">Threat Level: {level} ({score}/100)</h2>
                            <p style="margin-top:0.5rem; margin-bottom:0; font-size:1.1rem;">ML Verdict: <b>{res['label']}</b> (Confidence: {res['confidence']:.1%})</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.write("")
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        st.markdown("### 📋 Metadata")
                        st.markdown(f"**From:** `{html.escape(res['headers']['from'])}`")
                        st.markdown(f"**Subject:** `{html.escape(res['headers']['subject'])}`")
                        if res["obfuscation"]["caps_ratio"] > 0.3:
                            st.error("🚨 Warning: High volume of ALL CAPS detected.")
                        if res["obfuscation"]["excessive_punct"]:
                            st.error("🚨 Warning: Excessive punctuation (!!! or ???) detected.")
                            
                    with col2:
                        st.markdown("### 🔗 Indicators of Compromise (IoCs)")
                        if res["suspicious_phrases"]:
                            st.markdown("".join(f'<span class="pg-pill pg-pill-danger">{html.escape(p)}</span>' for p in res["suspicious_phrases"]), unsafe_allow_html=True)
                        if res["urls"]:
                            for u in res["urls"]:
                                color = "pg-pill-danger" if u["threat"] == "High" else "pg-pill-warning" if u["threat"] == "Medium" else "pg-pill-success"
                                st.markdown(f'<span class="pg-pill {color}">[{u["threat"]}] {html.escape(u["url"])}</span> <small style="color:#5A6B7E;">({u["reason"]})</small><br>', unsafe_allow_html=True)
                        if not res["suspicious_phrases"] and not res["urls"]:
                            st.write("No suspicious indicators found.")

                    # Export Reports
                    st.write("")
                    st.markdown("---")
                    st.markdown("### 📥 Export Incident Report")
                    col_exp1, col_exp2 = st.columns(2)
                    with col_exp1:
                        txt_report = f"MAIL-PHISHGUARD REPORT\nLevel: {level} ({score}/100)\nVerdict: {res['label']}\nFrom: {res['headers']['from']}\nSubject: {res['headers']['subject']}"
                        st.download_button("📄 Download TXT Report", txt_report, "report.txt", "text/plain", use_container_width=True)
                    with col_exp2:
                        json_report = json.dumps(res, indent=4)
                        st.download_button("💻 Download JSON Payload", json_report, "report.json", "application/json", use_container_width=True)

                except Exception as e:
                    st.error(f"Error: {e}")

# ---------------------------------------------------------------------------
# PAGE: BATCH ANALYSIS
# ---------------------------------------------------------------------------
elif page == "📁 Batch Analysis":
    st.markdown("<h2 class='pg-title'>📁 Batch Email Analysis</h2>", unsafe_allow_html=True)
    st.markdown("<p class='pg-subtitle'>Upload a CSV file containing multiple emails to analyze them at once. The CSV must have a `text` column.</p>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            if "text" in df.columns and st.button("Run Batch Scan", type="primary"):
                with st.spinner("Processing batch..."):
                    predictions, scores = [], []
                    for text in df["text"].fillna(""):
                        try:
                            res = predict_email(str(text))
                            predictions.append(f"{res['label']} ({res['danger']['level']})")
                            scores.append(res['danger']['score'])
                        except:
                            predictions.append("Error")
                            scores.append(0)
                    df["Verdict"], df["Danger_Score"] = predictions, scores
                    st.success("Batch analysis complete!")
                    st.dataframe(df[["text", "Verdict", "Danger_Score"]].head(100), use_container_width=True)
                    st.download_button("📥 Download Full Results (CSV)", df.to_csv(index=False).encode('utf-8'), "batch_results.csv", "text/csv")
        except Exception as e:
            st.error(f"Error processing file: {e}")

# ---------------------------------------------------------------------------
# PAGE: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
elif page == "📊 Model Performance":
    st.markdown("<h2 class='pg-title'>📊 Machine Learning Metrics</h2>", unsafe_allow_html=True)
    evaluation = load_evaluation()
    if evaluation is None:
        st.warning("Model data not found. Please run `python -m src.train_model` first.")
    else:
        best = evaluation["best_model"]; results = evaluation["results"]
        st.success(f"🏆 Active Model: **{best}**")
        
    
    
        st.markdown("### Visualizations")
        col_l, col_r = st.columns(2)
        with col_l:
            if os.path.exists("models/class_distribution.png"): st.image("models/class_distribution.png", use_container_width=True)
        with col_r:
            if os.path.exists("models/model_comparison.png"): st.image("models/model_comparison.png", use_container_width=True)
        if os.path.exists("models/confusion_matrices.png"): st.image("models/confusion_matrices.png", use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE: ABOUT
# ---------------------------------------------------------------------------
elif page == "ℹ️ About":
    st.markdown("""<div class="pg-card"><h2 class="pg-title">About Mail-PhishGuard</h2><p class="pg-subtitle">Mail-PhishGuard is an AI-powered cybersecurity tool designed to detect phishing emails using NLP and classical Machine Learning.</p><hr><h4>How it Works:</h4><ul><li><b>Text Cleaning:</b> HTML tags, scripts, and punctuation are stripped.</li><li><b>TF-IDF Vectorization:</b> Converts text into a numerical matrix, weighting rare, discriminative words higher.</li><li><b>Classification:</b> A Multinomial Naive Bayes model (selected for its high phishing recall) analyzes the vector.</li><li><b>Threat Intel:</b> Regex and URL parsing provide supplementary flags to the analyst.</li></ul><hr><h4>Security & Privacy:</h4><p>Mail-PhishGuard runs completely locally. Email content is never sent to external APIs, and scanned text is immediately discarded from memory after the result is rendered. Links and attachments are never executed.</p><hr><h4>Limitations:</h4><p>Predictions are probabilistic. A "Legitimate" result does not guarantee safety. The model does not analyze attachment binaries, email headers, or sender reputation.</p></div>""", unsafe_allow_html=True)