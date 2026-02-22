import streamlit as st
import sys
import os

# Performance Boost: Enable fast parallel downloads
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

# Add the project root to Python path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.prompt import build_prompt
from utils.inference import generate_response, load_model

st.set_page_config(page_title="MedEdge", layout="wide", page_icon="🏥")

# Premium UI Styling
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: white;
    }
    .main-header {
        font-family: 'Outfit', sans-serif;
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(to right, #00c6ff, #0072ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">🏥 MedEdge - HAI-DEF Clinical Assistant</h1>', unsafe_allow_html=True)

# Sidebar for Configuration
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/medical-doctor.png", width=100)
    st.title("Settings")
    demo_mode = st.toggle("🚀 Demo Mode (Mock AI)", value=False, help="Enable this to see the app's output immediately without waiting for the large model to download.")
    
    st.divider()
    st.info("💡 **Competition Tip:** MedGemma 1.5 4B is ~8GB. On the first run, it may take 10-20 mins to download. Demo Mode lets you see the UI results instantly!")

@st.cache_resource
def get_model():
    return load_model()

# Model Initialization
if not demo_mode:
    if 'model' not in st.session_state:
        with st.status("🚀 Initializing MedGemma 1.5 (HAI-DEF)...", expanded=True) as status:
            st.write("Checking local cache...")
            model, tokenizer = get_model()
            st.session_state.model = model
            st.session_state.tokenizer = tokenizer
            status.update(label="✅ MedGemma Ready!", state="complete", expanded=False)
else:
    st.warning("⚠️ Running in Demo Mode with Mock AI output.")

patient_case = st.text_area("Enter Patient Case / Clinical Findings", height=250, placeholder="Example: 45yo male with chest pain radiating to the left arm...")

if st.button("✨ Analyze Clinical Case"):
    if not patient_case:
        st.warning("Please enter a patient case first.")
    else:
        with st.spinner("🤖 MedGemma is analyzing the clinical data..."):
            if demo_mode:
                import time
                import json
                time.sleep(2) # Simulate AI thinking
                # Mock high-quality output aligned with your prompt
                output_json = {
                    "chief_complaint": "Acute onset chest pain",
                    "extracted_symptoms": ["chest pain", "radiation to left arm", "shortness of breath", "diaphoresis"],
                    "vitals_summary": "Stable, BP 130/85, HR 92",
                    "differential_diagnosis": [
                        {"condition": "Acute Coronary Syndrome", "reasoning": "Classic presentation of radiating chest pain and diaphoresis."},
                        {"condition": "Stable Angina", "reasoning": "Needs to be ruled out against more acute causes."},
                        {"condition": "Musculoskeletal Pain", "reasoning": "Less likely given the radiation and severity."}
                    ],
                    "red_flags": ["Radiation to left arm", "Sudden onset"],
                    "soap_note": {
                        "subjective": "Patient reports 8/10 chest pain for 30 mins...",
                        "objective": "Tachycardic, appears distressed.",
                        "assessment": "Possible Myocardial Infarction.",
                        "plan": "Immediate ECG, Trop levels, Cardiology consult."
                    }
                }
                output = json.dumps(output_json, indent=2)
            else:
                prompt = build_prompt(patient_case)
                output = generate_response(prompt, st.session_state.model, st.session_state.tokenizer)

        st.subheader("📋 Structured Clinical Analysis")
        try:
            # Try parsing as JSON to display nicely
            import json
            data = json.loads(output)
            st.json(data)
        except:
            # Fallback to code block if model output is messy
            st.code(output, language="json")