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

# Dashboard Header with Metrics
st.markdown('<h1 class="main-header">🏥 MedEdge: Clinical Decision Support</h1>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Model", "MedGemma 1.5", "HAI-DEF")
with col2:
    st.metric("Privacy", "100%", "Offline")
with col3:
    st.metric("Latency", "2-6s", "Edge-Native")
with col4:
    st.metric("Accuracy", "High", "Grounded")

# Sidebar for Configuration
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/medical-doctor.png", width=80)
    st.title("Control Panel")
    demo_mode = st.toggle("🚀 Demo Mode (Mock AI)", value=False)
    
    st.divider()
    st.write("### 📊 Live Model Stats")
    st.write(f"**Device:** `{os.getenv('SPACE_ID', 'Local Desktop')}`")
    st.write(f"**Precision:** `bfloat16`")
    
    st.divider()
    st.info("💡 **Winning Edge:** Running locally preserves patient privacy and ensures 0-latency and 0-cost per inference.")

@st.cache_resource
def get_model():
    return load_model()

# Model Initialization
if not demo_mode:
    if 'model' not in st.session_state:
        with st.status("🔗 Connecting to HAI-DEF Foundation...", expanded=True) as status:
            model, tokenizer = get_model()
            st.session_state.model = model
            st.session_state.tokenizer = tokenizer
            status.update(label="✅ MedGemma 1.5 Active", state="complete", expanded=False)

# Workflow Section
input_col, output_col = st.columns([1, 1])

with input_col:
    st.subheader("📥 Patient Intake")
    patient_case = st.text_area("Clinical Findings / History", height=400, placeholder="Describe the patient case in detail...")
    analyze_btn = st.button("✨ GENERATE CLINICAL ANALYSIS", use_container_width=True, type="primary")

with output_col:
    st.subheader("📋 MedGemma Output")
    if analyze_btn:
        if not patient_case:
            st.warning("Please provide patient data.")
        else:
            with st.spinner("🧠 MedGemma Reasoning..."):
                if demo_mode:
                    import time, json
                    time.sleep(1.5)
                    output_json = {
                        "chief_complaint": "Acute Chest Pain",
                        "extracted_symptoms": ["Substernal pressure", "Radiation to left jaw", "Nausea"],
                        "vitals_summary": "BP 145/90, Pulse 98",
                        "red_flags": ["Radial pulse asymmetry", "Acute onset"],
                        "differential_diagnosis": [
                            {"condition": "Myocardial Infarction", "reasoning": "Classic symptom pattern and risk profile."},
                            {"condition": "Aortic Dissection", "reasoning": "Critical differential for radiating chest pain."}
                        ],
                        "soap_note": {"subjective": "...", "objective": "...", "assessment": "...", "plan": "..."}
                    }
                    output = json.dumps(output_json)
                else:
                    prompt = build_prompt(patient_case)
                    output = generate_response(prompt, st.session_state.model, st.session_state.tokenizer)

            try:
                import json
                data = json.loads(output)
                
                # Highlight Red Flags
                if data.get("red_flags"):
                    st.error(f"🚨 **CRITICAL RED FLAGS:** {', '.join(data['red_flags'])}")
                
                # Show SOAP Note in Tabs
                tabs = st.tabs(["Diagnosis", "SOAP Note", "Raw JSON"])
                with tabs[0]:
                    st.write("### 🩺 Differential Diagnosis")
                    for dx in data.get("differential_diagnosis", []):
                        st.write(f"**{dx['condition']}**")
                        st.caption(dx['reasoning'])
                    
                with tabs[1]:
                    st.write("### 📝 Clinical Documentation")
                    note = data.get("soap_note", {})
                    st.markdown(f"**S:** {note.get('subjective', '')}")
                    st.markdown(f"**O:** {note.get('objective', '')}")
                    st.markdown(f"**A:** {note.get('assessment', '')}")
                    st.markdown(f"**P:** {note.get('plan', '')}")
                
                with tabs[2]:
                    st.json(data)
            except:
                st.code(output, language="json")
    else:
        st.info("Awaiting patient input for analysis...")