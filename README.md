---
title: MedEdge Clinical Assistant
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.54.0
app_file: app/app.py
pinned: false
license: apache-2.0
---

<div align="center">

# 🏥 MedEdge — Edge-Native Clinical Decision Support

### *Powered by Google MedGemma 1.5 (HAI-DEF) · Privacy-First · Zero-Cost Inference*

[![HAI-DEF](https://img.shields.io/badge/Model-MedGemma%201.5%204B-blue?style=for-the-badge&logo=google)](https://huggingface.co/google/medgemma-1.5-4b-it)
[![License](https://img.shields.io/badge/License-Apache%202.0-green?style=for-the-badge)](LICENSE)
[![Built with Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-red?style=for-the-badge&logo=streamlit)](https://streamlit.io)
[![Competition](https://img.shields.io/badge/HAI--DEF-Competition%202026-orange?style=for-the-badge)](https://www.kaggle.com/competitions/hai-def-competition)

</div>

---

## 🧠 The Problem

Over **1 billion people** globally lack access to specialist medical care. In rural hospitals, remote clinics, and resource-limited settings, clinicians are forced to make high-stakes diagnostic decisions without the support of specialists or advanced AI tools — because most AI systems require:

- ☁️ Constant cloud connectivity
- 💰 Per-query API costs
- 🔓 Sending sensitive patient data off-site

This is unacceptable in clinical environments where **privacy is non-negotiable and connectivity is unreliable**.

---

## 💡 Our Solution: MedEdge

**MedEdge** is a fully offline, edge-native clinical decision support tool built on **Google's MedGemma 1.5 4B** model — a foundational open-weight model from the [Health AI Developer Foundations (HAI-DEF)](https://health.google/health-research/applied-health-ai/hai-def/) collection, purpose-built for medical reasoning.

A clinician enters a patient case in plain text. MedEdge instantly returns:

- 🚨 **Red Flag Detection** — Critical symptoms highlighted immediately
- 🩺 **Differential Diagnosis** — Ranked conditions with clinical reasoning
- 📝 **Auto-Generated SOAP Note** — Structured documentation in seconds
- 📊 **Vitals & Symptom Extraction** — Structured JSON from unstructured text

> **MedEdge runs entirely on-device. No API keys. No internet. No data leaves the machine. Ever.**

---

## 🏆 Why MedEdge Wins

| Criterion | MedEdge's Approach |
|---|---|
| **HAI-DEF Model Use (20%)** | Uses `google/medgemma-1.5-4b-it` natively — the model is central to every inference, not an add-on |
| **Problem Domain (15%)** | Targets underserved clinical settings globally — a documented, massive unmet need |
| **Impact Potential (15%)** | Even 10% reduction in missed diagnoses in rural clinics = millions of lives improved |
| **Product Feasibility (20%)** | 4-bit quantized, bfloat16 inference on consumer hardware; Streamlit UI deployable anywhere |
| **Execution & Communication (30%)** | Clean modular codebase, live demo, full SOAP generation pipeline |

---

## ✨ Key Features

### 🔬 Clinical Intelligence Pipeline
```
Patient Case (Free Text)
        ↓
 MedGemma 1.5 4B (Instruction-Tuned)
        ↓
 Structured JSON Output
   ├── Chief Complaint
   ├── Extracted Symptoms
   ├── Vitals Summary
   ├── Red Flags ⚠️
   ├── Differential Diagnosis (ranked)
   └── Full SOAP Note
```

### ⚡ Edge-Optimized Inference
- **4-bit NF4 quantization** via BitsAndBytes — runs on 8GB VRAM
- **bfloat16 precision** — native to Gemma architecture, faster than float32
- **SDPA attention** (`attn_implementation="sdpa"`) — hardware-accelerated attention
- **Auto device mapping** — CUDA → MPS (Apple Silicon) → CPU fallback
- **`low_cpu_mem_usage=True`** — critical for deployment on free-tier hardware

### 🛡️ Privacy-First Architecture
- Patient data **never leaves the local machine**
- No external API calls during inference
- HIPAA-aligned design philosophy — suitable for real clinical pilots

---

## 🏗️ Architecture

```
mededge/
├── app/
│   └── app.py          # Streamlit UI — dashboard, sidebar, input/output layout
├── utils/
│   ├── inference.py    # Model loading (quantized), device detection, generation
│   ├── prompt.py       # Clinical prompt engineering (JSON-structured output)
│   └── __init__.py
├── requirements.txt    # All dependencies
└── README.md
```

### Model: `google/medgemma-1.5-4b-it`
MedGemma is Google's open-weight medically-tuned language model from the HAI-DEF collection. It has been pre-trained on medical literature, clinical notes, and health-domain data, making it dramatically more accurate for clinical reasoning than general-purpose LLMs of the same parameter count.

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/sanjanabalaji18/Mededge.git
cd Mededge
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Authenticate with Hugging Face
MedGemma is a gated model. You must accept the license and set your token:
```bash
# Accept the license at: https://huggingface.co/google/medgemma-1.5-4b-it
huggingface-cli login
# OR set the environment variable:
export HF_TOKEN=hf_your_token_here
```

### 4. Run the App
```bash
streamlit run app/app.py
```

> 💡 **Demo Mode**: Toggle "Demo Mode" in the sidebar to instantly explore the UI with mock AI output — no model download required!

---

## ☁️ Deploy to Hugging Face Spaces

1. Create a new **Streamlit Space** on [Hugging Face](https://huggingface.co/spaces)
2. Upload this repository (or connect your GitHub repo)
3. In **Space Settings → Secrets**, add:
   ```
   Name:  HF_TOKEN
   Value: hf_your_token_here
   ```
4. The Space will automatically download MedGemma and launch

---

## 📦 Requirements

```
streamlit
torch
transformers
accelerate
bitsandbytes
huggingface_hub
hf_transfer
```

---

## 📊 Performance Benchmarks

| Hardware | Load Time | Inference Time | RAM Usage |
|---|---|---|---|
| NVIDIA T4 (HF Spaces) | ~90s | 2–4s | ~6 GB VRAM |
| Apple M2 (MPS) | ~60s | 4–8s | ~8 GB RAM |
| CPU (fallback) | ~3min | 20–60s | ~12 GB RAM |

*Timings measured on `medgemma-1.5-4b-it` with 4-bit NF4 quantization enabled*

---

## 🌍 Real-World Impact Potential

> *"If MedEdge helped just 1% of the 439 million people currently without access to specialists, it would support **4.4 million clinical decisions annually** — entirely offline, at zero marginal cost."*

**Target deployment contexts:**
- 🏥 Rural district hospitals in low-income countries
- 🚑 Mobile medical units and field deployments
- 🩺 Telemedicine platforms in low-bandwidth regions
- 🎓 Medical education and clinical training programs

---

## 🔒 Ethical Considerations

- MedEdge is a **decision support tool**, not a replacement for clinical judgment
- All output must be reviewed by a licensed medical professional
- The model is not trained on your data and stores no patient information
- Open-weight model ensures full auditability and no vendor lock-in

---

## 📄 License

This project is licensed under the **Apache 2.0 License** — free for research, clinical pilots, and commercial use.

---

<div align="center">

**Built for the Google HAI-DEF Competition 2026**

*MedEdge — Because every patient deserves expert-level care, everywhere.*

</div>
