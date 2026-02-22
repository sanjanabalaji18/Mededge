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

# MedEdge - HAI-DEF Clinical Assistant

This application uses Google's MedGemma 1.5 4B model to provide structured clinical analysis from patient cases.

## How to Deploy to Hugging Face Spaces

1. Create a new **Streamlit Space** on Hugging Face.
2. Upload this repository.
3. **Important**: Add a Secret named `HF_TOKEN` in your Space Settings with your Hugging Face Access Token to allow the Space to download the gated MedGemma model.
