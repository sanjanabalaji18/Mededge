import torch
import os
from transformers import AutoTokenizer, AutoModelForCausalLM

# Determine the best available device
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

# Competition-compliant MedGemma Model (HAI-DEF)
MODEL_NAME = "google/medgemma-1.5-4b-it" 

# Check for Hugging Face token in environment
hf_token = os.getenv("HF_TOKEN")
if hf_token:
    hf_token = hf_token.strip()

def load_model():
    print(f"Loading official MedGemma model: {MODEL_NAME} on {device}...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=hf_token)
    except Exception as e:
        if "gated" in str(e).lower() or "401" in str(e):
            print("\n" + "="*50)
            print(" COMPETITION REQUIREMENT: MEDGEMMA ACCESS NEEDED")
            print(f"To use {MODEL_NAME}, you must:")
            print(f"1. Accept license at: https://huggingface.co/{MODEL_NAME}")
            print("2. Set HF_TOKEN environment variable (Space Secret) or run `huggingface-cli login`")
            print("="*50 + "\n")
        raise e

    # Quantization Config (Critical for HF Spaces free tier)
    try:
        from transformers import BitsAndBytesConfig
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4"
        )
        print("Using 4-bit quantization to save RAM...")
    except ImportError:
        quantization_config = None
        print("BitsAndBytes not found. Loading model in float16...")

# Load model with optimizations
    print(f"Loading {MODEL_NAME} in bfloat16...")
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16, # Native for Gemma, faster than float32
        device_map="auto",
        token=hf_token,
        low_cpu_mem_usage=True,     # Critical for 16GB RAM constraints
        trust_remote_code=False,
        quantization_config=quantization_config if device != "cpu" else None,
        attn_implementation="sdpa"  # Fast attention for modern hardware
    )
    
    print("Model loaded successfully.")
    return model, tokenizer

# Initialize variables to None
model = None
tokenizer = None


def generate_response(prompt, model, tokenizer):
    # Ensure inputs are on the same device as the model
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=800, # Increased for detailed medical output
            temperature=0.1,    # Lower temperature for clinical accuracy
            do_sample=False
        )

    # Decode only the NEW tokens by excluding the prompt length if necessary, 
    # but for instruction-tuned models like MedGemma, simple decode is often okay.
    return tokenizer.decode(outputs[0], skip_special_tokens=True)