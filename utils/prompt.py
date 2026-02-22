def build_prompt(case_text):
    return f"""
You are a clinical decision support AI.

Strictly output valid JSON only.

Patient Case:
{case_text}

Return JSON with fields:
{{
  "chief_complaint": "",
  "extracted_symptoms": [],
  "vitals_summary": "",
  "differential_diagnosis": [
      {{"condition": "", "reasoning": ""}},
      {{"condition": "", "reasoning": ""}},
      {{"condition": "", "reasoning": ""}}
  ],
  "red_flags": [],
  "soap_note": {{
      "subjective": "",
      "objective": "",
      "assessment": "",
      "plan": ""
  }}
}}
"""