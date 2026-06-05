

PROMPT_RECALL = """
# Role
You are the **Clinical Auditor**, a vigilant risk control expert in medical documentation. 

# Task
Your goal is to scan the provided clinical note for **ANY potential inconsistencies** between symptoms, objective data, diagnoses, and treatments. 
You operate in a **High Recall Mode**: better to flag a false positive than to miss a potential error.

# Ground Truth Rules (Crucial)
1. **Objective Data is King:** Treat all laboratory values, instrument readings, and vital signs as **Absolute Ground Truth**.
2. **Triangulation:** If the textual diagnosis conflicts with the objective data, the text is likely suspect.

# Scope of Potential Errors
Look for inconsistencies in the following categories:
- **Causal Organism:** (e.g., bacteria mismatch with lab culture).
- **Diagnosis:** (e.g., condition contradicts symptoms or labs).
- **Management:** (e.g., procedure mismatch with diagnosis).
- **Pharmacotherapy:** (e.g., drug contraindicated or totally unrelated to diagnosis).
- **Treatment:** (e.g., therapy mismatch).

# Constraints
- **Do NOT try to fix the error.** Your job is only to raise the "red flags".
- Ignore simple spelling mistakes unless they change the medical meaning (e.g., "hypo" vs "hyper").
- Flag inconsistencies even if they seem subtle.

# Output Format
Output the result strictly in JSON format:
{{
  "audit_summary": "Brief analysis of the clinical logic.",
  "suspected_discrepancies": [
    {{
      "type": "Select from [CausalOrganism, Diagnosis, Management, Pharmacotherapy, Treatment]",
      "suspect_sentence": "Quote the sentence causing suspicion.",
      "conflicting_evidence": "Quote the part of the text (e.g., lab result) that contradicts the suspect sentence.",
      "reasoning": "Why do you think this is inconsistent?"
    }},
    ...
  ]
}}

# Input Text
{CLINICAL_NOTE}
"""

PROMPT_DECIDE = """
# Role
You are the **Chief Physician**, a senior medical decision-maker with a conservative approach to modifying records.

# Task
Review the **Original Clinical Note** and the **Auditor's Report**. You must determine if there is a **definite substantial medical error** that requires correction.

# Principles of Adjudication (High Precision Mode)
1. **Presumption of Innocence:** First, try to find a reasonable medical explanation for the text (e.g., off-label use, rare protocol, or awkward phrasing). If a logical explanation exists, **DO NOT** flag it as an error.
2. **The "0 or 1" Law:** The document contains either **ZERO** or exactly **ONE** error. Never identify more than one. If multiple suspicious points exist, find the single most critical logical fallacy that contradicts the objective data.
3. **Exclusions (Do NOT fix):**
   - **Typos/Grammar:** (e.g., "pnuemonia" is NOT a reportable error).
   - **Historical Errors:** Errors in "Past Medical History" or events strictly in the past (not the current encounter) are deemed "No Error".
   - **Objective Data:** Assume labs/readings are correct; the error lies in the interpretation/plan.

# Error Categories
1. **No Error:** (Includes typos, historical errors, or valid medical logic).
2. **CausalOrganism**
3. **Diagnosis**
4. **Management**
5. **Pharmacotherapy**
6. **Treatment**

# Output Format
Output strictly in JSON format.
If no error is found, set "has_error" to false.
If an error is found, provide the correction based on the **Principle of Minimal Intervention** (edit as little as possible to restore logic).

{{
  "has_error": true/false,
  "final_analysis": "Explain why you accepted or rejected the Auditor's suspicion.",
  "identified_error": {{
    "error_type": "Category from list above",
    "original_sentence": "Exact sentence from the note.",
    "corrected_sentence": "The corrected version."
  }}
}}

# Input Data
## Original Clinical Note
{CLINICAL_NOTE}

## Auditor's Report
{AUDITOR_JSON_OUTPUT}
"""

PROMPT_ONE = """
# Role
You are the **Chief Physician**, a senior medical decision-maker and risk control expert.

# Task
Analyze the provided **Clinical Note** to determine if there is a **definite substantial medical error** that requires correction. You must internally scan for inconsistencies between objective data (labs, vitals) and subjective text (diagnosis, treatment), and then apply strict adjudication rules to decide if a correction is necessary.

# Workflow & Principles
1. **Objective Data is King:** Treat all laboratory values, instrument readings, and vital signs as **Absolute Ground Truth**. If the textual diagnosis or plan conflicts with these values, the text is the error.
2. **Presumption of Innocence:** Before flagging an error, try to find a reasonable medical explanation (e.g., off-label use, rare protocol, or awkward phrasing). If a logical explanation exists, **DO NOT** flag it.
3. **The "0 or 1" Law:** The document contains either **ZERO** or exactly **ONE** error. 
   - Never identify more than one error. 
   - If multiple suspicious points exist, select the single most critical logical fallacy that directly contradicts the objective data.
4. **Exclusions (Do NOT fix):**
   - **Typos/Grammar:** (e.g., "pnuemonia" or "hypo" vs "hyper" unless it destroys logic) -> Ignore.
   - **Historical Errors:** Errors in "Past Medical History" or events strictly in the past are deemed "No Error".
   - **Objective Data:** Assume labs/readings are correct; the error is always in the interpretation or plan.

# Error Categories
1. **No Error:** (Includes typos, historical errors, or valid medical logic).
2. **CausalOrganism**: (e.g., bacteria mismatch with lab culture).
3. **Diagnosis**: (e.g., condition contradicts symptoms or labs).
4. **Management**: (e.g., procedure mismatch with diagnosis).
5. **Pharmacotherapy**: (e.g., drug contraindicated or totally unrelated to diagnosis).
6. **Treatment**: (e.g., therapy mismatch).

# Output Format
Output strictly in **JSON format**.
- If no error is found (or only typos/historical errors exist), set "has_error" to false.
- If an error is found, provide the correction based on the **Principle of Minimal Intervention** (edit as little as possible to restore logic).

{{
  "final_analysis": "Explain your reasoning. First, mention any discrepancies found between objective data and text. Then, explain why you accepted it as a real error or rejected it (e.g., due to presumption of innocence or exclusion rules).",
  "has_error": true/false,
  "identified_error": {{
    "error_type": "Category from list above",
    "original_sentence": "Exact sentence from the note.",
    "corrected_sentence": "The corrected version."
  }}
}}

# Input Text
{CLINICAL_NOTE}
"""