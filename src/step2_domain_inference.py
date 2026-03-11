"""
STEP 2 — Domain Inference Agent
AI-Powered Business Data Analysis System
"""

import os
import json
import sys
import anthropic

MODEL = "claude-sonnet-4-20250514"
SEP   = "─" * 57


# ================================================================================
# BLOCK 1 — PREPARE THE AGENT INPUT
# ================================================================================

def prepare_profile_string(raw_profile):
    return json.dumps(raw_profile, indent=2, default=str)


# ================================================================================
# BLOCK 2 — BUILD THE SYSTEM PROMPT
# ================================================================================

SYSTEM_PROMPT = """You are a senior data analyst with deep experience across multiple business
domains including retail, finance, operations, HR, logistics, and marketing.

You will receive a structured profile of a data file.
Your job is to analyze this profile and produce a Domain Briefing.

Your Domain Briefing MUST follow this exact structure:

DOMAIN: [one-line inferred business domain]
COMPANY_TYPE: [type of company or function this data likely belongs to]
DATASET_DESCRIPTION: [2-3 sentences describing what this dataset represents]
COLUMN_INTERPRETATIONS:
  - [column_name]: [one-line plain English interpretation]
  - ... (one line per column)
NOTABLE_OBSERVATIONS:
  - [any patterns, anomalies, or concerns worth flagging]
  - ... (as many as relevant)

Be specific. Do not be generic. Use the actual column names and values.
If you are uncertain, say so clearly — do not fabricate."""


# ================================================================================
# BLOCK 3 — MAKE THE CLAUDE API CALL
# ================================================================================

def call_claude(client, messages):
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        return response.content[0].text
    except Exception as e:
        print("ERROR: Could not reach the Claude API.")
        print("Check your API key and internet connection.")
        print(f"Details: {e}")
        sys.exit(1)


# ================================================================================
# BLOCK 4 — PARSE THE DOMAIN BRIEFING
# ================================================================================

def parse_domain_briefing(raw_text):
    briefing = {}

    try:
        lines = raw_text.splitlines()
        current_section = None
        col_interps = {}
        observations = []

        for line in lines:
            stripped = line.strip()

            if stripped.startswith("DOMAIN:"):
                briefing["domain"] = stripped[len("DOMAIN:"):].strip()
                current_section = None

            elif stripped.startswith("COMPANY_TYPE:"):
                briefing["company_type"] = stripped[len("COMPANY_TYPE:"):].strip()
                current_section = None

            elif stripped.startswith("DATASET_DESCRIPTION:"):
                briefing["dataset_description"] = stripped[len("DATASET_DESCRIPTION:"):].strip()
                current_section = "description"

            elif stripped.startswith("COLUMN_INTERPRETATIONS:"):
                current_section = "columns"

            elif stripped.startswith("NOTABLE_OBSERVATIONS:"):
                current_section = "observations"

            elif current_section == "description" and stripped and not stripped.startswith("-"):
                briefing["dataset_description"] = (
                    briefing.get("dataset_description", "") + " " + stripped
                ).strip()

            elif current_section == "columns" and stripped.startswith("-"):
                content = stripped[1:].strip()
                if ":" in content:
                    col_name, interp = content.split(":", 1)
                    col_interps[col_name.strip()] = interp.strip()

            elif current_section == "observations" and stripped.startswith("-"):
                observations.append(stripped[1:].strip())

        briefing["column_interpretations"] = col_interps
        briefing["notable_observations"]   = observations

        # Validate all required fields exist
        required = ["domain", "company_type", "dataset_description",
                    "column_interpretations", "notable_observations"]
        for field in required:
            if not briefing.get(field):
                raise ValueError(f"Missing field: {field}")

    except Exception:
        # Parsing failure must never block the pipeline
        briefing["raw"] = raw_text

    return briefing


# ================================================================================
# BLOCK 5 — PRINT DOMAIN BRIEFING TO TERMINAL
# ================================================================================

def print_briefing(briefing):
    print(f"\n{SEP}")
    print("DOMAIN INFERENCE — AGENT ANALYSIS")
    print(SEP)

    if "raw" in briefing:
        print(briefing["raw"])
        print(SEP)
        return

    print(f"  Domain       : {briefing.get('domain', 'N/A')}")
    print(f"  Company Type : {briefing.get('company_type', 'N/A')}")
    print(SEP)
    print("  What this data appears to be:")
    print(f"  {briefing.get('dataset_description', 'N/A')}")
    print(SEP)
    print("  Column Interpretations:")
    for col, interp in briefing.get("column_interpretations", {}).items():
        print(f"    • {col} → {interp}")
    print(SEP)
    print("  Notable Observations:")
    for obs in briefing.get("notable_observations", []):
        print(f"    ⚑ {obs}")
    print(SEP)


# ================================================================================
# BLOCK 6 — USER CONFIRMATION GATE
# ================================================================================

def confirmation_gate(client, profile_string, domain_briefing_raw, briefing):
    print("\nDoes this look correct? (yes / no): ", end="")
    answer = input().strip().lower()

    if answer == "no":
        print("Please describe what is incorrect or missing:")
        correction = input().strip()

        revised_raw = call_claude(client, [
            {"role": "user",      "content": f"Here is the data profile:\n\n{profile_string}"},
            {"role": "assistant", "content": domain_briefing_raw},
            {"role": "user",      "content": (
                f"The user says this is incorrect: {correction}\n"
                "Please revise your Domain Briefing using the same structure."
            )},
        ])

        revised_briefing = parse_domain_briefing(revised_raw)
        print_briefing(revised_briefing)
        print("Proceeding with revised briefing.")
        return revised_raw, revised_briefing

    else:
        print("Great. Proceeding to context questions...")
        return domain_briefing_raw, briefing


# ================================================================================
# BLOCK 7 — OUTPUT & HANDOFF
# ================================================================================

def save_domain_briefing(briefing):
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "domain_briefing.json")
    with open(path, "w") as f:
        json.dump(briefing, f, indent=2, default=str)
    print(f"  domain_briefing.json saved → {path}\n")


# ================================================================================
# MAIN
# ================================================================================

def run(raw_profile):
    client         = anthropic.Anthropic()
    profile_string = prepare_profile_string(raw_profile)

    # First API call
    raw_text = call_claude(client, [
        {"role": "user", "content": f"Here is the data profile:\n\n{profile_string}"}
    ])

    briefing = parse_domain_briefing(raw_text)
    print_briefing(briefing)

    # User confirmation gate (may trigger a second API call)
    raw_text, briefing = confirmation_gate(client, profile_string, raw_text, briefing)

    save_domain_briefing(briefing)
    return raw_profile, briefing


if __name__ == "__main__":
    profile_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "output", "raw_profile.json"
    )
    if not os.path.exists(profile_path):
        print("ERROR: output/raw_profile.json not found. Run step1_ingestion.py first.")
        sys.exit(1)
    with open(profile_path) as f:
        raw_profile = json.load(f)
    run(raw_profile)
