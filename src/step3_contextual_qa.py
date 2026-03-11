"""
STEP 3 — Contextual Q&A & Context Document Builder
AI-Powered Business Data Analysis System
"""

import os
import json
import sys
import anthropic

MODEL = "claude-sonnet-4-20250514"
SEP   = "─" * 57

DEFAULT_QUESTIONS = [
    "What does this dataset represent and what business process does it track?",
    "What is the main business question you want answered from this data?",
    "Which columns are the most important metrics or KPIs?",
    "Are there any known data quality issues we should be aware of?",
    "Is there a specific time period, segment, or subset we should focus the analysis on?",
]


# ================================================================================
# BLOCK 1 — GENERATE SMART QUESTIONS VIA CLAUDE API
# ================================================================================

QUESTION_SYSTEM_PROMPT = """You are an expert business analyst and data consultant.
You have just analyzed a dataset and produced a domain briefing.
Now you must generate exactly 5 questions to ask the data owner.

These questions must:
  - Be specific to THIS dataset — use actual column names and domain
  - Collectively uncover: the business objective, key metrics, known
    data issues, important segments, and the scope of analysis
  - Be answerable in 1-3 sentences — not open-ended essays
  - Be ordered from most critical to least critical

Return ONLY the 5 questions as a numbered list. Nothing else.
No preamble. No explanation. Just the 5 questions."""


def generate_questions(client, domain_briefing):
    user_message = (
        "Here is the domain briefing:\n\n"
        + json.dumps(domain_briefing, indent=2, default=str)
        + "\n\nGenerate the 5 most important questions to ask the data owner."
    )

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=500,
            system=QUESTION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        raw = response.content[0].text
        questions = parse_questions(raw)
    except Exception as e:
        print(f"  (API call failed for question generation — using default questions. Details: {e})")
        questions = DEFAULT_QUESTIONS[:]

    return questions


def parse_questions(raw_text):
    lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
    questions = []
    for line in lines:
        # Strip leading numbering like "1." "1)" etc.
        if line and line[0].isdigit():
            line = line.lstrip("0123456789").lstrip(".").lstrip(")").strip()
        if line:
            questions.append(line)

    # Enforce exactly 5
    if len(questions) < 5:
        questions += DEFAULT_QUESTIONS[len(questions):]
    return questions[:5]


# ================================================================================
# BLOCK 2 — PRESENT QUESTIONS & CAPTURE ANSWERS
# ================================================================================

def collect_answers(questions):
    print(f"\n{SEP}")
    print("CONTEXT QUESTIONS")
    print("I need to understand your data better before analysis.")
    print("Please answer each question below.")
    print(SEP)

    answers_list = []
    for i, question in enumerate(questions):
        print(f"\nQ{i+1}: {question}")
        answer = input("Your answer: ").strip()

        if not answer:
            print("Please provide an answer — this helps the agents understand your data.")
            answer = input("Your answer: ").strip()
            if not answer:
                answer = "Not provided"

        answers_list.append({"question": question, "answer": answer})

    return answers_list


# ================================================================================
# BLOCK 3 — BUILD THE CONTEXT DOCUMENT
# ================================================================================

EXTRACTION_SYSTEM_PROMPT = """You are a data analyst assistant. You will receive a list of Q&A pairs
from a data owner describing their dataset.

Extract and return ONLY a JSON object with these exact fields:
{
    "business_objective" : "one sentence describing the main goal",
    "key_columns"        : ["list", "of", "important", "column", "names"],
    "known_issues"       : ["list of known data problems mentioned"],
    "analysis_scope"     : "description of time period or segment focus",
    "domain_tags"        : ["list", "of", "domain", "keywords"]
}

Return ONLY valid JSON. No preamble. No explanation. No markdown."""

EXTRACTION_FALLBACK = {
    "business_objective": "Not extracted — see qa_pairs",
    "key_columns":        [],
    "known_issues":       [],
    "analysis_scope":     "Not specified",
    "domain_tags":        [],
}


def extract_context_fields(client, answers_list, messages_override=None):
    user_message = "Here are the Q&A pairs:\n\n" + json.dumps(answers_list, indent=2)

    messages = messages_override or [{"role": "user", "content": user_message}]

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=500,
            system=EXTRACTION_SYSTEM_PROMPT,
            messages=messages,
        )
        raw = response.content[0].text.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw)
    except Exception:
        return EXTRACTION_FALLBACK.copy()


def build_context_document(raw_profile, domain_briefing, answers_list, extracted_fields):
    return {
        "source_info": {
            "file_name":      raw_profile["file_meta"]["file_name"],
            "total_rows":     raw_profile["file_meta"]["total_rows"],
            "total_columns":  raw_profile["file_meta"]["total_columns"],
        },
        "domain_summary": {
            "domain":               domain_briefing.get("domain", ""),
            "company_type":         domain_briefing.get("company_type", ""),
            "dataset_description":  domain_briefing.get("dataset_description", ""),
        },
        "qa_pairs":          answers_list,
        "extracted_context": extracted_fields,
        "column_reference":  domain_briefing.get("column_interpretations", {}),
        "quality_flags":     raw_profile["data_quality_flags"],
    }


# ================================================================================
# BLOCK 4 — CONFIRM CONTEXT DOCUMENT WITH USER
# ================================================================================

def print_context_summary(extracted):
    print(f"\n{SEP}")
    print("CONTEXT DOCUMENT SUMMARY")
    print(SEP)
    print(f"  Business Objective : {extracted.get('business_objective', 'N/A')}")
    print(f"  Key Columns        : {', '.join(extracted.get('key_columns', []))}")
    print(f"  Known Issues       : {', '.join(extracted.get('known_issues', [])) or 'None mentioned'}")
    print(f"  Analysis Scope     : {extracted.get('analysis_scope', 'N/A')}")
    print(f"  Domain Tags        : {', '.join(extracted.get('domain_tags', []))}")
    print(SEP)


def confirmation_gate(client, answers_list, extracted_fields, context_document):
    print("\nIs this an accurate summary of your intent? (yes / no): ", end="")
    answer = input().strip().lower()

    if answer == "no":
        print("What should be corrected or added?")
        correction = input().strip()

        revised_fields = extract_context_fields(client, answers_list, messages_override=[
            {"role": "user",      "content": "Here are the Q&A pairs:\n\n" + json.dumps(answers_list, indent=2)},
            {"role": "assistant", "content": json.dumps(extracted_fields)},
            {"role": "user",      "content": (
                f"The user says this needs correction: {correction}\n"
                "Please revise the JSON accordingly. Return ONLY valid JSON."
            )},
        ])

        context_document["extracted_context"] = revised_fields
        print_context_summary(revised_fields)
        print("Context Document updated. Proceeding.")
    else:
        print("Context locked. Starting cleaning agent team...")

    return context_document


# ================================================================================
# BLOCK 5 — OUTPUT & HANDOFF
# ================================================================================

def save_context_document(context_document):
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "context_document.json")
    with open(path, "w") as f:
        json.dump(context_document, f, indent=2, default=str)
    print(f"  context_document.json saved → {path}\n")


# ================================================================================
# MAIN
# ================================================================================

def run(raw_profile, domain_briefing):
    client = anthropic.Anthropic()

    # Block 1 — generate questions
    questions = generate_questions(client, domain_briefing)

    # Block 2 — collect answers
    answers_list = collect_answers(questions)

    # Block 3 — extract structured fields
    extracted_fields = extract_context_fields(client, answers_list)

    # Build context document
    context_document = build_context_document(
        raw_profile, domain_briefing, answers_list, extracted_fields
    )

    # Block 4 — confirm with user (may trigger revision)
    print_context_summary(extracted_fields)
    context_document = confirmation_gate(
        client, answers_list, extracted_fields, context_document
    )

    # Block 5 — save and return
    save_context_document(context_document)
    return context_document


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))

    briefing_path = os.path.join(base, "output", "domain_briefing.json")
    profile_path  = os.path.join(base, "output", "raw_profile.json")

    for path in [profile_path, briefing_path]:
        if not os.path.exists(path):
            print(f"ERROR: {path} not found. Run previous steps first.")
            sys.exit(1)

    with open(profile_path)  as f: raw_profile     = json.load(f)
    with open(briefing_path) as f: domain_briefing = json.load(f)

    run(raw_profile, domain_briefing)
