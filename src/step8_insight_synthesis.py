"""
STEP 8 — Insight Synthesis & Final Output
AI-Powered Business Data Analysis System

4-pass synthesis: Deduplicate → Rank → Explain → Tag → insights.json
"""

import os
import json
import sys
import datetime
import anthropic

MODEL = "claude-sonnet-4-20250514"
SEP   = "─" * 57
DSEP  = "═" * 57

TYPE_PRIORITY = {
    "hypothesis_test": 0, "correlation": 1, "financial": 2,
    "trend": 3, "segmentation": 4, "descriptive": 5, "anomaly": 6, "distribution": 7,
}
CONF_ORDER = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}


# ================================================================================
# HELPER
# ================================================================================

def call_claude(client, system_prompt, user_message, max_tokens):
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text
    except Exception as e:
        return None


def parse_json(text):
    if text is None:
        return None
    try:
        raw = text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw.strip())
    except Exception:
        return None


# ================================================================================
# BLOCK 1 — PRE-SYNTHESIS VALIDATION
# ================================================================================

def validate(raw_results, context_document):
    valid_results = [r for r in raw_results if r.get("status") == "SUCCESS"]

    if not valid_results:
        print("ERROR: No successful analysis results to synthesize.")
        print("Check output/raw_results.json and output/execution_errors.json")
        return None, None, None, None, None

    ec = context_document.get("extracted_context", {})
    business_objective = ec.get("business_objective", "Not specified")
    domain             = context_document.get("domain_summary", {}).get("domain", "Unknown")
    key_columns        = ec.get("key_columns", [])
    domain_tags        = ec.get("domain_tags", [])

    print(f"  Synthesizing {len(valid_results)} analysis results...")
    return valid_results, business_objective, domain, key_columns, domain_tags


# ================================================================================
# BLOCK 2 — PASS 1: DEDUPLICATION
# ================================================================================

PASS1_SYSTEM = """You are a senior analytical synthesizer.
You will receive a list of analysis results from multiple agents.

Your task in this pass: DEDUPLICATION.

Identify groups of results that answer the same underlying question.
For each group:
  - Keep the result with the strongest statistical evidence
  - Merge their plain_english interpretations into one
  - Discard the weaker duplicates

Rules:
  - Two results are duplicates if they use the same columns AND their findings point to the same conclusion
  - A correlation and a hypothesis test on the same columns are NOT duplicates
  - Descriptive stats and distribution tests on the same column ARE duplicates — keep the richer one

Return a JSON list of deduplicated results.
Each entry must keep ALL original fields from the input.
Add one new field: "merged_from" — list of analysis_ids merged into this result ([] if not merged).
Return ONLY valid JSON. No preamble. No markdown."""


def pass1_deduplicate(client, valid_results, business_objective):
    print(f"\n  Pass 1 — Deduplication...")
    user_msg = (
        "BUSINESS OBJECTIVE:\n" + business_objective
        + "\n\nANALYSIS RESULTS:\n"
        + json.dumps(valid_results, indent=2, default=str)
    )
    result = call_claude(client, PASS1_SYSTEM, user_msg, max_tokens=2000)
    deduped = parse_json(result)

    if not isinstance(deduped, list):
        print("  ⚠ Pass 1 parsing failed — using all raw results")
        deduped = valid_results
        for r in deduped:
            r.setdefault("merged_from", [])

    print(f"  ✓ Pass 1 complete — {len(valid_results)} → {len(deduped)} after deduplication")
    return deduped


# ================================================================================
# BLOCK 3 — PASS 2: RELEVANCE RANKING
# ================================================================================

PASS2_SYSTEM = """You are a senior analytical synthesizer.
You will receive a list of deduplicated analysis results.

Your task in this pass: RELEVANCE RANKING.

Score each result from 1 to 10 based on:
  - How directly it answers the business objective  (weight: 40%)
  - Strength of statistical evidence                (weight: 30%)
    (significant p-value, strong correlation, or pure calculation)
  - Actionability — can the business act on this?   (weight: 20%)
  - Novelty — does it reveal something non-obvious? (weight: 10%)

Score guidelines:
  9-10 : Directly answers the business objective with strong statistical evidence
  7-8  : Highly relevant, actionable, clear signal
  5-6  : Useful context, moderate evidence
  3-4  : Peripheral finding, weak signal
  1-2  : Technically valid but low business value

Return the same JSON list with one new field per entry:
  "relevance_score" : integer 1-10
Sort the list by relevance_score descending (highest first).
Return ONLY valid JSON. No preamble. No markdown."""


def pass2_rank(client, deduped, business_objective, domain, key_columns):
    print(f"\n  Pass 2 — Relevance Ranking...")
    user_msg = (
        "BUSINESS OBJECTIVE: " + business_objective
        + "\nDOMAIN: " + domain
        + "\nKEY COLUMNS: " + json.dumps(key_columns)
        + "\n\nRESULTS TO RANK:\n"
        + json.dumps(deduped, indent=2, default=str)
    )
    result = call_claude(client, PASS2_SYSTEM, user_msg, max_tokens=2000)
    ranked = parse_json(result)

    if not isinstance(ranked, list):
        print("  ⚠ Pass 2 parsing failed — default score 5 assigned")
        ranked = deduped
        for r in ranked:
            r["relevance_score"] = 5
    else:
        for r in ranked:
            r.setdefault("relevance_score", 5)

    print(f"  ✓ Pass 2 complete — results ranked by business relevance")
    return ranked


# ================================================================================
# BLOCK 4 — PASS 3: PLAIN-ENGLISH EXPLANATION
# ================================================================================

PASS3_SYSTEM = """You are a senior analytical synthesizer writing for a business audience.
You will receive ranked analysis results.

Your task in this pass: PLAIN-ENGLISH EXPLANATION.

For each result, write a clear complete explanation (2-3 sentences):
  Sentence 1: What the analysis found (the actual finding with numbers)
  Sentence 2: What this means for the business (connect to the business objective)
  Sentence 3: What action or question this raises (only if clear — skip if forced)

Rules:
  - Never use statistical jargon without immediate plain explanation
  - Always reference actual numbers from the result_value field
  - Be specific — never write "this could indicate a trend"
  - Write as if presenting to a non-technical executive
  - Replace the existing plain_english field — do not append to it

Return the same JSON list with the "plain_english" field updated for each entry.
Return ONLY valid JSON. No preamble. No markdown."""


def pass3_explain(client, ranked, business_objective, domain):
    print(f"\n  Pass 3 — Plain-English Explanation...")
    user_msg = (
        "BUSINESS OBJECTIVE: " + business_objective
        + "\nDOMAIN: " + domain
        + "\n\nRESULTS TO EXPLAIN:\n"
        + json.dumps(ranked, indent=2, default=str)
    )
    result = call_claude(client, PASS3_SYSTEM, user_msg, max_tokens=3000)
    explained = parse_json(result)

    if not isinstance(explained, list):
        print("  ⚠ Pass 3 parsing failed — existing plain_english kept")
        explained = ranked

    print(f"  ✓ Pass 3 complete — plain-English explanations written")
    return explained


# ================================================================================
# BLOCK 5 — PASS 4: CONFIDENCE TAGGING
# ================================================================================

PASS4_SYSTEM = """You are a senior analytical synthesizer.
You will receive explained analysis results.

Your task in this pass: CONFIDENCE TAGGING.

Assign a confidence level to each result:

HIGH — ALL of these are true:
  - Statistically significant (p < 0.05) OR strong correlation (|r| >= 0.7)
    OR result is a pure calculation (not inferential)
  - Sample size adequate (n > 30)
  - Result unlikely to be sensitive to cleaning decisions

MEDIUM — ANY of these:
  - Borderline significance (0.05 < p < 0.10)
  - Moderate correlation (0.4 <= |r| < 0.7)
  - Could be affected by cleaning decisions made
  - Small sample size (10 < n <= 30)

LOW — ANY of these:
  - Not significant (p >= 0.10)
  - Weak or negligible correlation (|r| < 0.4)
  - Very small sample (n <= 10)
  - Column had heavy null imputation before analysis

Also assign domain_tags — 1 to 3 keyword tags describing the finding's topic.
Examples: ["revenue", "seasonal"], ["customer", "anomaly"], ["cost", "trend"]

Return the same JSON list with two new fields per entry:
  "confidence" : "HIGH" | "MEDIUM" | "LOW"
  "tags"       : list of 1-3 string tags
Return ONLY valid JSON. No preamble. No markdown."""


def pass4_tag(client, explained, domain, domain_tags, business_objective):
    print(f"\n  Pass 4 — Confidence Tagging...")
    user_msg = (
        "DOMAIN: " + domain
        + "\nDOMAIN TAGS: " + json.dumps(domain_tags)
        + "\nBUSINESS OBJECTIVE: " + business_objective
        + "\n\nRESULTS TO TAG:\n"
        + json.dumps(explained, indent=2, default=str)
    )
    result = call_claude(client, PASS4_SYSTEM, user_msg, max_tokens=2000)
    tagged = parse_json(result)

    if not isinstance(tagged, list):
        print("  ⚠ Pass 4 parsing failed — default confidence MEDIUM applied")
        tagged = explained
        for r in tagged:
            r["confidence"] = "MEDIUM"
            r["tags"]       = domain_tags[:2] if domain_tags else []
    else:
        for r in tagged:
            r.setdefault("confidence", "MEDIUM")
            r.setdefault("tags", [])

    print(f"  ✓ Pass 4 complete — confidence levels and tags assigned")
    return tagged


# ================================================================================
# BLOCK 6 — BUILD FINAL INSIGHTS OBJECT
# ================================================================================

def build_insights(tagged_results, context_document, domain, business_objective):
    final_insights = []

    for r in tagged_results:
        final_insights.append({
            "insight_id":      0,  # renumbered after sort
            "rank":            r.get("relevance_score", 5),
            "title":           r.get("analysis_name", ""),
            "source_agent":    r.get("agent_id", ""),
            "analysis_type":   r.get("analysis_type", ""),
            "test_used":       r.get("method_used", ""),
            "columns":         r.get("columns_used", []),
            "result":          r.get("result_value", {}),
            "plain_english":   r.get("plain_english", ""),
            "confidence":      r.get("confidence", "MEDIUM"),
            "tags":            r.get("tags", []),
            "merged_from":     r.get("merged_from", []),
            "analysis_id_ref": r.get("analysis_id"),
        })

    # Sort: rank desc → confidence → analysis_type
    final_insights.sort(key=lambda x: (
        -x["rank"],
        CONF_ORDER.get(x["confidence"], 1),
        TYPE_PRIORITY.get(x["analysis_type"], 9),
    ))

    # Renumber
    for i, ins in enumerate(final_insights, start=1):
        ins["insight_id"] = i

    counts = {
        "high_confidence":   sum(1 for i in final_insights if i["confidence"] == "HIGH"),
        "medium_confidence": sum(1 for i in final_insights if i["confidence"] == "MEDIUM"),
        "low_confidence":    sum(1 for i in final_insights if i["confidence"] == "LOW"),
    }

    return {
        "generated_at":       datetime.datetime.now().isoformat(),
        "file_analyzed":      context_document.get("source_info", {}).get("file_name", ""),
        "business_objective": business_objective,
        "domain":             domain,
        "total_insights":     len(final_insights),
        **counts,
        "insights":           final_insights,
    }


# ================================================================================
# BLOCK 7 — PRINT FINAL REPORT
# ================================================================================

def print_report(insights_output):
    print(f"\n{DSEP}")
    print("FINAL INSIGHT REPORT")
    print(DSEP)
    print(f"  File      : {insights_output['file_analyzed']}")
    print(f"  Objective : {insights_output['business_objective']}")
    print(f"  Domain    : {insights_output['domain']}")
    print(SEP)
    print(f"  Total Insights  : {insights_output['total_insights']}")
    print(f"  High Confidence : {insights_output['high_confidence']}")
    print(f"  Medium          : {insights_output['medium_confidence']}")
    print(f"  Low             : {insights_output['low_confidence']}")
    print(DSEP)

    for ins in insights_output["insights"]:
        cols = ", ".join(ins.get("columns", []))
        tags = ", ".join(ins.get("tags", []))
        print(f"\n{SEP}")
        print(f"  INSIGHT #{ins['insight_id']}  |  Rank: {ins['rank']}/10")
        print(f"  {ins['title']}")
        print(SEP)
        print(f"  Confidence : {ins['confidence']}")
        print(f"  Tags       : {tags}")
        print(f"  Method     : {ins['test_used']}")
        print(f"  Columns    : {cols}")
        print(SEP)
        print(f"  {ins['plain_english']}")

    print(f"\n{DSEP}")
    print("  END OF REPORT — All insights saved to output/insights.json")
    print(DSEP)


# ================================================================================
# BLOCK 8 — SAVE OUTPUTS
# ================================================================================

def save_outputs(insights_output, tagged_results):
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)

    ins_path = os.path.join(output_dir, "insights.json")
    log_path = os.path.join(output_dir, "synthesis_log.json")

    with open(ins_path, "w") as f:
        json.dump(insights_output, f, indent=2, default=str)
    with open(log_path, "w") as f:
        json.dump(tagged_results, f, indent=2, default=str)

    print(f"\n  insights.json saved      → {ins_path}")
    print(f"  synthesis_log.json saved → {log_path}\n")


# ================================================================================
# MAIN
# ================================================================================

def run(raw_results, context_document):
    client = anthropic.Anthropic()

    print(f"\n{SEP}")
    print("INSIGHT SYNTHESIS — 4-PASS PROCESS")
    print(SEP)

    # Block 1 — validate
    valid_results, business_objective, domain, key_columns, domain_tags = validate(
        raw_results, context_document
    )
    if valid_results is None:
        return None

    # Pass 1 — deduplicate
    deduped = pass1_deduplicate(client, valid_results, business_objective)

    # Pass 2 — rank
    ranked = pass2_rank(client, deduped, business_objective, domain, key_columns)

    # Pass 3 — explain
    explained = pass3_explain(client, ranked, business_objective, domain)

    # Pass 4 — tag
    tagged = pass4_tag(client, explained, domain, domain_tags, business_objective)

    # Build final insights object
    insights_output = build_insights(tagged, context_document, domain, business_objective)

    # Print report
    print_report(insights_output)

    # Save
    save_outputs(insights_output, tagged)

    print("  Insight synthesis complete. Proceeding to final output packaging...")

    return insights_output


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    for fname in ["raw_results.json", "context_document.json"]:
        p = os.path.join(base, "output", fname)
        if not os.path.exists(p):
            print(f"ERROR: {p} not found. Run previous steps first.")
            sys.exit(1)

    with open(os.path.join(base, "output", "raw_results.json"))      as f: raw_results      = json.load(f)
    with open(os.path.join(base, "output", "context_document.json")) as f: context_document  = json.load(f)

    run(raw_results, context_document)
