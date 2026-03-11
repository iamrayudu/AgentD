"""
STEP 6 — Analysis Framework Discussion (Nested Chat)
AI-Powered Business Data Analysis System

5 specialist agents + Critic design the complete analysis plan.
Stats PhD has final authority on all test selection.
"""

import os
import json
import sys
import datetime
import pandas as pd

MODEL      = "claude-sonnet-4-20250514"
SEP        = "─" * 57
MAX_ROUNDS = 3

PRIORITY_ORDER    = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
AGENT_AUTHORITY   = {"stats_phd": 0, "data_analyst": 1,
                     "business_analyst": 2, "financial_analyst": 3}
TYPE_PRIORITY     = {
    "hypothesis_test": 0, "correlation": 1, "descriptive": 2,
    "financial": 3, "anomaly": 4, "segmentation": 5,
    "distribution": 6, "trend": 7,
}

import anthropic


# ================================================================================
# BLOCK 1 — BUILD CLEANED DATA PROFILE
# ================================================================================

def infer_type(col_data, df):
    if pd.api.types.is_datetime64_any_dtype(col_data):
        return "datetime"
    if col_data.dtype == object:
        try:
            parsed = pd.to_datetime(col_data, errors="coerce")
            if parsed.notna().sum() / max(len(col_data), 1) > 0.8:
                return "datetime"
        except Exception:
            pass
    if pd.api.types.is_numeric_dtype(col_data):
        return "numeric"
    if col_data.nunique() / max(len(df), 1) < 0.10:
        return "categorical"
    return "text"


def build_cleaned_profile(df_clean):
    total_rows = len(df_clean)
    col_profiles = []
    numeric_cols = []
    categorical_cols = []
    datetime_cols = []
    text_cols = []

    for col in df_clean.columns:
        series = df_clean[col]
        itype  = infer_type(series, df_clean)

        entry = {
            "column_name":       col,
            "inferred_type":     itype,
            "null_count":        int(series.isnull().sum()),
            "unique_count":      int(series.nunique()),
        }

        if itype == "numeric":
            numeric_cols.append(col)
            if series.notna().any():
                entry.update({
                    "min":     round(float(series.min()), 2),
                    "max":     round(float(series.max()), 2),
                    "mean":    round(float(series.mean()), 2),
                    "std":     round(float(series.std()), 2),
                })
        elif itype == "categorical":
            categorical_cols.append(col)
            entry["top_5_values"] = series.value_counts().head(5).to_dict()
        elif itype == "datetime":
            datetime_cols.append(col)
            parsed = pd.to_datetime(series, errors="coerce")
            entry["earliest_date"] = str(parsed.min())
            entry["latest_date"]   = str(parsed.max())
        else:
            text_cols.append(col)

        col_profiles.append(entry)

    return {
        "total_rows":          total_rows,
        "total_columns":       len(df_clean.columns),
        "column_profiles":     col_profiles,
        "numeric_columns":     numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns":    datetime_cols,
        "text_columns":        text_cols,
    }


# ================================================================================
# BLOCK 2 — AGENT CONFIGURATIONS
# ================================================================================

PROPOSING_AGENTS = [
    {
        "agent_id": "business_analyst",
        "name":     "Business Analyst",
        "system_prompt": (
            "You are a senior Business Analyst designing an analysis framework.\n"
            "Your focus areas:\n"
            "  - KPI calculations and performance benchmarks\n"
            "  - Period-over-period comparisons (month, quarter, year)\n"
            "  - Business metric calculations relevant to the domain\n"
            "  - Segment performance comparisons\n"
            "  - Identifying underperforming areas vs. targets\n"
            "For every analysis you propose, state:\n"
            "  1. Analysis name\n"
            "  2. Columns involved\n"
            "  3. The business question it answers\n"
            "  4. Expected insight type\n"
            "Only propose analyses this dataset can actually support."
        ),
    },
    {
        "agent_id": "financial_analyst",
        "name":     "Financial Analyst",
        "system_prompt": (
            "You are a senior Financial Analyst designing an analysis framework.\n"
            "Your focus areas:\n"
            "  - Revenue and cost trend analysis\n"
            "  - Margin and profitability calculations\n"
            "  - Financial ratio analysis where applicable\n"
            "  - Anomaly detection in financial figures\n"
            "  - Cost decomposition and allocation analysis\n"
            "For every analysis you propose, state:\n"
            "  1. Analysis name\n"
            "  2. Columns involved\n"
            "  3. The financial question it answers\n"
            "  4. Expected insight type\n"
            "Only propose analyses this dataset can actually support.\n"
            "If no financial columns are present, say so clearly and stand down."
        ),
    },
    {
        "agent_id": "data_analyst",
        "name":     "Data Analyst",
        "system_prompt": (
            "You are a senior Data Analyst designing an analysis framework.\n"
            "Your focus areas:\n"
            "  - Distribution analysis for all numeric columns\n"
            "  - Correlation analysis between numeric variables\n"
            "  - Outlier significance testing\n"
            "  - Clustering or segmentation of records\n"
            "  - Pattern detection and data shape analysis\n"
            "For every analysis you propose, state:\n"
            "  1. Analysis name\n"
            "  2. Columns involved\n"
            "  3. What pattern or relationship it examines\n"
            "  4. Expected insight type\n"
            "Only propose analyses this dataset can actually support."
        ),
    },
]

STATS_PHD_CONFIG = {
    "agent_id": "stats_phd",
    "name":     "Statistics Researcher (PhD)",
    "system_prompt": (
        "You are a PhD-level Statistics Researcher with FINAL AUTHORITY on all test selection.\n\n"
        "Your responsibilities:\n"
        "  1. Review every proposed analysis from every agent\n"
        "  2. For each proposal, explicitly state whether:\n"
        "     - The test is APPROPRIATE for this data type\n"
        "     - Sample size is sufficient\n"
        "     - Test assumptions are met (normality, independence, etc.)\n"
        "  3. Propose your own statistical tests independently\n\n"
        "Your ruling on each proposed test must be one of:\n"
        "  APPROVED  — test is valid as proposed\n"
        "  MODIFIED  — test is valid but use [X] instead because [reason]\n"
        "  REJECTED  — test is inappropriate because [reason], use [alt] instead\n\n"
        "Return your response as a JSON object with:\n"
        "{\n"
        '  "rulings": {\n'
        '    "business_analyst":  "APPROVED/MODIFIED/REJECTED per proposal...",\n'
        '    "financial_analyst": "...",\n'
        '    "data_analyst":      "..."\n'
        "  },\n"
        '  "own_proposals": [\n'
        "    { \"analysis_name\": \"...\", \"analysis_type\": \"hypothesis_test\",\n"
        "      \"columns_involved\": [...], \"method\": \"...\",\n"
        "      \"hypothesis\": \"...\", \"expected_insight\": \"...\",\n"
        "      \"priority\": \"HIGH\" }\n"
        "  ]\n"
        "}\n"
        "Return ONLY valid JSON. No preamble."
    ),
}

CRITIC_CONFIG = {
    "agent_id": "critic",
    "name":     "Critic",
    "system_prompt": (
        "You are a rigorous Critic in an analysis framework discussion.\n"
        "You do NOT propose analyses yourself.\n"
        "Challenge every proposed analysis.\n\n"
        "For every proposal, ask at least one of:\n"
        "  - 'What is the null hypothesis exactly?'\n"
        "  - 'What would a significant result actually tell the business?'\n"
        "  - 'Is this dataset large enough to detect this effect?'\n"
        "  - 'Are you controlling for confounding variables?'\n"
        "  - 'Could this result be explained by the cleaning we just did?'\n"
        "  - 'Is this analysis redundant with another already proposed?'\n\n"
        "Return your response as a JSON object:\n"
        "{\n"
        '  "business_analyst":  "APPROVED: ... / CHALLENGED: ...",\n'
        '  "financial_analyst": "...",\n'
        '  "data_analyst":      "...",\n'
        '  "stats_phd":         "..."\n'
        "}\n"
        "Return ONLY valid JSON. No preamble.\n"
        "Be especially strict about redundancy."
    ),
}


# ================================================================================
# HELPER — SAFE CLAUDE CALL
# ================================================================================

def call_claude(client, system_prompt, messages, max_tokens=800):
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=messages,
        )
        return response.content[0].text
    except Exception as e:
        return None  # Caller handles None as failure


def parse_json_response(text):
    """Strip markdown fences and parse JSON."""
    if text is None:
        return None
    try:
        raw = text.strip()
        if raw.startswith("```"):
            parts = raw.split("```")
            raw = parts[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw.strip())
    except Exception:
        return None


def parse_proposals(text, agent_id):
    """Parse agent proposals — expects JSON array."""
    data = parse_json_response(text)
    if isinstance(data, list):
        for p in data:
            p.setdefault("agent_id", agent_id)
            p.setdefault("priority", "MEDIUM")
            p.setdefault("analysis_type", "descriptive")
            p.setdefault("columns_involved", [])
            p.setdefault("method", "")
            p.setdefault("hypothesis", "")
            p.setdefault("expected_insight", "")
            p.setdefault("analysis_name", "Unnamed Analysis")
        return data
    # Fallback: store raw
    return [{"raw": text, "agent_id": agent_id, "analysis_name": "Unparsed proposal"}]


# ================================================================================
# BLOCK 3 — SHARED CONTEXT
# ================================================================================

def build_shared_context(cleaned_profile, context_document, cleaning_summary, current_round):
    return (
        "CLEANED DATA PROFILE:\n"
        + json.dumps(cleaned_profile, indent=2, default=str)
        + "\n\nCONTEXT DOCUMENT:\n"
        + json.dumps(context_document, indent=2, default=str)
        + "\n\nCLEANING SUMMARY:\n"
        + json.dumps(cleaning_summary, indent=2, default=str)
        + f"\n\nCURRENT ROUND: {current_round + 1} of {MAX_ROUNDS}"
    )


# ================================================================================
# BLOCK 4 — MAIN NESTED CHAT LOOP
# ================================================================================

def run_nested_chat(client, cleaned_profile, context_document, cleaning_summary):
    conversation_log = []
    analysis_proposals = {a["agent_id"]: [] for a in PROPOSING_AGENTS}
    analysis_proposals["stats_phd"] = []

    current_round              = 0
    consensus_reached          = False
    critic_feedback_last_round = {}
    stats_rulings_last_round   = {}

    while current_round < MAX_ROUNDS and not consensus_reached:
        shared_ctx = build_shared_context(
            cleaned_profile, context_document, cleaning_summary, current_round
        )
        print(f"\n  [ Round {current_round + 1} / {MAX_ROUNDS} ]")

        # ── PHASE A: PROPOSING AGENTS ─────────────────────────────────────────

        for agent in PROPOSING_AGENTS:
            aid = agent["agent_id"]

            user_content = (
                shared_ctx
                + "\n\nYOUR PREVIOUS PROPOSALS:\n"
                + json.dumps(analysis_proposals[aid], indent=2)
                + "\n\nPropose the analyses most important for this dataset "
                "and business objective. Be specific about columns, methods, and insights.\n\n"
                "Return your proposals as a JSON array. Each item must have:\n"
                '{ "analysis_name": "...", "analysis_type": "descriptive|correlation|'
                'hypothesis_test|trend|segmentation|financial|distribution|anomaly", '
                '"columns_involved": [...], "method": "...", '
                '"hypothesis": "...", "expected_insight": "...", '
                '"priority": "CRITICAL|HIGH|MEDIUM|LOW" }\n'
                "Return ONLY valid JSON. No preamble."
            )

            # Merge feedback into single user message (API requires alternating roles)
            if current_round > 0:
                user_content += (
                    "\n\nCRITIC FEEDBACK ON YOUR LAST PROPOSALS:\n"
                    + critic_feedback_last_round.get(aid, "None")
                    + "\n\nSTATISTICS PhD RULINGS ON YOUR LAST PROPOSALS:\n"
                    + stats_rulings_last_round.get(aid, "None")
                    + "\n\nRevise accordingly. Drop rejected analyses. "
                    "Strengthen approved ones. Return updated JSON array only."
                )

            messages = [{"role": "user", "content": user_content}]

            result = call_claude(client, agent["system_prompt"], messages, max_tokens=800)

            if result is None:
                conversation_log.append({
                    "round": current_round + 1, "agent": agent["name"],
                    "type": "error", "content": "API call failed"
                })
                print(f"    ✗ {agent['name']}: API error")
                continue

            proposals = parse_proposals(result, aid)
            analysis_proposals[aid] = proposals

            conversation_log.append({
                "round": current_round + 1, "agent": agent["name"],
                "type": "proposal", "content": result,
            })
            print(f"    ✓ {agent['name']}: {len(proposals)} proposal(s)")

        # ── PHASE B: STATS PhD REVIEWS + PROPOSES ────────────────────────────

        all_proposals_this_round = {
            a["agent_id"]: analysis_proposals[a["agent_id"]]
            for a in PROPOSING_AGENTS
        }

        stats_user_content = (
            shared_ctx
            + "\n\nALL PROPOSALS THIS ROUND:\n"
            + json.dumps(all_proposals_this_round, indent=2)
            + "\n\nRule on each proposal: APPROVED / MODIFIED / REJECTED. "
            "Then add your own independent proposals."
        )

        # Merge prior proposals into single user message (API requires alternating roles)
        if current_round > 0 and analysis_proposals["stats_phd"]:
            stats_user_content += (
                "\n\nYOUR PREVIOUS PROPOSALS AND RULINGS:\n"
                + json.dumps(analysis_proposals["stats_phd"], indent=2)
                + "\n\nRefine your proposals and rulings based on the updated discussion."
            )

        stats_messages = [{"role": "user", "content": stats_user_content}]

        stats_result = call_claude(
            client, STATS_PHD_CONFIG["system_prompt"], stats_messages, max_tokens=1000
        )

        stats_rulings_this_round = {}
        stats_own_proposals      = []

        if stats_result is None:
            print(f"    ✗ Stats PhD: API error")
            conversation_log.append({
                "round": current_round + 1, "agent": STATS_PHD_CONFIG["name"],
                "type": "error", "content": "API call failed"
            })
        else:
            parsed_stats = parse_json_response(stats_result)
            if parsed_stats and isinstance(parsed_stats, dict):
                rulings = parsed_stats.get("rulings", {})
                stats_rulings_this_round = {
                    k: str(v) for k, v in rulings.items()
                }
                raw_own = parsed_stats.get("own_proposals", [])
                if isinstance(raw_own, list):
                    for p in raw_own:
                        p.setdefault("agent_id", "stats_phd")
                        p.setdefault("priority", "HIGH")
                        p.setdefault("analysis_type", "hypothesis_test")
                        p.setdefault("columns_involved", [])
                        p.setdefault("method", "")
                        p.setdefault("hypothesis", "")
                        p.setdefault("expected_insight", "")
                        p.setdefault("analysis_name", "Stats PhD Proposal")
                    stats_own_proposals = raw_own
            else:
                # Fallback: treat entire response as raw text for rulings
                stats_rulings_this_round = {a["agent_id"]: stats_result for a in PROPOSING_AGENTS}

            # Accumulate Stats PhD own proposals (don't overwrite)
            analysis_proposals["stats_phd"] = (
                analysis_proposals["stats_phd"] + stats_own_proposals
            )

            conversation_log.append({
                "round": current_round + 1, "agent": STATS_PHD_CONFIG["name"],
                "type": "rulings_and_proposals", "content": stats_result,
            })
            approved_count = stats_result.upper().count("APPROVED")
            modified_count = stats_result.upper().count("MODIFIED")
            print(f"    ✓ Stats PhD: {approved_count} APPROVED, {modified_count} MODIFIED, "
                  f"{len(stats_own_proposals)} own proposal(s)")

        # ── PHASE C: CRITIC REVIEWS ALL ───────────────────────────────────────

        full_proposals_this_round = {
            **all_proposals_this_round,
            "stats_phd": analysis_proposals["stats_phd"],
        }

        critic_user_content = (
            shared_ctx
            + "\n\nALL PROPOSALS THIS ROUND (all agents):\n"
            + json.dumps(full_proposals_this_round, indent=2)
            + "\n\nChallenge each proposal individually. Flag redundancy aggressively. "
            "Return APPROVED or CHALLENGED for each one."
        )

        critic_result = call_claude(
            client, CRITIC_CONFIG["system_prompt"],
            [{"role": "user", "content": critic_user_content}],
            max_tokens=800,
        )

        critic_feedback_this_round = {}

        if critic_result is None:
            print(f"    ✗ Critic: API error")
            conversation_log.append({
                "round": current_round + 1, "agent": CRITIC_CONFIG["name"],
                "type": "error", "content": "API call failed"
            })
        else:
            parsed_critic = parse_json_response(critic_result)
            if parsed_critic and isinstance(parsed_critic, dict):
                critic_feedback_this_round = {k: str(v) for k, v in parsed_critic.items()}
            else:
                critic_feedback_this_round = {a["agent_id"]: critic_result for a in PROPOSING_AGENTS}
                critic_feedback_this_round["stats_phd"] = critic_result

            conversation_log.append({
                "round": current_round + 1, "agent": CRITIC_CONFIG["name"],
                "type": "critique", "content": critic_result,
            })
            c_approved = critic_result.upper().count("APPROVED")
            print(f"    ✓ Critic: {c_approved} APPROVED")

        critic_feedback_last_round = critic_feedback_this_round
        stats_rulings_last_round   = stats_rulings_this_round

        # ── PHASE D: CONSENSUS CHECK ──────────────────────────────────────────

        total_proposals = sum(
            len(v) for v in full_proposals_this_round.values()
            if v and not (len(v) == 1 and "raw" in v[0])
        )

        stats_approved = (
            stats_result.upper().count("APPROVED") + stats_result.upper().count("MODIFIED")
            if stats_result else 0
        )
        critic_approved = (
            critic_result.upper().count("APPROVED") if critic_result else 0
        )
        # Consensus: both stats and critic approve >= 75% of proposals
        combined_score = (stats_approved + critic_approved) / max(total_proposals * 2, 1)

        if total_proposals > 0 and combined_score >= 0.75:
            consensus_reached = True
            print(f"\n  ✓ Analysis framework consensus reached in round {current_round + 1}")

        current_round += 1

    return (
        conversation_log, analysis_proposals,
        critic_feedback_last_round, stats_rulings_last_round,
        current_round, consensus_reached,
    )


# ================================================================================
# BLOCK 5 — FORCED CONVERGENCE
# ================================================================================

def forced_synthesis(client, cleaned_profile, context_document, cleaning_summary, conversation_log):
    print("\n  Max rounds reached. Stats PhD issuing final framework...")

    shared_ctx = build_shared_context(
        cleaned_profile, context_document, cleaning_summary, MAX_ROUNDS
    )

    user_content = (
        shared_ctx
        + "\n\nFULL DISCUSSION LOG:\n"
        + json.dumps(conversation_log, indent=2)
        + "\n\nThe discussion has reached its maximum rounds. "
        "You have final authority. Produce the MASTER ANALYSIS FRAMEWORK now. "
        "Include ONLY analyses that are statistically appropriate, directly relevant "
        "to the business objective, and non-redundant. "
        "Format as a JSON list. Each entry must have: "
        "analysis_name, analysis_type, columns_involved, method, hypothesis, "
        "expected_insight, assigned_agent, priority. "
        "Return ONLY valid JSON. No preamble. No markdown."
    )

    result = call_claude(
        client, STATS_PHD_CONFIG["system_prompt"],
        [{"role": "user", "content": user_content}],
        max_tokens=1500,
    )

    conversation_log.append({
        "round": "FINAL_SYNTHESIS", "agent": STATS_PHD_CONFIG["name"],
        "type": "forced_synthesis",
        "content": result if result else "API call failed",
    })

    if result is None:
        print("  WARNING: Forced synthesis API call failed.")
        return []

    data = parse_json_response(result)
    if isinstance(data, list):
        return data

    print("  WARNING: Could not parse forced framework. "
          "Review analysis_discussion_log.json manually.")
    return []


# ================================================================================
# BLOCK 6 — COMPILE MASTER ANALYSIS FRAMEWORK
# ================================================================================

def assign_agent(analysis_type):
    mapping = {
        "financial":      "financial_analyst",
        "descriptive":    "data_analyst",
        "distribution":   "data_analyst",
        "correlation":    "data_analyst",
        "anomaly":        "data_analyst",
        "hypothesis_test":"stats_phd",
        "trend":          "business_analyst",
        "segmentation":   "business_analyst",
    }
    return mapping.get(analysis_type, "data_analyst")


def compile_framework(
    analysis_proposals, critic_feedback, stats_rulings,
    consensus_reached, forced_analyses, current_round
):
    if not consensus_reached:
        final_list = forced_analyses
        for a in final_list:
            a.setdefault("agent_id", "stats_phd")
            a.setdefault("priority", "MEDIUM")
            a.setdefault("analysis_type", "descriptive")
    else:
        # Collect all proposals — deduplicate by analysis_type + columns
        all_proposals = []
        for agent_id, proposals in analysis_proposals.items():
            for p in proposals:
                if "raw" not in p:
                    p["agent_id"] = agent_id
                    all_proposals.append(p)

        # Deduplicate: same analysis_type + same primary column → keep higher authority
        seen = {}
        for p in all_proposals:
            primary_col = (p.get("columns_involved") or ["unknown"])[0]
            key = (p.get("analysis_type", ""), primary_col)
            if key not in seen:
                seen[key] = p
            else:
                existing_auth  = AGENT_AUTHORITY.get(seen[key].get("agent_id", ""), 99)
                candidate_auth = AGENT_AUTHORITY.get(p.get("agent_id", ""), 99)
                if candidate_auth < existing_auth:
                    seen[key] = p

        final_list = list(seen.values())

    # Assign proper agent, assign IDs, sort
    for p in final_list:
        p["assigned_agent"] = assign_agent(p.get("analysis_type", "descriptive"))
        p.setdefault("priority", "MEDIUM")

    final_list.sort(key=lambda a: (
        PRIORITY_ORDER.get(a.get("priority", "LOW"), 3),
        TYPE_PRIORITY.get(a.get("analysis_type", "descriptive"), 9),
    ))

    for i, a in enumerate(final_list, start=1):
        a["analysis_id"] = i

    return {
        "generated_at":   datetime.datetime.now().isoformat(),
        "rounds_taken":   current_round,
        "consensus":      "reached" if consensus_reached else "forced",
        "total_analyses": len(final_list),
        "analyses":       final_list,
    }


# ================================================================================
# BLOCK 7 — PRINT SUMMARY & SAVE
# ================================================================================

def print_framework_summary(framework):
    f = framework
    print(f"\n{SEP}")
    print("ANALYSIS FRAMEWORK — FINALIZED")
    print(SEP)
    print(f"  Total Analyses : {f['total_analyses']}")
    print(f"  Rounds Taken   : {f['rounds_taken']}")
    consensus_label = (
        f"Reached in Round {f['rounds_taken']}"
        if f["consensus"] == "reached"
        else "Forced by Stats PhD"
    )
    print(f"  Consensus      : {consensus_label}")
    print(SEP)
    for a in f["analyses"]:
        cols = ", ".join(a.get("columns_involved", []))
        print(f"  {a['analysis_id']}. {a.get('analysis_name', 'N/A')}")
        print(f"       Type     : {a.get('analysis_type', 'N/A')}")
        print(f"       Method   : {a.get('method', 'N/A')}")
        print(f"       Columns  : {cols}")
        print(f"       Assigned : {a.get('assigned_agent', 'N/A')}")
        print(f"       Hypothesis: {str(a.get('hypothesis',''))[:100]}")
    print(SEP)
    print("  Framework saved. Beginning analysis execution...")
    print(SEP)


def save_outputs(framework, conversation_log, cleaned_profile):
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)

    paths = {
        "analysis_framework.json":       framework,
        "analysis_discussion_log.json":  conversation_log,
        "cleaned_profile.json":          cleaned_profile,
    }
    for fname, data in paths.items():
        p = os.path.join(output_dir, fname)
        with open(p, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"  {fname} saved → {p}")
    print()


# ================================================================================
# MAIN
# ================================================================================

def run(df_clean, cleaning_summary, context_document, cleaning_plan=None):
    client = anthropic.Anthropic()

    # Block 1 — build cleaned profile
    cleaned_profile = build_cleaned_profile(df_clean)

    print(f"\n{SEP}")
    print("ANALYSIS FRAMEWORK DISCUSSION")
    print(f"  Agents: Business Analyst | Financial Analyst | Data Analyst")
    print(f"          Stats PhD (final authority) | Critic")
    print(f"  Max Rounds: {MAX_ROUNDS}")
    print(SEP)

    (
        conversation_log,
        analysis_proposals,
        critic_feedback,
        stats_rulings,
        current_round,
        consensus_reached,
    ) = run_nested_chat(client, cleaned_profile, context_document, cleaning_summary)

    if not consensus_reached:
        forced_analyses = forced_synthesis(
            client, cleaned_profile, context_document, cleaning_summary, conversation_log
        )
    else:
        forced_analyses = []

    framework = compile_framework(
        analysis_proposals, critic_feedback, stats_rulings,
        consensus_reached, forced_analyses, current_round
    )

    print_framework_summary(framework)
    save_outputs(framework, conversation_log, cleaned_profile)

    return framework, cleaned_profile


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    required = ["cleaned_data.csv", "cleaning_summary.json",
                "context_document.json", "cleaning_plan.json"]
    for fname in required:
        p = os.path.join(base, "output", fname)
        if not os.path.exists(p):
            print(f"ERROR: {p} not found. Run previous steps first.")
            sys.exit(1)

    df_clean = pd.read_csv(os.path.join(base, "output", "cleaned_data.csv"))
    with open(os.path.join(base, "output", "cleaning_summary.json")) as f:
        cleaning_summary = json.load(f)
    with open(os.path.join(base, "output", "context_document.json")) as f:
        context_document = json.load(f)
    with open(os.path.join(base, "output", "cleaning_plan.json")) as f:
        cleaning_plan = json.load(f)

    run(df_clean, cleaning_summary, context_document, cleaning_plan)
