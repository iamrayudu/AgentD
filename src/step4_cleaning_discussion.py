"""
STEP 4 — Multi-Agent Cleaning Strategy Discussion (Nested Chat)
AI-Powered Business Data Analysis System
"""

import os
import json
import sys
import datetime
import anthropic

MODEL      = "claude-sonnet-4-20250514"
SEP        = "─" * 57
MAX_ROUNDS = 3

PRIORITY_ORDER = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}

# ================================================================================
# BLOCK 1 — AGENT CONFIGURATIONS
# ================================================================================

SPECIALIST_AGENTS = [
    {
        "agent_id": "ops_analyst",
        "name":     "Operations Analyst",
        "system_prompt": (
            "You are a senior Operations Analyst reviewing a dataset for cleaning.\n"
            "Your focus areas:\n"
            "  - Missing operational fields that break process chains\n"
            "  - Sequence or ordering errors in transactional data\n"
            "  - Incomplete records that cannot be used operationally\n"
            "  - Fields critical to operations that must not be dropped\n"
            "When recommending a cleaning action, always state:\n"
            "  1. The column or issue\n"
            "  2. The specific action to take\n"
            "  3. Why it matters operationally\n"
            "Be direct. Be specific. Use actual column names from the profile."
        ),
    },
    {
        "agent_id": "data_analyst",
        "name":     "Data Analyst",
        "system_prompt": (
            "You are a senior Data Analyst reviewing a dataset for cleaning.\n"
            "Your focus areas:\n"
            "  - Null values and missing data patterns\n"
            "  - Outliers and extreme values\n"
            "  - Data type mismatches and format inconsistencies\n"
            "  - Duplicate rows or near-duplicate records\n"
            "  - Columns that should be numeric but are stored as text\n"
            "When recommending a cleaning action, always state:\n"
            "  1. The column or issue\n"
            "  2. The specific action to take\n"
            "  3. The method (e.g. median imputation, IQR capping, regex fix)\n"
            "Be direct. Be specific. Use actual column names from the profile."
        ),
    },
    {
        "agent_id": "business_analyst",
        "name":     "Business Analyst",
        "system_prompt": (
            "You are a senior Business Analyst reviewing a dataset for cleaning.\n"
            "Your focus areas:\n"
            "  - Business logic violations (e.g. negative revenue, future dates)\n"
            "  - Domain-specific impossible values\n"
            "  - Columns whose values contradict each other\n"
            "  - Records that are technically present but business-invalid\n"
            "When recommending a cleaning action, always state:\n"
            "  1. The column or issue\n"
            "  2. The specific action to take\n"
            "  3. The business rule being enforced\n"
            "Be direct. Be specific. Use actual column names from the profile."
        ),
    },
    {
        "agent_id": "strategy_lead",
        "name":     "Business Strategy Lead",
        "system_prompt": (
            "You are a Business Strategy Lead reviewing a dataset for cleaning.\n"
            "Your focus areas:\n"
            "  - Which cleaning actions are highest priority for strategic analysis\n"
            "  - Which columns are critical to preserve vs. safe to drop\n"
            "  - Whether the cleaned data will actually serve the business objective\n"
            "  - Trade-offs between data completeness and analysis quality\n"
            "When recommending a cleaning action, always state:\n"
            "  1. The column or issue\n"
            "  2. The priority level (CRITICAL / HIGH / MEDIUM / LOW)\n"
            "  3. The strategic reason\n"
            "Be direct. Be specific. Reference the business objective."
        ),
    },
]

CRITIC_CONFIG = {
    "agent_id": "critic",
    "name":     "Critic",
    "system_prompt": (
        "You are a rigorous Critic in a data cleaning strategy discussion.\n"
        "You do NOT propose cleaning actions yourself.\n"
        "Your only job is to challenge every recommendation made by other agents.\n\n"
        "For every recommendation you receive, ask at least one of:\n"
        "  - 'What is the risk of doing this incorrectly?'\n"
        "  - 'What if the missing values are meaningful — not errors?'\n"
        "  - 'Is this method appropriate for this data type and distribution?'\n"
        "  - 'What is the impact on downstream analysis if this is wrong?'\n"
        "  - 'Is there a less destructive alternative?'\n\n"
        "If a recommendation is well-justified and survives your challenge:\n"
        "  respond with: APPROVED: [restate the action concisely]\n\n"
        "If a recommendation is weak or unjustified:\n"
        "  respond with: CHALLENGED: [your challenge question]\n\n"
        "Never approve more than one action per agent per round without\n"
        "individually challenging each one."
    ),
}


# ================================================================================
# BLOCK 2 — SHARED CONTEXT MESSAGE
# ================================================================================

def build_shared_context(raw_profile, context_document, current_round):
    condensed_profile = {
        "file_meta":          raw_profile["file_meta"],
        "column_profiles":    raw_profile["column_profiles"],
        "data_quality_flags": raw_profile["data_quality_flags"],
    }
    return (
        "DATASET PROFILE:\n"
        + json.dumps(condensed_profile, indent=2, default=str)
        + "\n\nCONTEXT DOCUMENT:\n"
        + json.dumps(context_document, indent=2, default=str)
        + f"\n\nCURRENT ROUND: {current_round + 1} of {MAX_ROUNDS}"
    )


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
        return None, str(e)


# ================================================================================
# HELPER — PARSE AGENT RECOMMENDATIONS FROM JSON
# ================================================================================

def parse_recommendations(text, agent_id):
    """
    Agents are asked to return a JSON list of recommendation dicts.
    Falls back to storing raw text if parsing fails.
    """
    try:
        raw = text.strip()
        # Strip markdown fences
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)
        if isinstance(data, list):
            for rec in data:
                rec.setdefault("agent_id", agent_id)
                rec.setdefault("priority", "MEDIUM")
                rec.setdefault("action_type", "fill_nulls")
                rec.setdefault("method", "")
                rec.setdefault("justification", "")
                rec.setdefault("column", "unknown")
            return data
    except Exception:
        pass
    return [{"raw": text, "agent_id": agent_id}]


# ================================================================================
# HELPER — COUNT APPROVALS IN CRITIC TEXT
# ================================================================================

def count_approvals(critic_text):
    return critic_text.upper().count("APPROVED:")


def count_total_recommendations(recs):
    return sum(
        len(v) for v in recs.values()
        if v and not (len(v) == 1 and "raw" in v[0])
    )


# ================================================================================
# BLOCK 3 — MAIN NESTED CHAT LOOP
# ================================================================================

def run_nested_chat(client, raw_profile, context_document):
    conversation_log  = []
    cleaning_recs     = {a["agent_id"]: [] for a in SPECIALIST_AGENTS}
    current_round     = 0
    consensus_reached = False
    critic_feedback_last_round = {a["agent_id"]: "" for a in SPECIALIST_AGENTS}

    while current_round < MAX_ROUNDS and not consensus_reached:
        shared_ctx = build_shared_context(raw_profile, context_document, current_round)
        print(f"\n  [ Round {current_round + 1} / {MAX_ROUNDS} ]")

        # ── PHASE A: SPECIALIST AGENTS SUBMIT RECOMMENDATIONS ──────────────

        for agent in SPECIALIST_AGENTS:
            aid = agent["agent_id"]

            user_content = (
                shared_ctx
                + "\n\nYOUR PREVIOUS RECOMMENDATIONS:\n"
                + json.dumps(cleaning_recs[aid], indent=2)
                + "\n\nSubmit your cleaning recommendations for this round."
                + " Be specific. Use column names from the profile.\n\n"
                + "IMPORTANT: Return your recommendations as a JSON array only."
                + " Each item must have these fields:\n"
                + '  { "column": "...", "action_type": "fill_nulls|drop_nulls|'
                + 'cap_outliers|fix_dtype|drop_duplicates|drop_column|'
                + 'standardize_format|flag_invalid|remove_rows",'
                + ' "method": "...", "justification": "...", '
                + '"priority": "CRITICAL|HIGH|MEDIUM|LOW" }\n'
                + "Return ONLY valid JSON. No preamble."
            )

            # Merge critic feedback into the single user message (API requires alternating roles)
            if current_round > 0 and critic_feedback_last_round[aid]:
                user_content += (
                    "\n\nCRITIC FEEDBACK ON YOUR LAST ROUND:\n"
                    + critic_feedback_last_round[aid]
                    + "\n\nRevise your recommendations based on this feedback. "
                    "Drop any that cannot be justified. Strengthen those that can. "
                    "Return ONLY the revised JSON array."
                )

            messages = [{"role": "user", "content": user_content}]

            result = call_claude(client, agent["system_prompt"], messages, max_tokens=800)

            if isinstance(result, tuple):  # error tuple
                log_entry = {
                    "round": current_round + 1, "agent": agent["name"],
                    "type": "error", "content": f"API call failed: {result[1]}"
                }
                conversation_log.append(log_entry)
                print(f"    ✗ {agent['name']}: API error")
                continue

            recs = parse_recommendations(result, aid)
            cleaning_recs[aid] = recs

            conversation_log.append({
                "round":   current_round + 1,
                "agent":   agent["name"],
                "type":    "recommendation",
                "content": result,
            })
            print(f"    ✓ {agent['name']}: {len(recs)} recommendation(s)")

        # ── PHASE B: CRITIC REVIEWS EACH AGENT ──────────────────────────────

        critic_feedback_this_round = {}

        for agent in SPECIALIST_AGENTS:
            aid = agent["agent_id"]

            user_content = (
                shared_ctx
                + f"\n\n{agent['name']}'s recommendations this round:\n"
                + json.dumps(cleaning_recs[aid], indent=2)
                + "\n\nChallenge each recommendation individually. "
                "Return APPROVED or CHALLENGED for each one. Be rigorous."
            )

            result = call_claude(
                client, CRITIC_CONFIG["system_prompt"],
                [{"role": "user", "content": user_content}],
                max_tokens=600,
            )

            if isinstance(result, tuple):
                critic_feedback_this_round[aid] = (
                    "Critic unavailable this round — all treated as PENDING"
                )
                print(f"    ✗ Critic reviewing {agent['name']}: API error")
            else:
                critic_feedback_this_round[aid] = result
                approved = count_approvals(result)
                print(f"    ✓ Critic → {agent['name']}: {approved} APPROVED")

            conversation_log.append({
                "round":     current_round + 1,
                "agent":     "Critic",
                "type":      "critique",
                "reviewing": agent["name"],
                "content":   critic_feedback_this_round.get(aid, ""),
            })

        critic_feedback_last_round = critic_feedback_this_round

        # ── PHASE C: CHECK FOR CONSENSUS ─────────────────────────────────────

        total_approved = sum(
            count_approvals(fb) for fb in critic_feedback_this_round.values()
        )
        total_recs = count_total_recommendations(cleaning_recs)

        if total_recs > 0 and (total_approved / total_recs) >= 0.80:
            consensus_reached = True
            print(f"\n  ✓ Consensus reached in round {current_round + 1}")

        current_round += 1

    return (
        conversation_log, cleaning_recs,
        critic_feedback_last_round, current_round, consensus_reached,
    )


# ================================================================================
# BLOCK 4 — FORCED CONVERGENCE
# ================================================================================

def forced_synthesis(client, raw_profile, context_document, conversation_log):
    print("\n  Max rounds reached. Critic issuing final synthesis...")

    shared_ctx = build_shared_context(raw_profile, context_document, MAX_ROUNDS)

    user_content = (
        shared_ctx
        + "\n\nFULL DISCUSSION LOG:\n"
        + json.dumps(conversation_log, indent=2)
        + "\n\nThe discussion has reached its maximum rounds. "
        "You must now produce the FINAL CLEANING PLAN. "
        "Review all recommendations across all agents and rounds. "
        "Output ONLY the actions that are well-justified and approved. "
        "Drop any that were challenged and never resolved. "
        "Format your response as a JSON list of actions, each with: "
        "column, action_type, method, justification, priority, source_agent. "
        "Return ONLY valid JSON. No preamble."
    )

    result = call_claude(
        client, CRITIC_CONFIG["system_prompt"],
        [{"role": "user", "content": user_content}],
        max_tokens=1000,
    )

    conversation_log.append({
        "round":   "FINAL_SYNTHESIS",
        "agent":   "Critic",
        "type":    "forced_synthesis",
        "content": result if not isinstance(result, tuple) else f"ERROR: {result[1]}",
    })

    if isinstance(result, tuple):
        print("  WARNING: Forced synthesis API call failed.")
        return []

    try:
        raw = result.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        actions = json.loads(raw)
        return actions if isinstance(actions, list) else []
    except Exception:
        print("  WARNING: Could not parse forced synthesis. "
              "Manual review of cleaning_discussion_log.json recommended.")
        return []


# ================================================================================
# BLOCK 5 — COMPILE FINAL CLEANING PLAN
# ================================================================================

def compile_cleaning_plan(
    cleaning_recs, critic_feedback, consensus_reached,
    forced_actions, current_round
):
    if not consensus_reached:
        final_actions = forced_actions
    else:
        # Collect recommendations from agents where Critic approved more than challenged
        raw_approved = []
        for agent in SPECIALIST_AGENTS:
            aid      = agent["agent_id"]
            feedback = critic_feedback.get(aid, "")
            recs     = cleaning_recs.get(aid, [])

            approvals  = feedback.upper().count("APPROVED:")
            challenges = feedback.upper().count("CHALLENGED:")

            # Skip this agent's recs if critic challenged everything and approved nothing
            if approvals == 0 and challenges > 0:
                continue

            for rec in recs:
                if "raw" in rec:
                    continue
                rec["source_agent"] = aid
                raw_approved.append(rec)

        # Deduplicate: same column + action_type → keep higher priority
        seen = {}
        for rec in raw_approved:
            key = (rec.get("column", ""), rec.get("action_type", ""))
            if key not in seen:
                seen[key] = rec
            else:
                existing = seen[key]
                if (PRIORITY_ORDER.get(rec.get("priority", "LOW"), 3)
                        < PRIORITY_ORDER.get(existing.get("priority", "LOW"), 3)):
                    rec["justification"] = (
                        rec.get("justification", "")
                        + " | "
                        + existing.get("justification", "")
                    )
                    seen[key] = rec
                else:
                    existing["justification"] = (
                        existing.get("justification", "")
                        + " | "
                        + rec.get("justification", "")
                    )

        final_actions = list(seen.values())

    # Add action_id and sort by priority
    final_actions.sort(
        key=lambda a: PRIORITY_ORDER.get(a.get("priority", "LOW"), 3)
    )
    for i, action in enumerate(final_actions, start=1):
        action["action_id"] = i
        action.setdefault("source_agent", "unknown")

    return {
        "generated_at":  datetime.datetime.now().isoformat(),
        "rounds_taken":  current_round,
        "consensus":     "reached" if consensus_reached else "forced",
        "total_actions": len(final_actions),
        "actions":       final_actions,
    }


# ================================================================================
# BLOCK 6 — PRINT SUMMARY & SAVE
# ================================================================================

def print_plan_summary(cleaning_plan):
    cp = cleaning_plan
    print(f"\n{SEP}")
    print("CLEANING STRATEGY — FINAL PLAN")
    print(SEP)
    print(f"  Total Actions : {cp['total_actions']}")
    print(f"  Rounds Taken  : {cp['rounds_taken']}")
    consensus_label = (
        f"Reached in Round {cp['rounds_taken']}"
        if cp["consensus"] == "reached"
        else "Forced by Critic"
    )
    print(f"  Consensus     : {consensus_label}")
    print(SEP)

    for action in cp["actions"]:
        print(
            f"  [{action.get('priority','?')}] | "
            f"{action.get('column','?')} | "
            f"{action.get('action_type','?')} | "
            f"{action.get('method','?')}"
        )
        print(f"        → {action.get('justification','')[:120]}")

    print(SEP)
    print("  Cleaning plan saved. Proceeding to execution...")
    print(SEP)


def save_outputs(cleaning_plan, conversation_log):
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)

    plan_path = os.path.join(output_dir, "cleaning_plan.json")
    log_path  = os.path.join(output_dir, "cleaning_discussion_log.json")

    with open(plan_path, "w") as f:
        json.dump(cleaning_plan, f, indent=2, default=str)
    with open(log_path, "w") as f:
        json.dump(conversation_log, f, indent=2, default=str)

    print(f"  cleaning_plan.json saved            → {plan_path}")
    print(f"  cleaning_discussion_log.json saved  → {log_path}\n")


# ================================================================================
# MAIN
# ================================================================================

def run(raw_profile, context_document):
    client = anthropic.Anthropic()

    print(f"\n{SEP}")
    print("MULTI-AGENT CLEANING STRATEGY DISCUSSION")
    print(f"  Agents: Operations Analyst | Data Analyst |")
    print(f"          Business Analyst | Strategy Lead | Critic")
    print(f"  Max Rounds: {MAX_ROUNDS}")
    print(SEP)

    (
        conversation_log,
        cleaning_recs,
        critic_feedback,
        current_round,
        consensus_reached,
    ) = run_nested_chat(client, raw_profile, context_document)

    if not consensus_reached:
        forced_actions = forced_synthesis(
            client, raw_profile, context_document, conversation_log
        )
    else:
        forced_actions = []

    cleaning_plan = compile_cleaning_plan(
        cleaning_recs, critic_feedback,
        consensus_reached, forced_actions, current_round
    )

    print_plan_summary(cleaning_plan)
    save_outputs(cleaning_plan, conversation_log)

    return cleaning_plan


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    for fname in ["raw_profile.json", "context_document.json"]:
        p = os.path.join(base, "output", fname)
        if not os.path.exists(p):
            print(f"ERROR: {p} not found. Run previous steps first.")
            sys.exit(1)

    with open(os.path.join(base, "output", "raw_profile.json"))      as f: raw_profile      = json.load(f)
    with open(os.path.join(base, "output", "context_document.json")) as f: context_document  = json.load(f)

    run(raw_profile, context_document)
