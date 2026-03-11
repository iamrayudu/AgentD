"""
AI-Powered Business Data Analysis System
Main pipeline entry point — runs all steps in sequence.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from step1_ingestion          import run as run_step1
from step2_domain_inference   import run as run_step2
from step3_contextual_qa      import run as run_step3
from step4_cleaning_discussion  import run as run_step4
from step5_cleaning_executor   import run as run_step5
from step6_analysis_framework  import run as run_step6
from step7_analysis_execution  import run as run_step7
from step8_insight_synthesis   import run as run_step8


def main():
    print("\n" + "=" * 57)
    print("  AI-POWERED BUSINESS DATA ANALYSIS SYSTEM")
    print("=" * 57 + "\n")

    # STEP 1 — File Ingestion & Validation
    print("[ STEP 1 ] File Ingestion & Validation Gate\n")
    raw_profile = run_step1()

    # Reload the original dataframe — needed by Step 5
    file_path = raw_profile["file_meta"]["file_path"]
    file_ext  = raw_profile["file_meta"]["file_type"]
    df = pd.read_csv(file_path) if file_ext == ".csv" else pd.read_excel(file_path)

    # STEP 2 — Domain Inference Agent
    print("\n[ STEP 2 ] Domain Inference Agent\n")
    raw_profile, domain_briefing = run_step2(raw_profile)

    # STEP 3 — Contextual Q&A
    print("\n[ STEP 3 ] Contextual Q&A — Building Context Document\n")
    context_document = run_step3(raw_profile, domain_briefing)

    # STEP 4 — Multi-Agent Cleaning Discussion
    print("\n[ STEP 4 ] Multi-Agent Cleaning Strategy Discussion\n")
    cleaning_plan = run_step4(raw_profile, context_document)

    # STEP 5 — Cleaning Executor
    print("\n[ STEP 5 ] Cleaning Executor\n")
    df_clean, cleaning_summary = run_step5(df, cleaning_plan, context_document)

    # STEP 6 — Analysis Framework Discussion
    print("\n[ STEP 6 ] Analysis Framework Discussion\n")
    analysis_framework, cleaned_profile = run_step6(
        df_clean, cleaning_summary, context_document, cleaning_plan
    )

    # STEP 7 — Analysis Execution
    print("\n[ STEP 7 ] Analysis Execution\n")
    raw_results = run_step7(df_clean, analysis_framework, cleaned_profile, context_document)

    # STEP 8 — Insight Synthesis
    print("\n[ STEP 8 ] Insight Synthesis\n")
    insights_output = run_step8(raw_results, context_document)

    print("\n" + "=" * 57)
    print("  PIPELINE COMPLETE")
    print("  All outputs saved to the output/ folder.")
    print("=" * 57 + "\n")

    return (raw_profile, domain_briefing, context_document,
            cleaning_plan, df_clean, cleaning_summary,
            analysis_framework, cleaned_profile,
            raw_results, insights_output)


if __name__ == "__main__":
    main()
