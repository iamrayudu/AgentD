"""
STEP 5 — Cleaning Executor
AI-Powered Business Data Analysis System

Pure deterministic Python. No agents. Applies the cleaning plan to the data.
"""

import os
import json
import sys
import datetime
import pandas as pd

SEP = "─" * 57


# ================================================================================
# BLOCK 1 — PRE-EXECUTION SAFETY SETUP
# ================================================================================

def setup(df, cleaning_plan, context_document):
    df_clean = df.copy()

    protected_columns = (
        context_document
        .get("extracted_context", {})
        .get("key_columns", [])
    )

    execution_log = []

    actions = cleaning_plan.get("actions", [])
    # Already sorted by priority from Step 4, but re-sort defensively
    priority_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    actions = sorted(actions, key=lambda a: priority_order.get(a.get("priority", "LOW"), 3))

    return df_clean, protected_columns, execution_log, actions


# ================================================================================
# BLOCK 2 — PRE-EXECUTION SNAPSHOT
# ================================================================================

def snapshot(df):
    return {
        "total_rows":     len(df),
        "total_columns":  len(df.columns),
        "null_counts":    df.isnull().sum().to_dict(),
        "dtypes":         df.dtypes.astype(str).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }


# ================================================================================
# BLOCK 3 — EXECUTE EACH ACTION
# ================================================================================

def execute_actions(df_clean, actions, protected_columns, execution_log):
    today = pd.Timestamp.now().normalize()

    for action in actions:
        action_id   = action.get("action_id", "?")
        column      = action.get("column", "")
        action_type = action.get("action_type", "")
        method      = str(action.get("method", "")).strip()

        # ── SAFETY CHECKS ────────────────────────────────────────────────────

        if action_type == "drop_column" and column in protected_columns:
            execution_log.append({
                "action_id": action_id,
                "column":    column,
                "status":    "SKIPPED",
                "reason":    "Column is protected (key column). Cannot drop.",
            })
            continue

        is_dataset_wide = column.lower() in ("dataset-wide", "all", "")
        if not is_dataset_wide and column not in df_clean.columns:
            execution_log.append({
                "action_id": action_id,
                "column":    column,
                "status":    "SKIPPED",
                "reason":    "Column not found in dataframe.",
            })
            continue

        # ── EXECUTE ──────────────────────────────────────────────────────────

        try:

            # ── fill_nulls ───────────────────────────────────────────────────
            if action_type == "fill_nulls":
                rows_affected = int(df_clean[column].isnull().sum())
                m = method.lower()

                if m == "median":
                    df_clean[column] = df_clean[column].fillna(df_clean[column].median())
                elif m == "mean":
                    df_clean[column] = df_clean[column].fillna(df_clean[column].mean())
                elif m == "mode":
                    df_clean[column] = df_clean[column].fillna(df_clean[column].mode()[0])
                elif m == "forward_fill":
                    df_clean[column] = df_clean[column].ffill()
                elif m == "backward_fill":
                    df_clean[column] = df_clean[column].bfill()
                elif m.startswith("constant:"):
                    value = method[len("constant:"):].strip()
                    df_clean[column] = df_clean[column].fillna(value)
                else:
                    df_clean[column] = df_clean[column].fillna(method)

                execution_log.append({
                    "action_id": action_id, "column": column,
                    "action_type": action_type, "method": method,
                    "status": "SUCCESS", "rows_affected": rows_affected,
                })

            # ── drop_nulls ───────────────────────────────────────────────────
            elif action_type == "drop_nulls":
                rows_before = len(df_clean)
                df_clean = df_clean.dropna(subset=[column]).reset_index(drop=True)
                rows_removed = rows_before - len(df_clean)

                execution_log.append({
                    "action_id": action_id, "column": column,
                    "action_type": action_type,
                    "status": "SUCCESS", "rows_removed": rows_removed,
                })

            # ── cap_outliers ─────────────────────────────────────────────────
            elif action_type == "cap_outliers":
                m = method.lower()
                if m == "iqr":
                    q1  = df_clean[column].quantile(0.25)
                    q3  = df_clean[column].quantile(0.75)
                    iqr = q3 - q1
                    lb  = q1 - 1.5 * iqr
                    ub  = q3 + 1.5 * iqr
                else:  # zscore default
                    mean = df_clean[column].mean()
                    std  = df_clean[column].std()
                    lb   = mean - 3 * std
                    ub   = mean + 3 * std

                rows_affected = int(
                    ((df_clean[column] < lb) | (df_clean[column] > ub)).sum()
                )
                df_clean[column] = df_clean[column].clip(lb, ub)

                execution_log.append({
                    "action_id": action_id, "column": column,
                    "action_type": action_type, "method": method,
                    "status": "SUCCESS",
                    "rows_affected": rows_affected,
                    "lower_bound": round(float(lb), 4),
                    "upper_bound": round(float(ub), 4),
                })

            # ── fix_dtype ────────────────────────────────────────────────────
            elif action_type == "fix_dtype":
                m = method.lower()
                if m == "to_numeric":
                    df_clean[column] = pd.to_numeric(df_clean[column], errors="coerce")
                elif m == "to_datetime":
                    df_clean[column] = pd.to_datetime(df_clean[column], errors="coerce")
                elif m == "to_string":
                    df_clean[column] = df_clean[column].astype(str)
                elif m == "to_integer":
                    df_clean[column] = pd.to_numeric(
                        df_clean[column], errors="coerce"
                    ).astype("Int64")
                else:
                    df_clean[column] = df_clean[column].astype(method)

                new_nulls = int(df_clean[column].isnull().sum())
                execution_log.append({
                    "action_id": action_id, "column": column,
                    "action_type": action_type, "method": method,
                    "status": "SUCCESS", "new_nulls_introduced": new_nulls,
                })

            # ── drop_duplicates ──────────────────────────────────────────────
            elif action_type == "drop_duplicates":
                rows_before = len(df_clean)
                if is_dataset_wide:
                    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
                else:
                    df_clean = df_clean.drop_duplicates(subset=[column]).reset_index(drop=True)
                rows_removed = rows_before - len(df_clean)

                execution_log.append({
                    "action_id": action_id, "column": column,
                    "action_type": action_type,
                    "status": "SUCCESS", "rows_removed": rows_removed,
                })

            # ── drop_column ──────────────────────────────────────────────────
            elif action_type == "drop_column":
                df_clean = df_clean.drop(columns=[column])
                execution_log.append({
                    "action_id": action_id, "column": column,
                    "action_type": action_type,
                    "status": "SUCCESS", "column_dropped": column,
                })

            # ── standardize_format ───────────────────────────────────────────
            elif action_type == "standardize_format":
                m = method.lower()
                if m == "lowercase":
                    df_clean[column] = df_clean[column].astype(str).str.lower().str.strip()
                elif m == "uppercase":
                    df_clean[column] = df_clean[column].astype(str).str.upper().str.strip()
                elif m == "titlecase":
                    df_clean[column] = df_clean[column].astype(str).str.title().str.strip()
                elif m == "strip_whitespace":
                    df_clean[column] = df_clean[column].astype(str).str.strip()
                elif m == "remove_special_chars":
                    df_clean[column] = df_clean[column].astype(str).str.replace(
                        r"[^a-zA-Z0-9\s]", "", regex=True
                    )
                elif method.lower().startswith("regex:"):
                    pattern = method[len("regex:"):].strip()
                    df_clean[column] = df_clean[column].astype(str).str.replace(
                        pattern, "", regex=True
                    )
                else:
                    df_clean[column] = df_clean[column].astype(str).str.strip()

                execution_log.append({
                    "action_id": action_id, "column": column,
                    "action_type": action_type, "method": method,
                    "status": "SUCCESS",
                })

            # ── flag_invalid ─────────────────────────────────────────────────
            elif action_type == "flag_invalid":
                new_col = column + "_invalid_flag"
                m = method.lower()
                if m == "negative_values":
                    df_clean[new_col] = df_clean[column] < 0
                elif m == "future_dates":
                    df_clean[new_col] = pd.to_datetime(
                        df_clean[column], errors="coerce"
                    ) > today
                elif m == "zero_values":
                    df_clean[new_col] = df_clean[column] == 0
                else:
                    df_clean[new_col] = False

                flags_raised = int(df_clean[new_col].sum())
                execution_log.append({
                    "action_id": action_id, "column": column,
                    "action_type": action_type, "method": method,
                    "status": "SUCCESS",
                    "flag_column_created": new_col,
                    "flags_raised": flags_raised,
                })

            # ── remove_rows ──────────────────────────────────────────────────
            elif action_type == "remove_rows":
                rows_before = len(df_clean)
                m = method.lower()
                if m == "negative_values":
                    df_clean = df_clean[df_clean[column] >= 0]
                elif m == "future_dates":
                    df_clean = df_clean[
                        pd.to_datetime(df_clean[column], errors="coerce") <= today
                    ]
                elif method.lower().startswith("where:"):
                    condition = method[len("where:"):].strip()
                    df_clean = df_clean.query(condition)
                else:
                    execution_log.append({
                        "action_id": action_id, "column": column,
                        "action_type": action_type,
                        "status": "SKIPPED",
                        "reason": f"Unrecognized remove_rows method: '{method}'",
                    })
                    continue

                df_clean = df_clean.reset_index(drop=True)
                rows_removed = rows_before - len(df_clean)
                execution_log.append({
                    "action_id": action_id, "column": column,
                    "action_type": action_type, "method": method,
                    "status": "SUCCESS", "rows_removed": rows_removed,
                })

            else:
                execution_log.append({
                    "action_id": action_id, "column": column,
                    "action_type": action_type,
                    "status": "SKIPPED",
                    "reason": f"Unknown action_type: {action_type}",
                })

        except Exception as e:
            execution_log.append({
                "action_id":  action_id,
                "column":     column,
                "action_type": action_type,
                "status":     "FAILED",
                "error":      str(e),
            })

    return df_clean, execution_log


# ================================================================================
# BLOCK 4 — POST-EXECUTION SNAPSHOT & COMPARISON
# ================================================================================

def build_cleaning_summary(before, after, execution_log):
    nulls_before = sum(before["null_counts"].values())
    nulls_after  = sum(after["null_counts"].values())

    statuses = [e["status"] for e in execution_log]

    return {
        "rows_before":        before["total_rows"],
        "rows_after":         after["total_rows"],
        "rows_removed":       before["total_rows"]    - after["total_rows"],
        "columns_before":     before["total_columns"],
        "columns_after":      after["total_columns"],
        "columns_dropped":    before["total_columns"] - after["total_columns"],
        "nulls_before":       nulls_before,
        "nulls_after":        nulls_after,
        "nulls_resolved":     nulls_before - nulls_after,
        "duplicates_removed": before["duplicate_rows"] - after["duplicate_rows"],
        "actions_succeeded":  statuses.count("SUCCESS"),
        "actions_skipped":    statuses.count("SKIPPED"),
        "actions_failed":     statuses.count("FAILED"),
    }


# ================================================================================
# BLOCK 5 — PRINT CLEANING SUMMARY
# ================================================================================

def print_summary(cs):
    print(f"\n{SEP}")
    print("CLEANING EXECUTION — COMPLETE")
    print(SEP)
    print(f"  Rows        : {cs['rows_before']} → {cs['rows_after']}"
          f"  ({cs['rows_removed']} removed)")
    print(f"  Columns     : {cs['columns_before']} → {cs['columns_after']}")
    print(f"  Nulls       : {cs['nulls_before']} → {cs['nulls_after']}"
          f"  ({cs['nulls_resolved']} resolved)")
    print(f"  Duplicates  : {cs['duplicates_removed']} removed")
    print(SEP)
    print(f"  Actions     : {cs['actions_succeeded']} succeeded / "
          f"{cs['actions_skipped']} skipped / "
          f"{cs['actions_failed']} failed")
    print(SEP)

    if cs["actions_failed"] > 0:
        print(f"  ⚠ {cs['actions_failed']} action(s) failed. "
              "Check output/execution_log.json for details.")
    if cs["actions_skipped"] > 0:
        print(f"  ℹ {cs['actions_skipped']} action(s) skipped "
              "(protected columns or missing columns).")

    print(SEP)
    print("  Clean data saved. Proceeding to analysis phase...")
    print(SEP)


# ================================================================================
# BLOCK 6 — SAVE ALL OUTPUTS
# ================================================================================

def save_outputs(df_clean, execution_log, cleaning_summary):
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)

    csv_path     = os.path.join(output_dir, "cleaned_data.csv")
    log_path     = os.path.join(output_dir, "execution_log.json")
    summary_path = os.path.join(output_dir, "cleaning_summary.json")

    df_clean.to_csv(csv_path, index=False)

    with open(log_path, "w") as f:
        json.dump(execution_log, f, indent=2, default=str)
    with open(summary_path, "w") as f:
        json.dump(cleaning_summary, f, indent=2, default=str)

    print(f"  cleaned_data.csv saved       → {csv_path}")
    print(f"  execution_log.json saved     → {log_path}")
    print(f"  cleaning_summary.json saved  → {summary_path}\n")


# ================================================================================
# MAIN
# ================================================================================

def run(df, cleaning_plan, context_document):
    df_clean, protected_columns, execution_log, actions = setup(
        df, cleaning_plan, context_document
    )

    print(f"\n{SEP}")
    print("CLEANING EXECUTOR")
    print(f"  Protected columns : {protected_columns or 'none'}")
    print(f"  Actions to apply  : {len(actions)}")
    print(SEP)

    before_snap = snapshot(df_clean)
    df_clean, execution_log = execute_actions(
        df_clean, actions, protected_columns, execution_log
    )
    after_snap = snapshot(df_clean)

    cleaning_summary = build_cleaning_summary(before_snap, after_snap, execution_log)
    print_summary(cleaning_summary)
    save_outputs(df_clean, execution_log, cleaning_summary)

    return df_clean, cleaning_summary


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    required = ["raw_profile.json", "cleaning_plan.json", "context_document.json"]
    for fname in required:
        p = os.path.join(base, "output", fname)
        if not os.path.exists(p):
            print(f"ERROR: {p} not found. Run previous steps first.")
            sys.exit(1)

    # Reload original file from raw_profile to get the dataframe
    with open(os.path.join(base, "output", "raw_profile.json"))      as f: raw_profile      = json.load(f)
    with open(os.path.join(base, "output", "cleaning_plan.json"))    as f: cleaning_plan    = json.load(f)
    with open(os.path.join(base, "output", "context_document.json")) as f: context_document = json.load(f)

    original_path = raw_profile["file_meta"]["file_path"]
    file_ext      = raw_profile["file_meta"]["file_type"]

    if file_ext == ".csv":
        df = pd.read_csv(original_path)
    else:
        df = pd.read_excel(original_path)

    run(df, cleaning_plan, context_document)
