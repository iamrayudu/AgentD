"""
STEP 7 — Execution of All Analyses
AI-Powered Business Data Analysis System

Python computes. Agents interpret. Never the other way around.
"""

import os
import json
import sys
import numpy as np
import pandas as pd
import anthropic

from scipy.stats import (
    ttest_ind, mannwhitneyu, chi2_contingency,
    f_oneway, shapiro, pearsonr, spearmanr
)

try:
    from sklearn.preprocessing import StandardScaler
    sklearn_available = True
except ImportError:
    sklearn_available = False

MODEL = "claude-sonnet-4-20250514"
SEP   = "─" * 57


# ================================================================================
# BLOCK 1 — SETUP
# ================================================================================

def setup(analysis_framework):
    analyses = analysis_framework.get("analyses", [])
    agent_queues = {
        "business_analyst":  [],
        "financial_analyst": [],
        "data_analyst":      [],
        "stats_phd":         [],
    }
    for a in analyses:
        agent = a.get("assigned_agent", "data_analyst")
        agent_queues.setdefault(agent, []).append(a)

    return analyses, agent_queues


# ================================================================================
# HELPERS
# ================================================================================

def classify_correlation(r):
    abs_r = abs(r)
    if abs_r >= 0.7:  return "strong"
    if abs_r >= 0.4:  return "moderate"
    if abs_r >= 0.2:  return "weak"
    return "negligible"


def is_numeric(df, col):
    return pd.api.types.is_numeric_dtype(df[col])


def is_normal(df, col, sample_size=5000):
    """Quick normality check via Shapiro-Wilk."""
    series = df[col].dropna()
    if len(series) < 3:
        return False
    try:
        sample = series.sample(min(sample_size, len(series)), random_state=42)
        _, p = shapiro(sample)
        return p > 0.05
    except Exception:
        return False


def safe_round(val, decimals=4):
    try:
        return round(float(val), decimals)
    except Exception:
        return val


# ================================================================================
# BLOCK 3 — PYTHON-SIDE STATISTICAL EXECUTION
# ================================================================================

def execute_all(analyses, df_clean, cleaned_profile):
    raw_results    = []
    execution_errors = []
    numeric_cols   = cleaned_profile.get("numeric_columns", [])
    datetime_cols  = cleaned_profile.get("datetime_columns", [])
    categorical_cols = cleaned_profile.get("categorical_columns", [])

    for analysis in analyses:
        analysis_id   = analysis.get("analysis_id")
        analysis_name = analysis.get("analysis_name", "")
        analysis_type = analysis.get("analysis_type", "")
        method        = str(analysis.get("method", "")).lower().strip()
        columns       = analysis.get("columns_involved", [])
        assigned      = analysis.get("assigned_agent", "data_analyst")

        # Validate columns exist
        valid_cols = [c for c in columns if c in df_clean.columns]
        if not valid_cols and columns:
            execution_errors.append({
                "analysis_id": analysis_id,
                "analysis_name": analysis_name,
                "error": f"None of the specified columns found: {columns}"
            })
            continue

        result      = None
        method_used = method

        try:

            # ── DESCRIPTIVE ──────────────────────────────────────────────────
            if analysis_type == "descriptive":
                result = {}
                for col in valid_cols:
                    if col in numeric_cols:
                        s = df_clean[col].dropna()
                        result[col] = {
                            "mean":     safe_round(s.mean()),
                            "median":   safe_round(s.median()),
                            "std":      safe_round(s.std()),
                            "min":      safe_round(s.min()),
                            "max":      safe_round(s.max()),
                            "skewness": safe_round(s.skew()),
                            "kurtosis": safe_round(s.kurt()),
                            "q25":      safe_round(s.quantile(0.25)),
                            "q75":      safe_round(s.quantile(0.75)),
                            "n":        int(len(s)),
                        }
                if not result:
                    raise ValueError("No numeric columns found for descriptive stats")
                method_used = "descriptive statistics"

            # ── DISTRIBUTION ─────────────────────────────────────────────────
            elif analysis_type == "distribution":
                result = {}
                for col in valid_cols:
                    if col not in numeric_cols:
                        continue
                    series = df_clean[col].dropna()
                    if len(series) < 3:
                        result[col] = {"error": "Insufficient data (< 3 rows)"}
                        continue
                    sample = series.sample(
                        min(5000, len(series)), random_state=42
                    )
                    stat, p_value = shapiro(sample)
                    result[col] = {
                        "test":      "Shapiro-Wilk normality test",
                        "statistic": safe_round(stat),
                        "p_value":   safe_round(p_value),
                        "is_normal": bool(p_value > 0.05),
                        "n":         int(len(series)),
                    }
                if not result:
                    raise ValueError("No numeric columns for distribution test")
                method_used = "Shapiro-Wilk normality test"

            # ── CORRELATION ──────────────────────────────────────────────────
            elif analysis_type == "correlation":
                num_valid = [c for c in valid_cols if c in numeric_cols]

                if len(num_valid) == 2:
                    col_a, col_b = num_valid[0], num_valid[1]
                    paired = df_clean[[col_a, col_b]].dropna()
                    a_normal = is_normal(paired, col_a)
                    b_normal = is_normal(paired, col_b)

                    if a_normal and b_normal:
                        stat, p = pearsonr(paired[col_a], paired[col_b])
                        method_used = "Pearson correlation"
                    else:
                        stat, p = spearmanr(paired[col_a], paired[col_b])
                        method_used = "Spearman correlation"

                    result = {
                        "method":        method_used,
                        "correlation_r": safe_round(stat),
                        "p_value":       safe_round(p),
                        "significant":   bool(p < 0.05),
                        "strength":      classify_correlation(stat),
                        "n":             int(len(paired)),
                    }

                else:
                    # Full correlation matrix
                    cols_for_matrix = num_valid if num_valid else cleaned_profile.get("numeric_columns", [])
                    cols_for_matrix = [c for c in cols_for_matrix if c in df_clean.columns]
                    if len(cols_for_matrix) < 2:
                        raise ValueError("Need at least 2 numeric columns for correlation matrix")

                    corr_matrix = df_clean[cols_for_matrix].corr().round(4)
                    unstacked = (
                        corr_matrix.unstack()
                        .reset_index()
                        .rename(columns={"level_0": "col_a", "level_1": "col_b", 0: "r"})
                    )
                    unstacked = unstacked[unstacked["col_a"] < unstacked["col_b"]]
                    unstacked["abs_r"] = unstacked["r"].abs()
                    top5 = unstacked.nlargest(5, "abs_r")[["col_a", "col_b", "r"]].copy()
                    top5["strength"] = top5["r"].apply(classify_correlation)

                    result = {
                        "method":    "Pearson correlation matrix",
                        "matrix":    corr_matrix.to_dict(),
                        "top_pairs": top5.to_dict(orient="records"),
                    }
                    method_used = "Pearson correlation matrix"

            # ── HYPOTHESIS TEST ──────────────────────────────────────────────
            elif analysis_type == "hypothesis_test":

                if "ttest" in method or "t-test" in method or "t_test" in method:
                    cat_cols = [c for c in valid_cols if c in categorical_cols or c not in numeric_cols]
                    num_c    = [c for c in valid_cols if c in numeric_cols]
                    if not cat_cols or not num_c:
                        raise ValueError("t-test requires one categorical + one numeric column")
                    group_col = cat_cols[0]
                    value_col = num_c[0]
                    groups    = df_clean[group_col].dropna().unique()[:2]
                    ga = df_clean[df_clean[group_col] == groups[0]][value_col].dropna()
                    gb = df_clean[df_clean[group_col] == groups[1]][value_col].dropna()
                    stat, p = ttest_ind(ga, gb)
                    result = {
                        "test":        "Independent Samples t-test",
                        "group_a":     str(groups[0]), "mean_a": safe_round(ga.mean()),
                        "group_b":     str(groups[1]), "mean_b": safe_round(gb.mean()),
                        "t_statistic": safe_round(stat),
                        "p_value":     safe_round(p),
                        "significant": bool(p < 0.05),
                        "n_a": int(len(ga)), "n_b": int(len(gb)),
                    }
                    method_used = "ttest_ind"

                elif "mann" in method or "whitney" in method:
                    cat_cols = [c for c in valid_cols if c not in numeric_cols]
                    num_c    = [c for c in valid_cols if c in numeric_cols]
                    if not cat_cols or not num_c:
                        raise ValueError("Mann-Whitney requires one categorical + one numeric column")
                    group_col = cat_cols[0]
                    value_col = num_c[0]
                    groups    = df_clean[group_col].dropna().unique()[:2]
                    ga = df_clean[df_clean[group_col] == groups[0]][value_col].dropna()
                    gb = df_clean[df_clean[group_col] == groups[1]][value_col].dropna()
                    stat, p = mannwhitneyu(ga, gb, alternative="two-sided")
                    result = {
                        "test":        "Mann-Whitney U test",
                        "group_a":     str(groups[0]),
                        "group_b":     str(groups[1]),
                        "u_statistic": safe_round(stat),
                        "p_value":     safe_round(p),
                        "significant": bool(p < 0.05),
                    }
                    method_used = "mannwhitney"

                elif "chi" in method:
                    if len(valid_cols) < 2:
                        raise ValueError("Chi-square requires 2 columns")
                    col_a, col_b = valid_cols[0], valid_cols[1]
                    table = pd.crosstab(df_clean[col_a], df_clean[col_b])
                    if table.values.min() < 5:
                        print(f"    ⚠ Chi-square warning: expected frequency < 5 for {analysis_name}")
                    chi2, p, dof, _ = chi2_contingency(table)
                    result = {
                        "test":        "Chi-square test of independence",
                        "chi2":        safe_round(chi2),
                        "p_value":     safe_round(p),
                        "dof":         int(dof),
                        "significant": bool(p < 0.05),
                    }
                    method_used = "chi2"

                elif "anova" in method:
                    cat_cols = [c for c in valid_cols if c not in numeric_cols]
                    num_c    = [c for c in valid_cols if c in numeric_cols]
                    if not cat_cols or not num_c:
                        raise ValueError("ANOVA requires one categorical + one numeric column")
                    group_col = cat_cols[0]
                    value_col = num_c[0]
                    groups = [
                        df_clean[df_clean[group_col] == g][value_col].dropna()
                        for g in df_clean[group_col].unique()
                        if len(df_clean[df_clean[group_col] == g]) >= 2
                    ]
                    if len(groups) < 2:
                        raise ValueError("Need at least 2 groups for ANOVA")
                    stat, p = f_oneway(*groups)
                    result = {
                        "test":        "One-way ANOVA",
                        "f_statistic": safe_round(stat),
                        "p_value":     safe_round(p),
                        "significant": bool(p < 0.05),
                        "groups":      int(df_clean[group_col].nunique()),
                    }
                    method_used = "anova"

                else:
                    raise ValueError(f"Unknown hypothesis test method: {method}")

            # ── TREND ────────────────────────────────────────────────────────
            elif analysis_type == "trend":
                dt_col  = next((c for c in valid_cols if c in datetime_cols), None)
                val_col = next((c for c in valid_cols if c in numeric_cols), None)

                if not dt_col:
                    # Try converting any column with "date" in name
                    dt_col = next(
                        (c for c in valid_cols if "date" in c.lower() or "time" in c.lower()), None
                    )
                if not dt_col or not val_col:
                    raise ValueError("Trend analysis requires a datetime column and a numeric column")

                df_trend = df_clean[[dt_col, val_col]].copy()
                df_trend[dt_col] = pd.to_datetime(df_trend[dt_col], errors="coerce")
                df_trend = df_trend.dropna().sort_values(dt_col)
                df_trend["period"] = df_trend[dt_col].dt.to_period("M")
                monthly = (
                    df_trend.groupby("period")[val_col]
                    .mean()
                    .reset_index()
                )
                monthly["period"] = monthly["period"].astype(str)

                if len(monthly) < 3:
                    raise ValueError("Insufficient time periods for trend analysis")

                x = np.arange(len(monthly))
                y = monthly[val_col].values
                slope, intercept = np.polyfit(x, y, 1)

                start_val  = float(monthly[val_col].iloc[0])
                end_val    = float(monthly[val_col].iloc[-1])
                change_pct = round((end_val - start_val) / start_val * 100, 2) if start_val != 0 else 0

                result = {
                    "periods_analyzed":   int(len(monthly)),
                    "start_value":        safe_round(start_val),
                    "end_value":          safe_round(end_val),
                    "overall_change_pct": change_pct,
                    "trend_direction":    "upward" if slope > 0 else "downward",
                    "slope":              safe_round(slope, 6),
                    "monthly_averages":   monthly.to_dict(orient="records"),
                }
                method_used = "linear trend analysis"

            # ── SEGMENTATION ─────────────────────────────────────────────────
            elif analysis_type == "segmentation":
                grp_col  = next(
                    (c for c in valid_cols if c in categorical_cols or c not in numeric_cols), None
                )
                val_cols = [c for c in valid_cols if c in numeric_cols]

                if not grp_col or not val_cols:
                    raise ValueError("Segmentation requires a categorical column and numeric columns")

                if df_clean[grp_col].nunique() > 20:
                    top20 = df_clean[grp_col].value_counts().head(20).index
                    df_seg = df_clean[df_clean[grp_col].isin(top20)]
                    print(f"    ℹ High cardinality '{grp_col}' — limited to top 20 segments")
                else:
                    df_seg = df_clean

                summary = (
                    df_seg.groupby(grp_col)[val_cols]
                    .agg(["mean", "median", "count", "std"])
                    .round(4)
                )

                vc = df_clean[grp_col].value_counts()
                result = {
                    "segments":         int(df_seg[grp_col].nunique()),
                    "segment_summary":  summary.to_dict(),
                    "largest_segment":  str(vc.index[0]),
                    "smallest_segment": str(vc.index[-1]),
                }
                method_used = "group segmentation"

            # ── FINANCIAL ────────────────────────────────────────────────────
            elif analysis_type == "financial":
                metrics  = {}
                rev_col  = next(
                    (c for c in valid_cols if any(k in c.lower() for k in ("revenue", "sales", "income"))), None
                )
                cost_col = next(
                    (c for c in valid_cols if any(k in c.lower() for k in ("cost", "expense", "expenditure"))), None
                )

                if rev_col:
                    s = df_clean[rev_col].dropna()
                    metrics["total_revenue"] = safe_round(s.sum())
                    metrics["avg_revenue"]   = safe_round(s.mean())
                    metrics["revenue_std"]   = safe_round(s.std())
                    metrics["n"]             = int(len(s))
                if cost_col:
                    metrics["total_cost"] = safe_round(df_clean[cost_col].dropna().sum())
                if rev_col and cost_col:
                    tr = metrics["total_revenue"]
                    tc = metrics["total_cost"]
                    metrics["gross_margin"] = safe_round(tr - tc)
                    metrics["margin_pct"]   = round((tr - tc) / tr * 100, 2) if tr != 0 else 0

                if not metrics:
                    raise ValueError("No revenue or cost columns found")
                result = metrics
                method_used = "financial metrics calculation"

            # ── ANOMALY ──────────────────────────────────────────────────────
            elif analysis_type == "anomaly":
                result = {}
                for col in valid_cols:
                    if col not in numeric_cols:
                        continue
                    q1  = df_clean[col].quantile(0.25)
                    q3  = df_clean[col].quantile(0.75)
                    iqr = q3 - q1
                    lb  = q1 - 1.5 * iqr
                    ub  = q3 + 1.5 * iqr
                    mask = (df_clean[col] < lb) | (df_clean[col] > ub)
                    anomalies = df_clean[mask]
                    result[col] = {
                        "anomaly_count":   int(len(anomalies)),
                        "anomaly_pct":     round(len(anomalies) / len(df_clean) * 100, 2),
                        "lower_bound":     safe_round(lb),
                        "upper_bound":     safe_round(ub),
                        "anomaly_indices": anomalies.index.tolist()[:20],
                    }
                if not result:
                    raise ValueError("No numeric columns for anomaly detection")
                method_used = "IQR anomaly detection"

            else:
                raise ValueError(f"Unknown analysis_type: {analysis_type}")

            # ── APPEND SUCCESS ────────────────────────────────────────────────
            raw_results.append({
                "analysis_id":   analysis_id,
                "analysis_name": analysis_name,
                "analysis_type": analysis_type,
                "method_used":   method_used,
                "columns_used":  valid_cols,
                "result_value":  result,
                "result_type":   "dict",
                "plain_english": "",
                "confidence":    "",
                "agent_id":      assigned,
                "status":        "SUCCESS",
            })

        except Exception as e:
            execution_errors.append({
                "analysis_id":   analysis_id,
                "analysis_name": analysis_name,
                "error":         str(e),
            })

    return raw_results, execution_errors


# ================================================================================
# BLOCK 4 — AGENT INTERPRETATION PASS
# ================================================================================

EXEC_SYSTEM_TEMPLATE = (
    "You are {agent_name}. You are interpreting pre-computed analysis results.\n\n"
    "For each result provided:\n"
    "  1. Write ONE clear sentence describing what the number means in plain business English\n"
    "  2. Reference the business objective where relevant\n"
    "  3. Use actual numbers from the result_value field\n\n"
    "Return ONLY a JSON list. Each entry: {{ \"analysis_id\": <int>, \"plain_english\": \"<sentence>\" }}\n"
    "No preamble. No markdown."
)

AGENT_NAMES = {
    "business_analyst":  "Business Analyst",
    "financial_analyst": "Financial Analyst",
    "data_analyst":      "Data Analyst",
    "stats_phd":         "Statistics Researcher (PhD)",
}


def interpretation_pass(client, raw_results, context_document):
    business_objective = (
        context_document.get("extracted_context", {}).get("business_objective", "")
    )

    for agent_id, agent_name in AGENT_NAMES.items():
        agent_results = [
            r for r in raw_results
            if r["agent_id"] == agent_id and r["status"] == "SUCCESS"
        ]
        if not agent_results:
            continue

        system_prompt = EXEC_SYSTEM_TEMPLATE.format(agent_name=agent_name)
        user_content  = (
            "CONTEXT DOCUMENT:\n" + json.dumps(context_document, default=str)
            + "\n\nYour pre-computed analysis results:\n"
            + json.dumps(agent_results, default=str)
            + "\n\nFor each result, write ONE clear sentence explaining what the number means "
            "for the business. Reference the business objective where relevant. "
            "Return ONLY a JSON list. Each entry: {\"analysis_id\": <int>, \"plain_english\": \"<sentence>\"}"
        )

        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=1000,
                system=system_prompt,
                messages=[{"role": "user", "content": user_content}],
            )
            raw = response.content[0].text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            interpretations = json.loads(raw.strip())

            id_to_interp = {e["analysis_id"]: e["plain_english"] for e in interpretations}
            for r in raw_results:
                if r["analysis_id"] in id_to_interp:
                    r["plain_english"] = id_to_interp[r["analysis_id"]]

            print(f"    ✓ {agent_name}: {len(interpretations)} interpretation(s)")

        except Exception as e:
            for r in raw_results:
                if r["agent_id"] == agent_id and not r["plain_english"]:
                    r["plain_english"] = "Interpretation unavailable."
            print(f"    ✗ {agent_name}: interpretation API error — {e}")

    return raw_results


# ================================================================================
# BLOCK 5 — PRINT SUMMARY
# ================================================================================

def print_summary(raw_results, execution_errors, analyses_to_run):
    succeeded = sum(1 for r in raw_results if r["status"] == "SUCCESS")
    print(f"\n{SEP}")
    print("ANALYSIS EXECUTION — COMPLETE")
    print(SEP)
    print(f"  Total Analyses Planned  : {len(analyses_to_run)}")
    print(f"  Successfully Executed   : {succeeded}")
    print(f"  Failed                  : {len(execution_errors)}")
    print(SEP)
    for r in raw_results:
        if r["status"] == "SUCCESS":
            print(f"  ✓ {r['analysis_id']}. {r['analysis_name']}  ({r['agent_id']})")
            if r["plain_english"]:
                print(f"      → {r['plain_english'][:120]}")
    print(SEP)
    if execution_errors:
        print(f"  ⚠ {len(execution_errors)} analyses failed. "
              "Details saved to output/execution_errors.json")
    print("  Raw results saved. Proceeding to insight synthesis...")
    print(SEP)


# ================================================================================
# BLOCK 6 — SAVE OUTPUTS
# ================================================================================

def save_outputs(raw_results, execution_errors):
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)

    rr_path = os.path.join(output_dir, "raw_results.json")
    with open(rr_path, "w") as f:
        json.dump(raw_results, f, indent=2, default=str)
    print(f"  raw_results.json saved → {rr_path}")

    if execution_errors:
        err_path = os.path.join(output_dir, "execution_errors.json")
        with open(err_path, "w") as f:
            json.dump(execution_errors, f, indent=2, default=str)
        print(f"  execution_errors.json saved → {err_path}")
    print()


# ================================================================================
# MAIN
# ================================================================================

def run(df_clean, analysis_framework, cleaned_profile, context_document):
    client = anthropic.Anthropic()

    analyses_to_run, agent_queues = setup(analysis_framework)

    print(f"\n{SEP}")
    print("ANALYSIS EXECUTION")
    print(f"  Analyses to run: {len(analyses_to_run)}")
    if not sklearn_available:
        print("  ℹ sklearn not available — clustering analyses will be skipped")
    print(SEP)

    # Block 3 — Python-side computation
    print("\n  Running statistical tests...")
    raw_results, execution_errors = execute_all(analyses_to_run, df_clean, cleaned_profile)
    print(f"  ✓ {len(raw_results)} tests complete, {len(execution_errors)} failed")

    # Block 4 — Agent interpretation
    print("\n  Running agent interpretation pass...")
    raw_results = interpretation_pass(client, raw_results, context_document)

    print_summary(raw_results, execution_errors, analyses_to_run)
    save_outputs(raw_results, execution_errors)

    return raw_results


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    required = ["cleaned_data.csv", "analysis_framework.json",
                "cleaned_profile.json", "context_document.json"]
    for fname in required:
        p = os.path.join(base, "output", fname)
        if not os.path.exists(p):
            print(f"ERROR: {p} not found. Run previous steps first.")
            sys.exit(1)

    df_clean = pd.read_csv(os.path.join(base, "output", "cleaned_data.csv"))
    with open(os.path.join(base, "output", "analysis_framework.json")) as f:
        analysis_framework = json.load(f)
    with open(os.path.join(base, "output", "cleaned_profile.json")) as f:
        cleaned_profile = json.load(f)
    with open(os.path.join(base, "output", "context_document.json")) as f:
        context_document = json.load(f)

    run(df_clean, analysis_framework, cleaned_profile, context_document)
