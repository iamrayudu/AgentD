"""
STEP 1 — File Ingestion & Validation Gate
AI-Powered Business Data Analysis System
"""

import sys
import os
import json
import pandas as pd


# ================================================================================
# BLOCK 1 — ACCEPT FILE PATH
# ================================================================================

def get_file_path():
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = input("Please enter the path to your data file: ")

    file_path = file_path.strip().strip('"').strip("'")

    if not os.path.exists(file_path):
        print(f"ERROR: File not found at {file_path}.")
        print("Please check the path.")
        sys.exit(1)

    return file_path


# ================================================================================
# BLOCK 2 — DETECT FILE TYPE & LOAD
# ================================================================================

def load_file(file_path):
    _, ext = os.path.splitext(file_path)
    file_ext = ext.lower()

    try:
        if file_ext == ".csv":
            df = pd.read_csv(file_path)
        elif file_ext in [".xlsx", ".xls"]:
            df = pd.read_excel(file_path)
        else:
            print(f"ERROR: Unsupported file type '{file_ext}'.")
            print("Only .csv and .xlsx are accepted.")
            sys.exit(1)
    except Exception as e:
        print("ERROR: Could not read file.")
        print("It may be corrupted or improperly formatted.")
        print(f"Details: {e}")
        sys.exit(1)

    return df, file_ext


# ================================================================================
# BLOCK 3 — BASIC STRUCTURAL VALIDATION
# ================================================================================

def validate_structure(df):
    if df.empty:
        print("ERROR: File loaded but contains no data rows.")
        sys.exit(1)

    if df.shape[1] < 2:
        print(f"WARNING: File has only 1 column. This may not be analyzable data.")
        answer = input("Do you want to continue anyway? (yes/no): ").strip().lower()
        if answer != "yes":
            sys.exit(0)

    if 0 < len(df) < 10:
        print(f"WARNING: File has only {len(df)} rows. Statistical analysis may not be reliable.")
        answer = input("Do you want to continue anyway? (yes/no): ").strip().lower()
        if answer != "yes":
            sys.exit(0)


# ================================================================================
# BLOCK 4 — BUILD THE RAW PROFILE OBJECT
# ================================================================================

def infer_column_type(col_data, df):
    # Handle pandas datetime64 dtype directly (fix: was missed before)
    if pd.api.types.is_datetime64_any_dtype(col_data):
        return "datetime"

    # Try parsing object (string) columns as datetime
    if col_data.dtype == object:
        try:
            parsed = pd.to_datetime(col_data, errors="coerce")
            if parsed.notna().sum() / max(len(col_data), 1) > 0.8:
                return "datetime"
        except Exception:
            pass

    if pd.api.types.is_numeric_dtype(col_data):
        return "numeric"

    # Raised threshold from 0.05 → 0.10 so small datasets classify correctly
    if col_data.nunique() / max(len(df), 1) < 0.10:
        return "categorical"

    return "text"


def build_column_profile(col_name, col_data, df):
    total_rows = len(df)
    null_count = int(col_data.isnull().sum())
    null_pct = round((null_count / total_rows) * 100, 2) if total_rows > 0 else 0.0
    unique_count = int(col_data.nunique())
    unique_pct = round((unique_count / total_rows) * 100, 2) if total_rows > 0 else 0.0
    inferred_type = infer_column_type(col_data, df)

    profile = {
        "column_name":       col_name,
        "inferred_type":     inferred_type,
        "dtype_raw":         str(col_data.dtype),
        "null_count":        null_count,
        "null_percentage":   null_pct,
        "unique_count":      unique_count,
        "unique_percentage": unique_pct,
    }

    if inferred_type == "numeric":
        profile["min"]     = round(float(col_data.min()), 2)   if col_data.notna().any() else None
        profile["max"]     = round(float(col_data.max()), 2)   if col_data.notna().any() else None
        profile["mean"]    = round(float(col_data.mean()), 2)  if col_data.notna().any() else None
        profile["median"]  = round(float(col_data.median()), 2) if col_data.notna().any() else None
        profile["std_dev"] = round(float(col_data.std()), 2)   if col_data.notna().any() else None

    elif inferred_type == "categorical":
        profile["top_5_values"] = col_data.value_counts().head(5).to_dict()

    elif inferred_type == "datetime":
        parsed = pd.to_datetime(col_data, errors="coerce")
        profile["earliest_date"]   = str(parsed.min())
        profile["latest_date"]     = str(parsed.max())
        profile["date_range_days"] = int((parsed.max() - parsed.min()).days)

    return profile


def build_raw_profile(file_path, file_ext, df):
    raw_profile = {}
    total_rows = len(df)

    # --- file_meta ---
    raw_profile["file_meta"] = {
        "file_name":      os.path.basename(file_path),
        "file_path":      file_path,
        "file_type":      file_ext,
        "total_rows":     total_rows,
        "total_columns":  len(df.columns),
        "file_size_kb":   round(os.path.getsize(file_path) / 1024, 2),
    }

    # --- sample_rows ---
    raw_profile["sample_rows"] = df.head(5).to_dict(orient="records")

    # --- column_profiles ---
    raw_profile["column_profiles"] = []
    for col_name in df.columns:
        col_profile = build_column_profile(col_name, df[col_name], df)
        raw_profile["column_profiles"].append(col_profile)

    # --- data_quality_flags ---
    mixed_type_keywords = (
        'id', 'amount', 'price', 'qty', 'count',
        'total', 'revenue', 'cost', 'age', 'year'
    )
    mixed_suspicions = [
        col for col in df.columns
        if df[col].dtype == object
        and any(kw in col.lower() for kw in mixed_type_keywords)
    ]

    col_profiles = raw_profile["column_profiles"]

    raw_profile["data_quality_flags"] = {
        "columns_with_nulls":      [p["column_name"] for p in col_profiles if p["null_percentage"] > 0],
        "columns_over_30pct_null": [p["column_name"] for p in col_profiles if p["null_percentage"] > 30],
        "possible_duplicate_rows": int(df.duplicated().sum()),
        "columns_all_unique":      [p["column_name"] for p in col_profiles if p["unique_percentage"] == 100],
        "columns_single_value":    [p["column_name"] for p in col_profiles if p["unique_count"] == 1],
        "mixed_type_suspicions":   mixed_suspicions,
    }

    return raw_profile


# ================================================================================
# BLOCK 5 — PRINT SUMMARY TO TERMINAL
# ================================================================================

def print_summary(raw_profile):
    meta   = raw_profile["file_meta"]
    cols   = raw_profile["column_profiles"]
    flags  = raw_profile["data_quality_flags"]

    sep = "─" * 57

    print(f"\n{sep}")
    print("FILE LOADED SUCCESSFULLY")
    print(sep)
    print(f"  File     : {meta['file_name']}")
    print(f"  Rows     : {meta['total_rows']}")
    print(f"  Columns  : {meta['total_columns']}")
    print(f"  Size     : {meta['file_size_kb']} KB")
    print(sep)
    print("COLUMNS DETECTED:")
    for col in cols:
        print(f"  • {col['column_name']}  ({col['inferred_type']})  —  {col['null_percentage']}% nulls")
    print(sep)
    print("DATA QUALITY FLAGS:")

    any_flag = False

    if flags["columns_with_nulls"]:
        print(f"  ⚠ Columns with missing values: {', '.join(flags['columns_with_nulls'])}")
        any_flag = True

    if flags["columns_over_30pct_null"]:
        print(f"  ⚠ {len(flags['columns_over_30pct_null'])} column(s) have more than 30% missing values: "
              f"{', '.join(flags['columns_over_30pct_null'])}")
        any_flag = True

    if flags["possible_duplicate_rows"] > 0:
        print(f"  ⚠ {flags['possible_duplicate_rows']} possible duplicate rows detected")
        any_flag = True

    if flags["columns_single_value"]:
        print(f"  ⚠ Column(s) with only one unique value: {', '.join(flags['columns_single_value'])}")
        any_flag = True

    if flags["mixed_type_suspicions"]:
        for col in flags["mixed_type_suspicions"]:
            print(f"  ⚠ Column '{col}' stored as text — may need type fix")
        any_flag = True

    if not any_flag:
        print("  ✓ No major data quality issues detected")

    print(sep)
    print("\nPassing data profile to Domain Inference Agent...")


# ================================================================================
# BLOCK 6 — OUTPUT & HANDOFF
# ================================================================================

def save_raw_profile(raw_profile):
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "raw_profile.json")

    with open(output_path, "w") as f:
        json.dump(raw_profile, f, indent=2, default=str)

    print(f"  raw_profile.json saved → {output_path}\n")


# ================================================================================
# MAIN
# ================================================================================

def run():
    file_path      = get_file_path()
    df, file_ext   = load_file(file_path)
    validate_structure(df)
    raw_profile    = build_raw_profile(file_path, file_ext, df)
    print_summary(raw_profile)
    save_raw_profile(raw_profile)
    return raw_profile


if __name__ == "__main__":
    run()
