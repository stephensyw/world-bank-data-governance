# scripts/governance_quality_pipeline.py
# -------------------------------------------------------------------
# World Bank WDI governance-quality pipeline (wide schema)
# - All years kept (no cutoff)
# - Weighted Completeness (recency-weighted)
# - Timeliness (recency-weighted)
# - Consistency via GDP growth volatility (std of pct_change)
# - EarliestYear / LatestYear / ReportingSpan
# - Production-safe logging (no hard fail)
# -------------------------------------------------------------------

import os
import logging
from datetime import datetime
import pandas as pd
import numpy as np

# ------------------------- Settings -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "../dataset/raw/world_bank_wdi_raw.csv")   # <- adjust if needed
OUT_PATH = os.path.join(BASE_DIR, "../reports/governance_summary.csv")

# Final score weights (sum to 1.0)
W_COMPLETENESS = 0.45
W_TIMELINESS   = 0.30
W_CONSISTENCY  = 0.25

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ------------------------- Load -------------------------
if not os.path.exists(CSV_PATH):
    logging.warning(f"Input CSV not found at: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)

# Normalize key columns
cols_map = {c.lower(): c for c in df.columns}
if "country" not in cols_map:
    for alt in ["country name", "country_name", "location"]:
        if alt in cols_map:
            df.rename(columns={cols_map[alt]: "country"}, inplace=True)
            break
if "country" not in df.columns:
    logging.warning("No 'country' column found; setting all to 'Unknown'.")
    df["country"] = "Unknown"

if "date" in cols_map:
    df["year"] = pd.to_datetime(df[cols_map["date"]], errors="coerce").dt.year
elif "year" in cols_map:
    df["year"] = pd.to_numeric(df[cols_map["year"]], errors="coerce")
else:
    logging.warning("No 'date' or 'year' column; setting year to NaN.")
    df["year"] = pd.NA

# ------------------------- Identify numeric indicators -------------------------
id_cols = {"country", "date", "year"}
numeric_cols = [c for c in df.columns if c not in id_cols and pd.api.types.is_numeric_dtype(df[c])]
if not numeric_cols:
    logging.error("No numeric indicator columns detected. Writing empty output.")
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    pd.DataFrame(columns=[
        "Country","WeightedCompleteness","TimelinessScore","ConsistencyScore",
        "LatestYear","EarliestYear","ReportingSpan","GovernanceScore"
    ]).to_csv(OUT_PATH, index=False)
    raise SystemExit(0)

# ------------------------- Row-level features -------------------------
current_year = datetime.now().year
# Recency weight per row: newer years → higher weight (0..1]
df["YearWeight"] = 1 / (1 + (current_year - df["year"]).clip(lower=0))

# Row completeness across numeric indicators (per country-year)
df["RowCompleteness"] = df[numeric_cols].notna().mean(axis=1)

# Any numeric present for that country-year?
df["HasAnyData"] = df[numeric_cols].notna().any(axis=1)

# ------------------------- Weighted Completeness by country -------------------------
wc = (
    df.assign(WC=lambda x: x["RowCompleteness"] * x["YearWeight"])
      .groupby("country")
      .agg(WC_sum=("WC", "sum"), W_sum=("YearWeight", "sum"))
      .reset_index()
)
wc["WeightedCompleteness"] = (wc["WC_sum"] / wc["W_sum"]).fillna(0) * 100
wc = wc[["country", "WeightedCompleteness"]]

# ------------------------- Timeliness (recency-weighted) + bounds -------------------------
timeliness = (
    df[df["HasAnyData"]]
      .groupby("country")["YearWeight"]
      .mean()
      .reset_index()
      .rename(columns={"YearWeight": "TimelinessScore"})
)

latest_year = (
    df[df["HasAnyData"]]
      .groupby("country")["year"].max()
      .reset_index()
      .rename(columns={"year": "LatestYear"})
)

earliest_year = (
    df[df["HasAnyData"]]
      .groupby("country")["year"].min()
      .reset_index()
      .rename(columns={"year": "EarliestYear"})
)

span = latest_year.merge(earliest_year, on="country", how="outer")
span["ReportingSpan"] = span["LatestYear"] - span["EarliestYear"]

# ------------------------- Consistency via GDP growth volatility -------------------------
gdp_col = "GDP_current_US"
if gdp_col in df.columns:
    # Aggregate to unique (country, year) then compute pct_change per country
    tmp = (df[["country", "year", gdp_col]]
           .assign(**{gdp_col: lambda d: pd.to_numeric(d[gdp_col], errors="coerce")})
           .groupby(["country", "year"], as_index=False)
           .mean()
           .sort_values(["country", "year"]))

    # pct_change aligned to original index, without deprecated default fill
    tmp["gdp_growth"] = tmp.groupby("country")[gdp_col] \
                           .transform(lambda s: s.pct_change(fill_method=None))

    cons = (tmp.groupby("country")["gdp_growth"]
               .std()
               .reset_index()
               .rename(columns={"gdp_growth": "GDP_Growth_Std"}))

    # ConsistencyScore = 1 / (1 + std(growth)), fallback to neutral if NaN
    cons["ConsistencyScore"] = 1 / (1 + cons["GDP_Growth_Std"])
else:
    logging.warning(f"Column '{gdp_col}' not found. Consistency will default to neutral 0.5.")
    cons = pd.DataFrame({"country": df["country"].unique(),
                         "GDP_Growth_Std": np.nan,
                         "ConsistencyScore": 0.5})

# ------------------------- Merge all results -------------------------
result = (
    wc.merge(timeliness, on="country", how="left")
      .merge(span,       on="country", how="left")
      .merge(cons,       on="country", how="left")
      .rename(columns={"country": "Country"})
)

# Fill any missing scores safely
result["TimelinessScore"]   = result["TimelinessScore"].fillna(0.0)
result["ConsistencyScore"]  = result["ConsistencyScore"].fillna(0.5)  # neutral if unknown

# ------------------------- Final Governance Score -------------------------
result["GovernanceScore"] = (
    (result["WeightedCompleteness"] / 100) * W_COMPLETENESS +
     result["TimelinessScore"]             * W_TIMELINESS   +
     result["ConsistencyScore"]            * W_CONSISTENCY
) * 100

# ------------------------- Export -------------------------
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
result.sort_values("GovernanceScore", ascending=False).to_csv(OUT_PATH, index=False)

# ------------------------- Console summary -------------------------
logging.info("✅ governance_summary.csv generated")
logging.info(f"Countries scored: {len(result)}")
logging.info(
    "Averages — Completeness: %.2f%% | Timeliness: %.3f | Consistency: %.3f | Governance: %.2f",
    result["WeightedCompleteness"].mean(),
    result["TimelinessScore"].mean(),
    result["ConsistencyScore"].mean(),
    result["GovernanceScore"].mean(),
)
print(result.head(10).to_string(index=False))
