"""Step 1: load STATS19 collision CSVs from data/, clean them, create hotspot cells and risk labels."""
import glob, json
import pandas as pd

files = sorted(glob.glob("data/*collision*.csv"))
if not files:
    raise SystemExit("No files found. Put the DfT collision CSV file(s) in the data/ folder.")

def load(f):
    d = pd.read_csv(f, low_memory=False)
    d.columns = d.columns.str.lower()
    # older DfT files use accident_*, newer ones use collision_*: make them the same
    return d.rename(columns={"accident_index": "collision_index", "accident_severity": "legacy_collision_severity"})

df = pd.concat([load(f) for f in files], ignore_index=True)
print("Loaded rows:", len(df))
sev = next(c for c in ["legacy_collision_severity", "collision_severity"] if c in df.columns)
df["accident_severity"] = df[sev]

# ---- cleaning ----
df = df.drop_duplicates(subset="collision_index")
df = df.dropna(subset=["latitude", "longitude", "date", "time"])
df["datetime"] = pd.to_datetime(df["date"] + " " + df["time"], format="%d/%m/%Y %H:%M", errors="coerce")
df = df.dropna(subset=["datetime"])
cat_cols = ["speed_limit", "road_type", "junction_detail", "first_road_class", "light_conditions",
            "weather_conditions", "road_surface_conditions", "urban_or_rural_area"]
for c in cat_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(-1).astype(int)   # -1 = unknown

# ---- feature engineering ----
df["year"] = df["datetime"].dt.year
df["month"] = df["datetime"].dt.month
df["weekday"] = df["datetime"].dt.dayofweek      # 0 = Monday
df["hour"] = df["datetime"].dt.hour

# ---- hotspot grid: round coordinates to 0.01 degree (about 1 km) ----
df["cell_lat"] = df["latitude"].round(2)
df["cell_lon"] = df["longitude"].round(2)
df["cell"] = df["cell_lat"].astype(str) + "," + df["cell_lon"].astype(str)
counts = df["cell"].value_counts()
df["cell_count"] = df["cell"].map(counts)

# ---- risk label rule (transparent, historical frequency) ----
t1 = counts.quantile(0.50)   # up to median cell  -> Low
t2 = counts.quantile(0.90)   # median..90th pct   -> Medium, above -> High
if t2 <= t1:
    t2 = t1 + 1
df["risk"] = pd.cut(df["cell_count"], bins=[0, t1, t2, float("inf")], labels=["Low", "Medium", "High"]).astype(str)
json.dump({"low_max": float(t1), "medium_max": float(t2), "cells": int(len(counts))}, open("models/thresholds.json", "w"))

keep = ["latitude", "longitude", "cell", "cell_lat", "cell_lon", "cell_count", "risk", "accident_severity",
        "year", "month", "weekday", "hour"] + cat_cols
df[keep].to_csv("data/clean.csv", index=False)
print("Clean rows:", len(df), "| grid cells:", len(counts))
print(df["risk"].value_counts())
