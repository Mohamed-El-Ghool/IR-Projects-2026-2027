import json
import pandas as pd
from pathlib import Path
from collections import Counter

# Paths
DATA_PATH = Path("data/opportunities.json")
REPORT_PATH = Path("data/audit_report.txt")

print("=" * 60)
print("OPPORTUNITYHUB - DATA QUALITY AUDIT")
print("=" * 60)

# Load data
with open(DATA_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

df = pd.DataFrame(data)

report = []

def add(text=""):
    print(text)
    report.append(str(text))


# 1. Dataset Overview
add("\n1. DATASET OVERVIEW")
add("-" * 40)
add(f"Total records: {len(df)}")
add(f"Total columns: {len(df.columns)}")
add(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# 2. Schema
add("\n2. DATASET COLUMNS")
add("-" * 40)

for column in df.columns:
    add(f"{column}: {df[column].dtype}")

# 3. Missing Values
add("\n3. MISSING VALUES")
add("-" * 40)

missing = df.isnull().sum()

for column, count in missing.items():
    percentage = count / len(df) * 100
    add(f"{column}: {count} ({percentage:.2f}%)")

# 4. Empty Strings
add("\n4. EMPTY STRINGS")
add("-" * 40)

for column in df.columns:
    if df[column].dtype == "object":
        count = df[column].fillna("").astype(str).str.strip().eq("").sum()
        if count:
            add(f"{column}: {count}")

# 5. Duplicate Records
add("\n5. DUPLICATES")
add("-" * 40)

add(f"Duplicate IDs: {df['id'].duplicated().sum()}")
add(f"Duplicate URLs: {df['url'].duplicated().sum()}")

# 6. Categories
add("\n6. OPPORTUNITY TYPES")
add("-" * 40)

for name, count in df["type"].value_counts(dropna=False).items():
    add(f"{name}: {count}")

# 7. Sources
add("\n7. SOURCES")
add("-" * 40)

for name, count in df["source"].value_counts(dropna=False).items():
    add(f"{name}: {count}")

# 8. Languages
add("\n8. LANGUAGES")
add("-" * 40)

for name, count in df["language"].value_counts(dropna=False).items():
    add(f"{name}: {count}")

# 9. Description Length
add("\n9. DESCRIPTION LENGTH")
add("-" * 40)

lengths = df["description"].fillna("").astype(str).str.len()

add(f"Minimum: {lengths.min()}")
add(f"Median: {lengths.median():.0f}")
add(f"Maximum: {lengths.max()}")
add(f"Empty descriptions: {(lengths == 0).sum()}")
add(f"Descriptions under 100 characters: {(lengths < 100).sum()}")

# 10. Status
add("\n10. OPEN STATUS")
add("-" * 40)

for name, count in df["is_open"].value_counts(dropna=False).items():
    add(f"{name}: {count}")

# 11. URLs
add("\n11. URL VALIDATION")
add("-" * 40)

invalid_urls = ~df["url"].fillna("").astype(str).str.startswith(
    ("http://", "https://")
)

add(f"Invalid or empty URLs: {invalid_urls.sum()}")

# Save report
REPORT_PATH.write_text(
    "\n".join(report),
    encoding="utf-8"
)

add("\nAudit completed successfully.")
add(f"Report saved to: {REPORT_PATH}")