import pandas as pd

# Load raw data
df = pd.read_excel("data/raw_sales.xlsx")

# Rename columns
df.columns = ["State", "Date", "Total", "Category"]

# Remove fake header row
df = df[df["State"] != "State"]

# Clean Total
df["Total"] = (
    df["Total"]
    .astype(str)
    .str.replace("(", "", regex=False)
    .str.replace(")", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

# Convert types
df["Total"] = pd.to_numeric(df["Total"], errors="coerce")
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Drop invalid rows
df = df.dropna(subset=["State", "Date", "Total"])

# Group duplicate state-date rows
df = (
    df.groupby(["State", "Date", "Category"], as_index=False)["Total"]
    .sum()
)

# Sort
df = df.sort_values(["State", "Date"])

processed_data = []

# State-wise processing
for state in df["State"].unique():
    state_df = df[df["State"] == state].copy()

    # Create full weekly range
    full_dates = pd.date_range(
        start=state_df["Date"].min(),
        end=state_df["Date"].max(),
        freq="W"
    )

    # Set unique date index
    state_df = state_df.set_index("Date")

    # Reindex
    state_df = (
        state_df.reindex(full_dates)
        .rename_axis("Date")
        .reset_index()
    )

    # Restore labels
    state_df["State"] = state
    state_df["Category"] = "Beverages"

    # Fill missing sales
    state_df["Total"] = state_df["Total"].interpolate(method="linear")
    state_df["Total"] = state_df["Total"].ffill().bfill()

    processed_data.append(state_df)

# Combine
final_df = pd.concat(processed_data, ignore_index=True)

# Save
final_df.to_csv("data/processed_sales.csv", index=False)

print("Preprocessing complete.")
print(final_df.head())
print("Shape:", final_df.shape)
print("States:", final_df["State"].nunique())
print("Unique Dates:", final_df["Date"].nunique())