import pandas as pd

base = "."

df_list = pd.read_csv(f"{base}/listed_sampling.csv")
df_web  = pd.read_csv(f"{base}/company_websites.csv")

df_list["asx_code"] = df_list["asx_code"].astype(str).str.strip().str.upper()
df_web["asx_code"]  = df_web["asx_code"].astype(str).str.strip().str.upper()
df_web["company_website"] = df_web["company_website"].astype(str).str.strip()

merged = df_list.merge(
    df_web[["asx_code", "company_website"]],
    on="asx_code",
    how="left"
)

out_path = f"{base}/listed_sampling_with_websites.csv"
merged.to_csv(out_path, index=False)
print("Wrote:", out_path)
_m = merged["company_website"].fillna("").astype(str).str.strip()
_n_http = (_m.str.startswith("http://", na=False) | _m.str.startswith("https://", na=False)).sum()
print("Rows:", len(merged), "Rows with http(s) website values:", _n_http)