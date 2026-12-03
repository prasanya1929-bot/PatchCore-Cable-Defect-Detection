import pandas as pd
BASE = r"c:\Users\sivan\Downloads\PatchCore_Kiro_Starter (1)\experiments\viewpoint_augmentation\augmented_dataset"
mfB = pd.read_csv(f"{BASE}/manifest_B.csv")
mfC = pd.read_csv(f"{BASE}/manifest_C.csv")

print("=== manifest_B.csv — first 7 rows ===")
print(mfB[["source_image_id","source_split","transform_id","border_pct","saved_to_disk"]].head(7).to_string(index=False))
print(f"\nTotal rows: {len(mfB)}  Max border%: {mfB['border_pct'].max():.2f}  Any>10%: {(mfB['border_pct']>10).any()}")

print("\n=== manifest_C.csv — border% per transform ===")
c_sum = mfC.groupby("transform_id")["border_pct"].agg(["mean","max"]).round(2)
c_sum.columns = ["mean_%","max_%"]
print(c_sum.to_string())
print(f"\nTotal rows: {len(mfC)}  Any border>10%: {(mfC['border_pct']>10).any()}")
print(f"Unique sources in C: {mfC['source_image_id'].nunique()}")
print(f"Unique transforms in C: {mfC['transform_id'].nunique()}")
