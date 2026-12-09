import pandas as pd
import pathlib

path = pathlib.Path(__file__).parent.resolve()
dataset_path = path / 'data'
df = pd.read_parquet(dataset_path / "ciciomt2024.parquet")

small = df.sample(frac=1, random_state=42).groupby("LABEL", sort=True).head(300)

out_path = path.parent / "runs" / "smoke.parquet"
out_path.parent.mkdir(parents=True, exist_ok=True)
small.to_parquet(out_path)
print(small["LABEL"].value_counts())