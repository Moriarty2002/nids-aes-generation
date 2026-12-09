# Source - https://stackoverflow.com/a/51222442
# Posted by Uwe L. Korn
# Retrieved 2026-11-14, License - CC BY-SA 4.0

import pandas as pd
import pathlib

path = pathlib.Path(__file__).parent.resolve()
dataset_path = path / 'data'



df = pd.read_parquet( dataset_path / 'ciciomt2024.parquet')
df.to_csv(dataset_path / 'ciciomt2024.csv')
