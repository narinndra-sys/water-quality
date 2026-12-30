import glob
import pandas as pd

for file in glob.glob("test.csv"):
    df = pd.read_csv(file)
    print("\n", file, df.shape)
    print(df.head())
    print(df.isna().sum())