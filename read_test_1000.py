import pandas as pd

df = pd.read_csv("test_sample_1000.csv")

pd.set_option("display.max_rows", None)

print(df)
