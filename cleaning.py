import pandas as pd

test = pd.read_parquet("data/test.parquet")

test = test[test.userId != "1261737"]

test.to_parquet("data/test_cleaned.parquet")
