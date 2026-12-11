"""
One-time fetch script: pulls a manageable, reproducible sample of the
SII-WANGZJ/Polymarket_data dataset directly off HuggingFace using HTTP
range requests (via fsspec + pyarrow row-group reads), without downloading
the full 107GB dataset. Saves two local parquet files that the notebook
loads from disk:

  - trades_sample.parquet  : a stratified sample of quant.parquet (trade-level data)
  - markets_sample.parquet : a 400k-row sample of markets.parquet that is guaranteed
                              to include every market referenced in trades_sample.parquet,
                              so the two tables join cleanly

Run with: python fetch_sample.py
"""
import fsspec
import pyarrow.parquet as pq
import pyarrow as pa
import pandas as pd
import numpy as np

BASE = "https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data/resolve/main"
OUT_DIR = "."

fs = fsspec.filesystem("http")

# ---------------------------------------------------------------------
# 1. Trades table (stratified sample of quant.parquet)
# ---------------------------------------------------------------------
print("Reading quant.parquet metadata...")
quant_url = f"{BASE}/quant.parquet"
qf = pq.ParquetFile(fs.open(quant_url))

n_rg = qf.metadata.num_row_groups
trade_cols = ["timestamp", "market_id", "condition_id", "price", "usd_amount", "token_amount", "side", "maker", "taker"]

# sample ~25 row groups spread evenly across the whole history (file is
# sorted by block/time), skipping the first and last (tiny/edge) groups
N_SAMPLE_GROUPS = 25
ROWS_PER_GROUP = 15000

idxs = np.linspace(1, n_rg - 2, N_SAMPLE_GROUPS, dtype=int)
idxs = sorted(set(idxs))
print("Sampling row groups:", idxs)

frames = []
for j, i in enumerate(idxs):
    print(f"  quant row group {i} ({j+1}/{len(idxs)})")
    tbl = qf.read_row_group(int(i), columns=trade_cols)
    df = tbl.to_pandas()
    if len(df) > ROWS_PER_GROUP:
        df = df.sample(n=ROWS_PER_GROUP, random_state=320)
    frames.append(df)

trades_df = pd.concat(frames, ignore_index=True)
print("trades_df shape:", trades_df.shape)
trades_df.to_parquet(f"{OUT_DIR}/trades_sample.parquet", index=False)

# ---------------------------------------------------------------------
# 2. Markets table (column-pruned, then sampled with guaranteed coverage
#    of every market_id that shows up in the trades sample)
# ---------------------------------------------------------------------
print("Reading markets.parquet metadata...")
markets_url = f"{BASE}/markets.parquet"
mf = pq.ParquetFile(fs.open(markets_url))

market_cols = [
    "id", "question", "condition_id", "closed", "active", "archived",
    "outcome_prices", "volume", "event_title", "created_at", "end_date",
]

market_tables = []
for i in range(mf.metadata.num_row_groups):
    print(f"  markets row group {i+1}/{mf.metadata.num_row_groups}")
    market_tables.append(mf.read_row_group(i, columns=market_cols))

markets_df = pa.concat_tables(market_tables).to_pandas()
print("markets_df full shape:", markets_df.shape)

# the full table (4M rows with text columns) is too much to comfortably hold
# in memory downstream, so take a random sample of markets to work with --
# but always keep every market that a sampled trade points to, so the two
# tables join cleanly later
MARKETS_SAMPLE_SIZE = 400_000
needed_ids = set(trades_df["market_id"].unique())
covered = markets_df[markets_df["id"].isin(needed_ids)]
rest_pool = markets_df[~markets_df["id"].isin(needed_ids)]
rest_sample = rest_pool.sample(n=MARKETS_SAMPLE_SIZE - len(covered), random_state=320)

markets_df = (
    pd.concat([covered, rest_sample], ignore_index=True)
    .sample(frac=1, random_state=320)
    .reset_index(drop=True)
)
print("markets_df sampled shape:", markets_df.shape)
print("trade -> market coverage:", trades_df["market_id"].isin(markets_df["id"]).mean())
markets_df.to_parquet(f"{OUT_DIR}/markets_sample.parquet", index=False)

print("Done.")
