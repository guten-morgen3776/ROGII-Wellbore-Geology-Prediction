"""
exp059 step0 — artifacts data/train.csv (7.4GB, sub_1 の 196特徴 + well/id/target) を
float32 parquet に一発変換(stdin から chunk 読み)。RAM 17GB なので全読みは避ける。

  unzip -p pub_nb/wellbore-geology-prediction-artifacts.zip data/train.csv \
    | python3 EXP/exp059/convert_features.py

出力: EXP/exp059/sub1_features.parquet (well,id=str / 残り=float32)
"""
import sys, time
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

OUT = "EXP/exp059/sub1_features.parquet"
CHUNK = 300_000
STR_COLS = {"well", "id"}

t0 = time.time()
writer = None
n = 0
reader = pd.read_csv(sys.stdin, chunksize=CHUNK, low_memory=False)
for i, ch in enumerate(reader):
    for c in ch.columns:
        if c in STR_COLS:
            ch[c] = ch[c].astype(str)
        else:
            ch[c] = pd.to_numeric(ch[c], errors="coerce").astype("float32")
    table = pa.Table.from_pandas(ch, preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(OUT, table.schema, compression="zstd")
    writer.write_table(table)
    n += len(ch)
    if i % 5 == 0:
        print(f"[conv] {n:,} rows  {time.time()-t0:.0f}s", flush=True)
if writer is not None:
    writer.close()
print(f"[conv] DONE {n:,} rows -> {OUT}  {time.time()-t0:.0f}s", flush=True)
