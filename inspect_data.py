import pyarrow.parquet as pq
from pathlib import Path


files = sorted(Path("data").rglob("*.parquet"))

for file in files:

    parquet = pq.ParquetFile(file)

    print(f"\nFile: {file.name}")
    print(f"Rows: {parquet.metadata.num_rows:,}")
    print(f"Columns: {parquet.metadata.num_columns}")
    print(f"Row groups: {parquet.metadata.num_row_groups}")
    print(f"File size: {file.stat().st_size / 1e9:.2f} GB")

    print("\nSchema:")
    print(parquet.schema_arrow)

    print("\nSample document:")

    batch = next(
        parquet.iter_batches(batch_size=1),
        None
    )

    if batch is not None:
        print(str(batch.to_pylist()[0])[:1000])