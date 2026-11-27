"""Read coordinate-bearing source records without inventing entities or classes."""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path
import duckdb


def load_point_records(pointers: list[dict]) -> list[dict]:
    records = []
    for filename in dict.fromkeys(str(Path(p["path"]).resolve()) for p in pointers
                                  if p.get("path") and Path(p["path"]).suffix.lower() in {".csv", ".tsv"}):
        path = Path(filename)
        stat = path.stat()
        records.extend(_read_points(filename, stat.st_mtime_ns, stat.st_size))
    return records


@lru_cache(maxsize=2)
def _read_points(filename: str, modified_ns: int, size: int) -> tuple[dict, ...]:
    path = Path(filename)
    quote = lambda field: '"' + str(field).replace('"', '""') + '"'
    with duckdb.connect(":memory:") as connection:
        source = str(path).replace("'", "''")
        delim = "\t" if path.suffix.lower() == ".tsv" else ","
        connection.execute(
            f"CREATE VIEW points AS SELECT * FROM read_csv_auto('{source}', header=true, "
            f"delim='{delim}', all_varchar=true, sample_size=-1, null_padding=true, parallel=false)")
        columns = {row[0].casefold(): row[0] for row in connection.execute("DESCRIBE points").fetchall()}
        name = next((columns[k] for k in ("name", "title", "label") if k in columns), None)
        lat = next((columns[k] for k in ("latitude", "lat") if k in columns), None)
        lon = next((columns[k] for k in ("longitude", "lon", "long", "lng") if k in columns), None)
        if not (name and lat and lon):
            return ()
        rows = connection.execute(f"SELECT {quote(name)}, TRY_CAST({quote(lat)} AS DOUBLE), "
                                  f"TRY_CAST({quote(lon)} AS DOUBLE) FROM points").fetchall()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    records = []
    for name, lat, lon in rows:
        if not name or lat is None or lon is None:
            continue
        if not math.isfinite(lat) or not math.isfinite(lon) or not -90 <= lat <= 90 or not -180 <= lon <= 180:
            raise ValueError(f"Invalid latitude/longitude in source {filename}; no coordinate system is inferred.")
        records.append({"name": str(name), "lat": lat, "lon": lon,
                        "source_file": filename, "source_sha256": digest})
    return tuple(records)
