"""Parquet exchange tables with embedded PyStorm metadata and optional CSV copies.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

_META_KEY = b"pystorm"


def write_table_parquet(df: pd.DataFrame, path: Path,
                        meta: Optional[dict] = None) -> Path:
    """Write ``df`` to Parquet with ``meta`` embedded in the footer.

    Columns are written as-is. ``meta`` is JSON-encoded (non-serializable
    values fall back to ``str``) under the ``pystorm`` footer key. Returns the
    written path.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    if meta is not None:
        existing = dict(table.schema.metadata or {})
        existing[_META_KEY] = json.dumps(meta, default=str).encode("utf-8")
        table = table.replace_schema_metadata(existing)
    pq.write_table(table, path)
    return path


def write_table(df: pd.DataFrame, path: Path,
                meta: Optional[dict] = None, csv: bool = False) -> Path:
    """Write the exchange table, plus a CSV export when one is asked for.

    Parquet is always written and is the file the modules exchange: it carries
    units, datum and the rest of ``meta`` inside itself, so a reader never has
    to infer from a filename what the numbers mean.

    The CSV is for people outside the pipeline who are not obliged to have a
    Parquet reader. It is OFF unless asked for, because a second file holding
    the same numbers without any of the metadata is how a series on one datum
    comes to be read as another. Nothing in the suite reads it.

    ``path`` names the Parquet file; the CSV takes the same stem. Returns the
    Parquet path, which is the one that counts.
    """
    path = Path(path)
    out = write_table_parquet(df, path, meta)
    if csv:
        df.to_csv(path.with_suffix(".csv"), index=False)
    return out


def read_table(path: Path) -> pd.DataFrame:
    """Read an exchange table in EITHER accepted format, by suffix.

    Parquet is what the modules write; CSV is accepted so a user-prepared
    equivalent needs no conversion.
    """
    path = Path(path)
    import pandas as pd
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def read_table_meta(path: Path) -> Optional[dict]:
    """The embedded ``pystorm`` metadata of a Parquet table, else None.

    A CSV never carries metadata, and a Parquet file written outside the
    pipeline may not either; both return None rather than raising, because
    the caller decides whether a table without that record is acceptable.
    """
    path = Path(path)
    if path.suffix.lower() != ".parquet":
        return None
    try:
        import pyarrow.parquet as pq
        raw = (pq.read_schema(path).metadata or {}).get(_META_KEY)
        return json.loads(raw.decode("utf-8")) if raw else None
    except (OSError, ValueError, KeyError):
        return None
