"""Shared port parsing for UNSW-NB15 packet fields."""

import re
from numbers import Integral, Real

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


_DECIMAL_PORT = re.compile(r"([+-]?[0-9]+)(?:\.0+)?")
_HEX_PORT = re.compile(r"0[xX][0-9a-fA-F]+")


def parse_port(value) -> int | None:
    """Return a whole port in 0–65535, or None for missing or invalid values."""
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, Integral):
        port = int(value)
    elif isinstance(value, Real):
        if not 0 <= value <= 65535 or value % 1:
            return None
        port = int(value)
    elif isinstance(value, str):
        text = value.strip()
        decimal = _DECIMAL_PORT.fullmatch(text)
        try:
            if decimal:
                port = int(decimal[1], 10)
            elif _HEX_PORT.fullmatch(text):
                port = int(text, 16)
            else:
                return None
        except ValueError:
            return None
    else:
        return None
    return port if 0 <= port <= 65535 else None


def parse_ports(series: pd.Series) -> pd.Series:
    """Parse unique values and return nullable integers with the input index."""
    # Mixed objects can treat True and 1 as the same key. String representations
    # keep booleans distinct while retaining the supported whole-number formats.
    values = series if is_numeric_dtype(series.dtype) else series.astype("string")
    codes, unique = pd.factorize(values)
    parsed = pd.array([parse_port(value) for value in unique], dtype="Int64")
    return pd.Series(parsed.take(codes, allow_fill=True), index=series.index, name=series.name)
