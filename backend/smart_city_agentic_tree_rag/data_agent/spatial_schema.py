"""Helpers for recognizing geographic coordinate columns in tabular sources."""
from __future__ import annotations

import re
from collections.abc import Iterable


def coordinate_columns(columns: Iterable[object]) -> list[str]:
    """Return the source's latitude/longitude columns when both are present."""
    normalized = {
        re.sub(r"[^a-z0-9]", "", str(column).casefold()): str(column)
        for column in columns
    }
    latitude = next((normalized[name] for name in ("lat", "latitude") if name in normalized), None)
    longitude = next((normalized[name] for name in ("lon", "long", "lng", "longitude")
                      if name in normalized), None)
    return [latitude, longitude] if latitude and longitude else []
