"""Opt-in, request-local JSON search configuration."""
from dataclasses import dataclass
from pathlib import Path
import os

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / 'UrbanDataNode/json_lazy_sidecar_v1'

def enabled():
    return os.getenv('JSON_LAZY_SEARCH_ENABLED', 'false').lower() in {'1', 'true', 'yes'}

def sidecar_root():
    return Path(os.getenv('JSON_LAZY_SIDECAR_DIR', str(DEFAULT_ROOT)))

@dataclass(frozen=True)
class Budget:
    limit: int = 20
    max_blocks: int = 128
    max_features: int = 10000
    max_bytes: int = 64 * 1024 * 1024
    timeout_ms: int = 15000

    def __post_init__(self):
        for value in vars(self).values():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError('Budgets must be positive integers')

