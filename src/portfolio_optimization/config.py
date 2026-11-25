"""Run configuration and JSON/CLI merging."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from portfolio_optimization.data import validate_tickers


@dataclass
class RunConfig:
    tickers: list[str]
    start_date: str = "2020-01-01"
    end_date: str | None = None
    training_end: str | None = None
    training_fraction: float = 0.70
    budget: float | None = None
    risk_free_rate: float | None = None
    max_weight: float | None = 0.30
    annualization: int = 252
    frontier_points: int = 40
    min_observations: int = 500
    estimation_window: int = 252
    rebalance_interval: int = 21
    price_file: str | None = None
    data_metadata_file: str | None = None
    output_dir: str = "reports/latest"

    def validate(self) -> "RunConfig":
        self.tickers = validate_tickers(self.tickers)
        start = pd.Timestamp(self.start_date)
        if self.end_date is not None and pd.Timestamp(self.end_date) <= start:
            raise ValueError("end_date must be after start_date.")
        if self.training_end is not None:
            training_end = pd.Timestamp(self.training_end)
            if training_end <= start:
                raise ValueError("training_end must be after start_date.")
            if self.end_date is not None and training_end >= pd.Timestamp(self.end_date):
                raise ValueError("training_end must be before end_date.")
        if self.budget is not None and (not np.isfinite(self.budget) or self.budget <= 0.0):
            raise ValueError("budget must be positive when supplied.")
        if self.risk_free_rate is not None:
            if not np.isfinite(self.risk_free_rate) or not -1.0 < self.risk_free_rate < 1.0:
                raise ValueError("risk_free_rate must be an annual decimal such as 0.02, not 2.")
        if self.max_weight is not None:
            if not 0.0 < self.max_weight <= 1.0:
                raise ValueError("max_weight must be in (0, 1].")
            if len(self.tickers) * self.max_weight < 1.0 - 1e-12:
                raise ValueError("max_weight is too small for a fully invested portfolio.")
        if self.annualization <= 0 or self.min_observations < 200:
            raise ValueError("annualization must be positive and min_observations at least 200.")
        if self.estimation_window < 60 or self.rebalance_interval <= 0:
            raise ValueError("estimation_window must be at least 60 and rebalance_interval positive.")
        if not 5 <= self.frontier_points <= 200:
            raise ValueError("frontier_points must be between 5 and 200.")
        if not self.output_dir:
            raise ValueError("output_dir cannot be empty.")
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_json_config(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    values = json.loads(source.read_text())
    if not isinstance(values, dict):
        raise ValueError("The JSON configuration must contain one object.")
    allowed = {field.name for field in fields(RunConfig)}
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"Unknown configuration fields: {', '.join(unknown)}")
    return values


def write_json(data: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
