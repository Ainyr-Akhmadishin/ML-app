from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class AppState:
    db: object
    df: pd.DataFrame | None = None
    raw_df: pd.DataFrame | None = None
    source_path: str = ""
    separator: str = ""
    encoding: str = ""
    dataset_id: int | None = None
    task_id: int | None = None
    target: str = ""
    description: str = ""
    task_name: str = ""
    task_type: str = "Регрессия"
    factors: list[str] = field(default_factory=list)

    @property
    def has_data(self) -> bool:
        return self.df is not None and not self.df.empty

    def reset(self, df, source_path: str, separator: str, encoding: str) -> None:
        self.df = df
        # Исходный снимок датасета: при смене цели или типа задачи рабочая
        # страница возвращается к нему, а не к данным после подготовки.
        self.raw_df = df.copy()
        self.source_path = source_path
        self.separator = separator
        self.encoding = encoding
        self.dataset_id = None
        self.task_id = None
        self.target = ""
        self.description = ""
        self.task_type = "Регрессия"
        self.factors = []