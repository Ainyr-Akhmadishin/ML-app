from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS dataset (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT,
    description TEXT,
    source_file TEXT,
    separator   TEXT,
    encoding    TEXT,
    rows        INTEGER,
    cols        INTEGER,
    loaded_at   TEXT
);

CREATE TABLE IF NOT EXISTS feature (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id     INTEGER REFERENCES dataset(id),
    column_number  INTEGER,
    name           TEXT,
    dtype          TEXT,
    encoder        TEXT,
    missing_share  REAL
);

CREATE TABLE IF NOT EXISTS task (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER REFERENCES dataset(id),
    name       TEXT,
    target     TEXT,
    statement  TEXT
);

CREATE TABLE IF NOT EXISTS hypothesis (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id     INTEGER REFERENCES task(id),
    factor      TEXT,
    target      TEXT,
    dep_kind    TEXT,
    criterion   TEXT,
    formulation TEXT,
    corr        REAL,
    p_value     REAL,
    significant INTEGER,
    conclusion  TEXT
);

CREATE TABLE IF NOT EXISTS model (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id     INTEGER REFERENCES task(id),
    model_type  TEXT,
    encoder     TEXT,
    scaler      TEXT,
    train_share REAL,
    val_share   REAL,
    test_share  REAL,
    random_state INTEGER,
    intercept   REAL,
    n_features  INTEGER
);

CREATE TABLE IF NOT EXISTS model_param (
    model_id INTEGER REFERENCES model(id),
    name     TEXT,
    value    TEXT
);

CREATE TABLE IF NOT EXISTS weight (
    model_id  INTEGER REFERENCES model(id),
    feature   TEXT,
    value     REAL,
    importance REAL,
    rank      INTEGER
);

CREATE TABLE IF NOT EXISTS split_info (
    model_id  INTEGER REFERENCES model(id),
    part      TEXT,
    n_objects INTEGER,
    share     REAL
);

CREATE TABLE IF NOT EXISTS metric_value (
    model_id INTEGER REFERENCES model(id),
    part     TEXT,
    metric   TEXT,
    value    REAL,
    ci_low   REAL,
    ci_high  REAL,
    n_boot   INTEGER,
    conf     REAL
);

CREATE TABLE IF NOT EXISTS chart (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id    INTEGER,
    model_id   INTEGER,
    feature    TEXT,
    chart_type TEXT,
    stage      TEXT,
    title      TEXT
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.execute("PRAGMA foreign_keys = ON")
        return con

    def save_dataset(self, df, source_file: str, description: str,
                     separator: str = "auto", encoding: str = "auto") -> int:
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO dataset (name, description, source_file, separator, encoding,"
                " rows, cols, loaded_at) VALUES (?,?,?,?,?,?,?,?)",
                (Path(source_file).stem if source_file else "dataset", description,
                 str(source_file), separator, encoding, int(len(df)), int(df.shape[1]),
                 datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            dataset_id = int(cur.lastrowid)
            rows = []
            for i, col in enumerate(df.columns, 1):
                s = df[col]
                rows.append((dataset_id, i, str(col), str(s.dtype), "", float(s.isna().mean())))
            con.executemany(
                "INSERT INTO feature (dataset_id, column_number, name, dtype, encoder, missing_share)"
                " VALUES (?,?,?,?,?,?)", rows,
            )
            return dataset_id

    def save_task(self, dataset_id: int, name: str, target: str, statement: str) -> int:
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO task (dataset_id, name, target, statement) VALUES (?,?,?,?)",
                (dataset_id, name, target, statement),
            )
            return int(cur.lastrowid)

    def find_dataset(self, source_file: str, rows: int, cols: int) -> int | None:
        with self._connect() as con:
            cur = con.execute(
                "SELECT id FROM dataset WHERE source_file=? AND rows=? AND cols=?"
                " ORDER BY id DESC LIMIT 1",
                (str(source_file), int(rows), int(cols)),
            )
            row = cur.fetchone()
            return int(row[0]) if row else None

    def find_task(self, dataset_id: int, name: str, target: str,
                  statement: str) -> int | None:
        with self._connect() as con:
            cur = con.execute(
                "SELECT id FROM task WHERE dataset_id=? AND name=? AND target=?"
                " AND statement=? ORDER BY id DESC LIMIT 1",
                (dataset_id, name, target, statement),
            )
            row = cur.fetchone()
            return int(row[0]) if row else None

    def save_hypothesis(self, task_id: int, factor: str, target: str, dep_kind: str,
                        criterion: str, formulation: str) -> int:
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO hypothesis (task_id, factor, target, dep_kind, criterion,"
                " formulation) VALUES (?,?,?,?,?,?)",
                (task_id, factor, target, dep_kind, criterion, formulation),
            )
            return int(cur.lastrowid)

    def set_hypothesis_result(self, hypothesis_id: int, corr: float | None, p_value: float | None,
                              significant: int | None, conclusion: str) -> None:
        with self._connect() as con:
            con.execute(
                "UPDATE hypothesis SET corr=?, p_value=?, significant=?, conclusion=?"
                " WHERE id=?",
                (corr, p_value, significant, conclusion, hypothesis_id),
            )

    def update_hypothesis(self, hypothesis_id: int, factor: str, target: str, dep_kind: str,
                          criterion: str, formulation: str) -> None:
        with self._connect() as con:
            con.execute(
                "UPDATE hypothesis SET factor=?, target=?, dep_kind=?, criterion=?,"
                " formulation=?, corr=NULL, p_value=NULL, significant=NULL,"
                " conclusion='' WHERE id=?",
                (factor, target, dep_kind, criterion, formulation, hypothesis_id),
            )

    def delete_hypothesis(self, hypothesis_id: int) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM hypothesis WHERE id=?", (hypothesis_id,))

    def list_hypotheses(self, task_id: int) -> list[dict]:
        with self._connect() as con:
            cur = con.execute(
                "SELECT id, factor, target, dep_kind, criterion, formulation, corr,"
                " p_value, significant, conclusion FROM hypothesis"
                " WHERE task_id=? ORDER BY id", (task_id,),
            )
            columns = [d[0] for d in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]

    def save_factors(self, dataset_id: int, encoders: dict[str, str]) -> None:
        with self._connect() as con:
            con.execute("UPDATE feature SET encoder='' WHERE dataset_id=?", (dataset_id,))
            for name, encoder in encoders.items():
                con.execute("UPDATE feature SET encoder=? WHERE dataset_id=? AND name=?",
                            (encoder, dataset_id, name))

    def load_factors(self, dataset_id: int) -> dict[str, str]:
        with self._connect() as con:
            cur = con.execute(
                "SELECT name, encoder FROM feature WHERE dataset_id=? AND encoder<>''",
                (dataset_id,),
            )
            return {name: encoder for name, encoder in cur.fetchall()}