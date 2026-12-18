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
    conclusion  TEXT,
    kind        TEXT,
    change_type TEXT,
    change_from TEXT,
    change_to   TEXT,
    metric      TEXT,
    exp_dir     TEXT,
    exp_value   REAL,
    exp_unit    TEXT,
    baseline    REAL,
    result      REAL,
    delta       REAL,
    verdict     TEXT
);

CREATE TABLE IF NOT EXISTS model (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id     INTEGER REFERENCES task(id),
    name        TEXT,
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

CREATE TABLE IF NOT EXISTS split_class (
    model_id  INTEGER REFERENCES model(id),
    part      TEXT,
    class     TEXT,
    n_objects INTEGER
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

CREATE TABLE IF NOT EXISTS model_blob (
    model_id INTEGER PRIMARY KEY REFERENCES model(id),
    payload  BLOB,
    format   TEXT,
    sklearn_version TEXT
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
            self._migrate(con)

    @staticmethod
    def _migrate(con: sqlite3.Connection) -> None:
        """Добавляет колонки ДИ в базы, созданные до их появления."""
        columns = {row[1] for row in
                   con.execute("PRAGMA table_info(metric_value)").fetchall()}
        for name, kind in (("ci_low", "REAL"), ("ci_high", "REAL"),
                           ("n_boot", "INTEGER"), ("conf", "REAL")):
            if name not in columns:
                con.execute(f"ALTER TABLE metric_value ADD COLUMN {name} {kind}")

        columns = {row[1] for row in
                   con.execute("PRAGMA table_info(hypothesis)").fetchall()}
        for name, kind in (("kind", "TEXT"), ("change_type", "TEXT"),
                           ("change_from", "TEXT"), ("change_to", "TEXT"),
                           ("metric", "TEXT"), ("exp_dir", "TEXT"),
                           ("exp_value", "REAL"), ("exp_unit", "TEXT"),
                           ("baseline", "REAL"), ("result", "REAL"),
                           ("delta", "REAL"), ("verdict", "TEXT")):
            if name not in columns:
                con.execute(f"ALTER TABLE hypothesis ADD COLUMN {name} {kind}")
        con.execute("UPDATE hypothesis SET kind='stat' WHERE kind IS NULL")
        # Разбиение по классам: таблица появилась позже (новые базы - из SCHEMA).
        con.execute(
            "CREATE TABLE IF NOT EXISTS split_class ("
            " model_id INTEGER REFERENCES model(id), part TEXT,"
            " class TEXT, n_objects INTEGER)")
        con.execute(
            "CREATE TABLE IF NOT EXISTS model_blob ("
            " model_id INTEGER PRIMARY KEY REFERENCES model(id),"
            " payload BLOB, format TEXT, sklearn_version TEXT)")
        con.commit()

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

    def save_hypothesis(self, task_id: int, obj: str, formulation: str) -> int:
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO hypothesis (task_id, kind, change_type, change_to,"
                " formulation) VALUES (?,?,?,?,?)",
                (task_id, "experiment", "Своя гипотеза", obj, formulation),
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

    def set_hypothesis_verdict(self, hypothesis_id: int, verdict: str) -> None:
        with self._connect() as con:
            con.execute("UPDATE hypothesis SET verdict=? WHERE id=?",
                        (verdict, hypothesis_id))

    def delete_hypothesis(self, hypothesis_id: int) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM hypothesis WHERE id=?", (hypothesis_id,))

    def list_hypotheses(self, task_id: int) -> list[dict]:
        with self._connect() as con:
            cur = con.execute(
                "SELECT id, kind, change_type, change_from, change_to, metric,"
                " exp_dir, exp_value, exp_unit, formulation, baseline, result,"
                " delta, verdict FROM hypothesis"
                " WHERE task_id=? AND kind='experiment' ORDER BY id", (task_id,),
            )
            columns = [d[0] for d in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]

    def save_model(self, task_id: int, model_type: str, encoder: str, scaler: str,
                   train_share: float, val_share: float, test_share: float,
                   random_state: int, intercept: float, n_features: int,
                   name: str) -> int:
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO model (task_id, name, model_type, encoder, scaler, train_share,"
                " val_share, test_share, random_state, intercept, n_features)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (task_id, name, model_type, encoder, scaler, train_share, val_share,
                 test_share, random_state, intercept, n_features),
            )
            return int(cur.lastrowid)

    def save_model_params(self, model_id: int, params: dict) -> None:
        """JSON-параметры классификации (порог, классы, баланс, матрица и т.п.)."""
        import json
        rows = [(model_id, str(k), json.dumps(v, ensure_ascii=False))
                for k, v in params.items()]
        if not rows:
            return
        with self._connect() as con:
            con.executemany(
                "INSERT INTO model_param (model_id, name, value) VALUES (?,?,?)",
                rows,
            )

    def save_weights(self, model_id: int, coefs) -> None:
        rows = [(model_id, str(row["Фактор"]), float(row["Коэффициент"]),
                 float(row["Вклад, %"]), int(row["Ранг"]))
                for _, row in coefs.iterrows()]
        with self._connect() as con:
            con.executemany(
                "INSERT INTO weight (model_id, feature, value, importance, rank)"
                " VALUES (?,?,?,?,?)", rows,
            )

    def save_model_blob(self, model_id: int, artifact: dict) -> None:
        """Сериализует модель + препроцессор в BLOB для повторного применения."""
        import io
        import joblib
        try:
            import sklearn
            version = sklearn.__version__
        except Exception:
            version = ""
        buffer = io.BytesIO()
        joblib.dump(artifact, buffer, compress=3)
        payload = buffer.getvalue()
        with self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO model_blob"
                " (model_id, payload, format, sklearn_version) VALUES (?,?,?,?)",
                (model_id, sqlite3.Binary(payload), "joblib", version),
            )

    def load_model_blob(self, model_id: int) -> dict | None:
        """Возвращает артефакт модели или None, если его нет/не удалось прочитать."""
        import io
        import joblib
        with self._connect() as con:
            row = con.execute(
                "SELECT payload, format FROM model_blob WHERE model_id=?",
                (model_id,),
            ).fetchone()
        if not row or row[0] is None:
            return None
        try:
            return joblib.load(io.BytesIO(bytes(row[0])))
        except Exception:
            return None

    def has_model_blob(self, model_id: int) -> bool:
        with self._connect() as con:
            row = con.execute(
                "SELECT 1 FROM model_blob WHERE model_id=?", (model_id,),
            ).fetchone()
        return row is not None

    def save_metrics(self, model_id: int, metrics: dict, split: tuple,
                     ci: dict | None = None, n_boot: int = 0,
                     conf: float = 0.95) -> None:
        parts = ("train", "val", "test")
        ci = ci or {}
        total = sum(int(n) for n in split) or 1
        with self._connect() as con:
            for part, n_objects in zip(parts, split):
                con.execute(
                    "INSERT INTO split_info (model_id, part, n_objects, share) VALUES (?,?,?,?)",
                    (model_id, part, int(n_objects), float(n_objects) / total),
                )
                values = metrics.get(part)
                if not values:
                    continue
                for metric, value in values.items():
                    low, high = ci.get(metric, (None, None)) if part == "test" \
                        else (None, None)
                    con.execute(
                        "INSERT INTO metric_value (model_id, part, metric, value,"
                        " ci_low, ci_high, n_boot, conf)"
                        " VALUES (?,?,?,?,?,?,?,?)",
                        (model_id, part, metric, float(value),
                         None if low is None else float(low),
                         None if high is None else float(high),
                         int(n_boot) if low is not None else 0, float(conf)),
                    )

    def save_split_classes(self, model_id: int, coverage: dict | None) -> None:
        """Разбиение «класс × выборка» - как было при обучении модели."""
        if not coverage:
            return
        counts = coverage.get("counts") or {}
        parts = coverage.get("parts") or []
        rows = [(model_id, str(part), str(label), int(value))
                for label, per_part in counts.items()
                for part, value in (per_part or {}).items()
                if part in parts]
        if not rows:
            return
        with self._connect() as con:
            con.executemany(
                "INSERT INTO split_class (model_id, part, class, n_objects)"
                " VALUES (?,?,?,?)", rows,
            )

    def load_split_classes(self, model_id: int) -> dict | None:
        """Восстанавливает покрытие классов в формате class_coverage()."""
        with self._connect() as con:
            cur = con.execute(
                "SELECT part, class, n_objects FROM split_class WHERE model_id=?",
                (model_id,),
            )
            rows = cur.fetchall()
        if not rows:
            return None
        order = [name for name in ("train", "val", "test")
                 if any(part == name for part, _cls, _n in rows)]
        labels = sorted({str(label) for _part, label, _n in rows})
        counts = {label: {name: 0 for name in order} for label in labels}
        for part, label, n_objects in rows:
            counts[str(label)][str(part)] = int(n_objects or 0)
        missing = [{"class": label, "part": name}
                   for label in labels for name in order
                   if counts[label][name] == 0]
        return {"parts": order, "labels": labels, "counts": counts,
                "missing": missing}

    def list_models(self, task_id: int) -> list[dict]:
        with self._connect() as con:
            cur = con.execute(
                "SELECT id, name, model_type, encoder, scaler, n_features FROM model"
                " WHERE task_id=? ORDER BY id", (task_id,),
            )
            columns = [d[0] for d in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]

    def list_all_models(self) -> list[dict]:
        """Все сохранённые модели (для формы тестирования)."""
        with self._connect() as con:
            cur = con.execute(
                "SELECT m.id, m.name, m.model_type, m.encoder, m.scaler,"
                " m.n_features, m.task_id,"
                " CASE WHEN b.model_id IS NULL THEN 0 ELSE 1 END AS has_blob,"
                " t.name AS task_name, t.target AS target"
                " FROM model m LEFT JOIN model_blob b ON b.model_id = m.id"
                " LEFT JOIN task t ON t.id = m.task_id"
                " ORDER BY m.id DESC",
            )
            columns = [d[0] for d in cur.description]
            records = [dict(zip(columns, row)) for row in cur.fetchall()]
        for record in records:
            record["task_type"] = self.model_task_type(record.get("model_type"))
        return records

    @staticmethod
    def model_task_type(model_type: str | None) -> str:
        """Тип задачи по алгоритму модели."""
        text = str(model_type or "").lower()
        return ("Классификация"
                if ("классификац" in text or "логистич" in text)
                else "Регрессия")

    def load_model(self, model_id: int) -> dict:
        with self._connect() as con:
            cur = con.execute(
                "SELECT id, name, model_type, encoder, scaler, intercept, n_features"
                " FROM model WHERE id=?", (model_id,),
            )
            columns = [d[0] for d in cur.description]
            row = cur.fetchone()
            if row is None:
                return {}
            record = dict(zip(columns, row))

            cur = con.execute(
                "SELECT feature, value, importance, rank FROM weight WHERE model_id=?"
                " ORDER BY rank", (model_id,),
            )
            record["coefs"] = [{"Фактор": f, "Коэффициент": v, "Вклад, %": i, "Ранг": r}
                               for f, v, i, r in cur.fetchall()]

            cur = con.execute(
                "SELECT name, value FROM model_param WHERE model_id=?", (model_id,),
            )
            params: dict = {}
            import json
            for name, value in cur.fetchall():
                try:
                    params[str(name)] = json.loads(value)
                except (TypeError, ValueError):
                    params[str(name)] = value
            record["params"] = params
            record["classes"] = params.get("classes", [])
            record["class_mode"] = params.get("class_mode", "")
            record["binary"] = params.get("binary", True)
            record["imbalanced"] = params.get("imbalanced", False)
            record["balance"] = params.get("balance", {})
            record["balanced"] = params.get("balanced", False)
            record["threshold"] = params.get("threshold", 0.5)
            record["thresholds"] = params.get("thresholds", [0.5])
            record["threshold_source"] = params.get("threshold_source", "test")
            record["predictions"] = params.get("predictions", [])
            record["val_predictions"] = params.get("val_predictions", [])
            record["confusion"] = params.get("confusion")

            cur = con.execute(
                "SELECT part, metric, value, ci_low, ci_high, n_boot, conf"
                " FROM metric_value WHERE model_id=?",
                (model_id,),
            )
            metrics: dict[str, dict] = {}
            intervals: dict[str, dict] = {}
            boot = {}
            for part, metric, value, ci_low, ci_high, n_boot, conf in cur.fetchall():
                metrics.setdefault(part, {})[metric] = value
                if ci_low is not None and ci_high is not None:
                    intervals.setdefault(part, {})[metric] = (ci_low, ci_high)
                    boot[part] = (int(n_boot or 0), float(conf or 0.95))
            record["metrics"] = metrics
            record["ci"] = intervals.get("test", {})
            record["n_boot"], record["conf"] = boot.get("test", (0, 0.95))

            cur = con.execute(
                "SELECT part, n_objects FROM split_info WHERE model_id=?",
                (model_id,),
            )
            sizes = dict(cur.fetchall())
            record["split"] = (sizes.get("train", 0), sizes.get("val", 0),
                               sizes.get("test", 0))

        # Покрытие классов: сначала из отдельной таблицы, для старых
        # записей - из JSON-параметров.
        record["class_coverage"] = (self.load_split_classes(model_id)
                                    or params.get("class_coverage"))
        return record

    def delete_model(self, model_id: int) -> None:
        with self._connect() as con:
            for table in ("weight", "metric_value", "split_info",
                          "split_class", "model_param", "model_blob"):
                con.execute(f"DELETE FROM {table} WHERE model_id=?", (model_id,))
            con.execute("DELETE FROM model WHERE id=?", (model_id,))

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