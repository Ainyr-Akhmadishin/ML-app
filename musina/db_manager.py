import json
import sqlite3
import pandas as pd


BASE_OBJECT_COLS = 40
SCHEMA_VERSION = "4"


def _clean_val(val, cast_fn=None):
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except Exception:
        pass
    if cast_fn is not None:
        return cast_fn(val)
    return val


class DatabaseManager:
    def __init__(self, db_path: str = "ml_app.db"):
        self.db_path = db_path
        self.init_db()
        self.seed_dictionaries()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_db(self):
        with self._connect() as conn:
            cur = conn.cursor()

            cur.execute("CREATE TABLE IF NOT EXISTS app_meta (key TEXT PRIMARY KEY, val TEXT);")
            ver_row = cur.execute("SELECT val FROM app_meta WHERE key = 'schema_version';").fetchone()
            if not ver_row or ver_row[0] != SCHEMA_VERSION:
                cur.execute("PRAGMA foreign_keys = OFF;")
                old_tables = [
                    r[0] for r in cur.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name != 'app_meta';"
                    ).fetchall()
                ]
                for t in old_tables:
                    cur.execute(f"DROP TABLE IF EXISTS {t};")
                cur.execute("PRAGMA foreign_keys = ON;")
                cur.execute("INSERT OR REPLACE INTO app_meta (key, val) VALUES ('schema_version', ?);", (SCHEMA_VERSION,))

            cur.execute("CREATE TABLE IF NOT EXISTS dict_data_type (data_type_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL);")
            cur.execute("CREATE TABLE IF NOT EXISTS dict_task_type (task_type_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL);")
            cur.execute("CREATE TABLE IF NOT EXISTS dict_stage (stage_id INTEGER PRIMARY KEY AUTOINCREMENT, stage_order INTEGER NOT NULL, name TEXT UNIQUE NOT NULL);")
            cur.execute("CREATE TABLE IF NOT EXISTS dict_stat_test (test_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, applicability TEXT);")
            cur.execute("CREATE TABLE IF NOT EXISTS dict_dep_kind (dep_kind_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL);")
            cur.execute("CREATE TABLE IF NOT EXISTS dict_significance (signif_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, p_threshold TEXT);")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS dict_algorithm (
                    algo_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_type_id INTEGER NOT NULL,
                    name TEXT UNIQUE NOT NULL,
                    library_class TEXT,
                    FOREIGN KEY (task_type_id) REFERENCES dict_task_type(task_type_id)
                );
            """)
            cur.execute("CREATE TABLE IF NOT EXISTS dict_scaler (scaler_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, formula TEXT);")
            cur.execute("CREATE TABLE IF NOT EXISTS dict_encoder (encoder_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, description TEXT);")
            cur.execute("CREATE TABLE IF NOT EXISTS dict_imputer (imputer_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, description TEXT);")
            cur.execute("CREATE TABLE IF NOT EXISTS dict_metric (metric_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, formula TEXT, opt_direction TEXT);")
            cur.execute("CREATE TABLE IF NOT EXISTS dict_plot_type (plot_type_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, description TEXT);")

            cur.execute("""
                CREATE TABLE IF NOT EXISTS dataset (
                    dataset_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    description_topic TEXT,
                    source_file TEXT,
                    delimiter TEXT,
                    raw_row_count INTEGER,
                    feature_count INTEGER
                );
            """)

            col_defs = ", ".join(f"factor_{i} TEXT" for i in range(1, BASE_OBJECT_COLS + 1))
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS sample_object (
                    obj_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL,
                    row_index INTEGER NOT NULL,
                    {col_defs},
                    FOREIGN KEY (dataset_id) REFERENCES dataset(dataset_id)
                );
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS dataset_feature (
                    feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL,
                    data_type_id INTEGER NOT NULL,
                    col_index INTEGER,
                    col_name TEXT NOT NULL,
                    missing_pct REAL DEFAULT 0.0,
                    unique_count INTEGER DEFAULT 0,
                    UNIQUE(dataset_id, col_name),
                    FOREIGN KEY (dataset_id) REFERENCES dataset(dataset_id),
                    FOREIGN KEY (data_type_id) REFERENCES dict_data_type(data_type_id)
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS eda_stats (
                    eda_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    feature_id INTEGER NOT NULL,
                    filter_desc TEXT,
                    non_null_count INTEGER,
                    min_or_mode TEXT,
                    max_val TEXT,
                    mean_val REAL,
                    median_std TEXT,
                    outlier_pct REAL,
                    FOREIGN KEY (feature_id) REFERENCES dataset_feature(feature_id)
                );
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS ml_task (
                    task_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL,
                    target_feature_id INTEGER NOT NULL,
                    task_type_id INTEGER NOT NULL,
                    task_name TEXT NOT NULL,
                    assignee TEXT,
                    problem_statement TEXT,
                    FOREIGN KEY (dataset_id) REFERENCES dataset(dataset_id),
                    FOREIGN KEY (target_feature_id) REFERENCES dataset_feature(feature_id),
                    FOREIGN KEY (task_type_id) REFERENCES dict_task_type(task_type_id)
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS task_stage (
                    task_stage_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL,
                    stage_id INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    summary_note TEXT,
                    UNIQUE(task_id, stage_id),
                    FOREIGN KEY (task_id) REFERENCES ml_task(task_id),
                    FOREIGN KEY (stage_id) REFERENCES dict_stage(stage_id)
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS factor_hypothesis (
                    task_id INTEGER NOT NULL,
                    feature_id INTEGER NOT NULL,
                    test_id INTEGER,
                    dep_kind_id INTEGER,
                    signif_id INTEGER,
                    hypothesis_text TEXT,
                    stat_value REAL,
                    p_value REAL,
                    n_obs INTEGER,
                    conclusion TEXT,
                    included_in_model INTEGER DEFAULT 0,
                    PRIMARY KEY (task_id, feature_id),
                    FOREIGN KEY (task_id) REFERENCES ml_task(task_id),
                    FOREIGN KEY (feature_id) REFERENCES dataset_feature(feature_id),
                    FOREIGN KEY (test_id) REFERENCES dict_stat_test(test_id),
                    FOREIGN KEY (dep_kind_id) REFERENCES dict_dep_kind(dep_kind_id),
                    FOREIGN KEY (signif_id) REFERENCES dict_significance(signif_id)
                );
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS model_run (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL,
                    algo_id INTEGER NOT NULL,
                    scaler_id INTEGER NOT NULL,
                    encoder_id INTEGER NOT NULL,
                    imputer_id INTEGER NOT NULL,
                    intercept_val REAL,
                    model_path TEXT,
                    train_time_sec REAL,
                    is_active INTEGER DEFAULT 1,
                    FOREIGN KEY (task_id) REFERENCES ml_task(task_id),
                    FOREIGN KEY (algo_id) REFERENCES dict_algorithm(algo_id),
                    FOREIGN KEY (scaler_id) REFERENCES dict_scaler(scaler_id),
                    FOREIGN KEY (encoder_id) REFERENCES dict_encoder(encoder_id),
                    FOREIGN KEY (imputer_id) REFERENCES dict_imputer(imputer_id)
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS model_params (
                    run_id INTEGER PRIMARY KEY,
                    filter_rule TEXT,
                    split_pct_desc TEXT,
                    split_sizes_desc TEXT,
                    cv_folds INTEGER,
                    random_state INTEGER,
                    use_log_target INTEGER DEFAULT 0,
                    hyperparams_json TEXT,
                    FOREIGN KEY (run_id) REFERENCES model_run(run_id)
                );
            """)

            for tbl in ("train_sample", "val_sample", "test_sample"):
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {tbl} (
                        run_id INTEGER NOT NULL,
                        obj_id INTEGER NOT NULL,
                        PRIMARY KEY (run_id, obj_id),
                        FOREIGN KEY (run_id) REFERENCES model_run(run_id),
                        FOREIGN KEY (obj_id) REFERENCES sample_object(obj_id)
                    );
                """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS model_coef (
                    run_id INTEGER NOT NULL,
                    feature_id INTEGER NOT NULL,
                    eval_kind TEXT,
                    weight_val REAL,
                    perm_importance REAL,
                    impact_direction TEXT,
                    rank_order INTEGER,
                    PRIMARY KEY (run_id, feature_id),
                    FOREIGN KEY (run_id) REFERENCES model_run(run_id),
                    FOREIGN KEY (feature_id) REFERENCES dataset_feature(feature_id)
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS model_interpretation_summary (
                    run_id INTEGER PRIMARY KEY,
                    key_drivers TEXT,
                    limitations TEXT,
                    final_summary TEXT,
                    FOREIGN KEY (run_id) REFERENCES model_run(run_id)
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS metric_value (
                    run_id INTEGER NOT NULL,
                    metric_id INTEGER NOT NULL,
                    split_part TEXT NOT NULL,
                    value REAL,
                    ci_low REAL,
                    ci_high REAL,
                    confidence_level REAL,
                    boot_repeats INTEGER,
                    PRIMARY KEY (run_id, metric_id, split_part),
                    FOREIGN KEY (run_id) REFERENCES model_run(run_id),
                    FOREIGN KEY (metric_id) REFERENCES dict_metric(metric_id)
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS prediction (
                    run_id INTEGER NOT NULL,
                    obj_id INTEGER NOT NULL,
                    split_part TEXT NOT NULL,
                    y_actual REAL,
                    y_pred REAL,
                    residual REAL,
                    PRIMARY KEY (run_id, obj_id),
                    FOREIGN KEY (run_id) REFERENCES model_run(run_id),
                    FOREIGN KEY (obj_id) REFERENCES sample_object(obj_id)
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS plot_artifact (
                    plot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER,
                    run_id INTEGER,
                    plot_type_id INTEGER NOT NULL,
                    stage_id INTEGER NOT NULL,
                    title TEXT,
                    file_path TEXT,
                    FOREIGN KEY (task_id) REFERENCES ml_task(task_id),
                    FOREIGN KEY (run_id) REFERENCES model_run(run_id),
                    FOREIGN KEY (plot_type_id) REFERENCES dict_plot_type(plot_type_id),
                    FOREIGN KEY (stage_id) REFERENCES dict_stage(stage_id)
                );
            """)

    def seed_dictionaries(self):
        with self._connect() as conn:
            cur = conn.cursor()

            for name in ["Числовой", "Категориальный", "Бинарный", "Идентификатор"]:
                cur.execute("INSERT OR IGNORE INTO dict_data_type (name) VALUES (?);", (name,))
            for name in ["Регрессия", "Классификация", "Кластеризация"]:
                cur.execute("INSERT OR IGNORE INTO dict_task_type (name) VALUES (?);", (name,))
            for order, name in [(1, "ИАД"), (2, "Факторы и гипотезы"), (3, "Модель"), (4, "Оценка"), (5, "Интерпретация")]:
                cur.execute("INSERT OR IGNORE INTO dict_stage (stage_order, name) VALUES (?, ?);", (order, name))
            for name, app in [
                ("Корреляция Спирмена", "Числовой фактор против числовой цели"),
                ("U-критерий Манна-Уитни", "Бинарный фактор (0/1) против числовой цели"),
                ("Критерий Краскела-Уоллиса", "Категориальный фактор против числовой цели"),
                ("Технический идентификатор", "Служебный код или уникальный текст"),
            ]:
                cur.execute("INSERT OR IGNORE INTO dict_stat_test (name, applicability) VALUES (?, ?);", (name, app))
            for name in [
                "Прямая линейная", "Обратная линейная", "Прямая нелинейная", "Обратная нелинейная",
                "Категориальная (ступенчатая)", "Категориальная (групповая)", "Слабая / отсутствует",
            ]:
                cur.execute("INSERT OR IGNORE INTO dict_dep_kind (name) VALUES (?);", (name,))
            for name, thr in [("Высокая", "p < 0.001"), ("Средняя", "p < 0.05"), ("Низкая", "p >= 0.05")]:
                cur.execute("INSERT OR IGNORE INTO dict_significance (name, p_threshold) VALUES (?, ?);", (name, thr))

            reg_type_id = cur.execute("SELECT task_type_id FROM dict_task_type WHERE name = 'Регрессия';").fetchone()[0]
            for name, lib in [
                ("LinearRegression", "sklearn.linear_model.LinearRegression"),
                ("Ridge", "sklearn.linear_model.Ridge"),
                ("DecisionTreeRegressor", "sklearn.tree.DecisionTreeRegressor"),
                ("RandomForestRegressor", "sklearn.ensemble.RandomForestRegressor"),
                ("GradientBoostingRegressor", "sklearn.ensemble.GradientBoostingRegressor"),
            ]:
                cur.execute("INSERT OR IGNORE INTO dict_algorithm (task_type_id, name, library_class) VALUES (?, ?, ?);", (reg_type_id, name, lib))

            for name, formula in [
                ("StandardScaler (Стандартизация)", "(x - mean) / std"),
                ("MinMaxScaler (Нормализация)", "(x - min) / (max - min)"),
                ("RobustScaler (Робастное масшт.)", "(x - median) / IQR"),
                ("Без масштабирования", "x"),
            ]:
                cur.execute("INSERT OR IGNORE INTO dict_scaler (name, formula) VALUES (?, ?);", (name, formula))
            for name, desc in [("OneHotEncoder", "Бинарное кодирование топ-20 категорий"), ("OrdinalEncoder", "Целочисленное кодирование категорий")]:
                cur.execute("INSERT OR IGNORE INTO dict_encoder (name, description) VALUES (?, ?);", (name, desc))
            for name, desc in [("median", "Медиана для числовых, мода для категориальных"), ("mean", "Среднее для числовых, мода для категориальных")]:
                cur.execute("INSERT OR IGNORE INTO dict_imputer (name, description) VALUES (?, ?);", (name, desc))
            for name, formula, opt in [
                ("R2", "1 - sum((y - y_hat)^2) / sum((y - mean(y))^2)", "Максимизация"),
                ("RMSE", "sqrt(mean((y - y_hat)^2))", "Минимизация"),
                ("MAE", "mean(|y - y_hat|)", "Минимизация"),
                ("MedAE", "median(|y - y_hat|)", "Минимизация"),
                ("MAPE", "mean(|y - y_hat| / y) * 100%, y > 0", "Минимизация"),
            ]:
                cur.execute("INSERT OR IGNORE INTO dict_metric (name, formula, opt_direction) VALUES (?, ?, ?);", (name, formula, opt))
            for name, desc in [
                ("Гистограмма и KDE", "Распределение числового признака"),
                ("Boxplot", "Выбросы и квартили"),
                ("Countplot", "Частоты категорий"),
                ("Heatmap", "Матрица корреляций числовых признаков"),
                ("Scatterplot", "Зависимость числового фактора от цели"),
                ("Swarmplot", "Зависимость категориального/бинарного фактора от цели"),
                ("Диагностика модели", "Факт vs Прогноз, остатки и CV"),
                ("Важность признаков", "Топ-факторы и кривые влияния"),
            ]:
                cur.execute("INSERT OR IGNORE INTO dict_plot_type (name, description) VALUES (?, ?);", (name, desc))

    def _ensure_object_columns(self, conn, n_cols: int):
        existing = {r[1] for r in conn.execute("PRAGMA table_info(sample_object);").fetchall()}
        for i in range(1, n_cols + 1):
            cname = f"factor_{i}"
            if cname not in existing:
                conn.execute(f"ALTER TABLE sample_object ADD COLUMN {cname} TEXT;")

    def has_dataset(self) -> bool:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM sample_object;").fetchone()[0] > 0

    def save_new_dataset(
        self, name: str, description_topic: str, source_file: str, delimiter: str,
        df: pd.DataFrame, feature_specs: list, default_targets: tuple
    ) -> pd.DataFrame:
        n_cols = len(feature_specs)
        with self._connect() as conn:
            self._ensure_object_columns(conn, n_cols)
            cur = conn.cursor()

            for tbl in [
                "plot_artifact", "prediction", "metric_value", "model_interpretation_summary",
                "model_coef", "train_sample", "val_sample", "test_sample",
                "model_params", "model_run", "factor_hypothesis", "task_stage",
                "ml_task", "eda_stats", "dataset_feature", "sample_object", "dataset"
            ]:
                cur.execute(f"DELETE FROM {tbl};")

            cur.execute("""
                INSERT INTO dataset (name, description_topic, source_file, delimiter, raw_row_count, feature_count)
                VALUES (?, ?, ?, ?, ?, ?);
            """, (name, description_topic, source_file, delimiter, int(len(df)), int(n_cols)))
            dataset_id = cur.lastrowid

            dt_map = dict(cur.execute("SELECT name, data_type_id FROM dict_data_type;").fetchall())
            feat_map = {}
            col_names = []
            for idx, spec in enumerate(feature_specs, start=1):
                col_names.append(spec["col_name"])
                cur.execute("""
                    INSERT INTO dataset_feature (dataset_id, data_type_id, col_index, col_name, missing_pct, unique_count)
                    VALUES (?, ?, ?, ?, ?, ?);
                """, (dataset_id, dt_map[spec["data_type"]], idx, spec["col_name"], float(spec["missing_pct"]), int(spec["unique_count"])))
                feat_map[spec["col_name"]] = cur.lastrowid

            obj_cols = [f"factor_{i}" for i in range(1, n_cols + 1)]
            insert_sql = f"INSERT INTO sample_object (dataset_id, row_index, {', '.join(obj_cols)}) VALUES (?, ?, {', '.join(['?'] * n_cols)});"
            rows_to_insert = []
            for r_idx, row in df.iterrows():
                vals = [dataset_id, int(r_idx)]
                for c in col_names:
                    vals.append(_clean_val(row[c], str))
                rows_to_insert.append(tuple(vals))
            cur.executemany(insert_sql, rows_to_insert)

            id_rows = cur.execute("SELECT row_index, obj_id FROM sample_object WHERE dataset_id = ?;", (dataset_id,)).fetchall()
            idx_to_obj = dict(id_rows)

            reg_type_id = cur.execute("SELECT task_type_id FROM dict_task_type WHERE name = 'Регрессия';").fetchone()[0]
            t1_col, t2_col = default_targets
            for tid, col_t, assignee in [(1, t1_col, "Ахмадишин А.А."), (2, t2_col, "Мусина А.Р.")]:
                cur.execute("""
                    INSERT INTO ml_task (task_id, dataset_id, target_feature_id, task_type_id, task_name, assignee, problem_statement)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                """, (tid, dataset_id, feat_map[col_t], reg_type_id, f"Задача {tid}: Прогнозирование {col_t}", assignee, f"Прогнозирование признака {col_t}"))

            stage_ids = [r[0] for r in cur.execute("SELECT stage_id FROM dict_stage ORDER BY stage_order;").fetchall()]
            for tid in (1, 2):
                for sid in stage_ids:
                    cur.execute("INSERT INTO task_stage (task_id, stage_id, status, summary_note) VALUES (?, ?, 'Не выполнен', '');", (tid, sid))

        out_df = df.copy()
        out_df["_db_obj_id"] = [idx_to_obj[int(i)] for i in out_df.index]
        return out_df

    def load_dataset_df(self):
        feats = self.get_features_metadata()
        if not feats:
            return None
        col_select = [f"factor_{f['col_index']}" for f in feats]
        with self._connect() as conn:
            df = pd.read_sql_query(f"SELECT obj_id, row_index, {', '.join(col_select)} FROM sample_object ORDER BY row_index;", conn)
        if df.empty:
            return None
        rename_map = {"obj_id": "_db_obj_id"}
        for f in feats:
            rename_map[f"factor_{f['col_index']}"] = f["col_name"]
        df = df.rename(columns=rename_map).set_index("row_index")
        df.index.name = None
        for f in feats:
            if f["data_type"] in ("Числовой", "Бинарный"):
                s = df[f["col_name"]]
                cleaned = s.where(s.notna(), "").astype(str).str.strip().str.replace(",", ".", regex=False)
                df[f["col_name"]] = pd.to_numeric(cleaned, errors="coerce")
        return df
    def get_dataset_info(self) -> dict:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM dataset LIMIT 1;").fetchone()
            return dict(row) if row else {}

    def update_dataset_description(self, name: str, description_topic: str):
        with self._connect() as conn:
            conn.execute("UPDATE dataset SET name = ?, description_topic = ?;", (name, description_topic))

    def get_features_metadata(self) -> list:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT f.feature_id, f.col_index, f.col_name, dt.name AS data_type, f.missing_pct, f.unique_count
                FROM dataset_feature f
                JOIN dict_data_type dt ON f.data_type_id = dt.data_type_id
                ORDER BY f.col_index;
            """).fetchall()
            return [dict(r) for r in rows]

    def get_metrics_dictionary(self) -> list:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute("SELECT * FROM dict_metric ORDER BY metric_id;").fetchall()]

    def update_task_config(self, task_id: int, target_col: str, assignee: str):
        with self._connect() as conn:
            row = conn.execute("SELECT feature_id FROM dataset_feature WHERE col_name = ?;", (target_col,)).fetchone()
            if not row:
                return
            fid = row[0]
            old = conn.execute("SELECT target_feature_id FROM ml_task WHERE task_id = ?;", (task_id,)).fetchone()
            conn.execute("""
                UPDATE ml_task SET target_feature_id = ?, task_name = ?, assignee = ?, problem_statement = ?
                WHERE task_id = ?;
            """, (fid, f"Задача {task_id}: Прогнозирование {target_col}", assignee, f"Прогнозирование признака {target_col}", task_id))
            if old and old[0] != fid:
                conn.execute("DELETE FROM factor_hypothesis WHERE task_id = ?;", (task_id,))
                conn.execute("UPDATE task_stage SET status = 'Не выполнен', summary_note = '' WHERE task_id = ?;", (task_id,))

    def get_reference_list(self, table_name: str, order_col: str = None) -> list:
        allowed = {"dict_scaler": "scaler_id", "dict_encoder": "encoder_id", "dict_imputer": "imputer_id", "dict_algorithm": "algo_id"}
        if table_name not in allowed:
            return []
        ord_c = order_col or allowed[table_name]
        with self._connect() as conn:
            return [r[0] for r in conn.execute(f"SELECT name FROM {table_name} ORDER BY {ord_c};").fetchall()]

    def get_task_info(self, task_id: int) -> dict:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("""
                SELECT t.*, f.col_name AS target_col, tt.name AS task_type_name
                FROM ml_task t
                JOIN dataset_feature f ON t.target_feature_id = f.feature_id
                JOIN dict_task_type tt ON t.task_type_id = tt.task_type_id
                WHERE t.task_id = ?;
            """, (task_id,)).fetchone()
            return dict(row) if row else {}

    def get_task_stages(self, task_id: int) -> list:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT ds.stage_order, ds.name AS stage_name, ts.status, ts.summary_note
                FROM task_stage ts
                JOIN dict_stage ds ON ts.stage_id = ds.stage_id
                WHERE ts.task_id = ?
                ORDER BY ds.stage_order;
            """, (task_id,)).fetchall()
            return [dict(r) for r in rows]

    def update_task_stage(self, task_id: int, stage_order: int, status: str, summary_note: str):
        with self._connect() as conn:
            stage_id = conn.execute("SELECT stage_id FROM dict_stage WHERE stage_order = ?;", (stage_order,)).fetchone()[0]
            conn.execute(
                "UPDATE task_stage SET status = ?, summary_note = ? WHERE task_id = ? AND stage_id = ?;",
                (status, summary_note, task_id, stage_id),
            )

    def save_eda_stats(self, stats_list: list, filter_desc: str, task_id: int = None):
        with self._connect() as conn:
            feat_map = dict(conn.execute("SELECT col_name, feature_id FROM dataset_feature;").fetchall())
            conn.execute("DELETE FROM eda_stats WHERE filter_desc = ?;", (filter_desc,))
            for s in stats_list:
                fid = feat_map.get(s["col_name"])
                if fid is None:
                    continue
                med_std = f"{s['median_val']:.2f} / {s['std_val']:.2f}" if s.get("median_val") is not None else "-"
                conn.execute("""
                    INSERT INTO eda_stats (feature_id, filter_desc, non_null_count, min_or_mode, max_val, mean_val, median_std, outlier_pct)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """, (
                    fid, filter_desc, int(s["non_null_count"]), str(s["min_or_mode"]), str(s["max_val"]),
                    _clean_val(s.get("mean_val"), float), med_std, _clean_val(s.get("outlier_pct"), float)
                ))
        if task_id is not None:
            self.update_task_stage(task_id, 1, "Выполнен", f"ИАД ({len(stats_list)} признаков)")

    def load_eda_stats(self, filter_desc: str = None) -> list:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            sql = """
                SELECT f.col_name, dt.name AS data_type, f.missing_pct, f.unique_count, e.*
                FROM eda_stats e
                JOIN dataset_feature f ON e.feature_id = f.feature_id
                JOIN dict_data_type dt ON f.data_type_id = dt.data_type_id
            """
            params = (filter_desc,) if filter_desc else ()
            if filter_desc:
                sql += " WHERE e.filter_desc = ?"
            sql += " ORDER BY f.col_index;"
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def save_hypotheses(self, task_id: int, hyp_list: list):
        with self._connect() as conn:
            feat_map = dict(conn.execute("SELECT col_name, feature_id FROM dataset_feature;").fetchall())
            test_map = dict(conn.execute("SELECT name, test_id FROM dict_stat_test;").fetchall())
            dep_map = dict(conn.execute("SELECT name, dep_kind_id FROM dict_dep_kind;").fetchall())
            sig_map = dict(conn.execute("SELECT name, signif_id FROM dict_significance;").fetchall())

            conn.execute("DELETE FROM factor_hypothesis WHERE task_id = ?;", (task_id,))
            inc_cnt = 0
            for h in hyp_list:
                fid = feat_map.get(h["col_name"])
                if fid is None:
                    continue
                inc = 1 if h.get("included_in_model") else 0
                inc_cnt += inc
                conn.execute("""
                    INSERT INTO factor_hypothesis (
                        task_id, feature_id, test_id, dep_kind_id, signif_id,
                        hypothesis_text, stat_value, p_value, n_obs, conclusion, included_in_model
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """, (
                    task_id, fid, test_map.get(h["test_name"]), dep_map.get(h["dep_kind"]), sig_map.get(h["significance"]),
                    h["hypothesis_text"], _clean_val(h.get("stat_value"), float),
                    _clean_val(h.get("p_value"), float), int(h.get("n_obs", 0)), h["conclusion"], inc
                ))
        self.update_task_stage(task_id, 2, "Выполнен", f"Гипотез: {len(hyp_list)}, выбрано: {inc_cnt}")

    def save_manual_hypothesis(self, task_id: int, col_name: str, hyp_text: str, conclusion_text: str):
        with self._connect() as conn:
            row = conn.execute("SELECT feature_id FROM dataset_feature WHERE col_name = ?;", (col_name,)).fetchone()
            if not row:
                return
            fid = row[0]
            exists = conn.execute("SELECT 1 FROM factor_hypothesis WHERE task_id = ? AND feature_id = ?;", (task_id, fid)).fetchone()
            if exists:
                conn.execute(
                    "UPDATE factor_hypothesis SET hypothesis_text = ?, conclusion = ? WHERE task_id = ? AND feature_id = ?;",
                    (hyp_text, conclusion_text, task_id, fid),
                )
            else:
                conn.execute("""
                    INSERT INTO factor_hypothesis (task_id, feature_id, hypothesis_text, conclusion, included_in_model)
                    VALUES (?, ?, ?, ?, 1);
                """, (task_id, fid, hyp_text, conclusion_text))

    def load_hypotheses(self, task_id: int) -> list:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT f.col_name, dt.name AS data_type,
                       st.name AS test_name, dk.name AS dep_kind, sg.name AS significance,
                       fh.hypothesis_text, fh.stat_value, fh.p_value,
                       fh.n_obs, fh.conclusion, fh.included_in_model
                FROM factor_hypothesis fh
                JOIN dataset_feature f ON fh.feature_id = f.feature_id
                JOIN dict_data_type dt ON f.data_type_id = dt.data_type_id
                LEFT JOIN dict_stat_test st ON fh.test_id = st.test_id
                LEFT JOIN dict_dep_kind dk ON fh.dep_kind_id = dk.dep_kind_id
                LEFT JOIN dict_significance sg ON fh.signif_id = sg.signif_id
                WHERE fh.task_id = ?
                ORDER BY fh.included_in_model DESC, f.col_index ASC;
            """, (task_id,)).fetchall()
            return [dict(r) for r in rows]

    def set_factor_included(self, task_id: int, col_name: str, included: bool):
        with self._connect() as conn:
            row = conn.execute("SELECT feature_id FROM dataset_feature WHERE col_name = ?;", (col_name,)).fetchone()
            if row:
                conn.execute(
                    "UPDATE factor_hypothesis SET included_in_model = ? WHERE task_id = ? AND feature_id = ?;",
                    (1 if included else 0, task_id, row[0]),
                )

    def get_included_features(self, task_id: int) -> list:
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT f.col_name
                FROM factor_hypothesis fh
                JOIN dataset_feature f ON fh.feature_id = f.feature_id
                WHERE fh.task_id = ? AND fh.included_in_model = 1
                ORDER BY f.col_index;
            """, (task_id,)).fetchall()
            return [r[0] for r in rows]

    def save_model_run(self, task_id: int, result_dict: dict, set_active: bool = True) -> int:
        with self._connect() as conn:
            cur = conn.cursor()
            algo_id = cur.execute("SELECT algo_id FROM dict_algorithm WHERE name = ?;", (result_dict["algo_name"],)).fetchone()[0]
            scaler_id = cur.execute("SELECT scaler_id FROM dict_scaler WHERE name = ?;", (result_dict["scaler_name"],)).fetchone()[0]
            encoder_id = cur.execute("SELECT encoder_id FROM dict_encoder WHERE name = ?;", (result_dict["encoder_name"],)).fetchone()[0]
            imputer_id = cur.execute("SELECT imputer_id FROM dict_imputer WHERE name = ?;", (result_dict["imputer_name"],)).fetchone()[0]

            if set_active:
                cur.execute("UPDATE model_run SET is_active = 0 WHERE task_id = ?;", (task_id,))

            cur.execute("""
                INSERT INTO model_run (
                    task_id, algo_id, scaler_id, encoder_id, imputer_id,
                    intercept_val, model_path, train_time_sec, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                task_id, algo_id, scaler_id, encoder_id, imputer_id,
                _clean_val(result_dict.get("intercept_val"), float),
                result_dict["model_path"], float(result_dict["train_time_sec"]),
                1 if set_active else 0,
            ))
            run_id = cur.lastrowid

            cur.execute("""
                INSERT INTO model_params (
                    run_id, filter_rule, split_pct_desc, split_sizes_desc,
                    cv_folds, random_state, use_log_target, hyperparams_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                run_id, result_dict.get("filter_rule", ""),
                result_dict["split_pct_desc"], result_dict["split_sizes_desc"],
                int(result_dict["cv_folds"]), int(result_dict["random_state"]),
                1 if result_dict["use_log_target"] else 0,
                json.dumps(result_dict["hyperparams"], ensure_ascii=False),
            ))

            cur.executemany("INSERT INTO train_sample (run_id, obj_id) VALUES (?, ?);", [(run_id, int(o)) for o in result_dict["oid_train"]])
            cur.executemany("INSERT INTO val_sample (run_id, obj_id) VALUES (?, ?);", [(run_id, int(o)) for o in result_dict["oid_val"]])
            cur.executemany("INSERT INTO test_sample (run_id, obj_id) VALUES (?, ?);", [(run_id, int(o)) for o in result_dict["oid_test"]])

            metric_map = dict(cur.execute("SELECT name, metric_id FROM dict_metric;").fetchall())
            for m in result_dict["metrics_rows"]:
                mid = metric_map.get(m["metric_name"])
                if mid is None:
                    continue
                cur.execute("""
                    INSERT INTO metric_value (run_id, metric_id, split_part, value, ci_low, ci_high, confidence_level, boot_repeats)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """, (
                    run_id, mid, m["split_part"],
                    _clean_val(m.get("value"), float), _clean_val(m.get("ci_low"), float),
                    _clean_val(m.get("ci_high"), float), _clean_val(m.get("confidence_level"), float),
                    int(m["boot_repeats"]) if m.get("boot_repeats") else None,
                ))

            pred_rows = [
                (run_id, int(p["obj_id"]), p["split_part"], float(p["y_actual"]), float(p["y_pred"]), float(p["residual"]))
                for p in result_dict["predictions"]
            ]
            cur.executemany("INSERT INTO prediction (run_id, obj_id, split_part, y_actual, y_pred, residual) VALUES (?, ?, ?, ?, ?, ?);", pred_rows)

        test_r2 = next((m["value"] for m in result_dict["metrics_rows"] if m["metric_name"] == "R2" and m["split_part"] == "Test"), None)
        self.update_task_stage(task_id, 3, "Выполнен", f"Обучена модель {result_dict['algo_name']}")
        self.update_task_stage(task_id, 4, "Выполнен", f"Test R2 = {test_r2:.4f}" if test_r2 is not None else "Оценка выполнена")
        return run_id

    def load_model_runs(self, task_id: int) -> list:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT mr.run_id, da.name AS algo_name, ds.name AS scaler_name,
                       de.name AS encoder_name, di.name AS imputer_name,
                       mr.intercept_val, mp.split_pct_desc, mp.split_sizes_desc,
                       mp.use_log_target, mp.cv_folds, mp.hyperparams_json,
                       mr.train_time_sec, mr.model_path, mr.is_active,
                       (SELECT mv.value FROM metric_value mv JOIN dict_metric dm ON mv.metric_id = dm.metric_id
                        WHERE mv.run_id = mr.run_id AND dm.name = 'R2' AND mv.split_part = 'Test' LIMIT 1) AS test_r2,
                       (SELECT mv.value FROM metric_value mv JOIN dict_metric dm ON mv.metric_id = dm.metric_id
                        WHERE mv.run_id = mr.run_id AND dm.name = 'RMSE' AND mv.split_part = 'Test' LIMIT 1) AS test_rmse,
                       (SELECT mv.value FROM metric_value mv JOIN dict_metric dm ON mv.metric_id = dm.metric_id
                        WHERE mv.run_id = mr.run_id AND dm.name = 'MAE' AND mv.split_part = 'Test' LIMIT 1) AS test_mae
                FROM model_run mr
                JOIN model_params mp ON mr.run_id = mp.run_id
                JOIN dict_algorithm da ON mr.algo_id = da.algo_id
                JOIN dict_scaler ds ON mr.scaler_id = ds.scaler_id
                JOIN dict_encoder de ON mr.encoder_id = de.encoder_id
                JOIN dict_imputer di ON mr.imputer_id = di.imputer_id
                WHERE mr.task_id = ?
                ORDER BY mr.run_id DESC;
            """, (task_id,)).fetchall()
            return [dict(r) for r in rows]

    def get_active_model_run(self, task_id: int):
        runs = self.load_model_runs(task_id)
        for r in runs:
            if r["is_active"] == 1:
                return r
        return runs[0] if runs else None

    def set_active_model_run(self, task_id: int, run_id: int):
        with self._connect() as conn:
            conn.execute("UPDATE model_run SET is_active = 0 WHERE task_id = ?;", (task_id,))
            conn.execute("UPDATE model_run SET is_active = 1 WHERE task_id = ? AND run_id = ?;", (task_id, run_id))

    def load_metric_values(self, run_id: int) -> list:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT dm.name AS metric_name, mv.split_part, mv.value,
                       mv.ci_low, mv.ci_high, mv.confidence_level, mv.boot_repeats
                FROM metric_value mv
                JOIN dict_metric dm ON mv.metric_id = dm.metric_id
                WHERE mv.run_id = ?
                ORDER BY CASE mv.split_part WHEN 'Train' THEN 1 WHEN 'Val' THEN 2 WHEN 'CV' THEN 3 ELSE 4 END, dm.metric_id;
            """, (run_id,)).fetchall()
            return [dict(r) for r in rows]

    def load_predictions(self, run_id: int, split_part: str = None) -> list:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            sql = """
                SELECT p.run_id, p.obj_id, so.row_index, p.split_part, p.y_actual, p.y_pred, p.residual
                FROM prediction p
                JOIN sample_object so ON p.obj_id = so.obj_id
                WHERE p.run_id = ?
            """
            params = [run_id]
            if split_part:
                sql += " AND p.split_part = ?"
                params.append(split_part)
            sql += " ORDER BY so.row_index"
            return [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()]

    def save_interpretation(self, task_id: int, run_id: int, feat_interp_list: list, summary_dict: dict):
        with self._connect() as conn:
            feat_map = dict(conn.execute("SELECT col_name, feature_id FROM dataset_feature;").fetchall())
            conn.execute("DELETE FROM model_coef WHERE run_id = ?;", (run_id,))
            for item in feat_interp_list:
                fid = feat_map.get(item["col_name"])
                if fid is None:
                    continue
                conn.execute("""
                    INSERT INTO model_coef (run_id, feature_id, eval_kind, weight_val, perm_importance, impact_direction, rank_order)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                """, (
                    run_id, fid, item.get("eval_kind", "Вес"),
                    _clean_val(item.get("weight_val"), float), _clean_val(item.get("perm_importance"), float),
                    item["impact_direction"], int(item["rank_order"]),
                ))

            conn.execute("""
                INSERT INTO model_interpretation_summary (run_id, key_drivers, limitations, final_summary)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    key_drivers = excluded.key_drivers,
                    limitations = excluded.limitations,
                    final_summary = excluded.final_summary;
            """, (run_id, summary_dict.get("key_drivers", ""), summary_dict.get("limitations", ""), summary_dict.get("final_summary", "")))
        self.update_task_stage(task_id, 5, "Выполнен", f"Интерпретация #{run_id} сохранена")

    def load_interpretation(self, run_id: int):
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            feats = conn.execute("""
                SELECT f.col_name, mc.eval_kind, mc.weight_val, mc.perm_importance, mc.impact_direction, mc.rank_order
                FROM model_coef mc
                JOIN dataset_feature f ON mc.feature_id = f.feature_id
                WHERE mc.run_id = ?
                ORDER BY mc.rank_order ASC;
            """, (run_id,)).fetchall()
            summary = conn.execute("SELECT * FROM model_interpretation_summary WHERE run_id = ?;", (run_id,)).fetchone()
            return [dict(r) for r in feats], (dict(summary) if summary else None)

    def save_plot_artifact(self, task_id: int, run_id, plot_type_name: str, stage_order: int, title: str, file_path: str):
        if not file_path:      # графики не сохраняются на диск — артефакт не пишем
            return
        with self._connect() as conn:
            pt_row = conn.execute("SELECT plot_type_id FROM dict_plot_type WHERE name = ?;", (plot_type_name,)).fetchone()
            st_row = conn.execute("SELECT stage_id FROM dict_stage WHERE stage_order = ?;", (stage_order,)).fetchone()
            if pt_row and st_row:
                conn.execute("""
                    INSERT INTO plot_artifact (task_id, run_id, plot_type_id, stage_id, title, file_path)
                    VALUES (?, ?, ?, ?, ?, ?);
                """, (task_id, run_id, pt_row[0], st_row[0], title, file_path))

    def get_all_table_counts(self) -> list:
        with self._connect() as conn:
            tables = [
                r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name != 'app_meta' ORDER BY name;"
                ).fetchall()
            ]
            return [(t, conn.execute(f"SELECT COUNT(*) FROM {t};").fetchone()[0]) for t in tables]

    def query_table_preview(self, table_name: str, limit: int = 100):
        with self._connect() as conn:
            valid = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}
            if table_name not in valid:
                return [], []
            cur = conn.execute(f"SELECT * FROM {table_name} LIMIT ?;", (int(limit),))
            cols = [d[0] for d in cur.description]
            rows = [tuple("" if v is None else str(v)[:80] for v in r) for r in cur.fetchall()]
            return cols, rows