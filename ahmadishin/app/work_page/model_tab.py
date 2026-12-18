"""Вкладка «Модель»: обучение, перебор кандидатов, сохранение модели."""
from __future__ import annotations

import numpy as np

from PyQt5.QtGui import QBrush, QColor
from PyQt5.QtWidgets import QMessageBox, QTableWidgetItem

from ..core import plots
from ..core.ml import (
    compare_candidates, train_model, CLASS_SUMMARY_METRICS, build_thresholds,
    recompute_at_threshold
)

from .helpers import _set_headers, _balance_columns
from .constants import METRICS, CLS_ALGOS


class ModelTabMixin:
    @staticmethod
    def _tree_params(depth, split, leaf, leaves) -> dict:
        return {
            "max_depth": int(depth.value()),
            "min_samples_split": int(split.value()),
            "min_samples_leaf": int(leaf.value()),
            "max_leaf_nodes": int(leaves.value()),
        }

    def train_model(self) -> None:
        state = self.state
        if not state.has_data or not state.target:
            QMessageBox.warning(self, "Модель", "Сначала загрузите данные и задайте цель.")
            return

        factors = self._current_factors()
        if factors is None:
            return
        # Галочка «Дисбаланс классов» на ИАД принудительно включает взвешивание.
        if self.chk_eda_balanced.isChecked() and not self.chk_balanced.isChecked():
            self.chk_balanced.blockSignals(True)
            self.chk_balanced.setChecked(True)
            self.chk_balanced.blockSignals(False)

        try:
            result = train_model(
                state.df, state.target, factors,
                algo=self.cmb_algo.currentText(),
                scaler_name=self.cmb_scaler.currentText(),
                encoder=self.cmb_f_encoder.currentText(),
                train_share=self.spn_train.value(),
                val_share=self.spn_val.value(),
                seed=self.spn_seed.value(),
                tree_params=self._tree_params(
                    self.spn_tree_depth, self.spn_tree_split,
                    self.spn_tree_leaf, self.spn_tree_leaves),
                task=getattr(state, "task_type", "Регрессия"),
                balanced=self.chk_balanced.isChecked(),
                split_mode=self.split_mode(),
                positive_class=self.positive_class(),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Модель", str(exc))
            return

        self._model_result = result
        # Запоминаем доли нарезки и seed той модели, что реально обучена:
        # запомненная в память модель должна сохраняться со своими долями,
        # даже если пользователь потом покрутит спинбоксы.
        result["train_share"] = float(self.spn_train.value())
        result["val_share"] = (float(self.spn_val.value())
                               if getattr(state, "task_type", "") == "Классификация"
                               else 0.0)
        result["seed"] = int(self.spn_seed.value())
        # Имя модели по умолчанию - задача + алгоритм: при сохранении сразу
        # видно, какую задачу решает модель. Своё имя не перезаписываем.
        if not self.ed_model_name.text().strip():
            self.ed_model_name.setText(self._default_model_name(result))
        # Пропорции графика зависят от размера контейнера.
        self._coef_result = result
        if getattr(state, "task_type", "") == "Классификация":
            self._eval_locked = False
            self.lbl_result_threshold.setText("")
            self._select_current_model()
            self._rebuild_metric_choices(binary=bool(result.get("binary", True)))
            self._prepare_thresholds_from(result)
            self._eval_threshold_value = self._eval_threshold()
            self._sync_eval_stage()
            self.show_eval_model()
            self._sync_eval_stack()
        else:
            self._fill_regression_metrics(result)
            self._sync_eval_stage()
            self._sync_eval_stack()
            self._show_eval_formula()
        self._show_model(result)

    @staticmethod
    def _default_model_name(result: dict) -> str:
        """Имя по умолчанию: решаемая задача + алгоритм и препроцессинг."""
        task = result.get("task") or "Регрессия"
        return (f"{task}: {result['algo']} · {result['encoder']} · "
                f"{result['scaler']}")

    def _prepare_thresholds_from(self, result: dict) -> None:
        """Список порогов из вероятностей валидации; без неё - из теста."""
        rows = result.get("val_predictions") or []
        if not rows:
            rows = result.get("predictions") or []
        threshold = result.get("threshold")
        threshold = 0.5 if threshold is None else float(threshold)
        proba = [row.get("proba") for row in rows if row.get("proba") is not None]
        binary = bool(result.get("binary", True))
        if proba:
            values = build_thresholds(np.asarray(proba, dtype=float), binary=binary)
        else:
            values = list(result.get("thresholds") or [])
        values = sorted({*(float(v) for v in values), round(threshold, 4)})
        if not values:
            values = [0.5]
        self._fill_thresholds(values, threshold)

    def _select_current_model(self) -> None:
        """Помечает в списке только что обученную модель как источник «Оценки»."""
        combo = self.cmb_eval_model
        combo.blockSignals(True)
        if combo.findData(None) < 0:
            combo.insertItem(0, "Текущая модель (не сохранена)", None)
        combo.setCurrentIndex(0)
        combo.blockSignals(False)

    def open_cv_mode(self) -> None:
        """Открывает подбор: нижняя панель заменяется рабочим столом кросс-валидации."""
        if not self._cv_results:
            self.cmb_cv_algo.setCurrentText(self.cmb_algo.currentText())
            self.cmb_cv_scaler.setCurrentText(self.cmb_scaler.currentText())
            self.cmb_cv_encoder.setCurrentText(self.cmb_f_encoder.currentText())
            tree = self._tree_params(
                self.spn_tree_depth, self.spn_tree_split,
                self.spn_tree_leaf, self.spn_tree_leaves)
            self.spn_cv_tree_depth.setValue(tree["max_depth"])
            self.spn_cv_tree_split.setValue(tree["min_samples_split"])
            self.spn_cv_tree_leaf.setValue(tree["min_samples_leaf"])
            self.spn_cv_tree_leaves.setValue(tree["max_leaf_nodes"])
            self.spn_cv_train.setValue(self.spn_train.value())
            self.spn_cv_val.setValue(self.spn_val.value())
            self.spn_cv_seed.setValue(self.spn_seed.value())
        self.ed_cv_name.clear()
        self.modelStack.setCurrentWidget(self.page_cv)
        self._sync_cv_controls()

    def close_cv_mode(self) -> None:
        self.modelStack.setCurrentWidget(self.page_train)

    def _candidate_config(self) -> dict:
        return {
            "name": self.ed_cv_name.text().strip(),
            "algo": self.cmb_cv_algo.currentText(),
            "scaler": self.cmb_cv_scaler.currentText(),
            "encoder": self.cmb_cv_encoder.currentText(),
            "train_share": self.spn_cv_train.value(),
            "val_share": self.spn_cv_val.value(),
            "seed": self.spn_cv_seed.value(),
            "tree": self._tree_params(
                self.spn_cv_tree_depth, self.spn_cv_tree_split,
                self.spn_cv_tree_leaf, self.spn_cv_tree_leaves),
        }

    def add_candidate(self) -> None:
        state = self.state
        if not state.has_data or not state.target:
            QMessageBox.warning(self, "Модель", "Сначала загрузите данные и задайте цель.")
            return

        factors = self._current_factors()
        if factors is None:
            return

        config = self._candidate_config()
        if not config["name"]:
            config["name"] = self._short_label(
                config, getattr(state, "task_type", "Регрессия"))
        # Галочка «Дисбаланс классов» на ИАД принудительно включает взвешивание.
        if self.chk_eda_balanced.isChecked() and not self.chk_balanced.isChecked():
            self.chk_balanced.blockSignals(True)
            self.chk_balanced.setChecked(True)
            self.chk_balanced.blockSignals(False)

        try:
            result = compare_candidates(
                state.df, state.target, factors, [config],
                folds=self.spn_cv_folds.value(),
                strategy=self.cmb_cv_strategy.currentText(),
                task=getattr(state, "task_type", "Регрессия"),
                balanced=self.chk_balanced.isChecked(),
                split_mode=self.split_mode(),
                positive_class=self.positive_class(),
            )[0]
        except Exception as exc:
            QMessageBox.warning(self, "Модель", str(exc))
            return

        result["name"] = config["name"]
        self._cv_results.append(result)
        self._fill_candidates_table()
        self._fill_candidates_chart()
        self.ed_cv_name.clear()

    @staticmethod
    def _short_label(item: dict, task: str | None = None) -> str:
        """Короткая подпись кандидата: задача, алгоритм, масштаб, кодирование."""
        scaler = {"StandardScaler": "Std", "MinMaxScaler": "MinMax",
                  "RobustScaler": "Robust", "Без масштабирования": "без масшт."}.get(
                      item["scaler"], item["scaler"])
        parts = [item["algo"]]
        if item["algo"] == "Дерево решений":
            tree = item.get("tree") or {}
            depth = int(tree.get("max_depth", 0) or 0)
            leaves = int(tree.get("max_leaf_nodes", 0) or 0)
            if depth:
                parts.append(f"глубина {depth}")
            if leaves:
                parts.append(f"листьев {leaves}")
        parts.extend((scaler, item["encoder"]))
        label = " · ".join(parts)
        return f"{task}: {label}" if task else label

    def remove_candidate(self) -> None:
        row = self.tbl_candidates.currentRow()
        if not 0 <= row < len(self._cv_results):
            return
        self._cv_results.pop(row)
        self._fill_candidates_table()
        self._fill_candidates_chart()

    def clear_candidates(self) -> None:
        self._cv_results = []
        self._fill_candidates_table()
        self._fill_candidates_chart()

    def _fill_candidates_table(self) -> None:
        table = self.tbl_candidates
        results = self._cv_results
        names = self._metric_names()
        _set_headers(table, ["Название", "Алгоритм", "Масштаб", "Кодирование",
                             "train/val · схема", *names])
        table.blockSignals(True)
        table.setRowCount(len(results))
        main = "F1" if "F1" in names else ("Accuracy" if "Accuracy" in names
                                           else "MAE")
        if main in ("MAE", "MSE"):
            best = (min(range(len(results)),
                        key=lambda i: results[i]["metrics"][main][0])
                    if results else -1)
        else:
            best = (max(range(len(results)),
                        key=lambda i: results[i]["metrics"][main][0])
                    if results else -1)
        for r, item in enumerate(results):
            cells = [
                item.get("name", ""),
                item["algo"],
                item["scaler"],
                item["encoder"],
                (f"{item['train_share']:.2f}/{item['val_share']:.2f} · "
                 + ("hold-out" if item.get("strategy") == "hold-out"
                    else f"{item['folds']}-fold")
                 + (" · взвеш." if item.get("balanced") else "")),
                *(f"{item['metrics'][m][0]:.4f}" for m in names),
            ]
            for c, text in enumerate(cells):
                cell = QTableWidgetItem(text)
                if r == best:
                    cell.setBackground(QBrush(QColor("#dcfce7")))
                    font = cell.font()
                    font.setBold(True)
                    cell.setFont(font)
                table.setItem(r, c, cell)
        table.blockSignals(False)
        table.setWordWrap(False)
        for r in range(table.rowCount()):
            table.setRowHeight(r, 30)
        if results:
            table.selectRow(best)
        self._cv_width = table.viewport().width()
        _balance_columns(table)
        row_h = 30
        head = table.horizontalHeader().height() + 2 * table.frameWidth() + 10
        max_rows = max(2, (250 - head) // row_h)
        height = head + min(len(results), max_rows) * row_h
        table.setFixedHeight(height)
        table.verticalScrollBar().setValue(0)
        rest = max(240, self.cvSplitter.height() - height - 52)
        self.cvSplitter.setSizes([height + 52, rest])
        self.lbl_cv_count.setText(f"Кандидатов: {len(results)}")
        self._sync_cv_controls()

    def _sync_cv_controls(self) -> None:
        row = self.tbl_candidates.currentRow()
        has_rows = bool(self._cv_results)
        valid = 0 <= row < len(self._cv_results)
        self.btn_cv_use.setEnabled(valid)
        self.btn_cv_remove.setEnabled(valid)
        self.btn_cv_clear.setEnabled(has_rows)

    def _fill_candidates_chart(self) -> None:
        results = self._cv_results
        if not results:
            self.cv_gallery.clear()
            return
        names = [item.get("name") or item["algo"] for item in results]
        available = set(results[0]["metrics"].keys())
        classification = "Accuracy" in available and "F1" in available
        multi = classification and any(
            bool(item.get("multi_class")) for item in results)
        metric_list = (CLASS_SUMMARY_METRICS
                       if classification else METRICS)
        # В многоклассе «F1» и «Precision/Recall» - macro-усреднения.
        titles = ({m: (f"{m} (macro)" if multi else m)
                   for m in metric_list} if classification else None)
        values = {metric: [item["metrics"][metric][0] for item in results]
                  for metric in metric_list}
        intervals = {metric: [(item["metrics"][metric][0] - item["metrics"][metric][1],
                               item["metrics"][metric][0] + item["metrics"][metric][1])
                              for item in results]
                     for metric in metric_list}
        self.cv_gallery.show_single(
            plots.metrics_bar(names, values, intervals,
                              "Кандидаты (train+val)",
                              figsize=self.cv_gallery.fit_inches(),
                              metrics=metric_list, titles=titles),
            "Сравнение кандидатов на train+val")

    def _on_candidate_selected(self) -> None:
        self._sync_cv_controls()

    def apply_candidate(self) -> None:
        """Переносит настройки выбранного кандидата в обучение и закрывает подбор."""
        row = self.tbl_candidates.currentRow()
        if not 0 <= row < len(self._cv_results):
            return
        item = self._cv_results[row]
        # Кандидат мог быть добавлен до скрытия деревьев: если алгоритма нет
        # в списке выбора, оставляем текущий, а не сбрасываем комбо в -1.
        if self.cmb_algo.findText(item["algo"]) >= 0:
            self.cmb_algo.setCurrentText(item["algo"])
        self.cmb_scaler.setCurrentText(item["scaler"])
        self.cmb_f_encoder.setCurrentText(item["encoder"])
        tree = item.get("tree") or {}
        self.spn_tree_depth.setValue(int(tree.get("max_depth", 0) or 0))
        self.spn_tree_split.setValue(int(tree.get("min_samples_split", 2) or 2))
        self.spn_tree_leaf.setValue(int(tree.get("min_samples_leaf", 1) or 1))
        self.spn_tree_leaves.setValue(int(tree.get("max_leaf_nodes", 0) or 0))
        self.spn_train.setValue(item["train_share"])
        self.spn_val.setValue(item["val_share"])
        self.spn_seed.setValue(item["seed"])
        self.chk_balanced.setChecked(bool(item.get("balanced", False)))
        self.ed_model_name.setText(item.get("name", ""))
        self.close_cv_mode()

    def remember_model(self) -> None:
        """Откладывает обученную модель в память для сравнения.

        Это НЕ сохранение в базу: модель живёт в списке «Оценки» до конца
        сессии и попадает на график сравнения. В базу она попадёт только по
        кнопке «Сохранить модель» на вкладке «Оценка».
        """
        result = self._model_result
        if not result:
            QMessageBox.information(self, "Модель", "Сначала обучите модель.")
            return
        # Имя берём из поля; если пусто - по умолчанию (задача + алгоритм).
        name = self.ed_model_name.text().strip() or self._default_model_name(result)
        entry = dict(result)
        entry["name"] = name
        # Повторное «запомнить» того же результата не плодит дубли.
        if result.get("session_id"):
            self._refresh_models()
            QMessageBox.information(
                self, "Модель",
                f"Модель уже в памяти для сравнения: {name}")
            return
        entry["session_id"] = f"mem-{len(self._session_models) + 1}"
        self._session_models.append(entry)
        result["session_id"] = entry["session_id"]
        # Открываем запомненную модель в «Оценке» и обновляем сравнение.
        self._refresh_models(select_session=entry["session_id"])
        QMessageBox.information(
            self, "Модель",
            f"Модель отложена в память для сравнения: {name}\n"
            "Окончательно сохранить её можно на вкладке «Оценка».")

    def _selected_eval_model(self) -> dict | None:
        """Модель, выбранная в «Оценке», если её ещё можно сохранить.

        Источник для итогового сохранения в базу: запомненная в памяти или
        последняя обученная. Уже сохранённую из БД запись повторно не
        сохраняем - вернётся ``None``.
        """
        data = self.cmb_eval_model.currentData()
        if data is None:
            return self._model_result
        if isinstance(data, str) and data.startswith("mem-"):
            return self._session_model(data)
        return None

    def _session_model(self, session_id: str | None) -> dict | None:
        """Запись из «оперативной памяти» по её идентификатору."""
        if not session_id:
            return None
        return next((m for m in self._session_models
                     if m.get("session_id") == session_id), None)

    def _select_session_model(self, session_id: str) -> None:
        """Выбирает запомненную модель в комбобоксе «Оценки»."""
        combo = self.cmb_eval_model
        index = combo.findData(session_id)
        if index >= 0:
            combo.blockSignals(True)
            combo.setCurrentIndex(index)
            combo.blockSignals(False)

    def _record_for_data(self, data) -> dict:
        """Запись модели по значению `currentData` комбобокса «Оценки».

        ``None`` - текущая обученная модель, ``"mem-N"`` - модель из памяти,
        число - сохранённая модель из базы.
        """
        if data is None:
            return self._model_result or {}
        if isinstance(data, str) and data.startswith("mem-"):
            return self._session_model(data) or {}
        if isinstance(data, int):
            return self.state.db.load_model(data) or {}
        return {}

    def save_model(self, checked: bool = False, *, select: bool = True) -> None:
        """Окончательно сохраняет модель (выбранную в «Оценке») в базу."""
        state = self.state
        if not self._model_result and not self._session_models:
            QMessageBox.information(self, "Модель", "Сначала обучите модель.")
            return
        result = self._selected_eval_model()
        if not result:
            QMessageBox.information(
                self, "Модель",
                "Выберите модель для сохранения на вкладке «Оценка».")
            return
        # Повторную запись того же сохранённого результата не дублируем.
        if result.get("saved_model_id"):
            QMessageBox.information(
                self, "Модель",
                "Эта модель уже сохранена. Обучите заново или запомните "
                "новую модель, чтобы сохранить отдельную версию.")
            return
        if state.task_id is None:
            # Сохранение доступно и без явной задачи: создаём её на месте,
            # чтобы модель после оценки не терялась.
            if not state.has_data:
                QMessageBox.warning(self, "Модель",
                                    "Сначала загрузите данные и задайте цель.")
                return
            if state.dataset_id is None:
                state.dataset_id = state.db.save_dataset(
                    state.df, state.source_path, state.description,
                    state.separator, state.encoding)
            name = state.task_name or (state.description or "Задача")
            state.task_id = state.db.save_task(
                state.dataset_id, name, state.target, state.description)

        name = result.get("name")
        if not name and result is self._model_result:
            # Прямое сохранение обученной модели: берём имя из поля «Название».
            name = self.ed_model_name.text().strip()
        if not name:
            name = self._default_model_name(result)
        # Доли нарезки берём у самой модели: запомненная в память могла быть
        # обучена при других значениях спинбоксов.
        train_share = float(result.get("train_share", self.spn_train.value()))
        if getattr(state, "task_type", "") == "Классификация":
            val_share = float(result.get("val_share", self.spn_val.value()))
        else:
            val_share = 0.0
        test_share = round(max(0.0, 1 - train_share - val_share), 4)
        seed = int(result.get("seed", self.spn_seed.value()))

        model_id = state.db.save_model(
            state.task_id, result["algo"], result["encoder"], result["scaler"],
            train_share, val_share, test_share, seed,
            result["intercept"], result["n_factors"], name,
        )
        state.db.save_weights(model_id, result["coefs"])
        if getattr(state, "task_type", "") == "Классификация":
            # Порог фиксируется тот, что выбран в «Оценке»; метрики и матрица
            # пересчитываются на тесте именно при этом пороге.
            classes = result.get("classes", [])
            binary = bool(result.get("binary", True))
            threshold = self._eval_threshold()
            if threshold is None:
                threshold = float(result.get("threshold", 0.5))
            test_rows = result.get("predictions", [])
            test_metrics = (result.get("metrics") or {}).get("test")
            confusion = result.get("confusion")
            if test_rows:
                recomp = recompute_at_threshold(test_rows, classes, binary, threshold)
                test_metrics = recomp["metrics"]
                confusion = recomp["confusion"]
            result["threshold"] = threshold
            result["predictions"] = test_rows
            result["confusion"] = confusion
            if test_metrics:
                result.setdefault("metrics", {})["test"] = test_metrics
            state.db.save_model_params(model_id, {
                "classes": classes,
                "class_mode": result.get("class_mode", ""),
                "binary": binary,
                "imbalanced": result.get("imbalanced", False),
                "balance": result.get("balance", {}),
                "balanced": bool(result.get("balanced", False)),
                "threshold": threshold,
                "thresholds": result.get("thresholds", [0.5]),
                "threshold_source": result.get("threshold_source", "val"),
                "predictions": test_rows,
                "val_predictions": result.get("val_predictions", []),
                "confusion": confusion,
                "class_coverage": result.get("class_coverage"),
            })
        state.db.save_metrics(model_id, result["metrics"], result["split"],
                              ci=result.get("ci"), n_boot=result.get("n_boot", 0),
                              conf=result.get("conf", 0.95))
        state.db.save_split_classes(model_id, result.get("class_coverage"))
        # Модель + препроцессор в BLOB: позволяет применять её на новых данных.
        if result.get("artifact"):
            try:
                state.db.save_model_blob(model_id, result["artifact"])
            except Exception:
                pass
        # Помечаем: этот результат уже сохранён и не должен дублироваться
        # на графике метрик как отдельная «Текущая модель».
        result["saved_model_id"] = model_id
        self._refresh_models(select_id=model_id if select else None)
        self._sync_eval_stage()
        QMessageBox.information(self, "Модель", f"Модель сохранена: {name}")

    def _refresh_models(self, select_id: int | None = None,
                        select_session: str | None = None) -> None:
        task_id = self.state.task_id
        models = self.state.db.list_models(task_id) if task_id else []
        classification = (getattr(self.state, "task_type", "Регрессия")
                          == "Классификация")
        eval_models = [record for record in models
                       if self._is_classification_model(record, classification)]
        for combo, items in ((self.cmb_interp_model, models),
                             (self.cmb_eval_model, eval_models)):
            combo.blockSignals(True)
            combo.clear()
            for record in items:
                combo.addItem(record["name"] or f"Модель {record['id']}", record["id"])
            if combo is self.cmb_eval_model:
                # Запомненные в памяти модели - сверху, чтобы их можно было
                # сравнить и окончательно сохранить.
                for entry_model in self._session_models:
                    if not self._is_session_compatible(entry_model, classification):
                        continue
                    if entry_model.get("saved_model_id"):
                        # Уже сохранена в базу - показываем её оттуда.
                        continue
                    label = entry_model.get("name") or "Модель (в памяти)"
                    combo.addItem(f"[в памяти] {label}", entry_model["session_id"])
                # Текущая обученная модель показывается отдельной строкой,
                # только пока она не запомнена и не сохранена (иначе она уже
                # есть в списке памяти или в базе).
                current = self._model_result
                if current and not current.get("session_id") \
                        and not current.get("saved_model_id"):
                    combo.insertItem(0, "Текущая модель (не сохранена)", None)
            if select_id is not None:
                index = combo.findData(select_id)
                if index >= 0:
                    combo.setCurrentIndex(index)
            elif combo is self.cmb_eval_model and select_session is not None:
                index = combo.findData(select_session)
                if index >= 0:
                    combo.setCurrentIndex(index)
            combo.blockSignals(False)
        # Для сохранённой модели порог и метрики тоже должны быть заполнены.
        if getattr(self.state, "task_type", "") == "Классификация":
            record = self._eval_source()
            if record and self._is_classification(record):
                self._rebuild_metric_choices(
                    binary=bool(record.get("binary", True)))
                self._prepare_thresholds_from(record)
                self._eval_threshold_value = self._eval_threshold()
        self._refresh_stage_hints()
        self.show_eval_model()
        self.show_saved_model()
        self._fill_eval_compare(models)
        self._build_eval_charts()

    def _is_session_compatible(self, model: dict, classification: bool) -> bool:
        """Совпадает ли запомненная модель с текущим типом задачи."""
        is_cls = str(model.get("algo", "")) in CLS_ALGOS or bool(
            model.get("classes"))
        return is_cls == classification

    def _show_model(self, result: dict) -> None:
        """Результат обучения на вкладке «Модель»: график важности.

        Таблица весов здесь не дублируется: она есть на вкладке
        «Интерпретация», а слева внизу остаётся только график на всю ширину.
        """
        is_tree = bool(result.get("is_tree"))
        self.model_gallery.show_single(
            plots.coef_bar(result["coefs"],
                           "Важность признаков" if is_tree
                           else "Коэффициенты модели",
                           self.model_gallery.fit_inches()),
            "Важность признаков" if is_tree else "Коэффициенты модели")
