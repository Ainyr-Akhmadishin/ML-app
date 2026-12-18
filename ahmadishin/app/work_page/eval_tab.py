"""Вкладка «Оценка»: подбор порога, метрики, матрица ошибок, предсказания."""
from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QCursor
from PyQt5.QtWidgets import (
    QHeaderView, QSizePolicy, QTableWidget, QTableWidgetItem, QToolTip
)

from ..core import plots
from ..core.ml import (
    CLASS_SUMMARY_METRICS, CLASS_COUNT_METRICS, ovr_confusion,
    class_ovr_metrics, recompute_at_threshold, linear_formula, formula_html,
    format_formula
)

from .helpers import _set_headers
from .constants import CLS_ALGOS, METRICS


class EvalTabMixin:
    def _metric_names(self) -> tuple[str, ...]:
        task = getattr(self.state, "task_type", "Регрессия")
        return CLASS_SUMMARY_METRICS if task == "Классификация" else METRICS

    def _fill_thresholds(self, values, current: float | None = None) -> None:
        """Список порогов из вероятностей объектов на тесте."""
        combo = self.cmb_eval_threshold
        wanted = (f"{float(current):.4f}" if current is not None
                  else combo.currentText())
        combo.blockSignals(True)
        combo.clear()
        combo.addItems([f"{float(v):.4f}" for v in (values or [0.5])])
        idx = combo.findText(wanted)
        if idx < 0:
            idx = combo.findText("0.5000")
        combo.setCurrentIndex(max(0, idx))
        combo.blockSignals(False)

    def _eval_threshold(self) -> float | None:
        """Выбранный в «Оценке» порог; None - порог модели по умолчанию."""
        if getattr(self.state, "task_type", "Регрессия") != "Классификация":
            return None
        text = self.cmb_eval_threshold.currentText().strip()
        try:
            return float(text.replace(",", "."))
        except ValueError:
            return None

    def _on_eval_threshold_changed(self, *_args) -> None:
        """Смена порога пересчитывает оценки по сохранённым вероятностям."""
        if getattr(self.state, "task_type", "") != "Классификация":
            return
        self._eval_threshold_value = self._eval_threshold()
        self._refresh_eval_view()

    def _on_eval_metric_changed(self, *_args) -> None:
        """Смена метрики просто перерисовывает оценки."""
        if getattr(self.state, "task_type", "") != "Классификация":
            return
        self._refresh_eval_view()

    def _on_confusion_class_changed(self, *_args) -> None:
        """Смена класса перерисовывает матрицу ошибок без пересчёта порога."""
        if getattr(self.state, "task_type", "") != "Классификация":
            return
        source = self._eval_source()
        if not source:
            return
        self._show_eval_classification(source)

    def _on_class_metric_changed(self, *_args) -> None:
        """Смена метрики класса перерисовывает значение без пересчёта порога."""
        if getattr(self.state, "task_type", "") != "Классификация":
            return
        source = self._eval_source()
        if not source:
            return
        self._show_eval_classification(source)

    def _refresh_eval_view(self) -> None:
        """Показывает либо подбор (валидация), либо итог (тест)."""
        source = self._eval_source()
        classification = getattr(self.state, "task_type", "") == "Классификация"
        if not source:
            self._fill_metrics_table()
            self._sync_eval_stack()
            if not classification or self._eval_locked:
                self._show_eval_formula()
            return
        self._show_eval_classification(source)
        if not classification or self._eval_locked:
            self._show_eval_formula()
        self._sync_eval_stack()

    def _eval_source(self) -> dict:
        """Источник для «Оценки»: сохранённая модель, модель из памяти или
        только что обученная."""
        data = self.cmb_eval_model.currentData()
        if data is None:
            return self._model_result or {}
        return self._record_for_data(data)

    def _eval_artifact(self, source: dict) -> dict | None:
        """Артефакт выбранной модели: BLOB из базы или обученная в сессии."""
        data = self.cmb_eval_model.currentData()
        if isinstance(data, int):
            return self.state.db.load_model_blob(data)
        artifact = source.get("artifact") if source else None
        return artifact or None

    def _show_eval_formula(self) -> None:
        """На итоге теста (и в регрессии) показывает уравнение модели."""
        label = getattr(self, "lbl_eval_formula", None)
        if label is None:
            return
        source = self._eval_source()
        artifact = self._eval_artifact(source)
        if not artifact:
            label.setText("Формула недоступна для этой модели.")
            self._eval_formula_tooltips = {}
            return
        try:
            info = linear_formula(artifact)
            html, tooltips = formula_html(info, features=None)
        except Exception:
            label.setText("Формула недоступна для этой модели.")
            self._eval_formula_tooltips = {}
            return
        self._eval_formula_tooltips = tooltips or {}
        label.setText(html)

    def _on_eval_formula_link_hovered(self, href: str) -> None:
        """Подсказка с весами категорий при наведении на фрагмент формулы."""
        if not href:
            QToolTip.hideText()
            return
        tooltip = getattr(self, "_eval_formula_tooltips", {}).get(href)
        if tooltip:
            QToolTip.showText(QCursor.pos(), tooltip, self.lbl_eval_formula)

    def _show_eval_result(self) -> None:
        """Кнопка «Проверить на тесте»: фиксируем порог и показываем тест."""
        if getattr(self.state, "task_type", "") != "Классификация":
            return
        if not self._eval_source():
            return
        self._eval_threshold_value = self._eval_threshold()
        self._eval_locked = True
        threshold = self._eval_threshold_value
        self.lbl_result_threshold.setText(
            "" if threshold is None else f"Итог на тесте при пороге {threshold:.4f}")
        self._sync_eval_stage()
        self._refresh_eval_view()
        self._refresh_stage_hints()

    def _back_to_pick(self) -> None:
        """Возврат к подбору порога (тест снова скрыт)."""
        self._eval_locked = False
        self.lbl_result_threshold.setText("")
        self._sync_eval_stage()
        self._refresh_eval_view()
        self._refresh_stage_hints()

    def _sync_eval_stack(self) -> None:
        """На тесте и в регрессии - уравнение модели; в подборе - заглушка."""
        stack = getattr(self, "evalStackOuter", None)
        if stack is None:
            return
        classification = (getattr(self.state, "task_type", "")
                          == "Классификация")
        show_formula = (not classification) or self._eval_locked
        if show_formula:
            stack.setCurrentWidget(self.page_eval_formula)
        else:
            stack.setCurrentWidget(self.evalGalleryHost)
            self.eval_gallery.show_message(
                "Проверьте модель на тесте, чтобы увидеть уравнение модели.")

    def _sync_eval_stage(self) -> None:
        """Подбор порога показывает матрицу/вероятности, тест - гипотезы/график."""
        classification = getattr(self.state, "task_type", "") == "Классификация"
        # Сравнение моделей и гипотезы/график - только для итога на тесте.
        show_test = classification and self._eval_locked
        self.box_compare.setVisible(not classification or show_test)
        # На итоге порог уже зафиксирован - перебирать его нечем и не нужно.
        for widget in (self.lbl_eval_threshold, self.cmb_eval_threshold):
            widget.setVisible(classification and not self._eval_locked)
        self.btn_eval_test.setVisible(classification and not self._eval_locked)
        self.btn_eval_back.setVisible(classification and self._eval_locked)
        # Сохранение после оценки: кнопка активна, только если в «Оценке»
        # выбрана ещё не сохранённая модель - запомненная в памяти или
        # последняя обученная. Уже сохранённую модель повторно не сохраняем.
        current = self.cmb_eval_model.currentData()
        candidate = self._selected_eval_model()
        can_save = bool(candidate) and not candidate.get("saved_model_id")
        self.btn_eval_save.setVisible(True)
        self.btn_eval_save.setEnabled(can_save)
        if can_save:
            self.btn_eval_save.setToolTip(
                "Окончательно сохранить модель в базу вместе с выбранным "
                "порогом и метриками")
        elif current is not None and not isinstance(current, str):
            self.btn_eval_save.setToolTip("Модель уже сохранена")
        elif candidate and candidate.get("saved_model_id"):
            self.btn_eval_save.setToolTip("Модель уже сохранена")
        else:
            self.btn_eval_save.setToolTip(
                "Сначала обучите модель и отложите её в память на вкладке "
                "«Модель»")
        details = classification and not self._eval_locked
        for widget in (self.lbl_confusion, self.tbl_confusion,
                       self.lbl_predictions, self.tbl_predictions):
            widget.setVisible(details)
        if not details:
            for widget in (self.lbl_confusion_class, self.cmb_confusion_class,
                           self.lbl_class_metric, self.cmb_class_metric,
                           self.lbl_class_metric_value):
                widget.setVisible(False)
        else:
            self._sync_confusion_class_visibility()
        self._sync_eval_stack()

    def _eval_rows(self, source: dict) -> tuple[list[dict], str]:
        """Строки вероятностей и подпись выборки.

        Подбор использует ТОЛЬКО валидацию, итог - только тест. Если
        валидационной выборки нет, подбор не подменяется тестом: возвращается
        пустой список и метка «val», а интерфейс показывает «валидация не задана».
        """
        if self._eval_locked:
            return source.get("predictions") or [], "test"
        return source.get("val_predictions") or [], "val"

    @staticmethod
    def _format_metric(table: QTableWidget, row: int, col: int, value,
                       metric: str) -> None:
        if value is None:
            text = "-"
        elif metric in CLASS_COUNT_METRICS:
            text = f"{int(round(float(value)))}"
        else:
            text = f"{float(value):.4f}"
        table.setItem(row, col, QTableWidgetItem(text))

    @staticmethod
    def _fit_table_height(table: QTableWidget) -> None:
        """Высота таблицы - по числу строк: без пустого места и без обрезки."""
        row_h = table.verticalHeader().defaultSectionSize() or 28
        header_h = table.horizontalHeader().height() or 26
        table.setFixedHeight(header_h + row_h * max(1, table.rowCount()) + 6)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def _fill_metrics_table(self) -> None:
        task = getattr(self.state, "task_type", "Регрессия")
        table = self.tbl_metrics
        self.lbl_metrics.setText("Метрики качества")
        if task == "Классификация":
            header = ["Метрика", "Test"] if self._eval_locked else ["Метрика", "Валидация"]
            _set_headers(table, header)
            for c in range(table.columnCount()):
                table.setColumnWidth(c, 160)
            table.setRowCount(0)
            self._fit_metrics_table(table)
            self.tbl_confusion.setRowCount(0)
            self.tbl_confusion.setColumnCount(0)
            self.tbl_predictions.setRowCount(0)
            self.tbl_predictions.setColumnCount(0)
            self.lbl_class_metric_value.setText("")
            return
        _set_headers(table, ["Метрика", "Train", "Валидация", "Test",
                             "95 % ДИ (test)"])
        names = self._metric_names()
        table.setRowCount(len(names))
        for r, metric in enumerate(names):
            table.setItem(r, 0, QTableWidgetItem(metric))
            for c in (1, 2, 3, 4):
                table.setItem(r, c, QTableWidgetItem("-"))
        self._fit_table_height(table)
        self.tbl_confusion.setRowCount(0)
        self.tbl_confusion.setColumnCount(0)
        self.tbl_predictions.setRowCount(0)
        self.tbl_predictions.setColumnCount(0)
        self._set_classification_blocks_visible(False)

    def _on_eval_model_changed(self, *_args) -> None:
        """Выбрана модель - перестраиваем список порогов и метрик."""
        self._eval_locked = False
        self.lbl_result_threshold.setText("")
        self._sync_eval_stage()
        if getattr(self.state, "task_type", "") != "Классификация":
            self.show_eval_model()
            return
        record = self._eval_source()
        if record and self._is_classification(record):
            self._rebuild_metric_choices(binary=bool(record.get("binary", True)))
            self._prepare_thresholds_from(record)
        self._eval_threshold_value = self._eval_threshold()
        self.show_eval_model()
        self._sync_eval_stack()
        if getattr(self.state, "task_type", "") != "Классификация":
            self._show_eval_formula()

    def _part_metrics(self, record: dict, part: str) -> dict:
        values = dict(((record.get("metrics") or {}).get(part)) or {})
        if "MSE" not in values and "RMSE" in values:
            values["MSE"] = float(values["RMSE"]) ** 2
        return values

    @staticmethod
    def _is_classification(record: dict) -> bool:
        return str(record.get("model_type", "")) in CLS_ALGOS or bool(
            record.get("classes"))

    def show_eval_model(self) -> None:
        """Оценка: подбор порога на валидации либо итог на тесте."""
        task = getattr(self.state, "task_type", "Регрессия")
        source = self._eval_source()
        if task == "Классификация":
            binary = None
            if source and self._is_classification(
                    {"model_type": source.get("algo", ""),
                     "classes": source.get("classes")}):
                binary = bool(source.get("binary", True))
            elif self._model_result:
                binary = bool(self._model_result.get("binary", True))
            self._rebuild_metric_choices(binary=binary)
            if source and self._is_classification(
                    {"model_type": source.get("algo", ""),
                     "classes": source.get("classes")}):
                self._rebuild_class_choices(source.get("classes"))
                self._show_eval_classification(source)
            else:
                self._fill_metrics_table()
            return

        record = source
        if not record or self._is_classification(record):
            # В регрессии классификационная модель неприменима (например,
            # осталась в списке после переключения типа задачи).
            self._fill_metrics_table()
            return

        self._fill_regression_metrics(record)

    def _fill_regression_metrics(self, record: dict) -> None:
        """Метрики регрессии: train/val/test и ДИ на тесте."""
        name = record.get("name")
        self.lbl_metrics.setText("Метрики качества" if not name
                                 else f"Метрики качества - {name}")
        table = self.tbl_metrics
        names = METRICS
        _set_headers(table, ["Метрика", "Train", "Валидация", "Test",
                             "95 % ДИ (test)"])
        table.setRowCount(len(names))
        ci = record.get("ci") or {}
        for r, metric in enumerate(names):
            table.setItem(r, 0, QTableWidgetItem(metric))
            for c, part in enumerate(("train", "val", "test"), start=1):
                value = self._part_metrics(record, part).get(metric)
                text = "-" if value is None else f"{float(value):.4f}"
                table.setItem(r, c, QTableWidgetItem(text))
            bounds = ci.get(metric)
            table.setItem(r, 4, QTableWidgetItem(
                "-" if not bounds else f"[{bounds[0]:.4f}; {bounds[1]:.4f}]"))
        self._fit_metrics_table(table)
        for widget in (self.tbl_confusion, self.tbl_predictions):
            widget.setRowCount(0)
            widget.setColumnCount(0)
        self._set_classification_blocks_visible(False)

    def _set_classification_blocks_visible(self, visible: bool) -> None:
        """Матрица ошибок и вероятности относятся только к классификации."""
        classification = getattr(self.state, "task_type", "") == "Классификация"
        # На стадии «тест» матрица/вероятности не нужны - они были в подборе.
        if visible and classification and self._eval_locked:
            visible = False
        for widget in (self.lbl_confusion, self.tbl_confusion,
                       self.lbl_predictions, self.tbl_predictions):
            widget.setVisible(visible)
        # Карточки матрицы и предсказаний скрываются вместе с обёрткой:
        # иначе строка лэйаута оставляет пустоту на пол-экрана.
        self.metricsDetailsBox.setVisible(visible)
        self.box_confusion.setVisible(visible)
        self.box_predictions.setVisible(visible)
        # Пустое состояние: карточки сверху, остаток отдаём нижнему блоку.
        self.evalLayout.setStretch(2, 3 if visible else 0)
        self.evalLayout.setStretch(3, 4 if visible else 1)
        self.metricsDetailsBox.setSizePolicy(
            QSizePolicy.Preferred,
            QSizePolicy.Expanding if visible else QSizePolicy.Ignored)
        if not visible:
            for widget in (self.lbl_confusion_class, self.cmb_confusion_class,
                           self.lbl_class_metric, self.cmb_class_metric,
                           self.lbl_class_metric_value):
                widget.setVisible(False)

    def _fill_eval_compare(self, models: list[dict]) -> None:
        """Таблица «Сравнение моделей»: сохранённые и отложенные в памяти."""
        table = self.tbl_compare
        task = getattr(self.state, "task_type", "Регрессия")
        classification = task == "Классификация"
        records = [record for record in models
                   if self._is_classification_model(record, classification)]
        # Сохранённые в БД + модели из «оперативной памяти».
        loaded_records: list[tuple[str, dict]] = []
        for record in records:
            loaded = self.state.db.load_model(record["id"])
            if loaded:
                loaded_records.append((record.get("name") or "", loaded))
        for entry in self._session_models:
            if self._is_session_compatible(entry, classification) \
                    and not entry.get("saved_model_id"):
                loaded_records.append(
                    (entry.get("name") or "Модель (в памяти)", entry))
        if not loaded_records:
            _set_headers(table, ["Модель"])
            table.setRowCount(1)
            item = QTableWidgetItem("Сохранённых моделей пока нет")
            item.setToolTip("Обучите и запомните модель, чтобы сравнить её "
                            "с другими")
            table.setItem(0, 0, item)
            self._fit_table_height(table)
            return
        columns = self._summary_columns(loaded_records[0][1], task)
        _set_headers(table, ["Модель", *[title for _, title in columns]])
        table.setRowCount(len(loaded_records))
        for r, (name, loaded) in enumerate(loaded_records):
            table.setItem(r, 0, QTableWidgetItem(name))
            test = self._enrich_test_metrics(loaded)
            for c, (key, _title) in enumerate(columns, start=1):
                value = test.get(key)
                if key == "Coverage" and value is not None:
                    text = f"{float(value) * 100:.1f} %"
                else:
                    text = "-" if value is None else f"{float(value):.4f}"
                table.setItem(r, c, QTableWidgetItem(text))
        self._fit_table_height(table)

    def _is_classification_model(self, record: dict, want: bool) -> bool:
        """Совпадает ли модель с текущим типом задачи."""
        row = self.state.db.load_model(record["id"])
        return self._is_classification(row) == want

    def _enrich_test_metrics(self, source: dict) -> dict:
        """Дополняет метрики теста новыми агрегатами (F1 weighted, Coverage).

        Старые сохранённые модели писались до появления этих ключей. Если в
        записи есть вероятности объектов, метрики пересчитываются без
        переобучения - иначе возвращаем то, что есть.
        """
        test = dict(self._part_metrics(source, "test") or {})
        missing = [key for key in ("F1 (macro)", "F1 (weighted)", "Coverage")
                   if key not in test]
        if not missing:
            return test
        rows = source.get("predictions") or []
        classes = [str(c) for c in (source.get("classes") or [])]
        if not rows or not classes:
            return test
        threshold = float(source.get("threshold", 0.5))
        try:
            recomp = recompute_at_threshold(rows, classes,
                                            bool(source.get("binary", True)),
                                            threshold)
        except Exception:
            return test
        for key in missing:
            value = (recomp.get("metrics") or {}).get(key)
            if value is not None:
                test[key] = value
        return test

    @staticmethod
    def _summary_columns(source: dict, task: str) -> list[tuple[str, str]]:
        """Пары «ключ метрики -> подпись» для сводных таблиц и графика.

        В многоклассе «F1» - это macro, поэтому подписываем честно и
        добавляем weighted и покрытие, чтобы не путать с F1 одного класса.
        """
        if task != "Классификация":
            return [(m, m) for m in METRICS]
        if bool(source.get("binary", True)):
            return [(m, m) for m in CLASS_SUMMARY_METRICS]
        columns = [("Accuracy", "Accuracy"),
                   ("Precision", "Precision (macro)"),
                   ("Recall", "Recall (macro)"),
                   ("F1", "F1 (macro)"),
                   ("F1 (weighted)", "F1 (weighted)"),
                   ("Coverage", "Coverage")]
        return columns

    def _build_eval_charts(self) -> None:
        """Старый вид «Оценки»: график метрик больше не строится, вместо него - уравнение модели."""
        self._sync_eval_stack()
        classification = getattr(self.state, "task_type", "Регрессия") == "Классификация"
        if classification and not self._eval_locked:
            return
        self._show_eval_formula()



    def _show_eval_classification(self, source: dict) -> None:
        """Оценка классификации: подбор порога (валидация) или итог (тест).

        source - результат обучения (dict из train_model) либо запись из БД.
        Подбор работает только по валидации, итог - только по тесту; шаги не
        подменяют друг друга.
        """
        metric = self.cmb_eval_metric.currentText()
        classes = [str(c) for c in (source.get("classes") or [])]
        binary = bool(source.get("binary", True))
        imbalanced = bool(source.get("imbalanced"))

        threshold = float(source.get("threshold", 0.5))
        if self._eval_threshold_value is not None:
            chosen = float(self._eval_threshold_value)
        else:
            chosen = self._eval_threshold()
        if chosen is None:
            chosen = threshold

        self._sync_confusion_class_visibility()
        rows, part = self._eval_rows(source)
        if not rows:
            self._show_eval_empty(part, source)
            return

        recomputed = recompute_at_threshold(rows, classes, binary, chosen)
        metrics = recomputed["metrics"]
        predictions = recomputed["predictions"]
        self._set_classification_blocks_visible(True)
        if part == "test":
            # На итоге матрица и предсказания не нужны: они принадлежат
            # шагу подбора и не должны оставаться заполненными «в фоне».
            self._reset_table(self.tbl_confusion)
            self._reset_table(self.tbl_predictions)
            self.lbl_class_metric_value.setText("")

        # Верхний блок - только глобальные метрики. Метрики отдельного класса
        # живут в нижнем блоке (рядом с матрицей ошибок) и не подменяют их.

        name = source.get("name") or "модель (до сохранения)"
        stage = "Итог на тесте" if part == "test" else "Подбор порога · валидация"
        details = [stage, f"{len(rows)} объектов"]
        if binary:
            details.append(f"порог {chosen:.4f}")
        else:
            details.append(f"порог уверенности {chosen:.4f}")
        coverage = metrics.get("Coverage")
        if coverage is not None and not binary:
            details.append(f"покрытие {float(coverage) * 100:.1f}%")
        if imbalanced:
            balance = source.get("balance") or {}
            ratio = balance.get("ratio")
            if ratio is not None:
                details.append(f"дисбаланс {float(ratio):.2f}")
        if bool(source.get("balanced")):
            details.append("взвешивание классов")
        self.lbl_metrics.setText(" · ".join(details))
        mode = source.get("class_mode")
        tip = [f"модель: {name}"]
        if mode:
            tip.append(mode.lower())
        if imbalanced:
            tip.append("accuracy при дисбалансе не применяется")
        self.lbl_metrics.setToolTip(" · ".join(tip))

        table = self.tbl_metrics
        part_title = "Test" if part == "test" else "Валидация"
        show_ci = part == "test"
        # ДИ считается только для порога модели; на других порогах он неверен.
        same_threshold = abs(chosen - threshold) < 1e-9
        ci = dict(source.get("ci") or {}) \
            if show_ci and same_threshold else {}
        # На подборе ДИ не показываем: он считается только для теста.
        headers = ["Метрика", part_title, "95 % ДИ"] if show_ci \
            else ["Метрика", part_title]
        # Только выбранная метрика, посчитанная глобально: никаких сводок и
        # подмен классами - метрики класса смотрим рядом с матрицей ошибок.
        _set_headers(table, headers)
        table.setRowCount(1)
        table.setItem(0, 0, QTableWidgetItem(metric))
        value = metrics.get(metric)
        if metric == "Coverage" and value is not None:
            table.setItem(0, 1, QTableWidgetItem(f"{float(value) * 100:.1f} %"))
        else:
            self._format_metric(table, 0, 1, value, metric)
        if show_ci:
            bounds = ci.get(metric) if metric not in CLASS_COUNT_METRICS \
                and metric != "Coverage" else None
            table.setItem(0, 2, QTableWidgetItem(
                "-" if not bounds else f"[{bounds[0]:.4f}; {bounds[1]:.4f}]"))
        if imbalanced and metric == "Accuracy":
            cell = table.item(0, 0)
            if cell is not None:
                cell.setToolTip("При дисбалансе классов accuracy вводит "
                                "в заблуждение - используйте F1/Recall.")
        self._fit_metrics_table(table)

        if part != "test":
            self._fill_confusion(predictions, classes, binary)
            self._fill_class_metric_value(predictions, classes, binary, part)
            self._fill_predictions({"predictions": predictions}, classes, binary)

    def _show_eval_empty(self, part: str, source: dict) -> None:
        """Нет валидационной выборки: показываем явное состояние, а не тест."""
        name = source.get("name") or "модель (до сохранения)"
        if part == "test":
            self.lbl_metrics.setText(
                f"Итог на тесте · модель: {name} · тестовая выборка не задана")
        else:
            self.lbl_metrics.setText(
                f"Подбор порога · модель: {name} · валидационная выборка "
                "не задана - подбор порога недоступен")
        table = self.tbl_metrics
        _set_headers(table, ["Метрика", "Валидация"])
        table.setRowCount(0)
        self._fit_metrics_table(table)
        for widget, label in ((self.tbl_confusion, self.lbl_confusion),
                              (self.tbl_predictions, self.lbl_predictions)):
            self._reset_table(widget)
            label.setVisible(False)
        self.lbl_class_metric_value.setText("")
        self._set_classification_blocks_visible(False)
        # Вместо пустого белого блока - явная подсказка в галерее.
        self.eval_gallery.show_message(
            "Проверьте модель на тесте, чтобы увидеть матрицу ошибок "
            "и предсказания.")

    def _fit_metrics_table(self, table: QTableWidget) -> None:
        """Компактная таблица метрик: высота по содержимому, ширина по карточке."""
        header = table.horizontalHeader()
        for column in range(table.columnCount()):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        row_h = table.verticalHeader().defaultSectionSize() or 28
        header_h = header.height() or 26
        rows = max(1, table.rowCount())
        table.setFixedHeight(header_h + row_h * rows + 6)
        table.setMinimumWidth(0)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def _fill_confusion(self, predictions: list[dict], classes: list[str],
                        binary: bool) -> None:
        """Матрица ошибок: полная для бинаря, OvR по классу для многокласса."""
        table = self.tbl_confusion
        labels = [str(c) for c in (classes or [])]
        if not labels:
            self._reset_table(table)
            self.lbl_confusion.setVisible(False)
            return
        if binary:
            labels2 = labels if len(labels) == 2 else ["0", "1"]
            matrix = [[0, 0], [0, 0]]
            for row in predictions:
                fact = str(row.get("y_true", ""))
                pred = str(row.get("predicted", ""))
                if pred not in labels2 or fact not in labels2:
                    continue
                matrix[labels2.index(fact)][labels2.index(pred)] += 1
            self.lbl_confusion.setText("Матрица ошибок")
            self.lbl_confusion.setToolTip("")
            headers = ["Факт \\\nПрогноз", *[f"→ {c}" for c in labels2]]
            rows_labels = labels2
            body = matrix
        else:
            selected = self.cmb_confusion_class.currentText()
            index = labels.index(selected) if selected in labels else 0
            matrix = ovr_confusion(predictions, labels, index)
            if not matrix:
                self._reset_table(table)
                self.lbl_confusion.setVisible(False)
                return
            target = labels[index]
            self.lbl_confusion.setText("Матрица ошибок")
            self.lbl_confusion.setToolTip(f"Класс «{target}», остальные - «прочее»")
            headers = ["Факт \\\nПрогноз", f"→ {target}", "→ прочее"]
            rows_labels = [target, "прочее"]
            body = matrix
        self.lbl_confusion.setVisible(True)
        _set_headers(table, headers)
        table.setRowCount(len(body))
        for r, row in enumerate(body):
            label = QTableWidgetItem(rows_labels[r])
            label.setTextAlignment(Qt.AlignCenter)
            table.setItem(r, 0, label)
            for c, value in enumerate(row, start=1):
                cell = QTableWidgetItem(str(int(value)))
                cell.setTextAlignment(Qt.AlignCenter)
                table.setItem(r, c, cell)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._size_confusion(table)

    @staticmethod
    def _reset_table(table: QTableWidget) -> None:
        """Сбрасывает таблицу в пустое состояние и возвращает свободный размер."""
        table.setRowCount(0)
        table.setColumnCount(0)
        table.setMinimumWidth(0)
        table.setMaximumWidth(16777215)
        table.setMinimumHeight(0)
        table.setMaximumHeight(16777215)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    @staticmethod
    def _size_confusion(table: QTableWidget) -> None:
        """Крупная матрица на всю карточку, числа по центру.

        Минимальная ширина секции считается по тексту ячеек и заголовков
        через метрики шрифта, чтобы «Истина \\ Предсказание» не давило на
        числа; сама таблица тянется по Expanding-политике.
        """
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        metrics = table.fontMetrics()
        pad = 44
        widest = 0
        for c in range(table.columnCount()):
            texts = []
            item = table.horizontalHeaderItem(c)
            if item is not None:
                texts.append(item.text())
            for r in range(table.rowCount()):
                cell = table.item(r, c)
                if cell is not None:
                    texts.append(cell.text())
            text_w = max((max((metrics.horizontalAdvance(line)
                               for line in str(t).split("\n")), default=0)
                          for t in texts), default=0)
            widest = max(widest, text_w)
        header.setMinimumSectionSize(max(widest + pad, 120))
        table.verticalHeader().setDefaultSectionSize(46)
        table.setMinimumWidth(0)
        table.setMaximumWidth(16777215)
        table.setMinimumHeight(240)
        table.setMaximumHeight(16777215)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def _fill_class_metric_value(self, predictions: list[dict],
                                 classes: list[str], binary: bool,
                                 part: str) -> None:
        """Значение выбранной метрики для выбранного класса (2×2 «класс/прочее»)."""
        label = self.lbl_class_metric_value
        metric = self.cmb_class_metric.currentText()
        labels = [str(c) for c in (classes or [])]
        if binary or not labels:
            label.setText("")
            label.setToolTip("")
            return
        selected = self.cmb_confusion_class.currentText()
        index = labels.index(selected) if selected in labels else 0
        own = class_ovr_metrics(predictions, labels, index)
        value = own.get(metric)
        if value is None:
            text = f"{metric} = -"
        elif metric in CLASS_COUNT_METRICS:
            text = f"{metric} = {int(round(float(value)))}"
        else:
            text = f"{metric} = {float(value):.4f}"
        label.setText(text)
        stage = "тест" if part == "test" else "валидация"
        label.setToolTip(f"Класс «{labels[index]}», выборка: {stage}")

    def _fill_predictions(self, record: dict, classes: list[str],
                          binary: bool) -> None:
        """Вероятности по объектам: одна колонка для бинаря, все классы для мульти."""
        table = self.tbl_predictions
        rows = record.get("predictions") or []
        if not rows:
            self._reset_table(table)
            self.lbl_predictions.setVisible(False)
            return
        self.lbl_predictions.setVisible(True)
        labels = [str(c) for c in (classes or [])]
        if binary or not labels:
            _set_headers(table, ["Факт", "Прогноз", "Вероятность"])
            table.setRowCount(len(rows))
            for r, row in enumerate(rows):
                table.setItem(r, 0, QTableWidgetItem(str(row.get("y_true", ""))))
                table.setItem(r, 1, QTableWidgetItem(str(row.get("predicted", ""))))
                prob = row.get("probability")
                text = "-" if prob is None else f"{float(prob):.4f}"
                table.setItem(r, 2, QTableWidgetItem(text))
        else:
            _set_headers(table, ["Факт", "Прогноз",
                                 *[f"P({label})" for label in labels]])
            table.setRowCount(len(rows))
            for r, row in enumerate(rows):
                table.setItem(r, 0, QTableWidgetItem(str(row.get("y_true", ""))))
                table.setItem(r, 1, QTableWidgetItem(str(row.get("predicted", ""))))
                proba = row.get("proba") or []
                for c, label in enumerate(labels, start=2):
                    value = (float(proba[c - 2])
                             if c - 2 < len(proba) else None)
                    table.setItem(r, c, QTableWidgetItem(
                        "-" if value is None else f"{value:.4f}"))
        table.resizeColumnsToContents()
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(table.columnCount() - 1, QHeaderView.Stretch)
