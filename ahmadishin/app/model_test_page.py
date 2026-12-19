from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QCursor
from PyQt5.QtWidgets import (
    QComboBox, QFrame, QLabel, QLineEdit, QMessageBox, QPushButton, QWidget
)

from .widgets.hint import hide_html_hint, show_html_hint
from .core.ml import (
    format_formula, formula_html, linear_formula, predict_with_artifact,
    restrict_artifact
)
from .ui_loader import load_ui


class ModelTestPage(QWidget):
    def __init__(self, state, on_home):
        super().__init__()
        load_ui("model_test_page", self)
        self.state = state
        self.on_home = on_home
        self._artifact: dict | None = None
        self._record: dict | None = None
        self._formula: dict | None = None
        self._inputs: dict[str, QWidget] = {}
        self._threshold = 0.5

        for card in (self.modelCard, self.formulaCard, self.factorsCard):
            card.setObjectName("card")
            card.style().unpolish(card)
            card.style().polish(card)

        self.lbl_title.setStyleSheet("color: #12203c; font-weight: 700; font-size: 15px;")
        self.lbl_hint.setStyleSheet("color: #64748b;")
        self.lbl_model_info.setStyleSheet("color: #64748b;")
        self.lbl_formula_title.setObjectName("section")
        self.lbl_formula.setStyleSheet(
            "color: #12203c; font-family: Consolas, 'Courier New', monospace;"
            " background: transparent;")
        for widget in (getattr(self, "formulaHost", None),
                       getattr(self, "formulaScroll", None)):
            if widget is not None:
                widget.setStyleSheet("background: transparent;")
        if hasattr(self, "formulaScroll"):
            self.formulaScroll.setFrameShape(QFrame.NoFrame)
            self.formulaScroll.setHorizontalScrollBarPolicy(
                Qt.ScrollBarAsNeeded)
        self.lbl_formula.setTextFormat(Qt.RichText)
        self.lbl_formula.setTextInteractionFlags(
            Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse)
        self.lbl_formula.linkHovered.connect(self._on_formula_link_hovered)
        self._formula_tooltips: dict[str, str] = {}
        self.lbl_factors_title.setObjectName("section")
        self.lbl_factors_empty.setObjectName("hint")
        self.lbl_result.setStyleSheet("color: #12203c; font-weight: 700;")

        self.btn_back.setObjectName("ghost")
        self.btn_back.setStyleSheet(
            "QPushButton { background: #ffffff; color: #1d4ed8;"
            " border: 1px solid #bfdbfe; border-radius: 8px;"
            " padding: 6px 14px; font-weight: 600; }"
            "QPushButton:hover { background: #dbeafe; }"
        )
        self.btn_back.clicked.connect(self.on_home)

        self.btn_predict.setObjectName("nav")
        self.btn_predict.clicked.connect(self._predict)
        self.cmb_model.currentIndexChanged.connect(self._on_model_changed)

    def refresh(self) -> None:
        db = self.state.db
        models = db.list_all_models() if hasattr(db, "list_all_models") else []
        combo = self.cmb_model
        current = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        for record in models:
            suffix = "" if record.get("has_blob") else "  (нет данных для предсказания)"
            task = record.get("task_type") or "?"
            name = str(record.get("name") or f"Модель {record['id']}")

            label = name if task in name else f"{name} — {task}"
            target = str(record.get("target") or "").strip()
            if target and target not in label:
                label = f"{label} · цель: {target}"
            combo.addItem(f"{label}  [#{record['id']}]" + suffix,
                          record["id"])
        if current is not None:
            idx = combo.findData(current)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        combo.blockSignals(False)
        self._on_model_changed()

    def _on_model_changed(self, *_args) -> None:
        self._clear_inputs()
        self.lbl_result.setText("")
        model_id = self.cmb_model.currentData()
        if model_id is None:
            self._artifact = None
            self._record = None
            self._formula = None
            self._formula_tooltips = {}
            self.lbl_model_info.setText("")
            self.lbl_formula.setText(
                "Выберите модель - здесь появится формула с весами факторов.")
            self._show_empty("Выберите модель - здесь появятся поля для ввода факторов.")
            self.btn_predict.setEnabled(False)
            return

        db = self.state.db
        record = db.load_model(model_id) or {}
        self._record = record
        artifact = db.load_model_blob(model_id) if hasattr(db, "load_model_blob") else None

        if not artifact:
            self.lbl_model_info.setText(
                f"Модель «{record.get('name', model_id)}»: {record.get('model_type', '')}. "
                "Для неё не сохранены параметры предсказания (модель обучена до "
                "появления этой формы или сохранена без BLOB). Переобучите и "
                "сохраните модель заново.")
            self._formula = None
            self._formula_tooltips = {}
            self.lbl_formula.setText("Формула недоступна для этой модели.")
            self._show_empty("Предсказание для этой модели недоступно.")
            self.btn_predict.setEnabled(False)
            return

        params = record.get("params") or {}
        saved = params.get("used_factors") or params.get("factors") or []
        artifact = restrict_artifact(artifact, saved)
        self._artifact = artifact
        task = artifact.get("task", "Регрессия")
        factors = list(artifact.get("used_factors") or artifact.get("factors") or [])
        target = artifact.get("target", "")
        self._threshold = float(record.get("threshold", 0.5) or 0.5)
        self.lbl_model_info.setText(
            f"Тип задачи: {task}. Цель: «{target or '-'}». "
            f"Факторов: {len(factors)}. Алгоритм: {artifact.get('algo', '-')}. "
            f"Кодирование: {artifact.get('encoder', '-')}.")
        self._formula = linear_formula(artifact)
        self._set_formula(self._formula)
        self._build_inputs(artifact)
        self.btn_predict.setEnabled(bool(factors))

    def _set_formula(self, info: dict, features: dict | None = None) -> None:
        try:
            html, tooltips = formula_html(info, features=features)
        except Exception:
            html, tooltips = format_formula(info, features=features), {}
        self._formula_tooltips = tooltips
        self.lbl_formula.setText(html)

    def _on_formula_link_hovered(self, href: str) -> None:
        if not href:
            hide_html_hint(self)
            return
        tooltip = self._formula_tooltips.get(href)
        if tooltip:
            show_html_hint(self, self.lbl_formula, QCursor.pos(), tooltip)
        else:
            hide_html_hint(self)

    def _clear_inputs(self) -> None:
        layout = self.factorsHostLayout
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._inputs = {}

    def _show_empty(self, text: str) -> None:
        label = QLabel(text)
        label.setObjectName("hint")
        label.setWordWrap(True)
        self.factorsHostLayout.addWidget(label)
        self.factorsHostLayout.addStretch(1)

    def _build_inputs(self, artifact: dict) -> None:
        self._clear_inputs()
        factors = list(artifact.get("factors") or [])
        categorical = set(artifact.get("categorical") or [])
        categories = artifact.get("categories") or {}
        encoders = artifact.get("encoders") or {}
        tops = artifact.get("tops") or {}

        for name in factors:
            row = QWidget()
            row_layout = self._make_row(row)
            label = QLabel(str(name))
            label.setMinimumWidth(220)
            row_layout.addWidget(label)

            is_cat = name in categorical
            enc = encoders.get(name, artifact.get("encoder", "One-Hot"))
            if is_cat and enc in ("Ordinal", "Бинарное") and categories.get(name):
                widget = QComboBox()
                widget.addItem("", "")
                for value in categories[name]:
                    widget.addItem(str(value), str(value))
                widget.setMinimumWidth(260)
            elif is_cat and enc == "One-Hot" and tops.get(name):
                widget = QComboBox()
                widget.setEditable(True)
                widget.addItem("", "")
                for value in tops[name]:
                    widget.addItem(str(value), str(value))
                widget.setMinimumWidth(260)
            else:
                widget = QLineEdit()
                widget.setMinimumWidth(260)
                widget.setPlaceholderText("категория" if is_cat else "число")
            self._inputs[name] = widget
            row_layout.addWidget(widget)
            row_layout.addStretch(1)
            self.factorsHostLayout.addWidget(row)

        self.factorsHostLayout.addStretch(1)

    @staticmethod
    def _make_row(widget: QWidget):
        from PyQt5.QtWidgets import QHBoxLayout
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        return layout

    def _collect_values(self) -> dict | None:
        values: dict = {}
        for name, widget in self._inputs.items():
            if isinstance(widget, QComboBox):
                if widget.isEditable():
                    values[name] = widget.currentText().strip()
                else:
                    data = widget.currentData()
                    values[name] = "" if data is None else str(data).strip()
            else:
                values[name] = widget.text().strip()
        return values

    def _predict(self) -> None:
        if not self._artifact:
            return
        values = self._collect_values()
        artifact = self._artifact
        try:
            from PyQt5.QtWidgets import QApplication
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
            try:
                outcome = predict_with_artifact(
                    artifact, values,
                    threshold=self._threshold if artifact.get("task") == "Классификация" else None)
            finally:
                QApplication.restoreOverrideCursor()
        except Exception as exc:
            QMessageBox.warning(self, "Тестирование модели",
                                f"Не удалось получить предсказание: {exc}")
            return

        task = artifact.get("task", "Регрессия")
        value = outcome.get("value")
        if task == "Классификация":
            probability = outcome.get("probability")
            classes = [str(c) for c in (artifact.get("classes") or [])]
            text = f"Предсказанный класс: {value}"
            if probability is not None:
                proba = outcome.get("proba") or []
                if value in classes and len(proba) == len(classes):
                    prob = float(proba[classes.index(value)])
                elif len(classes) >= 2 and bool(artifact.get("binary", True)) \
                        and value == classes[0]:
                    prob = 1.0 - float(probability)
                else:
                    prob = float(probability)
                text += (f"  (вероятность класса {prob:.3f}, "
                         f"порог {self._threshold:.3f})")
        else:
            text = f"Предсказанное значение цели: {float(value):.4f}"
        self.lbl_result.setText(text)

        if self._formula and self._formula.get("applicable"):
            self._set_formula(self._formula, features=outcome.get("features"))
