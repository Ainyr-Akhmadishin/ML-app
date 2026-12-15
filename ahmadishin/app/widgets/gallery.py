from __future__ import annotations

from PyQt5.QtCore import QRect, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPixmap
from PyQt5.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
                             QSlider, QVBoxLayout, QWidget)


class PlotView(QWidget):
    """Холст: показывает PNG, никогда не искажая его пропорции."""

    # Размер полезной площади изменился - можно перерисовать график.
    resized = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._message = ""
        self._fill = False
        self._pad = 10
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAutoFillBackground(False)

    def set_fill(self, fill: bool, pad: int = 0) -> None:
        """Режим «на всю площадь».

        Картинка НЕ растягивается: пропорции PNG совпадают с пропорциями
        контейнера (их задаёт PlotGallery.fit_inches), а painter.drawPixmap
        с KeepAspectRatio лишь убирает дробный пиксель. Если контейнер
        изменился, галерея перерисует график заново под новый размер.
        """
        self._fill = bool(fill)
        self._pad = max(0, int(pad)) if fill else 10
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.resized.emit()

    def fill_size(self) -> QSize:
        """Полезная площадь под картинку с учётом рамки и отступа."""
        rect = self.rect().adjusted(1, 1, -1, -1)
        inner = rect.adjusted(self._pad, self._pad,
                              -self._pad, -self._pad)
        return inner.size() if inner.width() > 0 and inner.height() > 0 \
            else rect.size()

    def set_data(self, data: bytes | None) -> None:
        if not data:
            self._pixmap = None
        else:
            pixmap = QPixmap()
            pixmap.loadFromData(data, "PNG")
            self._pixmap = None if pixmap.isNull() else pixmap
        self.update()

    def clear(self) -> None:
        self._pixmap = None
        self._message = ""
        self.update()

    def set_message(self, text: str) -> None:
        self._message = text or ""
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#ffffff"))
        painter.drawRoundedRect(rect, 10, 10)

        if self._pixmap is None:
            self._draw_grid(painter, rect)
            painter.setPen(QColor("#dbe3f2"))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(rect, 10, 10)
            if self._message:
                painter.setPen(QColor("#7b8aa5"))
                font = painter.font()
                font.setPointSize(max(10, font.pointSize()))
                painter.setFont(font)
                painter.drawText(rect.adjusted(16, 16, -16, -16),
                                 Qt.AlignCenter | Qt.TextWordWrap, self._message)
            return

        target = rect.adjusted(self._pad, self._pad,
                               -self._pad, -self._pad)
        if target.width() <= 0 or target.height() <= 0:
            target = rect
        # Никогда не растягиваем картинку на всю площадь: пропорции PNG
        # совпадают с контейнером (см. fit_inches), а KeepAspectRatio лишь
        # убирает субпиксельный зазор. Искажений текста/осей при этом нет.
        scaled = self._pixmap.scaled(target.size(), Qt.KeepAspectRatio,
                                     Qt.SmoothTransformation)
        x = target.x() + (target.width() - scaled.width()) // 2
        y = target.y() + (target.height() - scaled.height()) // 2
        painter.drawPixmap(QRect(x, y, scaled.width(), scaled.height()), scaled)

    @staticmethod
    def _draw_grid(painter: QPainter, rect: QRect) -> None:
        painter.save()
        painter.setClipRect(rect.adjusted(2, 2, -2, -2))
        painter.setPen(QColor("#eef3fb"))
        step = 32
        x = rect.left() + step
        while x < rect.right():
            painter.drawLine(x, rect.top(), x, rect.bottom())
            x += step
        y = rect.top() + step
        while y < rect.bottom():
            painter.drawLine(rect.left(), y, rect.right(), y)
            y += step
        painter.restore()


class PlotGallery(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self._items: list[tuple[bytes, str]] = []
        self._index = 0
        self._single = False

        box = QVBoxLayout(self)
        self._box = box

        self.caption = QLabel("")
        self.caption.setObjectName("hint")
        self.caption.setWordWrap(True)
        self.caption.setVisible(False)
        box.addWidget(self.caption)

        self.view = PlotView()
        box.addWidget(self.view, 1)

        self.controls = QWidget()
        row = QHBoxLayout(self.controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        self.prev = QPushButton("‹")
        self.prev.setObjectName("step")
        self.prev.setFixedSize(30, 26)
        self.prev.setToolTip("Предыдущий график")

        self.next = QPushButton("›")
        self.next.setObjectName("step")
        self.next.setFixedSize(30, 26)
        self.next.setToolTip("Следующий график")

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)

        self.counter = QLabel("0 / 0")
        self.counter.setMinimumWidth(60)
        self.counter.setAlignment(Qt.AlignCenter)

        self.prev.clicked.connect(self.show_prev)
        self.next.clicked.connect(self.show_next)
        self.slider.valueChanged.connect(self._on_slider)

        row.addWidget(self.prev)
        row.addWidget(self.slider, 1)
        row.addWidget(self.next)
        row.addWidget(self.counter)

        box.addWidget(self.controls)
        self.controls.setVisible(False)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._apply_mode(False)
        self._update_view()

    def _apply_mode(self, single: bool) -> None:
        """Одиночный график занимает всю карточку, пакет - с полями и слайдером."""
        self._single = bool(single)
        if single:
            self._box.setContentsMargins(6, 6, 6, 6)
            self._box.setSpacing(0)
        else:
            self._box.setContentsMargins(12, 10, 12, 10)
            self._box.setSpacing(8)
        self.view.set_fill(single, 0 if single else 10)

    def fit_inches(self, minimum: tuple[float, float] = (1.6, 1.2)) -> tuple[float, float]:
        """Размер фигуры в дюймах ровно под фактический холст.

        PNG рендерится в этих дюймах при dpi=100 (см. plots.FILL_DPI),
        поэтому картинка совпадает с контейнером пиксель в пиксель:
        ни пустых полей, ни растяжения, ни искажённого текста.
        """
        size = self.view.fill_size()
        width = max(minimum[0], size.width() / 100.0)
        height = max(minimum[1], size.height() / 100.0)
        return width, height

    def show_single(self, data: bytes, title: str = "") -> None:
        """Один график: без слайдера, кнопок и счётчика."""
        self._apply_mode(True)
        self._items = [(data, title)] if data else []
        self._index = 0
        self._update_view()

    def show_batch(self, pairs: list[tuple[bytes, str]]) -> None:
        """Пакет графиков: включаются слайдер и счётчик."""
        self._apply_mode(False)
        self._items = [(data, title) for data, title in pairs if data]
        self._index = 0
        self._update_view()

    def clear(self) -> None:
        self._items = []
        self._index = 0
        self.slider.setMaximum(0)
        self._update_view()

    def show_message(self, text: str) -> None:
        """Заглушка вместо пустого графика."""
        self._items = []
        self._index = 0
        self.slider.setMaximum(0)
        self.controls.setVisible(False)
        self.caption.setText(text)
        self.caption.setVisible(False)
        self._apply_mode(True)
        self.view.set_message(text)

    def show_prev(self) -> None:
        if self._index > 0:
            self.slider.setValue(self._index - 1)

    def show_next(self) -> None:
        if self._index < len(self._items) - 1:
            self.slider.setValue(self._index + 1)

    def _on_slider(self, value: int) -> None:
        self._index = int(value)
        self._update_view()

    def _update_view(self) -> None:
        total = len(self._items)

        self.caption.clear()
        self.caption.setVisible(False)

        if total == 0:
            self.controls.setVisible(False)
            self.view.clear()
            return

        self.view.set_message("")
        self._index = max(0, min(self._index, total - 1))
        data, title = self._items[self._index]

        batch = total > 1
        self.controls.setVisible(batch)
        self.caption.setVisible(batch)
        if batch:
            self.caption.setText(title)
            self.counter.setText(f"{self._index + 1} / {total}")
            self.slider.blockSignals(True)
            self.slider.setMaximum(total - 1)
            self.slider.setValue(self._index)
            self.slider.blockSignals(False)
            self.prev.setEnabled(self._index > 0)
            self.next.setEnabled(self._index < total - 1)

        self.view.set_data(data)