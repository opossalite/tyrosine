# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Charts over the generations of a lineage. Clicking one goes to that generation."""

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QToolTip, QWidget

from tyrosine_manager.theme import SERIES, blend, series


def ticks(low, high, count):
    """About `count` round numbers from `low` to `high`."""
    if not high > low:
        return [low]
    raw = (high - low) / max(1, count)
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw * 0.999)
    first = math.ceil(low / step - 1e-9)
    return [k * step for k in range(first, math.floor(high / step + 1e-9) + 1)]


class Chart(QWidget):
    """The axes, legend and pointer shared by both kinds of chart."""

    clicked = Signal(int)

    def __init__(self, title):
        super().__init__()
        self.title = title
        self.count = 0  # generations
        self.legend = []  # (name, colour slot, or None for grey)
        self.range = (0.0, 1.0)
        self.hover = None
        self.setMouseTracking(True)
        self.setMinimumHeight(150)

    def color(self, slot):
        surface = self.palette().base().color()
        if slot is None:
            return blend(self.palette().text().color(), surface, 0.35)
        return series(self.palette(), slot)

    def plot(self):
        """The rectangle inside the axes."""
        metrics = self.fontMetrics()
        left = 12 + max(metrics.horizontalAdvance(f"{t:g}") for t in self._ticks())
        top = 12 + metrics.height() * (1 + self._legend_rows()[1])
        return QRectF(left, top, max(1, self.width() - left - 14),
                      max(1, self.height() - top - metrics.height() - 10))

    def x(self, generation):
        plot = self.plot()
        return plot.left() + plot.width() * (generation / max(1, self.count - 1))

    def y(self, value):
        plot, (low, high) = self.plot(), self.range
        return plot.bottom() - plot.height() * (value - low) / ((high - low) or 1)

    def generation_at(self, x):
        plot = self.plot()
        nearest = round((x - plot.left()) / plot.width() * max(1, self.count - 1))
        return min(max(nearest, 0), self.count - 1)

    def _ticks(self):
        return ticks(*self.range, 4)

    def _legend_rows(self):
        """`([(x, row, name, slot)], number of rows)`."""
        metrics, places = self.fontMetrics(), []
        x, row = 10, 0
        for name, slot in self.legend:
            width = 34 + metrics.horizontalAdvance(name)
            if x > 10 and x + width > self.width():
                x, row = 10, row + 1
            places.append((x, row, name, slot))
            x += width
        return places, row + 1 if places else 0

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        surface, text = self.palette().base().color(), self.palette().text().color()
        quiet = blend(text, surface, 0.65)
        painter.fillRect(self.rect(), surface)
        height = self.fontMetrics().height()
        painter.setPen(text)
        painter.drawText(QPointF(10, height), self.title)
        for x, row, name, slot in self._legend_rows()[0]:
            middle = height * (1.6 + row) + 4
            painter.fillRect(QRectF(x, middle - 5, 10, 10), self.color(slot))
            painter.setPen(quiet)
            painter.drawText(QPointF(x + 15, middle + height * 0.3), name)
        if not self.count:
            return
        plot = self.plot()
        for t in self._ticks():
            y = self.y(t)
            painter.setPen(QPen(blend(text, surface, 0.12), 1))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(quiet)
            painter.drawText(QRectF(0, y - height / 2, plot.left() - 6, height),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{t:g}")
        for t in ticks(0, self.count - 1, max(2, plot.width() // 90)):
            if t == int(t):
                box = QRectF(self.x(t) - 40, plot.bottom() + 4, 80, height)
                box.moveRight(min(box.right(), self.width() + 40 - 14))
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, f"{int(t)}")
        self.draw(painter, surface)
        if self.hover is not None:
            painter.setPen(QPen(quiet, 1))
            x = self.x(self.hover)
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))

    def mouseMoveEvent(self, event):
        if self.count:
            self.hover = self.generation_at(event.position().x())
            QToolTip.showText(event.globalPosition().toPoint(),
                              self.describe(self.hover, event.position().y()), self)
            self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def mouseReleaseEvent(self, event):
        if self.count and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.generation_at(event.position().x()))


class LineChart(Chart):
    """One line for each of `lines`: `(name, values)`."""

    def show_lines(self, lines):
        self.lines = lines
        self.count = len(lines[0][1])
        self.legend = [(name, slot) for slot, (name, _) in enumerate(lines)]
        values = [v for _, line in lines for v in line] or [0.0]
        low, high = min(values), max(values)
        room = (high - low) * 0.05 or abs(high) * 0.05 or 1.0
        self.range = (low - room, high + room)
        self.update()

    def draw(self, painter, surface):
        for slot, (_, values) in reversed(list(enumerate(self.lines))):
            points = [QPointF(self.x(g), self.y(v)) for g, v in enumerate(values)]
            pen = QPen(self.color(slot), 2)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawPolyline(points)
            marked = [self.hover] if self.hover is not None else [0] if self.count == 1 else []
            for g in marked:
                painter.setPen(QPen(surface, 2))
                painter.setBrush(self.color(slot))
                painter.drawEllipse(points[g], 5, 5)
                painter.setBrush(Qt.BrushStyle.NoBrush)

    def describe(self, generation, y):
        values = "\n".join(f"{name}: {v[generation]:.6g}" for name, v in self.lines)
        return f"Generation {generation}\n{values}"


class StackChart(Chart):
    """Layers on top of each other: `(name, sizes by generation)`, the lowest first.

    There are only so many colours that can be told apart, so the layers that are largest
    overall get one each, and the others are grey. Pointing at any layer names it."""

    def show_layers(self, layers, others):
        self.layers = layers
        self.count = len(layers[0][1]) if layers else 0
        largest = sorted(range(len(layers)), key=lambda k: -sum(layers[k][1]))[:SERIES]
        self.slots = dict.fromkeys(range(len(layers)))
        self.slots.update({k: slot for slot, k in enumerate(sorted(largest))})
        self.legend = [(layers[k][0], self.slots[k]) for k in sorted(largest)]
        if len(layers) > SERIES:
            self.legend.append((others, None))
        tops = [sum(sizes[g] for _, sizes in layers) for g in range(self.count)]
        self.range = (0.0, float(max(tops, default=1)) or 1.0)
        self.update()

    def draw(self, painter, surface):
        base = [0.0] * self.count
        width = 0 if self.count > 1 else 20  # a single generation is a bar
        for k, (_, sizes) in enumerate(self.layers):
            top = [b + s for b, s in zip(base, sizes)]
            alive = [g for g, s in enumerate(sizes) if s > 0]
            if alive:
                # One generation more on each side: there the layer has no height.
                span = range(max(0, alive[0] - 1), min(self.count, alive[-1] + 2))
                upper = [QPointF(self.x(g), self.y(top[g])) for g in span]
                lower = [QPointF(self.x(g), self.y(base[g])) for g in span]
                if width:
                    upper.append(upper[0] + QPointF(width, 0))
                    lower.append(lower[0] + QPointF(width, 0))
                painter.setPen(QPen(surface, 1))
                painter.setBrush(self.color(self.slots[k]))
                painter.drawPolygon(QPolygonF(upper + lower[::-1]))
            base = top
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def describe(self, generation, y):
        base = 0.0
        for name, sizes in self.layers:
            base += sizes[generation]
            if sizes[generation] > 0 and self.y(base) <= y:
                return f"Generation {generation}\n{name}: {sizes[generation]:.4g}"
        alive = sum(1 for _, sizes in self.layers if sizes[generation] > 0)
        return f"Generation {generation}\n{alive} in total"
