# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Table cells that hold links, and what else the tables share."""

from PySide6.QtCore import QEvent, QModelIndex, Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem

LINKS = Qt.ItemDataRole.UserRole + 1  # a list of (text, target) to show as links
INDIVIDUAL = Qt.ItemDataRole.UserRole + 2  # the ID of the individual in this row

NO_PARENT = QModelIndex()
SEPARATOR = ", "


def number(value):
    return "" if value is None else f"{value:.6g}"


def parent_ids(individual):
    """An individual's parents: none, one, or two with the fitter one first."""
    parents = individual["parents"]
    if parents == "None":
        return []
    return [parents["One"]] if "One" in parents else list(parents["Two"])


class LinkDelegate(QStyledItemDelegate):
    """Draws the LINKS of a cell as links, and reports a click on one."""

    clicked = Signal(object)

    def paint(self, painter, option, index):
        links = index.data(LINKS)
        if not links:
            super().paint(painter, option, index)
            return
        option = QStyleOptionViewItem(option)
        self.initStyleOption(option, index)
        option.text = ""
        style = option.widget.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, option, painter, option.widget)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        role = QPalette.ColorRole.HighlightedText if selected else QPalette.ColorRole.Link
        painter.save()
        painter.setPen(option.palette.color(role))
        font = option.font
        font.setUnderline(True)
        painter.setFont(font)
        for (text, _), rect in zip(links, self._places(option, links)):
            painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        painter.restore()

    def editorEvent(self, event, model, option, index):
        if (event.type() == QEvent.Type.MouseButtonRelease
                and event.button() == Qt.MouseButton.LeftButton):
            target = self.link_at(option, index, event.position().toPoint())
            if target:
                self.clicked.emit(target)
                return True
        return super().editorEvent(event, model, option, index)

    def link_at(self, option, index, point):
        links = index.data(LINKS) or []
        for (_, target), rect in zip(links, self._places(option, links)):
            if rect.contains(point):
                return target
        return None

    @staticmethod
    def _places(option, links):
        margin = option.widget.style().pixelMetric(
            QStyle.PixelMetric.PM_FocusFrameHMargin, None, option.widget) + 1
        x = option.rect.left() + margin
        places = []
        for text, _ in links:
            width = option.fontMetrics.horizontalAdvance(text)
            rect = option.rect.adjusted(0, 0, 0, 0)
            rect.setLeft(x)
            rect.setWidth(width + 1)
            places.append(rect)
            x += width + option.fontMetrics.horizontalAdvance(SEPARATOR)
        return places
