# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Drawing a genome, and computing its network."""

import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from tyrosine_manager.theme import blend, is_dark

RADIUS = 14
_COLUMN = 130
_ROW = 48


def names(genome):
    """What each node is called, by ID."""
    found, outputs = {}, 0
    for node in genome["nodes"]:
        match node["kind"]:
            case "Bias":
                found[node["id"]] = "bias"
            case "Input":
                found[node["id"]] = f"in {node['id']}"
            case "Output":
                found[node["id"]] = f"out {outputs}"
                outputs += 1
            case _:
                found[node["id"]] = f"h{node['id']}"
    return found


def to_dot(genome):
    """The genome as text for Graphviz (`dot -Tsvg`). Positive weights are blue, negative ones
    red, and disabled connections grey and dashed."""
    shapes = {"Bias": "box", "Input": "box", "Output": "doublecircle", "Hidden": "circle"}
    name = names(genome)
    lines = ["digraph genome {", "  rankdir=LR;", '  node [fontname="Helvetica"];',
             '  edge [fontname="Helvetica", fontsize=10];']
    for node in genome["nodes"]:
        lines.append(f'  n{node["id"]} [label="{name[node["id"]]}", shape={shapes[node["kind"]]}];')
    for rank, kind in (("min", "Input"), ("max", "Output")):
        nodes = "".join(f" n{n['id']};" for n in genome["nodes"] if n["kind"] == kind)
        if nodes:
            lines.append(f"  {{ rank={rank};{nodes} }}")
    for c in genome["connections"]:
        color = "#999999" if not c["enabled"] else "#c04020" if c["weight"] < 0 else "#2060c0"
        lines.append(f'  n{c["source"]} -> n{c["target"]} [label="{c["weight"]:.3f}", '
                     f'color="{color}", fontcolor="{color}"'
                     f'{"" if c["enabled"] else ", style=dashed"}];')
    return "\n".join([*lines, "}"]) + "\n"


def _order(genome, connections):
    """The nodes in an order in which every connection points forward."""
    waiting = {n["id"]: 0 for n in genome["nodes"]}
    for c in connections:
        waiting[c["target"]] += 1
    outgoing = {}
    for c in connections:
        outgoing.setdefault(c["source"], []).append(c["target"])
    ready = [n for n, count in waiting.items() if count == 0]
    for node in ready:  # grows while it is read
        for target in outgoing.get(node, ()):
            waiting[target] -= 1
            if waiting[target] == 0:
                ready.append(target)
    if len(ready) != len(waiting):
        raise ValueError("the genome has a cycle")
    return ready


class Network:
    """Computes the outputs of a genome's network, like `Network::activate`."""

    def __init__(self, genome):
        kinds = {n["id"]: n["kind"] for n in genome["nodes"]}
        self.inputs = [n for n, kind in kinds.items() if kind == "Input"]
        self.outputs = [n for n, kind in kinds.items() if kind == "Output"]
        enabled = [c for c in genome["connections"] if c["enabled"]]
        incoming = {n: [] for n in kinds}
        for c in enabled:
            incoming[c["target"]].append((c["source"], c["weight"]))
        self._steps = [(n, incoming[n]) for n in _order(genome, enabled)
                       if kinds[n] in ("Hidden", "Output")]

    def activate(self, inputs):
        values = dict(zip(self.inputs, inputs, strict=True))
        values[0] = 1.0
        for node, links in self._steps:
            total = 0.0
            for source, weight in links:
                total += values[source] * weight
            values[node] = math.tanh(total)
        return [values[n] for n in self.outputs]


def layout(genome):
    """A place for every node: inputs in the first column, outputs in the last, and hidden
    nodes by how many steps they are from an input."""
    column = dict.fromkeys((n["id"] for n in genome["nodes"]), 0)
    kinds = {n["id"]: n["kind"] for n in genome["nodes"]}
    outgoing, neighbours = {}, {n: [] for n in kinds}
    for c in genome["connections"]:
        outgoing.setdefault(c["source"], []).append(c["target"])
        neighbours[c["target"]].append(c["source"])
        neighbours[c["source"]].append(c["target"])
    for node in _order(genome, genome["connections"]):
        if kinds[node] == "Hidden":
            column[node] = max(column[node], 1)
        for target in outgoing.get(node, ()):
            column[target] = max(column[target], column[node] + 1)
    last = max([1, *(c + 1 for n, c in column.items() if kinds[n] == "Hidden")])
    columns = {}
    for node, kind in kinds.items():
        if kind == "Output":
            column[node] = last
        columns.setdefault(column[node], []).append(node)

    places = {}

    def place(number):
        nodes = columns[number]
        for k, node in enumerate(nodes):
            places[node] = (number * _COLUMN, (k - (len(nodes) - 1) / 2) * _ROW)

    for number in sorted(columns):
        place(number)
    # Move hidden nodes near what they connect to, so fewer lines cross.
    for _ in range(4):
        for number in sorted(columns):
            if 0 < number < last:
                columns[number].sort(key=lambda n: (
                    sum(places[m][1] for m in neighbours[n]) / max(1, len(neighbours[n])), n))
                place(number)
    return places


class NetworkView(QGraphicsView):
    """A drawing of a genome. Blue connections are positive, red ones negative, and thicker
    ones stronger; disabled ones are thin and dashed. Point at one for its weight."""

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.connections = {}  # drawn connections by innovation number
        self._zoomed = False

    def show_genome(self, genome):
        scene = self.scene()
        scene.clear()
        self.connections = {}
        places, name = layout(genome), names(genome)
        text = self.palette().text().color()
        surface = self.palette().base().color()
        dark = is_dark(self.palette())
        positive = QColor("#338ced" if dark else "#257de0")
        negative = QColor("#eb6263" if dark else "#ec4647")
        strongest = max((abs(c["weight"]) for c in genome["connections"]), default=0) or 1
        for c in genome["connections"]:
            (x1, y1), (x2, y2) = places[c["source"]], places[c["target"]]
            path = QPainterPath()
            path.moveTo(x1, y1)
            # Bent when it passes over a column, so it does not run through the nodes there.
            bend = _ROW * 0.6 if x2 - x1 > _COLUMN * 1.5 else 0
            path.cubicTo(x1 + (x2 - x1) / 3, y1 - bend, x2 - (x2 - x1) / 3, y2 - bend, x2, y2)
            if c["enabled"]:
                pen = QPen(positive if c["weight"] >= 0 else negative,
                           1 + 4 * abs(c["weight"]) / strongest)
            else:
                pen = QPen(blend(text, surface, 0.3), 1, Qt.PenStyle.DashLine)
            pen.setCosmetic(False)
            item = scene.addPath(path, pen)
            item.setZValue(1 if c["enabled"] else 0)
            item.setToolTip(f"{name[c['source']]} → {name[c['target']]}\nweight {c['weight']:.4f}"
                            f"{'' if c['enabled'] else ', disabled'}\n"
                            f"innovation {c['innovation']}")
            self.connections[c["innovation"]] = item
        for node in genome["nodes"]:
            x, y = places[node["id"]]
            box = QRectF(x - RADIUS, y - RADIUS, 2 * RADIUS, 2 * RADIUS)
            pen, brush = QPen(text, 1.5), QBrush(surface)
            hidden = node["kind"] == "Hidden"
            shape = (scene.addEllipse(box, pen, brush) if hidden or node["kind"] == "Output"
                     else scene.addRect(box, pen, brush))
            shape.setZValue(2)
            shape.setToolTip(name[node["id"]])
            label = scene.addSimpleText(name[node["id"]])
            label.setBrush(text)
            label.setZValue(3)
            size = label.boundingRect()
            if hidden:
                label.setScale(min(1.0, (2 * RADIUS - 6) / size.width()))
                size = label.mapRectToParent(size).translated(-label.pos())
                label.setPos(x - size.width() / 2, y - size.height() / 2)
            elif node["kind"] == "Output":
                label.setPos(x + RADIUS + 6, y - size.height() / 2)
            else:
                label.setPos(x - RADIUS - 6 - size.width(), y - size.height() / 2)
        scene.setSceneRect(scene.itemsBoundingRect().adjusted(-20, -20, 20, 20))
        self._zoomed = False
        self._fit()

    def _fit(self):
        self.resetTransform()
        room = self.viewport().rect()
        whole = self.sceneRect()
        if not whole.isEmpty():
            scale = min(room.width() / whole.width(), room.height() / whole.height(), 1.5)
            self.scale(scale, scale)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._zoomed:
            self._fit()

    def wheelEvent(self, event):
        self._zoomed = True
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        self.scale(factor, factor)
