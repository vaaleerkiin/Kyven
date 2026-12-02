"""Native-styled point list hosted in Nuke's node properties."""
from __future__ import annotations

import math
import re

import nuke

from . import tracking_node as tracking


class PointEditor:
    def __init__(self):
        self.node = nuke.thisNode()
        self.widget = None
        self.snapshot = None

    def makeUI(self):
        try:
            from PySide6 import QtCore, QtWidgets
        except ImportError:
            from PySide2 import QtCore, QtWidgets

        self.widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 3, 0, 3)
        layout.setSpacing(5)
        self.table = table = QtWidgets.QTableWidget(0, 7)
        table.setHorizontalHeaderLabels(["Name", "Ref X", "Ref Y", "Pattern", "Search", "Status", "Current X, Y"])
        table.verticalHeader().show()
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        table.setAlternatingRowColors(True)
        table.setShowGrid(True)
        table.verticalHeader().setDefaultSectionSize(table.fontMetrics().height() + 6)
        header = table.horizontalHeader()
        header.setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header.setStretchLastSection(True)
        self.numeric_alignment = QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
        layout.addWidget(table)
        bar = QtWidgets.QHBoxLayout()
        for label, tip, action in (
            ("Add Point", "Add a reference point.", self.add),
            ("Delete Selected", "Remove the points and their solved tracks.", self.delete),
            ("Clear Track", "Remove the selected tracks and keep the reference points.", self.clear),
        ):
            button = QtWidgets.QPushButton(label)
            button.setToolTip(tip)
            button.clicked.connect(action)
            bar.addWidget(button)
        bar.addStretch(1)
        layout.addLayout(bar)
        self.item_class, self.editable = QtWidgets.QTableWidgetItem, QtCore.Qt.ItemIsEditable
        table.itemChanged.connect(self.edit)
        table.itemSelectionChanged.connect(self.select)
        timer = QtCore.QTimer(self.widget)
        timer.timeout.connect(self.updateValue)
        timer.start(400)
        self.updateValue()
        return self.widget

    def _checked(self, callback):
        try:
            with tracking.parent_graph(self.node):
                callback()
        except (ValueError, RuntimeError) as exc:
            self.node["status"].setValue(str(exc))
        self.snapshot = None
        self.updateValue()

    def rows(self):
        return sorted({index.row() for index in self.table.selectedIndexes()})

    def add(self):
        self._checked(lambda: tracking.add_list_point(self.node))

    def delete(self):
        self._checked(lambda: tracking.change_list_points(self.node, self.rows(), delete_points=True))

    def clear(self):
        self._checked(lambda: tracking.change_list_points(self.node, self.rows()))

    def select(self):
        rows = self.rows()
        if rows:
            focus = self.table.currentRow()
            self._checked(lambda: tracking.set_preview_point(
                self.node, focus if focus in rows else rows[0]))

    def edit(self, item):
        row, column = item.row(), item.column()

        def apply():
            points = tracking.point_definitions(self.node)
            point, pattern, search = map(list, points[row])
            if column in (1, 2):
                value = float(item.text())
                if not math.isfinite(value):
                    raise ValueError("Enter a finite point coordinate.")
                point[column - 1] = value
            elif column in (3, 4):
                parts = re.split(r"\s*[x×]\s*", item.text().strip())
                sizes = list(map(float, parts))
                if len(sizes) == 1:
                    sizes *= 2
                if len(sizes) != 2 or any(not math.isfinite(value) or value < 5 for value in sizes):
                    raise ValueError("Enter a size such as 21 × 21, at least 5 pixels per side.")
                if column == 3:
                    pattern = sizes
                else:
                    search = sizes
            else:
                return
            points[row] = (point, pattern, search)
            tracking.replace_points(self.node, points)
            tracking.change_list_points(self.node, [row])

        self._checked(apply)

    def updateValue(self):
        if self.widget is None:
            return
        try:
            points = tracking.point_definitions(self.node)
            tracked = [self.node[f"track{i}"].isAnimated() for i in range(len(points))]
            active = int(self.node["active_point"].value())
        except (ValueError, RuntimeError, NameError):
            return
        frame = nuke.frame()
        positions = [tracking._xy_at(self.node[f"track{i}"], frame) if solved else None
                     for i, solved in enumerate(tracked)]
        signature = (points, tracked, active, positions)
        if signature == self.snapshot:
            return
        if self.snapshot and signature[:3] == self.snapshot[:3]:
            blocked = self.table.blockSignals(True)
            try:
                for row, position in enumerate(positions):
                    if position != self.snapshot[3][row]:
                        self.table.item(row, 6).setText(", ".join(f"{v:.2f}" for v in position))
            finally:
                self.table.blockSignals(blocked)
            self.snapshot = signature
            return
        if (self.snapshot is not None and points != self.snapshot[0] and points
                and tracking._guide(self.node) is not None):
            try:
                tracking.set_preview_point(self.node, max(0, min(len(points) - 1, active)))
            except (ValueError, RuntimeError, NameError):
                return
        self.snapshot = signature
        selected = self.rows()
        if len(selected) <= 1:
            selected = [active] if 0 <= active < len(points) else []
        blocked = self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(points))
            visible_rows = max(6, min(len(points), 12))
            self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height()
                                      + visible_rows * self.table.verticalHeader().defaultSectionSize()
                                      + self.table.horizontalScrollBar().sizeHint().height()
                                      + 2 * self.table.frameWidth())
            for row, (position, pattern, search) in enumerate(points):
                state = "Tracked" if tracked[row] else "Ready"
                values = (f"Point {row + 1}", *(f"{value:.2f}" for value in position),
                          *(f"{a:g} × {b:g}" for a, b in (pattern, search)), state,
                          ", ".join(f"{v:.2f}" for v in positions[row]) if tracked[row] else "-")
                for column, value in enumerate(values):
                    item = self.item_class(value)
                    if column in (0, 5, 6):
                        item.setFlags(item.flags() & ~self.editable)
                    if column in (1, 2):
                        item.setTextAlignment(self.numeric_alignment)
                    self.table.setItem(row, column, item)
                    item.setSelected(row in selected)
        finally:
            self.table.blockSignals(blocked)
