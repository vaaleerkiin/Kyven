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
        self.solution_token = None
        self.refine_states = {}
        self.viewer_rows_compacted = False

    def makeUI(self):
        try:
            from PySide6 import QtCore, QtWidgets
        except ImportError:
            from PySide2 import QtCore, QtWidgets

        self.widget = QtWidgets.QWidget()
        self.viewer_rows_compacted = False
        layout = QtWidgets.QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        self.table = table = QtWidgets.QTableWidget(0, 8)
        table.setHorizontalHeaderLabels(["Name", "Ref X", "Ref Y", "Pattern", "Search", "Status", "Current X, Y", "Refine"])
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
        tips = ("Reference point name", "Horizontal position on the reference frame",
                "Vertical position on the reference frame", "Size of the image patch around the point",
                "Search window for classical tracking", "Whether this point has a solved track",
                "Position on the current frame", "Whether refinement is applied to this point")
        for column, tip in enumerate(tips):
            table.horizontalHeaderItem(column).setToolTip(tip)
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
        QtCore.QTimer.singleShot(0, self._find_viewer_rows)
        self.updateValue()
        return self.widget

    def _find_viewer_rows(self):
        # Keep the BBox knobs active in Nuke. Only their Properties widgets are redundant.
        panel = self.widget.parentWidget()
        while panel is not None and panel.objectName() != "KnobPanel":
            panel = panel.parentWidget()
        if panel is None:
            return
        labels = {}
        for child in panel.children():
            if child.metaObject().className() == "NodePanelLabelWidget":
                for label in child.children():
                    if hasattr(label, "text"):
                        labels[label.text()] = child
        for field in panel.children():
            match = re.fullmatch(r"point_box(\d+)", field.objectName())
            if not match:
                continue
            # Hiding this widget would also hide its interactive Viewer handle.
            field.setFixedSize(0, 0)
            label_text = f"Point {int(match[1]) + 1}"
            if label_text in labels:
                labels[label_text].setFixedSize(0, 0)
            self.viewer_rows_compacted = True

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
        if not self.viewer_rows_compacted:
            self._find_viewer_rows()
        try:
            points = tracking.point_definitions(self.node)
            tracked = [self.node[f"track{i}"].isAnimated() for i in range(len(points))]
            active = int(self.node["active_point"].value())
        except (ValueError, RuntimeError, NameError):
            return
        frame = nuke.frame()
        positions = [tracking._xy_at(self.node[f"track{i}"], frame) if solved else None
                     for i, solved in enumerate(tracked)]
        token = self.node["solution"].value()
        if token != self.solution_token:
            result = tracking._read_state(self.node, "solution", None) or {}
            disabled = tracking._disabled_refinements(self.node, result)
            self.refine_states = {int(row): int(row) not in disabled
                                  for row, layer in result.get("refinements", {}).items() if layer}
            self.solution_token = token
        signature = (points, tracked, active, self.refine_states, positions)
        if signature == self.snapshot:
            return
        if self.snapshot and signature[:4] == self.snapshot[:4]:
            blocked = self.table.blockSignals(True)
            try:
                for row, position in enumerate(positions):
                    if position != self.snapshot[4][row]:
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
            visible_rows = max(2, min(len(points), 12))
            self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height()
                                      + visible_rows * self.table.verticalHeader().defaultSectionSize()
                                      + self.table.horizontalScrollBar().sizeHint().height()
                                      + 2 * self.table.frameWidth())
            for row, (position, pattern, search) in enumerate(points):
                applied = self.refine_states.get(row)
                state = "Tracked" if tracked[row] else "Ready"
                values = (f"Point {row + 1}", *(f"{value:.2f}" for value in position),
                          *(f"{a:g} × {b:g}" for a, b in (pattern, search)), state,
                          ", ".join(f"{v:.2f}" for v in positions[row]) if tracked[row] else "-",
                          "Yes" if applied else "No")
                for column, value in enumerate(values):
                    item = self.item_class(value)
                    if column in (0, 5, 6, 7):
                        item.setFlags(item.flags() & ~self.editable)
                    if column == 7:
                        item.setToolTip("Refinement applied." if applied else
                                        "Saved refinement is switched off." if applied is False else
                                        "Run Refine Track on this point to create a refinement.")
                    else:
                        item.setToolTip(self.table.horizontalHeaderItem(column).toolTip())
                    if column in (1, 2):
                        item.setTextAlignment(self.numeric_alignment)
                    self.table.setItem(row, column, item)
                    item.setSelected(row in selected)
        finally:
            self.table.blockSignals(blocked)
