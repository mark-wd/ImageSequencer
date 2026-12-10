"""Reusable custom action bar primitives for Image Sequencer UI."""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QHBoxLayout, QSizePolicy, QWidget


class ReplicableActionBar(QFrame):
    """A reusable three-zone action bar shell.

    The bar exposes left / center / right content regions so screens can reuse the
    same visual structure without rebuilding spacer logic each time.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self._root_layout = QHBoxLayout(self)
        self._root_layout.setContentsMargins(0, 0, 0, 0)
        self._root_layout.setSpacing(0)

        self._left_container = QWidget(self)
        self._left_container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._left_layout = QHBoxLayout(self._left_container)
        self._left_layout.setContentsMargins(0, 0, 0, 0)
        self._left_layout.setSpacing(8)

        self._center_container = QWidget(self)
        self._center_container.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self._center_layout = QHBoxLayout(self._center_container)
        self._center_layout.setContentsMargins(0, 0, 0, 0)
        self._center_layout.setSpacing(8)

        self._right_container = QWidget(self)
        self._right_container.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self._right_layout = QHBoxLayout(self._right_container)
        self._right_layout.setContentsMargins(0, 0, 0, 0)
        self._right_layout.setSpacing(8)

        self._root_layout.addWidget(self._left_container)
        self._root_layout.addStretch(1)
        self._root_layout.addWidget(self._center_container)
        self._root_layout.addStretch(1)
        self._root_layout.addWidget(self._right_container)

    def add_left_widget(self, widget: QWidget) -> None:
        self._left_layout.addWidget(widget)

    def add_center_widget(self, widget: QWidget) -> None:
        self._center_layout.addWidget(widget)

    def add_right_widget(self, widget: QWidget) -> None:
        self._right_layout.addWidget(widget)
