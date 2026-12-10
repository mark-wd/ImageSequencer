"""Main window for the Image Sequencer workflow."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlparse

import shiboken6
from PySide6.QtCore import QEvent, QRect, QSize, QStandardPaths, Qt, QThread, QTimer, QUrl
from PySide6.QtGui import (
    QAction,
    QColor,
    QCursor,
    QFontMetrics,
    QIcon,
    QImage,
    QImageReader,
    QPainter,
    QPalette,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QListView,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ..core.app_paths import rollback_dir as app_rollback_dir
from ..core.background_jobs import (
    AutomaticSortingWorker,
    BulkDuplicateScanWorker,
    DuplicateScanWorker,
    FolderLoadResult,
    FolderLoadWorker,
    MovePlanWorker,
    RenameExecutionWorker,
    SetAnalysisWorker,
    TrashPathsWorker,
)
from ..core.config_manager import config
from ..core.duplicate_match_modes import DEDUPE_MATCH_MODE_THRESHOLDS
from ..core.models import BulkDedupeOptions, ImageItem, SetAnalysisOptions
from ..core.services.base_name_guesser import guess_base_name
from ..core.services.rename_planner import build_rename_plan, validate_rename_plan
from .dialogs import (
    AboutDialog,
    AutomaticSortingDialog,
    AutomaticSortingResultsDialog,
    BulkDedupeDialog,
    BulkDedupeResultsDialog,
    RenamePreviewDialog,
    SetAnalysisDialog,
    SetAnalysisResultsDialog,
    SetConsolidationDialog,
    SettingsDialog,
)
from .action_bar import ReplicableActionBar
from .strings import text
from .thumbnails import ThumbnailLoader
from .typography import em_width, font_for_role
from .tooltips import TOOLTIPS


ITEM_KIND_ROLE = int(Qt.ItemDataRole.UserRole) + 1
ITEM_KIND_IMAGE = "image"
ITEM_KIND_VIDEO = "video"
PreviewContext = Literal["available", "sequence"]
# Linear size of the previous/next previews relative to the selected image as displayed:
# their height is capped at this fraction of its height, their area at the square of it.
SIDE_PREVIEW_SCALE = 0.7
# Toolbar progress text for worker phases that report a current/total pair.
PHASE_PROGRESS_TEMPLATES = {
    "automatic_sorting_features": "Appearance • {current}/{total}",
    "automatic_sorting_comparisons": "Grouping • {current}/{total}",
    "automatic_sorting_finalizing": "Finalizing groups • {current}/{total}",
    "features": "Signatures • {current}/{total}",
    "comparisons": "Comparing • {current}/{total}",
    "bulk_features": "Signatures • {current}/{total}",
    "bulk_comparisons": "Comparing • {current}/{total}",
    "set_analysis_features": "Signatures • {current}/{total}",
    "set_analysis_comparisons": "Comparing • {current}/{total}",
    "trash": "Trash • {current}/{total}",
    "move": "Consolidating • {current}/{total}",
    "rename_phase_1": "Rename 1/2 • {current}/{total}",
    "rename_phase_2": "Rename 2/2 • {current}/{total}",
}


class StrictReorderListWidget(QListWidget):
    """QListWidget that enforces index-based internal reordering when enabled."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._strict_reorder_enabled = False
        self._drag_active = False
        self._edge_autoscroll_timer = QTimer(self)
        self._edge_autoscroll_timer.setSingleShot(False)
        self._edge_autoscroll_timer.setInterval(20)
        self._edge_autoscroll_timer.timeout.connect(self._perform_edge_autoscroll)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.viewport().installEventFilter(self)
        self.setDropIndicatorShown(True)

    def set_strict_reorder_enabled(self, enabled: bool) -> None:
        self._strict_reorder_enabled = bool(enabled)
        self.setSelectionRectVisible(not self._strict_reorder_enabled)

    def startDrag(self, supportedActions) -> None:  # type: ignore[override]
        if self._strict_reorder_enabled:
            self._drag_active = True
            self._edge_autoscroll_timer.start()

        try:
            super().startDrag(supportedActions)
        finally:
            self._stop_drag_assist()

    def eventFilter(self, watched, event) -> bool:  # type: ignore[override]
        if watched is self.viewport() and self._drag_active and event.type() == QEvent.Type.Wheel:
            self._apply_wheel_scroll_during_drag(event)
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        source = event.source()
        if self._strict_reorder_enabled and isinstance(source, QListWidget):
            event.setDropAction(Qt.DropAction.MoveAction)
            self._drag_active = True
            if not self._edge_autoscroll_timer.isActive():
                self._edge_autoscroll_timer.start()
            event.accept()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # type: ignore[override]
        source = event.source()
        if self._strict_reorder_enabled and isinstance(source, QListWidget):
            event.setDropAction(Qt.DropAction.MoveAction)
            self._drag_active = True
            event.accept()
            if not self._edge_autoscroll_timer.isActive():
                self._edge_autoscroll_timer.start()
            return
        super().dragMoveEvent(event)

    def dragLeaveEvent(self, event) -> None:  # type: ignore[override]
        self._stop_drag_assist()
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # type: ignore[override]
        source = event.source()
        if isinstance(source, QListWidget) and source is not self:
            handled = self._handle_external_list_drop(source, event)
            self._stop_drag_assist()
            if handled:
                return
            super().dropEvent(event)
            return

        if not self._strict_reorder_enabled or source is not self:
            super().dropEvent(event)
            self._stop_drag_assist()
            return

        before_count = self.count()
        if before_count == 0:
            super().dropEvent(event)
            return

        before_items = [self.item(row) for row in range(before_count)]
        before_order_keys = [
            str(item.data(Qt.ItemDataRole.UserRole))
            for item in before_items
            if item is not None and item.data(Qt.ItemDataRole.UserRole) is not None
        ]

        selected_rows = sorted({idx.row() for idx in self.selectedIndexes()})
        selected_keys_in_order = [
            str(before_items[row].data(Qt.ItemDataRole.UserRole))
            for row in selected_rows
            if 0 <= row < len(before_items)
            and before_items[row] is not None
            and before_items[row].data(Qt.ItemDataRole.UserRole) is not None
        ]
        selected_keys = set(selected_keys_in_order)

        if not selected_keys_in_order:
            super().dropEvent(event)
            return

        target_row = self._strict_target_row_from_position(event.position().toPoint())
        shift_before_target = sum(1 for row in selected_rows if row < target_row)
        insert_row = max(0, min(target_row - shift_before_target, before_count - len(selected_rows)))

        remaining_keys = [key for key in before_order_keys if key not in selected_keys]
        expected_order = (
            remaining_keys[:insert_row]
            + selected_keys_in_order
            + remaining_keys[insert_row:]
        )

        current_item = self.currentItem()
        current_key = (
            str(current_item.data(Qt.ItemDataRole.UserRole))
            if current_item is not None and current_item.data(Qt.ItemDataRole.UserRole) is not None
            else None
        )

        # Let Qt perform the internal move first, then canonicalize by visual grid order.
        super().dropEvent(event)

        if self.count() == 0:
            return

        if self.count() != before_count:
            # Defensive: internal move should never change item count.
            self.viewport().update()
            return

        current_items_by_key: dict[str, QListWidgetItem] = {}
        for row in range(self.count()):
            item = self.item(row)
            if item is None:
                continue
            key = item.data(Qt.ItemDataRole.UserRole)
            if key is None:
                continue
            key_str = str(key)
            if key_str not in current_items_by_key:
                current_items_by_key[key_str] = item

        if len(current_items_by_key) != len(expected_order):
            self.viewport().update()
            return

        for row in range(self.count() - 1, -1, -1):
            self.takeItem(row)

        for key in expected_order:
            item = current_items_by_key.get(key)
            if item is not None:
                self.addItem(item)

        self.clearSelection()
        current_row = -1
        for row in range(self.count()):
            item = self.item(row)
            if item is None:
                continue
            key = item.data(Qt.ItemDataRole.UserRole)
            if key is not None and str(key) in selected_keys:
                item.setSelected(True)
            if current_key is not None and key is not None and str(key) == current_key and current_row < 0:
                current_row = row

        if current_row >= 0:
            self.setCurrentRow(current_row)

        self._stop_drag_assist()

    def _handle_external_list_drop(self, source: QListWidget, event) -> bool:
        # Only image items are transferable into Sequence; video items remain browse-only.
        selected_rows = sorted({idx.row() for idx in source.selectedIndexes()})
        if not selected_rows:
            current_row = source.currentRow()
            if current_row >= 0:
                selected_rows = [current_row]

        if not selected_rows:
            return False

        movable_rows: list[int] = []
        for row in selected_rows:
            source_item = source.item(row)
            if source_item is None:
                continue
            if str(source_item.data(ITEM_KIND_ROLE) or ITEM_KIND_IMAGE) == ITEM_KIND_VIDEO:
                continue
            movable_rows.append(row)

        if not movable_rows:
            event.ignore()
            return True

        moved_items: list[QListWidgetItem] = []
        for offset, row in enumerate(movable_rows):
            item = source.takeItem(row - offset)
            if item is not None:
                moved_items.append(item)

        if not moved_items:
            return False

        target_row = self._strict_target_row_from_position(event.position().toPoint())
        target_row = max(0, min(target_row, self.count()))

        inserted_rows: list[int] = []
        for offset, item in enumerate(moved_items):
            row = target_row + offset
            self.insertItem(row, item)
            self._apply_item_view_hints(item)
            inserted_rows.append(row)

        self.clearSelection()
        for row in inserted_rows:
            inserted = self.item(row)
            if inserted is not None:
                inserted.setSelected(True)
        if inserted_rows:
            self.setCurrentRow(inserted_rows[0])

        event.setDropAction(Qt.DropAction.MoveAction)
        event.accept()
        self.viewport().update()
        return True

    def _apply_item_view_hints(self, item: QListWidgetItem) -> None:
        item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter)
        grid_size = self.gridSize()
        if grid_size.width() > 0 and grid_size.height() > 0:
            item.setSizeHint(grid_size)

    def _stop_drag_assist(self) -> None:
        self._drag_active = False
        self._edge_autoscroll_timer.stop()

    def _perform_edge_autoscroll(self) -> None:
        if not self._drag_active:
            self._edge_autoscroll_timer.stop()
            return

        viewport = self.viewport()
        rect = viewport.rect()
        if rect.isEmpty():
            return

        pos = viewport.mapFromGlobal(QCursor.pos())
        edge_margin = max(24, min(64, min(rect.width(), rect.height()) // 6))

        dx = 0
        dy = 0

        if pos.y() < edge_margin:
            dy = -self._edge_scroll_step(edge_margin - pos.y(), edge_margin)
        elif pos.y() > rect.height() - edge_margin:
            dy = self._edge_scroll_step(pos.y() - (rect.height() - edge_margin), edge_margin)

        if pos.x() < edge_margin:
            dx = -self._edge_scroll_step(edge_margin - pos.x(), edge_margin)
        elif pos.x() > rect.width() - edge_margin:
            dx = self._edge_scroll_step(pos.x() - (rect.width() - edge_margin), edge_margin)

        if dy != 0:
            vbar = self.verticalScrollBar()
            vbar.setValue(vbar.value() + dy)

        if dx != 0:
            hbar = self.horizontalScrollBar()
            hbar.setValue(hbar.value() + dx)

    def _edge_scroll_step(self, distance_to_edge: int, margin: int) -> int:
        if margin <= 0:
            return 0
        clamped = max(0, min(distance_to_edge, margin))
        ratio = clamped / margin
        return max(2, int((ratio**1.35) * 36))

    def _apply_wheel_scroll_during_drag(self, event) -> None:
        delta = event.angleDelta()

        def _steps(raw_delta: int) -> int:
            if raw_delta == 0:
                return 0
            steps = int(raw_delta / 120)
            if steps == 0:
                return 1 if raw_delta > 0 else -1
            return steps

        y_steps = _steps(delta.y())
        x_steps = _steps(delta.x())

        vbar = self.verticalScrollBar()
        hbar = self.horizontalScrollBar()
        v_step_px = max(20, vbar.singleStep())
        h_step_px = max(20, hbar.singleStep())

        if y_steps != 0:
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                hbar.setValue(hbar.value() - (y_steps * h_step_px * 2))
            else:
                vbar.setValue(vbar.value() - (y_steps * v_step_px * 2))

        if x_steps != 0:
            hbar.setValue(hbar.value() - (x_steps * h_step_px * 2))

    def _strict_target_row_from_position(self, pos) -> int:
        if self.count() == 0:
            return 0
        return self._strict_icon_target_row_from_position(pos)

    def _strict_icon_target_row_from_position(self, pos) -> int:
        # Resolve thumbnail-grid drops to a single canonical insertion index.
        count = self.count()
        if count == 0:
            return 0

        index = self.indexAt(pos)
        if index.isValid():
            row = index.row()
            rect = self.visualRect(index)

            corner_margin = max(10, min(20, min(rect.width(), rect.height()) // 5))
            top_corner_band = rect.top() - corner_margin <= pos.y() <= rect.top() + corner_margin
            left_corner_band = rect.left() - corner_margin <= pos.x() <= rect.left() + corner_margin
            right_corner_band = rect.right() - corner_margin <= pos.x() <= rect.right() + corner_margin

            if top_corner_band and (left_corner_band or right_corner_band):
                return row
            if pos.x() <= rect.left() + corner_margin:
                return row

            return row + (1 if pos.x() >= rect.center().x() else 0)

        entries = []
        for row in range(count):
            item = self.item(row)
            if item is None:
                continue
            rect = self.visualItemRect(item)
            if rect.isNull():
                continue
            entries.append((row, rect))

        if not entries:
            return 0

        row_tolerance = max(8, self.spacing() + 2)
        entries.sort(key=lambda e: (e[1].top(), e[1].left(), e[0]))

        grouped_rows: list[list[tuple[int, QRect]]] = []
        current_group: list[tuple[int, QRect]] = []
        current_top = None

        for row, rect in entries:
            if current_top is None or abs(rect.top() - current_top) <= row_tolerance:
                current_group.append((row, rect))
                current_top = rect.top() if current_top is None else current_top
            else:
                grouped_rows.append(current_group)
                current_group = [(row, rect)]
                current_top = rect.top()
        if current_group:
            grouped_rows.append(current_group)

        for group in grouped_rows:
            group.sort(key=lambda e: (e[1].left(), e[0]))
            for idx in range(len(group) - 1):
                left_row, left_rect = group[idx]
                right_row, right_rect = group[idx + 1]
                gap_left = left_rect.right()
                gap_right = right_rect.left()
                if gap_right <= gap_left:
                    continue

                gap_top = min(left_rect.top(), right_rect.top()) - row_tolerance
                gap_bottom = max(left_rect.bottom(), right_rect.bottom()) + row_tolerance
                if gap_left <= pos.x() <= gap_right and gap_top <= pos.y() <= gap_bottom:
                    return right_row

        halo_margin = max(10, self.spacing() + 4)
        best_candidate: tuple[int, QRect] | None = None
        best_distance: int | None = None

        for row, rect in entries:
            expanded = rect.adjusted(-halo_margin, -halo_margin, halo_margin, halo_margin)
            if not expanded.contains(pos):
                continue

            dx = abs(pos.x() - rect.center().x())
            dy = abs(pos.y() - rect.center().y())
            distance = dx + dy
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_candidate = (row, rect)

        if best_candidate is not None:
            row, rect = best_candidate
            if pos.y() <= rect.top() + halo_margin:
                return row
            if pos.x() <= rect.left() + halo_margin:
                return row
            return row + (1 if pos.x() >= rect.center().x() else 0)

        first_top = min(rect.top() for _, rect in entries)
        if pos.y() < first_top:
            return 0

        return count


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(text("WINDOW_TITLE"))
        self.setAcceptDrops(True)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        width = int(config.get("ui.window.width", 1280))
        height = int(config.get("ui.window.height", 860))
        self.resize(width, height)

        self.current_folder: Path | None = None
        self._last_loaded_folder: Path | None = None
        self._preview_context: PreviewContext | None = None
        self._preview_context_index: int | None = None
        self._preview_source_path: Path | None = None
        self._preview_original_pixmap: QPixmap | None = None
        self._preview_prev_pixmap: QPixmap | None = None
        self._preview_next_pixmap: QPixmap | None = None
        self._preview_image_dimensions: tuple[int, int] | None = None
        self._thumbnail_size_mode = "small"
        self._thumb_cache: OrderedDict[tuple[str, int, int], QIcon] = OrderedDict()
        self._thumb_cache_limit = 4000
        self._thumbnail_refresh_timer = QTimer(self)
        self._thumbnail_refresh_timer.setSingleShot(True)
        self._thumbnail_refresh_timer.setInterval(90)
        self._thumbnail_refresh_timer.timeout.connect(self._refresh_thumbnail_layouts)
        # List models signal once per row; one refresh per event-loop turn keeps bulk moves
        # from rescanning both lists for every row.
        self._button_state_refresh_timer = QTimer(self)
        self._button_state_refresh_timer.setSingleShot(True)
        self._button_state_refresh_timer.setInterval(0)
        self._button_state_refresh_timer.timeout.connect(self._refresh_button_states)
        self._discovery_rank: dict[str, int] = {}
        self._video_icon_cache: dict[tuple[int, int], QIcon] = {}
        self._placeholder_icon_cache: dict[tuple[int, int], QIcon] = {}
        # Image items by path, so a finished thumbnail finds the item that shows it.
        self._image_items_by_path: dict[str, QListWidgetItem] = {}
        self._thumbnail_loader = ThumbnailLoader()
        self._thumbnail_loader.loaded.connect(self._on_thumbnail_loaded)
        self.destroyed.connect(self._thumbnail_loader.shutdown)
        self._show_video_files = bool(config.get("ui.file_lists.show_video_files", False))
        self._is_loading_folder = False
        self._last_loading_ui_pump = 0.0
        self._active_thread: QThread | None = None
        self._active_worker = None
        self._pending_sequence_restore: list[str] | None = None
        self._pending_discovered_dedupe_scan_result = None
        self._pending_automatic_sorting_result = None
        self._pending_bulk_dedupe_scan_result = None
        self._pending_set_analysis_result = None
        self._pending_job_completion_action = None
        self._last_applied_base_name_guess: str | None = None

        self._build_menu_and_toolbar()
        self._build_layout()
        self._build_status_bar()
        self._apply_typography()
        self._wire_events()
        self._refresh_button_states()

    def eventFilter(self, watched, event) -> bool:  # type: ignore[override]
        if not isinstance(watched, QWidget):
            return super().eventFilter(watched, event)

        if watched is not self and not self.isAncestorOf(watched):
            return super().eventFilter(watched, event)

        event_type = event.type()
        if event_type == QEvent.Type.DragEnter:
            if self._accept_folder_drag_event(event):
                return True
        elif event_type == QEvent.Type.DragMove:
            if self._accept_folder_drag_event(event):
                return True
        elif event_type == QEvent.Type.Drop:
            if self._handle_folder_drop_event(event):
                return True
        elif (
            hasattr(self, "available_list")
            and watched is self.available_list.viewport()
            and event_type == QEvent.Type.Resize
        ):
            self._refresh_empty_states()

        return super().eventFilter(watched, event)

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        if self._accept_folder_drag_event(event):
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._accept_folder_drag_event(event):
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:  # type: ignore[override]
        if self._handle_folder_drop_event(event):
            return
        super().dropEvent(event)

    def _accept_folder_drag_event(self, event) -> bool:
        mime_data = event.mimeData()
        if not self._can_accept_folder_drop(mime_data):
            return False
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        return True

    def _handle_folder_drop_event(self, event) -> bool:
        mime_data = event.mimeData()
        handled = self._handle_folder_drop_from_mime_data(mime_data)
        if handled:
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return True

        if mime_data is not None and mime_data.hasUrls():
            event.ignore()
            return True
        return False

    def _can_accept_folder_drop(self, mime_data) -> bool:
        return self._first_dropped_folder_from_mime_data(mime_data) is not None

    def _handle_folder_drop_from_mime_data(self, mime_data) -> bool:
        if mime_data is None or not mime_data.hasUrls():
            return False

        folder = self._first_dropped_folder_from_mime_data(mime_data)
        if folder is None:
            self.statusBar().showMessage(text("STATUS_DROP_IGNORED_NO_FOLDER"), 5000)
            return False

        self.load_folder(folder)
        self.statusBar().showMessage(
            text("STATUS_DROPPED_FOLDER_LOADED").format(folder=str(folder)),
            5000,
        )
        return True

    def _first_dropped_folder_from_mime_data(self, mime_data) -> Path | None:
        if mime_data is None or not mime_data.hasUrls():
            return None

        for url in mime_data.urls():
            path = self._path_from_url(url)
            if path is None:
                continue
            if path.exists() and path.is_dir():
                return path
        return None

    def _path_from_url(self, url: QUrl) -> Path | None:
        # Qt may supply either a local path or a file:// URL depending on source/platform.
        local_file = str(url.toLocalFile() or "").strip()
        if local_file:
            return Path(local_file)

        raw = str(url.toString() or "").strip()
        if not raw:
            return None

        parsed = urlparse(raw)
        if parsed.scheme.lower() != "file":
            return None

        decoded_path = unquote(parsed.path or "")
        if os.name == "nt" and len(decoded_path) >= 3 and decoded_path[0] == "/" and decoded_path[2] == ":":
            decoded_path = decoded_path[1:]
        if not decoded_path:
            return None
        return Path(decoded_path)

    def _build_menu_and_toolbar(self) -> None:
        file_menu = self.menuBar().addMenu(text("MENU_FILE"))
        self._apply_menu_text_sizing(file_menu)

        self.open_action = QAction(text("ACTION_OPEN_FOLDER"), self)
        self.open_action.setShortcut("Ctrl+O")
        self.open_action.triggered.connect(self.open_folder_dialog)
        file_menu.addAction(self.open_action)

        self.settings_action = QAction(text("ACTION_SETTINGS"), self)
        self.settings_action.triggered.connect(self.open_settings_dialog)
        file_menu.addAction(self.settings_action)

        self.about_action = self.menuBar().addAction(text("MENU_ABOUT"))
        self.about_action.triggered.connect(self.open_about_dialog)

        file_menu.addSeparator()
        exit_action = QAction(text("ACTION_EXIT"), self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        toolbar = QToolBar(text("TOOLBAR_MAIN"), self)
        self.addToolBar(Qt.ToolBarArea.BottomToolBarArea, toolbar)

        self.command_bar = ReplicableActionBar(toolbar)
        toolbar.addWidget(self.command_bar)

        self.toolbar_loading_area = QWidget()
        self.toolbar_loading_area.setObjectName("toolbarLoadingArea")
        self.toolbar_loading_area.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        toolbar_loading_area_layout = QHBoxLayout(self.toolbar_loading_area)
        toolbar_loading_area_layout.setContentsMargins(0, 0, 0, 0)
        toolbar_loading_area_layout.setSpacing(8)

        self.toolbar_loading_chip = QFrame()
        self.toolbar_loading_chip.setObjectName("toolbarLoadingChip")
        self.toolbar_loading_chip.setFrameShape(QFrame.Shape.NoFrame)
        self.toolbar_loading_chip.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        self.toolbar_loading_chip.setMinimumWidth(360)
        toolbar_loading_layout = QVBoxLayout(self.toolbar_loading_chip)
        toolbar_loading_layout.setContentsMargins(8, 5, 8, 5)
        toolbar_loading_layout.setSpacing(3)

        toolbar_loading_body = QWidget()
        toolbar_loading_body_layout = QVBoxLayout(toolbar_loading_body)
        toolbar_loading_body_layout.setContentsMargins(0, 0, 0, 0)
        toolbar_loading_body_layout.setSpacing(4)

        self.toolbar_loading_detail_label = QLabel("")
        self.toolbar_loading_detail_label.setObjectName("toolbarLoadingDetail")
        self.toolbar_loading_detail_label.setWordWrap(False)
        self.toolbar_loading_detail_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self.toolbar_loading_progress = QProgressBar()
        self.toolbar_loading_progress.setObjectName("toolbarLoadingProgress")
        self.toolbar_loading_progress.setFixedHeight(4)
        self.toolbar_loading_progress.setTextVisible(False)
        self.toolbar_loading_progress.setRange(0, 100)
        self.toolbar_loading_progress.setValue(0)

        toolbar_loading_body_layout.addWidget(self.toolbar_loading_detail_label)
        toolbar_loading_body_layout.addWidget(self.toolbar_loading_progress)

        toolbar_loading_layout.addWidget(toolbar_loading_body)

        self.cancel_job_btn = QPushButton(text("BUTTON_CANCEL"))
        self.cancel_job_btn.setObjectName("toolbarCancelButton")
        self.cancel_job_btn.setToolTip(TOOLTIPS["CANCEL_ACTIVE_JOB"])
        self.cancel_job_btn.clicked.connect(self.cancel_active_job)
        self.cancel_job_btn.setEnabled(False)

        toolbar_loading_area_layout.addWidget(self.toolbar_loading_chip, 1)
        toolbar_loading_area_layout.addWidget(self.cancel_job_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        self.command_bar.add_left_widget(self.toolbar_loading_area)

        self.thumbnail_size_small_btn = QPushButton(text("BUTTON_THUMBNAIL_SMALL"))
        self.thumbnail_size_small_btn.setCheckable(True)
        self.thumbnail_size_small_btn.setToolTip(TOOLTIPS["THUMBNAIL_SIZE_SMALL"])

        self.thumbnail_size_big_btn = QPushButton(text("BUTTON_THUMBNAIL_BIG"))
        self.thumbnail_size_big_btn.setCheckable(True)
        self.thumbnail_size_big_btn.setToolTip(TOOLTIPS["THUMBNAIL_SIZE_BIG"])

        self.show_video_files_btn = QCheckBox(text("BUTTON_SHOW_VIDEO_FILES"))
        self.show_video_files_btn.setToolTip(TOOLTIPS["SHOW_VIDEO_FILES"])

        self.discover_subfolders_btn = QCheckBox(text("BUTTON_DISCOVER_SUBFOLDERS"))
        self.discover_subfolders_btn.setToolTip(TOOLTIPS["DISCOVER_SUBFOLDERS"])

        self.guess_base_name_btn = QCheckBox(text("BUTTON_GUESS_BASE_NAME"))
        self.guess_base_name_btn.setToolTip(TOOLTIPS["GUESS_BASE_NAME"])
        self.guess_base_name_btn.setChecked(bool(config.get("naming.guess_base_name", False)))

        self.thumbnail_size_btn_group = QButtonGroup(self)
        self.thumbnail_size_btn_group.setExclusive(True)
        self.thumbnail_size_btn_group.addButton(self.thumbnail_size_small_btn)
        self.thumbnail_size_btn_group.addButton(self.thumbnail_size_big_btn)

        btn_style = (
            "QPushButton { padding: 4px 12px; font-weight: 600; border: 1px solid #888; border-radius: 6px; }"
            "QPushButton:checked { background: #2d6cdf; color: white; border-color: #2d6cdf; }"
        )
        self.thumbnail_size_small_btn.setStyleSheet(btn_style)
        self.thumbnail_size_big_btn.setStyleSheet(btn_style)

        self.toolbar_file_controls = QWidget()
        toolbar_file_controls_layout = QHBoxLayout(self.toolbar_file_controls)
        toolbar_file_controls_layout.setContentsMargins(0, 0, 0, 0)
        toolbar_file_controls_layout.setSpacing(8)
        toolbar_file_controls_layout.addWidget(self.thumbnail_size_small_btn)
        toolbar_file_controls_layout.addWidget(self.thumbnail_size_big_btn)
        toolbar_file_controls_layout.addSpacing(10)
        toolbar_file_controls_layout.addWidget(self.show_video_files_btn)
        toolbar_file_controls_layout.addWidget(self.discover_subfolders_btn)
        toolbar_file_controls_layout.addWidget(self.guess_base_name_btn)
        self.command_bar.add_center_widget(self.toolbar_file_controls)

        self.open_folder_btn = QPushButton(text("BUTTON_OPEN_FOLDER"))
        self.open_folder_btn.setToolTip(TOOLTIPS["OPEN_FOLDER"])
        self.open_folder_btn.setMinimumHeight(34)
        self.open_folder_btn.setStyleSheet("QPushButton { padding: 4px 12px; }")
        self.open_folder_btn.clicked.connect(self.open_folder_dialog)
        self.command_bar.add_right_widget(self.open_folder_btn)

        self.automatic_sorting_btn = QPushButton(text("BUTTON_AUTOMATIC_SORTING"))
        self.automatic_sorting_btn.setToolTip(TOOLTIPS["AUTOMATIC_SORTING"])
        self.automatic_sorting_btn.clicked.connect(self.open_automatic_sorting_dialog)
        self.command_bar.add_right_widget(self.automatic_sorting_btn)

        self.bulk_dedupe_btn = QPushButton(text("BUTTON_BULK_DEDUPE"))
        self.bulk_dedupe_btn.setToolTip(TOOLTIPS["BULK_DEDUPE"])
        self.bulk_dedupe_btn.clicked.connect(self.open_bulk_dedupe_dialog)
        self.command_bar.add_right_widget(self.bulk_dedupe_btn)

        self.set_analysis_btn = QPushButton(text("BUTTON_SET_ANALYSIS"))
        self.set_analysis_btn.setToolTip(TOOLTIPS["SET_ANALYSIS"])
        self.set_analysis_btn.clicked.connect(self.open_set_analysis_dialog)
        self.command_bar.add_right_widget(self.set_analysis_btn)

        self.settings_btn = QPushButton(text("BUTTON_SETTINGS"))
        self.settings_btn.setToolTip(TOOLTIPS["SETTINGS"])
        self.settings_btn.clicked.connect(self.open_settings_dialog)
        self.command_bar.add_right_widget(self.settings_btn)

    def _apply_menu_text_sizing(self, *menus: QMenu) -> None:
        menu_bar = self.menuBar()
        menu_font = font_for_role(menu_bar.font(), "menu")
        menu_bar.setFont(menu_font)
        menu_bar.setStyleSheet("")

        for menu in menus:
            self._apply_popup_menu_style(menu, menu_font)

    def _apply_popup_menu_style(self, menu: QMenu, menu_font) -> None:
        menu.setFont(menu_font)
        menu.setStyleSheet("")

    def _build_layout(self) -> None:
        root = QWidget(self)
        root_layout = QVBoxLayout(root)

        main_splitter = QSplitter(Qt.Orientation.Vertical)
        root_layout.addWidget(main_splitter)

        top_widget = QWidget()
        top_layout = QHBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)

        top_splitter = QSplitter(Qt.Orientation.Horizontal)
        top_layout.addWidget(top_splitter)

        naming_widget = QWidget()
        naming_widget_layout = QVBoxLayout(naming_widget)
        naming_widget_layout.setContentsMargins(0, 0, 0, 0)

        self.naming_group = QGroupBox(text("GROUP_NAMING"))
        naming_layout = QFormLayout(self.naming_group)

        self.base_name_input = QLineEdit(str(config.get("naming.default_base_name", "Image")))
        self.base_name_input.setToolTip(TOOLTIPS["BASE_NAME"])

        self.start_spin = QSpinBox()
        self.start_spin.setRange(1, 999999)
        self.start_spin.setValue(int(config.get("naming.start_from", 1)))
        self.start_spin.setToolTip(TOOLTIPS["START_FROM"])

        self.increment_spin = QSpinBox()
        self.increment_spin.setRange(1, 999999)
        self.increment_spin.setValue(int(config.get("naming.increment", 1)))
        self.increment_spin.setToolTip(TOOLTIPS["INCREMENT"])

        self.zeros_spin = QSpinBox()
        self.zeros_spin.setRange(1, 8)
        self.zeros_spin.setValue(int(config.get("naming.leading_zeros", 3)))
        self.zeros_spin.setToolTip(TOOLTIPS["LEADING_ZEROS"])

        self.separator_input = QLineEdit(str(config.get("naming.separator", " ")))
        self.separator_input.setToolTip(TOOLTIPS["SEPARATOR"])

        naming_layout.addRow(text("LABEL_BASE_NAME"), self.base_name_input)
        naming_layout.addRow(text("LABEL_START_FROM"), self.start_spin)
        naming_layout.addRow(text("LABEL_INCREMENT"), self.increment_spin)
        naming_layout.addRow(text("LABEL_LEADING_ZEROS"), self.zeros_spin)
        naming_layout.addRow(text("LABEL_SEPARATOR"), self.separator_input)

        self.actions_group = QGroupBox(text("GROUP_ACTIONS"))
        actions_layout = QVBoxLayout(self.actions_group)
        self.preview_btn = QPushButton(text("BUTTON_PREVIEW_PLAN"))
        self.preview_btn.setToolTip(TOOLTIPS["PREVIEW_PLAN"])
        self.execute_btn = QPushButton(text("BUTTON_EXECUTE_RENAME"))
        self.execute_btn.setToolTip(TOOLTIPS["EXECUTE_RENAME"])
        actions_layout.addWidget(self.preview_btn)
        actions_layout.addWidget(self.execute_btn)

        naming_widget_layout.addWidget(self.naming_group)
        naming_widget_layout.addWidget(self.actions_group)
        naming_widget_layout.addStretch(1)

        preview_widget = QWidget()
        preview_layout = QVBoxLayout(preview_widget)

        self.preview_frame = QFrame()
        self.preview_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.preview_frame_layout = QVBoxLayout(self.preview_frame)
        self.preview_frame_layout.setContentsMargins(8, 8, 8, 8)
        self.preview_frame_layout.setSpacing(6)

        self.preview_strip = QWidget()
        self.preview_strip_layout = QHBoxLayout(self.preview_strip)
        self.preview_strip_layout.setContentsMargins(0, 0, 0, 0)
        self.preview_strip_layout.setSpacing(8)

        self.preview_prev_label = QLabel("")
        self.preview_prev_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_prev_label.setStyleSheet(
            "QLabel { background: #101010; color: #bbb; border: 1px solid #333; }"
        )

        self.preview_image_label = QLabel(text("PREVIEW_SELECT_IMAGE"))
        self.preview_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_image_label.setMinimumSize(300, 220)
        self.preview_image_label.setStyleSheet(
            "QLabel { background: #111; color: #ddd; border: 1px solid #444; }"
        )
        self.preview_image_label.setScaledContents(False)

        self.preview_next_label = QLabel("")
        self.preview_next_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_next_label.setStyleSheet(
            "QLabel { background: #101010; color: #bbb; border: 1px solid #333; }"
        )

        self.preview_meta_label = QLabel(text("PREVIEW_NONE_SELECTED"))
        self.preview_meta_label.setWordWrap(False)
        self.preview_meta_label.setStyleSheet("color: #9aa3ad;")

        # A pixmap label's minimum size defaults to its pixmap. The side previews are sized
        # to fit their panels, so they must not hold the panels open in return.
        for side_label in (self.preview_prev_label, self.preview_next_label):
            side_label.setMinimumSize(1, 1)

        self.preview_strip_layout.addWidget(self.preview_prev_label, 1)
        self.preview_strip_layout.addWidget(self.preview_image_label, 2)
        self.preview_strip_layout.addWidget(self.preview_next_label, 1)

        self.preview_frame_layout.addWidget(self.preview_strip, 1)
        self.preview_frame_layout.addWidget(self.preview_meta_label)
        preview_layout.addWidget(self.preview_frame)

        top_splitter.addWidget(naming_widget)
        top_splitter.addWidget(preview_widget)
        top_splitter.setSizes([420, 900])

        bottom_widget = QWidget()
        bottom_layout = QVBoxLayout(bottom_widget)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(2)

        file_splitter = QSplitter(Qt.Orientation.Horizontal)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(4)
        self.discovered_label = QLabel(text("LABEL_DISCOVERED_IMAGES").format(count=0))
        left_layout.addWidget(self.discovered_label)

        self.available_list = QListWidget()
        self.available_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.available_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.available_list.setToolTip(TOOLTIPS["AVAILABLE_LIST"])
        self.available_list.viewport().installEventFilter(self)
        left_layout.addWidget(self.available_list)

        self.available_empty_overlay = QLabel(
            text("PLACEHOLDER_DROP_FOLDERS"),
            self.available_list.viewport(),
        )
        self.available_empty_overlay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.available_empty_overlay.setWordWrap(True)
        self.available_empty_overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.available_empty_overlay.hide()

        self.add_selected_btn = QPushButton(text("BUTTON_ADD_SELECTED"))
        self.add_selected_btn.setToolTip(TOOLTIPS["ADD_SELECTED"])
        self.add_all_btn = QPushButton(text("BUTTON_ADD_ALL"))
        self.add_all_btn.setToolTip(TOOLTIPS["ADD_ALL"])
        self.deduplicate_btn = QPushButton(text("BUTTON_DEDUPLICATE_DISCOVERED"))
        self.deduplicate_btn.setToolTip(TOOLTIPS["DEDUPLICATE_DISCOVERED"])
        add_row = QHBoxLayout()
        add_row.addWidget(self.add_selected_btn)
        add_row.addWidget(self.add_all_btn)
        add_row.addWidget(self.deduplicate_btn)
        left_layout.addLayout(add_row)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)
        self.sequence_label = QLabel(text("LABEL_SEQUENCE_ORDER").format(count=0))
        right_layout.addWidget(self.sequence_label)

        self.sequence_list = StrictReorderListWidget()
        self.sequence_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.sequence_list.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self.sequence_list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.sequence_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.sequence_list.setToolTip(TOOLTIPS["SEQUENCE_LIST"])
        right_layout.addWidget(self.sequence_list)

        actions_row = QHBoxLayout()
        self.remove_selected_btn = QPushButton(text("BUTTON_REMOVE_SELECTED"))
        self.remove_selected_btn.setToolTip(TOOLTIPS["REMOVE_SELECTED"])
        self.move_up_btn = QPushButton(text("BUTTON_MOVE_BEFORE"))
        self.move_up_btn.setToolTip(TOOLTIPS["MOVE_BEFORE"])
        self.move_down_btn = QPushButton(text("BUTTON_MOVE_AFTER"))
        self.move_down_btn.setToolTip(TOOLTIPS["MOVE_AFTER"])
        actions_row.addWidget(self.remove_selected_btn)
        actions_row.addWidget(self.move_up_btn)
        actions_row.addWidget(self.move_down_btn)
        right_layout.addLayout(actions_row)

        file_splitter.addWidget(left_widget)
        file_splitter.addWidget(right_widget)
        file_splitter.setSizes([650, 650])

        bottom_layout.addWidget(file_splitter)

        main_splitter.addWidget(top_widget)
        main_splitter.addWidget(bottom_widget)
        main_splitter.setSizes([430, 420])

        size_from_config = str(config.get("ui.file_lists.thumbnail_size", "small") or "small").lower()
        if size_from_config not in {"small", "big"}:
            size_from_config = "small"
        self._thumbnail_size_mode = size_from_config
        self.thumbnail_size_small_btn.setChecked(size_from_config == "small")
        self.thumbnail_size_big_btn.setChecked(size_from_config == "big")
        self._show_video_files = bool(config.get("ui.file_lists.show_video_files", False))
        self.show_video_files_btn.setChecked(self._show_video_files)
        self.discover_subfolders_btn.setChecked(
            bool(config.get("file_handling.recursive_search", True))
        )

        self._configure_file_lists_for_thumbnails()
        self._apply_thumbnail_size_mode(size_from_config, persist=False)

        self.setCentralWidget(root)

    def _build_status_bar(self) -> None:
        self.folder_label = QLabel(text("STATUS_NO_FOLDER_LOADED"))
        self.count_label = QLabel(text("STATUS_COUNTS").format(discovered=0, sequenced=0))
        self.statusBar().addPermanentWidget(self.count_label)
        self.statusBar().addPermanentWidget(self.folder_label)
        self.statusBar().showMessage(text("STATUS_READY"))

    def _apply_typography(self) -> None:
        base_font = self.font()
        section_font = font_for_role(base_font, "section")
        body_font = font_for_role(base_font, "body")
        detail_font = font_for_role(base_font, "detail")
        placeholder_font = font_for_role(base_font, "placeholder")
        button_font = font_for_role(base_font, "button")
        status_font = font_for_role(base_font, "status")

        self.naming_group.setFont(section_font)
        self.actions_group.setFont(section_font)
        self.discovered_label.setFont(section_font)
        self.sequence_label.setFont(section_font)

        self.toolbar_loading_detail_label.setFont(detail_font)
        self.preview_meta_label.setFont(detail_font)
        self.preview_image_label.setFont(placeholder_font)
        self.available_empty_overlay.setFont(placeholder_font)
        self.folder_label.setFont(status_font)
        self.count_label.setFont(status_font)
        self._apply_preview_placeholder_style()
        self._apply_inline_placeholder_style(self.available_empty_overlay, surface="light")

        for widget in (self.available_list, self.sequence_list):
            widget.setFont(body_font)

        for widget in self.findChildren(QLabel):
            if widget in {
                self.discovered_label,
                self.sequence_label,
                self.toolbar_loading_detail_label,
                self.preview_meta_label,
                self.preview_image_label,
                self.available_empty_overlay,
                self.folder_label,
                self.count_label,
            }:
                continue
            widget.setFont(body_font)

        for widget in self.findChildren(QLineEdit):
            widget.setFont(body_font)

        for widget in self.findChildren(QSpinBox):
            widget.setFont(body_font)

        for widget in self.findChildren(QCheckBox):
            widget.setFont(body_font)

        button_height = max(32, QFontMetrics(button_font).height() + 14)
        for widget in self.findChildren(QPushButton):
            widget.setFont(button_font)
            widget.setMinimumHeight(max(widget.minimumHeight(), button_height))

        chip_width = em_width(detail_font, 24)
        cancel_width = max(66, em_width(button_font, 6))
        chip_height = max(34, QFontMetrics(detail_font).height() + 18)

        self.toolbar_loading_chip.setFixedWidth(chip_width)
        self.toolbar_loading_chip.setFixedHeight(chip_height)
        self.cancel_job_btn.setFixedWidth(cancel_width)
        self.toolbar_loading_area.setFixedWidth(chip_width + cancel_width + 8)
        self._set_toolbar_loading_visual_state(False)

    def _apply_preview_placeholder_style(self) -> None:
        self.preview_image_label.setStyleSheet(
            "QLabel {"
            "background: #111;"
            "color: #7f8a98;"
            "border: 1px solid #444;"
            "padding: 12px;"
            "font-style: italic;"
            "}"
        )

    def _apply_inline_placeholder_style(self, label: QLabel, *, surface: str = "light") -> None:
        text_color = "#8f99a6" if surface == "light" else "#7f8a98"
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        label.setStyleSheet(
            "QLabel {"
            f"color: {text_color};"
            "background: transparent;"
            "padding: 12px;"
            "font-style: italic;"
            "}"
        )

    def _refresh_empty_states(self) -> None:
        should_show = self.available_list.count() == 0
        self.available_empty_overlay.setVisible(should_show)
        if should_show:
            rect = self.available_list.viewport().rect().adjusted(18, 18, -18, -18)
            self.available_empty_overlay.setGeometry(rect)
            self.available_empty_overlay.raise_()

    def _wire_events(self) -> None:
        self.add_selected_btn.clicked.connect(self.add_selected_to_sequence)
        self.add_all_btn.clicked.connect(self.add_all_to_sequence)
        self.deduplicate_btn.clicked.connect(self.deduplicate_discovered)
        self.remove_selected_btn.clicked.connect(self.remove_selected_from_sequence)
        self.move_up_btn.clicked.connect(self.move_selected_up)
        self.move_down_btn.clicked.connect(self.move_selected_down)
        self.preview_btn.clicked.connect(self.preview_plan)
        self.execute_btn.clicked.connect(self.execute_plan)
        self.thumbnail_size_small_btn.clicked.connect(
            lambda checked: self._on_thumbnail_size_button_clicked("small") if checked else None
        )
        self.thumbnail_size_big_btn.clicked.connect(
            lambda checked: self._on_thumbnail_size_button_clicked("big") if checked else None
        )
        self.show_video_files_btn.clicked.connect(self._on_show_video_files_toggled)
        self.discover_subfolders_btn.clicked.connect(self._on_discover_subfolders_toggled)
        self.guess_base_name_btn.clicked.connect(self._on_guess_base_name_toggled)

        self.available_list.itemDoubleClicked.connect(lambda _: self.add_selected_to_sequence())
        self.sequence_list.itemDoubleClicked.connect(lambda _: self.remove_selected_from_sequence())
        for model in (self.available_list.model(), self.sequence_list.model()):
            model.rowsInserted.connect(self._schedule_button_state_refresh)
            model.rowsRemoved.connect(self._schedule_button_state_refresh)
        self.sequence_list.model().rowsMoved.connect(self._schedule_button_state_refresh)
        self.sequence_list.itemSelectionChanged.connect(self._on_sequence_selection_changed)
        self.available_list.itemSelectionChanged.connect(self._on_available_selection_changed)
        self.available_list.customContextMenuRequested.connect(
            self._on_available_context_menu_requested
        )
        self.sequence_list.customContextMenuRequested.connect(
            self._on_sequence_context_menu_requested
        )

    def open_folder_dialog(self) -> None:
        if self._is_loading_folder:
            self.statusBar().showMessage(text("STATUS_LOAD_IN_PROGRESS"), 3000)
            return
        start_dir = self._resolve_open_dialog_start_directory()
        folder = QFileDialog.getExistingDirectory(self, text("DIALOG_SELECT_IMAGE_FOLDER"), start_dir)
        if folder:
            self.load_folder(Path(folder))

    def open_settings_dialog(self) -> None:
        rollback_manifest_enabled = bool(
            config.get("file_handling.rollback_manifest_enabled", False)
        )
        dedupe_match_mode = str(
            config.get("file_handling.dedupe.match_mode", "strict") or "strict"
        ).strip().lower()
        if dedupe_match_mode not in DEDUPE_MATCH_MODE_THRESHOLDS:
            dedupe_match_mode = "strict"

        dialog = SettingsDialog(
            rollback_manifest_enabled,
            dedupe_match_mode,
            self,
        )
        if dialog.exec() != int(QDialog.DialogCode.Accepted):
            return

        if dialog.reset_requested():
            config.reset_to_defaults(auto_save=False)

        new_rollback_manifest_enabled = dialog.rollback_manifest_enabled()
        new_dedupe_match_mode = dialog.dedupe_match_mode()
        if new_dedupe_match_mode not in DEDUPE_MATCH_MODE_THRESHOLDS:
            new_dedupe_match_mode = "strict"
        config.set(
            "file_handling.rollback_manifest_enabled",
            new_rollback_manifest_enabled,
            auto_save=False,
        )
        config.set(
            "file_handling.dedupe.match_mode",
            new_dedupe_match_mode,
            auto_save=False,
        )
        config.save()

        if dialog.reset_requested():
            self._apply_runtime_config_preferences(reload_current_folder=True)
            self.statusBar().showMessage(text("STATUS_SETTINGS_RESET"))
            return

        self.statusBar().showMessage(text("STATUS_SETTINGS_SAVED"))

    def open_about_dialog(self) -> None:
        AboutDialog(self).exec()

    def open_automatic_sorting_dialog(self) -> None:
        discovered_paths = [
            self._item_path(self.available_list.item(row))
            for row in range(self.available_list.count())
            if self._is_image_item(self.available_list.item(row))
        ]
        if len(discovered_paths) < 2:
            self.statusBar().showMessage(text("STATUS_AUTOMATIC_SORTING_NEEDS_IMAGES"), 4000)
            return

        dialog = AutomaticSortingDialog(
            len(discovered_paths),
            str(
                config.get(
                    "file_handling.automatic_sorting.grouping_strength",
                    "balanced",
                )
                or "balanced"
            ),
            bool(
                config.get(
                    "file_handling.automatic_sorting.use_capture_context",
                    True,
                )
            ),
            str(config.get("file_handling.automatic_sorting.content_type", "general") or "general"),
            self,
        )
        if dialog.exec() != int(QDialog.DialogCode.Accepted):
            self.statusBar().showMessage(text("STATUS_AUTOMATIC_SORTING_CANCELLED"), 3000)
            return

        options = dialog.options()
        config.set(
            "file_handling.automatic_sorting.grouping_strength",
            options.grouping_strength,
            auto_save=False,
        )
        config.set(
            "file_handling.automatic_sorting.use_capture_context",
            options.use_capture_context,
            auto_save=False,
        )
        config.set(
            "file_handling.automatic_sorting.content_type",
            options.content_type,
            auto_save=False,
        )
        config.save()

        worker = AutomaticSortingWorker(discovered_paths, options)
        self._start_worker(
            worker,
            detail_text=text("STATUS_AUTOMATIC_SORTING_SCANNING"),
            finished_handler=self._on_automatic_sorting_finished,
            cancelled_message=text("STATUS_AUTOMATIC_SORTING_CANCELLED"),
            error_title=text("DIALOG_AUTOMATIC_SORTING_TITLE"),
        )

    def _on_automatic_sorting_finished(self, sorting_result) -> None:
        self._pending_automatic_sorting_result = sorting_result
        self._pending_job_completion_action = self._finalize_automatic_sorting

    def _finalize_automatic_sorting(self) -> None:
        sorting_result = self._pending_automatic_sorting_result
        if sorting_result is None:
            return

        if not sorting_result.groups:
            QMessageBox.information(
                self,
                text("DIALOG_AUTOMATIC_SORTING_TITLE"),
                text("DIALOG_AUTOMATIC_SORTING_NONE_FOUND_BODY").format(
                    count=sorting_result.analyzed_count
                ),
            )
            self._pending_automatic_sorting_result = None
            self.statusBar().showMessage(text("STATUS_AUTOMATIC_SORTING_NONE_FOUND"), 4000)
            return

        review_dialog = AutomaticSortingResultsDialog(sorting_result, self)
        if review_dialog.exec() != int(QDialog.DialogCode.Accepted):
            self._pending_automatic_sorting_result = None
            self.statusBar().showMessage(text("STATUS_AUTOMATIC_SORTING_CANCELLED"), 3000)
            return

        ordered_paths = review_dialog.ordered_paths()
        group_count = len(review_dialog.reviewed_groups())
        self._pending_automatic_sorting_result = None
        moved_count = self._move_available_paths_to_sequence(ordered_paths)
        self.statusBar().showMessage(
            text("STATUS_AUTOMATIC_SORTING_APPLIED").format(
                groups=group_count,
                count=moved_count,
            ),
            5000,
        )

    def open_bulk_dedupe_dialog(self) -> None:
        source_folders = self._bulk_dedupe_source_folders_from_config()
        dialog = BulkDedupeDialog(
            source_folders,
            bool(config.get("file_handling.bulk_dedupe.recursive_search", True)),
            bool(config.get("file_handling.bulk_dedupe.include_near_duplicates", True)),
            str(config.get("file_handling.bulk_dedupe.match_mode", "strict") or "strict"),
            int(config.get("file_handling.bulk_dedupe.max_total_files", 250000)),
            int(config.get("file_handling.bulk_dedupe.max_pairwise_checks", 5000000)),
            bool(config.get("file_handling.bulk_dedupe.prefer_numbered_sequence", True)),
            bool(config.get("file_handling.bulk_dedupe.prefer_higher_resolution", True)),
            bool(config.get("file_handling.bulk_dedupe.prefer_less_lossy_compression", True)),
            bool(config.get("file_handling.bulk_dedupe.prefer_larger_file_size", True)),
            self,
        )
        if dialog.exec() != int(QDialog.DialogCode.Accepted):
            self.statusBar().showMessage(text("STATUS_BULK_DEDUPE_REVIEW_CANCELLED"), 3000)
            return

        selected_folders = dialog.source_folders()
        if not selected_folders:
            self.statusBar().showMessage(text("STATUS_BULK_DEDUPE_NEEDS_FOLDER"), 4000)
            return

        options = dialog.options()
        self._save_bulk_dedupe_config(selected_folders, options, dialog.match_mode())

        image_formats = self._configured_formats("supported_formats")

        worker = BulkDuplicateScanWorker(selected_folders, image_formats, options)
        self._start_worker(
            worker,
            detail_text=text("STATUS_BULK_DEDUPE_SCANNING"),
            finished_handler=self._on_bulk_dedupe_scan_finished,
            cancelled_message=text("STATUS_BULK_DEDUPE_REVIEW_CANCELLED"),
            error_title=text("DIALOG_BULK_DEDUPE_TITLE"),
        )

    def open_set_analysis_dialog(self) -> None:
        set_1_folders = self._set_analysis_folders_from_config("set_1_folders")
        set_2_folders = self._set_analysis_folders_from_config("set_2_folders")
        dialog = SetAnalysisDialog(
            set_1_folders,
            set_2_folders,
            bool(config.get("file_handling.set_analysis.recursive_search", True)),
            bool(config.get("file_handling.set_analysis.include_near_duplicates", True)),
            str(config.get("file_handling.set_analysis.match_mode", "strict") or "strict"),
            int(config.get("file_handling.set_analysis.max_total_files", 250000)),
            int(config.get("file_handling.set_analysis.max_pairwise_checks", 5000000)),
            bool(config.get("file_handling.set_analysis.prefer_numbered_sequence", True)),
            bool(config.get("file_handling.set_analysis.prefer_higher_resolution", True)),
            bool(config.get("file_handling.set_analysis.prefer_less_lossy_compression", True)),
            bool(config.get("file_handling.set_analysis.prefer_larger_file_size", True)),
            self,
        )
        if dialog.exec() != int(QDialog.DialogCode.Accepted):
            self.statusBar().showMessage(text("STATUS_SET_ANALYSIS_REVIEW_CANCELLED"), 3000)
            return

        selected_set_1_folders = dialog.set_1_folders()
        selected_set_2_folders = dialog.set_2_folders()
        if not selected_set_1_folders or not selected_set_2_folders:
            self.statusBar().showMessage(text("STATUS_SET_ANALYSIS_NEEDS_FOLDERS"), 4000)
            return

        options = dialog.options()
        self._save_set_analysis_config(
            selected_set_1_folders,
            selected_set_2_folders,
            options,
            dialog.match_mode(),
        )

        image_formats = self._configured_formats("supported_formats")
        worker = SetAnalysisWorker(selected_set_1_folders, selected_set_2_folders, image_formats, options)
        self._start_worker(
            worker,
            detail_text=text("STATUS_SET_ANALYSIS_SCANNING"),
            finished_handler=self._on_set_analysis_finished,
            cancelled_message=text("STATUS_SET_ANALYSIS_REVIEW_CANCELLED"),
            error_title=text("DIALOG_SET_ANALYSIS_TITLE"),
        )

    def _on_bulk_dedupe_scan_finished(self, scan_result) -> None:
        self._pending_bulk_dedupe_scan_result = scan_result
        self._pending_job_completion_action = self._finalize_bulk_dedupe_scan

    def _on_set_analysis_finished(self, analysis_result) -> None:
        self._pending_set_analysis_result = analysis_result
        self._pending_job_completion_action = self._finalize_set_analysis_scan

    def _finalize_bulk_dedupe_scan(self) -> None:
        scan_result = self._pending_bulk_dedupe_scan_result
        if scan_result is None:
            return

        if not scan_result.groups:
            QMessageBox.information(
                self,
                text("DIALOG_BULK_DEDUPE_TITLE"),
                text("DIALOG_BULK_DEDUPE_NONE_FOUND_BODY").format(
                    files=len(scan_result.scanned_paths),
                    folders=len(scan_result.source_folders),
                ),
            )
            self.statusBar().showMessage(text("STATUS_BULK_DEDUPE_NONE_FOUND"), 4000)
            if scan_result.truncated_by_file_limit or scan_result.duplicate_scan.truncated:
                QMessageBox.information(
                    self,
                    text("DIALOG_BULK_DEDUPE_TITLE"),
                    text("DIALOG_BULK_DEDUPE_TRUNCATED_NOTE"),
                )
                self.statusBar().showMessage(text("STATUS_BULK_DEDUPE_TRUNCATED"), 5000)
            self._pending_bulk_dedupe_scan_result = None
            return

        if scan_result.truncated_by_file_limit or scan_result.duplicate_scan.truncated:
            QMessageBox.information(
                self,
                text("DIALOG_BULK_DEDUPE_TITLE"),
                text("DIALOG_BULK_DEDUPE_TRUNCATED_NOTE"),
            )
            self.statusBar().showMessage(text("STATUS_BULK_DEDUPE_TRUNCATED"), 5000)

        review_dialog = BulkDedupeResultsDialog(scan_result, self)
        if review_dialog.exec() != int(QDialog.DialogCode.Accepted):
            self._pending_bulk_dedupe_scan_result = None
            self.statusBar().showMessage(text("STATUS_BULK_DEDUPE_REVIEW_CANCELLED"), 3000)
            return

        duplicate_paths = review_dialog.duplicate_paths_to_trash()
        self._pending_bulk_dedupe_scan_result = None
        worker = TrashPathsWorker(duplicate_paths)
        self._start_worker(
            worker,
            detail_text=text("LOADING_TRASH_PROGRESS").format(
                current=0,
                total=max(1, len(duplicate_paths)),
            ),
            finished_handler=lambda trash_result, scan_result=scan_result: self._on_bulk_dedupe_trash_finished(
                scan_result,
                trash_result,
            ),
            error_title=text("DIALOG_BULK_DEDUPE_TITLE"),
        )

    def _finalize_set_analysis_scan(self) -> None:
        analysis_result = self._pending_set_analysis_result
        if analysis_result is None:
            return

        if len(analysis_result.scanned_paths) == 0:
            QMessageBox.information(
                self,
                text("DIALOG_SET_ANALYSIS_TITLE"),
                text("DIALOG_SET_ANALYSIS_NONE_FOUND_BODY"),
            )
            self.statusBar().showMessage(text("STATUS_SET_ANALYSIS_NONE_FOUND"), 4000)
            self._pending_set_analysis_result = None
            return

        if analysis_result.truncated_by_file_limit or analysis_result.duplicate_scan_truncated:
            QMessageBox.information(
                self,
                text("DIALOG_SET_ANALYSIS_TITLE"),
                text("DIALOG_SET_ANALYSIS_TRUNCATED_NOTE"),
            )
            self.statusBar().showMessage(text("STATUS_SET_ANALYSIS_TRUNCATED"), 5000)

        review_dialog = SetAnalysisResultsDialog(analysis_result, self)
        if review_dialog.exec() != int(QDialog.DialogCode.Accepted):
            self._pending_set_analysis_result = None
            self.statusBar().showMessage(text("STATUS_SET_ANALYSIS_REVIEW_CANCELLED"), 3000)
            return

        initial_destination = self._default_set_analysis_destination(analysis_result)
        initial_plan = review_dialog.build_plan(initial_destination)
        consolidation_dialog = SetConsolidationDialog(
            initial_plan,
            bool(config.get("file_handling.set_analysis.open_after_consolidation", True)),
            self,
        )
        if consolidation_dialog.exec() != int(QDialog.DialogCode.Accepted):
            self._pending_set_analysis_result = None
            self.statusBar().showMessage(text("STATUS_SET_ANALYSIS_REVIEW_CANCELLED"), 3000)
            return

        final_plan = review_dialog.build_plan(consolidation_dialog.destination_folder())
        config.set(
            "file_handling.set_analysis.open_after_consolidation",
            consolidation_dialog.open_after(),
            auto_save=True,
        )
        self._pending_set_analysis_result = None
        worker = MovePlanWorker(list(final_plan.move_entries))
        self._start_worker(
            worker,
            detail_text=text("LOADING_MOVE_PROGRESS").format(
                current=0,
                total=max(1, len(final_plan.move_entries)),
            ),
            finished_handler=lambda move_result, plan=final_plan, open_after=consolidation_dialog.open_after(): self._on_set_analysis_move_finished(
                plan,
                open_after,
                move_result,
            ),
            cancelled_message=text("STATUS_OPERATION_CANCELLED"),
            error_title=text("DIALOG_SET_ANALYSIS_MOVE_FAILURE_TITLE"),
        )

    def _on_bulk_dedupe_trash_finished(self, scan_result, trash_result) -> None:
        self._pending_job_completion_action = lambda: self._finalize_bulk_dedupe_trash(
            scan_result,
            trash_result,
        )

    def _on_set_analysis_move_finished(self, plan, open_after: bool, move_result) -> None:
        self._pending_job_completion_action = lambda: self._finalize_set_analysis_move(
            plan,
            open_after,
            move_result,
        )

    def _finalize_bulk_dedupe_trash(self, scan_result, trash_result) -> None:
        moved_count = len(trash_result.moved_paths)
        failure_count = len(trash_result.failures)

        if failure_count > 0:
            self.statusBar().showMessage(
                text("STATUS_BULK_DEDUPE_PARTIAL_FAILURE").format(
                    moved=moved_count,
                    failed=failure_count,
                ),
                7000,
            )
            self._show_bulk_dedupe_failures(moved_count, trash_result.failures)
        elif moved_count > 0:
            self.statusBar().showMessage(
                text("STATUS_BULK_DEDUPE_COMPLETE").format(
                    removed=moved_count,
                    groups=len(scan_result.groups),
                ),
                6000,
            )

        if scan_result.truncated_by_file_limit or scan_result.duplicate_scan.truncated:
            QMessageBox.information(
                self,
                text("DIALOG_BULK_DEDUPE_TITLE"),
                text("DIALOG_BULK_DEDUPE_TRUNCATED_NOTE"),
            )
            self.statusBar().showMessage(text("STATUS_BULK_DEDUPE_TRUNCATED"), 5000)

        self._pending_bulk_dedupe_scan_result = None

    def _finalize_set_analysis_move(self, plan, open_after: bool, move_result) -> None:
        if move_result.failures:
            self.statusBar().showMessage(
                text("STATUS_SET_ANALYSIS_MOVE_FAILED").format(failed=len(move_result.failures)),
                7000,
            )
            self._show_set_analysis_move_failures(move_result)
            return

        if not plan.trash_paths:
            self.statusBar().showMessage(
                text("STATUS_SET_ANALYSIS_NO_TRASH").format(moved=len(plan.move_entries)),
                6000,
            )
            if open_after and plan.destination_folder.exists():
                self.load_folder(plan.destination_folder)
            return

        worker = TrashPathsWorker(list(plan.trash_paths))
        self._start_worker(
            worker,
            detail_text=text("LOADING_TRASH_PROGRESS").format(
                current=0,
                total=max(1, len(plan.trash_paths)),
            ),
            finished_handler=lambda trash_result, plan=plan, open_after=open_after: self._on_set_analysis_trash_finished(
                plan,
                open_after,
                trash_result,
            ),
            cancelled_message=text("STATUS_OPERATION_CANCELLED"),
            error_title=text("DIALOG_SET_ANALYSIS_TITLE"),
        )

    def _on_set_analysis_trash_finished(self, plan, open_after: bool, trash_result) -> None:
        self._pending_job_completion_action = lambda: self._finalize_set_analysis_trash(
            plan,
            open_after,
            trash_result,
        )

    def _finalize_set_analysis_trash(self, plan, open_after: bool, trash_result) -> None:
        moved_count = len(plan.move_entries)
        trashed_count = len(trash_result.moved_paths)
        failure_count = len(trash_result.failures)

        if failure_count == 0:
            self.statusBar().showMessage(
                text("STATUS_SET_ANALYSIS_COMPLETE").format(
                    moved=moved_count,
                    trashed=trashed_count,
                ),
                7000,
            )
        else:
            self.statusBar().showMessage(
                text("STATUS_SET_ANALYSIS_TRASH_PARTIAL_FAILURE").format(
                    moved=moved_count,
                    failed=failure_count,
                ),
                7000,
            )
            self._show_set_analysis_trash_failures(moved_count, trash_result.failures)

        if open_after and plan.destination_folder.exists():
            self.load_folder(plan.destination_folder)

    def _bulk_dedupe_source_folders_from_config(self) -> list[str]:
        raw_value = config.get("file_handling.bulk_dedupe.source_folders", [])
        if not isinstance(raw_value, list):
            return []

        folders: list[str] = []
        for value in raw_value:
            cleaned = str(value or "").strip()
            if cleaned:
                folders.append(cleaned)
        return folders

    def _save_bulk_dedupe_config(
        self,
        source_folders: list[Path],
        options: BulkDedupeOptions,
        match_mode: str,
    ) -> None:
        config.set(
            "file_handling.bulk_dedupe.source_folders",
            [str(path) for path in source_folders],
            auto_save=False,
        )
        config.set("file_handling.bulk_dedupe.recursive_search", options.recursive, auto_save=False)
        config.set(
            "file_handling.bulk_dedupe.include_near_duplicates",
            options.include_near_duplicates,
            auto_save=False,
        )
        config.set("file_handling.bulk_dedupe.match_mode", match_mode, auto_save=False)
        config.set("file_handling.bulk_dedupe.max_total_files", options.max_total_files, auto_save=False)
        config.set(
            "file_handling.bulk_dedupe.max_pairwise_checks",
            options.max_pairwise_checks,
            auto_save=False,
        )
        config.set(
            "file_handling.bulk_dedupe.prefer_numbered_sequence",
            options.ruleset.prefer_numbered_sequence,
            auto_save=False,
        )
        config.set(
            "file_handling.bulk_dedupe.prefer_higher_resolution",
            options.ruleset.prefer_higher_resolution,
            auto_save=False,
        )
        config.set(
            "file_handling.bulk_dedupe.prefer_less_lossy_compression",
            options.ruleset.prefer_less_lossy_compression,
            auto_save=False,
        )
        config.set(
            "file_handling.bulk_dedupe.prefer_larger_file_size",
            options.ruleset.prefer_larger_file_size,
            auto_save=False,
        )
        config.save()

    def _set_analysis_folders_from_config(self, key: str) -> list[str]:
        raw_value = config.get(f"file_handling.set_analysis.{key}", [])
        if not isinstance(raw_value, list):
            return []
        folders: list[str] = []
        for value in raw_value:
            cleaned = str(value or "").strip()
            if cleaned:
                folders.append(cleaned)
        return folders

    def _save_set_analysis_config(
        self,
        set_1_folders: list[Path],
        set_2_folders: list[Path],
        options: SetAnalysisOptions,
        match_mode: str,
    ) -> None:
        config.set(
            "file_handling.set_analysis.set_1_folders",
            [str(path) for path in set_1_folders],
            auto_save=False,
        )
        config.set(
            "file_handling.set_analysis.set_2_folders",
            [str(path) for path in set_2_folders],
            auto_save=False,
        )
        config.set("file_handling.set_analysis.recursive_search", options.recursive, auto_save=False)
        config.set(
            "file_handling.set_analysis.include_near_duplicates",
            options.include_near_duplicates,
            auto_save=False,
        )
        config.set("file_handling.set_analysis.match_mode", match_mode, auto_save=False)
        config.set("file_handling.set_analysis.max_total_files", options.max_total_files, auto_save=False)
        config.set(
            "file_handling.set_analysis.max_pairwise_checks",
            options.max_pairwise_checks,
            auto_save=False,
        )
        config.set(
            "file_handling.set_analysis.prefer_numbered_sequence",
            options.ruleset.prefer_numbered_sequence,
            auto_save=False,
        )
        config.set(
            "file_handling.set_analysis.prefer_higher_resolution",
            options.ruleset.prefer_higher_resolution,
            auto_save=False,
        )
        config.set(
            "file_handling.set_analysis.prefer_less_lossy_compression",
            options.ruleset.prefer_less_lossy_compression,
            auto_save=False,
        )
        config.set(
            "file_handling.set_analysis.prefer_larger_file_size",
            options.ruleset.prefer_larger_file_size,
            auto_save=False,
        )
        config.save()

    def _default_set_analysis_destination(self, analysis_result) -> Path:
        source_roots = [*analysis_result.set1_source_folders, *analysis_result.set2_source_folders]
        if source_roots:
            first_root = source_roots[0]
            return first_root.parent / f"{first_root.name} - Consolidated"
        return Path(self._resolve_open_dialog_start_directory()) / "Consolidated Set"

    def _trash_failure_details(self, failures) -> str:
        lines = [f"- {failure.path.name}: {failure.reason}" for failure in failures[:15]]
        if len(failures) > 15:
            lines.append(f"- ... and {len(failures) - 15} more")
        return "\n".join(lines)

    def _show_bulk_dedupe_failures(self, moved: int, failures) -> None:
        QMessageBox.warning(
            self,
            text("DIALOG_DEDUPE_FAILURE_TITLE"),
            text("DIALOG_BULK_DEDUPE_FAILURE_BODY").format(
                moved=moved,
                failed=len(failures),
                details=self._trash_failure_details(failures),
            ),
        )

    def _show_set_analysis_move_failures(self, move_result) -> None:
        failure_lines = [
            f"- {failure.source_path.name} -> {failure.target_path.name}: {failure.reason}"
            for failure in move_result.failures[:15]
        ]
        if len(move_result.failures) > 15:
            failure_lines.append(f"- ... and {len(move_result.failures) - 15} more")
        rollback_text = "\n".join(move_result.rollback_failures) if move_result.rollback_failures else text("BULK_RESULTS_KEEPER_REASON_FALLBACK")
        QMessageBox.warning(
            self,
            text("DIALOG_SET_ANALYSIS_MOVE_FAILURE_TITLE"),
            text("DIALOG_SET_ANALYSIS_MOVE_FAILURE_BODY").format(
                details="\n".join(failure_lines) or "- Unknown failure",
                rollback=rollback_text,
            ),
        )

    def _show_set_analysis_trash_failures(self, moved: int, failures) -> None:
        QMessageBox.warning(
            self,
            text("DIALOG_SET_ANALYSIS_TITLE"),
            text("DIALOG_SET_ANALYSIS_TRASH_FAILURE_BODY").format(
                moved=moved,
                failed=len(failures),
                details=self._trash_failure_details(failures),
            ),
        )

    def _configured_formats(self, key: str) -> set[str]:
        return {str(value).lower().strip() for value in config.get(f"file_handling.{key}", [])}

    def _resolve_open_dialog_start_directory(self) -> str:
        downloads = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation)
        if downloads and Path(downloads).is_dir():
            return downloads

        return str(Path.home())

    def _set_folder_loading_state(self, loading: bool) -> None:
        self._is_loading_folder = loading

        controls = (
            self.open_folder_btn,
            self.automatic_sorting_btn,
            self.bulk_dedupe_btn,
            self.set_analysis_btn,
            self.settings_btn,
            self.available_list,
            self.sequence_list,
            self.add_selected_btn,
            self.add_all_btn,
            self.deduplicate_btn,
            self.remove_selected_btn,
            self.move_up_btn,
            self.move_down_btn,
            self.preview_btn,
            self.execute_btn,
            self.thumbnail_size_small_btn,
            self.thumbnail_size_big_btn,
            self.show_video_files_btn,
            self.discover_subfolders_btn,
            self.guess_base_name_btn,
            self.base_name_input,
            self.start_spin,
            self.increment_spin,
            self.zeros_spin,
            self.separator_input,
        )
        for widget in controls:
            widget.setEnabled(not loading)

        self.cancel_job_btn.setEnabled(loading)

        self.open_action.setEnabled(not loading)
        self.settings_action.setEnabled(not loading)

    def _has_active_job(self) -> bool:
        return self._active_thread is not None

    def _blend_colors(self, base: QColor, overlay: QColor, factor: float) -> QColor:
        clamped = max(0.0, min(1.0, float(factor)))
        return QColor(
            int(round(base.red() + ((overlay.red() - base.red()) * clamped))),
            int(round(base.green() + ((overlay.green() - base.green()) * clamped))),
            int(round(base.blue() + ((overlay.blue() - base.blue()) * clamped))),
        )

    def _apply_toolbar_loading_theme(self, active: bool) -> None:
        palette = self.palette()
        window = palette.color(QPalette.ColorRole.Window)
        base = palette.color(QPalette.ColorRole.Base)
        button = palette.color(QPalette.ColorRole.Button)
        text = palette.color(QPalette.ColorRole.WindowText)
        mid = palette.color(QPalette.ColorRole.Mid)
        highlight = palette.color(QPalette.ColorRole.Highlight)

        surface = self._blend_colors(window, highlight, 0.14)
        border = self._blend_colors(mid, highlight, 0.38)
        track = self._blend_colors(base, highlight, 0.12)
        detail_text = self._blend_colors(text, surface, 0.26)
        cancel_surface = self._blend_colors(button, highlight, 0.10)
        cancel_hover = self._blend_colors(cancel_surface, highlight, 0.18)
        cancel_pressed = self._blend_colors(cancel_surface, highlight, 0.28)

        transparent = "rgba(0, 0, 0, 0)"
        chip_background = surface.name() if active else transparent
        chip_border = border.name() if active else transparent
        text_color = text.name() if active else transparent
        detail_color = detail_text.name() if active else transparent
        track_color = track.name() if active else transparent
        chunk_color = highlight.name() if active else transparent

        self.toolbar_loading_chip.setStyleSheet(
            "QFrame#toolbarLoadingChip {"
            f" border: 1px solid {chip_border};"
            " border-radius: 8px;"
            f" background: {chip_background};"
            "}"
            "QLabel#toolbarLoadingDetail {"
            f" color: {detail_color};"
            " padding: 0;"
            " background: transparent;"
            "}"
            "QProgressBar#toolbarLoadingProgress {"
            " border: none;"
            " border-radius: 2px;"
            f" background: {track_color};"
            "}"
            "QProgressBar#toolbarLoadingProgress::chunk {"
            " border-radius: 2px;"
            f" background: {chunk_color};"
            "}"
        )
        self.cancel_job_btn.setStyleSheet(
            "QPushButton#toolbarCancelButton {"
            " padding: 2px 10px;"
            f" border: 1px solid {chip_border};"
            " border-radius: 7px;"
            f" background: {cancel_surface.name() if active else transparent};"
            f" color: {text_color};"
            "}"
            "QPushButton#toolbarCancelButton:hover {"
            f" background: {cancel_hover.name() if active else transparent};"
            "}"
            "QPushButton#toolbarCancelButton:pressed {"
            f" background: {cancel_pressed.name() if active else transparent};"
            "}"
            "QPushButton#toolbarCancelButton:disabled {"
            f" color: {text_color};"
            "}"
        )

    def _compact_loading_text(self, message: str) -> str:
        compact = " ".join(str(message or "").split())
        replacements = (
            ("Preparing to scan ", "Preparing • "),
            ("Scanning discovered images for duplicates...", "Scanning duplicates"),
            ("Analyzing discovered images for suggested groups...", "Analyzing groups"),
            ("Scanning Advanced Dedupe sources...", "Scanning Advanced Dedupe"),
            ("Analyzing image sets...", "Analyzing sets"),
            ("Moving files to Trash... ", "Trash • "),
            ("Moving survivor files... ", "Consolidating • "),
            ("Rename phase 1/2 (source -> temp)... ", "Rename 1/2 • "),
        )
        for old, new in replacements:
            if compact.startswith(old):
                return new + compact[len(old):]
        return compact

    def _set_toolbar_loading_message(self, message: str) -> None:
        compact = self._compact_loading_text(message)
        available_width = max(120, self.toolbar_loading_chip.width() - 20)
        metrics = QFontMetrics(self.toolbar_loading_detail_label.font())
        elided = metrics.elidedText(compact, Qt.TextElideMode.ElideRight, available_width)
        self.toolbar_loading_detail_label.setText(elided)
        self.toolbar_loading_detail_label.setToolTip(compact if elided != compact else "")

    def _set_toolbar_loading_visual_state(self, active: bool) -> None:
        active_state = bool(active)
        self.cancel_job_btn.setEnabled(active_state)
        self._apply_toolbar_loading_theme(active_state)

    def _begin_background_operation(self, detail_text: str) -> None:
        self._set_toolbar_loading_visual_state(True)
        self._set_toolbar_loading_message(detail_text)
        self.toolbar_loading_progress.setRange(0, 0)
        self.toolbar_loading_progress.setValue(0)
        self._last_loading_ui_pump = 0.0
        self._pump_loading_ui(force=True)
        self._set_folder_loading_state(True)
        self._pump_loading_ui(force=True)

    def _end_background_operation(self) -> None:
        self._set_toolbar_loading_visual_state(False)
        self.toolbar_loading_detail_label.setText("")
        self.toolbar_loading_detail_label.setToolTip("")
        self.toolbar_loading_progress.setRange(0, 100)
        self.toolbar_loading_progress.setValue(0)
        self._set_folder_loading_state(False)
        self._refresh_button_states()
        self._pump_loading_ui(force=True)

    def _cleanup_active_job(self) -> None:
        # Final UI work is deferred until after the worker thread has fully finished.
        pending_action = self._pending_job_completion_action
        self._pending_job_completion_action = None
        self._active_worker = None
        self._active_thread = None
        self._end_background_operation()
        if callable(pending_action):
            pending_action()

    def _start_worker(
        self,
        worker,
        *,
        detail_text: str,
        finished_handler,
        error_title: str,
        cancelled_message: str | None = None,
    ) -> None:
        if self._has_active_job():
            self.statusBar().showMessage(text("STATUS_LOAD_IN_PROGRESS"), 3000)
            return

        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_worker_progress)
        worker.finished.connect(finished_handler)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.cancelled.connect(thread.quit)
        worker.cancelled.connect(worker.deleteLater)
        worker.cancelled.connect(
            lambda: self._on_worker_cancelled(
                cancelled_message or text("STATUS_OPERATION_CANCELLED")
            )
        )
        worker.error.connect(thread.quit)
        worker.error.connect(worker.deleteLater)
        worker.error.connect(
            lambda message: self._on_worker_error(error_title, message)
        )
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._cleanup_active_job)

        self._active_thread = thread
        self._active_worker = worker
        self._begin_background_operation(detail_text)
        thread.start()

    def cancel_active_job(self) -> None:
        if self._active_worker is None:
            return
        try:
            self._active_worker.request_cancel()
            self.statusBar().showMessage(text("STATUS_OPERATION_CANCELLED"), 3000)
        except Exception:
            pass

    def _on_worker_error(self, title_text: str, message: str) -> None:
        QMessageBox.critical(self, title_text, message)
        self.statusBar().showMessage(message, 6000)

    def _on_worker_cancelled(self, message: str) -> None:
        self.statusBar().showMessage(message, 4000)

    def _on_worker_progress(self, payload) -> None:
        if not isinstance(payload, dict):
            return

        phase = str(payload.get("phase", "") or "")
        current = int(payload.get("current", payload.get("scanned", 0)) or 0)
        total = int(payload.get("total", 0) or 0)
        scanned = int(payload.get("scanned", current) or current)
        matched = int(payload.get("matched", 0) or 0)
        folder = str(payload.get("folder", "") or "")

        if phase == "image_scan":
            detail_text = f"Images {scanned:,} scanned • {matched:,} matched"
            status_text = text("STATUS_LOADING_IMAGES_PROGRESS").format(
                scanned=scanned,
                matched=matched,
            )
            self._update_folder_loading_ui(detail_text, status_text, progress_current=scanned)
            return

        if phase == "video_scan":
            detail_text = f"Indexing folder • {scanned:,} checked"
            status_text = text("STATUS_LOADING_VIDEOS_PROGRESS").format(
                scanned=scanned,
            )
            self._update_folder_loading_ui(detail_text, status_text, progress_current=scanned)
            return

        if phase == "finalizing":
            self._update_folder_loading_ui(
                "Finalizing",
                text("STATUS_LOADING_FINALIZING"),
                force=True,
            )
            return

        if phase == "bulk_folder_scan":
            folder_name = Path(folder).name if folder else ""
            self._update_folder_loading_ui(
                f"Advanced Dedupe • {current}/{max(1, total)}"
                + (f" • {folder_name}" if folder_name else ""),
                progress_current=current,
                progress_total=max(1, total),
            )
            return

        if phase == "set_analysis_folder_scan":
            set_id = int(payload.get("set_id", 1) or 1)
            folder_name = Path(folder).name if folder else ""
            self._update_folder_loading_ui(
                f"Set {set_id} • {current}/{max(1, total)}"
                + (f" • {folder_name}" if folder_name else ""),
                progress_current=current,
                progress_total=max(1, total),
            )
            return

        template = PHASE_PROGRESS_TEMPLATES.get(phase)
        if template:
            detail_text = template.format(current=current, total=max(1, total))
            self._update_folder_loading_ui(
                detail_text,
                progress_current=current,
                progress_total=max(1, total),
            )

    def _pump_loading_ui(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_loading_ui_pump) < 0.05:
            return
        self._last_loading_ui_pump = now
        QApplication.processEvents()

    def _update_folder_loading_ui(
        self,
        detail_text: str,
        status_text: str | None = None,
        progress_current: int | None = None,
        progress_total: int | None = None,
        force: bool = False,
    ) -> None:
        self._set_toolbar_loading_message(detail_text)

        if progress_current is not None and progress_total is not None:
            safe_total = max(1, int(progress_total))
            safe_current = max(0, min(int(progress_current), safe_total))
            self.toolbar_loading_progress.setRange(0, safe_total)
            self.toolbar_loading_progress.setValue(safe_current)
        else:
            self.toolbar_loading_progress.setRange(0, 0)
            self.toolbar_loading_progress.setValue(0)

        if status_text:
            self.statusBar().showMessage(status_text)
        self._pump_loading_ui(force=force)

    def load_folder(self, folder: Path) -> None:
        if self._has_active_job():
            self.statusBar().showMessage(text("STATUS_LOAD_IN_PROGRESS"), 3000)
            return

        self.current_folder = folder
        image_formats = self._configured_formats("supported_formats")
        video_formats = self._configured_formats("supported_video_formats")
        recursive = bool(config.get("file_handling.recursive_search", True))
        max_count = int(config.get("file_handling.max_file_count", 2000))
        worker = FolderLoadWorker(
            folder,
            image_formats,
            video_formats,
            recursive,
            max_count,
            self._show_video_files,
        )
        self.statusBar().showMessage(text("STATUS_LOADING_FOLDER").format(folder=str(folder)))
        self._start_worker(
            worker,
            detail_text=text("LOADING_PREPARING").format(folder=str(folder)),
            finished_handler=self._on_folder_load_finished,
            cancelled_message=text("STATUS_OPERATION_CANCELLED"),
            error_title=text("LOADING_TITLE"),
        )

    def _on_folder_load_finished(self, result: FolderLoadResult) -> None:
        previous_preview_context = self._preview_context
        previous_preview_path = (
            str(self._preview_source_path) if self._preview_source_path is not None else None
        )

        with self._file_lists_frozen():
            self._thumbnail_loader.cancel_all()
            self.available_list.clear()
            self.sequence_list.clear()
            self._image_items_by_path.clear()
            self._thumb_cache.clear()
            self._discovery_rank.clear()
            self._clear_preview(text("PREVIEW_SELECT_IMAGE"))

            for rank, path in enumerate(result.image_paths):
                self._discovery_rank[str(path)] = rank
                item = self._create_item(path, kind=ITEM_KIND_IMAGE)
                self.available_list.addItem(item)
                self._apply_item_visual(item, self.available_list)

            for path in result.video_paths:
                item = self._create_item(path, kind=ITEM_KIND_VIDEO)
                self.available_list.addItem(item)
                self._apply_item_visual(item, self.available_list)

        self.folder_label.setText(str(result.folder))
        if self._show_video_files:
            self.statusBar().showMessage(
                text("STATUS_LOADED_IMAGES_AND_VIDEOS").format(
                    image_count=len(result.image_paths),
                    video_count=len(result.video_paths),
                )
            )
        else:
            self.statusBar().showMessage(text("STATUS_LOADED_IMAGES").format(count=len(result.image_paths)))

        sequence_paths = self._pending_sequence_restore or []
        self._pending_sequence_restore = None
        if sequence_paths:
            self._restore_sequence_after_reload(sequence_paths)

        restored_preview = False
        if previous_preview_path:
            all_contexts: tuple[PreviewContext, ...] = ("available", "sequence")
            preferred_contexts: list[PreviewContext] = []
            if previous_preview_context is not None:
                preferred_contexts.append(previous_preview_context)
            preferred_contexts.extend(
                context for context in all_contexts if context not in preferred_contexts
            )
            for context in preferred_contexts:
                widget = self.available_list if context == "available" else self.sequence_list
                for row in range(widget.count()):
                    item = widget.item(row)
                    if item is None:
                        continue
                    if str(item.data(Qt.ItemDataRole.UserRole)) != previous_preview_path:
                        continue
                    self._set_preview_from_context(context, row)
                    restored_preview = True
                    break
                if restored_preview:
                    break

        if not restored_preview:
            self._clear_preview(text("PREVIEW_SELECT_IMAGE"))

        self._maybe_apply_guessed_base_name(
            result.folder, force=result.folder != self._last_loaded_folder
        )
        self._last_loaded_folder = result.folder
        self._refresh_button_states()

    def _restore_sequence_after_reload(self, sequence_paths: list[str]) -> None:
        # Restore Sequence membership by original path keys after a reload-triggering setting change.
        if not sequence_paths:
            return

        with self._file_lists_frozen():
            for path_key in sequence_paths:
                found_row = -1
                for row in range(self.available_list.count()):
                    item = self.available_list.item(row)
                    if item is None:
                        continue
                    if str(item.data(Qt.ItemDataRole.UserRole)) != path_key:
                        continue
                    if not self._is_image_item(item):
                        continue
                    found_row = row
                    break

                if found_row < 0:
                    continue

                item = self.available_list.takeItem(found_row)
                if item is None:
                    continue
                self.sequence_list.addItem(item)
                self._apply_item_visual(item, self.sequence_list)

    @contextmanager
    def _file_lists_frozen(self):
        """Suspend repaints and per-item signals on both file lists during a bulk change.

        Selection signals reload the preview images, so a bulk move must not emit one per
        row. Callers bring the preview and buttons back in sync afterwards.
        """
        file_lists = (self.available_list, self.sequence_list)
        for widget in file_lists:
            widget.setUpdatesEnabled(False)
            widget.blockSignals(True)
        try:
            yield
        finally:
            for widget in file_lists:
                widget.blockSignals(False)
                widget.setUpdatesEnabled(True)

    def _sync_preview_with_selection(self) -> None:
        if self.sequence_list.selectedItems():
            self._on_sequence_selection_changed()
        else:
            self._on_available_selection_changed()

    def _create_item(self, path: Path, kind: str = ITEM_KIND_IMAGE) -> QListWidgetItem:
        item = QListWidgetItem(path.name)
        item.setToolTip(str(path))
        item.setData(Qt.ItemDataRole.UserRole, str(path))
        item.setData(ITEM_KIND_ROLE, kind)
        if kind == ITEM_KIND_VIDEO:
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsDragEnabled)
        else:
            self._image_items_by_path[str(path)] = item
        return item

    def _item_path(self, item: QListWidgetItem) -> Path:
        return Path(str(item.data(Qt.ItemDataRole.UserRole)))

    def _is_video_item(self, item: QListWidgetItem | None) -> bool:
        if item is None:
            return False
        return str(item.data(ITEM_KIND_ROLE) or ITEM_KIND_IMAGE) == ITEM_KIND_VIDEO

    def _is_image_item(self, item: QListWidgetItem | None) -> bool:
        if item is None:
            return False
        return not self._is_video_item(item)

    def _first_video_row(self) -> int:
        for row in range(self.available_list.count()):
            if self._is_video_item(self.available_list.item(row)):
                return row
        return self.available_list.count()

    def add_selected_to_sequence(self) -> None:
        self._move_available_rows_to_sequence(
            sorted(
                {
                    idx.row()
                    for idx in self.available_list.selectedIndexes()
                    if self._is_image_item(self.available_list.item(idx.row()))
                }
            )
        )

    def add_all_to_sequence(self) -> None:
        self._move_available_rows_to_sequence(
            [
                row
                for row in range(self.available_list.count())
                if self._is_image_item(self.available_list.item(row))
            ]
        )

    def _move_available_rows_to_sequence(self, rows: list[int]) -> None:
        if not rows:
            return

        with self._file_lists_frozen():
            moved_items = self._take_rows(self.available_list, rows)
            for item in moved_items:
                self.sequence_list.addItem(item)
                self._apply_item_visual(item, self.sequence_list)

        self.statusBar().showMessage(text("STATUS_MOVED_TO_SEQUENCE").format(count=len(moved_items)))
        self._sync_preview_with_selection()

    def _move_available_paths_to_sequence(self, ordered_paths: list[Path]) -> int:
        """Append available image items in the requested order without disturbing Sequence."""
        desired_keys = [str(path) for path in ordered_paths]
        desired_key_set = set(desired_keys)
        if not desired_key_set:
            return 0

        items_by_key: dict[str, QListWidgetItem] = {}
        with self._file_lists_frozen():
            for row in range(self.available_list.count() - 1, -1, -1):
                item = self.available_list.item(row)
                if not self._is_image_item(item):
                    continue
                key = str(item.data(Qt.ItemDataRole.UserRole))
                if key not in desired_key_set or not Path(key).exists():
                    continue
                taken = self.available_list.takeItem(row)
                if taken is not None:
                    items_by_key[key] = taken

            for key in desired_keys:
                item = items_by_key.get(key)
                if item is None:
                    continue
                self.sequence_list.addItem(item)
                self._apply_item_visual(item, self.sequence_list)

        self._clear_preview(text("PREVIEW_SELECT_IMAGE"))
        self._refresh_button_states()
        return len(items_by_key)

    def deduplicate_discovered(self) -> None:
        if not bool(config.get("file_handling.dedupe.enabled", True)):
            self.statusBar().showMessage(text("STATUS_DEDUPE_DISABLED"), 4000)
            return

        discovered_image_paths = [
            self._item_path(self.available_list.item(row))
            for row in range(self.available_list.count())
            if self._is_image_item(self.available_list.item(row))
        ]

        if len(discovered_image_paths) < 2:
            self.statusBar().showMessage(text("STATUS_DEDUPE_NEEDS_IMAGES"), 4000)
            return

        self.statusBar().showMessage(text("STATUS_DEDUPE_SCANNING"))
        QApplication.processEvents()

        include_near_duplicates = bool(
            config.get("file_handling.dedupe.include_near_duplicates", True)
        )
        dedupe_match_mode = str(
            config.get("file_handling.dedupe.match_mode", "strict") or "strict"
        ).strip().lower()
        if dedupe_match_mode not in DEDUPE_MATCH_MODE_THRESHOLDS:
            dedupe_match_mode = "strict"
        confidence_threshold = DEDUPE_MATCH_MODE_THRESHOLDS[dedupe_match_mode]
        max_pairwise_checks = int(
            config.get("file_handling.dedupe.max_pairwise_checks", 200000)
        )

        worker = DuplicateScanWorker(
            discovered_image_paths,
            confidence_threshold=confidence_threshold,
            include_near_duplicates=include_near_duplicates,
            max_pairwise_checks=max_pairwise_checks,
        )
        self._start_worker(
            worker,
            detail_text=text("STATUS_DEDUPE_SCANNING"),
            finished_handler=self._on_discovered_dedupe_scan_finished,
            cancelled_message=text("STATUS_DEDUPE_CANCELLED"),
            error_title=text("DIALOG_DEDUPE_CONFIRM_TITLE"),
        )

    def _on_discovered_dedupe_scan_finished(self, scan_result) -> None:
        self._pending_discovered_dedupe_scan_result = scan_result
        self._pending_job_completion_action = self._finalize_discovered_dedupe_scan

    def _finalize_discovered_dedupe_scan(self) -> None:
        scan_result = self._pending_discovered_dedupe_scan_result
        if scan_result is None:
            return

        groups = scan_result.groups
        if not groups:
            self._pending_discovered_dedupe_scan_result = None
            self.statusBar().showMessage(text("STATUS_DEDUPE_NONE_FOUND"), 4000)
            return

        duplicate_paths: set[str] = set()
        for group in groups:
            for duplicate_path in group.duplicate_paths:
                duplicate_paths.add(str(duplicate_path))

        duplicate_count = len(duplicate_paths)
        if duplicate_count <= 0:
            self._pending_discovered_dedupe_scan_result = None
            self.statusBar().showMessage(text("STATUS_DEDUPE_NONE_FOUND"), 4000)
            return

        dedupe_match_mode = str(
            config.get("file_handling.dedupe.match_mode", "strict") or "strict"
        ).strip().lower()
        if dedupe_match_mode not in DEDUPE_MATCH_MODE_THRESHOLDS:
            dedupe_match_mode = "strict"

        confirmation = QMessageBox.question(
            self,
            text("DIALOG_DEDUPE_CONFIRM_TITLE"),
            text("DIALOG_DEDUPE_CONFIRM_BODY").format(
                groups=len(groups),
                duplicates=duplicate_count,
                mode=text(
                    "SETTINGS_DEDUPE_MATCH_MODE_STRICT"
                    if dedupe_match_mode == "strict"
                    else "SETTINGS_DEDUPE_MATCH_MODE_LENIENT"
                ),
                pairs=scan_result.compared_pairs,
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmation != QMessageBox.StandardButton.Yes:
            self._pending_discovered_dedupe_scan_result = None
            self.statusBar().showMessage(text("STATUS_DEDUPE_CANCELLED"), 3000)
            return

        duplicate_candidates = [Path(path_key) for path_key in sorted(duplicate_paths)]
        self._pending_discovered_dedupe_scan_result = None
        worker = TrashPathsWorker(duplicate_candidates)
        self._start_worker(
            worker,
            detail_text=text("LOADING_TRASH_PROGRESS").format(
                current=0,
                total=max(1, duplicate_count),
            ),
            finished_handler=lambda trash_result, scan_result=scan_result: self._on_discovered_dedupe_trash_finished(
                scan_result,
                trash_result,
            ),
            cancelled_message=text("STATUS_DEDUPE_CANCELLED"),
            error_title=text("DIALOG_DEDUPE_FAILURE_TITLE"),
        )

    def _on_discovered_dedupe_trash_finished(self, scan_result, trash_result) -> None:
        self._pending_job_completion_action = lambda: self._finalize_discovered_dedupe_trash(
            scan_result,
            trash_result,
        )

    def _remove_trashed_from_available(self, trash_result) -> int:
        moved_path_keys = {str(path) for path in trash_result.moved_paths}

        removed_count = 0
        with self._file_lists_frozen():
            for row in range(self.available_list.count() - 1, -1, -1):
                item = self.available_list.item(row)
                if item is None:
                    continue

                path_key = str(item.data(Qt.ItemDataRole.UserRole))
                if path_key not in moved_path_keys:
                    continue

                taken = self.available_list.takeItem(row)
                if taken is not None:
                    self._image_items_by_path.pop(path_key, None)
                    removed_count += 1

        if removed_count > 0 and self._preview_context == "available":
            selected_items = self.available_list.selectedItems()
            if selected_items:
                self._set_preview_from_context("available", self.available_list.row(selected_items[0]))
            elif not self.sequence_list.selectedItems():
                self._clear_preview(text("PREVIEW_SELECT_IMAGE"))

        return removed_count

    def _finalize_discovered_dedupe_trash(self, scan_result, trash_result) -> None:
        removed_count = self._remove_trashed_from_available(trash_result)

        failure_count = len(trash_result.failures)
        if failure_count > 0:
            self.statusBar().showMessage(
                text("STATUS_DEDUPE_PARTIAL_FAILURE").format(
                    moved=removed_count,
                    failed=failure_count,
                ),
                7000,
            )
            QMessageBox.warning(
                self,
                text("DIALOG_DEDUPE_FAILURE_TITLE"),
                text("DIALOG_DEDUPE_FAILURE_BODY").format(
                    moved=removed_count,
                    failed=failure_count,
                    details=self._trash_failure_details(trash_result.failures),
                ),
            )
        elif removed_count > 0:
            self.statusBar().showMessage(
                text("STATUS_DEDUPE_COMPLETE").format(
                    removed=removed_count,
                    groups=len(scan_result.groups),
                ),
                5000,
            )
        else:
            self.statusBar().showMessage(text("STATUS_DEDUPE_NONE_FOUND"), 4000)

        if scan_result.truncated:
            QMessageBox.information(
                self,
                text("DIALOG_DEDUPE_CONFIRM_TITLE"),
                text("DIALOG_DEDUPE_TRUNCATED_NOTE"),
            )
            self.statusBar().showMessage(text("STATUS_DEDUPE_TRUNCATED"), 5000)

        self._pending_discovered_dedupe_scan_result = None
        self._refresh_button_states()

    def remove_selected_from_sequence(self) -> None:
        selected_rows = sorted({idx.row() for idx in self.sequence_list.selectedIndexes()})
        if not selected_rows:
            return

        with self._file_lists_frozen():
            moved_items = self._take_rows(self.sequence_list, selected_rows)
            self._return_items_to_available(moved_items)

        self.statusBar().showMessage(
            text("STATUS_RETURNED_TO_DISCOVERED").format(count=len(moved_items))
        )
        self._sync_preview_with_selection()

    def _take_rows(self, widget: QListWidget, rows: list[int]) -> list[QListWidgetItem]:
        taken_items: list[QListWidgetItem] = []
        for offset, row in enumerate(sorted(rows)):
            item = widget.takeItem(row - offset)
            if item is not None:
                taken_items.append(item)
        return taken_items

    def _discovery_sort_key(self, item: QListWidgetItem) -> tuple[int, str]:
        item_key = str(item.data(Qt.ItemDataRole.UserRole))
        return self._discovery_rank.get(item_key, 10**9), item_key

    def _return_items_to_available(self, items: list[QListWidgetItem]) -> None:
        """Insert *items* into Discovered at their discovery-order positions.

        Discovered keeps its images in discovery order ahead of any video entries, so the
        returning images are merged in with a single pass over the list.
        """
        returning_images = sorted(
            (item for item in items if self._is_image_item(item)),
            key=self._discovery_sort_key,
        )
        image_row_count = self._first_video_row()
        row = 0
        for item in returning_images:
            item_key = self._discovery_sort_key(item)
            while (
                row < image_row_count
                and self._discovery_sort_key(self.available_list.item(row)) <= item_key
            ):
                row += 1
            self.available_list.insertItem(row, item)
            self._apply_item_visual(item, self.available_list)
            image_row_count += 1
            row += 1

        for item in items:
            if self._is_video_item(item):
                self.available_list.addItem(item)
                self._apply_item_visual(item, self.available_list)

    def move_selected_up(self) -> None:
        row = self.sequence_list.currentRow()
        if row <= 0:
            return
        item = self.sequence_list.takeItem(row)
        self.sequence_list.insertItem(row - 1, item)
        self.sequence_list.setCurrentRow(row - 1)
        self._refresh_button_states()

    def move_selected_down(self) -> None:
        row = self.sequence_list.currentRow()
        if row < 0 or row >= self.sequence_list.count() - 1:
            return
        item = self.sequence_list.takeItem(row)
        self.sequence_list.insertItem(row + 1, item)
        self.sequence_list.setCurrentRow(row + 1)
        self._refresh_button_states()

    def _sequence_image_items(self) -> list[ImageItem]:
        sequence: list[ImageItem] = []
        for i in range(self.sequence_list.count()):
            item = self.sequence_list.item(i)
            path = Path(str(item.data(Qt.ItemDataRole.UserRole)))
            sequence.append(ImageItem(path=path))
        return sequence

    def _build_current_plan(self):
        return build_rename_plan(
            sequence=self._sequence_image_items(),
            base_name=self.base_name_input.text(),
            start_from=self.start_spin.value(),
            increment=self.increment_spin.value(),
            leading_zeros=self.zeros_spin.value(),
            separator=self.separator_input.text(),
        )

    def preview_plan(self) -> None:
        plan = self._build_current_plan()
        errors = validate_rename_plan(plan)
        dialog = RenamePreviewDialog(plan, errors, self)
        dialog.exec()

    def execute_plan(self) -> None:
        if self.sequence_list.count() == 0:
            QMessageBox.warning(
                self,
                text("DIALOG_NO_SEQUENCE_TITLE"),
                text("DIALOG_NO_SEQUENCE_BODY"),
            )
            return

        plan = self._build_current_plan()
        errors = validate_rename_plan(plan)
        if errors:
            QMessageBox.critical(
                self,
                text("DIALOG_VALIDATION_FAILED_TITLE"),
                text("DIALOG_VALIDATION_FAILED_PREFIX") + "\n".join(f"- {e}" for e in errors),
            )
            return

        confirmation = QMessageBox.question(
            self,
            text("DIALOG_CONFIRM_RENAME_TITLE"),
            text("DIALOG_CONFIRM_RENAME_BODY").format(count=len(plan)),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmation != QMessageBox.StandardButton.Yes:
            return

        rollback_manifest_enabled = bool(
            config.get("file_handling.rollback_manifest_enabled", False)
        )
        rollback_dir = app_rollback_dir()

        worker = RenameExecutionWorker(
            plan,
            rollback_dir=rollback_dir,
            write_rollback_manifest=rollback_manifest_enabled,
        )
        self._start_worker(
            worker,
            detail_text=text("LOADING_RENAME_PHASE_1").format(
                current=0,
                total=max(1, len(plan)),
            ),
            finished_handler=self._on_rename_execution_finished,
            cancelled_message=text("STATUS_RENAME_CANCELLED"),
            error_title=text("DIALOG_RENAME_FAILED_TITLE"),
        )

    def _on_rename_execution_finished(self, result) -> None:
        self._pending_job_completion_action = lambda: self._finalize_rename_execution(result)

    def _finalize_rename_execution(self, result) -> None:
        if result.success:
            manifest_text = (
                f"\nRollback manifest:\n{result.rollback_manifest}" if result.rollback_manifest else ""
            )
            QMessageBox.information(
                self,
                text("DIALOG_RENAME_COMPLETE_TITLE"),
                result.message + manifest_text,
            )
            if self.current_folder:
                self.load_folder(self.current_folder)
        else:
            QMessageBox.critical(self, text("DIALOG_RENAME_FAILED_TITLE"), result.message)

    def _refresh_counts(self) -> None:
        discovered = self.available_list.count()
        sequenced = self.sequence_list.count()
        self.discovered_label.setText(text("LABEL_DISCOVERED_IMAGES").format(count=discovered))
        self.sequence_label.setText(text("LABEL_SEQUENCE_ORDER").format(count=sequenced))
        self.count_label.setText(text("STATUS_COUNTS").format(discovered=discovered, sequenced=sequenced))
        self._refresh_empty_states()

    def _on_thumbnail_size_button_clicked(self, mode: str) -> None:
        self._apply_thumbnail_size_mode(mode, persist=True)

    def _on_show_video_files_toggled(self, checked: bool) -> None:
        self._show_video_files = bool(checked)
        self.show_video_files_btn.setChecked(self._show_video_files)
        config.set("ui.file_lists.show_video_files", self._show_video_files, auto_save=True)

        if self.current_folder is not None:
            self._reload_current_folder_preserve_sequence()

    def _on_discover_subfolders_toggled(self, checked: bool) -> None:
        discover_subfolders = bool(checked)
        self.discover_subfolders_btn.setChecked(discover_subfolders)
        config.set("file_handling.recursive_search", discover_subfolders, auto_save=True)

        if self.current_folder is not None:
            self._reload_current_folder_preserve_sequence()

    def _on_guess_base_name_toggled(self, checked: bool) -> None:
        guess_enabled = bool(checked)
        self.guess_base_name_btn.setChecked(guess_enabled)
        config.set("naming.guess_base_name", guess_enabled, auto_save=True)

        if guess_enabled and self.current_folder is not None:
            self._maybe_apply_guessed_base_name(self.current_folder)

    def _reload_current_folder_preserve_sequence(self) -> None:
        if self.current_folder is None:
            return

        sequence_paths = [
            str(self._item_path(self.sequence_list.item(i)))
            for i in range(self.sequence_list.count())
            if self.sequence_list.item(i) is not None
        ]

        self._pending_sequence_restore = sequence_paths
        self.load_folder(self.current_folder)

    def _apply_runtime_config_preferences(self, reload_current_folder: bool = False) -> None:
        default_base_name = str(config.get("naming.default_base_name", "Image"))
        self.base_name_input.setText(default_base_name)
        self.start_spin.setValue(int(config.get("naming.start_from", 1)))
        self.increment_spin.setValue(int(config.get("naming.increment", 1)))
        self.zeros_spin.setValue(int(config.get("naming.leading_zeros", 3)))
        self.separator_input.setText(str(config.get("naming.separator", " ")))
        self.guess_base_name_btn.setChecked(bool(config.get("naming.guess_base_name", False)))

        thumbnail_mode = str(config.get("ui.file_lists.thumbnail_size", "small") or "small").lower()
        if thumbnail_mode not in {"small", "big"}:
            thumbnail_mode = "small"
        self._apply_thumbnail_size_mode(thumbnail_mode, persist=False)

        self._show_video_files = bool(config.get("ui.file_lists.show_video_files", False))
        self.show_video_files_btn.setChecked(self._show_video_files)
        self.discover_subfolders_btn.setChecked(
            bool(config.get("file_handling.recursive_search", True))
        )

        if reload_current_folder and self.current_folder is not None:
            self._reload_current_folder_preserve_sequence()

    def _all_loaded_image_paths(self) -> list[Path]:
        paths: list[Path] = []
        seen: set[str] = set()

        for widget in (self.available_list, self.sequence_list):
            for row in range(widget.count()):
                item = widget.item(row)
                if item is None or not self._is_image_item(item):
                    continue
                path = self._item_path(item)
                path_key = str(path)
                if path_key in seen:
                    continue
                seen.add(path_key)
                paths.append(path)

        return paths

    def _should_replace_base_name_with_guess(self) -> bool:
        current_text = self.base_name_input.text().strip()
        default_base_name = str(config.get("naming.default_base_name", "Image") or "Image").strip() or "Image"
        return (
            not current_text
            or current_text == default_base_name
            or (
                self._last_applied_base_name_guess is not None
                and current_text == self._last_applied_base_name_guess
            )
        )

    def _maybe_apply_guessed_base_name(self, folder: Path, *, force: bool = False) -> None:
        if not self.guess_base_name_btn.isChecked():
            return
        if not force and not self._should_replace_base_name_with_guess():
            return

        guessed_name = guess_base_name(
            folder,
            self._all_loaded_image_paths(),
            fallback=str(config.get("naming.default_base_name", "Image")),
        )
        self.base_name_input.setText(guessed_name)
        self._last_applied_base_name_guess = guessed_name

    def _configure_file_lists_for_thumbnails(self) -> None:
        for widget in (self.available_list, self.sequence_list):
            widget.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerItem)
            widget.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerItem)
            widget.setViewMode(QListView.ViewMode.IconMode)
            widget.setFlow(QListView.Flow.LeftToRight)
            widget.setWrapping(True)
            widget.setResizeMode(QListView.ResizeMode.Adjust)
            widget.setSpacing(8)

        self.available_list.setMovement(QListView.Movement.Static)
        self.available_list.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.available_list.setDragEnabled(True)
        self.available_list.setAcceptDrops(False)
        self.available_list.viewport().setAcceptDrops(False)
        self.available_list.setDropIndicatorShown(False)

        self.sequence_list.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.sequence_list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.sequence_list.setDragDropOverwriteMode(False)
        self.sequence_list.setDragEnabled(True)
        self.sequence_list.setAcceptDrops(True)
        self.sequence_list.viewport().setAcceptDrops(True)
        self.sequence_list.setDropIndicatorShown(True)
        self.sequence_list.set_strict_reorder_enabled(True)
        self.sequence_list.setMovement(QListView.Movement.Snap)

    def _apply_thumbnail_size_mode(self, mode: str, persist: bool = True) -> None:
        normalized = "big" if mode == "big" else "small"
        self._thumbnail_size_mode = normalized

        self.thumbnail_size_small_btn.setChecked(normalized == "small")
        self.thumbnail_size_big_btn.setChecked(normalized == "big")

        if persist:
            config.set("ui.file_lists.thumbnail_size", normalized, auto_save=True)

        self._refresh_thumbnail_layouts()

    def _thumbnail_metrics_for(self, widget: QListWidget) -> tuple[QSize, QSize]:
        viewport_w = max(320, widget.viewport().width())
        columns = 5 if self._thumbnail_size_mode == "small" else 3
        spacing = max(0, widget.spacing())

        available_for_cells = max(120, viewport_w - ((columns + 1) * spacing))
        cell_w = max(96, available_for_cells // columns)
        cell_w = max(96, (cell_w // 4) * 4)

        padding = 18 if self._thumbnail_size_mode == "small" else 22
        min_edge = 72 if self._thumbnail_size_mode == "small" else 96
        icon_edge = max(min_edge, cell_w - padding)
        label_h = 30 if self._thumbnail_size_mode == "small" else 34

        icon_size = QSize(icon_edge, icon_edge)
        grid_size = QSize(cell_w, icon_edge + label_h)
        return icon_size, grid_size

    def _refresh_thumbnail_layouts(self) -> None:
        # Queued decodes target the previous icon sizes; the refresh below asks again for
        # whatever is still missing at the current ones.
        self._thumbnail_loader.cancel_all()
        for widget in (self.available_list, self.sequence_list):
            icon_size, grid_size = self._thumbnail_metrics_for(widget)
            widget.setIconSize(icon_size)
            widget.setGridSize(grid_size)
        self._refresh_item_visuals()

    def _refresh_item_visuals(self) -> None:
        for widget in (self.available_list, self.sequence_list):
            for i in range(widget.count()):
                item = widget.item(i)
                self._apply_item_visual(item, widget)

    def _apply_item_visual(self, item: QListWidgetItem, widget: QListWidget) -> None:
        path = Path(str(item.data(Qt.ItemDataRole.UserRole)))
        item.setText(path.name)

        if self._is_video_item(item):
            icon_size = widget.iconSize()
            if icon_size.width() <= 0 or icon_size.height() <= 0:
                icon_size = QSize(18, 18)
            item.setIcon(self._video_icon(icon_size))

            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter)
            item.setSizeHint(widget.gridSize())
            return

        icon_size = widget.iconSize()
        key = (str(path), icon_size.width(), icon_size.height())
        icon = self._thumb_cache.get(key)
        if icon is not None:
            self._thumb_cache.move_to_end(key)
            item.setIcon(icon)
        else:
            # Thumbnails are decoded off the interface thread. Until one arrives the item
            # keeps the icon it already shows, or a blank tile if it has none.
            if item.icon().isNull():
                item.setIcon(self._placeholder_icon(icon_size))
            self._thumbnail_loader.request(path, icon_size)
        item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter)
        item.setSizeHint(widget.gridSize())

    def _on_thumbnail_loaded(self, path_key: str, icon_size: QSize, image: QImage) -> None:
        if image.isNull():
            tile = QPixmap(icon_size)
            tile.fill(QColor("#333333"))
        else:
            tile = QPixmap(icon_size)
            tile.fill(QColor("#202020"))
            painter = QPainter(tile)
            painter.drawImage(
                (icon_size.width() - image.width()) // 2,
                (icon_size.height() - image.height()) // 2,
                image,
            )
            painter.end()
        icon = QIcon(tile)

        self._thumb_cache[(path_key, icon_size.width(), icon_size.height())] = icon
        while len(self._thumb_cache) > self._thumb_cache_limit:
            self._thumb_cache.popitem(last=False)

        item = self._image_item_for_path(path_key)
        if item is None:
            return
        widget = item.listWidget()
        if widget is not None and widget.iconSize() == icon_size:
            item.setIcon(icon)

    def _image_item_for_path(self, path_key: str) -> QListWidgetItem | None:
        item = self._image_items_by_path.get(path_key)
        if item is None or shiboken6.isValid(item):
            return item

        # Qt deleted the registered item object, so look for one that took its place.
        for widget in (self.available_list, self.sequence_list):
            for row in range(widget.count()):
                candidate = widget.item(row)
                if str(candidate.data(Qt.ItemDataRole.UserRole)) == path_key:
                    self._image_items_by_path[path_key] = candidate
                    return candidate
        del self._image_items_by_path[path_key]
        return None

    def _placeholder_icon(self, icon_size: QSize) -> QIcon:
        key = (icon_size.width(), icon_size.height())
        icon = self._placeholder_icon_cache.get(key)
        if icon is None:
            tile = QPixmap(icon_size)
            tile.fill(QColor("#202020"))
            icon = QIcon(tile)
            self._placeholder_icon_cache[key] = icon
        return icon

    def _video_icon(self, icon_size: QSize) -> QIcon:
        key = (icon_size.width(), icon_size.height())
        if key in self._video_icon_cache:
            return self._video_icon_cache[key]

        base_icon = self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
        pixmap = base_icon.pixmap(icon_size)
        if pixmap.isNull():
            fallback = QPixmap(icon_size)
            fallback.fill(QColor("#2f2f2f"))
            icon = QIcon(fallback)
        else:
            icon = QIcon(pixmap)

        self._video_icon_cache[key] = icon
        return icon

    def _schedule_thumbnail_layout_refresh(self) -> None:
        self._thumbnail_refresh_timer.start()

    def _schedule_button_state_refresh(self, *_signal_args) -> None:
        self._button_state_refresh_timer.start()

    def _refresh_button_states(self) -> None:
        if self._is_loading_folder:
            self._refresh_counts()
            return

        discovered_image_count = sum(
            self._is_image_item(self.available_list.item(row))
            for row in range(self.available_list.count())
        )
        has_discovered_images = discovered_image_count > 0
        has_sequence = self.sequence_list.count() > 0
        has_available_image_selection = any(
            self._is_image_item(item) for item in self.available_list.selectedItems()
        )
        has_sequence_selection = len(self.sequence_list.selectedItems()) > 0
        current_row = self.sequence_list.currentRow()

        self.add_selected_btn.setEnabled(has_available_image_selection)
        self.add_all_btn.setEnabled(has_discovered_images)
        self.automatic_sorting_btn.setEnabled(discovered_image_count > 1)
        self.deduplicate_btn.setEnabled(discovered_image_count > 1)
        self.remove_selected_btn.setEnabled(has_sequence_selection)

        self.move_up_btn.setEnabled(has_sequence and current_row > 0)
        self.move_down_btn.setEnabled(has_sequence and 0 <= current_row < self.sequence_list.count() - 1)

        self.preview_btn.setEnabled(has_sequence)
        self.execute_btn.setEnabled(has_sequence)

        self._refresh_counts()

    def _on_available_selection_changed(self) -> None:
        if self.available_list.selectedItems():
            self.sequence_list.blockSignals(True)
            self.sequence_list.clearSelection()
            self.sequence_list.blockSignals(False)

            item = self.available_list.selectedItems()[0]
            self._set_preview_from_context("available", self.available_list.row(item))
        else:
            if not self.sequence_list.selectedItems():
                self._clear_preview(text("PREVIEW_SELECT_IMAGE"))

        self._refresh_button_states()

    def _on_sequence_selection_changed(self) -> None:
        if self.sequence_list.selectedItems():
            self.available_list.blockSignals(True)
            self.available_list.clearSelection()
            self.available_list.blockSignals(False)

            item = self.sequence_list.selectedItems()[0]
            self._set_preview_from_context("sequence", self.sequence_list.row(item))
        else:
            if not self.available_list.selectedItems():
                self._clear_preview(text("PREVIEW_SELECT_IMAGE"))

        self._refresh_button_states()

    def _on_available_context_menu_requested(self, pos) -> None:
        self._show_file_context_menu(self.available_list, pos)

    def _on_sequence_context_menu_requested(self, pos) -> None:
        self._show_file_context_menu(self.sequence_list, pos)

    def _show_file_context_menu(self, widget: QListWidget, pos) -> None:
        item = widget.itemAt(pos)
        viewport_pos = pos
        if item is None:
            viewport_pos = widget.viewport().mapFrom(widget, pos)
            item = widget.itemAt(viewport_pos)
        if item is None:
            return

        item_path = self._item_path(item)

        menu = QMenu(widget)
        self._apply_popup_menu_style(menu, font_for_role(self.menuBar().font(), "menu"))
        open_action = menu.addAction(text("MENU_OPEN_ASSOCIATED_APP"))
        trash_action = None
        if widget is self.available_list:
            trash_action = menu.addAction(text("MENU_MOVE_TO_TRASH"))
        chosen_action = menu.exec(widget.viewport().mapToGlobal(viewport_pos))
        if chosen_action == open_action:
            self._open_with_associated_app(item_path)
        elif trash_action is not None and chosen_action == trash_action:
            # Right-clicking inside the selection acts on the whole selection, as in a file manager.
            target_items = widget.selectedItems() if item.isSelected() else [item]
            self._trash_discovered_items(target_items)

    def _trash_discovered_items(self, items: list[QListWidgetItem]) -> None:
        paths = [self._item_path(item) for item in items]
        worker = TrashPathsWorker(paths)
        self._start_worker(
            worker,
            detail_text=text("LOADING_TRASH_PROGRESS").format(current=0, total=len(paths)),
            finished_handler=self._on_discovered_items_trash_finished,
            error_title=text("DIALOG_TRASH_FAILURE_TITLE"),
        )

    def _on_discovered_items_trash_finished(self, trash_result) -> None:
        self._pending_job_completion_action = lambda: self._finalize_discovered_items_trash(trash_result)

    def _finalize_discovered_items_trash(self, trash_result) -> None:
        removed_count = self._remove_trashed_from_available(trash_result)
        if trash_result.failures:
            QMessageBox.warning(
                self,
                text("DIALOG_TRASH_FAILURE_TITLE"),
                text("DIALOG_TRASH_FAILURE_BODY").format(
                    moved=removed_count,
                    failed=len(trash_result.failures),
                    details=self._trash_failure_details(trash_result.failures),
                ),
            )
        self.statusBar().showMessage(text("STATUS_MOVED_TO_TRASH").format(count=removed_count), 4000)
        self._refresh_button_states()

    def _open_with_associated_app(self, path: Path) -> None:
        if not path.exists():
            QMessageBox.warning(
                self,
                text("DIALOG_FILE_NOT_FOUND_TITLE"),
                text("DIALOG_FILE_NOT_FOUND_BODY").format(path=path),
            )
            return

        try:
            if sys.platform.startswith("win"):
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
            self.statusBar().showMessage(
                text("STATUS_OPENED_ASSOCIATED_APP").format(name=path.name),
                3000,
            )
        except Exception as exc:
            QMessageBox.warning(
                self,
                text("DIALOG_OPEN_FAILED_TITLE"),
                text("DIALOG_OPEN_FAILED_BODY").format(path=path, reason=exc),
            )

    def _set_preview_from_context(self, context: PreviewContext, selected_index: int) -> None:
        widget = self.available_list if context == "available" else self.sequence_list
        selected_item = widget.item(selected_index)
        if context == "available" and self._is_video_item(selected_item):
            selected_path = self._item_path(selected_item) if selected_item is not None else None
            self._clear_preview(text("PREVIEW_VIDEO_NOT_SUPPORTED"))
            if selected_path is not None:
                if selected_path.exists():
                    file_size_text = self._format_file_size(selected_path.stat().st_size)
                    self.preview_meta_label.setText(f"{selected_path.name}  |  {file_size_text}")
                else:
                    self.preview_meta_label.setText(
                        f"{selected_path.name}  |  {text('PREVIEW_REASON_FILE_NOT_FOUND')}"
                    )
            return

        paths = self._context_paths(context)
        if selected_index < 0 or selected_index >= len(paths):
            self._clear_preview(text("PREVIEW_SELECT_IMAGE"))
            return

        self._preview_context = context
        self._preview_context_index = selected_index

        center_path = paths[selected_index]
        center_pixmap, dimensions, error = self._read_pixmap(center_path)
        if center_pixmap is None or dimensions is None:
            self._clear_preview(
                text("DIALOG_PREVIEW_UNAVAILABLE").format(
                    reason=error or text("PREVIEW_READ_DEFAULT_REASON")
                )
            )
            return

        self._preview_source_path = center_path
        self._preview_original_pixmap = center_pixmap
        self._preview_image_dimensions = dimensions

        prev_path = paths[selected_index - 1] if selected_index > 0 else None
        next_path = paths[selected_index + 1] if selected_index < len(paths) - 1 else None

        self._preview_prev_pixmap = self._read_pixmap(prev_path)[0] if prev_path else None
        self._preview_next_pixmap = self._read_pixmap(next_path)[0] if next_path else None

        file_size_text = self._format_file_size(center_path.stat().st_size)
        w, h = self._preview_image_dimensions
        self.preview_meta_label.setText(
            f"{center_path.name}  |  {w} x {h} px  |  {file_size_text}"
        )
        self._render_preview_pixmap()

    def _context_paths(self, context: str) -> list[Path]:
        widget = self.available_list if context == "available" else self.sequence_list
        paths: list[Path] = []
        for i in range(widget.count()):
            item = widget.item(i)
            paths.append(Path(str(item.data(Qt.ItemDataRole.UserRole))))
        return paths

    def _read_pixmap(self, path: Path | None) -> tuple[QPixmap | None, tuple[int, int] | None, str | None]:
        if path is None or not path.exists():
            return None, None, text("PREVIEW_REASON_FILE_NOT_FOUND")

        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            return (
                None,
                None,
                reader.errorString() or text("PREVIEW_REASON_UNSUPPORTED_OR_CORRUPT"),
            )

        return QPixmap.fromImage(image), (image.width(), image.height()), None

    def _render_preview_pixmap(self) -> None:
        if self._preview_original_pixmap is None:
            return

        strip_size = self.preview_strip.size()
        if strip_size.width() <= 1 or strip_size.height() <= 1:
            return

        # Side previews collapse automatically when the center preview needs the width.
        center_width_at_max_height = (
            self._preview_original_pixmap.width() / max(1, self._preview_original_pixmap.height())
        ) * strip_size.height()
        can_show_sides = strip_size.width() >= (2.0 * center_width_at_max_height)

        has_side_content = self._preview_prev_pixmap is not None or self._preview_next_pixmap is not None
        show_sides = can_show_sides and has_side_content

        self.preview_prev_label.setVisible(show_sides)
        self.preview_next_label.setVisible(show_sides)

        self.preview_strip_layout.setStretch(0, 1 if show_sides else 0)
        self.preview_strip_layout.setStretch(1, 2)
        self.preview_strip_layout.setStretch(2, 1 if show_sides else 0)
        # Visibility and stretch changes reach the label geometry only on a layout pass, and
        # the sizes read below must already reflect them.
        self.preview_strip_layout.activate()

        target_size = self.preview_image_label.size()
        if target_size.width() <= 1 or target_size.height() <= 1:
            return

        scaled = self._preview_original_pixmap.scaled(
            target_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_image_label.setPixmap(scaled)

        side_max_height = max(1, round(SIDE_PREVIEW_SCALE * scaled.height()))
        side_max_area = SIDE_PREVIEW_SCALE**2 * scaled.width() * scaled.height()
        for side_label, side_pixmap in (
            (self.preview_prev_label, self._preview_prev_pixmap),
            (self.preview_next_label, self._preview_next_pixmap),
        ):
            side_label.setText("")
            if not show_sides or side_pixmap is None or side_pixmap.isNull():
                side_label.setPixmap(QPixmap())
                continue
            # The height cap alone would let a neighbor wider than the selected image outgrow
            # it, and the area cap alone would let a narrower one stand as tall.
            area_factor = (side_max_area / (side_pixmap.width() * side_pixmap.height())) ** 0.5
            side_bounds = QSize(
                max(1, round(side_pixmap.width() * area_factor)),
                max(1, round(side_pixmap.height() * area_factor)),
            ).boundedTo(QSize(max(1, side_label.contentsRect().width()), side_max_height))
            side_scaled = side_pixmap.scaled(
                side_bounds,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            side_label.setPixmap(self._dim_pixmap(side_scaled, alpha=95))

    def _clear_preview(self, message: str) -> None:
        self._preview_context = None
        self._preview_context_index = None
        self._preview_source_path = None
        self._preview_original_pixmap = None
        self._preview_prev_pixmap = None
        self._preview_next_pixmap = None
        self._preview_image_dimensions = None
        self.preview_image_label.setPixmap(QPixmap())
        self.preview_image_label.setText(message)
        self.preview_prev_label.setPixmap(QPixmap())
        self.preview_prev_label.setText("")
        self.preview_next_label.setPixmap(QPixmap())
        self.preview_next_label.setText("")
        self.preview_meta_label.setText(text("PREVIEW_NONE_SELECTED"))

    def _dim_pixmap(self, pixmap: QPixmap, alpha: int = 95) -> QPixmap:
        dimmed = QPixmap(pixmap.size())
        dimmed.fill(Qt.GlobalColor.transparent)
        painter = QPainter(dimmed)
        painter.drawPixmap(0, 0, pixmap)
        painter.fillRect(dimmed.rect(), QColor(0, 0, 0, alpha))
        painter.end()
        return dimmed

    def _format_file_size(self, size_bytes: int) -> str:
        units = ["B", "KB", "MB", "GB"]
        size = float(size_bytes)
        unit_idx = 0
        while size >= 1024 and unit_idx < len(units) - 1:
            size /= 1024.0
            unit_idx += 1
        return f"{size:.1f} {units[unit_idx]}"

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._render_preview_pixmap()
        self._schedule_thumbnail_layout_refresh()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._thumbnail_loader.shutdown()
        config.set("ui.window.width", self.width(), auto_save=False)
        config.set("ui.window.height", self.height(), auto_save=False)
        config.set("ui.window.start_maximized", self.isMaximized(), auto_save=False)
        config.set("naming.start_from", self.start_spin.value(), auto_save=False)
        config.set("naming.increment", self.increment_spin.value(), auto_save=False)
        config.set("naming.leading_zeros", self.zeros_spin.value(), auto_save=False)
        config.set("naming.separator", self.separator_input.text(), auto_save=False)
        config.save()
        super().closeEvent(event)
