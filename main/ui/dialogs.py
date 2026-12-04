"""Dialogs for Image Sequencer."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Sequence

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.config_schema import DEFAULT_CONFIG
from ..core.duplicate_match_modes import (
    ADVANCED_DEDUPE_MATCH_MODE_THRESHOLDS,
    DEDUPE_MATCH_MODE_THRESHOLDS,
)
from ..core.models import (
    AutomaticSortingOptions,
    BulkDedupeOptions,
    ConsolidationPlan,
    DuplicateRuleset,
    RenamePlanEntry,
    SetAnalysisCluster,
    SetAnalysisMember,
    SetAnalysisOptions,
    SuggestedImageGroup,
)
from ..core.services.bulk_duplicate_finder import BulkDuplicateScanResult
from ..core.services.set_analysis import build_set_consolidation_plan
from .app_identity import application_icon
from .strings import text, text_tuple
from .thumbnails import ScaledPixmapCache
from .typography import em_width, font_for_role
from .tooltips import TOOLTIPS


MAX_BULK_DEDUPE_NUMERIC_INPUT = 99_999_999
SET_ANALYSIS_PATH_ROLE = int(Qt.ItemDataRole.UserRole) + 101
SET_ANALYSIS_CLUSTER_ROLE = int(Qt.ItemDataRole.UserRole) + 102
SET_ANALYSIS_CLASS_ROLE = int(Qt.ItemDataRole.UserRole) + 103


class RenamePreviewDialog(QDialog):
    """Preview source/target rename mapping and validation issues."""

    def __init__(
        self,
        plan: list[RenamePlanEntry],
        errors: list[str],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(text("DIALOG_RENAME_PREVIEW_TITLE"))
        self.resize(900, 560)

        layout = QVBoxLayout(self)

        summary = QLabel()
        summary.setWordWrap(True)
        if errors:
            summary.setText(
                text("DIALOG_RENAME_PREVIEW_ISSUES").format(
                    count=len(errors),
                    issues="<br>".join(f"• {e}" for e in errors),
                )
            )
            summary.setStyleSheet("color: #9b1c1c;")
        else:
            summary.setText(text("DIALOG_RENAME_PREVIEW_PLAN_COUNT").format(count=len(plan)))
        layout.addWidget(summary)

        table = QTableWidget(len(plan), 3)
        table.setHorizontalHeaderLabels(list(text_tuple("RENAME_PREVIEW_TABLE_HEADERS")))
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.setSelectionMode(QTableWidget.SingleSelection)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)

        for row, entry in enumerate(plan):
            number_item = QTableWidgetItem(str(row + 1))
            number_item.setTextAlignment(Qt.AlignCenter)
            table.setItem(row, 0, number_item)
            table.setItem(row, 1, QTableWidgetItem(entry.source_path.name))
            table.setItem(row, 2, QTableWidgetItem(entry.target_path.name))

        layout.addWidget(table)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok)
        button_box.accepted.connect(self.accept)
        layout.addWidget(button_box)


class AboutDialog(QDialog):
    """About dialog with adaptive typography and content-aware sizing."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(text("DIALOG_ABOUT_TITLE"))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)

        icon_label = QLabel()
        icon_label.setPixmap(application_icon().pixmap(QSize(192, 192), self.devicePixelRatioF()))
        icon_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(icon_label)

        base_font = self.font()
        title_font = font_for_role(base_font, "title")
        body_font = font_for_role(base_font, "body")
        detail_font = font_for_role(base_font, "detail")
        caption_font = font_for_role(base_font, "caption")

        title_label = QLabel(text("APP_NAME"))
        title_label.setFont(title_font)
        title_label.setWordWrap(True)
        title_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(title_label)

        description_label = QLabel(text("ABOUT_DESCRIPTION"))
        description_label.setFont(body_font)
        description_label.setWordWrap(True)
        description_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(description_label)

        details_layout = QFormLayout()
        details_layout.setContentsMargins(0, 4, 0, 0)
        details_layout.setHorizontalSpacing(14)
        details_layout.setVerticalSpacing(8)
        details_layout.setLabelAlignment(Qt.AlignLeft | Qt.AlignTop)

        version_value = QLabel(text("APP_VERSION"))
        version_value.setFont(detail_font)
        version_value.setTextInteractionFlags(Qt.TextSelectableByMouse)

        license_value = QLabel(text("APP_LICENSE"))
        license_value.setFont(detail_font)
        license_value.setWordWrap(True)
        license_value.setTextInteractionFlags(Qt.TextSelectableByMouse)

        author_value = QLabel(
            f"<a href='{text('APP_AUTHOR_URL')}'>{text('APP_AUTHOR')}</a>"
        )
        author_value.setFont(detail_font)
        author_value.setTextFormat(Qt.RichText)
        author_value.setTextInteractionFlags(Qt.TextBrowserInteraction)
        author_value.setOpenExternalLinks(True)

        details_layout.addRow(self._detail_caption(text("ABOUT_VERSION_LABEL"), caption_font), version_value)
        details_layout.addRow(self._detail_caption(text("ABOUT_LICENSE_LABEL"), caption_font), license_value)
        details_layout.addRow(self._detail_caption(text("ABOUT_AUTHOR_LABEL"), caption_font), author_value)
        layout.addLayout(details_layout)

        layout.addStretch(1)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok)
        button_box.setFont(body_font)
        button_box.accepted.connect(self.accept)
        layout.addWidget(button_box)

        self._apply_responsive_width(
            [title_label, description_label, version_value, license_value, author_value]
        )

    def _detail_caption(self, text_value: str, font) -> QLabel:
        label = QLabel(text_value)
        label.setFont(font)
        label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        return label

    def _apply_responsive_width(self, text_widgets: list[QLabel]) -> None:
        screen = self.screen() or QApplication.primaryScreen()
        available_width = screen.availableGeometry().width() if screen is not None else 1280

        min_dialog_width = max(420, em_width(self.font(), 36))
        max_dialog_width = max(min_dialog_width, min(820, int(available_width * 0.46)))

        margins = self.layout().contentsMargins()
        content_max_width = max(
            300,
            max_dialog_width - margins.left() - margins.right() - 32,
        )

        for widget in text_widgets:
            widget.setMaximumWidth(content_max_width)

        self.setMinimumWidth(min_dialog_width)
        self.setMaximumWidth(max_dialog_width)
        self.adjustSize()

        hint = self.sizeHint()
        target_width = max(min_dialog_width, min(max_dialog_width, hint.width()))
        self.resize(target_width, hint.height())


class AutomaticSortingDialog(QDialog):
    """Collect current-tray grouping preferences before analysis."""

    def __init__(
        self,
        discovered_image_count: int,
        grouping_strength: str,
        use_capture_context: bool,
        content_type: str = "general",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(text("DIALOG_AUTOMATIC_SORTING_TITLE"))
        self.resize(620, 290)

        layout = QVBoxLayout(self)
        intro = QLabel(text("AUTOMATIC_SORTING_INTRO"))
        intro.setWordWrap(True)
        layout.addWidget(intro)
        layout.addWidget(
            QLabel(text("AUTOMATIC_SORTING_SCOPE").format(count=discovered_image_count))
        )

        form = QFormLayout()
        self.content_combo = QComboBox()
        self.content_combo.addItem(text("AUTOMATIC_SORTING_CONTENT_GENERAL"), "general")
        self.content_combo.addItem(text("AUTOMATIC_SORTING_CONTENT_PEOPLE"), "people")
        self.content_combo.addItem(text("AUTOMATIC_SORTING_CONTENT_ANIMATION"), "animation")
        content_index = self.content_combo.findData(str(content_type or "general").strip().lower())
        self.content_combo.setCurrentIndex(max(0, content_index))
        self.content_combo.setToolTip(TOOLTIPS["AUTOMATIC_SORTING_CONTENT"])
        form.addRow(text("AUTOMATIC_SORTING_CONTENT_LABEL"), self.content_combo)

        self.strength_combo = QComboBox()
        self.strength_combo.addItem(text("AUTOMATIC_SORTING_STRENGTH_TIGHT"), "tight")
        self.strength_combo.addItem(text("AUTOMATIC_SORTING_STRENGTH_BALANCED"), "balanced")
        self.strength_combo.addItem(text("AUTOMATIC_SORTING_STRENGTH_BROAD"), "broad")
        normalized_strength = str(grouping_strength or "balanced").strip().lower()
        current_index = self.strength_combo.findData(normalized_strength)
        self.strength_combo.setCurrentIndex(current_index if current_index >= 0 else 1)
        self.strength_combo.setToolTip(TOOLTIPS["AUTOMATIC_SORTING_STRENGTH"])
        form.addRow(text("AUTOMATIC_SORTING_STRENGTH_LABEL"), self.strength_combo)

        self.capture_context_checkbox = QCheckBox(text("AUTOMATIC_SORTING_CAPTURE_CONTEXT"))
        self.capture_context_checkbox.setChecked(bool(use_capture_context))
        self.capture_context_checkbox.setToolTip(TOOLTIPS["AUTOMATIC_SORTING_CAPTURE_CONTEXT"])
        form.addRow(self.capture_context_checkbox)
        layout.addLayout(form)
        layout.addStretch(1)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        analyze_button = button_box.button(QDialogButtonBox.Ok)
        if analyze_button is not None:
            analyze_button.setText(text("BUTTON_ANALYZE_AUTOMATIC_SORTING"))
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def options(self) -> AutomaticSortingOptions:
        return AutomaticSortingOptions(
            grouping_strength=str(self.strength_combo.currentData() or "balanced"),
            use_capture_context=self.capture_context_checkbox.isChecked(),
            content_type=str(self.content_combo.currentData() or "general"),
        )


class AutomaticSortingResultsDialog(QDialog):
    """Review suggested groups and arrange group blocks before applying them."""

    _THUMB_SIZE = QSize(88, 88)

    def __init__(self, sorting_result, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(text("DIALOG_AUTOMATIC_SORTING_RESULTS_TITLE"))
        self.resize(1120, 760)
        self._groups = list(sorting_result.groups)
        self._thumbnail_cache = ScaledPixmapCache()

        layout = QVBoxLayout(self)
        summary = QLabel(
            text("AUTOMATIC_SORTING_RESULTS_SUMMARY").format(
                analyzed=sorting_result.analyzed_count,
                groups=len(sorting_result.groups),
                grouped=sorting_result.grouped_count,
                uncertain=len(sorting_result.uncertain_paths),
                skipped=len(sorting_result.skipped_paths),
            )
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)

        hint = QLabel(text("AUTOMATIC_SORTING_RESULTS_HINT"))
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.group_list = QListWidget()
        self.group_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.group_list.setSpacing(5)
        layout.addWidget(self.group_list, 1)

        move_row = QHBoxLayout()
        self.move_before_button = QPushButton(text("BUTTON_MOVE_GROUP_BEFORE"))
        self.move_after_button = QPushButton(text("BUTTON_MOVE_GROUP_AFTER"))
        self.move_before_button.clicked.connect(lambda: self._move_selected_group(-1))
        self.move_after_button.clicked.connect(lambda: self._move_selected_group(1))
        move_row.addWidget(self.move_before_button)
        move_row.addWidget(self.move_after_button)
        move_row.addStretch(1)
        layout.addLayout(move_row)

        if sorting_result.uncertain_paths:
            layout.addWidget(
                QLabel(
                    text("AUTOMATIC_SORTING_UNCERTAIN_TITLE").format(
                        count=len(sorting_result.uncertain_paths)
                    )
                )
            )
            uncertain_list = self._build_thumbnail_list(sorting_result.uncertain_paths)
            uncertain_list.setMaximumHeight(128)
            layout.addWidget(uncertain_list)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        apply_button = button_box.button(QDialogButtonBox.Ok)
        if apply_button is not None:
            apply_button.setText(text("BUTTON_APPLY_AUTOMATIC_SORTING"))
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

        self.group_list.itemSelectionChanged.connect(self._update_move_button_state)
        self._rebuild_group_list(selected_row=0)

    def reviewed_groups(self) -> tuple[SuggestedImageGroup, ...]:
        return tuple(self._groups)

    def ordered_paths(self) -> list[Path]:
        return [path for group in self._groups for path in group.paths]

    def _rebuild_group_list(self, selected_row: int = -1) -> None:
        self.group_list.clear()
        for group_index, group in enumerate(self._groups, start=1):
            outer_item = QListWidgetItem()
            outer_item.setSizeHint(QSize(100, 160))
            self.group_list.addItem(outer_item)

            card = QWidget()
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(8, 5, 8, 5)
            card_layout.setSpacing(4)
            title = QLabel(
                text("AUTOMATIC_SORTING_GROUP_TITLE").format(
                    number=group_index,
                    count=len(group.paths),
                    confidence=int(round(group.confidence * 100)),
                )
            )
            title.setToolTip("; ".join(group.reasons))
            card_layout.addWidget(title)
            card_layout.addWidget(self._build_thumbnail_list(group.paths))
            self.group_list.setItemWidget(outer_item, card)

        if self._groups:
            safe_row = max(0, min(selected_row, len(self._groups) - 1))
            self.group_list.setCurrentRow(safe_row)
        self._update_move_button_state()

    def _build_thumbnail_list(self, paths: Sequence[Path]) -> QListWidget:
        widget = QListWidget()
        widget.setViewMode(QListView.IconMode)
        widget.setMovement(QListView.Static)
        widget.setResizeMode(QListView.Adjust)
        widget.setSelectionMode(QAbstractItemView.NoSelection)
        widget.setIconSize(self._THUMB_SIZE)
        widget.setGridSize(QSize(118, 116))
        widget.setMinimumHeight(116)
        widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for path in paths:
            item = QListWidgetItem(self._thumbnail_icon(path), path.name)
            item.setToolTip(str(path))
            widget.addItem(item)
        return widget

    def _thumbnail_icon(self, path: Path) -> QIcon:
        pixmap = self._thumbnail_cache.pixmap(path, self._THUMB_SIZE)
        if pixmap is None:
            pixmap = QPixmap(self._THUMB_SIZE)
            pixmap.fill(QColor("#666666"))
        return QIcon(pixmap)

    def _move_selected_group(self, offset: int) -> None:
        row = self.group_list.currentRow()
        target = row + offset
        if row < 0 or target < 0 or target >= len(self._groups):
            return
        group = self._groups.pop(row)
        self._groups.insert(target, group)
        self._rebuild_group_list(selected_row=target)

    def _update_move_button_state(self) -> None:
        row = self.group_list.currentRow()
        self.move_before_button.setEnabled(row > 0)
        self.move_after_button.setEnabled(0 <= row < len(self._groups) - 1)


class SettingsDialog(QDialog):
    """Simple settings dialog for application-level options."""

    def __init__(
        self,
        starting_directory: str,
        rollback_manifest_enabled: bool,
        dedupe_match_mode: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._reset_requested = False
        self.setWindowTitle(text("DIALOG_SETTINGS_TITLE"))
        self.resize(700, 240)

        layout = QVBoxLayout(self)

        form_layout = QFormLayout()
        dir_row = QHBoxLayout()

        self.starting_directory_input = QLineEdit(starting_directory)
        self.starting_directory_input.setPlaceholderText(text("SETTINGS_STARTING_DIRECTORY_PLACEHOLDER"))
        self.starting_directory_input.setToolTip(TOOLTIPS["SETTINGS_STARTING_DIRECTORY"])

        browse_button = QPushButton(text("BUTTON_BROWSE"))
        browse_button.setToolTip(TOOLTIPS["SETTINGS_BROWSE"])
        browse_button.clicked.connect(self._browse_for_directory)

        dir_row.addWidget(self.starting_directory_input, 1)
        dir_row.addWidget(browse_button)
        form_layout.addRow(text("SETTINGS_STARTING_DIRECTORY_LABEL"), dir_row)

        self.rollback_manifest_checkbox = QCheckBox(text("SETTINGS_ROLLBACK_MANIFEST_CHECKBOX"))
        self.rollback_manifest_checkbox.setChecked(bool(rollback_manifest_enabled))
        self.rollback_manifest_checkbox.setToolTip(TOOLTIPS["SETTINGS_ROLLBACK_MANIFEST"])
        form_layout.addRow(text("SETTINGS_ROLLBACK_MANIFEST_LABEL"), self.rollback_manifest_checkbox)

        self.dedupe_match_mode_combo = QComboBox()
        self.dedupe_match_mode_combo.addItem(
            text("SETTINGS_DEDUPE_MATCH_MODE_STRICT"),
            "strict",
        )
        self.dedupe_match_mode_combo.addItem(
            text("SETTINGS_DEDUPE_MATCH_MODE_LENIENT"),
            "lenient",
        )
        self.dedupe_match_mode_combo.setToolTip(TOOLTIPS["SETTINGS_DEDUPE_MATCH_MODE"])

        normalized_mode = str(dedupe_match_mode or "strict").strip().lower()
        index = self.dedupe_match_mode_combo.findData(normalized_mode)
        self.dedupe_match_mode_combo.setCurrentIndex(index if index >= 0 else 0)
        form_layout.addRow(text("SETTINGS_DEDUPE_MATCH_MODE_LABEL"), self.dedupe_match_mode_combo)

        self.reset_all_settings_button = QPushButton(text("BUTTON_RESET_ALL_SETTINGS"))
        self.reset_all_settings_button.setToolTip(TOOLTIPS["SETTINGS_RESET_ALL"])
        self.reset_all_settings_button.clicked.connect(self._confirm_reset_all_settings)
        form_layout.addRow(self.reset_all_settings_button)

        layout.addLayout(form_layout)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _browse_for_directory(self) -> None:
        current = Path(self.starting_directory_input.text().strip())
        start_dir = str(current) if current.exists() and current.is_dir() else str(Path.home())

        folder = QFileDialog.getExistingDirectory(
            self,
            text("DIALOG_SELECT_STARTING_DIRECTORY"),
            start_dir,
        )
        if folder:
            self.starting_directory_input.setText(folder)

    def _confirm_reset_all_settings(self) -> None:
        confirmation = QMessageBox.question(
            self,
            text("DIALOG_RESET_SETTINGS_TITLE"),
            text("DIALOG_RESET_SETTINGS_BODY"),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirmation != QMessageBox.Yes:
            return

        self._reset_requested = True
        self._load_default_values()

    def _load_default_values(self) -> None:
        file_handling = DEFAULT_CONFIG.get("file_handling", {})
        dedupe = file_handling.get("dedupe", {}) if isinstance(file_handling, dict) else {}

        self.starting_directory_input.setText(
            str(file_handling.get("starting_directory", "")) if isinstance(file_handling, dict) else ""
        )
        self.rollback_manifest_checkbox.setChecked(
            bool(file_handling.get("rollback_manifest_enabled", False))
            if isinstance(file_handling, dict)
            else False
        )
        default_mode = str(dedupe.get("match_mode", "strict")) if isinstance(dedupe, dict) else "strict"
        index = self.dedupe_match_mode_combo.findData(default_mode)
        self.dedupe_match_mode_combo.setCurrentIndex(index if index >= 0 else 0)

    def starting_directory(self) -> str:
        return self.starting_directory_input.text().strip()

    def rollback_manifest_enabled(self) -> bool:
        return self.rollback_manifest_checkbox.isChecked()

    def dedupe_match_mode(self) -> str:
        return str(self.dedupe_match_mode_combo.currentData() or "strict")

    def reset_requested(self) -> bool:
        return self._reset_requested


class BulkFolderListWidget(QListWidget):
    """Folder list that accepts dropped directories."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DropOnly)
        self.setDefaultDropAction(Qt.CopyAction)

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        if self._has_folder_urls(event.mimeData()):
            event.setDropAction(Qt.CopyAction)
            event.accept()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._has_folder_urls(event.mimeData()):
            event.setDropAction(Qt.CopyAction)
            event.accept()
            return
        super().dragMoveEvent(event)

    def add_folder(self, folder: str) -> bool:
        """Append *folder* unless it is blank or already listed; return whether it was added."""
        cleaned = str(folder or "").strip()
        if not cleaned or cleaned in {self.item(row).text() for row in range(self.count())}:
            return False
        self.addItem(cleaned)
        return True

    def browse_for_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, text("DIALOG_SELECT_IMAGE_FOLDER"), str(Path.home()))
        if folder:
            self.add_folder(folder)

    def remove_selected_folders(self) -> None:
        for item in self.selectedItems():
            self.takeItem(self.row(item))

    def folder_paths(self) -> list[Path]:
        return [Path(self.item(row).text()) for row in range(self.count())]

    def dropEvent(self, event) -> None:  # type: ignore[override]
        added_any = False
        mime_data = event.mimeData()
        if mime_data is not None and mime_data.hasUrls():
            for url in mime_data.urls():
                raw_path = str(url.toLocalFile() or "").strip()
                if not raw_path:
                    continue
                path = Path(raw_path)
                if not path.is_dir():
                    continue
                if self.add_folder(str(path)):
                    added_any = True

        if added_any:
            event.setDropAction(Qt.CopyAction)
            event.accept()
            return

        super().dropEvent(event)

    def _has_folder_urls(self, mime_data) -> bool:
        if mime_data is None or not mime_data.hasUrls():
            return False
        for url in mime_data.urls():
            raw_path = str(url.toLocalFile() or "").strip()
            if not raw_path:
                continue
            path = Path(raw_path)
            if path.exists() and path.is_dir():
                return True
        return False


class _RuleOptionsMixin:
    def _add_rules_section(
        self,
        layout: QVBoxLayout,
        *,
        prefer_numbered_sequence: bool,
        prefer_higher_resolution: bool,
        prefer_less_lossy_compression: bool,
        prefer_larger_file_size: bool,
    ) -> None:
        rules_label = QLabel(text("BULK_DEDUPE_RULES_LABEL"))
        layout.addWidget(rules_label)

        self.prefer_numbered_sequence_checkbox = QCheckBox(text("BULK_DEDUPE_RULE_NUMBERED_SEQUENCE"))
        self.prefer_numbered_sequence_checkbox.setChecked(bool(prefer_numbered_sequence))
        self.prefer_numbered_sequence_checkbox.setToolTip(TOOLTIPS["BULK_DEDUPE_RULE_NUMBERED_SEQUENCE"])
        self.prefer_higher_resolution_checkbox = QCheckBox(text("BULK_DEDUPE_RULE_HIGHER_RESOLUTION"))
        self.prefer_higher_resolution_checkbox.setChecked(bool(prefer_higher_resolution))
        self.prefer_higher_resolution_checkbox.setToolTip(TOOLTIPS["BULK_DEDUPE_RULE_HIGHER_RESOLUTION"])
        self.prefer_less_lossy_checkbox = QCheckBox(text("BULK_DEDUPE_RULE_LESS_LOSSY"))
        self.prefer_less_lossy_checkbox.setChecked(bool(prefer_less_lossy_compression))
        self.prefer_less_lossy_checkbox.setToolTip(TOOLTIPS["BULK_DEDUPE_RULE_LESS_LOSSY"])
        self.prefer_larger_file_size_checkbox = QCheckBox(text("BULK_DEDUPE_RULE_LARGER_FILE_SIZE"))
        self.prefer_larger_file_size_checkbox.setChecked(bool(prefer_larger_file_size))
        self.prefer_larger_file_size_checkbox.setToolTip(TOOLTIPS["BULK_DEDUPE_RULE_LARGER_FILE_SIZE"])

        layout.addWidget(self.prefer_numbered_sequence_checkbox)
        layout.addWidget(self.prefer_higher_resolution_checkbox)
        layout.addWidget(self.prefer_less_lossy_checkbox)
        layout.addWidget(self.prefer_larger_file_size_checkbox)

    def _ruleset(self) -> DuplicateRuleset:
        return DuplicateRuleset(
            prefer_numbered_sequence=self.prefer_numbered_sequence_checkbox.isChecked(),
            prefer_higher_resolution=self.prefer_higher_resolution_checkbox.isChecked(),
            prefer_less_lossy_compression=self.prefer_less_lossy_checkbox.isChecked(),
            prefer_larger_file_size=self.prefer_larger_file_size_checkbox.isChecked(),
        )


class _ScanOptionsMixin:
    def _add_shared_scan_options(
        self,
        layout: QVBoxLayout,
        *,
        recursive_search: bool,
        include_near_duplicates: bool,
        match_mode: str,
        max_total_files: int,
        max_pairwise_checks: int,
        allow_similar_mode: bool = False,
    ) -> None:
        options_label = QLabel(text("BULK_DEDUPE_OPTIONS_LABEL"))
        layout.addWidget(options_label)

        options_form = QFormLayout()

        self.recursive_checkbox = QCheckBox(text("BULK_DEDUPE_RECURSIVE_CHECKBOX"))
        self.recursive_checkbox.setChecked(bool(recursive_search))
        self.recursive_checkbox.setToolTip(TOOLTIPS["BULK_DEDUPE_RECURSIVE"])
        options_form.addRow(self.recursive_checkbox)

        self.include_near_duplicates_checkbox = QCheckBox(text("BULK_DEDUPE_INCLUDE_NEAR_CHECKBOX"))
        self.include_near_duplicates_checkbox.setChecked(bool(include_near_duplicates))
        self.include_near_duplicates_checkbox.setToolTip(TOOLTIPS["BULK_DEDUPE_INCLUDE_NEAR"])
        options_form.addRow(self.include_near_duplicates_checkbox)

        self.match_mode_combo = QComboBox()
        self.match_mode_combo.addItem(text("SETTINGS_DEDUPE_MATCH_MODE_STRICT"), "strict")
        self.match_mode_combo.addItem(text("SETTINGS_DEDUPE_MATCH_MODE_LENIENT"), "lenient")
        if allow_similar_mode:
            self.match_mode_combo.addItem(text("BULK_DEDUPE_MATCH_MODE_SIMILAR"), "similar")
        self.match_mode_combo.setToolTip(
            TOOLTIPS[
                "BULK_DEDUPE_MATCH_MODE"
                if allow_similar_mode
                else "SETTINGS_DEDUPE_MATCH_MODE"
            ]
        )
        normalized_mode = str(match_mode or "strict").strip().lower()
        index = self.match_mode_combo.findData(normalized_mode)
        self.match_mode_combo.setCurrentIndex(index if index >= 0 else 0)
        options_form.addRow(text("BULK_DEDUPE_MATCH_MODE_LABEL"), self.match_mode_combo)

        self.max_total_files_spin = QSpinBox()
        self.max_total_files_spin.setRange(100, MAX_BULK_DEDUPE_NUMERIC_INPUT)
        self.max_total_files_spin.setValue(max(100, int(max_total_files)))
        self.max_total_files_spin.setToolTip(TOOLTIPS["BULK_DEDUPE_MAX_TOTAL_FILES"])
        options_form.addRow(text("BULK_DEDUPE_MAX_TOTAL_FILES_LABEL"), self.max_total_files_spin)

        self.max_pairwise_checks_spin = QSpinBox()
        self.max_pairwise_checks_spin.setRange(0, MAX_BULK_DEDUPE_NUMERIC_INPUT)
        self.max_pairwise_checks_spin.setValue(max(0, int(max_pairwise_checks)))
        self.max_pairwise_checks_spin.setToolTip(TOOLTIPS["BULK_DEDUPE_MAX_PAIRWISE_CHECKS"])
        options_form.addRow(
            text("BULK_DEDUPE_MAX_PAIRWISE_CHECKS_LABEL"),
            self.max_pairwise_checks_spin,
        )
        layout.addLayout(options_form)

    def match_mode(self) -> str:
        return str(self.match_mode_combo.currentData() or "strict")


class BulkDedupeDialog(QDialog, _ScanOptionsMixin, _RuleOptionsMixin):
    """Collect multi-folder bulk dedupe inputs and shared-kernel rule preferences."""

    def __init__(
        self,
        source_folders: list[str],
        recursive_search: bool,
        include_near_duplicates: bool,
        match_mode: str,
        max_total_files: int,
        max_pairwise_checks: int,
        prefer_numbered_sequence: bool,
        prefer_higher_resolution: bool,
        prefer_less_lossy_compression: bool,
        prefer_larger_file_size: bool,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(text("DIALOG_BULK_DEDUPE_TITLE"))
        self.resize(860, 680)

        layout = QVBoxLayout(self)

        intro = QLabel(text("BULK_DEDUPE_INTRO"))
        intro.setWordWrap(True)
        layout.addWidget(intro)

        folders_label = QLabel(text("BULK_DEDUPE_SOURCE_FOLDERS_LABEL"))
        layout.addWidget(folders_label)

        self.folder_list = BulkFolderListWidget()
        self.folder_list.setToolTip(TOOLTIPS["BULK_DEDUPE_SOURCE_FOLDERS"])
        self.folder_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        for folder in source_folders:
            self.folder_list.add_folder(folder)
        layout.addWidget(self.folder_list, 1)

        folder_buttons_row = QHBoxLayout()
        add_folder_button = QPushButton(text("BUTTON_ADD_FOLDER"))
        add_folder_button.setToolTip(TOOLTIPS["BULK_DEDUPE_ADD_FOLDER"])
        add_folder_button.clicked.connect(self.folder_list.browse_for_folder)
        remove_folder_button = QPushButton(text("BUTTON_REMOVE_SELECTED_FOLDER"))
        remove_folder_button.setToolTip(TOOLTIPS["BULK_DEDUPE_REMOVE_SELECTED_FOLDER"])
        remove_folder_button.clicked.connect(self.folder_list.remove_selected_folders)
        clear_folders_button = QPushButton(text("BUTTON_CLEAR_FOLDER_LIST"))
        clear_folders_button.setToolTip(TOOLTIPS["BULK_DEDUPE_CLEAR_FOLDER_LIST"])
        clear_folders_button.clicked.connect(self.folder_list.clear)
        folder_buttons_row.addWidget(add_folder_button)
        folder_buttons_row.addWidget(remove_folder_button)
        folder_buttons_row.addWidget(clear_folders_button)
        folder_buttons_row.addStretch(1)
        layout.addLayout(folder_buttons_row)

        self._add_shared_scan_options(
            layout,
            recursive_search=recursive_search,
            include_near_duplicates=include_near_duplicates,
            match_mode=match_mode,
            max_total_files=max_total_files,
            max_pairwise_checks=max_pairwise_checks,
            allow_similar_mode=True,
        )
        self._add_rules_section(
            layout,
            prefer_numbered_sequence=prefer_numbered_sequence,
            prefer_higher_resolution=prefer_higher_resolution,
            prefer_less_lossy_compression=prefer_less_lossy_compression,
            prefer_larger_file_size=prefer_larger_file_size,
        )

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_button = button_box.button(QDialogButtonBox.Ok)
        if ok_button is not None:
            ok_button.setText(text("BUTTON_SCAN_DUPLICATES"))
        button_box.accepted.connect(self._validate_and_accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _validate_and_accept(self) -> None:
        if not self.source_folders():
            QMessageBox.warning(
                self,
                text("DIALOG_BULK_DEDUPE_TITLE"),
                text("DIALOG_BULK_DEDUPE_EMPTY_BODY"),
            )
            return
        self.accept()

    def source_folders(self) -> list[Path]:
        return self.folder_list.folder_paths()

    def options(self) -> BulkDedupeOptions:
        return BulkDedupeOptions(
            recursive=self.recursive_checkbox.isChecked(),
            include_near_duplicates=self.include_near_duplicates_checkbox.isChecked(),
            confidence_threshold=ADVANCED_DEDUPE_MATCH_MODE_THRESHOLDS.get(
                self.match_mode(),
                DEDUPE_MATCH_MODE_THRESHOLDS["strict"],
            ),
            max_total_files=int(self.max_total_files_spin.value()),
            max_pairwise_checks=int(self.max_pairwise_checks_spin.value()),
            ruleset=self._ruleset(),
        )


class SetAnalysisDialog(QDialog, _ScanOptionsMixin, _RuleOptionsMixin):
    """Collect two-set analysis inputs and shared duplicate-analysis options."""

    def __init__(
        self,
        set_1_folders: list[str],
        set_2_folders: list[str],
        recursive_search: bool,
        include_near_duplicates: bool,
        match_mode: str,
        max_total_files: int,
        max_pairwise_checks: int,
        prefer_numbered_sequence: bool,
        prefer_higher_resolution: bool,
        prefer_less_lossy_compression: bool,
        prefer_larger_file_size: bool,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(text("DIALOG_SET_ANALYSIS_TITLE"))
        self.resize(980, 760)

        layout = QVBoxLayout(self)
        intro = QLabel(text("SET_ANALYSIS_INTRO"))
        intro.setWordWrap(True)
        layout.addWidget(intro)

        sets_row = QHBoxLayout()
        self.set_1_list = self._build_source_panel(
            sets_row,
            title=text("SET_ANALYSIS_SET_1_LABEL"),
            initial_folders=set_1_folders,
            tooltip_key="SET_ANALYSIS_SET_1_FOLDERS",
        )
        self.set_2_list = self._build_source_panel(
            sets_row,
            title=text("SET_ANALYSIS_SET_2_LABEL"),
            initial_folders=set_2_folders,
            tooltip_key="SET_ANALYSIS_SET_2_FOLDERS",
        )
        layout.addLayout(sets_row, 1)

        self._add_shared_scan_options(
            layout,
            recursive_search=recursive_search,
            include_near_duplicates=include_near_duplicates,
            match_mode=match_mode,
            max_total_files=max_total_files,
            max_pairwise_checks=max_pairwise_checks,
        )
        self._add_rules_section(
            layout,
            prefer_numbered_sequence=prefer_numbered_sequence,
            prefer_higher_resolution=prefer_higher_resolution,
            prefer_less_lossy_compression=prefer_less_lossy_compression,
            prefer_larger_file_size=prefer_larger_file_size,
        )

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_button = button_box.button(QDialogButtonBox.Ok)
        if ok_button is not None:
            ok_button.setText(text("BUTTON_ANALYZE_SETS"))
        button_box.accepted.connect(self._validate_and_accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _build_source_panel(
        self,
        parent_layout: QHBoxLayout,
        *,
        title: str,
        initial_folders: list[str],
        tooltip_key: str,
    ) -> BulkFolderListWidget:
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)

        label = QLabel(title)
        container_layout.addWidget(label)

        folder_list = BulkFolderListWidget()
        folder_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        folder_list.setToolTip(TOOLTIPS[tooltip_key])
        for folder in initial_folders:
            folder_list.add_folder(folder)
        container_layout.addWidget(folder_list, 1)

        buttons_row = QHBoxLayout()
        add_button = QPushButton(text("BUTTON_ADD_FOLDER"))
        add_button.clicked.connect(folder_list.browse_for_folder)
        remove_button = QPushButton(text("BUTTON_REMOVE_SELECTED_FOLDER"))
        remove_button.clicked.connect(folder_list.remove_selected_folders)
        clear_button = QPushButton(text("BUTTON_CLEAR_FOLDER_LIST"))
        clear_button.clicked.connect(folder_list.clear)
        buttons_row.addWidget(add_button)
        buttons_row.addWidget(remove_button)
        buttons_row.addWidget(clear_button)
        container_layout.addLayout(buttons_row)
        parent_layout.addWidget(container, 1)
        return folder_list

    def set_1_folders(self) -> list[Path]:
        return self.set_1_list.folder_paths()

    def set_2_folders(self) -> list[Path]:
        return self.set_2_list.folder_paths()

    def _validate_and_accept(self) -> None:
        if not self.set_1_folders() or not self.set_2_folders():
            QMessageBox.warning(
                self,
                text("DIALOG_SET_ANALYSIS_TITLE"),
                text("DIALOG_SET_ANALYSIS_EMPTY_BODY"),
            )
            return
        self.accept()

    def options(self) -> SetAnalysisOptions:
        return SetAnalysisOptions(
            recursive=self.recursive_checkbox.isChecked(),
            include_near_duplicates=self.include_near_duplicates_checkbox.isChecked(),
            confidence_threshold=DEDUPE_MATCH_MODE_THRESHOLDS.get(self.match_mode(), 0.97),
            max_total_files=int(self.max_total_files_spin.value()),
            max_pairwise_checks=int(self.max_pairwise_checks_spin.value()),
            ruleset=self._ruleset(),
        )


class SetAnalysisResultsDialog(QDialog):
    """Review set-analysis classifications before building a consolidation plan."""

    _PREVIEW_THUMB_SIZE = QSize(72, 72)
    _CLASSIFICATION_STYLES = {
        "best": (text("SET_ANALYSIS_CLASSIFICATION_BEST"), "#1f6f3f", "#dff6e7"),
        "exclusive": (text("SET_ANALYSIS_CLASSIFICATION_EXCLUSIVE"), "#255d9b", "#e0efff"),
        "duplicate": (text("SET_ANALYSIS_CLASSIFICATION_DUPLICATE"), "#8b2b65", "#fde2f4"),
    }

    def __init__(self, analysis_result, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(text("DIALOG_SET_ANALYSIS_RESULTS_TITLE"))
        self.resize(1320, 760)
        self._result = analysis_result
        self._clusters = list(analysis_result.clusters)
        self._preview_cache = ScaledPixmapCache()

        layout = QVBoxLayout(self)
        summary_text = text("SET_ANALYSIS_RESULTS_SUMMARY").format(
            set1_files=len(analysis_result.scanned_set1_paths),
            set2_files=len(analysis_result.scanned_set2_paths),
            clusters=len(self._clusters),
            best=analysis_result.best_count,
            exclusive=analysis_result.exclusive_count,
            duplicates=analysis_result.duplicate_count,
        )
        if analysis_result.truncated_by_file_limit or analysis_result.duplicate_scan_truncated:
            summary_text += text("SET_ANALYSIS_RESULTS_TRUNCATED_SUFFIX")
        summary = QLabel(summary_text)
        summary.setWordWrap(True)
        layout.addWidget(summary)

        top_row = QHBoxLayout()
        self._set_1_list = self._build_thumb_list(reorderable=False)
        self._set_2_list = self._build_thumb_list(reorderable=False)
        top_row.addWidget(self._wrap_list_group(text("SET_ANALYSIS_SET_1_LABEL"), self._set_1_list), 1)
        top_row.addWidget(self._wrap_list_group(text("SET_ANALYSIS_SET_2_LABEL"), self._set_2_list), 1)
        layout.addLayout(top_row, 1)

        action_row = QHBoxLayout()
        self._swap_selected_btn = QPushButton(text("SET_ANALYSIS_SWAP_SELECTED_BUTTON"))
        self._swap_selected_btn.setToolTip(TOOLTIPS["SET_ANALYSIS_SWAP_SURVIVOR"])
        self._swap_selected_btn.clicked.connect(self._swap_selected_item_into_final)
        action_hint = QLabel(text("SET_ANALYSIS_SWAP_SELECTED_HINT"))
        action_hint.setWordWrap(True)
        action_row.addWidget(self._swap_selected_btn)
        action_row.addWidget(action_hint, 1)
        layout.addLayout(action_row)

        self._final_set_list = self._build_thumb_list(reorderable=True)
        final_group = self._wrap_list_group(text("SET_ANALYSIS_FINAL_SET_LABEL"), self._final_set_list)
        layout.addWidget(final_group, 1)

        final_hint = QLabel(text("SET_ANALYSIS_FINAL_SET_HINT"))
        final_hint.setWordWrap(True)
        layout.addWidget(final_hint)

        self._populate_set_lists()
        self._populate_final_strip()
        self._update_swap_button_state()

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_button = button_box.button(QDialogButtonBox.Ok)
        if ok_button is not None:
            ok_button.setText(text("BUTTON_CONSOLIDATE_SET"))
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def build_plan(self, destination_folder: Path) -> ConsolidationPlan:
        reviewed_result = replace(self._result, clusters=tuple(self._clusters))
        plan = build_set_consolidation_plan(reviewed_result, destination_folder)
        order_index = {
            path_key: index
            for index, path_key in enumerate(self._final_set_order_keys())
        }
        ordered_entries = tuple(
            sorted(
                plan.move_entries,
                key=lambda entry: order_index.get(str(entry.source_path), len(order_index)),
            )
        )
        return replace(plan, move_entries=ordered_entries)

    def _build_thumb_list(self, *, reorderable: bool) -> QListWidget:
        widget = QListWidget()
        widget.setSelectionMode(QAbstractItemView.SingleSelection)
        widget.setViewMode(QListView.IconMode)
        widget.setFlow(QListView.LeftToRight)
        widget.setWrapping(True)
        widget.setResizeMode(QListView.Adjust)
        widget.setMovement(QListView.Snap if reorderable else QListView.Static)
        widget.setIconSize(self._PREVIEW_THUMB_SIZE)
        widget.setGridSize(QSize(self._PREVIEW_THUMB_SIZE.width() + 38, self._PREVIEW_THUMB_SIZE.height() + 36))
        widget.setSpacing(8)
        if reorderable:
            widget.setDragDropMode(QAbstractItemView.InternalMove)
            widget.setDefaultDropAction(Qt.MoveAction)
            widget.setDragEnabled(True)
            widget.setAcceptDrops(True)
            widget.viewport().setAcceptDrops(True)
        else:
            widget.setDragDropMode(QAbstractItemView.NoDragDrop)
        widget.itemSelectionChanged.connect(self._on_any_selection_changed)
        return widget

    def _wrap_list_group(self, title: str, list_widget: QListWidget) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        label = QLabel(title)
        layout.addWidget(label)
        layout.addWidget(list_widget, 1)
        return container

    def _populate_set_lists(self) -> None:
        previous_selection = self._selected_top_path_key()
        self._set_1_list.clear()
        self._set_2_list.clear()
        for cluster_index, cluster in enumerate(self._clusters):
            for member in cluster.members:
                item = self._build_thumb_item(cluster_index, cluster, member)
                target_widget = self._set_1_list if member.set_id == 1 else self._set_2_list
                target_widget.addItem(item)

        if previous_selection:
            self._restore_selection(previous_selection)

    def _populate_final_strip(self) -> None:
        existing_order = self._final_set_order_keys()
        survivors = self._current_survivor_members()
        survivor_by_key = {str(member.path): member for member in survivors}
        ordered_keys = [path_key for path_key in existing_order if path_key in survivor_by_key]
        ordered_keys.extend(path_key for path_key in survivor_by_key if path_key not in ordered_keys)

        self._final_set_list.clear()
        for path_key in ordered_keys:
            member = survivor_by_key[path_key]
            cluster_index = self._cluster_index_for_path(member.path)
            cluster = self._clusters[cluster_index]
            self._final_set_list.addItem(self._build_thumb_item(cluster_index, cluster, member, for_final=True))

    def _build_thumb_item(
        self,
        cluster_index: int,
        cluster: SetAnalysisCluster,
        member: SetAnalysisMember,
        *,
        for_final: bool = False,
    ) -> QListWidgetItem:
        classification_label, border_color, _fill = self._CLASSIFICATION_STYLES.get(
            member.classification,
            (member.classification, "#4d4d4d", "#ffffff"),
        )
        thumb = self._thumbnail_icon(member.path, self._PREVIEW_THUMB_SIZE, QColor(border_color))
        text_value = member.path.name
        item = QListWidgetItem(thumb, text_value)
        item.setToolTip(self._item_tooltip(cluster, member, classification_label, for_final=for_final))
        item.setData(SET_ANALYSIS_PATH_ROLE, str(member.path))
        item.setData(SET_ANALYSIS_CLUSTER_ROLE, cluster_index)
        item.setData(SET_ANALYSIS_CLASS_ROLE, member.classification)
        item.setTextAlignment(Qt.AlignHCenter)
        return item

    def _item_tooltip(
        self,
        cluster: SetAnalysisCluster,
        member: SetAnalysisMember,
        classification_label: str,
        *,
        for_final: bool,
    ) -> str:
        scope_label = text("SET_ANALYSIS_SCOPE_SHARED") if cluster.spans_both_sets else text("SET_ANALYSIS_SCOPE_EXCLUSIVE")
        lines = [
            f"{text('SET_ANALYSIS_SET_BADGE').format(set_id=member.set_id)} • {classification_label}",
            member.path.name,
            str(member.path),
            self._default_reason(cluster, member),
            f"{scope_label} • {self._match_label(cluster.reason)}",
        ]
        if for_final:
            lines.append(text("SET_ANALYSIS_FINAL_SET_TOOLTIP_SUFFIX"))
        return "\n".join(line for line in lines if line)

    def _thumbnail_icon(self, path: Path, size: QSize, border_color: QColor) -> QIcon:
        pixmap = self._preview_cache.pixmap(
            path,
            QSize(max(1, size.width() - 10), max(1, size.height() - 10)),
        )
        canvas = QPixmap(size)
        canvas.fill(QColor("#111111"))
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.fillRect(canvas.rect(), QColor("#181818"))
        pen = QPen(border_color)
        pen.setWidth(4)
        painter.setPen(pen)
        painter.drawRoundedRect(canvas.rect().adjusted(2, 2, -2, -2), 8, 8)
        if pixmap is not None:
            x = (size.width() - pixmap.width()) // 2
            y = (size.height() - pixmap.height()) // 2
            painter.drawPixmap(x, y, pixmap)
        painter.end()
        return QIcon(canvas)

    def _swap_selected_item_into_final(self) -> None:
        selected_item = self._selected_top_item()
        if selected_item is None:
            return
        cluster_index = selected_item.data(SET_ANALYSIS_CLUSTER_ROLE)
        path_value = str(selected_item.data(SET_ANALYSIS_PATH_ROLE) or "").strip()
        if cluster_index is None or not path_value:
            return
        self._swap_cluster_survivor(int(cluster_index), Path(path_value))

    def _selected_top_item(self) -> QListWidgetItem | None:
        for widget in (self._set_1_list, self._set_2_list):
            selected = widget.selectedItems()
            if selected:
                return selected[0]
        return None

    def _selected_top_path_key(self) -> str | None:
        selected_item = self._selected_top_item()
        if selected_item is None:
            return None
        return str(selected_item.data(SET_ANALYSIS_PATH_ROLE) or "").strip() or None

    def _restore_selection(self, path_key: str) -> None:
        for widget in (self._set_1_list, self._set_2_list):
            for index in range(widget.count()):
                item = widget.item(index)
                if item is None:
                    continue
                if str(item.data(SET_ANALYSIS_PATH_ROLE) or "") == path_key:
                    widget.setCurrentItem(item)
                    item.setSelected(True)
                    return

    def _final_set_order_keys(self) -> list[str]:
        keys: list[str] = []
        for index in range(self._final_set_list.count()):
            item = self._final_set_list.item(index)
            if item is None:
                continue
            path_key = str(item.data(SET_ANALYSIS_PATH_ROLE) or "").strip()
            if path_key:
                keys.append(path_key)
        return keys

    def _current_survivor_members(self) -> list[SetAnalysisMember]:
        survivors: list[SetAnalysisMember] = []
        for cluster in self._clusters:
            survivors.extend(
                member
                for member in cluster.members
                if member.classification in {"best", "exclusive"}
            )
        return survivors

    def _cluster_index_for_path(self, path: Path) -> int:
        for cluster_index, cluster in enumerate(self._clusters):
            if any(member.path == path for member in cluster.members):
                return cluster_index
        return -1

    def _on_any_selection_changed(self) -> None:
        sender = self.sender()
        if sender is self._set_1_list and self._set_1_list.selectedItems():
            self._set_2_list.blockSignals(True)
            self._set_2_list.clearSelection()
            self._set_2_list.blockSignals(False)
            self._final_set_list.blockSignals(True)
            self._final_set_list.clearSelection()
            self._final_set_list.blockSignals(False)
        elif sender is self._set_2_list and self._set_2_list.selectedItems():
            self._set_1_list.blockSignals(True)
            self._set_1_list.clearSelection()
            self._set_1_list.blockSignals(False)
            self._final_set_list.blockSignals(True)
            self._final_set_list.clearSelection()
            self._final_set_list.blockSignals(False)
        elif sender is self._final_set_list and self._final_set_list.selectedItems():
            for widget in (self._set_1_list, self._set_2_list):
                widget.blockSignals(True)
                widget.clearSelection()
                widget.blockSignals(False)
        self._update_swap_button_state()

    def _update_swap_button_state(self) -> None:
        selected_item = self._selected_top_item()
        if selected_item is None:
            self._swap_selected_btn.setEnabled(False)
            return
        classification = str(selected_item.data(SET_ANALYSIS_CLASS_ROLE) or "")
        self._swap_selected_btn.setEnabled(classification == "duplicate")

    def _swap_cluster_survivor(self, cluster_index: int, new_survivor_path: Path) -> None:
        if cluster_index < 0 or cluster_index >= len(self._clusters):
            return
        cluster = self._clusters[cluster_index]
        if new_survivor_path == cluster.survivor_path:
            return

        updated_members: list[SetAnalysisMember] = []
        for member in cluster.members:
            if member.path == new_survivor_path:
                classification = "best" if cluster.spans_both_sets else "exclusive"
            else:
                classification = "duplicate"
            updated_members.append(replace(member, classification=classification))

        self._clusters[cluster_index] = replace(
            cluster,
            survivor_path=new_survivor_path,
            survivor_reason=text("SET_ANALYSIS_RESULTS_REASON_MANUAL"),
            members=tuple(sorted(updated_members, key=lambda member: (member.path != new_survivor_path, str(member.path)))),
        )
        self._populate_set_lists()
        self._populate_final_strip()
        self._restore_selection(str(new_survivor_path))
        self._update_swap_button_state()

    def _match_label(self, reason: str) -> str:
        if reason == "exact_sha256":
            return text("SET_ANALYSIS_MATCH_EXACT")
        if reason == "near_similarity":
            return text("SET_ANALYSIS_MATCH_NEAR")
        return text("SET_ANALYSIS_MATCH_UNMATCHED")

    def _default_reason(self, cluster: SetAnalysisCluster, member: SetAnalysisMember) -> str:
        if member.classification == "exclusive" and not cluster.spans_both_sets:
            return text("SET_ANALYSIS_RESULTS_REASON_ONLY_IN_SET").format(set_id=member.set_id)
        if member.classification == "duplicate":
            return text("SET_ANALYSIS_RESULTS_REASON_DUPLICATE")
        return cluster.survivor_reason or text("BULK_RESULTS_KEEPER_REASON_FALLBACK")


class SetConsolidationDialog(QDialog):
    """Collect destination and final confirmation details for Set Analysis."""

    def __init__(
        self,
        plan: ConsolidationPlan,
        open_after: bool,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(text("DIALOG_SET_CONSOLIDATION_TITLE"))
        self.resize(760, 280)

        layout = QVBoxLayout(self)
        summary = QLabel(
            text("DIALOG_SET_CONSOLIDATION_SUMMARY").format(
                move_count=len(plan.move_entries),
                trash_count=len(plan.trash_paths),
                conflict_count=plan.conflict_count,
                destination=str(plan.destination_folder),
            )
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)

        form = QFormLayout()
        destination_row = QHBoxLayout()
        self.destination_input = QLineEdit(str(plan.destination_folder))
        self.destination_input.setToolTip(TOOLTIPS["SET_ANALYSIS_DESTINATION_FOLDER"])
        browse_button = QPushButton(text("BUTTON_BROWSE"))
        browse_button.clicked.connect(self._browse_destination)
        destination_row.addWidget(self.destination_input, 1)
        destination_row.addWidget(browse_button)
        form.addRow(text("SET_ANALYSIS_DESTINATION_FOLDER_LABEL"), destination_row)

        self.open_after_checkbox = QCheckBox(text("SET_ANALYSIS_OPEN_AFTER_CHECKBOX"))
        self.open_after_checkbox.setChecked(bool(open_after))
        self.open_after_checkbox.setToolTip(TOOLTIPS["SET_ANALYSIS_OPEN_AFTER"])
        form.addRow(self.open_after_checkbox)
        layout.addLayout(form)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_button = button_box.button(QDialogButtonBox.Ok)
        if ok_button is not None:
            ok_button.setText(text("BUTTON_EXECUTE_CONSOLIDATION"))
        button_box.accepted.connect(self._validate_and_accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _browse_destination(self) -> None:
        current = Path(self.destination_input.text().strip())
        start_dir = str(current) if current.exists() and current.is_dir() else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, text("DIALOG_SELECT_IMAGE_FOLDER"), start_dir)
        if folder:
            self.destination_input.setText(folder)

    def _validate_and_accept(self) -> None:
        if not self.destination_input.text().strip():
            QMessageBox.warning(
                self,
                text("DIALOG_SET_CONSOLIDATION_TITLE"),
                text("DIALOG_SET_CONSOLIDATION_NO_DESTINATION_BODY"),
            )
            return
        self.accept()

    def destination_folder(self) -> Path:
        return Path(self.destination_input.text().strip())

    def open_after(self) -> bool:
        return self.open_after_checkbox.isChecked()


class BulkDedupeResultsDialog(QDialog):
    """Review consolidated bulk duplicate actions before one-shot trashing."""

    _PREVIEW_THUMB_SIZE = QSize(56, 56)

    def __init__(self, scan_result: BulkDuplicateScanResult, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(text("DIALOG_BULK_RESULTS_TITLE"))
        self.resize(1240, 700)
        self._groups = list(scan_result.groups)
        self._preview_cache = ScaledPixmapCache()

        layout = QVBoxLayout(self)

        summary_text = text("BULK_RESULTS_SUMMARY").format(
            files=len(scan_result.scanned_paths),
            folders=len(scan_result.source_folders),
            groups=len(scan_result.groups),
            duplicates=scan_result.duplicate_count,
        )
        if scan_result.truncated_by_file_limit or scan_result.duplicate_scan.truncated:
            summary_text += text("BULK_RESULTS_TRUNCATED_SUFFIX")

        summary = QLabel(summary_text)
        summary.setWordWrap(True)
        layout.addWidget(summary)

        rows = scan_result.duplicate_count
        self._table = QTableWidget(rows, 7)
        self._table.setHorizontalHeaderLabels(list(text_tuple("BULK_RESULTS_TABLE_HEADERS")))
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(78)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._table.setSelectionBehavior(QTableWidget.SelectRows)
        self._table.setSelectionMode(QTableWidget.SingleSelection)
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Fixed)
        self._table.horizontalHeader().setSectionResizeMode(6, QHeaderView.Fixed)
        self._table.setColumnWidth(5, 154)
        self._table.setColumnWidth(6, 82)

        self._populate_table()
        layout.addWidget(self._table, 1)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_button = button_box.button(QDialogButtonBox.Ok)
        if ok_button is not None:
            ok_button.setText(text("BUTTON_MOVE_LOSERS_TO_RECYCLE_BIN"))
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def duplicate_paths_to_trash(self) -> list[Path]:
        paths: list[Path] = []
        for group in self._groups:
            paths.extend(group.duplicate_paths)
        return paths

    def _populate_table(self) -> None:
        total_rows = sum(len(group.duplicate_paths) for group in self._groups)
        self._table.setRowCount(total_rows)
        self._table.clearContents()

        row = 0
        for group_index, group in enumerate(self._groups):
            match_label = "Exact" if group.reason == "exact_sha256" else "Near"
            confidence_label = f"{group.confidence:.2f}"
            keeper_text = str(group.keeper_path)
            keeper_reason = group.keeper_reason or text("BULK_RESULTS_KEEPER_REASON_FALLBACK")
            for duplicate_path in group.duplicate_paths:
                self._table.setItem(row, 0, QTableWidgetItem(keeper_text))
                self._table.setItem(row, 1, QTableWidgetItem(str(duplicate_path)))
                self._table.setItem(row, 2, QTableWidgetItem(match_label))
                self._table.setItem(row, 3, QTableWidgetItem(keeper_reason))
                self._table.setItem(row, 4, QTableWidgetItem(confidence_label))
                self._table.setCellWidget(
                    row,
                    5,
                    self._build_preview_pair_widget(group.keeper_path, duplicate_path),
                )
                self._table.setCellWidget(
                    row,
                    6,
                    self._build_swap_button(group_index, duplicate_path),
                )
                row += 1

    def _build_swap_button(self, group_index: int, duplicate_path: Path) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(0)

        button = QPushButton(text("BUTTON_SWAP_KEEPER"))
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setFlat(True)
        button.setStyleSheet(
            "QPushButton {"
            "background: transparent;"
            "border: none;"
            "color: #6f7b8a;"
            "font-size: 11px;"
            "padding: 2px 4px;"
            "text-transform: lowercase;"
            "}"
            "QPushButton:hover {"
            "color: #9aa7b7;"
            "text-decoration: underline;"
            "}"
        )
        button.setToolTip(TOOLTIPS["BULK_RESULTS_SWAP_KEEPER"])
        button.clicked.connect(
            lambda _checked=False, idx=group_index, path=duplicate_path: self._swap_group_keeper(
                idx,
                path,
            )
        )
        layout.addWidget(button, 0, Qt.AlignCenter)
        return container

    def _swap_group_keeper(self, group_index: int, new_keeper_path: Path) -> None:
        if group_index < 0 or group_index >= len(self._groups):
            return

        group = self._groups[group_index]
        if new_keeper_path == group.keeper_path or new_keeper_path not in group.duplicate_paths:
            return

        updated_duplicates = (group.keeper_path,) + tuple(
            path for path in group.duplicate_paths if path != new_keeper_path
        )
        self._groups[group_index] = replace(
            group,
            keeper_path=new_keeper_path,
            duplicate_paths=updated_duplicates,
            keeper_reason=text("BULK_RESULTS_KEEPER_REASON_MANUAL"),
        )
        self._populate_table()

    def _build_preview_pair_widget(self, keeper_path: Path, duplicate_path: Path) -> QWidget:
        container = QWidget()
        container.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        row = QHBoxLayout(container)
        row.setContentsMargins(6, 4, 6, 4)
        row.setSpacing(6)
        row.addWidget(self._build_preview_thumb_label(keeper_path))
        row.addWidget(self._build_preview_thumb_label(duplicate_path))

        return container

    def _build_preview_thumb_label(self, path: Path) -> QLabel:
        label = QLabel()
        label.setAlignment(Qt.AlignCenter)
        label.setFixedSize(self._PREVIEW_THUMB_SIZE)
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        label.setStyleSheet(
            "QLabel {"
            "background: #171717;"
            "border: 1px solid #3b3f46;"
            "border-radius: 4px;"
            "color: #8e99a8;"
            "font-size: 10px;"
            "font-style: italic;"
            "}"
        )

        pixmap = self._preview_cache.pixmap(path, self._PREVIEW_THUMB_SIZE)
        if pixmap is None:
            label.setText("N/A")
        else:
            label.setPixmap(pixmap)
            label.setText("")

        return label
