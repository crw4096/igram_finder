#!/usr/bin/env python3
"""
igram_finder_qt.py

Qt (PySide6) GUI for igram_finder.py — auto-detect the mirror aperture in Bath
interferogram images and write DFTFringe .oln files.

Layout
------
Left panel  : directory list, detection options, Run/Cancel + progress, log.
Right panel : image list (top) + preview (bottom).
              Tick/untick images to include them in a run (click the box,
              Space, or double-click).  Selecting an image shows it at full
              resolution with the detected outline, central hole and spot
              regions drawn on top.  Mouse wheel zooms, drag pans.
"""

import io
import json
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import (
    QAction, QBrush, QColor, QFontDatabase, QImage, QKeySequence, QPainter,
    QPen, QPixmap, QPolygonF,
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QGraphicsEllipseItem,
    QGraphicsItemGroup, QGraphicsLineItem, QGraphicsPixmapItem,
    QGraphicsPolygonItem, QGraphicsScene, QGraphicsView, QGroupBox,
    QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
    QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSplitter,
    QSplitterHandle, QVBoxLayout, QWidget,
)

from igram_finder import (
    LOW_FRINGE_SCORE,
    SPOT_THRESHOLD,
    _second_pass,
    detect_mirror,
    format_detection,
    load_oln_circle,
    load_oln_hole,
    load_oln_regions,
    write_detection,
)

# ── status symbols and colours shown in the image list ───────────────────────
_SYM = {
    "pending":    "[ ]",
    "running":    "[…]",
    "ok":         "[✓]",
    "low-fringe": "[~]",
    "skipped":    "[S]",
    "failed":     "[!]",
}
_STATUS_COLOR = {
    "running":    QColor(0, 90, 200),
    "low-fringe": QColor(170, 110, 0),
    "failed":     QColor(200, 0, 0),
}
_EXCLUDED_COLOR = QColor(150, 150, 150)

# overlay colours (match the Tk GUI)
_OUTLINE_COLOR = QColor(0, 220, 0)
_HOLE_COLOR = QColor(220, 220, 0)
_SPOT_COLOR = QColor(255, 0, 0)

_JPEG_SUFFIXES = (".jpg", ".jpeg")


# ── persisted GUI state (shared with the Tk GUI) ─────────────────────────────

_CONFIG_PATH = Path.home() / ".igram_finder_gui.json"


def _load_last_dir() -> Optional[str]:
    """Return the last directory the user browsed to, if still valid."""
    try:
        data = json.loads(_CONFIG_PATH.read_text())
        last = data.get("last_dir")
        if last and Path(last).is_dir():
            return last
    except (OSError, ValueError):
        pass
    return None


def _save_last_dir(path: str) -> None:
    try:
        _CONFIG_PATH.write_text(json.dumps({"last_dir": path}))
    except OSError:
        pass


def _jpeg_count(d: Path) -> int:
    try:
        return sum(1 for p in d.iterdir()
                   if p.is_file() and p.suffix.lower() in _JPEG_SUFFIXES)
    except PermissionError:
        return 0


def _empty_result() -> dict:
    return {
        "status": "pending", "included": True,
        "cx": None, "cy": None, "radius": None, "radius_y": None,
        "hole": None, "fringe_score": None, "regions": None,
    }


# ── stdout capture → Qt signal ────────────────────────────────────────────────

class _LineStream(io.TextIOBase):
    """Write-only stream that hands each complete line to `emit`."""

    def __init__(self, emit) -> None:
        self._emit = emit
        self._buf = ""

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._emit(line)
        return len(s)

    def flush(self) -> None:
        if self._buf:
            self._emit(self._buf)
            self._buf = ""


# ── detection worker thread ──────────────────────────────────────────────────

class DetectionWorker(QThread):
    """
    Runs detection over the selected images in a background thread.

    The QThread object itself lives in the GUI thread, so signals emitted from
    run() are delivered to GUI slots as queued (thread-safe) calls.
    """

    log = Signal(str)
    status = Signal(object, str)            # (Path, status)
    result = Signal(object, dict, str)      # (Path, fields, status)
    progress = Signal(int, int)             # (done, total)

    def __init__(self, jobs: list[tuple[Path, list[Path]]], opts: dict) -> None:
        super().__init__()
        self._jobs = jobs        # [(directory, [images in order]), ...]
        self._opts = opts        # snapshot of the option widgets
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        o = self._opts
        total = sum(len(imgs) for _, imgs in self._jobs)
        done = 0
        stream = _LineStream(self.log.emit)
        old_stdout = sys.stdout
        sys.stdout = stream
        try:
            for directory, images in self._jobs:
                if self._cancel.is_set():
                    break
                self.log.emit(f"\n─── {directory} ───")

                prev_circle: Optional[tuple[float, float, float]] = None
                prev_spots: list = []
                all_results: list = []

                for img_path in images:
                    if self._cancel.is_set():
                        break
                    self.status.emit(img_path, "running")
                    prev_circle, prev_spots = self._process_one(
                        img_path, prev_circle, prev_spots, all_results)
                    done += 1
                    self.progress.emit(done, total)

                if o["re_look"] and all_results and not self._cancel.is_set():
                    print("\n─── Re-look (second pass) ───")
                    updated = _second_pass(all_results, scale=o["scale"],
                                           dry_run=o["dry_run"], ellipse=o["ellipse"])
                    for img_path, det in updated:
                        self.result.emit(img_path, det._asdict(), self._status_of(det))
        finally:
            stream.flush()
            sys.stdout = old_stdout

    @staticmethod
    def _status_of(det) -> str:
        return "low-fringe" if det.fringe_score < LOW_FRINGE_SCORE else "ok"

    def _process_one(self, img_path: Path, prev_circle, prev_spots, all_results):
        """
        Detect (or skip) one image.  Appends successful detections to
        `all_results` and returns the (prev_circle, prev_spots) to seed the
        next image with.
        """
        o = self._opts
        oln_path = img_path.with_suffix(".oln")

        # skip if .oln exists and not force/compare; seed the chain from it
        if oln_path.exists() and not o["force"] and not o["compare"]:
            existing = load_oln_circle(oln_path)
            spots = load_oln_regions(oln_path)
            if existing:
                cx, cy, r = existing
                prev_circle = existing
                self.result.emit(img_path, {
                    "cx": cx, "cy": cy, "radius": r, "radius_y": r,
                    "hole": load_oln_hole(oln_path),
                    "fringe_score": None, "regions": spots,
                }, "skipped")
            else:
                self.status.emit(img_path, "skipped")
            print(f"  {img_path.name}: skipped (already has .oln)")
            return prev_circle, spots

        print(f"  {img_path.name}: detecting…", end="", flush=True)
        det = detect_mirror(
            img_path,
            scale=o["scale"],
            threshold=o["threshold"],
            prev_circle=prev_circle,
            jump_warn=o["jump_warn"],
            find_spots=o["find_spots"],
            spot_threshold=o["spot_threshold"],
            prev_spots=prev_spots,
            center_hole=o["center_hole"],
            ellipse=o["ellipse"],
        )
        if det is None:
            print(" FAILED")
            self.status.emit(img_path, "failed")
            return prev_circle, prev_spots

        tag = " [dry-run]" if o["dry_run"] else ""
        print(f"{format_detection(det)}{tag}")
        if not o["dry_run"] and not o["compare"]:
            write_detection(oln_path, det)
        all_results.append((img_path, det))
        self.result.emit(img_path, det._asdict(), self._status_of(det))
        return (det.cx, det.cy, det.radius), det.regions


# ── splitter with a visible grip ─────────────────────────────────────────────

class _GripHandle(QSplitterHandle):
    """Splitter handle drawn as a bar with a row of grip dots; highlights on hover."""

    def __init__(self, orientation, parent) -> None:
        super().__init__(orientation, parent)
        self.setAttribute(Qt.WA_Hover)
        self.setToolTip("Drag to resize")

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pal = self.palette()
        hover = self.underMouse()
        p.fillRect(self.rect(), pal.highlight().color().lighter(170) if hover
                   else pal.window().color().darker(110))
        dot = pal.highlight().color() if hover else pal.windowText().color().lighter(250)
        p.setPen(Qt.NoPen)
        p.setBrush(dot)
        c = self.rect().center()
        n, gap, rad = 7, 6.0, 1.6
        for i in range(n):
            off = (i - (n - 1) / 2) * gap
            pt = QPointF(c.x() + 0.5, c.y() + off + 0.5) if self.orientation() == Qt.Horizontal \
                else QPointF(c.x() + off + 0.5, c.y() + 0.5)
            p.drawEllipse(pt, rad, rad)

    def enterEvent(self, event) -> None:
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.update()
        super().leaveEvent(event)


class GripSplitter(QSplitter):
    """QSplitter whose handles are wide enough to find and show a grip."""

    def __init__(self, orientation, parent: Optional[QWidget] = None) -> None:
        super().__init__(orientation, parent)
        self.setHandleWidth(9)
        self.setChildrenCollapsible(False)

    def createHandle(self) -> QSplitterHandle:
        return _GripHandle(self.orientation(), self)


# ── zoomable image preview ───────────────────────────────────────────────────

class ImageView(QGraphicsView):
    """
    Full-resolution image with vector overlays.  Mouse wheel zooms about the
    cursor, left-drag pans, double-click re-fits to the outline.

    Overlay coordinates follow OpenCV's convention (pixel centres at integer
    coordinates), while a QGraphicsPixmapItem puts pixel (i, j) in the square
    [i, i+1) × [j, j+1); overlays are therefore shifted by half a pixel so
    that they line up exactly when zoomed in.
    """

    cursor_moved = Signal(float, float)   # image coords; (-1, -1) when outside
    zoom_changed = Signal(float)          # screen pixels per image pixel

    _MIN_SCALE = 0.02
    _MAX_SCALE = 32.0

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setTransformationMode(Qt.SmoothTransformation)
        self._scene.addItem(self._pixmap_item)
        self._overlay = QGraphicsItemGroup()
        self._overlay.setPos(0.5, 0.5)
        self._scene.addItem(self._overlay)

        self._outline_rect: Optional[QRectF] = None
        # "outline" / "image" re-fit automatically on new images and resizes;
        # None means the user zoomed by hand, and that view is kept while
        # stepping through images (handy for comparing one edge across frames)
        self._fit_mode: Optional[str] = "outline"

        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setBackgroundBrush(QBrush(QColor(26, 26, 26)))
        self.setMouseTracking(True)
        self.setMinimumSize(200, 200)

    # -- content -----------------------------------------------------------

    def set_image(self, img: Optional[QImage]) -> None:
        if img is None:
            self._pixmap_item.setPixmap(QPixmap())
            self._scene.setSceneRect(QRectF())
            return
        self._pixmap_item.setPixmap(QPixmap.fromImage(img))
        # generous margin so the image can be panned partly off-screen
        w, h = img.width(), img.height()
        self._scene.setSceneRect(QRectF(-w * 0.5, -h * 0.5, w * 2, h * 2))

    def set_overlay(self, info: dict) -> None:
        for item in self._overlay.childItems():
            self._overlay.removeFromGroup(item)
            self._scene.removeItem(item)
        self._outline_rect = None

        cx, cy, r = info.get("cx"), info.get("cy"), info.get("radius")
        if cx is None or cy is None or r is None:
            return
        ry = info.get("radius_y") or r

        def pen(color: QColor, width: float = 2.0) -> QPen:
            p = QPen(color, width)
            p.setCosmetic(True)          # constant on-screen width at any zoom
            return p

        outline = QGraphicsEllipseItem(cx - r, cy - ry, 2 * r, 2 * ry)
        outline.setPen(pen(_OUTLINE_COLOR))
        self._overlay.addToGroup(outline)

        arm = max(10.0, r * 0.03)
        for x1, y1, x2, y2 in ((cx - arm, cy, cx + arm, cy), (cx, cy - arm, cx, cy + arm)):
            line = QGraphicsLineItem(x1, y1, x2, y2)
            line.setPen(pen(_OUTLINE_COLOR, 1.5))
            self._overlay.addToGroup(line)

        hole = info.get("hole")
        if hole:
            hx, hy, hr = hole
            h_item = QGraphicsEllipseItem(hx - hr, hy - hr, 2 * hr, 2 * hr)
            h_item.setPen(pen(_HOLE_COLOR))
            self._overlay.addToGroup(h_item)

        for poly in info.get("regions") or []:
            if len(poly) >= 2:
                p_item = QGraphicsPolygonItem(
                    QPolygonF([QPointF(v["x"], v["y"]) for v in poly]))
                p_item.setPen(pen(_SPOT_COLOR))
                self._overlay.addToGroup(p_item)

        m = r * 0.10
        self._outline_rect = QRectF(cx - r - m + 0.5, cy - ry - m + 0.5,
                                    2 * (r + m), 2 * (ry + m))

    # -- view control ------------------------------------------------------

    def fit_outline(self) -> None:
        """Zoom to the outline ± 10 % (the whole image if there is none yet)."""
        self._fit_mode = "outline"
        rect = self._outline_rect or self._pixmap_item.boundingRect()
        if not rect.isEmpty():
            self.fitInView(rect, Qt.KeepAspectRatio)
        self._update_smoothing()

    def fit_image(self) -> None:
        self._fit_mode = "image"
        rect = self._pixmap_item.boundingRect()
        if not rect.isEmpty():
            self.fitInView(rect, Qt.KeepAspectRatio)
        self._update_smoothing()

    def actual_size(self) -> None:
        self._fit_mode = None
        center = self.mapToScene(self.viewport().rect().center())
        self.resetTransform()
        self.centerOn(center)
        self._update_smoothing()

    def refit(self) -> None:
        """Re-apply the current fit mode; a hand-set zoom is left alone."""
        if self._fit_mode == "image":
            self.fit_image()
        elif self._fit_mode == "outline":
            self.fit_outline()

    def _update_smoothing(self) -> None:
        """Called after every zoom change."""
        zoom = self.transform().m11()
        # Show individual pixels when zoomed in, so edges can be inspected.
        self._pixmap_item.setTransformationMode(
            Qt.FastTransformation if zoom >= 2.0 else Qt.SmoothTransformation)
        self.zoom_changed.emit(zoom)

    # -- events ------------------------------------------------------------

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y() / 120.0
        if not steps:
            return
        factor = 1.25 ** steps
        s = self.transform().m11()
        factor = max(self._MIN_SCALE / s, min(self._MAX_SCALE / s, factor))
        self._fit_mode = None
        self.scale(factor, factor)
        self._update_smoothing()

    def mouseDoubleClickEvent(self, event) -> None:
        self.fit_outline()

    def mouseMoveEvent(self, event) -> None:
        super().mouseMoveEvent(event)
        p = self.mapToScene(event.position().toPoint())
        if self._pixmap_item.boundingRect().contains(p):
            # report in OpenCV / .oln coordinates (pixel centres at integers)
            self.cursor_moved.emit(p.x() - 0.5, p.y() - 0.5)
        else:
            self.cursor_moved.emit(-1.0, -1.0)

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self.cursor_moved.emit(-1.0, -1.0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.refit()


# ── multi-directory picker dialog ────────────────────────────────────────────

class MultiDirDialog(QDialog):
    """Lists JPEG-containing directories under a root; multi-select."""

    def __init__(self, parent: QWidget, root_path: Path,
                 options: list[tuple[str, Path]]) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select directories")
        self.resize(560, 380)
        self._options = options

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"Root:  {root_path}"))
        lay.addWidget(QLabel("Select directories to add  "
                             "(Ctrl/Shift+click for multiple):"))

        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._list.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        for label, _ in options:
            self._list.addItem(label)
        self._list.selectAll()
        lay.addWidget(self._list)

        row = QHBoxLayout()
        b_all = QPushButton("All")
        b_all.clicked.connect(self._list.selectAll)
        b_none = QPushButton("None")
        b_none.clicked.connect(self._list.clearSelection)
        row.addWidget(b_all)
        row.addWidget(b_none)
        row.addStretch()
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.button(QDialogButtonBox.Ok).setText("Add Selected")
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        row.addWidget(box)
        lay.addLayout(row)

    def selected_paths(self) -> list[Path]:
        return [self._options[self._list.row(it)][1]
                for it in sorted(self._list.selectedItems(), key=self._list.row)]


# ── main window ──────────────────────────────────────────────────────────────

class IgramFinderWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("igram_finder")
        self.resize(1280, 820)

        # per-image state: str(path) -> dict (see _empty_result)
        self._results: dict[str, dict] = {}
        self._image_paths: list[Path] = []    # list-widget row order
        self._directories: list[Path] = []
        self._last_dir: Optional[str] = _load_last_dir()

        self._worker: Optional[DetectionWorker] = None
        self._current_img_path: Optional[Path] = None
        # (item key, time) of the last check-box toggle, so a double-click on
        # the check box itself does not toggle twice
        self._last_check_toggle: tuple[Optional[str], float] = (None, 0.0)

        self._mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)

        splitter = GripSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([340, 940])
        self.setCentralWidget(splitter)

        add_act = QAction("Add directory", self)
        add_act.setShortcut(QKeySequence.Open)
        add_act.triggered.connect(self._add_directory)
        self.addAction(add_act)

        self.statusBar().showMessage("Add a directory to begin (Ctrl+O).")

    # ── left panel ────────────────────────────────────────────────────────

    def _build_left(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        # directories
        g_dir = QGroupBox("Directories")
        gl = QVBoxLayout(g_dir)
        self._dir_list = QListWidget()
        self._dir_list.setMaximumHeight(110)
        self._dir_list.setTextElideMode(Qt.ElideMiddle)
        self._dir_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        gl.addWidget(self._dir_list)
        row = QHBoxLayout()
        b_add = QPushButton("Add…")
        b_add.setToolTip("Add a directory of JPEGs, or a parent of several "
                         "session directories (Ctrl+O)")
        b_add.clicked.connect(self._add_directory)
        b_rm = QPushButton("Remove")
        b_rm.clicked.connect(self._remove_directory)
        row.addWidget(b_add)
        row.addWidget(b_rm)
        row.addStretch()
        gl.addLayout(row)
        lay.addWidget(g_dir)

        # options
        g_opt = QGroupBox("Options")
        ol = QVBoxLayout(g_opt)
        self._opt_checks: dict[str, QCheckBox] = {}
        for key, text, tip in [
            ("force", "--force  (overwrite existing .oln)",
             "Re-detect images that already have an .oln file and overwrite it"),
            ("dry_run", "--dry-run  (detect, no files written)",
             "Detect and show results without writing any .oln files"),
            ("compare", "--compare  (test vs existing .oln)",
             "Only process images with an .oln and compare against it; "
             "nothing is written"),
            ("re_look", "--re-look  (second-pass consensus)",
             "After the first pass, re-anchor outliers on the session consensus"),
            ("no_spots", "--no-spots  (disable reflection detection)",
             "Do not look for bright internal-reflection spots"),
            ("center_hole", "--center-hole  (mirror has a central hole)",
             "Detect a central hole and write it as the .oln inside outline"),
            ("ellipse", "--ellipse  (fit ellipse, not circle)",
             "Fit an axis-aligned ellipse (radius_x and radius_y may differ)"),
        ]:
            cb = QCheckBox(text)
            cb.setToolTip(tip)
            ol.addWidget(cb)
            self._opt_checks[key] = cb

        form = QFormLayout()
        self._threshold_sb = QSpinBox()
        self._threshold_sb.setRange(0, 255)
        self._threshold_sb.setValue(20)
        self._threshold_sb.setToolTip("Brightness threshold for the outer "
                                      "illumination envelope")
        self._scale_sb = QSpinBox()
        self._scale_sb.setRange(1, 16)
        self._scale_sb.setValue(4)
        self._scale_sb.setToolTip("Downsample factor for detection "
                                  "(4 = quarter resolution)")
        self._jumpwarn_sb = QDoubleSpinBox()
        self._jumpwarn_sb.setRange(0, 500)
        self._jumpwarn_sb.setSingleStep(10)
        self._jumpwarn_sb.setDecimals(0)
        self._jumpwarn_sb.setValue(50)
        self._jumpwarn_sb.setToolTip("Warn if the centre moves more than this "
                                     "between frames")
        self._spot_sb = QDoubleSpinBox()
        self._spot_sb.setRange(0.0, 2.0)
        self._spot_sb.setSingleStep(0.05)
        self._spot_sb.setDecimals(2)
        self._spot_sb.setValue(SPOT_THRESHOLD)
        self._spot_sb.setToolTip("Brightness excess over local background to "
                                 "flag a spot (lower = more sensitive)")
        form.addRow("Threshold (0–255):", self._threshold_sb)
        form.addRow("Scale:", self._scale_sb)
        form.addRow("Jump-warn (px):", self._jumpwarn_sb)
        form.addRow("Spot-threshold:", self._spot_sb)
        ol.addLayout(form)
        lay.addWidget(g_opt)

        # run / cancel / progress
        row = QHBoxLayout()
        self._run_btn = QPushButton("Run")
        self._run_btn.clicked.connect(self._run)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._cancel)
        row.addWidget(self._run_btn)
        row.addWidget(self._cancel_btn)
        lay.addLayout(row)
        self._progress = QProgressBar()
        self._progress.setFormat("%v / %m")
        self._progress.setValue(0)
        self._progress.setMaximum(1)
        lay.addWidget(self._progress)

        # log
        g_log = QGroupBox("Log")
        ll = QVBoxLayout(g_log)
        self._log_box = QPlainTextEdit()
        self._log_box.setReadOnly(True)
        self._log_box.setFont(self._mono)
        self._log_box.setMaximumBlockCount(10000)
        self._log_box.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        ll.addWidget(self._log_box)
        lay.addWidget(g_log, stretch=1)
        return w

    # ── right panel ───────────────────────────────────────────────────────

    def _build_right(self) -> QWidget:
        split = GripSplitter(Qt.Vertical)

        # top: image list
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(4, 4, 4, 4)
        self._img_count_lbl = QLabel("Images")
        tl.addWidget(self._img_count_lbl)
        self._img_list = QListWidget()
        self._img_list.setFont(self._mono)
        self._img_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self._img_list.currentRowChanged.connect(self._on_current_row)
        self._img_list.itemChanged.connect(self._on_item_changed)
        self._img_list.itemDoubleClicked.connect(self._on_item_double_clicked)
        tl.addWidget(self._img_list)
        row = QHBoxLayout()
        for text, slot in [("Select All", lambda: self._set_all_included(True)),
                           ("Deselect All", lambda: self._set_all_included(False)),
                           ("Toggle", self._toggle_current)]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch()
        tl.addLayout(row)
        self._img_status_lbl = QLabel("")
        self._img_status_lbl.setFont(self._mono)
        self._img_status_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        tl.addWidget(self._img_status_lbl)
        split.addWidget(top)

        # bottom: preview
        bot = QWidget()
        bl = QVBoxLayout(bot)
        bl.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        row.addWidget(QLabel("Preview:"))
        for text, tip, slot in [
            ("Fit outline", "Zoom to the outline ± 10 % (or double-click the image)",
             lambda: self._view.fit_outline()),
            ("Fit image", "Show the whole image", lambda: self._view.fit_image()),
            ("1:1", "One image pixel per screen pixel", lambda: self._view.actual_size()),
        ]:
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        self._zoom_lbl = QLabel("")
        self._zoom_lbl.setFont(self._mono)
        self._zoom_lbl.setMinimumWidth(
            self._zoom_lbl.fontMetrics().horizontalAdvance("Zoom: 3200%  "))
        self._zoom_lbl.setToolTip("Screen pixels per image pixel "
                                  "(100% = 1:1; wheel to zoom)")
        row.addSpacing(8)
        row.addWidget(self._zoom_lbl)
        row.addStretch()
        self._cursor_lbl = QLabel("")
        self._cursor_lbl.setFont(self._mono)
        self._cursor_lbl.setMinimumWidth(
            self._cursor_lbl.fontMetrics().horizontalAdvance(
                "x= 0000.0  y= 0000.0   Δedge=+0000.0px  "))
        self._cursor_lbl.setToolTip("Cursor position in image pixels, and its "
                                    "distance outside (+) or inside (−) the outline")
        row.addWidget(self._cursor_lbl)
        bl.addLayout(row)
        self._view = ImageView()
        self._view.setToolTip("Wheel = zoom, drag = pan, double-click = fit outline")
        self._view.cursor_moved.connect(self._on_cursor_moved)
        self._view.zoom_changed.connect(self._on_zoom_changed)
        bl.addWidget(self._view, stretch=1)
        split.addWidget(bot)

        split.setSizes([260, 560])
        self._update_count()
        return split

    # ── directory management ──────────────────────────────────────────────

    def _add_directory(self) -> None:
        raw = QFileDialog.getExistingDirectory(
            self, "Select directory (or parent of session directories)",
            self._last_dir or "")
        if not raw:
            return
        root = Path(raw)
        self._last_dir = raw
        _save_last_dir(raw)

        # candidates: root itself + immediate subdirectories that have JPEGs
        candidates: list[tuple[str, Path]] = []
        n = _jpeg_count(root)
        if n:
            candidates.append((f".  ({n} images)", root))
        try:
            for sub in sorted(p for p in root.iterdir() if p.is_dir()):
                n = _jpeg_count(sub)
                if n:
                    candidates.append((f"{sub.name}/  ({n} images)", sub))
        except PermissionError:
            pass

        if not candidates:
            self._log(f"No JPEG images found in {root} or its subdirectories.")
            return
        if len(candidates) == 1:
            self._add_single_directory(candidates[0][1])
            return
        dlg = MultiDirDialog(self, root, candidates)
        if dlg.exec() == QDialog.Accepted:
            for d in dlg.selected_paths():
                self._add_single_directory(d)

    def _add_single_directory(self, d: Path) -> None:
        if d in self._directories:
            self._log(f"Already added: {d}")
            return
        images = sorted(p for p in d.iterdir()
                        if p.is_file() and p.suffix.lower() in _JPEG_SUFFIXES)
        if not images:
            self._log(f"No JPEG images found in {d}")
            return
        self._directories.append(d)
        d_item = QListWidgetItem(str(d))
        d_item.setToolTip(str(d))
        self._dir_list.addItem(d_item)
        for p in images:
            if p not in self._image_paths:
                self._image_paths.append(p)
                self._results.setdefault(str(p), _empty_result())
        self._log(f"Added {len(images)} image(s) from {d.name}")
        self.statusBar().clearMessage()
        self._rebuild_img_list()

    def _remove_directory(self) -> None:
        if self._worker is not None:
            self._log("Cannot remove a directory while a run is in progress.")
            return
        row = self._dir_list.currentRow()
        if row < 0:
            return
        d = self._directories.pop(row)
        self._dir_list.takeItem(row)
        self._image_paths = [p for p in self._image_paths if p.parent != d]
        if self._current_img_path is not None and self._current_img_path.parent == d:
            self._current_img_path = None
            self._view.set_image(None)
            self._view.set_overlay({})
            self._img_status_lbl.setText("")
        self._rebuild_img_list()

    # ── image list ────────────────────────────────────────────────────────

    def _is_included(self, p: Path) -> bool:
        return self._results.get(str(p), {}).get("included", True)

    def _img_label(self, p: Path) -> str:
        sym = _SYM.get(self._results[str(p)]["status"], "[ ]")
        name = f"{p.parent.name}/{p.name}" if len(self._directories) > 1 else p.name
        return f"{sym} {name}"

    def _style_item(self, item: QListWidgetItem, p: Path) -> None:
        """Set text, check box and colour of a list item (signals blocked)."""
        info = self._results[str(p)]
        item.setText(self._img_label(p))
        item.setCheckState(Qt.Checked if info["included"] else Qt.Unchecked)
        if not info["included"]:
            item.setForeground(_EXCLUDED_COLOR)
        else:
            color = _STATUS_COLOR.get(info["status"])
            item.setForeground(color if color is not None
                               else self._img_list.palette().text().color())

    def _rebuild_img_list(self) -> None:
        current = self._current_img_path
        self._img_list.blockSignals(True)
        self._img_list.clear()
        for p in self._image_paths:
            item = QListWidgetItem()
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
            item.setData(Qt.UserRole, str(p))
            self._style_item(item, p)
            self._img_list.addItem(item)
        if current in self._image_paths:
            self._img_list.setCurrentRow(self._image_paths.index(current))
        self._img_list.blockSignals(False)
        self._update_count()

    def _update_img_entry(self, p: Path) -> None:
        try:
            row = self._image_paths.index(p)
        except ValueError:
            return
        self._img_list.blockSignals(True)
        self._style_item(self._img_list.item(row), p)
        self._img_list.blockSignals(False)

    def _update_count(self) -> None:
        total = len(self._image_paths)
        inc = sum(1 for p in self._image_paths if self._is_included(p))
        self._img_count_lbl.setText(
            f"Images — {inc}/{total} selected  "
            f"(tick box, Space or double-click to include/exclude)")

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        """The user clicked a check box (or pressed Space)."""
        key = item.data(Qt.UserRole)
        info = self._results.get(key)
        if info is None:
            return
        info["included"] = item.checkState() == Qt.Checked
        self._last_check_toggle = (key, time.monotonic())
        self._update_img_entry(Path(key))
        self._update_count()

    def _on_item_double_clicked(self, item: QListWidgetItem) -> None:
        key = item.data(Qt.UserRole)
        last_key, last_t = self._last_check_toggle
        # The first click of a double-click on the check box already toggled.
        if (key == last_key and time.monotonic() - last_t
                < QApplication.doubleClickInterval() / 1000.0):
            return
        self._toggle_item(item)

    def _toggle_current(self) -> None:
        item = self._img_list.currentItem()
        if item is not None:
            self._toggle_item(item)

    def _toggle_item(self, item: QListWidgetItem) -> None:
        key = item.data(Qt.UserRole)
        info = self._results.get(key)
        if info is None:
            return
        info["included"] = not info["included"]
        self._update_img_entry(Path(key))
        self._update_count()

    def _set_all_included(self, value: bool) -> None:
        for p in self._image_paths:
            self._results[str(p)]["included"] = value
        self._rebuild_img_list()

    # ── run / cancel ──────────────────────────────────────────────────────

    def _options(self) -> dict:
        c = self._opt_checks
        return {
            "force": c["force"].isChecked(),
            "dry_run": c["dry_run"].isChecked(),
            "compare": c["compare"].isChecked(),
            "re_look": c["re_look"].isChecked(),
            "find_spots": not c["no_spots"].isChecked(),
            "center_hole": c["center_hole"].isChecked(),
            "ellipse": c["ellipse"].isChecked(),
            "scale": self._scale_sb.value(),
            "threshold": self._threshold_sb.value(),
            "jump_warn": self._jumpwarn_sb.value(),
            "spot_threshold": self._spot_sb.value(),
        }

    def _run(self) -> None:
        if self._worker is not None:
            return
        if not self._image_paths:
            self._log("No images to process — add a directory first.")
            return
        included = [p for p in self._image_paths if self._is_included(p)]
        if not included:
            self._log("No images selected — tick at least one.")
            return

        opts = self._options()
        jobs: list[tuple[Path, list[Path]]] = []
        for d in self._directories:
            imgs = [p for p in included if p.parent == d]
            if opts["compare"]:
                imgs = [p for p in imgs if p.with_suffix(".oln").exists()]
            if imgs:
                jobs.append((d, imgs))
        total = sum(len(i) for _, i in jobs)
        if not total:
            self._log("Nothing to compare — no selected image has an .oln file.")
            return

        for _, imgs in jobs:
            for p in imgs:
                self._results[str(p)]["status"] = "pending"
        self._rebuild_img_list()

        self._progress.setMaximum(total)
        self._progress.setValue(0)
        self._run_btn.setEnabled(False)
        self._cancel_btn.setEnabled(True)
        self.statusBar().showMessage("Running…")

        self._worker = DetectionWorker(jobs, opts)
        self._worker.log.connect(self._log)
        self._worker.status.connect(self._on_status)
        self._worker.result.connect(self._on_result)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self._cancel_btn.setEnabled(False)
            self._log("Cancelling…")

    def _on_status(self, img_path: Path, status: str) -> None:
        info = self._results.get(str(img_path))
        if info is not None:
            info["status"] = status
            self._update_img_entry(img_path)

    def _on_result(self, img_path: Path, fields: dict, status: str) -> None:
        info = self._results.get(str(img_path))
        if info is None:
            return
        info.update(fields)
        info["status"] = status
        self._update_img_entry(img_path)
        if img_path == self._current_img_path:
            self._show_overlay(img_path)
            self._view.refit()

    def _on_progress(self, done: int, total: int) -> None:
        self._progress.setMaximum(total)
        self._progress.setValue(done)

    def _on_finished(self) -> None:
        self._worker.deleteLater()
        self._worker = None
        self._run_btn.setEnabled(True)
        self._cancel_btn.setEnabled(False)
        self._log("\nDone.")
        self.statusBar().showMessage("Done.", 5000)

    # ── preview ───────────────────────────────────────────────────────────

    def _on_current_row(self, row: int) -> None:
        if 0 <= row < len(self._image_paths):
            self._show_image(self._image_paths[row])

    def _show_image(self, img_path: Path) -> None:
        """Load the full-resolution image into the view, then its overlay."""
        if img_path != self._current_img_path:
            # cv2 (not Qt) reads the file so that EXIF orientation is handled
            # exactly as in detection.
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                self._log(f"Could not read {img_path.name}")
                return
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            self._view.set_image(qimg)
            self._current_img_path = img_path
        self._show_overlay(img_path)
        self._view.refit()

    def _show_overlay(self, img_path: Path) -> None:
        info = self._results.get(str(img_path), {})
        self._view.set_overlay(info)
        cx, cy, r = info.get("cx"), info.get("cy"), info.get("radius")
        if cx is None:
            self._img_status_lbl.setText(f"{img_path.name}: {info.get('status', 'pending')}")
            return
        ry = info.get("radius_y")
        r_str = (f"rx={r:.2f}  ry={ry:.2f}"
                 if ry is not None and abs(ry - r) >= 0.05 else f"r={r:.2f}")
        fs = info.get("fringe_score")
        hole = info.get("hole")
        regions = info.get("regions")
        self._img_status_lbl.setText(
            f"{img_path.name}:  cx={cx:.2f}  cy={cy:.2f}  {r_str}"
            + (f"  fringe={fs:.3f}" if fs is not None else "")
            + (f"  hole r={hole[2]:.2f}" if hole else "")
            + (f"  spots={len(regions)}" if regions else ""))

    def _on_zoom_changed(self, zoom: float) -> None:
        pct = zoom * 100.0
        self._zoom_lbl.setText(f"Zoom: {pct:.1f}%" if pct < 10 else f"Zoom: {pct:.0f}%")

    def _on_cursor_moved(self, x: float, y: float) -> None:
        if x < 0:
            self._cursor_lbl.setText("")
            return
        text = f"x={x:7.1f}  y={y:7.1f}"
        info = self._results.get(str(self._current_img_path), {}) \
            if self._current_img_path else {}
        cx, cy, r = info.get("cx"), info.get("cy"), info.get("radius")
        if cx is not None:
            ry = info.get("radius_y") or r
            # distance from the outline along the ray through the cursor, in px
            dx, dy = x - cx, y - cy
            rho = float(np.hypot(dx / r, dy / ry))
            if rho > 0:
                text += f"   Δedge={(rho - 1.0) * float(np.hypot(dx, dy)) / rho:+.1f}px"
        self._cursor_lbl.setText(text)

    # ── logging ───────────────────────────────────────────────────────────

    def _log(self, msg: str) -> None:
        self._log_box.appendPlainText(msg)
        sb = self._log_box.verticalScrollBar()
        sb.setValue(sb.maximum())

    # ── shutdown ──────────────────────────────────────────────────────────

    def closeEvent(self, event) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self._worker.wait()   # finishes the image in progress (~1 s)
        super().closeEvent(event)


# ── entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("igram_finder")
    win = IgramFinderWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
