"""Mimik Studio: local camera, scenarios, 40 experimental movement profiles."""
from __future__ import annotations
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl, QProcess, QProcessEnvironment
from PySide6.QtGui import QImage, QPixmap, QColor, QPainter, QPen, QDesktopServices
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QFrame, QComboBox, QProgressBar, QTabWidget, QScrollArea, QGridLayout, QLineEdit, QSlider, QTableWidget,
    QTableWidgetItem, QHeaderView, QStackedWidget, QSplitter, QButtonGroup, QFileDialog, QSizePolicy)

from acting_rules import load_profiles, NAMES as MOVEMENT_NAMES
from basic_v2_runtime import TITLES
from studio_runtime import CameraWorker

ROOT = Path(__file__).resolve().parent
STYLE = """
QMainWindow, QWidget#root { background:#0c121b; color:#e7edf5; }
QWidget { font-family:'Segoe UI'; font-size:13px; color:#e7edf5; }
QFrame#card { background:#141e2b; border:1px solid #253246; border-radius:14px; }
QFrame#sidebar { background:#101925; border-right:1px solid #253246; }
QLabel#brand { font-size:24px; font-weight:700; color:#65e4c1; }
QLabel#heading { font-size:23px; font-weight:700; }
QLabel#hero { font-size:23px; font-weight:700; color:#e9fff8; }
QLabel#muted { color:#9caec2; }
QLabel#eyebrow { font-size:11px; font-weight:700; color:#65e4c1; letter-spacing:1px; }
QLabel#score { font-size:42px; font-weight:700; color:#65e4c1; }
QLabel#pill { background:#1b3440; color:#83e8d1; border-radius:9px; padding:6px 10px; }
QPushButton { background:#223147; border:1px solid #33465f; border-radius:9px; padding:10px 14px; font-weight:600; }
QPushButton:hover { background:#2b4059; border-color:#65e4c1; }
QPushButton:pressed { background:#172a3d; }
QPushButton#primary { background:#65e4c1; color:#09231f; border:0; }
QPushButton#primary:hover { background:#92f3d7; }
QPushButton#danger { background:#492936; color:#ffb7be; border:1px solid #704050; }
QPushButton:disabled { background:#1a2533; color:#65758b; border:1px solid #293447; }
QPushButton#primary:disabled { background:#1a2533; color:#65758b; border:1px solid #293447; }
QPushButton#nav { text-align:left; border:0; padding:12px; background:transparent; color:#aebbd0; }
QPushButton#nav:checked { background:#203d43; color:#8ff1d6; }
QComboBox, QLineEdit { background:#101925; border:1px solid #33465f; border-radius:8px; padding:8px; selection-background-color:#28685e; }
QComboBox QAbstractItemView { background:#152334; selection-background-color:#26594f; }
QComboBox::drop-down { border:0; width:25px; }
QProgressBar { border:0; border-radius:4px; background:#26354a; min-height:7px; max-height:7px; }
QProgressBar::chunk { background:#65e4c1; border-radius:4px; }
QTabWidget::pane { border:1px solid #253246; background:#141e2b; border-bottom-left-radius:12px; border-bottom-right-radius:12px; }
QTabBar::tab { background:#15202e; color:#9caec2; padding:10px 8px; border-bottom:2px solid transparent; }
QTabBar::tab:selected { color:#8ff1d6; border-bottom:2px solid #65e4c1; }
QScrollArea { border:0; background:transparent; }
QScrollBar:vertical { background:#101925; width:8px; border:0; }
QScrollBar::handle:vertical { background:#33465f; min-height:25px; border-radius:4px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QSlider::groove:horizontal { height:5px; background:#293c52; border-radius:2px; }
QSlider::handle:horizontal { background:#65e4c1; width:15px; margin:-5px 0; border-radius:7px; }
QTableWidget { background:#141e2b; border:1px solid #253246; border-radius:8px; gridline-color:#26354a; }
QHeaderView::section { background:#1d2b3e; color:#aebbd0; border:0; padding:10px; }
"""


def label(text, name=None, wrap=False):
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    return widget


def card():
    box = QFrame()
    box.setObjectName("card")
    layout = QVBoxLayout(box)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(10)
    return box, layout


def button(text, function=None, primary=False):
    widget = QPushButton(text)
    if primary:
        widget.setObjectName("primary")
    if function:
        widget.clicked.connect(function)
    return widget


class VideoView(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(400, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background:#080e16; border:1px solid #253246; border-radius:12px; color:#788ca4; font-size:17px;")
        self.setText("Kamera alanı\n\nHazır olduğunda ‘Kamerayı aç’ düğmesine bas.\nGörüntü bu bilgisayarda işlenir.")
        self.last_image = None

    def show_frame(self, rgb, points, mode):
        image = cv2.flip(rgb, 1).copy()
        h, w = image.shape[:2]
        if points and mode:
            coords = [(int((1-p.x)*w), int(p.y*h)) for p in points]
            if mode == 4:
                import mediapipe as mp
                for a, b in mp.solutions.face_mesh.FACEMESH_TESSELATION:
                    cv2.line(image, coords[a], coords[b], (44, 118, 107), 1, cv2.LINE_AA)
            if mode == 1:
                indexes = (33, 133, 362, 263, 70, 300, 1, 61, 291, 0, 17)
            elif mode == 2:
                import mediapipe as mp
                indexes = sorted({p for edge in mp.solutions.face_mesh.FACEMESH_CONTOURS for p in edge})
            else:
                indexes = range(len(points))
            for index in indexes:
                cv2.circle(image, coords[index], 1 if mode >= 2 else 2, (102, 245, 208), -1, cv2.LINE_AA)
        qimage = QImage(image.data, w, h, image.strides[0], QImage.Format.Format_RGB888).copy()
        self.last_image = qimage
        self.refresh()

    def refresh(self):
        if self.last_image is not None:
            self.setPixmap(QPixmap.fromImage(self.last_image).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()


class StudioWindow(QMainWindow):
    def __init__(self, preview=False):
        super().__init__()
        self.setWindowTitle("Mimik Studio · Oyunculuk Atölyesi")
        self.resize(1440, 900)
        self.setMinimumSize(1100, 700)
        self.profiles = load_profiles()
        self.by_id = {p["id"]: p for p in self.profiles}
        self.worker = None
        self.sessions = []
        self.latest = None
        self.aux_process = None
        self.aux_output = None
        self.current_id = "E016"
        self.preview = preview
        self.settings_path = ROOT/"user_settings/studio_preferences.json"
        try:
            self.preferences = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.preferences = {}
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(215)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(20, 24, 20, 20)
        side.addWidget(label("Mimik Studio", "brand"))
        side.addWidget(label("OYUNCULUK ATÖLYESİ", "eyebrow"))
        side.addSpacing(28)
        self.nav_buttons = []
        nav = QButtonGroup(self)
        nav.setExclusive(True)
        for i, text in enumerate(("Çalışma alanı", "40 ifade / senaryo", "Oturum sonuçları", "Ayarlar")):
            item = button(text)
            item.setObjectName("nav")
            item.setCheckable(True)
            nav.addButton(item, i)
            item.clicked.connect(lambda checked=False, index=i: self.switch_page(index))
            side.addWidget(item)
            self.nav_buttons.append(item)
        self.nav_buttons[0].setChecked(True)
        side.addStretch()
        side.addWidget(label("KISA YOL", "eyebrow"))
        side.addWidget(label("C  Nötr ayarı\nN  Nokta yoğunluğu\nBoşluk  Sahneyi başlat", "muted", True))
        side.addSpacing(14)
        side.addWidget(label("Yerel kamera işleme\nGörüntü kaydı kapalı", "muted", True))
        layout.addWidget(sidebar)
        main = QVBoxLayout()
        main.setContentsMargins(22, 18, 22, 14)
        main.setSpacing(14)
        heading = QHBoxLayout()
        self.page_title = label("İfadeni keşfet. Sahneni çalış.", "heading", True)
        heading.addWidget(self.page_title, 1)
        self.state_pill = label("Kamera kapalı", "pill")
        heading.addWidget(self.state_pill)
        self.camera_button = button("Kamerayı aç", self.toggle_camera, True)
        heading.addWidget(self.camera_button)
        main.addLayout(heading)
        self.pages = QStackedWidget()
        main.addWidget(self.pages, 1)
        self.status = label("Bir senaryo seç. Kamerayı açtıktan sonra önce nötr yüzünü ayarla.", "muted", True)
        main.addWidget(self.status)
        layout.addLayout(main, 1)
        self.build_workspace()
        self.build_catalog()
        self.build_sessions()
        self.build_settings()
        self.choose_profile(self.preferences.get("profile", "E016"))
        self.points.setCurrentIndex(int(self.preferences.get("points", 1)))
        self.gain.setValue(int(self.preferences.get("gain", 100)))
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1440, screen.width()-50), min(900, screen.height()-70))

    def switch_page(self, index):
        self.pages.setCurrentIndex(index)
        self.nav_buttons[index].setChecked(True)
        self.page_title.setText(("İfadeni keşfet. Sahneni çalış.", "40 ifade, 40 sahne başlangıcı", "Provanın izini sür.", "Çalışma alanını kendine göre ayarla.")[index])

    def build_workspace(self):
        page = QWidget()
        horizontal = QHBoxLayout(page)
        horizontal.setContentsMargins(0, 0, 0, 0)
        horizontal.setSpacing(16)
        middle = QVBoxLayout()
        hero, content = card()
        content.addWidget(label("DENEYSEL İFADE ÖRÜNTÜSÜ", "eyebrow"))
        self.observed = label("Önce nötr yüzünü ayarla", "hero", True)
        content.addWidget(self.observed)
        self.observed_subtitle = label("Yüz noktaları, temel model ve zaman içindeki hareketler birlikte izlenecek.", "muted", True)
        content.addWidget(self.observed_subtitle)
        middle.addWidget(hero)
        video_card, video_layout = card()
        toolbar = QHBoxLayout()
        toolbar.addWidget(label("CANLI KAMERA", "eyebrow"))
        toolbar.addStretch()
        self.fps = label("— FPS", "muted")
        toolbar.addWidget(self.fps)
        toolbar.addWidget(label("Noktalar", "muted"))
        self.points = QComboBox()
        self.points.addItems(("Kapalı", "Az · 11", "Konturlar", "478 nokta", "Noktalar + ağ"))
        toolbar.addWidget(self.points)
        video_layout.addLayout(toolbar)
        self.video = VideoView()
        video_layout.addWidget(self.video, 1)
        self.face_note = label("Yüzünün tamamı kadrajda, kamera göz hizasında olsun.", "muted", True)
        video_layout.addWidget(self.face_note)
        controls = QHBoxLayout()
        self.calibrate_button = button("Nötr ayarı · C", lambda: self.send("calibrate"), True)
        self.calibrate_button.setEnabled(False)
        controls.addWidget(self.calibrate_button)
        self.reference_button = button("Kendi referansımı al", lambda: self.send("reference"))
        self.reference_button.setEnabled(False)
        controls.addWidget(self.reference_button)
        video_layout.addLayout(controls)
        middle.addWidget(video_card, 1)
        phase_card, phase_layout = card()
        phase_row = QHBoxLayout()
        self.phase_labels = []
        for text in ("01  Hazırlan", "02  İfadeye geç", "03  Koru", "04  Gevşe"):
            item = label(text, "muted")
            self.phase_labels.append(item)
            phase_row.addWidget(item)
        phase_layout.addLayout(phase_row)
        self.phase_progress = QProgressBar()
        self.phase_progress.setTextVisible(False)
        phase_layout.addWidget(self.phase_progress)
        self.phase_status = label("Nötr ayarından sonra sahneyi başlatabilirsin.", "muted")
        phase_layout.addWidget(self.phase_status)
        middle.addWidget(phase_card)
        horizontal.addLayout(middle, 1)
        right = QWidget()
        right.setMinimumWidth(300)
        right.setMaximumWidth(380)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        target_card, target_layout = card()
        target_layout.addWidget(label("BUGÜNKÜ SAHNEN", "eyebrow"))
        self.target = QComboBox()
        for p in self.profiles:
            self.target.addItem(p["title_tr"], p["id"])
        self.target.currentIndexChanged.connect(lambda i: self.choose_profile(self.target.itemData(i)))
        target_layout.addWidget(self.target)
        self.intensity = QComboBox()
        self.intensity.addItems(("Hafif yoğunluk", "Orta yoğunluk", "Belirgin yoğunluk"))
        self.intensity.setCurrentIndex(1)
        self.intensity.currentIndexChanged.connect(lambda i: self.send("intensity", (.7, 1., 1.2)[i]))
        target_layout.addWidget(self.intensity)
        self.scene_title = label("", "heading", True)
        self.scene_title.setStyleSheet("font-size:18px; font-weight:700;")
        self.scene_story = label("", None, True)
        self.scene_direction = label("", "muted", True)
        target_layout.addWidget(self.scene_title)
        target_layout.addWidget(self.scene_story)
        target_layout.addWidget(self.scene_direction)
        self.start_button = button("Sahneyi başlat", lambda: self.send("start"), True)
        self.start_button.setEnabled(False)
        target_layout.addWidget(self.start_button)
        target_layout.addWidget(button("Sıradaki sahne  →", self.next_profile))
        right_layout.addWidget(target_card)
        tabs = QTabWidget()
        coach = QWidget()
        coach_layout = QVBoxLayout(coach)
        coach_layout.addWidget(label("HEDEFE HAREKET UYUMU", "eyebrow"))
        self.score = label("—", "score")
        coach_layout.addWidget(self.score)
        self.score_bar = QProgressBar()
        self.score_bar.setTextVisible(False)
        coach_layout.addWidget(self.score_bar)
        self.advice = label("Önce kamerayı aç ve nötr yüzünü ayarla.", None, True)
        self.advice.setStyleSheet("font-size:17px; font-weight:600;")
        coach_layout.addWidget(self.advice)
        self.hold_label = label("Koruma: — / 3 sn", "muted")
        coach_layout.addWidget(self.hold_label)
        self.reference_note = label("Başlangıç hareket tarifi · deneysel", "muted", True)
        coach_layout.addWidget(self.reference_note)
        self.timing_note = label("Hareket / zaman: ölçüm bekleniyor", "muted", True)
        coach_layout.addWidget(self.timing_note)
        coach_layout.addWidget(label("Bu puan, seçilen hareket tarifine uyumu gösterir. Profiller henüz eğitmen doğrulamasından geçmedi.", "muted", True))
        coach_layout.addStretch()
        tabs.addTab(coach, "Koç")
        self.rule_scroll = QScrollArea()
        self.rule_scroll.setWidgetResizable(True)
        self.rule_container = QWidget()
        self.rule_layout = QVBoxLayout(self.rule_container)
        self.rule_scroll.setWidget(self.rule_container)
        tabs.addTab(self.rule_scroll, "Kurallar")
        model = QWidget()
        model_layout = QVBoxLayout(model)
        self.model_title = label("Model kamera açılınca yüklenir.", "muted", True)
        model_layout.addWidget(self.model_title)
        self.class_bars = []
        for title in TITLES:
            row = QHBoxLayout()
            row.addWidget(label(title))
            value = label("—", "muted")
            row.addStretch()
            row.addWidget(value)
            model_layout.addLayout(row)
            bar = QProgressBar()
            bar.setTextVisible(False)
            model_layout.addWidget(bar)
            self.class_bars.append((bar, value))
        model_layout.addStretch()
        tabs.addTab(model, "Temel model")
        reference = QWidget()
        reference_layout = QVBoxLayout(reference)
        reference_layout.addWidget(label("REFERANS YÜZ HAREKETLERİ", "eyebrow"))
        self.aux_status = label("Bir fotoğraftaki 20 yüz hareketinin varlık olasılığını ayrı modelle incele.", "muted", True)
        reference_layout.addWidget(self.aux_status)
        self.aux_button = button("Referans fotoğrafı seç", self.analyze_reference_photo)
        reference_layout.addWidget(self.aux_button)
        self.au_table = QTableWidget(0, 2)
        self.au_table.setHorizontalHeaderLabels(("Yüz hareketi", "Olasılık"))
        self.au_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.au_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.au_table.verticalHeader().hide()
        self.au_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        reference_layout.addWidget(self.au_table, 1)
        reference_layout.addWidget(label("AU tahminleri fotoğrafa aittir; eğitmen değerlendirmesiyle birlikte okunabilir.", "muted", True))
        self.reference_tab_index = tabs.addTab(reference, "Referans AU")
        self.analysis_tabs = tabs
        right_layout.addWidget(tabs, 1)
        horizontal.addWidget(right)
        self.pages.addWidget(page)
        self.rule_widgets = []

    def build_catalog(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(label("Bir sahne seç. Her profil için hedef hareketler ve kısa bir oyunculuk durumu hazır.", "muted", True))
        search = QLineEdit()
        search.setPlaceholderText("İfade veya sahne ara…")
        layout.addWidget(search)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        grid = QGridLayout(container)
        grid.setSpacing(14)
        cards = []
        self.catalog_scores = {}
        for i, profile in enumerate(self.profiles):
            box, content = card()
            content.addWidget(label(profile["id"]+"  ·  HAREKET EGZERSİZİ", "eyebrow"))
            title = label(profile["title_tr"], None, True)
            title.setStyleSheet("font-size:17px; font-weight:700;")
            content.addWidget(title)
            content.addWidget(label(profile["scenario"]["setup"], "muted", True))
            match_label = label("Hareket uyumu: —", "pill")
            self.catalog_scores[profile["id"]] = match_label
            content.addWidget(match_label)
            content.addStretch()
            content.addWidget(button("Bu sahneyi çalış", lambda checked=False, p=profile: self.open_profile(p["id"])))
            grid.addWidget(box, i//3, i%3)
            cards.append((box, (profile["title_tr"]+" "+profile["scenario"]["setup"]).casefold()))
        search.textChanged.connect(lambda text: [box.setVisible(text.casefold() in words) for box, words in cards])
        scroll.setWidget(container)
        layout.addWidget(scroll)
        self.pages.addWidget(page)

    def build_sessions(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(label("Tamamladığın sahnelerin hareket uyumu burada görünür. Kamera görüntüsü saklanmaz.", "muted", True))
        self.session_table = QTableWidget(0, 5)
        self.session_table.setHorizontalHeaderLabels(("Saat", "Hedef ifade", "Ortalama uyum", "En yüksek uyum", "Koruma"))
        self.session_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.session_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.session_table)
        layout.addWidget(button("Sonuçları CSV olarak kaydet", self.export_sessions))
        self.pages.addWidget(page)

    def build_settings(self):
        page = QScrollArea()
        page.setWidgetResizable(True)
        container = QWidget()
        page.setWidget(container)
        layout = QVBoxLayout(container)
        camera_card, content = card()
        content.addWidget(label("Kamera ve model", "heading"))
        content.addWidget(label("Kamera veya model değişikliğinden sonra kamerayı kapatıp yeniden aç.", "muted", True))
        self.camera_index = QComboBox()
        self.camera_index.addItems(("Kamera 0 · varsayılan", "Kamera 1", "Kamera 2"))
        content.addWidget(self.camera_index)
        self.model_mode = QComboBox()
        self.model_mode.addItem("Önerilen · doğrulamada seçilen birleşim", "auto")
        self.model_mode.addItem("GitHub + yerel model birleşimi", "github")
        self.model_mode.addItem("Yerel görüntü modeli · V3", "pixel")
        self.model_mode.addItem("EmotiEffLib B0 + yerel ağlama", "emotieff_b0")
        self.model_mode.addItem("EmotiEffLib B2 + yerel ağlama", "emotieff_b2")
        self.model_mode.addItem("DeepFace + yerel ağlama", "deepface")
        self.model_mode.addItem("Geometrik temel model · V2", "geometry")
        content.addWidget(self.model_mode)
        layout.addWidget(camera_card)
        measure_card, content = card()
        content.addWidget(label("Hareket hassasiyeti", "heading"))
        content.addWidget(label("Yüz noktası hareketlerinin egzersiz ölçeğini ayarlar. Temel görüntü modelini değiştirmez.", "muted", True))
        self.gain = QSlider(Qt.Orientation.Horizontal)
        self.gain.setRange(60, 160)
        self.gain.setValue(100)
        self.gain_label = label("%100", "pill")
        self.gain.valueChanged.connect(lambda value: (self.gain_label.setText(f"%{value}"), self.send("gain", value/100)))
        content.addWidget(self.gain)
        content.addWidget(self.gain_label)
        content.addWidget(button("Nötr ayarını ve oturum referanslarını sıfırla", lambda: self.send("reset")))
        layout.addWidget(measure_card)
        note, content = card()
        content.addWidget(label("Puanları nasıl okumalıyım?", "heading"))
        content.addWidget(label("Temel model 8 kaba yüz ifadesi sınıfı üretir. 40 ayrıntılı profil, kaş–göz–ağız hareket tarifleriyle karşılaştırılır. Gerçek içsel duyguyu veya oyunculuğun bütününü ölçmez. Benzer ifadeler için kendi referansını alabilirsin.", "muted", True))
        layout.addWidget(note)
        comparison, content = card()
        content.addWidget(label("Model karşılaştırması", "heading"))
        content.addWidget(label("Seçim doğrulama puanına göre yapıldı. Hazır modellerin ağlama sınıfı bulunmadığından bu çıktı yerel modelden korunur.", "muted", True))
        self.comparison_table = QTableWidget(0, 3)
        self.comparison_table.setHorizontalHeaderLabels(("Model", "Doğrulama F1", "Test F1"))
        self.comparison_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.comparison_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.comparison_table.setFixedHeight(200)
        try:
            validation = json.loads((ROOT/"reports/github_integrations/validation_comparison.json").read_text(encoding="utf-8"))
            evaluation = json.loads((ROOT/"reports/github_integrations/evaluation_report.json").read_text(encoding="utf-8"))
            selected = json.loads((ROOT/"models/github/selection.json").read_text(encoding="utf-8"))["selected"]
            titles = {"local_v3":"Yerel V3", "emotieff_b0":"EmotiEffLib B0", "emotieff_b2":"EmotiEffLib B2", "deepface":"DeepFace", "selected_blend":"Seçilen birleşim"}
            for name, title in titles.items():
                val = selected["validation"] if name == "selected_blend" else validation["models"][name]["validation"]
                test = evaluation["models"][name]
                row = self.comparison_table.rowCount()
                self.comparison_table.insertRow(row)
                for col, value in enumerate((title, f"{val['weighted_macro_f1']:.3f}", f"{test['weighted_macro_f1']:.3f}")):
                    self.comparison_table.setItem(row, col, QTableWidgetItem(value))
        except (OSError, ValueError, KeyError):
            pass
        content.addWidget(self.comparison_table)
        content.addWidget(label("F1, sınıflar arasındaki başarıyı özetler. Bu fotoğraf testleri, yeni kişilerde canlı kamera başarısını kanıtlamaz.", "muted", True))
        layout.addWidget(comparison)
        quality_card, content = card()
        content.addWidget(label("Veri ve referans incelemesi", "heading"))
        self.quality_note = label("FER+ etiketleri ve otomatik inceleme önerileri rapor klasöründe tutulur.", "muted", True)
        try:
            quality = json.loads((ROOT/"reports/github_integrations/data_quality_report.json").read_text(encoding="utf-8"))
            self.quality_note.setText(f"FER+ ile {quality['ferplus_counts']['training_confident_disagreement']:,} eğitim etiketinde farklı çoğunluk oyu var. Cleanlab, {quality['cleanlab']['review_candidates']:,} doğrulama örneğini insan incelemesine önerdi. Etiketler otomatik değiştirilmedi.")
        except (OSError, ValueError, KeyError):
            pass
        content.addWidget(self.quality_note)
        content.addWidget(button("Etiket inceleme listesini aç", lambda: self.open_report("reports/github_integrations/label_review.csv")))
        content.addWidget(button("FER+ eğitim önerilerini aç", lambda: self.open_report("data/ferplus_overlay/training_label_suggestions.csv")))
        content.addWidget(button("Referans fotoğrafını AU ile incele", self.analyze_reference_photo))
        layout.addWidget(quality_card)
        layout.addStretch()
        self.pages.addWidget(page)

    def open_report(self, relative):
        path = ROOT/relative
        if path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        else:
            self.status.setText("Bu rapor henüz hazırlanmadı.")

    def analyze_reference_photo(self):
        if self.aux_process and self.aux_process.state() != QProcess.ProcessState.NotRunning:
            self.status.setText("Referans fotoğrafı inceleniyor; sonuç birazdan görünecek.")
            return
        executable = ROOT/".venv-github-au/Scripts/python.exe"
        if not executable.exists():
            self.status.setText("Referans analiz aracı kurulmamış. GitHub araçları kurulumunu çalıştır.")
            return
        filename, _ = QFileDialog.getOpenFileName(self, "Tek yüz içeren referans fotoğrafı seç", str(ROOT), "Fotoğraflar (*.jpg *.jpeg *.png *.bmp *.webp)")
        if not filename:
            return
        directory = ROOT/"reports/studio_references"
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y%m%d_%H%M%S")
        self.aux_output = directory/("au_"+stamp+".json")
        self.aux_process = QProcess(self)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONUTF8", "1")
        self.aux_process.setProcessEnvironment(environment)
        self.aux_process.setWorkingDirectory(str(ROOT))
        self.aux_process.finished.connect(self.on_reference_analyzed)
        self.aux_process.errorOccurred.connect(lambda error: (self.aux_button.setEnabled(True), self.aux_status.setText("Referans analiz aracı başlatılamadı.")))
        self.aux_button.setEnabled(False)
        self.aux_status.setText("Referans fotoğrafı inceleniyor. Yalnızca sayısal hareket sonuçları kaydedilecek.")
        self.switch_page(0)
        self.analysis_tabs.setCurrentIndex(self.reference_tab_index)
        self.aux_process.start(str(executable), [str(ROOT/"analyze_reference_aus.py"), "--image", filename, "--output", str(self.aux_output)])

    def on_reference_analyzed(self, exit_code, exit_status):
        self.aux_button.setEnabled(True)
        errors = bytes(self.aux_process.readAllStandardError()).decode("utf-8", errors="replace")
        if exit_code != 0 or not self.aux_output.exists():
            message = errors.strip().splitlines()[-1] if errors.strip() else "Referans incelenemedi."
            self.aux_status.setText(message.removeprefix("ValueError: ")[:230])
            return
        try:
            self.show_reference_analysis(json.loads(self.aux_output.read_text(encoding="utf-8")))
        except (ValueError, KeyError, OSError) as error:
            self.aux_status.setText("Referans sonucu okunamadı: "+str(error)[:160])

    def show_reference_analysis(self, report):
        self.au_table.setRowCount(0)
        for movement in sorted(report["movements"], key=lambda item:-item["probability"]):
            row = self.au_table.rowCount()
            self.au_table.insertRow(row)
            self.au_table.setItem(row, 0, QTableWidgetItem(movement["au"]+" · "+movement["name_tr"]))
            self.au_table.setItem(row, 1, QTableWidgetItem(f"%{movement['probability']*100:.0f}"))
        self.au_table.resizeRowsToContents()
        self.aux_status.setText(f"{Path(report['image_path']).name}\n{len(report['movements'])} yüz hareketi ölçüldü. Fotoğraf bu bilgisayarda işlendi.")
        self.status.setText("Referansın sayısal yüz hareketleri hazır.")

    def choose_profile(self, identifier):
        if identifier not in self.by_id:
            identifier = "E016"
        self.current_id = identifier
        profile = self.by_id[identifier]
        index = self.target.findData(identifier)
        if self.target.currentIndex() != index:
            self.target.blockSignals(True)
            self.target.setCurrentIndex(index)
            self.target.blockSignals(False)
        scene = profile["scenario"]
        self.scene_title.setText(scene["title"])
        self.scene_story.setText(scene["setup"])
        self.scene_direction.setText(scene["direction"])
        self.build_rule_details(profile["targets"])
        self.send("profile", identifier)
        self.score.setText("—")
        self.score_bar.setValue(0)
        self.phase_progress.setValue(0)
        self.phase_status.setText("Hedef değişti. Hazır olduğunda sahneyi başlat.")
        self.reference_note.setText("Başlangıç hareket tarifi · deneysel")
        self.timing_note.setText("Hareket / zaman: ölçüm bekleniyor")

    def build_rule_details(self, keys):
        while self.rule_layout.count():
            item = self.rule_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.rule_widgets = []
        for key in keys:
            self.rule_layout.addWidget(label(MOVEMENT_NAMES[int(key[1:])-1], None, True))
            value = label("Ölçüm bekleniyor", "muted")
            bar = QProgressBar()
            bar.setTextVisible(False)
            self.rule_layout.addWidget(value)
            self.rule_layout.addWidget(bar)
            self.rule_widgets.append((key, value, bar))
        self.rule_layout.addWidget(label("Aralıklar başlangıç hareket tarifleridir; kişisel referansla çalışılabilir.", "muted", True))
        self.rule_layout.addStretch()

    def open_profile(self, identifier):
        self.choose_profile(identifier)
        self.switch_page(0)

    def next_profile(self):
        index = (self.target.currentIndex()+1) % len(self.profiles)
        self.choose_profile(self.profiles[index]["id"])

    def send(self, kind, value=None):
        if self.worker is not None and self.worker.isRunning():
            self.worker.command(kind, value)

    def toggle_camera(self):
        if self.worker is not None and self.worker.isRunning():
            self.camera_button.setEnabled(False)
            self.worker.stop()
            self.status.setText("Kamera kapatılıyor…")
            return
        self.worker = CameraWorker(self.profiles, self.camera_index.currentIndex(), self.model_mode.currentData(), self)
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.status_changed.connect(self.status.setText)
        self.worker.session_finished.connect(self.on_session)
        self.worker.finished.connect(self.on_stopped)
        self.camera_button.setText("Kamerayı kapat")
        self.state_pill.setText("Hazırlanıyor…")
        self.worker.start()
        self.send("profile", self.current_id)
        self.send("intensity", (.7, 1., 1.2)[self.intensity.currentIndex()])
        self.send("gain", self.gain.value()/100)

    def on_stopped(self):
        self.camera_button.setText("Kamerayı aç")
        self.camera_button.setEnabled(True)
        self.state_pill.setText("Kamera kapalı")
        self.start_button.setEnabled(False)
        self.calibrate_button.setEnabled(False)
        self.reference_button.setEnabled(False)
        self.score.setText("—")
        self.score_bar.setValue(0)
        self.observed.setText("Kamera kapalı")
        self.observed_subtitle.setText("Bir sonraki prova için kamerayı yeniden açabilirsin.")
        self.timing_note.setText("Hareket / zaman: ölçüm bekleniyor")
        self.advice.setText("Kamerayı açtıktan sonra önce nötr yüzünü ayarla.")
        self.hold_label.setText("Koruma: — / 3 sn")
        self.phase_progress.setValue(0)
        self.phase_status.setText("Yeni prova için kamerayı aç ve nötr yüzünü ayarla.")
        for item in self.catalog_scores.values():
            item.setText("Hareket uyumu: —")
        for _, text, bar in self.rule_widgets:
            text.setText("Ölçüm bekleniyor")
            bar.setValue(0)
        self.latest = None
        for bar, value in self.class_bars:
            bar.setValue(0)
            value.setText("—")
        self.video.last_image = None
        self.video.clear()
        self.video.setText("Kamera kapalı\nYeniden açtığında nötr yüzünü ayarla.")

    def on_frame(self, data):
        self.latest = data
        self.video.show_frame(data["rgb"], data["landmarks"], self.points.currentIndex())
        self.fps.setText(f"{data['fps']:.0f} FPS")
        self.face_note.setText(data["note"])
        self.model_title.setText(data["model_label"])
        self.state_pill.setText("Nötr kaydı…" if data["calibrating"] else "Yüz bulundu" if data["valid"] else "Yüz bekleniyor")
        self.calibrate_button.setEnabled(data["valid"] and not data["calibrating"])
        ready = data["calibrated"] and not data["calibrating"]
        self.start_button.setEnabled(ready and data["valid"])
        self.reference_button.setEnabled(ready and data["valid"] and not data["referencing"])
        prediction = data["prediction"]
        for i, (bar, text) in enumerate(self.class_bars):
            bar.setValue(0 if prediction is None else round(float(prediction[i])*100))
            text.setText("—" if prediction is None else f"%{100*prediction[i]:.0f}")
        evaluation = data["rules"] if ready else None
        for identifier, item in self.catalog_scores.items():
            item.setText("Hareket uyumu: —" if evaluation is None else f"Hareket uyumu: {evaluation['profiles'][identifier]['score']:.0f}/100")
        if evaluation is None or data["selected"] != self.current_id:
            self.score.setText("—")
            self.score_bar.setValue(0)
            self.observed.setText("Nötr kaydı sürüyor…" if data["calibrating"] else "Yüzünü kameraya getir" if not data["valid"] else "Nötr yüzünü ayarla")
            self.advice.setText(data["note"])
            self.observed_subtitle.setText("Yüzünü kameraya dönük tut; puan için nötr ayarını tamamla.")
            self.timing_note.setText("Hareket / zaman: ölçüm bekleniyor")
            for _, text, bar in self.rule_widgets:
                text.setText("Ölçüm bekleniyor")
                bar.setValue(0)
        else:
            item = evaluation["profiles"][self.current_id]
            self.reference_note.setText("Bu oturumdaki kişisel mimik referansın" if item["reference_used"] else "Başlangıç hareket tarifi · deneysel")
            timing = "birikiyor" if item["temporal_score"] is None else f"{item['temporal_score']:.0f}/100"
            self.timing_note.setText(f"Yüz hareketleri: {item['geometry_score']:.0f}/100 · Zaman: {timing}")
            self.observed.setText(evaluation["title"])
            other = evaluation["ranked"][1]
            self.observed_subtitle.setText("Yakın aday: "+self.by_id[other]["title_tr"]+" · Kural eşleşmesi deneysel")
            self.score.setText(f"{item['score']:.0f} / 100")
            self.score_bar.setValue(round(item["score"]))
            self.advice.setText(item["advice"])
            details = {d["feature"]: d for d in item["detail"]}
            if [key for key, _, _ in self.rule_widgets] != list(details):
                self.build_rule_details(details)
            for key, text, bar in self.rule_widgets:
                if key in details:
                    d = details[key]
                    text.setText(f"Hareket %{d['value']*100:.0f} · hedef %{d['low']*100:.0f}–{d['high']*100:.0f}")
                    bar.setValue(round(100*d["match"]))
        self.hold_label.setText(f"Koruma: {min(data['hold_seconds'],3):.1f} / 3 sn")
        phase = data["phase"]
        if phase:
            self.phase_progress.setValue(round(100*phase["progress"]))
            self.phase_status.setText("Sahne tamamlandı · sonucunu Oturum sonuçlarında görebilirsin." if phase["completed"] else "Yüz görünmüyor · süre duraklatıldı" if phase["paused"] else f"{phase['phase']} · {phase['remaining']:.1f} sn kaldı")
            for index, text in enumerate(self.phase_labels):
                text.setStyleSheet("color:#65e4c1; font-weight:700;" if index == phase["phase_index"] else "color:#8194ad;")
            if phase["phase_index"] == 0 and not phase["paused"]:
                self.advice.setText("Önce yüzünü gevşet. Sonra senaryoyu canlandır.")

    def on_session(self, result):
        result = {**result, "time": datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%H:%M:%S")}
        self.sessions.append(result)
        row = self.session_table.rowCount()
        self.session_table.insertRow(row)
        values = (result["time"], result["profile_title"], "—" if result["average_match"] is None else f"{result['average_match']:.0f}/100",
                  "—" if result["best_match"] is None else f"{result['best_match']:.0f}/100", f"{result['hold_seconds']:.1f}/3 sn")
        for column, value in enumerate(values):
            self.session_table.setItem(row, column, QTableWidgetItem(value))
        self.phase_status.setText("Sahne tamamlandı · sonucu Oturum sonuçları bölümünde görebilirsin.")
        self.status.setText("Prova tamamlandı. Aynı sahneyi yeniden deneyebilir veya sonraki sahneye geçebilirsin.")

    def export_sessions(self):
        if not self.sessions:
            self.status.setText("Önce bir sahneyi tamamla; sonuçlar burada birikecek.")
            return
        directory = ROOT/"reports/studio_sessions"
        directory.mkdir(parents=True, exist_ok=True)
        filename, _ = QFileDialog.getSaveFileName(self, "Oturum sonuçlarını kaydet", str(directory/"prova_sonuclari.csv"), "CSV (*.csv)")
        if filename:
            with open(filename, "w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.sessions[0]))
                writer.writeheader()
                writer.writerows(self.sessions)
            self.status.setText("Sayısal oturum sonuçları kaydedildi.")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_C:
            self.send("calibrate")
        elif event.key() == Qt.Key.Key_N:
            self.points.setCurrentIndex((self.points.currentIndex()-1) % 5)
        elif event.key() == Qt.Key.Key_Space:
            self.send("start")
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        if self.aux_process and self.aux_process.state() != QProcess.ProcessState.NotRunning:
            self.aux_process.terminate()
            self.aux_process.waitForFinished(1000)
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            if not self.worker.wait(5000):
                self.status.setText("Kamera kapanıyor, lütfen bir an bekle.")
                event.ignore()
                QTimer.singleShot(1000, self.close)
                return
        if not self.preview:
            self.settings_path.parent.mkdir(exist_ok=True)
            self.settings_path.write_text(json.dumps({"profile": self.current_id, "points": self.points.currentIndex(), "gain": self.gain.value()}, ensure_ascii=False), encoding="utf-8")
        event.accept()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, help="Save an actual UI preview without opening the camera")
    parser.add_argument("--preview-page", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = StudioWindow(preview=bool(args.preview))
    window.switch_page(args.preview_page)
    window.show()
    if args.preview:
        def capture():
            args.preview.parent.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(args.preview))
            print(json.dumps({"preview": str(args.preview), "profiles": len(window.profiles), "camera_opened": False}), flush=True)
            window.close()
        QTimer.singleShot(1000, capture)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
