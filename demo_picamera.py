# -*- coding: utf-8 -*-

import os
import sys
from datetime import datetime

# Tránh xung đột Qt plugin giữa OpenCV pip và PyQt5
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
os.environ.pop("QT_PLUGIN_PATH", None)

import cv2

os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
os.environ.pop("QT_PLUGIN_PATH", None)

import numpy as np
from picamera2 import Picamera2

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QWidget, QGridLayout,
    QFrame, QStackedWidget, QSizePolicy
)
from PyQt5.QtGui import QImage, QPixmap, QIcon
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QTimer

from ultralytics import YOLO


# =====================================================
# 1. CẤU HÌNH HỆ THỐNG
# =====================================================

# Sửa tên model tại đây nếu file của bạn nằm chỗ khác
MODEL_PATH_CANDIDATES = [
    "models/best.onnx",
    "best.onnx",
    "models/META_AL_BADGEnEntropy.onnx",
    "META_AL_BADGEnEntropy.onnx",
    "models/META_AL_BADGEnEntropy.pt",
    "META_AL_BADGEnEntropy.pt",
]

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
PICAMERA_FORMAT = "RGB888"   # Nếu màu vẫn sai, thử đổi thành "BGR888" và FRAME_COLOR_ORDER = "BGR"
FRAME_COLOR_ORDER = "RGB"    # "RGB" hoặc "BGR"
FLIP_HORIZONTAL = True

YOLO_IMGSZ = 640
CONF_THRESHOLD = 0.6
CORRECT_DIR = "collected_data/correct"
CORRECTED_DIR = "collected_data/corrected"

os.makedirs(CORRECT_DIR, exist_ok=True)
os.makedirs(CORRECTED_DIR, exist_ok=True)


CLASS_NAMES = [
    "Snack wrapper", "Styrofoam box", "can", "card board", "face mask",
    "food waste", "glass", "paper", "plastic bag", "plastic bottle", "plastic cup"
]

CLASS_DISPLAY = [
    "Vỏ bánh kẹo",
    "Hộp xốp",
    "Lon kim loại",
    "Giấy carton",
    "Khẩu trang",
    "Rác thực phẩm",
    "Thủy tinh",
    "Giấy",
    "Túi nilon",
    "Chai nhựa",
    "Ly nhựa",
]

# Không dấu để OpenCV vẽ lên khung hình ổn định
CLASS_BOX_TEXT = [
    "Vo banh keo", "Hop xop", "Lon kim loai", "Giay carton", "Khau trang",
    "Rac thuc pham", "Thuy tinh", "Giay", "Tui nilon", "Chai nhua", "Ly nhua"
]

BIN_GROUP = {
    0: "Rác vô cơ",
    1: "Rác vô cơ",
    2: "Rác tái chế",
    3: "Rác tái chế",
    4: "Rác vô cơ",
    5: "Rác hữu cơ",
    6: "Rác tái chế",
    7: "Rác tái chế",
    8: "Rác vô cơ",
    9: "Rác tái chế",
    10: "Rác tái chế",
}


def resolve_model_path():
    for path in MODEL_PATH_CANDIDATES:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Không tìm thấy model. Hãy đặt best.onnx vào ~/smartbin hoặc ~/smartbin/models/"
    )


# =====================================================
# 2. LUỒNG CAMERA + AI
# =====================================================

class VideoThread(QThread):
    # frame đưa lên giao diện luôn là RGB
    update_frame_signal = pyqtSignal(np.ndarray, str, float, list)
    error_signal = pyqtSignal(str)

    def __init__(self, model_path):
        super().__init__()
        self.model_path = model_path
        self.model = None
        self.picam2 = None
        self.running = True
        self.paused = False

        # Chỉ xác nhận khi vật đứng yên vài frame
        self.history = []
        self.frames_to_wait = 12
        self.move_tolerance = 70

    def run(self):
        try:
            print("Đang load model:", self.model_path)
            self.model = YOLO(self.model_path)

            print("Đang khởi động Picamera2...")
            self.picam2 = Picamera2()
            config = self.picam2.create_preview_configuration(
                main={"format": PICAMERA_FORMAT, "size": (CAMERA_WIDTH, CAMERA_HEIGHT)}
            )
            self.picam2.configure(config)

            # Camera Module 3 autofocus. Nếu không hỗ trợ thì bỏ qua.
            try:
                self.picam2.set_controls({"AfMode": 2})
            except Exception as e:
                print("Không bật được autofocus continuous:", e)

            self.picam2.start()
            print("Picamera2 đã chạy")

        except Exception as e:
            msg = f"Lỗi khởi động camera/model: {repr(e)}"
            print(msg)
            self.error_signal.emit(msg)
            self.running = False
            return

        while self.running:
            if self.paused:
                self.msleep(40)
                continue

            try:
                raw_frame = self.picam2.capture_array()
            except Exception as e:
                msg = f"Lỗi đọc frame từ camera: {repr(e)}"
                print(msg)
                self.error_signal.emit(msg)
                self.msleep(100)
                continue

            if raw_frame is None:
                self.msleep(10)
                continue

            # Chuẩn hóa frame để hiển thị RGB đúng màu
            if FRAME_COLOR_ORDER.upper() == "RGB":
                frame_rgb = raw_frame.copy()
            else:
                frame_rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)

            if FLIP_HORIZONTAL:
                frame_rgb = cv2.flip(frame_rgb, 1)

            # YOLO thường làm việc ổn với BGR kiểu OpenCV
            frame_bgr_for_yolo = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            detected_label = ""
            confidence = 0.0
            bbox_data = []

            try:
                results = self.model.predict(
                    frame_bgr_for_yolo,
                    imgsz=YOLO_IMGSZ,
                    conf=CONF_THRESHOLD,
                    max_det=1,
                    verbose=False,
                )[0]
            except Exception as e:
                msg = f"Lỗi YOLO predict: {repr(e)}"
                print(msg)
                self.error_signal.emit(msg)
                self.update_frame_signal.emit(frame_rgb, "", 0.0, [])
                self.msleep(100)
                continue

            if len(results.boxes) > 0:
                boxes = results.boxes
                best_idx = int(boxes.conf.argmax().item())
                box = boxes[best_idx]

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                if 0 <= cls_id < len(CLASS_BOX_TEXT):
                    # Vẽ trực tiếp lên frame RGB: màu tuple là RGB
                    cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (20, 170, 80), 3)
                    box_text = f"{CLASS_BOX_TEXT[cls_id]} {conf:.2f}"
                    cv2.putText(
                        frame_rgb,
                        box_text,
                        (x1, max(y1 - 8, 24)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (20, 170, 80),
                        2,
                        cv2.LINE_AA,
                    )

                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    self.history.append((cls_id, cx, cy))

                    if len(self.history) > self.frames_to_wait:
                        self.history.pop(0)

                    is_stationary = False
                    if len(self.history) == self.frames_to_wait:
                        classes = [item[0] for item in self.history]
                        if len(set(classes)) == 1:
                            cxs = [item[1] for item in self.history]
                            cys = [item[2] for item in self.history]
                            max_dx = max(cxs) - min(cxs)
                            max_dy = max(cys) - min(cys)
                            if max_dx < self.move_tolerance and max_dy < self.move_tolerance:
                                is_stationary = True

                    if is_stationary:
                        detected_label = CLASS_DISPLAY[cls_id]
                        confidence = conf
                        bbox_data = [cls_id, x1, y1, x2, y2]
                        self.paused = True
                        self.history.clear()
            else:
                self.history.clear()

            self.update_frame_signal.emit(frame_rgb, detected_label, confidence, bbox_data)

        if self.picam2 is not None:
            try:
                self.picam2.stop()
            except Exception:
                pass

    def stop(self):
        self.running = False
        self.wait(3000)

    def resume(self):
        self.history.clear()
        self.paused = False


# =====================================================
# 3. GIAO DIỆN 7.3 INCH
# =====================================================

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Thùng rác thông minh AI")
        self.resize(800, 480)

        self.current_frame = None      # RGB
        self.current_label = ""
        self.current_confidence = 0.0
        self.current_bbox = []

        self.setup_ui()

        model_path = resolve_model_path()
        self.ai_thread = VideoThread(model_path)
        self.ai_thread.update_frame_signal.connect(self.update_image)
        self.ai_thread.error_signal.connect(self.show_error)
        self.ai_thread.start()

    def setup_ui(self):
        self.setStyleSheet("""
            QMainWindow { background-color: #F4F7F5; }
            QLabel { color: #1F2933; font-family: Arial; }

            QFrame#CameraCard, QFrame#PanelCard {
                background-color: #FFFFFF;
                border-radius: 12px;
                border: 1px solid #E5E7EB;
            }

            QLabel#AppTitle {
                color: #0F5132;
                font-size: 22px;
                font-weight: 800;
            }
            QLabel#AppSubtitle {
                color: #52616B;
                font-size: 11px;
            }
            QLabel#SectionTitle {
                color: #0F5132;
                font-size: 15px;
                font-weight: 700;
            }
            QLabel#VideoLabel {
                background-color: #101820;
                color: #E5E7EB;
                border-radius: 8px;
                font-size: 13px;
            }
            QLabel#HintLabel {
                color: #6B7280;
                font-size: 10px;
            }
            QLabel#StatusLabel {
                color: #4B5563;
                font-size: 12px;
                font-weight: 700;
            }
            QLabel#DetectedLabel {
                color: #0B5D3B;
                font-size: 22px;
                font-weight: 800;
            }
            QLabel#ConfidenceLabel {
                color: #2563EB;
                font-size: 12px;
                font-weight: 700;
            }
            QLabel#BinLabel {
                background-color: #E8F7EF;
                color: #0F5132;
                border-radius: 8px;
                padding: 7px;
                font-size: 13px;
                font-weight: 800;
            }
            QLabel#ToastLabel {
                background-color: #FFF7ED;
                color: #9A3412;
                border-radius: 8px;
                padding: 6px;
                font-size: 10px;
                font-weight: 700;
            }
            QLabel#ErrorLabel {
                background-color: #FEE2E2;
                color: #991B1B;
                border-radius: 8px;
                padding: 6px;
                font-size: 10px;
                font-weight: 700;
            }

            QPushButton {
                border-radius: 9px;
                padding: 5px;
                min-height: 31px;
                font-size: 12px;
                font-weight: 800;
            }
            QPushButton:disabled {
                background-color: #D1D5DB;
                color: #6B7280;
            }
            QPushButton#BtnCorrect { background-color: #16A34A; color: white; }
            QPushButton#BtnWrong { background-color: #DC2626; color: white; }
            QPushButton#BtnSkip {
                background-color: #F3F4F6;
                color: #374151;
                border: 1px solid #D1D5DB;
            }
            QPushButton#BtnExit { background-color: #6B7280; color: white; }
            QPushButton#ClassButton {
                background-color: #F9FAFB;
                color: #1F2937;
                border: 1px solid #D1D5DB;
                font-size: 11px;
                min-height: 29px;
            }
            QPushButton#ClassButton:hover {
                background-color: #E8F7EF;
                border: 1px solid #16A34A;
                color: #0F5132;
            }
            QPushButton#BtnCancel { background-color: #6B7280; color: white; }
        """)

        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(8, 6, 8, 8)
        root_layout.setSpacing(6)

        # Header nhỏ cho màn hình 7.3 inch
        header_layout = QVBoxLayout()
        header_layout.setSpacing(0)

        self.title_label = QLabel("THÙNG RÁC THÔNG MINH AI")
        self.title_label.setObjectName("AppTitle")
        self.title_label.setAlignment(Qt.AlignCenter)

        self.subtitle_label = QLabel("Đưa rác vào vùng camera – hệ thống sẽ gợi ý đúng ngăn")
        self.subtitle_label.setObjectName("AppSubtitle")
        self.subtitle_label.setAlignment(Qt.AlignCenter)

        header_layout.addWidget(self.title_label)
        header_layout.addWidget(self.subtitle_label)
        root_layout.addLayout(header_layout)

        main_layout = QHBoxLayout()
        main_layout.setSpacing(8)

        # Camera bên trái
        camera_card = QFrame()
        camera_card.setObjectName("CameraCard")
        camera_layout = QVBoxLayout(camera_card)
        camera_layout.setContentsMargins(8, 7, 8, 8)
        camera_layout.setSpacing(5)

        camera_title = QLabel("Khu vực nhận diện")
        camera_title.setObjectName("SectionTitle")

        self.video_label = QLabel("Đang khởi động camera...")
        self.video_label.setObjectName("VideoLabel")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(430, 315)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.camera_hint = QLabel("Đặt 1 vật rác rõ trong khung hình, giữ yên để AI xác nhận.")
        self.camera_hint.setObjectName("HintLabel")
        self.camera_hint.setAlignment(Qt.AlignCenter)

        camera_layout.addWidget(camera_title)
        camera_layout.addWidget(self.video_label, stretch=1)
        camera_layout.addWidget(self.camera_hint)

        main_layout.addWidget(camera_card, stretch=3)

        # Panel bên phải
        panel_card = QFrame()
        panel_card.setObjectName("PanelCard")
        panel_card.setFixedWidth(255)
        panel_layout = QVBoxLayout(panel_card)
        panel_layout.setContentsMargins(8, 7, 8, 8)
        panel_layout.setSpacing(5)

        self.stack_widget = QStackedWidget()
        self.stack_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.setup_confirm_ui()
        self.setup_correction_ui()

        panel_layout.addWidget(self.stack_widget)
        main_layout.addWidget(panel_card, stretch=0)

        root_layout.addLayout(main_layout, stretch=1)

    def setup_confirm_ui(self):
        self.confirm_widget = QWidget()
        layout = QVBoxLayout(self.confirm_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        section_title = QLabel("Kết quả nhận diện")
        section_title.setObjectName("SectionTitle")
        section_title.setAlignment(Qt.AlignCenter)

        self.status_label = QLabel("Đang chờ nhận diện...")
        self.status_label.setObjectName("StatusLabel")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setWordWrap(True)

        self.detected_label = QLabel("—")
        self.detected_label.setObjectName("DetectedLabel")
        self.detected_label.setAlignment(Qt.AlignCenter)
        self.detected_label.setWordWrap(True)

        self.confidence_label = QLabel("")
        self.confidence_label.setObjectName("ConfidenceLabel")
        self.confidence_label.setAlignment(Qt.AlignCenter)

        self.bin_label = QLabel("Ngăn gợi ý: —")
        self.bin_label.setObjectName("BinLabel")
        self.bin_label.setAlignment(Qt.AlignCenter)
        self.bin_label.setWordWrap(True)

        self.question_label = QLabel("Kết quả có đúng không?")
        self.question_label.setObjectName("HintLabel")
        self.question_label.setAlignment(Qt.AlignCenter)
        self.question_label.setWordWrap(True)

        self.btn_correct = QPushButton("✓ Đúng rồi")
        self.btn_correct.setObjectName("BtnCorrect")
        self.btn_correct.clicked.connect(self.save_correct)
        self.btn_correct.setEnabled(False)
        self.btn_correct.setMinimumHeight(36)

        self.btn_wrong = QPushButton("✕ Chưa đúng")
        self.btn_wrong.setObjectName("BtnWrong")
        self.btn_wrong.clicked.connect(self.show_correction_menu)
        self.btn_wrong.setEnabled(False)
        self.btn_wrong.setMinimumHeight(36)

        self.btn_skip = QPushButton("Bỏ qua")
        self.btn_skip.setObjectName("BtnSkip")
        self.btn_skip.clicked.connect(self.resume_scanning)
        self.btn_skip.setEnabled(False)
        self.btn_skip.setMinimumHeight(36)

        self.btn_exit = QPushButton("Thoát")
        self.btn_exit.setObjectName("BtnExit")
        self.btn_exit.clicked.connect(self.close)
        self.btn_exit.setFixedSize(105, 36)

        self.toast_label = QLabel("Khi bạn phản hồi, hệ thống có thêm dữ liệu để cải thiện khả năng nhận diện.")
        self.toast_label.setObjectName("ToastLabel")
        self.toast_label.setAlignment(Qt.AlignCenter)
        self.toast_label.setWordWrap(True)

        self.error_label = QLabel("")
        self.error_label.setObjectName("ErrorLabel")
        self.error_label.setAlignment(Qt.AlignCenter)
        self.error_label.setWordWrap(True)
        self.error_label.hide()

        layout.addWidget(section_title)
        layout.addWidget(self.status_label)
        layout.addWidget(self.detected_label)
        layout.addWidget(self.confidence_label)
        layout.addSpacing(4)
        layout.addWidget(self.bin_label)
        layout.addSpacing(6)
        layout.addWidget(self.question_label)

        # Giữ 3 ô phản hồi ở giữa panel, mỗi ô nằm riêng một hàng
        layout.addWidget(self.btn_correct)
        layout.addWidget(self.btn_wrong)
        layout.addWidget(self.btn_skip)

        layout.addWidget(self.toast_label)
        layout.addWidget(self.error_label)

        # Đẩy nút Thoát xuống dưới cùng panel
        layout.addStretch(1)
        layout.addWidget(self.btn_exit, 0, Qt.AlignHCenter)

        self.stack_widget.addWidget(self.confirm_widget)

    def setup_correction_ui(self):
        self.correct_widget = QWidget()
        layout = QVBoxLayout(self.correct_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)

        title = QLabel("Chọn nhãn đúng")
        title.setObjectName("SectionTitle")
        title.setAlignment(Qt.AlignCenter)

        grid = QGridLayout()
        grid.setSpacing(5)

        for i, name in enumerate(CLASS_DISPLAY):
            btn = QPushButton(name)
            btn.setObjectName("ClassButton")
            btn.clicked.connect(lambda checked, idx=i: self.save_corrected_label(idx))
            row = i // 2
            col = i % 2
            grid.addWidget(btn, row, col)

        btn_cancel = QPushButton("Hủy")
        btn_cancel.setObjectName("BtnCancel")
        btn_cancel.clicked.connect(self.resume_scanning)

        layout.addWidget(title)
        layout.addLayout(grid)
        layout.addWidget(btn_cancel)
        layout.addStretch(1)

        self.stack_widget.addWidget(self.correct_widget)

    def update_image(self, frame_rgb, label, confidence, bbox_data):
        # frame_rgb luôn là RGB đúng màu để hiển thị
        self.current_frame = frame_rgb.copy()
        self.current_label = label
        self.current_confidence = confidence
        self.current_bbox = bbox_data

        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w
        qt_image = QImage(
            frame_rgb.data,
            w,
            h,
            bytes_per_line,
            QImage.Format_RGB888,
        ).copy()

        pixmap = QPixmap.fromImage(qt_image).scaled(
            self.video_label.width(),
            self.video_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.video_label.setPixmap(pixmap)

        if label and len(bbox_data) > 0:
            cls_id = bbox_data[0]
            bin_name = BIN_GROUP.get(cls_id, "Chưa xác định")

            self.status_label.setText("AI đã phát hiện vật rác")
            self.detected_label.setText(label)
            self.confidence_label.setText(f"Độ tin cậy: {confidence * 100:.1f}%")
            self.bin_label.setText(f"Ngăn gợi ý: {bin_name}")

            self.btn_correct.setEnabled(True)
            self.btn_wrong.setEnabled(True)
            self.btn_skip.setEnabled(True)
        else:
            self.status_label.setText("Đang chờ nhận diện...")
            self.detected_label.setText("—")
            self.confidence_label.setText("")
            self.bin_label.setText("Ngăn gợi ý: —")

    def write_yolo_label(self, folder_path, cls_id):
        if self.current_frame is None or len(self.current_bbox) == 0:
            return None, None

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        img_filename = f"{timestamp}.jpg"
        txt_filename = f"{timestamp}.txt"

        img_path = os.path.join(folder_path, img_filename)
        txt_path = os.path.join(folder_path, txt_filename)

        # current_frame là RGB, cv2.imwrite cần BGR
        frame_bgr = cv2.cvtColor(self.current_frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(img_path, frame_bgr)

        _, x1, y1, x2, y2 = self.current_bbox
        img_h, img_w, _ = self.current_frame.shape

        x_center = ((x1 + x2) / 2) / img_w
        y_center = ((y1 + y2) / 2) / img_h
        box_w = (x2 - x1) / img_w
        box_h = (y2 - y1) / img_h

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(
                f"{cls_id} {x_center:.6f} {y_center:.6f} "
                f"{box_w:.6f} {box_h:.6f}\n"
            )

        return img_filename, txt_filename

    def save_correct(self):
        if len(self.current_bbox) == 0:
            self.resume_scanning()
            return

        original_cls_id = self.current_bbox[0]
        img, txt = self.write_yolo_label(CORRECT_DIR, original_cls_id)

        if img:
            print(f"Đã lưu mẫu đúng: {img}, {txt}")
            self.show_message("Đã lưu mẫu đúng.")

        self.resume_scanning(delay_ms=500)

    def show_correction_menu(self):
        self.stack_widget.setCurrentWidget(self.correct_widget)

    def save_corrected_label(self, new_cls_id):
        img, txt = self.write_yolo_label(CORRECTED_DIR, new_cls_id)

        if img:
            print(f"Đã sửa nhãn thành {CLASS_DISPLAY[new_cls_id]}: {img}, {txt}")
            self.show_message("Đã lưu nhãn đã sửa.")

        self.resume_scanning(delay_ms=600)

    def resume_scanning(self, delay_ms=0):
        def do_resume():
            self.stack_widget.setCurrentWidget(self.confirm_widget)
            self.status_label.setText("Đang chờ nhận diện...")
            self.detected_label.setText("—")
            self.confidence_label.setText("")
            self.bin_label.setText("Ngăn gợi ý: —")
            self.btn_correct.setEnabled(False)
            self.btn_wrong.setEnabled(False)
            self.btn_skip.setEnabled(False)
            self.ai_thread.resume()

        if delay_ms > 0:
            QTimer.singleShot(delay_ms, do_resume)
        else:
            do_resume()

    def show_message(self, message):
        self.toast_label.setText(message)
        QTimer.singleShot(
            2200,
            lambda: self.toast_label.setText("Phản hồi của bạn giúp hệ thống cải thiện dữ liệu."),
        )

    def show_error(self, message):
        self.error_label.setText(message)
        self.error_label.show()

    def closeEvent(self, event):
        if hasattr(self, "ai_thread"):
            self.ai_thread.stop()
        event.accept()

    def enable_fullscreen(self):
        self.setWindowFlags(Qt.FramelessWindowHint)
        self.showFullScreen()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    window = MainWindow()
    if os.path.exists("Logo-ko-nen.png"):
        window.setWindowIcon(QIcon("Logo-ko-nen.png"))
    window.enable_fullscreen()

    sys.exit(app.exec_())
