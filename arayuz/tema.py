from PySide6.QtGui import QPalette, QColor, QFont
from PySide6.QtWidgets import QApplication


def uygula_koyu_tema(uygulama: QApplication) -> None:
    arka_plan = QColor("#37404f")
    yuzey = QColor("#404a5a")
    yuzey_alt = QColor("#3a4454")
    kenar = QColor("#5b6780")
    metin = QColor("#f5f7fa")
    pasif_metin = QColor("#c7ceda")
    vurg = QColor("#6ea6ff")
    vurg2 = QColor("#5cc3aa")

    palet = QPalette()
    palet.setColor(QPalette.Window, arka_plan)
    palet.setColor(QPalette.WindowText, metin)
    palet.setColor(QPalette.Base, yuzey_alt)
    palet.setColor(QPalette.AlternateBase, QColor("#354052"))
    palet.setColor(QPalette.ToolTipBase, yuzey)
    palet.setColor(QPalette.ToolTipText, QColor("#1f232b"))
    palet.setColor(QPalette.Text, metin)
    palet.setColor(QPalette.Button, yuzey)
    palet.setColor(QPalette.ButtonText, metin)
    palet.setColor(QPalette.Highlight, vurg)
    palet.setColor(QPalette.HighlightedText, QColor("#0c1118"))
    palet.setColor(QPalette.PlaceholderText, pasif_metin)
    uygulama.setPalette(palet)
    uygulama.setFont(QFont("Segoe UI", 10))

    uygulama.setStyleSheet(
        f"""
    QWidget {{ background: {arka_plan.name()}; color: {metin.name()}; font-size: 13px; }}
    QLabel {{ background: transparent; border: none; }}

    QFrame#kart {{
        background: {yuzey.name()};
        border: 1px solid {kenar.name()};
        border-radius: 12px;
    }}

    QLabel#baslik2 {{ font-size: 15px; font-weight: 700; color: {metin.name()}; }}
    QLabel#ipucu  {{ color: {pasif_metin.name()}; font-size: 12px; }}
    QLabel#aciklamaBuyuk {{ color: {pasif_metin.name()}; font-size: 14px; }}

    QPushButton {{
        background: {yuzey.name()};
        border: 1px solid {kenar.name()};
        border-radius: 10px;
        padding: 8px 12px;
    }}
    QPushButton:hover {{ border-color: {vurg.name()}; }}
    QPushButton:pressed {{ background: {yuzey_alt.name()}; }}
    QPushButton:disabled {{ color: {pasif_metin.name()}; background: #3b465a; }}
    QPushButton[tip="birincil"] {{
        background: {vurg.name()};
        border-color: {vurg.name()};
        font-weight: 700; color: #0c1118;
    }}
    QPushButton[tip="birincil"]:hover {{ background: #82b3ff; }}

    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background: {yuzey_alt.name()};
        border: 1px solid {kenar.name()};
        border-radius: 10px;
        padding: 8px 10px;
        selection-background-color: {vurg.name()};
        selection-color: #0c1118;
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border-color: {vurg.name()};
        background: #3f4a5d;
    }}
    QLineEdit::placeholder {{ color: {pasif_metin.name()}; }}

    QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
        background: rgba(110,166,255,0.28);
        border: 1px solid {vurg.name()};
        border-radius: 6px; width: 20px; margin: 2px;
    }}
    QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{
        background: rgba(110,166,255,0.42);
    }}
    QAbstractSpinBox::up-button:pressed, QAbstractSpinBox::down-button:pressed {{
        background: #4f86e6;
    }}
    QAbstractSpinBox::up-arrow, QAbstractSpinBox::down-arrow {{ width: 10px; height: 10px; }}

    QTabBar::tab {{
        background: {yuzey_alt.name()};
        color: {metin.name()};
        border: 1px solid {kenar.name()};
        border-top-left-radius: 8px; border-top-right-radius: 8px;
        padding: 6px 12px; margin-right: 2px;
    }}
    QTabBar::tab:selected {{ background: {yuzey.name()}; }}
    QTabWidget::pane {{ border: 1px solid {kenar.name()}; top: -1px; }}
    QWidget#sekmeKose {{ background: transparent; }}

    QProgressBar {{
        border: 1px solid {kenar.name()};
        border-radius: 10px;
        text-align: center;
        background: {yuzey_alt.name()};
    }}
    QProgressBar::chunk {{ border-radius: 10px; background: {vurg2.name()}; }}

    QCheckBox#switch {{ spacing: 10px; }}
    QCheckBox#switch::indicator {{
        width: 42px; height: 22px; border-radius: 11px;
        background: #6a7993; border: 1px solid {kenar.name()};
    }}
    QCheckBox#switch::indicator:checked {{
        background: {vurg2.name()};
        border: 1px solid #4aa78f;
    }}
    """
    )


class Tema:
    @staticmethod
    def uygula(app: QApplication) -> None:
        uygula_koyu_tema(app)
