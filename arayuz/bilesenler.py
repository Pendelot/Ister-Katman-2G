from __future__ import annotations
import os
from PySide6 import QtWidgets, QtCore


class ChipEtiketi(QtWidgets.QLabel):
    """Üst sağ köşedeki rozetler — oval ve belirgin."""
    def __init__(self, metin: str = "", ebeveyn=None, renk: str = "#6ea6ff"):
        super().__init__(metin, ebeveyn)
        self.setObjectName("chip")
        self.setStyleSheet(
            f"""
            QLabel#chip {{
                background: {renk};
                color: #0c1118;
                border: 1px solid #4f5e78;
                border-radius: 20px;
                padding: 6px 14px;
                font-weight: 800;
                letter-spacing: .2px;
            }}
            """
        )
        self.setMargin(0)


def baslik2(metin: str) -> QtWidgets.QLabel:
    lbl = QtWidgets.QLabel(metin)
    lbl.setObjectName("baslik2")
    return lbl


def ipucu(metin: str) -> QtWidgets.QLabel:
    lbl = QtWidgets.QLabel(metin)
    lbl.setObjectName("ipucu")
    return lbl


def aciklama_buyuk(metin: str) -> QtWidgets.QLabel:
    lbl = QtWidgets.QLabel(metin)
    lbl.setWordWrap(True)
    lbl.setObjectName("aciklamaBuyuk")
    return lbl


class DosyaSatiri(QtWidgets.QWidget):
    """Sağında 'Seç/Kaydet/Klasör' butonlu giriş satırı."""
    def __init__(self, yer_tutucu: str, filtre: str, kip_kaydet: bool = False, ebeveyn=None):
        super().__init__(ebeveyn)
        self.yer_tutucu = yer_tutucu
        self.filtre = filtre
        self.kip_kaydet = kip_kaydet

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)

        self.txt = QtWidgets.QLineEdit()
        self.txt.setPlaceholderText(yer_tutucu)

        self.btn = QtWidgets.QPushButton(
            "Klasör" if "Klasör" in yer_tutucu else ("Kaydet" if kip_kaydet else "Seç")
        )

        h.addWidget(self.txt, 1)
        h.addWidget(self.btn, 0)

        self.btn.clicked.connect(self._ac)

    def _ac(self):
        if "Klasör" in self.yer_tutucu:
            yol = QtWidgets.QFileDialog.getExistingDirectory(self, "Klasör Seç", os.getcwd())
        elif self.kip_kaydet:
            yol, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Kaydet", self.txt.text() or os.getcwd(), self.filtre
            )
        else:
            yol, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Dosya Seç", os.getcwd(), self.filtre
            )

        if isinstance(yol, tuple):
            yol = yol[0]

        if yol:
            self.txt.setText(yol)


class Kart(QtWidgets.QFrame):
    """Mat kart paneli (günlük gibi alanlarda)."""
    def __init__(self, baslik: str, ebeveyn=None):
        super().__init__(ebeveyn)
        self.setObjectName("kart")

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(12, 12, 12, 12)
        v.setSpacing(10)

        self._lbl = baslik2(baslik)
        v.addWidget(self._lbl)

        self.govde = QtWidgets.QWidget()
        v.addWidget(self.govde, 1)

        self.lay = QtWidgets.QGridLayout(self.govde)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setHorizontalSpacing(12)
        self.lay.setVerticalSpacing(10)


class Bolum(QtWidgets.QWidget):
    """
    Kutusuz bölüm: başlık + ince ayraç çizgisi, ardından içerik.
    Train/Dev/Çıktı ve ayarlar gibi alanlarda kullanıyoruz.
    """
    def __init__(self, baslik: str, ebeveyn=None):
        super().__init__(ebeveyn)

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 2, 0, 0)
        v.setSpacing(6)

        self._lbl = baslik2(baslik)
        v.addWidget(self._lbl)

        cizgi = QtWidgets.QFrame()
        cizgi.setFrameShape(QtWidgets.QFrame.HLine)
        cizgi.setFrameShadow(QtWidgets.QFrame.Plain)
        cizgi.setStyleSheet("background:#5b6780; min-height:1px; max-height:1px;")
        v.addWidget(cizgi)

        self.govde = QtWidgets.QWidget()
        v.addWidget(self.govde, 1)

        self.lay = QtWidgets.QGridLayout(self.govde)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setHorizontalSpacing(12)
        self.lay.setVerticalSpacing(10)
