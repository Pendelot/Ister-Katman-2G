from __future__ import annotations

import os
import sys

import torch
from PySide6 import QtCore, QtWidgets
from PySide6.QtGui import QGuiApplication, QPixmap

from .bilesenler import Bolum, ChipEtiketi, DosyaSatiri, Kart, aciklama_buyuk
from .isciler import EgitimIsci, YenidenYazIsci
from .model_deposu import ModelDeposu
from .tema import Tema
from .yardimcilar import VAR_SAYILAN_ADAPTOR_DIZINI

SEKME_PANE_UST_KAYDIR = 1
SEKME_ETIKET_UST_MARJ = 1


class AnaPencere(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("İster Katman-2")
        self.resize(1280, 780)

        govde = QtWidgets.QWidget()
        self.setCentralWidget(govde)

        v = QtWidgets.QVBoxLayout(govde)
        v.setContentsMargins(12, 4, 12, 8)
        v.setSpacing(2)

        self.ust_cubuk = QtWidgets.QWidget()
        hb = QtWidgets.QHBoxLayout(self.ust_cubuk)
        hb.setContentsMargins(8, 2, 8, 2)
        hb.setSpacing(6)

        logo_yolu = os.path.join(os.path.dirname(__file__), "ikonlar", "logo.png")
        self.logo_lbl = QtWidgets.QLabel()
        pixmap = QPixmap(logo_yolu).scaled(64, 64, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.logo_lbl.setPixmap(pixmap)
        hb.addWidget(self.logo_lbl)

        self.chip_cuda = ChipEtiketi("CUDA Açık", renk="#5cc3aa")
        self.chip_gpu = ChipEtiketi("", renk="#6ea6ff")
        self.chip_adp = ChipEtiketi(
            f"Adaptör: {os.path.basename(ModelDeposu.etkin_adaptor_klasoru())}",
            renk="#b5a7ff",
        )
        hb.addStretch(1)
        hb.addWidget(self.chip_cuda)
        hb.addWidget(self.chip_gpu)
        hb.addWidget(self.chip_adp)

        self.sekmeler = QtWidgets.QTabWidget()
        self.sekmeler.setContentsMargins(0, 0, 0, 0)
        self.sekmeler.setStyleSheet(
            f"""
            QTabWidget::pane {{
                top: {SEKME_PANE_UST_KAYDIR}px;
            }}
            QTabBar::tab {{
                margin-top: {SEKME_ETIKET_UST_MARJ}px;
                padding: 5px 12px;
            }}
            """
        )

        v.addWidget(self.ust_cubuk, 0)
        v.addWidget(self.sekmeler, 1)

        self._sekme_egitim()
        self._sekme_yeniden_yazim()

        if torch.cuda.is_available():
            self.chip_cuda.setText("CUDA Açık")
            try:
                self.chip_gpu.setText(torch.cuda.get_device_name(0))
            except Exception:
                self.chip_gpu.setText("GPU")
        else:
            self.chip_cuda.setText("CUDA Kapalı")
            self.chip_gpu.setText("CPU")

    def _sekme_egitim(self):
        sayfa = QtWidgets.QWidget()
        self.sekmeler.addTab(sayfa, "Eğitim")

        g = QtWidgets.QGridLayout(sayfa)
        g.setContentsMargins(4, 0, 4, 4)
        g.setHorizontalSpacing(18)
        g.setVerticalSpacing(10)

        bolum_veri = Bolum("Veri Yolları")
        bolum_hpar = Bolum("Hiperparametreler")
        bolum_lora = Bolum("LoRA Ayarları")
        bolum_basla = Bolum("Eğitimi Başlat")

        g.addWidget(bolum_veri, 0, 0)
        g.addWidget(bolum_hpar, 0, 1)
        g.addWidget(bolum_lora, 1, 0)
        g.addWidget(bolum_basla, 1, 1)
        g.setColumnStretch(0, 6)
        g.setColumnStretch(1, 5)

        self.sat_train = DosyaSatiri("Train JSONL", "JSONL (*.jsonl)")
        self.sat_dev = DosyaSatiri("Dev JSONL", "JSONL (*.jsonl)")
        self.sat_cikti = DosyaSatiri("Çıktı Klasörü", "", False)
        self.sat_cikti.txt.setText(VAR_SAYILAN_ADAPTOR_DIZINI)
        self.sat_cikti.btn.setText("Klasör")
        self.sat_cikti.btn.clicked.disconnect()
        self.sat_cikti.btn.clicked.connect(self._klasor_sec)

        kv = bolum_veri.lay
        kv.addWidget(QtWidgets.QLabel("Train JSONL"), 0, 0)
        kv.addWidget(self.sat_train, 0, 1)
        kv.addWidget(QtWidgets.QLabel("Dev JSONL"), 1, 0)
        kv.addWidget(self.sat_dev, 1, 1)
        kv.addWidget(QtWidgets.QLabel("Çıktı Klasörü"), 2, 0)
        kv.addWidget(self.sat_cikti, 2, 1)
        kv.setColumnStretch(1, 1)

        self.spin_r = QtWidgets.QSpinBox()
        self.spin_r.setRange(2, 128)
        self.spin_r.setValue(16)

        self.spin_alpha = QtWidgets.QSpinBox()
        self.spin_alpha.setRange(2, 256)
        self.spin_alpha.setValue(32)

        self.spin_dropout = QtWidgets.QDoubleSpinBox()
        self.spin_dropout.setRange(0.0, 0.9)
        self.spin_dropout.setSingleStep(0.01)
        self.spin_dropout.setValue(0.05)

        kl = bolum_lora.lay
        kl.addWidget(QtWidgets.QLabel("LoRA r"), 0, 0)
        kl.addWidget(self.spin_r, 0, 1)
        kl.addWidget(QtWidgets.QLabel("LoRA alpha"), 1, 0)
        kl.addWidget(self.spin_alpha, 1, 1)
        kl.addWidget(QtWidgets.QLabel("LoRA dropout"), 2, 0)
        kl.addWidget(self.spin_dropout, 2, 1)
        kl.setColumnStretch(1, 1)

        self.spin_lr = QtWidgets.QDoubleSpinBox()
        self.spin_lr.setRange(1e-6, 1e-2)
        self.spin_lr.setDecimals(6)
        self.spin_lr.setValue(5e-5)

        self.spin_epoch = QtWidgets.QSpinBox()
        self.spin_epoch.setRange(1, 20)
        self.spin_epoch.setValue(4)

        self.spin_batch = QtWidgets.QSpinBox()
        self.spin_batch.setRange(1, 32)
        self.spin_batch.setValue(8)

        kh = bolum_hpar.lay
        kh.addWidget(QtWidgets.QLabel("Öğrenme Oranı"), 0, 0)
        kh.addWidget(self.spin_lr, 0, 1)
        kh.addWidget(QtWidgets.QLabel("Epoch"), 1, 0)
        kh.addWidget(self.spin_epoch, 1, 1)
        kh.addWidget(QtWidgets.QLabel("Batch (per device)"), 2, 0)
        kh.addWidget(self.spin_batch, 2, 1)
        kh.setColumnStretch(1, 1)

        self.btn_egit = QtWidgets.QPushButton("🚀 Eğitimi Başlat")
        self.btn_egit.setProperty("tip", "birincil")
        self.btn_egit.clicked.connect(self._egitimi_baslat)

        kb = bolum_basla.lay
        kb.addWidget(self.btn_egit, 0, 0, 1, 2)
        kb.addWidget(
            aciklama_buyuk(
                "• LR (Learning Rate): ağırlık güncelleme büyüklüğü.\n"
                "• Epoch: veri kümesinin baştan sona tarandığı tur sayısı.\n"
                "• Batch: adım başına örnek adedi; bellek/kararlılık dengesi.\n"
                "• LoRA r: düşük-rank boyutu; r↑ kapasite ve maliyet artar.\n"
                "• LoRA alpha: LoRA çıkış ölçeği; etkin etkiyi ayarlar.\n"
                "• LoRA dropout: aşırı uyumu azaltır; çok yüksekse öğrenme zorlaşır."
            ),
            1,
            0,
            1,
            2,
        )

        kart_log = Kart("Eğitim Günlüğü")
        self.log_egitim = QtWidgets.QTextEdit()
        self.log_egitim.setReadOnly(True)
        self.log_egitim.setMinimumHeight(96)
        kart_log.lay.addWidget(self.log_egitim, 0, 0, 1, 2)
        g.addWidget(kart_log, 2, 0, 1, 2)
        g.setRowStretch(2, 1)

    def _egitimi_baslat(self):
        yol_train = self.sat_train.txt.text().strip()
        yol_dev = self.sat_dev.txt.text().strip()
        cikti_klasor = self.sat_cikti.txt.text().strip()

        if not (yol_train and os.path.isfile(yol_train)):
            return self._uyari("Lütfen geçerli Train JSONL seçin.")
        if not (yol_dev and os.path.isfile(yol_dev)):
            return self._uyari("Lütfen geçerli Dev JSONL seçin.")
        if not cikti_klasor:
            return self._uyari("Lütfen çıktı klasörünü belirtin.")

        os.makedirs(cikti_klasor, exist_ok=True)

        self.isci_egitim = EgitimIsci(
            yol_train,
            yol_dev,
            cikti_klasor,
            lr=float(self.spin_lr.value()),
            epoch=int(self.spin_epoch.value()),
            batch=int(self.spin_batch.value()),
            lora_r=int(self.spin_r.value()),
            lora_alpha=int(self.spin_alpha.value()),
            lora_dropout=float(self.spin_dropout.value()),
        )
        self.isci_egitim.sinyal_log.connect(lambda s: self.log_egitim.append(s))
        self.isci_egitim.sinyal_bitti.connect(self._egitim_bitti)
        self.isci_egitim.start()

    def _egitim_bitti(self, mesaj: str, basarili: bool):
        if basarili:
            self.log_egitim.append(mesaj)
            ModelDeposu.ayarlari_degistir(self.sat_cikti.txt.text().strip())
            self.chip_adp.setText(f"Adaptör: {os.path.basename(ModelDeposu.etkin_adaptor_klasoru())}")
            self.statusBar().showMessage("Eğitim tamamlandı • Adaptör güncellendi", 4000)
        else:
            self._uyari("Eğitim başarısız:\n" + mesaj)

    def _sekme_yeniden_yazim(self):
        sayfa = QtWidgets.QWidget()
        self.sekmeler.addTab(sayfa, "Yeniden Yazım")

        g = QtWidgets.QGridLayout(sayfa)
        g.setContentsMargins(4, 0, 4, 4)
        g.setHorizontalSpacing(18)
        g.setVerticalSpacing(10)

        b_dosyalar = Bolum("Dosyalar")
        b_ayar = Bolum("Ayar")
        g.addWidget(b_dosyalar, 0, 0, 1, 2)
        g.addWidget(b_ayar, 0, 2, 1, 1)

        self.sat_girdi = DosyaSatiri("Girdi (JSONL/CSV)", "JSONL/CSV (*.jsonl *.csv)")
        self.sat_cikti_y = DosyaSatiri("Çıktı Dosyası", "JSONL (*.jsonl)", kip_kaydet=True)

        ld = b_dosyalar.lay
        ld.addWidget(QtWidgets.QLabel("Girdi Dosyası"), 0, 0)
        ld.addWidget(self.sat_girdi, 0, 1)
        ld.addWidget(QtWidgets.QLabel("Çıktı Dosyası"), 1, 0)
        ld.addWidget(self.sat_cikti_y, 1, 1)
        ld.setColumnStretch(1, 1)

        self.chk_talimatli = QtWidgets.QCheckBox("Talimatlı giriş kullan (önerilir)")
        self.chk_talimatli.setObjectName("switch")
        la = b_ayar.lay
        la.addWidget(self.chk_talimatli, 0, 0)

        b_yurut = Bolum("Çalıştır")
        self.btn_yurut = QtWidgets.QPushButton("📦 Toplu Yeniden Yaz")
        self.btn_yurut.setProperty("tip", "birincil")
        self.btn_yurut.clicked.connect(self._yeniden_yazimi_baslat)
        self.ilerleme = QtWidgets.QProgressBar()
        self.ilerleme.setRange(0, 100)

        ly = b_yurut.lay
        ly.addWidget(self.btn_yurut, 0, 0, 1, 2)
        ly.addWidget(self.ilerleme, 1, 0, 1, 2)
        g.addWidget(b_yurut, 1, 0, 1, 3)

        k_log = Kart("Günlük")
        self.log_cikti = QtWidgets.QTextEdit()
        self.log_cikti.setReadOnly(True)
        self.log_cikti.setMinimumHeight(96)
        k_log.lay.addWidget(self.log_cikti, 0, 0, 1, 2)
        g.addWidget(k_log, 2, 0, 1, 3)
        g.setRowStretch(2, 1)

    def _yeniden_yazimi_baslat(self):
        girdi = self.sat_girdi.txt.text().strip()
        cikti = self.sat_cikti_y.txt.text().strip()
        if not (girdi and os.path.isfile(girdi)):
            return self._uyari("Lütfen geçerli girdi dosyası seçin (JSONL/CSV).")
        os.makedirs(os.path.dirname(cikti) or ".", exist_ok=True)

        self.log_cikti.clear()
        self.ilerleme.setValue(0)

        self.isci_yaz = YenidenYazIsci(girdi, cikti, self.chk_talimatli.isChecked())
        self.isci_yaz.sinyal_log.connect(lambda s: self.log_cikti.append(s))
        self.isci_yaz.sinyal_ilerleme.connect(self.ilerleme.setValue)
        self.isci_yaz.sinyal_bitti.connect(self._yazim_bitti)
        self.isci_yaz.start()

    def _yazim_bitti(self, mesaj: str, basarili: bool):
        if basarili:
            self.ilerleme.setValue(100)
            self.statusBar().showMessage("Yeniden yazım tamamlandı", 3000)
        else:
            self._uyari("Yeniden yazım başarısız:\n" + mesaj)

    def _klasor_sec(self):
        yol = QtWidgets.QFileDialog.getExistingDirectory(self, "Klasör Seç", os.getcwd())
        if yol:
            self.sat_cikti.txt.setText(yol)

    def _uyari(self, mesaj: str):
        QtWidgets.QMessageBox.warning(self, "Uyarı", mesaj)


def calistir():
    app = QtWidgets.QApplication(sys.argv)
    Tema.uygula(app)
    p = AnaPencere()
    p.show()

    merkez = QGuiApplication.primaryScreen().availableGeometry().center()
    cerceve = p.frameGeometry()
    cerceve.moveCenter(merkez)
    p.move(cerceve.topLeft())

    sys.exit(app.exec())
