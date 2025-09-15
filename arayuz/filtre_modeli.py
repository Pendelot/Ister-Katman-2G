from PySide6.QtCore import QSortFilterProxyModel, Qt


class AdaySecimFiltresi(QSortFilterProxyModel):
    """Liste/görünümde 'Yalnız Aday' / 'Yalnız Seçilen' filtreleri."""
    TUMU, SADECE_ADAY, SADECE_SECILEN = range(3)

    def __init__(self, ebeveyn=None):
        super().__init__(ebeveyn)
        self.filtre_durumu = self.TUMU
        self.rol_aday = Qt.UserRole + 1
        self.rol_secilen = Qt.UserRole + 2

    def set_filtre(self, durum: int):
        self.filtre_durumu = durum
        self.invalidateFilter()

    def filterAcceptsRow(self, satir, ebeveyn):
        idx = self.sourceModel().index(satir, 0, ebeveyn)
        aday = bool(idx.data(self.rol_aday) or False)
        sec = bool(idx.data(self.rol_secilen) or False)

        if self.filtre_durumu == self.TUMU:
            return True
        if self.filtre_durumu == self.SADECE_ADAY:
            return aday
        if self.filtre_durumu == self.SADECE_SECILEN:
            return sec
        return True
