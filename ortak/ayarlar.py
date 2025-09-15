TEMEL_MODEL = "google/flan-t5-base"
MAKS_GIRDI_UZUNLUK = 192
MAKS_HEDEF_UZUNLUK = 96

IZINLI_SOZLUK = set()

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_HEDEF_MODULLER = ["q", "k", "v", "o"]

OGRENME_ORANI = 5e-5
EPOCH_SAYISI = 4
CIHAZ_HARITASI = "auto"
AGIM_ADIMLARI = 4
AGIRLIK_CURUME = 0.01
ISINMA_ORANI = 0.06
GUNLUKLEME_ADIMI = 50
KAYIT_SINIRI = 2

TOPLU_BOYUTU_EGITIM = 8
TOPLU_BOYUTU_DEGER = 8

VERI_TRAIN = "veri/ciftler_train.jsonl"
VERI_DEV = "veri/ciftler_dev.jsonl"

MODEL_CIKTI_KLASORU = r"C:\Users\furka\Desktop\Ister Katman-2\modeller\flan_t5_lora"
INFER_GIRDI = "ciktilar/k2a_skorlu.jsonl"
INFER_CIKTI = "ciktilar/k2b_yeniden_yazim.jsonl"
