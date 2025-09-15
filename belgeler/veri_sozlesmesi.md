# Veri Sözleşmesi (JSONL)
Her satır 1 örnek çifti ifade eder.

Alanlar:
- kayit_id: *string* (opsiyonel)
- girdi: *string* — kötü/orta/iyi cümle
- hedef: *string* — olgun ‘shall’ cümlesi
- kontrol_etiketleri: *string[]* — örn. ["TEK","OLCULEBILIR","DOGRULANABILIR"]
- zorluk: *string* — "kotu" | "orta" | "iyi"

Dosyalar:
- veri/ciftler_train.jsonl
- veri/ciftler_dev.jsonl
