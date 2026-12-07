# ♟️ Satranç Bulmacalarının Zorluk Derecesinin Makine Öğrenmesi Yöntemleri ile Tahmini

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20Enabled-ee4c2c.svg)](https://pytorch.org/)
[![GBDT](https://img.shields.io/badge/GBDT-LightGBM%20%7C%20XGBoost%20%7C%20CatBoost-2ea44f.svg)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Web%20App-Streamlit-ff4b4b.svg)](https://streamlit.io/)

**Sivas Cumhuriyet Üniversitesi — Bilgisayar Mühendisliği Bölümü Bitirme Projesi**  
**Hazırlayan:** Eren Kaya  
**Son güncelleme:** 7 Aralık 2026

---

## 📌 Proje Özeti

Bu proje, satranç bulmacalarının zorluk derecesini Lichess tarafından sağlanan Glicko-2 derecelendirme puanı üzerinden tahmin etmeyi amaçlayan bir makine öğrenmesi sistemidir. Tahta yapısı ve bilinen çözüm dizisi, insan benzeri hamle tercihlerini modelleyen Maia-2 sinir ağlarının politika çıktılarıyla birleştirilir. Geliştirme deneylerinde Stockfish motorunun değerlendirmeleri de kullanılır.

- **Veri:** `RatingDeviation <= 90` filtresinden geçirilen 4.823.268 Lichess bulmacası.
- **Mevcut v4 modeli:** 107 öznitelik, LightGBM + XGBoost + CatBoost topluluğu ve 5 katlı OOF artık öğrenme.
- **Mevcut v4 test performansı:** RMSE **231,881**, MAE **178,584**, R² **0,7630**.
- **Geliştirilmiş v4:** 151 öznitelikli LightGBM, tam eğitim verisiyle eğitildi; validation RMSE **227,518**.
- **Deneysel v4:** 178 öznitelikli Stockfish + Maia-2 modeli, 360.000 bulmacalık pilotta validation RMSE **239,440**.

> 151 ve 178 öznitelikli modeller henüz nihai test değerlendirmesinden ve uygulama entegrasyonundan geçmemiştir. Pilot, tam validation ve test sonuçları birbirinin yerine kullanılmaz. Uygulamanın varsayılan modeli 107 öznitelikli v4 residual modelidir.

## 🧩 Veri Kümesi ve Model Mimarisi

Veriler `data/puzzles.db` SQLite veritabanında saklanır. Orijinal veri ayrımı sabit rastgele tohum (`seed=42`) ile oluşturulmuştur.

| Küme | Bulmaca sayısı | Kullanım |
| :--- | ---: | :--- |
| Eğitim | 3.858.440 | Model eğitimi |
| Doğrulama | 482.400 | Erken durdurma, model seçimi ve geliştirme |
| Test | 482.428 | Orijinal v4 performans değerlendirmesi |
| **Toplam** | **4.823.268** | |

Modelin girdileri FEN ve UCI biçimindeki bilinen çözüm hamleleridir. `Moves[0]` rakibin hazırlık hamlesidir; Ply 1, 3, 5, 7 ve 9 sırasıyla çözücünün birinci, ikinci, üçüncü, dördüncü ve beşinci hamlesini ifade eder. Bu nedenle sistem yalnızca FEN alanından zorluk tahmini yapan bir model değildir.

### Öznitelik grupları

| Öznitelik grubu | Sayı | Durum |
| :--- | ---: | :--- |
| Yapısal satranç öznitelikleri | 56 | Mevcut v4 |
| Maia-2 Ply 1 | 14 | Mevcut v4 |
| Maia-2 Ply 3 | 7 | Mevcut v4 |
| Ek Rapid/Blitz, aday sırası, Ply 2 ve Ply 5 sinyalleri | 17 | Mevcut v4 |
| Türetilmiş etkileşim öznitelikleri | 13 | Mevcut v4 |
| **Orijinal v4 toplamı** | **107** | Uygulamada |
| Ek yapısal ve oyun sonu öznitelikleri | +32 | Tam train/val deneyi tamamlandı |
| Maia-2 Ply 7/9 | +12 | Tam train/val deneyi tamamlandı |
| Stockfish Ply 1/3 | +27 | Pilot deneyler tamamlandı |
| **Geliştirilmiş v4 hedefi** | **178** | Tam veri eğitimi bekliyor |

Orijinal v4 eğitiminde RD tabanlı ağırlıklandırma kullanılır. Ağırlıklar, medyan RD ile ölçeklenen ters-kare oranının sınırlandırılıp ortalaması 1 olacak biçimde normalize edilmesiyle elde edilir. Topluluk tahminlerine beş katlı artık öğrenme uygulanır. Küplü B-Spline + Ridge kalibrasyonu ve heteroscedastic hata modeli ayrıca incelenmiştir.

## 📊 Mimari Evrim ve Orijinal Test Sonuçları

Aşağıdaki tarihsel sonuçlar orijinal test ayrımına (`N = 482.428`) aittir. Alt küme kapsamına dayalı seçici tahmin sonuçları tam test RMSE ile karıştırılmamalıdır.

| Sürüm | Öznitelik / mimari | Test RMSE | Test MAE | Test R² |
| :--- | :--- | ---: | ---: | ---: |
| Baseline | Sabit 1500 Elo | 476,323 | 397,014 | ≈0,0000 |
| v1 | 56 — Yapısal | 282,710 | 220,570 | 0,6477 |
| v2 | 70 — Maia-2 Ply 1 | 261,680 | 201,490 | 0,6982 |
| v3 | 84 — Maia-2 Ply 1/3 | 241,378 | 185,536 | 0,7432 |
| v3.1 | 84 — RD ağırlıkları ve belirsizlik | 241,146 | 185,263 | 0,7437 |
| **v4 (mevcut)** | **107 — Topluluk + residual** | **231,881** | **178,584** | **0,7630** |

### v4 modelleme katmanları (107 öznitelik)

| Aşama | Val RMSE | Test MSE | Test RMSE | Test MAE | Test R² |
| :--- | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 232,497 | 54.322,45 | 233,072 | 179,803 | 0,7606 |
| XGBoost (CUDA) | 233,288 | 54.697,85 | 233,876 | 180,564 | 0,7589 |
| CatBoost (GPU) | 233,883 | 54.961,57 | 234,439 | 181,429 | 0,7578 |
| GBDT topluluğu | 231,845 | 54.020,53 | 232,423 | 179,426 | 0,7619 |
| **+ Residual (α = 0,920)** | **231,367** | **53.768,67** | **231,881** | **178,584** | **0,7630** |
| + B-Spline + Ridge (deneysel) | 231,466 | 53.809,23 | 231,968 | 178,740 | 0,7628 |

Topluluk ağırlıkları: LightGBM 0,525; XGBoost 0,285; CatBoost 0,190. Residual model, sabit 1500 Elo referansına göre test RMSE değerini yaklaşık %51,32 azaltır. B-Spline kalibrasyonu tam test RMSE değerini iyileştirmediği için varsayılan tahmin modeli olarak kullanılmaz.

### Hata dağılımı (mevcut residual model)

| Gösterge | Sonuç |
| :--- | ---: |
| Mutlak hata ≤100 Elo | %36,87 |
| Mutlak hata ≤200 Elo | %64,68 |
| Mutlak hata ≤300 Elo | %81,97 |
| Mutlak hata ≤500 Elo | %96,08 |
| Mutlak hata >500 Elo | %3,92 |
| 2300+ Elo bulmacalarda RMSE | 371,556 |
| 2300+ Elo bulmacalarda recall | %24,13 |

Zorluk seviyesi yüksek bulmacalarda ortalamaya doğru çekilme ve düşük tahmin eğilimi devam etmektedir. Bu durum sonraki öznitelik geliştirmelerinin başlıca motivasyonudur.

## 🔬 Kontrollü Ablasyon ve Öznitelik Önemi

### Düzeltilmiş öznitelik grubu ablasyonu

`src/11_controlled_ablation.py` ile v3.1 tabanı doğru 84 öznitelikle yeniden değerlendirilmiştir. A–F deneylerinde aynı v4 LightGBM hiperparametreleri kullanılır; G eski v3.1 hiperparametreleriyle karşılaştırma sağlar. Gruplar ayrı ayrı A'ya eklenir, artımları doğrudan toplanamaz.

| Grup | Öznitelik sayısı | Val RMSE | Test RMSE | Test MAE | Test RMSE farkı (A'ya göre) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A — v3.1 tabanı, v4 parametreleri | 84 | 240,845 | 241,469 | 185,780 | 0,000 |
| B — + Rapid/Blitz | 89 | 240,596 | 241,062 | 185,492 | −0,407 |
| C — + Aday hamle sırası ve olasılık farkı | 89 | 241,349 | 241,830 | 186,154 | +0,361 |
| D — + Rakip Ply 2 entropisi | 87 | 240,224 | 240,936 | 185,357 | −0,532 |
| E — + Ply 5 | 88 | 232,938 | 233,500 | 180,067 | −7,969 |
| **F — Tam v4** | **107** | **232,497** | **233,072** | **179,803** | **−8,397** |
| G — v3.1 tabanı, eski parametreler | 84 | 241,275 | 241,776 | 186,182 | +0,307 |

Bu deneyde en güçlü tekil öznitelik grubu Ply 5'tir. Aday sırası grubu tek başına eklenince iyileşme görülmemiştir. Sonuçlar belirli model ve veri ayrımına aittir; nedensellik veya özniteliklerin evrensel önemi olarak yorumlanmaz.

### Permutation importance (orijinal v4 LightGBM)

25.000 test örneği ve iki tekrar üzerinden hesaplanan RMSE artışları:

| Öznitelik | RMSE artışı |
| :--- | ---: |
| `maia_p3_prob_1100` | +48,424 |
| `maia_p5_prob_1500` | +47,433 |
| `avail_checks_start` | +35,568 |
| `maia_blitz_prob_1500` | +23,384 |
| `maia_entropy_1500` | +20,801 |
| `ends_in_mate` | +19,976 |
| `maia_full_chain_prob_1900` | +15,535 |
| `first_move_is_check` | +14,701 |
| `maia_prob_1100` | +12,943 |
| `first_move_piece` | +11,484 |

Öznitelikler arasındaki korelasyonlar permutation importance değerlerini etkileyebilir.

## 🚀 Devam Eden v4 Geliştirmeleri

### 1. Tam veriyle yapısal ve Maia-2 geliştirmeleri

Bu deneylerde 3.858.440 eğitim ve 482.400 validation bulmacası, aynı LightGBM ayarlarıyla kullanılmıştır (`n_estimators=9500`, `num_leaves=319`, `learning_rate=0.042`). Yeni modellerin test performansı henüz ölçülmemiştir.

| LightGBM modeli | Val RMSE | Val MAE | Val R² |
| :--- | ---: | ---: | ---: |
| 107 öznitelik | 232,497 | 179,225 | 0,7618 |
| 139 öznitelik (+32 yapısal) | 228,938 | 176,507 | 0,7690 |
| **151 öznitelik (+12 Maia-2 Ply 7/9)** | **227,518** | **175,490** | **0,7719** |

151 öznitelikli model, orijinal LightGBM'e göre validation RMSE değerini yaklaşık %2,14 düşürmüştür. Ek yapısal bilgiler geçer piyonlar, piyon yapısı, şah uzaklıkları ve çözüm sırasındaki hamle hareketliliğini içerir. Ply 7/9 için hamle varlığı, iki Elo seviyesindeki doğru hamle olasılığı, aday sırası, entropi ve ilk iki adayın olasılık farkı kullanılır.

| Validation alt grubu | Örnek sayısı | 139 öznitelik RMSE | 151 öznitelik RMSE |
| :--- | ---: | ---: | ---: |
| Ply 7 yok | 445.175 | 226,037 | 226,036 |
| Ply 7 var | 37.225 | 261,152 | 244,547 |
| Ply 9 var | 9.356 | 265,778 | 241,483 |
| 2300+ Elo | 26.081 | 371,697 | 364,082 |

Ply 9 grubu, Ply 7 grubunun alt kümesidir. 151 öznitelikli modelin yeni veri önbelleğinin hazırlanması yaklaşık 11 dakika, eğitimi 38 dakika sürmüştür. Süreler kullanılan donanım ve önbellek durumuna bağlıdır.

Raporlar: [Yapısal geliştirme](reports/structural_extension_experiment.json) · [Tam Maia-2 deneyi](reports/maia_late_full.json)

### 2. Stockfish + Maia-2 birleşik pilot deneyi

Stockfish 19 kullanılarak çözücünün Ply 1 ve Ply 3 konumlarında 27 ek öznitelik çıkarılır. Bunlar motor değerlendirmeleri, ilk üç aday, en iyi hamle ile alternatifler arasındaki fark, mat bilgisi ve sığ/derin arama tutarlılığı gibi sinyallerdir. Sınırlı node bütçesi ve MultiPV=3 kullanıldığı için motor çıktıları kesin oyun kuramsal değer veya insan zorluğu ölçümü değildir.

Aynı 300.000 eğitim ve 60.000 validation örneği üzerinde, 6.000 node bütçesiyle:

| Model | Val RMSE | Val MAE | Val R² | 2300+ RMSE |
| :--- | ---: | ---: | ---: | ---: |
| 139 — Yapısal | 245,159 | 190,856 | 0,7371 | 397,363 |
| 151 — Yapısal + Maia-2 Ply 7/9 | 243,706 | 190,015 | 0,7402 | 389,598 |
| 166 — Yapısal + Stockfish | 240,887 | 187,645 | 0,7462 | 374,800 |
| **178 — Yapısal + Stockfish + Maia-2 Ply 7/9** | **239,440** | **186,615** | **0,7492** | **367,182** |

178 öznitelikli modelin genel RMSE değeri 139 öznitelikli referansa göre %2,33 azalmıştır. Bu değer tam eğitimli modelin RMSE değeriyle doğrudan karşılaştırılmaz.

Raporlar: [Stockfish pilot](reports/stockfish_pilot.json) · [Genişletilmiş Stockfish](reports/stockfish_extended.json) · [Birleşik pilot](reports/maia_late_ply_pilot.json) · [Genişletilmiş birleşik pilot](reports/maia_late_extended.json)

### 3. Stockfish arama bütçesi

75.000 eğitim ve 15.000 validation bulmacasıyla yapılan eşleştirilmiş pilotlarda:

| Arama bütçesi | 166 öznitelik RMSE | 178 öznitelik RMSE | Stockfish çıkarım süresi |
| :--- | ---: | ---: | :--- |
| 3.000 node | 247,956 | 246,648 | 31 dk 33 sn |
| 6.000 node | 248,167 | 246,729 | 24 dk 42 sn |
| 12.000 node | **247,305** | **245,594** | 38 dk 46 sn |

12.000 node, RMSE bakımından öncelikli adaydır. Farklar küçük olduğundan istatistiksel üstünlük kanıtlanmış değildir; süreler de aynı çalışma koşullarında kontrollü bir hız testi niteliği taşımaz. 12.000 node ile tam veri çıkarımı ve nihai 178 öznitelikli eğitim henüz yapılmamıştır.

Raporlar: [3.000 node](reports/stockfish_3000.json) · [12.000 node](reports/stockfish_12000.json) · [3.000 birleşik](reports/maia_late_3000.json) · [12.000 birleşik](reports/maia_late_12000.json)

### 4. Zorluk ağırlıklı eğitim

RD ağırlıklarına ek olarak zor bulmacalara daha yüksek ağırlık verilen iki deney yapılmıştır. 2300+ grubunda RMSE 379,973'ten 360,069 ve 347,813'e gerilemiş, ancak genel validation RMSE 232,497'den sırasıyla 233,057 ve 233,988'e yükselmiştir. Bu değişiklik genel başarı ile zor bulmacalardaki başarı arasındaki ödünleşim nedeniyle varsayılan modele alınmamıştır.

[Rapor](reports/weighted_difficulty_experiment.json)

## 🛡️ Veri Bütünlüğü, Örtüşme ve Belirsizlik Denetimleri

- **Veri bütünlüğü:** RD sınırı, FEN geçerliliği ve SQLite öznitelik tablolarındaki kayıt eşleşmeleri denetlenmiştir. Orijinal train/val/test ayrımı tamamen FEN ayrık değildir.
- **Örtüşme:** Test kümesinde train veya validation ile normalize ham FEN eşleşmesi olan 3.773 kayıt (%0,782) bulunmuştur. Residual modelin 478.655 örtüşmeyen test örneğindeki RMSE değeri 232,405'tir (tam test: 231,881). Bu denetim yakın benzer pozisyonları veya Maia-2 ön eğitim verisindeki olası örtüşmeyi dışlamaz.
- **Çıkarım tutarlılığı:** 30 örnek üzerinde önbellek ve canlı çıkarım denetlenmiştir. Güncellenen canlı çıkarımda ortalama mutlak tahmin farkı 1,53 Elo, en yüksek fark 10 Elo'dur. Bütün özniteliklerin bit düzeyinde eşleştiği iddia edilmez.
- **Belirsizlik:** B-Spline varyantının %90 kapsamındaki seçici tahmin RMSE değeri 222,201'dir (tam test: 231,968). Hata risk skoru kalibre edilmiş bir güven aralığı değildir. Eski gösterilen aralığın ampirik kapsamı yaklaşık %48,93 olduğundan uygulamada güven aralığı olarak sunulmaz.
- **Değerlendirme sınırı:** Orijinal test kümesi daha önce analiz ve ablasyonlarda kullanılmıştır. Yeni öznitelikler için validation geliştirme sonuçları raporlanmış, bağımsız nihai değerlendirme henüz yapılmamıştır.

Raporlar: [Veri denetimi](reports/dataset_audit.json) · [Örtüşme](reports/v4_overlap_evaluation.json) · [Çıkarım](reports/inference_parity_audit.json) · [Belirsizlik](reports/calibration_uncertainty_audit.json) · [Performans](reports/final_performance_audit.json) · [Hata analizi](reports/error_analysis_v4.json)

## 🧪 Harici Davranışsal Tutarlılık Analizi

`testing_data_cropped.csv` içindeki 2.235 bulmaca, `PuzzleId` ve FEN'in ilk dört alanı üzerinden veritabanıyla karşılaştırılmıştır. İki ölçütün birleşimiyle 15 örtüşen kayıt çıkarılmış, 2.220 kayıt (%99,33) veritabanında eşleşme göstermemiştir. Elde edilen korelasyonlar daha önce kaydedilmiş v4 kalibrasyonlu tahminleri ile harici çözüm olasılıkları arasındadır.

| Ölçüt (1550 Elo) | Pearson r | Spearman ρ |
| :--- | ---: | ---: |
| Rapid — 2.220 eşleşmeyen kayıt | −0,6876 | −0,6688 |
| Blitz — 2.220 eşleşmeyen kayıt | −0,6532 | −0,6343 |

| Harici olasılık grubu | Bulmaca | Ortalama v4 tahmini | Ortalama Rapid 1550 olasılığı |
| :--- | ---: | ---: | ---: |
| Kolay — incelenen tüm seviyelerde >%50 | 341 | 1164,2 | %81,55 |
| Orta — %50 eşiğini kapsayan | 312 | 1424,7 | %56,45 |
| Zor — incelenen tüm seviyelerde <%50 | 1.567 | 1768,3 | %14,68 |

Bu olasılıklar gerçek insan çözüm kayıtları olarak kabul edilmez. Denetim, harici olasılıkların kaynağını bağımsız olarak doğrulamamış ve kaydedilmiş tahminleri yeniden hesaplamamıştır. Bu nedenle sonuçlar harici davranışsal tutarlılık göstergesi olarak değerlendirilir; bağımsız Elo doğrulaması, insan deneyine dayalı başarı veya kesin sızıntısızlık iddiası taşımaz.

[Rapor](reports/external_validation_audit.json)

## 🗂️ Proje Klasör Yapısı

Aşağıda önemli dosyalar gösterilmektedir. Büyük veri ve model klasörleri yerel çalışma ortamında bulunur; Git deposuna dahil değildir.

```text
satranc_zorluk_tahmini/
├── app/
│   └── streamlit_app.py
├── data/                              # Yerel SQLite ve kaynak veri
├── maia2_models/                      # Yerel Maia-2 ağırlıkları
├── stockfish/                         # Yerel motor dosyası
├── models_v4/                         # Mevcut uygulama modeli (yerel)
├── models_v4_structural_experiment/   # 139 öznitelikli deney (yerel)
├── models_v4_maia_late_full/          # 151 öznitelikli model ve önbellek (yerel)
├── models_v4_stockfish*/              # Motor önbellekleri ve pilot modeller (yerel)
├── reports/
│   ├── figures/
│   ├── tables/
│   └── *.json                         # Denetim ve deney raporları
├── src/
│   ├── 01_build_db.py
│   ├── 02_features.py
│   ├── 02b_maia2_features.py
│   ├── 02c_maia2_ply3_features.py
│   ├── 02d_maia2_v4_features.py
│   ├── 03_train_v4_gbdt.py
│   ├── 04_v4_residual_cal.py
│   ├── 05_eval_external_v4.py
│   ├── 05_thesis_evaluation.py
│   ├── 06_ablation_and_overlap.py    # Tarihsel ablasyon
│   ├── 06b_fast_perm.py
│   ├── 07_dataset_audit.py
│   ├── 08_v4_overlap_evaluation.py
│   ├── 09_external_validation_audit.py
│   ├── 10_inference_parity_audit.py
│   ├── 11_controlled_ablation.py    # Düzeltilmiş kontrollü ablasyon
│   ├── 12_calibration_uncertainty_audit.py
│   ├── 13_final_performance_audit.py
│   ├── 14_error_analysis.py
│   ├── 15_weighted_difficulty_experiment.py
│   ├── 16_structural_extension_experiment.py
│   ├── 17_stockfish_pilot.py
│   ├── 18_stockfish_full_experiment.py
│   ├── 19_maia_late_ply_pilot.py
│   ├── 20_maia_late_full.py
│   ├── endgame_features.py
│   └── inference.py
├── .gitignore
├── requirements.txt
└── README.md
```

## ⚙️ Kurulum ve Çalıştırma

Proje, Windows ve PowerShell ortamında geliştirilmiştir. Python sanal ortamı oluşturulabilir:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Bağımlılıklar `requirements.txt` üzerinden kurulmalıdır. Dosya yalnızca paket satırları içermelidir; PyTorch için CUDA uyumlu dağıtımın ve GPU sürücülerinin ayrıca doğrulanması gerekir. Stockfish deneylerinde motorun yerel `stockfish/stockfish.exe` yolunda bulunması beklenir.

Mevcut SQLite veri tabanı, öznitelik tabloları, Maia-2 ağırlıkları ve eğitilmiş `models_v4/` dosyaları hazır olduğunda uygulama proje kökünden başlatılabilir:

```powershell
streamlit run app/streamlit_app.py
```

Yeni veri hazırlama/eğitim için ilgili betikler ve raporlar incelenmelidir. **`01_build_db.py` mevcut `puzzles.db` dosyasını silip yeniden oluşturur; çalışan veri tabanı üzerinde yedek almadan çalıştırılmamalıdır.** Yeni 151 öznitelikli deney, 139 öznitelikli deneyin yerel çıktılarını gerektirir:

```powershell
python src/20_maia_late_full.py
python src/20_maia_late_full.py --train
```

Bu deney mevcut raporların üzerine yazmaz. Git deposu tek başına hazır modelleri veya tüm veri kümesini içermez; yeniden üretim için orijinal veri anlık görüntüsü, gerekli yerel dosyalar ve uyumlu bağımlılıklar gereklidir.

## 📋 Geliştirme Planı

- [x] Orijinal 107 öznitelikli v4 topluluk ve residual model
- [x] Veri, örtüşme, canlı çıkarım ve hata analizi denetimleri
- [x] Düzeltilmiş kontrollü öznitelik ablasyonu
- [x] 32 yapısal özniteliğin tam veri deneyi
- [x] 12 Maia-2 Ply 7/9 özniteliğinin tam veri deneyi
- [x] Stockfish pilotları ve 178 öznitelikli birleşik pilotlar
- [x] 3.000 / 6.000 / 12.000 node karşılaştırması
- [ ] Tam Stockfish çıkarım altyapısının hız ve önbellek optimizasyonu
- [ ] Seçilen node bütçesiyle tam veri Stockfish çıkarımı ve 178 öznitelikli model
- [ ] Nihai LightGBM, XGBoost, CatBoost, topluluk ve residual karşılaştırmaları
- [ ] Ayrı kalibrasyon verisi ve yeni bağımsız test değerlendirmesi
- [ ] Nihai modelin canlı çıkarım denetimi ve Streamlit entegrasyonu
- [ ] Deney betiklerinin arşivlenmesi ve raporlama

## Kaynaklar

- [Lichess Open Database — Puzzle Database](https://database.lichess.org/#puzzles)
- [Maia-2](https://github.com/CSSLab/maia2)
- [Stockfish](https://github.com/official-stockfish/Stockfish)
- [python-chess](https://python-chess.readthedocs.io/)
- [LightGBM](https://lightgbm.readthedocs.io/), [XGBoost](https://xgboost.readthedocs.io/), [CatBoost](https://catboost.ai/)
