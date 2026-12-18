# 🏭 PatchCore ile Endüstriyel Anomali Tespiti (MVTec AD)

<p align="center">
  <img src="docs/figures/hero.png" width="900" alt="Hatalı ürün, gerçek hata maskesi, anomali ısı haritası ve tahmin"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/y%C3%B6ntem-PatchCore%20(CVPR%202022)-6f42c1"/>
  <img src="https://img.shields.io/badge/denetimsiz-sadece%20sa%C4%9Flam%20%C3%BCr%C3%BCn-2a9d8f"/>
  <img src="https://img.shields.io/badge/Colab-hazır-F9AB00?logo=googlecolab&logoColor=white"/>
  <img src="https://img.shields.io/badge/ort.%20g%C3%B6r%C3%BCnt%C3%BC%20AUROC-0.988-2ea44f"/>
</p>

Üretim hattındaki görsel kalite kontrolü için **yalnızca hatasız ürün görüntüleriyle** çalışan, hem ürünün hatalı
olup olmadığına karar veren hem de hatanın **yerini piksel düzeyinde** gösteren uçtan uca bir sistem.
PatchCore'un sıfırdan, okunabilir ve test edilmiş bir yeniden uygulamasıdır.

## 📌 Problem

Endüstriyel kalite kontrolde klasik denetimli sınıflandırma iki nedenle zorlanır:

1. **Hatalı örnek çok azdır.** Hatlar ezici çoğunlukla sağlam ürün üretir; her hata tipinden yüzlerce etiketli örnek toplamak pahalıdır.
2. **Hatalar önceden bilinmez.** Yarın çıkacak çizik, kırık veya kirlilik bugünkü eğitim setinde olmayabilir.

Bu yüzden problem **denetimsiz anomali tespiti** olarak kurulur: model sadece "normal"in neye benzediğini öğrenir ve ondan
sapan her şeyi işaretler. Çıktılar:

- **Görüntü skoru** → ürün hatalı mı? (otomatik ayıklama)
- **Anomali haritası** → hata nerede? (operatöre açıklanabilirlik, kök neden analizi)

## 🗂️ Veri seti

[**MVTec AD**](https://www.mvtec.com/company/research/datasets/mvtec-ad) (Bergmann vd., CVPR 2019), endüstriyel
anomali tespitinin standart karşılaştırma veri setidir. Eğitim kümesinde yalnızca sağlam ürün vardır. Test
kümesinde sağlam ve hatalı ürünler birlikte bulunur, hatalılar için piksel düzeyinde maske vardır.

Bu çalışmada nesne ve doku türlerini ve farklı zorlukları temsil eden 4 kategori kullanıldı:

| Kategori | Tür | Eğitim (sağlam) | Test (sağlam / hatalı) | Hata tipleri | Not |
|---|---|---:|---:|---|---|
| `bottle` | Nesne | 209 | 20 / 63 | broken_large, broken_small, contamination | Sabit konum, kolay |
| `metal_nut` | Nesne | 220 | 22 / 93 | bent, color, flip, scratch | `flip`: bütün nesne ters, global hata |
| `screw` | Nesne | 320 | 41 / 119 | manipulated_front, scratch_head, scratch_neck, thread_side, thread_top | Rastgele dönüş, çok küçük hatalar, en zoru |
| `grid` | Doku | 264 | 21 / 57 | bent, broken, glue, metal_contamination, thread | Tekrarlayan desen, ince hatalar |
| **Toplam** | | **1013** | **104 / 332** | | |

## 🧠 Yöntem: PatchCore

```mermaid
flowchart LR
    subgraph Kurulum["Kurulum (sadece sağlam görüntüler, geri yayılım yok)"]
        A[Sağlam görüntüler] --> B[Dondurulmuş WideResNet-50<br/>layer2 + layer3]
        B --> C[Yerel komşuluk havuzlama<br/>→ yama özellikleri]
        C --> D[Greedy coreset<br/>%10 alt örnekleme]
        D --> E[(Hafıza bankası)]
    end
    subgraph Test
        F[Yeni görüntü] --> G[Aynı özellik çıkarımı]
        G --> H[Her yama için<br/>en yakın komşu mesafesi]
        E --> H
        H --> I[Anomali haritası<br/>yukarı örnekleme + Gauss]
        H --> J[Görüntü skoru<br/>en anormal yama, yeniden ağırlıklı]
    end
```

**Neden PatchCore?**

| Gereksinim | PatchCore'un karşılığı |
|---|---|
| Az ve sadece sağlam veri | Eğitim yok; ImageNet öznitelikleri + sağlam yamaların hafızası yeterli |
| Hatanın yerini bulma | Skor yama düzeyinde hesaplandığı için doğal olarak bir ısı haritası üretir |
| Yeni hata tipleri | "Normalden uzaklık" ölçtüğü için hata tipini önceden bilmesi gerekmez |
| Hızlı devreye alma | Yeni ürün için kurulum, GPU'da dakikalar alır |

**Tasarım kararları ve gerekçeleri:**

- **Orta katmanlar (layer2 + layer3):** Erken katmanlar fazla genel (kenar, renk), son katmanlar ise ImageNet
  sınıflarına fazla özelleşmiştir. Orta katmanlar hem yerel dokuyu hem anlamı taşır.
- **Yerel komşuluk havuzlama (3×3):** Her yama komşularını da "görür". Böylece küçük kaymalara dayanıklı olur ve
  algı alanı genişler.
- **Greedy coreset (%10):** On binlerce yamanın tamamını saklamak bellek ve arama süresini patlatır. Açgözlü
  k-merkez seçimi, dağılımı en iyi kapsayan alt kümeyi seçer; mesafeler 128 boyuta rastgele izdüşümle
  (Johnson–Lindenstrauss) hızlıca hesaplanır.
- **Yeniden ağırlıklı görüntü skoru:** En anormal yamanın mesafesi, hafızadaki komşusunun "yalnızlığına" göre
  ölçeklenir. Böylece hafızada nadir görülen ama normal olan yapılar yanlış alarm üretmez.

## 📊 Sonuçlar

**Metrikler:**

- **Görüntü AUROC:** hatalı ve sağlam ürünü ayırma başarısı, eşikten bağımsız.
- **Görüntü F1:** F1'i en yüksek yapan eşikteki değer.
- **Piksel AUROC:** hata bölgesini bulma başarısı.
- **PRO:** Per-Region Overlap; her hata bölgesine eşit ağırlık verir, FPR ≤ %30 aralığında hesaplanır. Küçük
  hataları kaçıran modeli cezalandırır, bu yüzden piksel AUROC'tan daha katıdır.

### PatchCore · WideResNet-50 · %10 coreset (makale ayarı)

| Kategori | Görüntü AUROC | Görüntü F1 | Piksel AUROC | Piksel F1 | PRO | Hafıza bankası | Kurulum | Çıkarım |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bottle` | 1.000 | 1.000 | 0.986 | 0.780 | 0.942 | 16.386 yama · 64.0 MB | 44 dk | 1.38 sn |
| `metal_nut` | 0.999 | 0.995 | 0.986 | 0.865 | 0.933 | 17.248 yama · 67.4 MB | 49 dk | 1.36 sn |
| `screw` | 0.984 | 0.963 | 0.993 | 0.421 | 0.954 | 25.088 yama · 98.0 MB | 108 dk | 1.83 sn |
| `grid` | 0.971 | 0.966 | 0.985 | 0.424 | 0.925 | 20.698 yama · 80.9 MB | 66 dk | 1.65 sn |
| **Ortalama** | **0.988** | **0.981** | **0.988** | **0.623** | **0.939** | 77.6 MB | 67 dk | 1.56 sn |

### Ablasyon: hafif varyant · ResNet-18 · %1 coreset

| Metrik (4 kategori ortalaması) | WRN-50 · %10 | ResNet-18 · %1 | Fark |
|---|---:|---:|---:|
| Görüntü AUROC | 0.988 | 0.975 | -0.014 |
| Görüntü F1 | 0.981 | 0.964 | -0.017 |
| Piksel AUROC | 0.988 | 0.978 | -0.010 |
| Piksel F1 | 0.623 | 0.601 | -0.022 |
| PRO | 0.939 | 0.910 | -0.028 |
| Hafıza bankası (ort.) | 77.6 MB | 2.9 MB | **27× küçük** |
| Çıkarım süresi (CPU) | 1.56 sn | 0.31 sn | **5.0× hızlı** |
| Kurulum süresi (CPU) | 67 dk | 7 dk | **9.0× hızlı** |

Kategori bazında ablasyon sonuçları:

| Kategori | Görüntü AUROC | Görüntü F1 | Piksel AUROC | Piksel F1 | PRO | Hafıza bankası | Kurulum | Çıkarım |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bottle` | 0.999 | 0.992 | 0.980 | 0.730 | 0.926 | 1.639 yama · 2.4 MB | 5 dk | 0.32 sn |
| `metal_nut` | 0.998 | 0.995 | 0.971 | 0.821 | 0.911 | 1.725 yama · 2.5 MB | 6 dk | 0.29 sn |
| `screw` | 0.939 | 0.920 | 0.987 | 0.444 | 0.904 | 2.509 yama · 3.7 MB | 11 dk | 0.32 sn |
| `grid` | 0.962 | 0.947 | 0.974 | 0.408 | 0.900 | 2.070 yama · 3.0 MB | 8 dk | 0.31 sn |
| **Ortalama** | **0.975** | **0.964** | **0.978** | **0.601** | **0.910** | 2.9 MB | 7 dk | 0.31 sn |

<sub>Tüm sonuçlar GPU'suz bir dizüstü bilgisayarda (8 mantıksal çekirdekli CPU, PyTorch 4 iş parçacığı) üretildi. Aynı makinede eşzamanlı olarak başka bir model eğitimi de çalıştığı için kurulum ve çıkarım süreleri kötümser tahminlerdir; GPU'da (Colab T4/A100) bu süreler saniyeler mertebesine iner. Görüntüler 256 px'e küçültülüp 224 px merkezden kırpıldı, rastgele tohum 0. Makale 15 kategoride ortalama ≈ %99 görüntü AUROC bildirir; bu depo yalnızca 4 kategoride ölçülmüştür.</sub>

### 🔍 Analiz

- **Tespit neredeyse kusursuz, konumlandırma daha zor.** Görüntü AUROC ortalaması **0.988**:
  `bottle` için 1.000, `metal_nut` için 0.999. Yani bu kategorilerde
  hatalı ve sağlam ürünü ayıran bir eşik neredeyse hatasız çalışıyor. Piksel F1 ise `screw` (0.42) ve
  `grid` (0.42) için düşük. Bu iki kategoride hatalar çok küçük: medyan hata alanı `screw`da görüntünün %0,29'u, `grid`de %0,60'ı (`bottle`da %5,7). Yama
  çözünürlüğü (28×28 ızgarada 8 px) ve Gauss yumuşatma, tahmin edilen bölgeyi gerçek hatadan birkaç piksel taşırıyor. F1 bu
  taşmayı sert cezalandırıyor. Hata bölgesi başına bakan **PRO** ise bu kategorilerde de **0.92+**:
  model hatanın yerini buluyor ama sınırını tam çizemiyor.
- **`screw` en zor kategori.** Vidalar rastgele açılarla duruyor. Bu yüzden "normal" yamaların çeşitliliği yüksek ve küçük bir diş
  hatası, başka açıdaki sağlam bir dişe benzeyebiliyor. Hafif modelde görüntü AUROC en çok burada düşüyor:
  0.984 → 0.939.
- **Global hatalar da yakalanıyor.** `metal_nut/flip` örneğinde somun bütünüyle ters çevrilmiş; yerel bir "hasar" yok. Model yine de
  tüm nesneyi anormal işaretliyor (kapak görseli, ikinci sütun), çünkü ters yüzdeki doku hafızadaki hiçbir yamaya benzemiyor.
- **Hız ve bellek dengesi.** ResNet-18 ve %1 coreset, ortalama 1.4 puan
  görüntü AUROC kaybıyla hafızayı **27 kat** küçültüyor, çıkarımı **5.0 kat** hızlandırıyor.
  `bottle` ve `metal_nut` gibi kolay kategorilerde kayıp yok denecek kadar az. Bu da hat üstü (edge) cihazlar için hafif
  varyantı makul kılıyor; `screw` gibi ince hatalı ürünlerde ise büyük model tercih edilmeli.
- **Eşik seçimi.** Tablodaki F1 değerleri test kümesinde en iyi eşikle hesaplandı ve iyimser bir üst sınırdır. Üretimde eşik,
  ayrı bir doğrulama kümesinden ya da hedef yanlış alarm oranından seçilmelidir.

### Görsel sonuçlar

Her satırda bir hata tipinin en yüksek skorlu örneği, son satırda ise bir sağlam ürün var. Isı haritasında kırmızı
bölgeler anormal yerleri gösterir. Son sütunda kırmızı model tahmini, yeşil kontur ise gerçek hatadır.

<details>
<summary><b>bottle</b> · görüntü AUROC 1.000 · PRO 0.942</summary>

<img src="results/patchcore_wrn50/bottle/examples.png" width="700"/>

</details>

<details>
<summary><b>metal_nut</b> · görüntü AUROC 0.999 · PRO 0.933</summary>

<img src="results/patchcore_wrn50/metal_nut/examples.png" width="700"/>

</details>

<details open>
<summary><b>screw</b> · görüntü AUROC 0.984 · PRO 0.954</summary>

<img src="results/patchcore_wrn50/screw/examples.png" width="700"/>

</details>

<details>
<summary><b>grid</b> · görüntü AUROC 0.971 · PRO 0.925</summary>

<img src="results/patchcore_wrn50/grid/examples.png" width="700"/>

</details>

### Skor dağılımları

<table>
<tr>
<td><img src="results/patchcore_wrn50/bottle/score_hist.png" width="420"/></td>
<td><img src="results/patchcore_wrn50/metal_nut/score_hist.png" width="420"/></td>
</tr><tr>
<td><img src="results/patchcore_wrn50/screw/score_hist.png" width="420"/></td>
<td><img src="results/patchcore_wrn50/grid/score_hist.png" width="420"/></td>
</tr>
</table>

Yeşil sağlam, turuncu hatalı ürünlerin skorudur. Kesikli çizgi F1-optimal eşiktir. `bottle` ve `metal_nut`ta iki dağılım neredeyse tamamen ayrık. `screw` ve `grid`de az sayıda hatalı ürün sağlamların arasına karışıyor.

## 🚀 Kurulum ve çalıştırma

### Google Colab (önerilen, GPU)

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/esmapasaoglu/industrial-anomaly-detection/blob/main/notebooks/colab_patchcore.ipynb)

Defter, 15 kategorinin tamamını indirip iki yapılandırmayla çalıştırır ve özet tabloyu üretir.

### Yerel

```bash
git clone https://github.com/esmapasaoglu/industrial-anomaly-detection.git
cd industrial-anomaly-detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Veri (kategori başına 100–700 MB; lisans: CC BY-NC-SA 4.0)
python scripts/download_data.py --categories bottle metal_nut screw grid --out data/mvtec

# 2) Hafıza bankasını kur + test et + metrik/görsel üret
python scripts/run_benchmark.py --config configs/patchcore_wrn50.yaml
python scripts/run_benchmark.py --config configs/patchcore_r18_fast.yaml          # hafif varyant
python scripts/run_benchmark.py --config configs/patchcore_wrn50.yaml --set data.categories=[screw]

# 3) Yeni görüntüleri puanla (eşik metrics.json'dan okunur)
python scripts/predict.py --bank memory_banks/patchcore_wrn50/bottle.pt \
    --metrics results/patchcore_wrn50/bottle/metrics.json --input yeni_urunler/ --out tahminler/
```

Çıktılar:

- `results/<deney>/summary.csv`: kategori bazında ve ortalama metrikler
- `results/<deney>/<kategori>/metrics.json`, `examples.png`, `score_hist.png`
- `memory_banks/<deney>/<kategori>.pt`: çıkarım için kaydedilen hafıza bankası

### Testler

```bash
pytest -q
```

Testler şunları doğrular:

- AUROC, F1 ve PRO metrikleri bilinen örneklerde doğru sonuç verir. Örneğin küçük bölgeyi kaçıran haritanın
  PRO'su yarıya düşer.
- Coreset seçimi deterministiktir ve tüm kümeleri kapsar.
- Uçtan uca testte, düz gri görüntülerle kurulan hafızaya karşı yapay hata eklenmiş görüntü daha yüksek skor alır
  ve ısı haritasının tepesi hatanın üzerine düşer.

## 📁 Proje yapısı

```
industrial-anomaly-detection/
├── configs/
│   ├── patchcore_wrn50.yaml      # makale ayarı
│   └── patchcore_r18_fast.yaml   # hafif varyant (ablasyon)
├── src/patchcore_ad/
│   ├── config.py                 # Tip güvenli yapılandırma
│   ├── data.py                   # MVTec AD veri kümesi
│   ├── model.py                  # Özellik çıkarıcı, yama birleştirme, PatchCore
│   ├── sampling.py               # Greedy k-merkez coreset
│   ├── metrics.py                # Görüntü/piksel AUROC, F1, PRO
│   ├── pipeline.py               # Kategori başına uçtan uca değerlendirme
│   └── visualize.py              # Isı haritaları, skor histogramları
├── scripts/                      # download_data, run_benchmark, predict, make_hero
├── tests/                        # pytest birim testleri
├── notebooks/colab_patchcore.ipynb
├── results/                      # Metrikler (JSON/CSV) ve görseller
└── docs/figures/
```

## 🔭 Geliştirme fikirleri

- **faiss** ile milyonlarca yamada milisaniye düzeyinde en yakın komşu araması
- Görüntü skoru eşiğinin hedef yanlış alarm oranına göre (ör. %1 FPR) belirlenmesi
- Az sayıda hatalı örnekle yarı denetimli ince ayar
- MVTec AD 2 ve VisA veri setlerinde genelleme
- ONNX dışa aktarımı ve hat üstü (edge) çıkarım

## 📚 Kaynaklar

- Roth, K. vd. *Towards Total Recall in Industrial Anomaly Detection (PatchCore).* CVPR 2022.
- Bergmann, P. vd. *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019.
- Bergmann, P. vd. *The MVTec Anomaly Detection Dataset.* IJCV 2021 (PRO metriği).
- Zagoruyko, S. & Komodakis, N. *Wide Residual Networks.* BMVC 2016.

MVTec AD, **CC BY-NC-SA 4.0** lisanslıdır ve yalnızca ticari olmayan kullanıma açıktır. Depoda veri bulunmaz; yalnızca
türetilmiş sonuç görselleri vardır.
