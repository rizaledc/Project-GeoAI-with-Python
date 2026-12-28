# Project GeoAI with Python

Sistem peringatan dini kekeringan pertanian untuk Blora, Tuban, dan Bojonegoro. Proyek ini adalah bahan BAB 16 buku **GeoAI dengan Python: Konsep, Metode, dan Penerapan AI Geospasial untuk Pertanian Presisi** karya Sudianto dan Rizal Wahyu Pratama.

*An agricultural drought early-warning system, chapter 16 of the Indonesian book "GeoAI dengan Python" by Sudianto and Rizal Wahyu Pratama.*

Setiap bulan, sistem mengunduh citra MODIS dan curah hujan CHIRPS, memprediksi peluang kekeringan tingkat tinggi satu bulan ke depan di 121 wilayah berukuran 5 km, lalu menampilkannya sebagai status Normal, Waspada, Siaga, atau Awas.

## Isi

| Berkas | Fungsi |
|---|---|
| `drought.py` | Indikator, tingkat kekeringan, fitur, dan prediksi |
| `update.py` | Pembaruan bulanan |
| `train.py` | Melatih model dan menulis kartunya |
| `monitor.py` | Memeriksa pergeseran data dan ketepatan peringatan |
| `app.py` | Dashboard Streamlit |
| `data/` | Tabel bulanan per wilayah dan hasil peringatan |
| `model/` | Model dan `card.json` |
| `.github/workflows/update.yml` | Jadwal pembaruan setiap tanggal 5 |
| `notebooks/` | Kode sumber BAB 2 sampai BAB 16 |

## Menjalankan di komputer sendiri

```bash
git clone https://github.com/rizaledc/Project-GeoAI-with-Python.git
cd Project-GeoAI-with-Python
pip install -r requirements.txt
streamlit run app.py
```

Pembaruan data memerlukan pustaka tambahan:

```bash
pip install -r requirements-update.txt
python update.py            # bulan yang baru berakhir
python monitor.py           # pemeriksaan data dan peringatan
python train.py 2026        # melatih ulang dengan data sampai 2026
```

## Kode sumber buku

Folder `notebooks/` memuat kode sumber BAB 2 sampai BAB 16 dalam format notebook, satu berkas untuk setiap bab, dari `kode_bab02.ipynb` sampai `kode_bab16.ipynb`. Unduh berkasnya, lalu buka di Google Colab, Kaggle, atau JupyterLab. Data satelit diunduh otomatis saat notebook dijalankan.

Kode BAB 3 di dalam buku juga memakai `bab3_sample_data.py`. Letakkan berkas itu satu folder dengan notebook yang dijalankan.

## Memasang secara daring

1. **Dashboard.** Masuk ke https://share.streamlit.io dengan akun GitHub, pilih **Create app**, lalu pilih repositori ini, cabang `main`, dan berkas `app.py`.
2. **Jadwal bulanan.** Buka tab **Actions** di repositori ini, aktifkan workflow, lalu jalankan **monthly update** sekali dengan tombol **Run workflow** untuk memastikan semuanya berjalan.

GitHub menghentikan jadwal di repositori publik yang tidak aktif selama 60 hari. Pembaruan bulanan yang berhasil menjaga repositori tetap aktif.

## Ketelitian

| Data uji | Dilatih sampai | F1 peringatan | Kejadian ditemukan | Peringatan tepat |
|---|---|---|---|---|
| Januari 2021 sampai Juli 2025 | 2018 | 0,90 | 89% | 76% |
| Maret sampai November 2026 | 2025 | 0,88 | 92% | 71% |

F1 peringatan adalah rata-rata F1 untuk dua kelas, yaitu tingkat tinggi dan bukan tingkat tinggi.

## Batas pemakaian

- Status adalah hasil prediksi model, bukan pengamatan lapangan dan bukan peringatan resmi. Peringatan resmi dikeluarkan oleh BMKG dan pemerintah daerah.
- Model dilatih untuk wilayah ini. Wilayah lain memerlukan data dan pelatihan baru.
- Satuannya 5 km, sehingga tidak menggambarkan satu petak sawah.
- MODIS di satelit Terra berhenti pada 1 Desember 2026. Sistem kini memakai Aqua, yang juga akan berakhir, sehingga sumber data berikutnya perlu disiapkan.

## Sumber data dan lisensi

MODIS MOD13Q1, MYD13Q1, dan MOD11A2 (NASA), CHIRPS versi 3 (Climate Hazards Center, UC Santa Barbara), dan ESA WorldCover 2021 (CC BY 4.0).

Kode berlisensi MIT. Silakan digunakan dan dikembangkan dengan mempertahankan keterangan hak cipta dan **menyebut Sudianto dan Rizal Wahyu Pratama**.
