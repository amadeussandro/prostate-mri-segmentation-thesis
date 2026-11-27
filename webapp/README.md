# Amadeus — peraga segmentasi zona prostat

Peraga hasil skripsi *Segmentasi Zona Anatomi pada Citra MRI Pasien Kanker
Prostat menggunakan 2D U-Net dan Rekonstruksi 3D*, Benedict Amadeus Sandro,
Program Studi Informatika, Universitas Multimedia Nusantara.

Berkas T2-weighted berformat NIfTI diunggah, disegmentasi menjadi *central
gland* dan *peripheral zone*, lalu ditampilkan sebagai irisan dua dimensi dan
rekonstruksi tiga dimensi, beserta volume tiap zona dan kerapatan PSA. Hasilnya
dapat dibandingkan dengan anotasi pembaca ahli yang disediakan pengguna.

Seluruh perhitungan berjalan di dalam peramban. Tidak ada data citra yang
dikirim ke server mana pun; berkas model diunduh sekali lalu disinggahkan.

**Terpasang di:** <https://webapp-zona-prostat.vercel.app/>

Berkas model tidak disertakan di repositori ini. Aturan repositori induk
menjaga bobot model tetap di luar Git, sehingga `public/models/*.onnx` harus
dibangkitkan lebih dulu sebelum aplikasinya dapat dijalankan secara lokal;
lihat *Membangkitkan ulang berkas model* di bawah. Versi yang sudah terpasang
pada tautan di atas tidak memerlukan langkah itu.

## Tampilan

Halaman dibuka oleh hero setinggi satu layar penuh yang memuat nama
penelitian, "Study Prostate Cancer Segmentation", dengan nama penulis di
bawahnya. Aplikasinya sendiri berada di bawah hero itu.

Antarmukanya memakai tiga berat huruf: Inter SemiBold untuk judul, Regular
untuk judul berukuran besar dan untuk kendali yang dapat ditekan, dan
ExtraLight untuk teks biasa. Kendali sengaja tidak memakai ExtraLight, sebab
pada berat itu labelnya terbaca ragu-ragu dan sasaran tekannya jadi kurang
jelas.

Bilah sisi menyusut menjadi rel selebar 76 piksel berisi lambang saja, lalu
membuka menjadi 262 piksel ketika disentuh tetikus, diberi fokus papan ketik,
atau dikunci lewat tombol pasak. Tombol pasak itu diperlukan bagi layar
sentuh, yang tidak mengenal hover. Panel kacanya berposisi absolut di dalam
rel, bukan menjadi item kisi: sebagai item kisi lebarnya dipaku lebar kolom,
sehingga `width: 262px` pun tetap terpakai 76 piksel. Dengan berposisi
absolut, panelnya menimpa isi saat membuka dan tata letak tidak bergeser.

Paletnya putih dan abu. Satu-satunya warna yang dipertahankan adalah warna
zona, yaitu jingga untuk *central gland* dan biru untuk *peripheral zone*,
sebab warna itu memikul makna: tanpa keduanya kedua zona tidak dapat
dibedakan pada citra irisan maupun pada tampilan tiga dimensi. Hijau, kuning,
dan merah hanya muncul pada peta kesepakatan dan lambang pemberitahuan, juga
karena memikul makna.

Permukaan panel memakai material kaca, yaitu lapisan putih tembus pandang
dengan pengaburan latar, tepi terang di sisi atas, dan bayangan lembut.
Supaya material itu terlihat sebagai kaca, latar halaman diberi gradasi abu
berlapis; di atas putih polos, pengaburan tidak menghasilkan apa pun yang
kasatmata.

Dua hal ditambahkan demi kejelasan:

- **Pemberitahuan sembul** mengabarkan hal yang terjadi di luar titik pandang
  pembaca, misalnya berkas selesai dibaca, model selesai diunduh, atau
  segmentasi rampung ketika pembaca sedang menggulir ke bagian lain. Pesan
  galat yang menghentikan pekerjaan tetap muncul sebagai panel di dalam
  halaman, bukan hanya sembul, supaya tidak hilang begitu saja.
- **Pemberitahuan tidak menutupi isi.** Tumpukan sembul semula berada di
  kanan atas, dan di sana ia menutupi justru angka yang baru saja
  dikabarkannya: terukur menutup satu judul panel sebesar 28 persen dan dua
  kartu ukuran sebesar 17 dan 2 persen. Tumpukannya dipindah ke kanan bawah.
  Badan sembul juga tidak menangkap sentuhan, sebab di layar sempit ia
  berdiri tepat di atas baris tombol dan menutupi tombol "Mulai lagi"
  sebesar 89 persen; hanya tombol tutupnya yang menangkap sentuhan, sehingga
  kendali di bawahnya tetap dapat ditekan.
- **Penjelasan istilah di tempatnya**, yaitu tombol kecil di sebelah istilah
  seperti Dice, TTA, atau HD95 yang membuka keterangan singkat tanpa
  memindahkan pembaca ke halaman lain. Kamusnya ada pada `js/bantuan.js`.

Ikon situs tersedia sebagai `favicon.svg`, `favicon-32.png`, `favicon.ico`,
dan `apple-touch-icon.png`, dibangkitkan dari rancangan yang sama.

## Identitas desain

Rujukannya ada pada `designidentity/`, berupa empat tangkapan rancangan
antarmuka kesehatan. Ciri yang diambil darinya: tipografi besar berbobot
ringan, permukaan berbahan kaca, tombol berbentuk pil, dan banyak ruang
kosong.

Hero sempat memakai potret penulis sebagai sosok utama, lengkap dengan
masker pudar dan selubung abu agar tepinya larut ke latar. Potret itu
kemudian dilepas atas permintaan, dan susunan berlapis yang dibangun
mengelilinginya ikut dibongkar: nama penulis kembali ke bawah judul, sebab
tidak ada lagi yang menimpanya, dan kartu data tunggal yang tadinya
mengambang di sisi kanan diganti deretan empat angka yang menopang judul.
Berkas `public/aset/penulis.webp` ikut dihapus karena tidak lagi dirujuk.

Lambang aplikasi dilepas dari hero maupun bilah sisi; yang tersisa hanya nama.

Satu hal yang perlu dijaga pada hero: `.hero` memakai `place-items: center`,
sehingga anaknya harus diberi `width: 100%`. Tanpa itu anaknya akan selebar
isinya dan melampaui layar sempit, membuat judulnya terpotong.

## Cahaya bulat di latar

Latar abu mendapat satu titik cahaya putih berbentuk lingkaran di tengah
bidang. Jari-jarinya dinyatakan dalam `vmin`, bukan piksel, supaya
bentuknya tetap lingkaran dan perbandingannya terhadap layar tetap sama
dari ponsel sampai layar lebar. Lapisannya tetap terhadap viewport,
sehingga titik cahayanya tidak bergeser saat halaman digulir.

Percobaan pertamanya gagal dan sebabnya hanya terlihat dari pengukuran,
bukan dari melihat layar. Pusatnya terbaca 252,9 sementara pojok kiri
atas 248,9: bidangnya punya dua titik terang, sehingga tidak ada yang
terbaca sebagai lingkaran. Cahaya pojok kiri atas dilepas dan tepi
bidang diperdalam. Pusat ke pojok kini berselisih 34,1 pada 1440 piksel
dan 30,1 pada 375 piksel. Cahaya elips milik hero juga dilepas, sebab
dua cahaya bertumpuk membuat tengah hero putih rata.

Pencerahan itu sempat menghapus tepi panel. Panel kaca berisi putih
tembus pandang dengan tepi putih pula, jadi di atas latar yang nyaris
putih tidak ada yang membedakannya: potongan melintang di tepi atas
panel hanya berselisih 0,2 luma. Panel kini memakai garis setipis
rambut berwarna gelap di sisi luar, di luar tepi putihnya, sehingga
tepinya tidak lagi bergantung pada terang latar. Potongan yang sama
sekarang berselisih 20,0 di tepi atas dan 28,9 di tepi bawah.

## Tanpa gerak

Seluruh transisi dan animasi dilepas: 14 deklarasi `transition`, dua
`@keyframes`, beserta blok `prefers-reduced-motion` yang tidak lagi ada
gunanya. Alasannya tampilan: pada material kaca, tepi dan kilaunya ikut
bergerak selama peralihan, sehingga lapisannya tidak pernah terlihat diam.

Ada akibat sampingan yang berguna. Selama pengerjaan, pengukuran keadaan
antarmuka dari skrip berkali-kali menyesatkan, sebab transisi yang belum
selesai membuat `getComputedStyle` mengembalikan nilai awal, bukan nilai
akhir. Tanpa transisi, lebar bilah sisi dan geseran isi dapat dibaca
seketika, dan pemeriksaan tata letak menjadi dapat dipercaya.

## Responsif

Yang semula diukur hanyalah luapan dan tabrakan, dan keduanya nol pada
semua lebar. Itu belum berarti layak dipakai di ponsel. Dua hal yang baru
terlihat setelah dicoba pada lebar 390 piksel:

- **Navigasi harus digulir mendatar.** Hanya butir yang sedang aktif yang
  berlabel, sehingga butir itu melebar dan tiga butir lainnya terdorong
  keluar layar. Sekarang kelima butir dibagi rata dalam kisi lima kolom,
  lambang di atas label kecil, sehingga seluruhnya terjangkau tanpa gulir.
- **Label navigasi terpotong.** Setelah dibagi rata, "Pembanding" dan
  "Hasil penelitian" lebih lebar daripada petaknya dan berakhir sebagai
  "Pembandin…" dan "Hasil pene…". Labelnya tidak disingkat, melainkan
  dibungkus ke baris kedua; karena butirnya petak kisi, kelimanya tetap
  setinggi butir tertinggi dan lambangnya tetap sebaris.

  Percobaan pertamanya tidak berpengaruh sama sekali, dan sebabnya layak
  dicatat: bilah sisi versi lebar mematok `white-space: nowrap` lewat
  `.sisi .nav-butir > span`, berkekhususan (0,2,1). Aturan ponselnya
  ditulis sebagai `.nav-butir > span`, (0,1,1). Kueri media tidak
  menambah kekhususan apa pun, sehingga aturan yang lebih sempit
  jangkauannya justru kalah. Pemilihnya disamakan agar menang pada
  urutan sumber.
- **Kepadatan tidak menyusut.** Padding panel, ukuran tombol, dan ukuran
  angka tetap seukuran tampilan lebar. Kueri `max-width: 600px` menyetel
  semuanya, dan merek pada bilah dilepas agar kelima butir navigasi punya
  ruang penuh.

Kanvas irisan sengaja dibiarkan persegi, sebab citranya memang persegi;
rasio lain hanya menyisakan ruang kosong di sisinya.

Diperiksa pada 360, 390, 768, dan 1280 piksel: nol luapan pada kelima
bagian, navigasi tidak perlu digulir, dan nol elemen yang masih bergerak.

## Panel hasil yang berimpit

Panel "Ukuran" menempel pada kisi panel di atasnya, begitu pula kisi
"Berdampingan" pada panel kesepakatan. Jaraknya nol piksel, sehingga dua
tepi kaca berimpit menjadi satu garis.

Sebabnya satu tingkat pembungkus. `#panel-hasil` dan `#banding-hasil`
adalah `div` biasa tanpa kelas, jadi `display: block`. Jarak antarpanel
di halaman ini berasal dari `gap` pada `.seksi`, dan `gap` tidak berlaku
pada blok; anak langsung `.seksi` mendapat jaraknya, sedangkan panel di
dalam pembungkus ini tidak. Keduanya kini memakai kelas `.tumpukan`
dengan susunan dan nilai celah yang sama dengan `.seksi`.

Kedua pembungkus itu hanya muncul setelah segmentasi atau pembandingan
selesai, dan itu sebabnya lolos dari pemeriksaan sebelumnya. Pemeriksaan
itu mencari kotak yang berpotongan, padahal jarak nol adalah
bersentuhan, bukan berpotongan. Pemeriksaannya ditambah: untuk setiap
induk, jarak tegak antara anak yang berurutan diukur, dan jarak di bawah
sepuluh piksel antara dua panel dilaporkan.

## Tata letak yang pernah bertabrakan

Dua cacat tata letak ditemukan lewat pengukuran, bukan lewat mata, dan
keduanya hanya muncul setelah hasil segmentasi tampil.

**Bilah sisi menimpa kartu.** Panelnya semula sengaja menimpa isi agar tata
letak tidak bergeser saat membuka. Terukur pada lebar 1500 piksel, panel itu
menutupi kartu ukuran pertama sebesar 33 persen dan dua panel sebesar 14 dan
12 persen. Sebelum ada hasil tidak ada yang tertutup, sebab panel unggahan
berada di tengah; begitu kartu hasil muncul di tepi kiri isi, kartu itulah
yang tertutup. Sekarang isinya digeser ke kanan sejauh pertambahan lebar
bilah, sehingga tidak ada yang pernah tertutup. Keadaan terbuka juga dipindah
dari `:hover` murni ke sebuah kelas yang dipasang JavaScript, supaya tetikus,
papan ketik, dan tombol pasak menempuh jalur yang sama.

**Halaman meluap di layar sempit.** Pada lebar 360 piksel, isi halaman selebar
555 piksel, yaitu meluap 195 piksel. Penyebabnya `grid-template-columns: 1fr`
pada kueri layar sempit: satuan `1fr` memiliki minimum otomatis sebesar
`min-content`, sehingga kolomnya tidak dapat menyusut di bawah lebar isi
terkecilnya, dan bilah sisi mendatar yang berisi merek beserta lima butir
navigasi memaksa 541 piksel. Perbaikannya `minmax(0, 1fr)` ditambah
`min-width: 0` pada bilahnya, supaya `overflow-x` pada bilah itu benar-benar
menggulir alih-alih melebarkan halaman.

Diperiksa pada lebar 360, 600, 1024, dan 1500 piksel: nol luapan, nol
tabrakan saudara, dan nol bagian tertutup saat bilah sisi terbuka.

## Bagian

| Bagian | Isi |
|---|---|
| Beranda | Ikhtisar penelitian dan angka utama |
| Pelajari | Anatomi zonal prostat, alasan pendekatan 2D, daftar istilah |
| Segmentasi | Unggah, inferensi, tampilan irisan dan tiga dimensi, volume |
| Pembanding | Unggah anotasi pakar, Dice dan IoU per zona, peta kesepakatan |
| Hasil penelitian | Angka pada data uji, kohort eksternal, antar pembaca |

Tampilan tiga dimensi memiliki tiga lapisan: *central gland* yang pekat,
*peripheral zone* yang tembus pandang, dan selubung kelenjar utuh yang dapat
dinyalakan. Selubung itu bukan keluaran model tersendiri, melainkan gabungan
kedua zona. Model ini hanya mengenal tiga kelas, yaitu latar, CG, dan PZ;
penandaan lesi kanker bukan bagian dari penelitian ini.

## Yang membuat angkanya dapat dipercaya

Model pada peraga ini adalah model final yang dilaporkan pada skripsi, yaitu
*softmax ensemble* tiga anggota E1 arm 2D (seed 42, 43, 44) dengan TTA
pembalikan kiri-kanan. Kesetaraannya diuji, bukan diasumsikan.

| Yang diuji | Hasil |
|---|---|
| ONNX ensemble vs PyTorch, derau acak | selisih peluang maks 2,9e-06, 0 piksel argmax berbeda |
| ONNX ensemble vs PyTorch, kasus uji 001 | 0 dari 4.493.372 piksel berbeda |
| Penggabungan di luar graf vs PyTorch | selisih maks 5,1e-06, **0 dari 4.493.372 piksel berbeda** |
| Prapemrosesan JavaScript vs Python | p_low/p_high sama persis; rerata dan simpangan cocok sampai digit ke-7 |

Baris ketiga adalah yang menentukan: peramban memanggil tiap anggota
terpisah, membalik masukannya untuk TTA, membalik kembali keluarannya, lalu
merata-ratakan keenam tampilan. Langkah itu diuji di Python dengan
onnxruntime dan menghasilkan label yang sama persis dengan
`SoftmaxEnsemble` PyTorch.

Varian fp16 **tidak dipakai**. Pada anggota tunggal fp16 praktis setara,
tetapi pada graf ensemble ia rusak secara numerik: 15,9 persen piksel
berbeda dengan Dice 0,14 dan 0,19 terhadap acuan.

### Lapisan pada tampilan tiga dimensi

| Lapisan | Asal | Warna |
|---|---|---|
| Kelenjar utuh | gabungan CG dan PZ, bukan keluaran tersendiri | abu, sangat tembus pandang |
| Central gland | keluaran model | jingga |
| Peripheral zone | keluaran model | biru |
| Lesi | **anotasi pembaca ahli yang diunggah pengguna** | merah |

Lapisan lesi perlu ditegaskan: **model pada penelitian ini tidak
menyegmentasi lesi kanker.** Keluarannya hanya tiga kelas, yaitu latar,
*central gland*, dan *peripheral zone*. Pada Prostate158, penandaan lesi
dikerjakan model tersendiri yang bukan bagian dari penelitian ini.

Karena itu lapisan lesi hanya muncul bila penggunanya mengunggah berkas
anotasi, misalnya `t2_tumor_reader1.nii.gz` yang menyertai data uji
Prostate158, dan pada antarmuka selalu disebut sebagai anotasi pembaca ahli.
Tidak ada keadaan di mana peraga ini menghasilkan penandaan lesi sendiri,
sebab menampilkan temuan klinis yang tidak dihasilkan model akan menyesatkan.

Tombol sudut pandang baku, yaitu Depan, Kiri, Belakang, Kanan, dan Serong,
disediakan supaya satu kasus dapat dibaca dari beberapa arah seperti pada
gambar rujukan.

## Kinerja, dan apa yang tidak dapat dipercepat

Terukur pada peraga ini, tiap anggota memerlukan sekitar 1,0 detik per irisan
pada WebGPU. Ensemble tiga anggota dengan TTA berarti enam lintasan, sehingga
satu pemeriksaan 23 irisan memakan sekitar 137 detik.

Empat jalur percepatan diuji dan seluruhnya ditolak.

| Yang dicoba | Hasil |
|---|---|
| WASM sebagai ganti WebGPU | 3.776 ms vs 1.032 ms per irisan, yaitu 3,7 kali lebih lambat |
| Menjalankan beberapa irisan sekaligus | tidak lebih cepat (0,96 kali) **dan mengubah keluaran**, sebab graf ONNX memaku batch 1 |
| Bobot fp16 pada graf ensemble | rusak secara numerik, 15,9 persen piksel berbeda |
| Memangkas bidang masukan | lebih cepat, tetapi menurunkan ketepatan; rinciannya di bawah |

### Mengapa memangkas bidang masukan tidak dipakai

Prapemrosesan melapis citra 232 x 232 menjadi 442 x 442, sehingga sekitar
tiga perempat komputasi jatuh pada daerah pelapis yang nilainya tetap.
Memperkecil bidang itu tampak seperti percepatan gratis. Jaringan diekspor
pada tujuh ukuran bidang, lalu labelnya dibandingkan pada jendela tengah
seluas citra asli, untuk seluruh 23 irisan kasus uji 001.

| Bidang | Marjin | Percepatan | Piksel berbeda | Dice makro | Selisih Dice |
|---|---|---|---|---|---|
| 442 | 105 | 1,00x | acuan | 0,7402 | acuan |
| 392 | 80 | 1,43x | 1,08% | 0,7319 | -0,0083 |
| 344 | 56 | 1,44x | 0,38% | 0,7384 | -0,0018 |
| 296 | 32 | 2,16x | 1,09% | 0,7313 | -0,0089 |
| 264 | 16 | 2,63x | 1,08% | 0,7300 | -0,0102 |
| 248 | 8 | 2,57x | 0,45% | 0,7376 | -0,0026 |
| 232 | 0 | 3,02x | 1,20% | 0,7201 | -0,0201 |

Dua hal yang menentukan. Pertama, selisihnya tidak mengecil seiring
bertambahnya marjin, sehingga ini bukan persoalan medan reseptif yang dapat
diatasi dengan memberi ruang lebih. Penyebabnya paritas: 442 menyusut menjadi
221, 110, 55, lalu 27, sedangkan 392 menjadi 196, 98, 49, lalu 24, sehingga
`_pad_to_match` menyisipkan pelapis pada tempat yang berbeda di jalur
pemulihan, dan pergeserannya merambat.

Kedua, ketepatannya selalu turun, tidak pernah naik, pada ketujuh ukuran.
Percepatan tiga kali menebus 0,0201 Dice makro. Sebagai perbandingan,
keunggulan konfigurasi E1 atas konfigurasi dasar yang menjadi inti penelitian
ini adalah 0,0313 Dice makro. Memangkas bidang akan memakan dua pertiga
kontribusi itu, sehingga ditolak.

Pengukuran ini memakai satu kasus, satu anggota, tanpa TTA. Satu kasus tidak
cukup untuk menetapkan besar pengaruhnya pada populasi, tetapi arahnya
konsisten pada ketujuh ukuran dan besarnya pada percepatan yang berarti sudah
melampaui ukuran efek penelitian ini, sehingga pengujian 19 kasus tidak
dilanjutkan.

## Alur

1. **Baca NIfTI** — `js/nifti.js`. Gzip dibuka memakai `DecompressionStream`
   bawaan peramban. Affine diambil dari sform, lalu qform, lalu pixdim,
   mengikuti urutan nibabel.
2. **Prapemrosesan** — `js/praproses.js`, menyalin `src/transforms.py`:
   - penyusunan ulang orientasi ke RAS, murni permutasi dan pembalikan sumbu;
   - klip persentil 0,5 dan 99,5 lalu z-score per volume;
   - potong atau lapis terpusat di bidang irisan ke 442 x 442;
   - sumbu Z tidak di-resample.
3. **Inferensi** — `js/pekerja.js`, di dalam Web Worker. ONNX Runtime Web
   dengan WebGPU bila tersedia, mundur ke WASM bila tidak.
4. **Pengembalian ruang** — label dikembalikan ke ukuran dan orientasi berkas
   asal, sehingga volume dihitung pada ruang voxel asli, sama dengan ruang
   tempat metrik dilaporkan pada skripsi.
5. **Tampilan** — irisan dua dimensi pada `js/tampil2d.js`, permukaan tiga
   dimensi pada `js/tampil3d.js` memakai surface nets (`js/jaringpermukaan.js`)
   dan three.js.

## Menjalankan secara lokal

Bangkitkan dulu berkas modelnya, sebab ketiganya tidak ada di Git:

```
python ../scripts/export_anggota_webapp.py
python -m http.server 4173 --directory public
```

Lalu buka `http://localhost:4173`.

## Memasang ke Vercel

Berkas `vercel.json` sudah menunjuk `public` sebagai direktori keluaran dan
memasang penyinggahan panjang untuk berkas model. Berkas `.vercelignore`
mengeluarkan `public/demo/` dari unggahan, sebab berisi data pasien dari
arsip penelitian.

Yang terkirim berjumlah 21 berkas, sekitar 89,3 MB, dan 89,1 MB di antaranya
adalah ketiga berkas model.

```
npx vercel login
npx vercel deploy --prod
```

Tanpa masuk akun, Vercel masih dapat membuat pemasangan sementara yang bisa
diklaim ke akun sendiri kemudian:

```
npx vercel deploy --temporary
```

Bila batas unggahan menjadi kendala, cukup sertakan `anggota_seed42.onnx` dan
hapus dua anggota lainnya dari `public/models/katalog.json`, sehingga hanya
mode Cepat yang tersedia dan unggahannya turun ke sekitar 31 MB.

## Membangkitkan ulang berkas model

Dari akar repositori ini, yaitu satu tingkat di atas `webapp/`:

```
python scripts/export_anggota_webapp.py
python scripts/verifikasi_gabung_js.py
```

Skrip pertama memuat ketiga checkpoint lewat `src/ensemble.load_member`,
memeriksa SHA-256-nya terhadap `results/e1_seed_selection/selection.json`,
lalu menulis `anggota_seed*.onnx` beserta `katalog.json`. Skrip kedua
memeriksa kesetaraan penggabungan di luar graf.

## Batasan

Peraga ini **bukan alat bantu diagnosis**. Modelnya dilatih pada 119
pemeriksaan Prostate158 dengan protokol tunggal. Pada kohort eksternal
PROSTATEx, Dice makro turun dari 0,7863 menjadi 0,7364, sebagian besar
karena resolusi dalam bidang yang berbeda tidak dikompensasi oleh
prapemrosesan. Setiap keluaran harus diperiksa oleh pembaca yang berwenang.

Berkas contoh pada `public/demo/` hanya dipakai untuk pengujian lokal dan
tidak disertakan pada pemasangan, karena berisi data pasien dari arsip
penelitian.
