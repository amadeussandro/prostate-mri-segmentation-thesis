/**
 * Pengatur alur aplikasi.
 *
 * Berkas NIfTI dibaca, diprapemrosesan sama persis dengan jalur penelitian,
 * dikirim irisan demi irisan ke pekerja inferensi, lalu hasilnya dikembalikan
 * ke ruang voxel asal untuk ditampilkan, diukur, dibandingkan, dan diunduh.
 * Tidak ada bagian dari berkas yang meninggalkan peramban.
 */

import { bacaNifti, tulisNifti } from './nifti.js';
import {
  praproses, balikkanKeAsal, balikkanPotongLapis,
  terapkanOrientasi, potongLapisKeIrisan,
} from './praproses.js';
import * as tampil2d from './tampil2d.js';
import * as tampil3d from './tampil3d.js';
import { hitungVolume, kerapatanPSA, angka } from './ukur.js';
import {
  ukurSemua, dicePerIrisan, gambarKesepakatan, gambarGrafik,
} from './banding.js';
import { kabar, tutupKunci } from './sembul.js';
import { pasangBantuan } from './bantuan.js';

const $ = (id) => document.getElementById(id);

const JUDUL = {
  beranda: ['Beranda', 'Ikhtisar penelitian dan cara memakai peraga ini'],
  pelajari: ['Pelajari', 'Anatomi zonal prostat dan istilah yang dipakai'],
  segmentasi: ['Segmentasi', 'Unggah MRI T2-weighted lalu petakan zonanya'],
  pembanding: ['Pembanding', 'Bandingkan hasil model dengan anotasi pakar'],
  penelitian: ['Hasil penelitian', 'Angka yang dilaporkan pada skripsi'],
};

const keadaan = {
  nii: null,
  pra: null,
  labelIrisan: null,
  labelRAS: null,
  labelAsal: null,
  ukuran: null,
  katalog: null,
  pekerja: null,
  namaBerkas: '',
  webgpu: false,
  acuanIrisan: null,
  acuanAsal: null,
  banding: null,
  gambarBanding: null,
  lesiRAS: null,
};

/* ------------------------------------------------------------------ */
/* Navigasi antar seksi                                                */
/* ------------------------------------------------------------------ */

function pergiKe(nama) {
  document.querySelectorAll('.seksi').forEach((s) => {
    s.classList.toggle('aktif', s.id === 'seksi-' + nama);
  });
  document.querySelectorAll('.nav-butir').forEach((b) => {
    b.classList.toggle('aktif', b.dataset.seksi === nama);
  });
  const [judul, sub] = JUDUL[nama] || ['', ''];
  $('judul-seksi').textContent = judul;
  $('sub-seksi').textContent = sub;
  keAplikasi();
  if (nama === 'pembanding') segarkanPembanding();
}

/** Gulir ke awal cangkang aplikasi, melewati hero. */
function keAplikasi() {
  const app = $('aplikasi');
  if (!app) return;
  const y = app.getBoundingClientRect().top + window.scrollY - 10;
  if (window.scrollY < y - 4) {
    window.scrollTo({ top: y, behavior: 'smooth' });
  }
}

/* ------------------------------------------------------------------ */
/* Pemeriksaan perangkat                                               */
/* ------------------------------------------------------------------ */

async function periksaMesin() {
  const titik = document.querySelector('#status-mesin .titik');
  const teks = $('teks-mesin');

  if (!navigator.gpu) {
    keadaan.webgpu = false;
    titik.dataset.keadaan = 'lambat';
    teks.textContent = 'WebGPU tidak ada, memakai CPU (jauh lebih lambat)';
    kabar.ingat('Peramban ini tanpa WebGPU',
      'Segmentasi tetap berjalan lewat CPU, tetapi sekitar tiga setengah '
      + 'kali lebih lama. Chrome atau Edge versi baru biasanya punya '
      + 'WebGPU.', { lama: 9000 });
    return;
  }
  try {
    const adaptor = await navigator.gpu.requestAdapter();
    if (!adaptor) throw new Error('tanpa adaptor');
    keadaan.webgpu = true;
    titik.dataset.keadaan = 'siap';
    teks.textContent = 'WebGPU siap';
  } catch (e) {
    keadaan.webgpu = false;
    titik.dataset.keadaan = 'lambat';
    teks.textContent = 'WebGPU gagal disiapkan, memakai CPU';
  }
}

/* ------------------------------------------------------------------ */
/* Katalog model                                                       */
/* ------------------------------------------------------------------ */

async function muatKatalog() {
  const r = await fetch('models/katalog.json');
  if (!r.ok) throw new Error('Katalog model tidak terbaca.');
  keadaan.katalog = await r.json();

  const a = keadaan.katalog.anggota;
  $('ukuran-model').textContent =
    a.reduce((s, x) => s + x.mb, 0).toFixed(0) + ' MB';
  $('ket-model').textContent =
    'Seed ' + a.map((x) => x.seed).join(', ')
    + ', masing-masing juga pada citra tercermin kiri-kanan. Enam lintasan '
    + 'per irisan, setara angka yang dilaporkan pada skripsi.';
  $('jejak-model').textContent =
    'Ensemble ' + keadaan.katalog.ensemble_id_sha256.slice(0, 16)
    + ' · ' + a.map((x) => 'seed ' + x.seed + ' epoch ' + x.epoch)
      .join(' · ')
    + ' · masukan ' + keadaan.katalog.masukan.bentuk.join('×');
}

/* ------------------------------------------------------------------ */
/* Pembacaan berkas T2                                                 */
/* ------------------------------------------------------------------ */

async function terimaBerkas(file) {
  if (!file) return;
  galat(null);
  keadaan.namaBerkas = file.name;

  try {
    const nii = await bacaNifti(await file.arrayBuffer());
    if (nii.dim[2] < 2) {
      throw new Error(
        'Berkas ini hanya punya ' + nii.dim[2] + ' irisan. Yang dibutuhkan '
        + 'adalah volume T2-weighted tiga dimensi.'
      );
    }

    keadaan.nii = nii;
    keadaan.pra = praproses(nii);
    keadaan.labelIrisan = null;
    keadaan.labelRAS = null;
    keadaan.labelAsal = null;
    keadaan.acuanIrisan = null;
    keadaan.acuanAsal = null;
    keadaan.banding = null;
    keadaan.lesiRAS = null;
    $('nota-lesi').textContent = '';
    $('lencana-seg').textContent = '';

    tampilkanInfo();
    kabar.sukses('Volume terbaca',
      nii.dim.join(' \u00d7 ') + ' voxel, ' + nii.dim[2] + ' irisan. '
      + 'Tekan Jalankan segmentasi untuk memulai.');
    $('panel-unggah').classList.add('tersembunyi');
    $('panel-volume').classList.remove('tersembunyi');
    $('panel-hasil').classList.add('tersembunyi');
    $('banding-hasil').classList.add('tersembunyi');
  } catch (e) {
    galat(e.message || String(e));
    kabar.galat('Berkas tidak dapat dibaca', e.message || String(e));
  }
}

function tampilkanInfo() {
  const n = keadaan.nii;
  const p = keadaan.pra;

  const baris = [
    ['Berkas', keadaan.namaBerkas],
    ['Matriks', n.dim.join(' × ')],
    ['Jarak voxel', n.voxel.map((x) => angka(x, 2)).join(' × ') + ' mm'],
    ['Orientasi', p.kodeOrientasi + ' → RAS'],
    ['Irisan', String(p.nIrisan)],
    ['Bidang jaringan', p.tinggi + ' × ' + p.lebar
      + (p.rencanaH.op === 'pad' ? ' (dilapis)'
        : p.rencanaH.op === 'crop' ? ' (dipotong)' : '')],
  ];
  $('info-volume').innerHTML = baris.map(
    ([k, w]) => `<div><dt>${k}</dt><dd>${w}</dd></div>`).join('');
}

/* ------------------------------------------------------------------ */
/* Inferensi                                                           */
/* ------------------------------------------------------------------ */

async function jalankan() {
  const p = keadaan.pra;
  const berkas = keadaan.katalog.anggota.map((x) => x.berkas);

  $('tombol-jalan').disabled = true;
  $('tombol-ganti').disabled = true;
  $('kemajuan').classList.remove('tersembunyi');
  setKemajuan(0, 'menyiapkan model…');
  galat(null);

  if (keadaan.pekerja) keadaan.pekerja.terminate();
  const pekerja = new Worker('js/pekerja.js', { type: 'module' });
  keadaan.pekerja = pekerja;

  const selesai = new Promise((terima, tolak) => {
    pekerja.onmessage = (ev) => {
      const d = ev.data;
      if (d.jenis === 'muat-maju') {
        setKemajuan((d.ke / d.dari) * 0.08,
          'mengunduh anggota ' + (d.ke + 1) + ' dari ' + d.dari + '…');
        kabar.info('Mengunduh model',
          'Anggota ' + (d.ke + 1) + ' dari ' + d.dari + '. Hanya sekali; '
          + 'selanjutnya diambil dari singgahan peramban.',
          { kunci: 'model', lama: 0 });
      } else if (d.jenis === 'siap') {
        setKemajuan(0.1, 'model siap (' + d.penyedia.toUpperCase()
          + '), mulai menyegmentasi…');
        kabar.info('Segmentasi dimulai',
          'Berjalan pada ' + d.penyedia.toUpperCase() + '. Enam lintasan '
          + 'per irisan. Anda boleh berpindah bagian; hasilnya akan '
          + 'dikabarkan.', { kunci: 'model', lama: 5200 });
        pekerja.postMessage({
          perintah: 'jalan',
          irisan: p.irisan,
          tinggi: p.tinggi,
          lebar: p.lebar,
          nIrisan: p.nIrisan,
          tta: !!keadaan.katalog.tta_flip_kiri_kanan,
        });
      } else if (d.jenis === 'maju') {
        setKemajuan(0.1 + 0.9 * (d.ke / d.dari),
          'irisan ' + d.ke + ' dari ' + d.dari
          + ' · sisa sekitar ' + angka(d.perkiraanSisa, 0) + ' detik');
      } else if (d.jenis === 'selesai') {
        terima(d);
      } else if (d.jenis === 'galat') {
        tolak(new Error(d.pesan));
      }
    };
    pekerja.onerror = (e) => tolak(
      new Error('Pekerja inferensi gagal dimuat: ' + (e.message || '')));
  });

  // URL harus mutlak: di dalam pekerja, URL nisbi diselesaikan terhadap
  // berkas pekerjanya sendiri (js/), bukan terhadap halaman.
  pekerja.postMessage({
    perintah: 'muat',
    berkas: berkas.map((b) => new URL('models/' + b, location.href).href),
    webgpu: keadaan.webgpu,
  });

  try {
    const hasil = await selesai;
    setKemajuan(1, 'selesai dalam ' + angka(hasil.detik, 1) + ' detik');
    pasangHasil(hasil.label);
    const u = keadaan.ukuran;
    kabar.sukses('Segmentasi selesai',
      'Berlangsung ' + angka(hasil.detik, 0) + ' detik. Central gland '
      + angka(u.cg, 1) + ' mL, peripheral zone ' + angka(u.pz, 1)
      + ' mL, seluruh kelenjar ' + angka(u.kelenjar, 1) + ' mL.',
      { lama: 9000 });
  } catch (e) {
    galat(e.message || String(e));
    tutupKunci('model');
    kabar.galat('Segmentasi gagal', e.message || String(e));
    $('kemajuan').classList.add('tersembunyi');
  } finally {
    $('tombol-jalan').disabled = false;
    $('tombol-ganti').disabled = false;
    pekerja.terminate();
    keadaan.pekerja = null;
  }
}

function setKemajuan(bagian, teks) {
  $('bilah-isi').style.width = (bagian * 100).toFixed(1) + '%';
  $('kemajuan-teks').textContent = teks;
}

/* ------------------------------------------------------------------ */
/* Hasil                                                               */
/* ------------------------------------------------------------------ */

function pasangHasil(labelIrisan) {
  const p = keadaan.pra;
  keadaan.labelIrisan = labelIrisan;
  keadaan.labelRAS = balikkanPotongLapis(labelIrisan, p.dimRAS, p.rencanaH,
                                         p.rencanaW);
  keadaan.labelAsal = balikkanKeAsal(labelIrisan, p, keadaan.nii.dim);
  keadaan.ukuran = hitungVolume(keadaan.labelAsal, keadaan.nii.voxel);

  $('panel-hasil').classList.remove('tersembunyi');
  $('lencana-seg').textContent = 'siap';

  tampil2d.siapkan($('kanvas-2d'));
  const bentuk = tampil2d.pasang(p, labelIrisan);
  const geser = $('geser-irisan');
  geser.max = String(bentuk.nIrisan - 1);
  geser.value = String(tampil2d.irisanTerbaik());
  gambarUlang2d();

  tampil3d.siapkan($('kanvas-3d'));
  gambar3d();

  tampilkanUkuran();
  $('panel-hasil').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

/** Bangun ulang tampilan tiga dimensi, termasuk lapisan lesi bila ada. */
function gambar3d() {
  const p = keadaan.pra;
  const hasil = tampil3d.perbarui(keadaan.labelRAS, p.dimRAS, p.voxelRAS,
                                  keadaan.lesiRAS);
  for (const [kelas, id] of [[3, 'saklar-utuh'], [1, 'saklar-cg'],
                             [2, 'saklar-pz'], [4, 'saklar-lesi']]) {
    tampil3d.tampilkanKelas(kelas, $(id).checked);
  }
  const saklar = $('saklar-lesi');
  const ada = !!(hasil && hasil.adaLesi);
  saklar.disabled = !ada;
  $('bungkus-saklar-lesi').classList.toggle('saklar-mati', !ada);
}

function gambarUlang2d() {
  const d = Number($('geser-irisan').value);
  const alfa = Number($('geser-alfa').value) / 100;
  tampil2d.gambarIrisan(d, $('saklar-lapis').checked, alfa);
  $('label-irisan').textContent = (d + 1) + ' / ' + keadaan.pra.nIrisan;
  $('label-alfa').textContent = Math.round(alfa * 100) + '%';
}

function tampilkanUkuran() {
  const u = keadaan.ukuran;
  const kartu = [
    ['Central gland', u.cg, 'petak-cg', 'cg'],
    ['Peripheral zone', u.pz, 'petak-pz', 'pz'],
    ['Seluruh kelenjar', u.kelenjar, 'petak-utuh', 'kelenjar'],
  ];
  $('kisi-ukur').innerHTML = kartu.map(([nama, nilai, petak, bantu]) => `
    <div class="kartu-ukur">
      <div class="nama"><span class="petak ${petak}"></span>${nama}
        <button class="bantu" data-bantu="${bantu}"></button></div>
      <div class="nilai">${angka(nilai, 1)}<span class="satuan">mL</span></div>
    </div>`).join('');
  pasangBantuan($('kisi-ukur'));
  hitungPSA();
}

function hitungPSA() {
  const psa = parseFloat($('isian-psa').value.replace(',', '.'));
  const hasil = kerapatanPSA(psa, keadaan.ukuran ? keadaan.ukuran.kelenjar : 0);
  const keluar = $('hasil-psa');
  if (!hasil) { keluar.textContent = ''; return; }
  keluar.textContent =
    'Kerapatan PSA ' + angka(hasil.nilai, 3) + ' ng/mL per mL'
    + (hasil.diAtasAmbang ? ' · di atas ambang lazim 0,15'
                          : ' · di bawah ambang lazim 0,15');
  keluar.style.color = hasil.diAtasAmbang ? 'var(--cg)' : 'var(--tinta-redup)';
}

async function unduh() {
  if (!keadaan.labelAsal) return;
  const n = keadaan.nii;
  const blob = await tulisNifti(keadaan.labelAsal, n.dim, n.voxel, n.affine);
  const nama = keadaan.namaBerkas.replace(/\.nii(\.gz)?$/i, '')
    + '_zona.nii.gz';
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = nama;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
  kabar.sukses('Label diunduh', nama + '. Matriks dan affine-nya sama '
    + 'dengan berkas masukan, sehingga tepat bertumpuk di ITK-SNAP atau '
    + '3D Slicer.');
}

/**
 * Terima berkas anotasi lesi.
 *
 * Lesi bukan keluaran model penelitian ini, sehingga berkasnya harus
 * disediakan pengguna dan diperlakukan sebagai anotasi pembaca ahli. Yang
 * dipakai hanya geometrinya; nilai apa pun yang bukan nol dianggap lesi.
 */
async function terimaLesi(file) {
  if (!file || !keadaan.labelAsal) return;
  galat(null);
  try {
    const nii = await bacaNifti(await file.arrayBuffer());
    const d = keadaan.nii.dim;
    if (nii.dim[0] !== d[0] || nii.dim[1] !== d[1] || nii.dim[2] !== d[2]) {
      throw new Error(
        'Ukuran matriks anotasi lesi ' + nii.dim.join('\u00d7')
        + ' tidak sama dengan citra yang disegmentasi, yaitu '
        + d.join('\u00d7') + '.');
    }

    const asal = new Uint8Array(nii.data.length);
    let nVoxel = 0;
    for (let i = 0; i < asal.length; i++) {
      asal[i] = nii.data[i] ? 1 : 0;
      if (asal[i]) nVoxel++;
    }
    if (nVoxel === 0) {
      throw new Error('Berkas anotasi lesi tidak memuat voxel bertanda.');
    }

    keadaan.lesiRAS = keRuangRAS(asal);
    gambar3d();

    const mm3 = keadaan.nii.voxel[0] * keadaan.nii.voxel[1]
      * keadaan.nii.voxel[2];
    const ml = (nVoxel * mm3) / 1000;
    $('nota-lesi').textContent =
      'Anotasi lesi termuat: ' + nVoxel.toLocaleString('id-ID') + ' voxel, '
      + angka(ml, 2) + ' mL. Ditampilkan sebagai anotasi pembaca ahli.';
    kabar.sukses('Anotasi lesi termuat',
      angka(ml, 2) + ' mL. Ditampilkan merah pada tampilan tiga dimensi, '
      + 'sebagai anotasi pakar dan bukan keluaran model.');
  } catch (e) {
    galat(e.message || String(e));
    kabar.galat('Anotasi lesi tidak dapat dipakai', e.message || String(e));
  }
}

/** Bawa volume ruang asal ke ruang RAS, tata letak kolom. */
function keRuangRAS(asal) {
  const p = keadaan.pra;
  const ras = terapkanOrientasi(Float32Array.from(asal), keadaan.nii.dim,
                                p.trans, Float32Array);
  const keluar = new Uint8Array(ras.data.length);
  for (let i = 0; i < keluar.length; i++) keluar[i] = ras.data[i] ? 1 : 0;
  return keluar;
}

/* ------------------------------------------------------------------ */
/* Pembanding                                                          */
/* ------------------------------------------------------------------ */

function segarkanPembanding() {
  const ada = !!keadaan.labelAsal;
  $('banding-perlu').classList.toggle('tersembunyi', ada);
  $('banding-unggah').classList.toggle('tersembunyi', !ada);
  $('banding-hasil').classList.toggle('tersembunyi', !keadaan.banding);
}

async function terimaAcuan(file) {
  if (!file || !keadaan.labelAsal) return;
  galat(null);
  try {
    const nii = await bacaNifti(await file.arrayBuffer());
    const d = keadaan.nii.dim;
    if (nii.dim[0] !== d[0] || nii.dim[1] !== d[1] || nii.dim[2] !== d[2]) {
      throw new Error(
        'Ukuran matriks anotasi ' + nii.dim.join('×')
        + ' tidak sama dengan citra yang disegmentasi, yaitu '
        + d.join('×') + '.'
      );
    }

    const asal = new Uint8Array(nii.data.length);
    for (let i = 0; i < asal.length; i++) asal[i] = Math.round(nii.data[i]);
    keadaan.acuanAsal = asal;

    // Untuk tampilan berdampingan, anotasi dibawa ke ruang praproses
    // memakai transformasi yang sama dengan citranya.
    keadaan.acuanIrisan = keRuangPraproses(asal);

    keadaan.banding = ukurSemua(keadaan.labelAsal, asal, keadaan.nii.voxel);
    tampilkanBanding();
  } catch (e) {
    galat(e.message || String(e));
    kabar.galat('Anotasi tidak dapat dipakai', e.message || String(e));
  }
}

/**
 * Bawa volume label ruang asal ke tata letak irisan ruang praproses.
 *
 * Yang dipakai hanya geometrinya, yaitu transformasi orientasi dan rencana
 * potong atau lapis yang sudah dihitung untuk citranya. Normalisasi
 * intensitas tidak berlaku bagi label, dan nilai pelapisnya nol, bukan
 * nilai terkecil volume.
 */
function keRuangPraproses(asal) {
  const p = keadaan.pra;
  const ras = terapkanOrientasi(Float32Array.from(asal), keadaan.nii.dim,
                                p.trans, Float32Array);
  const ir = potongLapisKeIrisan(ras.data, ras.dim, p.rencanaH, p.rencanaW, 0);
  const keluar = new Uint8Array(ir.length);
  for (let i = 0; i < ir.length; i++) keluar[i] = Math.round(ir[i]);
  return keluar;
}

function tampilkanBanding() {
  const b = keadaan.banding;
  const kartu = [];

  const tambah = (nama, m, petak, bantu) => {
    if (!m) return;
    kartu.push(`
      <div class="kartu-ukur">
        <div class="nama"><span class="petak ${petak}"></span>${nama}
          <button class="bantu" data-bantu="${bantu}"></button></div>
        <div class="nilai">${angka(m.dice, 3)}</div>
        <div class="bawah">IoU ${angka(m.iou, 3)}</div>
      </div>`);
  };
  tambah('Dice central gland', b.cg, 'petak-cg', 'cg');
  tambah('Dice peripheral zone', b.pz, 'petak-pz', 'pz');
  tambah('Dice kelenjar utuh', b.utuh, 'petak-utuh', 'kelenjar');
  if (b.makro !== null) {
    kartu.push(`
      <div class="kartu-ukur">
        <div class="nama">Dice makro</div>
        <div class="nilai">${angka(b.makro, 3)}</div>
        <div class="bawah">rerata kedua zona</div>
      </div>`);
  }
  $('kisi-banding').innerHTML = kartu.join('');
  pasangBantuan($('kisi-banding'));

  const v = b.volume;
  let nota =
    'Volume central gland: model ' + angka(v.cgModel, 1) + ' mL, pakar '
    + angka(v.cgAcuan, 1) + ' mL. Peripheral zone: model '
    + angka(v.pzModel, 1) + ' mL, pakar ' + angka(v.pzAcuan, 1) + ' mL. '
    + 'Sebagai pembanding, Dice yang dilaporkan pada skripsi untuk 19 kasus '
    + 'uji adalah 0,862 pada central gland dan 0,710 pada peripheral zone, '
    + 'sedangkan kesepakatan antar dua pembaca ahli 0,873 dan 0,747.';
  if (b.nilaiAsing.length) {
    nota += ' Berkas anotasi memuat nilai selain 0, 1, dan 2, yaitu '
      + b.nilaiAsing.join(', ') + '; nilai itu tidak dihitung sebagai zona.';
  }
  $('nota-banding').textContent = nota;

  // Tampilan kesepakatan
  const p = keadaan.pra;
  const k = tampil2d.konteks();
  const kanvas = $('kanvas-banding');
  const ctx = kanvas.getContext('2d');
  kanvas.width = k.wilayah.wN;
  kanvas.height = k.wilayah.hN;
  keadaan.gambarBanding = ctx.createImageData(k.wilayah.wN, k.wilayah.hN);

  const geser = $('geser-banding');
  geser.max = String(p.nIrisan - 1);
  geser.value = $('geser-irisan').value;
  gambarUlangBanding();

  // Grafik Dice per irisan
  const bidang = p.tinggi * p.lebar;
  gambarGrafik($('kanvas-grafik'),
    dicePerIrisan(keadaan.labelIrisan, keadaan.acuanIrisan, bidang,
                  p.nIrisan, 1),
    dicePerIrisan(keadaan.labelIrisan, keadaan.acuanIrisan, bidang,
                  p.nIrisan, 2));

  $('banding-hasil').classList.remove('tersembunyi');

  const ringkas = [];
  if (b.cg) ringkas.push('CG ' + angka(b.cg.dice, 3));
  if (b.pz) ringkas.push('PZ ' + angka(b.pz.dice, 3));
  kabar.sukses('Perbandingan selesai',
    'Dice ' + ringkas.join(', ') + '. Rerata pada 19 kasus uji skripsi '
    + 'adalah 0,862 dan 0,710.', { lama: 9000 });
}

function gambarUlangBanding() {
  if (!keadaan.banding) return;
  const d = Number($('geser-banding').value);
  const k = tampil2d.konteks();
  const ctx = $('kanvas-banding').getContext('2d');
  gambarKesepakatan(ctx, keadaan.gambarBanding, keadaan.pra,
                    keadaan.labelIrisan, keadaan.acuanIrisan, d,
                    k.wilayah, k.jendela);
  $('label-banding').textContent = (d + 1) + ' / ' + keadaan.pra.nIrisan;
}

/* ------------------------------------------------------------------ */
/* Galat                                                               */
/* ------------------------------------------------------------------ */

function galat(pesan) {
  let kotak = $('kotak-galat');
  if (!pesan) { if (kotak) kotak.remove(); return; }
  if (!kotak) {
    kotak = document.createElement('div');
    kotak.id = 'kotak-galat';
    kotak.className = 'panel galat';
    document.querySelector('.seksi.aktif').prepend(kotak);
  }
  kotak.innerHTML = '<h3>Tidak dapat diproses</h3><p class="prosa">'
    + pesan.replace(/</g, '&lt;') + '</p>';
  kotak.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

/* ------------------------------------------------------------------ */
/* Pemasangan penangan                                                 */
/* ------------------------------------------------------------------ */

function ulang() {
  keadaan.nii = null;
  keadaan.pra = null;
  keadaan.labelIrisan = null;
  keadaan.labelRAS = null;
  keadaan.labelAsal = null;
  keadaan.acuanIrisan = null;
  keadaan.acuanAsal = null;
  keadaan.banding = null;
  keadaan.lesiRAS = null;
  $('nota-lesi').textContent = '';
  $('berkas').value = '';
  $('berkas-acuan').value = '';
  $('lencana-seg').textContent = '';
  $('panel-hasil').classList.add('tersembunyi');
  $('panel-volume').classList.add('tersembunyi');
  $('kemajuan').classList.add('tersembunyi');
  $('banding-hasil').classList.add('tersembunyi');
  $('panel-unggah').classList.remove('tersembunyi');
  galat(null);
  keAplikasi();
}

function pasangJatuh(elJatuh, elBerkas, elTombol, terima) {
  elTombol.addEventListener('click', (e) => {
    e.stopPropagation();
    elBerkas.click();
  });
  elJatuh.addEventListener('click', () => elBerkas.click());
  elJatuh.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      elBerkas.click();
    }
  });
  elBerkas.addEventListener('change', () => terima(elBerkas.files[0]));
  ['dragenter', 'dragover'].forEach((t) =>
    elJatuh.addEventListener(t, (e) => {
      e.preventDefault();
      elJatuh.classList.add('aktif');
    }));
  ['dragleave', 'drop'].forEach((t) =>
    elJatuh.addEventListener(t, (e) => {
      e.preventDefault();
      elJatuh.classList.remove('aktif');
    }));
  elJatuh.addEventListener('drop', (e) => {
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) terima(f);
  });
}

function pasangPenangan() {
  document.querySelectorAll('.nav-butir').forEach((b) =>
    b.addEventListener('click', () => pergiKe(b.dataset.seksi)));
  document.querySelectorAll('[data-pergi]').forEach((b) =>
    b.addEventListener('click', () => pergiKe(b.dataset.pergi)));

  pasangJatuh($('jatuh'), $('berkas'), $('tombol-pilih'), terimaBerkas);
  pasangJatuh($('jatuh-acuan'), $('berkas-acuan'), $('tombol-pilih-acuan'),
              terimaAcuan);

  $('tombol-jalan').addEventListener('click', jalankan);
  $('tombol-ganti').addEventListener('click', ulang);
  $('tombol-ulang').addEventListener('click', ulang);
  $('tombol-unduh').addEventListener('click', unduh);
  $('tombol-banding').addEventListener('click', () => pergiKe('pembanding'));

  $('geser-irisan').addEventListener('input', gambarUlang2d);
  $('geser-alfa').addEventListener('input', gambarUlang2d);
  $('saklar-lapis').addEventListener('change', gambarUlang2d);
  $('geser-banding').addEventListener('input', gambarUlangBanding);

  $('tombol-lesi').addEventListener('click', () => $('berkas-lesi').click());
  $('berkas-lesi').addEventListener('change',
    () => terimaLesi($('berkas-lesi').files[0]));
  document.querySelectorAll('.sudut').forEach((b) =>
    b.addEventListener('click', () => tampil3d.lihatDari(b.dataset.arah)));
  $('saklar-lesi').addEventListener('change',
    (e) => tampil3d.tampilkanKelas(4, e.target.checked));

  $('saklar-utuh').addEventListener('change',
    (e) => tampil3d.tampilkanKelas(3, e.target.checked));
  $('saklar-cg').addEventListener('change',
    (e) => tampil3d.tampilkanKelas(1, e.target.checked));
  $('saklar-pz').addEventListener('change',
    (e) => tampil3d.tampilkanKelas(2, e.target.checked));

  $('isian-psa').addEventListener('input', hitungPSA);

  $('hero-gulir').addEventListener('click', keAplikasi);

  // Keadaan terbuka dipegang sebuah kelas, bukan :hover murni, supaya
  // tetikus, papan ketik, dan tombol pasak menempuh jalur yang sama, dan
  // supaya isinya ikut digeser agar tidak tertutup panel.
  const sisi = $('sisi');
  const cangkang = document.querySelector('.cangkang');
  const pasak = $('sisi-pasak');
  let terkunci = false;

  const setBuka = (buka) => {
    cangkang.classList.toggle('sisi-terbuka', buka || terkunci);
  };

  sisi.addEventListener('mouseenter', () => setBuka(true));
  sisi.addEventListener('mouseleave', () => setBuka(false));
  sisi.addEventListener('focusin', () => setBuka(true));
  sisi.addEventListener('focusout', (e) => {
    if (!sisi.contains(e.relatedTarget)) setBuka(false);
  });

  pasak.addEventListener('click', () => {
    terkunci = !terkunci;
    sisi.classList.toggle('terkunci', terkunci);
    setBuka(terkunci);
    pasak.setAttribute('aria-pressed', String(terkunci));
    pasak.setAttribute('aria-label', terkunci
      ? 'Lepas kunci bilah sisi' : 'Kunci bilah sisi tetap terbuka');
  });
}

/* ------------------------------------------------------------------ */

(async function mulai() {
  pasangPenangan();
  pasangBantuan();
  segarkanPembanding();
  await periksaMesin();
  try {
    await muatKatalog();
  } catch (e) {
    galat(e.message || String(e));
  }
})();
