/**
 * Penjelasan istilah yang muncul di tempatnya.
 *
 * Istilah teknis pada antarmuka ini tidak semuanya dikenal pembaca awam.
 * Alih-alih memaksa orang pergi ke halaman glosarium, tiap istilah diberi
 * tombol kecil yang membuka penjelasan singkat tepat di sebelahnya, lalu
 * menutup sendiri saat pengguna menyentuh bagian lain.
 */

const KAMUS = {
  dice: {
    judul: 'Dice',
    isi: 'Ukuran tumpang tindih dua himpunan voxel, bernilai 0 sampai 1. '
       + 'Nilai 1 berarti dua penandaan persis sama, 0 berarti tidak '
       + 'bersinggungan sama sekali. Dihitung sebagai dua kali irisan dibagi '
       + 'jumlah kedua himpunan.',
  },
  iou: {
    judul: 'IoU',
    isi: 'Perbandingan irisan terhadap gabungan dua himpunan voxel. Mengukur '
       + 'hal yang sama dengan Dice tetapi menghukum selisih lebih keras, '
       + 'sehingga nilainya selalu lebih kecil daripada Dice untuk pasangan '
       + 'yang sama.',
  },
  cg: {
    judul: 'Central gland',
    isi: 'Bagian dalam kelenjar prostat, gabungan zona transisi dan zona '
       + 'sentral, yang mengelilingi uretra. Pada citra T2-weighted sinyalnya '
       + 'cenderung lebih gelap dan bertekstur. Bagian inilah yang membesar '
       + 'pada pembesaran prostat jinak.',
  },
  pz: {
    judul: 'Peripheral zone',
    isi: 'Lapisan luar yang menyelubungi sisi belakang dan samping kelenjar. '
       + 'Sinyalnya terang pada T2-weighted. Sekitar 70 sampai 75 persen '
       + 'kanker prostat bermula di sini, sehingga batasnya penting bagi '
       + 'pembacaan.',
  },
  kelenjar: {
    judul: 'Seluruh kelenjar',
    isi: 'Gabungan central gland dan peripheral zone. Bukan keluaran model '
       + 'tersendiri, melainkan hasil penjumlahan kedua zona. Volumenya '
       + 'dipakai menghitung kerapatan PSA.',
  },
  tta: {
    judul: 'TTA',
    isi: 'Test-time augmentation. Tiap citra dijalankan dua kali, yaitu apa '
       + 'adanya dan setelah dicerminkan kiri-kanan, lalu keluarannya '
       + 'dirata-ratakan. Hasilnya cenderung lebih mantap terhadap '
       + 'ketidaksimetrisan kecil.',
  },
  ensemble: {
    judul: 'Ensemble',
    isi: 'Beberapa model yang dilatih terpisah dengan benih acak berbeda '
       + 'dijalankan bersama, lalu peluang keluarannya dirata-ratakan. Model '
       + 'final penelitian ini memakai tiga anggota, masing-masing dengan '
       + 'TTA, sehingga ada enam lintasan per irisan.',
  },
  nifti: {
    judul: 'NIfTI',
    isi: 'Format berkas citra medis yang menyimpan nilai voxel beserta '
       + 'matriks affine, yaitu keterangan letak dan arah citra pada ruang '
       + 'pemindai. Berakhiran .nii atau .nii.gz bila dimampatkan.',
  },
  psa: {
    judul: 'Kerapatan PSA',
    isi: 'Kadar PSA serum dibagi volume kelenjar, bersatuan ng/mL per mL. '
       + 'Ambang yang lazim dipakai pada praktik klinis adalah 0,15. Karena '
       + 'penyebutnya adalah volume, ketepatan segmentasi ikut menentukan '
       + 'nilainya.',
  },
  hd95: {
    judul: 'HD95',
    isi: 'Persentil ke-95 jarak Hausdorff, yaitu seberapa jauh titik terburuk '
       + 'pada batas prediksi menyimpang dari batas rujukan, setelah lima '
       + 'persen titik terekstrem dibuang. Bersatuan milimeter, sehingga '
       + 'nilainya makin kecil makin baik.',
  },
  ras: {
    judul: 'Orientasi RAS',
    isi: 'Penyusunan sumbu citra sehingga sumbu pertama menuju kanan pasien, '
       + 'kedua menuju depan, dan ketiga menuju atas. Penyusunan ulang ini '
       + 'hanya memutar dan membalik sumbu, tidak menginterpolasi nilai '
       + 'voxel, sehingga tidak mengubah isi citra.',
  },
  webgpu: {
    judul: 'WebGPU',
    isi: 'Antarmuka yang memungkinkan peramban memakai kartu grafis. Pada '
       + 'peraga ini WebGPU sekitar tiga setengah kali lebih cepat daripada '
       + 'perhitungan lewat CPU. Bila tidak tersedia, segmentasi tetap '
       + 'berjalan tetapi jauh lebih lama.',
  },
  sepakat: {
    judul: 'Peta kesepakatan',
    isi: 'Hijau berarti model dan pembaca ahli menandai zona yang sama. '
       + 'Jingga berarti hanya model yang menandai, biru berarti hanya '
       + 'pembaca ahli. Abu berarti keduanya menandai ada zona, tetapi '
       + 'berbeda zonanya.',
  },
};

let terbuka = null;

function tutup() {
  if (!terbuka) return;
  terbuka.el.classList.remove('tampak');
  const el = terbuka.el;
  setTimeout(() => el.remove(), 180);
  terbuka.tombol.setAttribute('aria-expanded', 'false');
  terbuka = null;
}

function buka(tombol) {
  const kunci = tombol.dataset.bantu;
  const butir = KAMUS[kunci];
  if (!butir) return;

  tutup();

  const el = document.createElement('div');
  el.className = 'popover kaca';
  el.setAttribute('role', 'dialog');
  el.innerHTML = '<strong></strong><p></p>';
  el.querySelector('strong').textContent = butir.judul;
  el.querySelector('p').textContent = butir.isi;
  document.body.appendChild(el);

  const r = tombol.getBoundingClientRect();
  const lebar = Math.min(300, window.innerWidth - 24);
  el.style.width = lebar + 'px';

  let kiri = r.left + r.width / 2 - lebar / 2;
  kiri = Math.max(12, Math.min(kiri, window.innerWidth - lebar - 12));
  el.style.left = kiri + 'px';

  // Tempatkan di bawah bila muat, kalau tidak di atas.
  const tinggiKira = el.offsetHeight;
  const bawah = r.bottom + 10;
  if (bawah + tinggiKira > window.innerHeight - 12 && r.top > tinggiKira + 20) {
    el.style.top = (r.top - tinggiKira - 10) + 'px';
  } else {
    el.style.top = bawah + 'px';
  }

  requestAnimationFrame(() => el.classList.add('tampak'));
  tombol.setAttribute('aria-expanded', 'true');
  terbuka = { el, tombol };
}

/** Ubah tiap [data-bantu] menjadi tombol penjelasan. */
export function pasangBantuan(akar = document) {
  akar.querySelectorAll('[data-bantu]').forEach((t) => {
    if (t.dataset.siap) return;
    t.dataset.siap = '1';
    t.setAttribute('type', 'button');
    t.setAttribute('aria-expanded', 'false');
    t.setAttribute('aria-label', 'Penjelasan '
      + (KAMUS[t.dataset.bantu] ? KAMUS[t.dataset.bantu].judul
                                : t.dataset.bantu));
    t.addEventListener('click', (e) => {
      e.stopPropagation();
      if (terbuka && terbuka.tombol === t) tutup();
      else buka(t);
    });
  });
}

document.addEventListener('click', tutup);
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') tutup();
});
window.addEventListener('scroll', tutup, true);
window.addEventListener('resize', tutup);
