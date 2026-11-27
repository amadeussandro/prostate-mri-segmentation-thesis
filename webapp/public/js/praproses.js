/**
 * Prapemrosesan citra, menyalin persis jalur yang dipakai saat pelatihan dan
 * evaluasi (src/transforms.py pada repositori penelitian):
 *
 *   1. penyusunan ulang orientasi ke RAS, murni permutasi dan pembalikan
 *      sumbu tanpa interpolasi;
 *   2. normalisasi intensitas per volume, yaitu pemotongan pada persentil
 *      0,5 dan 99,5 lalu z-score memakai rerata dan simpangan baku dari
 *      nilai yang sudah terpotong;
 *   3. pemotongan atau pelapisan di bidang irisan ke 442 x 442, terpusat,
 *      dengan nilai pelapis sama dengan nilai terkecil volume ternormalisasi.
 *
 * Sumbu Z tidak di-resample, sesuai konfigurasi exp_e1_dice_ce.yaml.
 *
 * Seluruh volume disimpan sebagai Float32Array satu dimensi bertata letak
 * kolom, yaitu indeks = i + nx * (j + ny * k).
 */

export const UKURAN_TARGET = 442;

/* ------------------------------------------------------------------ */
/* Orientasi                                                           */
/* ------------------------------------------------------------------ */

/**
 * Tentukan orientasi sumbu masukan, meniru nibabel.io_orientation.
 *
 * Untuk tiap sumbu voxel dicari sumbu dunia yang paling dominan beserta
 * tandanya. Baris yang sudah terpakai dinolkan supaya satu sumbu dunia tidak
 * terpilih dua kali.
 *
 * @returns {Array<[number, number]>} pasangan [sumbuDunia, tanda]
 */
export function orientasiMasukan(affine) {
  const R = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let c = 0; c < 3; c++) {
    let norma = 0;
    for (let r = 0; r < 3; r++) norma += affine[r][c] * affine[r][c];
    norma = Math.sqrt(norma);
    for (let r = 0; r < 3; r++) {
      R[r][c] = norma > 1e-12 ? affine[r][c] / norma : 0;
    }
  }

  const ornt = [[0, 1], [1, 1], [2, 1]];
  for (let c = 0; c < 3; c++) {
    let baris = -1;
    let besar = 0;
    for (let r = 0; r < 3; r++) {
      const v = Math.abs(R[r][c]);
      if (v > besar) { besar = v; baris = r; }
    }
    if (baris < 0 || besar < 1e-12) {
      ornt[c] = [c, 1];
      continue;
    }
    ornt[c] = [baris, R[baris][c] < 0 ? -1 : 1];
    for (let k = 0; k < 3; k++) R[baris][k] = 0;   // baris dipakai sekali
  }
  return ornt;
}

/** Transformasi dari orientasi masukan ke RAS, meniru ornt_transform. */
export function transformasiKeRAS(ornt) {
  const hasil = [[0, 1], [0, 1], [0, 1]];
  for (let akhir = 0; akhir < 3; akhir++) {
    for (let awal = 0; awal < 3; awal++) {
      if (ornt[awal][0] === akhir) {
        hasil[awal] = [akhir, ornt[awal][1] === 1 ? 1 : -1];
        break;
      }
    }
  }
  return hasil;
}

/**
 * Terapkan transformasi orientasi pada sebuah volume.
 *
 * Pembalikan dikerjakan pada sumbu asal, lalu sumbunya ditranspos dengan
 * urutan argsort atas kolom pertama, sama seperti nibabel.apply_orientation.
 */
export function terapkanOrientasi(data, dim, trans, Keluaran = Float32Array) {
  // perm[k] = sumbu asal yang menempati posisi k pada keluaran
  const perm = [0, 1, 2]
    .map((k) => [trans[k][0], k])
    .sort((a, b) => a[0] - b[0])
    .map((p) => p[1]);

  const dimKeluar = [dim[perm[0]], dim[perm[1]], dim[perm[2]]];
  const [nx, ny] = dim;
  const nxy = nx * ny;
  const keluar = new Keluaran(dim[0] * dim[1] * dim[2]);

  const idxAsal = [0, 0, 0];
  let t = 0;
  for (let k = 0; k < dimKeluar[2]; k++) {
    for (let j = 0; j < dimKeluar[1]; j++) {
      for (let i = 0; i < dimKeluar[0]; i++) {
        const o = [i, j, k];
        for (let p = 0; p < 3; p++) {
          const sumbuAsal = perm[p];
          idxAsal[sumbuAsal] = trans[sumbuAsal][1] === -1
            ? dim[sumbuAsal] - 1 - o[p]
            : o[p];
        }
        keluar[t++] = data[idxAsal[0] + nx * idxAsal[1] + nxy * idxAsal[2]];
      }
    }
  }
  return { data: keluar, dim: dimKeluar, perm };
}

/** Balikkan transformasi orientasi (untuk mengembalikan label ke ruang asal). */
export function balikkanOrientasi(data, dim, trans, Keluaran = Uint8Array) {
  const balik = [[0, 1], [0, 1], [0, 1]];
  for (let a = 0; a < 3; a++) {
    balik[trans[a][0]] = [a, trans[a][1]];
  }
  return terapkanOrientasi(data, dim, balik, Keluaran);
}

/* ------------------------------------------------------------------ */
/* Normalisasi intensitas                                              */
/* ------------------------------------------------------------------ */

/**
 * Persentil dengan interpolasi linear, sama dengan numpy.percentile bawaan.
 * `terurut` harus sudah terurut menaik.
 */
export function persentil(terurut, q) {
  const n = terurut.length;
  if (n === 0) return 0;
  if (n === 1) return terurut[0];
  const pos = (q / 100) * (n - 1);
  const bawah = Math.floor(pos);
  const atas = Math.ceil(pos);
  if (bawah === atas) return terurut[bawah];
  const pecahan = pos - bawah;
  return terurut[bawah] + pecahan * (terurut[atas] - terurut[bawah]);
}

/**
 * Normalisasi per volume: klip persentil 0,5 dan 99,5 lalu z-score.
 * Mengubah `data` di tempat dan mengembalikan statistiknya.
 */
export function normalisasiPerVolume(data) {
  const terurut = Float32Array.from(data).sort();
  const pLow = persentil(terurut, 0.5);
  const pHigh = persentil(terurut, 99.5);

  let jumlah = 0;
  for (let i = 0; i < data.length; i++) {
    const v = data[i] < pLow ? pLow : (data[i] > pHigh ? pHigh : data[i]);
    data[i] = v;
    jumlah += v;
  }
  const rerata = jumlah / data.length;

  let ragam = 0;
  for (let i = 0; i < data.length; i++) {
    const d = data[i] - rerata;
    ragam += d * d;
  }
  const simpangan = Math.sqrt(ragam / data.length);

  const pembagi = simpangan + 1e-8;
  let terkecil = Infinity;
  for (let i = 0; i < data.length; i++) {
    data[i] = (data[i] - rerata) / pembagi;
    if (data[i] < terkecil) terkecil = data[i];
  }

  return { pLow, pHigh, rerata, simpangan, terkecil };
}

/* ------------------------------------------------------------------ */
/* Pemotongan dan pelapisan di bidang irisan                           */
/* ------------------------------------------------------------------ */

/** Hitung rencana potong atau lapis satu sumbu, terpusat. */
export function rencanaSumbu(asal, target) {
  if (asal === target) return { op: 'none', asal, target, mulai: 0 };
  if (asal < target) {
    return { op: 'pad', asal, target, mulai: Math.floor((target - asal) / 2) };
  }
  return { op: 'crop', asal, target, mulai: Math.floor((asal - target) / 2) };
}

/**
 * Terapkan rencana potong/lapis pada volume (H, W, D).
 * Keluarannya bertata letak irisan, yaitu indeks = d * (th * tw) + h * tw + w,
 * sehingga tiap irisan sudah siap dipakai sebagai masukan (1, 1, th, tw).
 */
export function potongLapisKeIrisan(data, dim, rh, rw, nilaiLapis) {
  const [nx, ny, nz] = dim;
  const th = rh.target;
  const tw = rw.target;
  const nxy = nx * ny;
  const keluar = new Float32Array(th * tw * nz);
  keluar.fill(nilaiLapis);

  // Jangkauan keluaran yang benar-benar terisi data asal.
  const h0 = rh.op === 'pad' ? rh.mulai : 0;
  const hN = rh.op === 'pad' ? rh.asal : th;
  const w0 = rw.op === 'pad' ? rw.mulai : 0;
  const wN = rw.op === 'pad' ? rw.asal : tw;
  const hAsal0 = rh.op === 'crop' ? rh.mulai : 0;
  const wAsal0 = rw.op === 'crop' ? rw.mulai : 0;

  for (let d = 0; d < nz; d++) {
    const basisKeluar = d * th * tw;
    const basisAsal = nxy * d;
    for (let h = 0; h < hN; h++) {
      const barisKeluar = basisKeluar + (h0 + h) * tw;
      const iAsal = hAsal0 + h;
      for (let w = 0; w < wN; w++) {
        keluar[barisKeluar + w0 + w] =
          data[iAsal + nx * (wAsal0 + w) + basisAsal];
      }
    }
  }
  return keluar;
}

/**
 * Balikkan potong/lapis atas volume label bertata letak irisan, kembali ke
 * ukuran asal dengan tata letak kolom.
 */
export function balikkanPotongLapis(label, dimAsal, rh, rw) {
  const [nx, ny, nz] = dimAsal;
  const th = rh.target;
  const tw = rw.target;
  const nxy = nx * ny;
  const keluar = new Uint8Array(nx * ny * nz);

  const h0 = rh.op === 'pad' ? rh.mulai : 0;
  const hN = rh.op === 'pad' ? rh.asal : th;
  const w0 = rw.op === 'pad' ? rw.mulai : 0;
  const wN = rw.op === 'pad' ? rw.asal : tw;
  const hAsal0 = rh.op === 'crop' ? rh.mulai : 0;
  const wAsal0 = rw.op === 'crop' ? rw.mulai : 0;

  for (let d = 0; d < nz; d++) {
    const basisLabel = d * th * tw;
    const basisKeluar = nxy * d;
    for (let h = 0; h < hN; h++) {
      const barisLabel = basisLabel + (h0 + h) * tw;
      const iAsal = hAsal0 + h;
      for (let w = 0; w < wN; w++) {
        keluar[iAsal + nx * (wAsal0 + w) + basisKeluar] =
          label[barisLabel + w0 + w];
      }
    }
  }
  return keluar;
}

/* ------------------------------------------------------------------ */
/* Pipeline                                                            */
/* ------------------------------------------------------------------ */

/**
 * Jalankan seluruh prapemrosesan atas satu volume hasil bacaNifti.
 *
 * @returns {object} volume siap inferensi beserta keterangan untuk
 *                   mengembalikan hasilnya ke ruang asal
 */
export function praproses(nii, target = UKURAN_TARGET) {
  const ornt = orientasiMasukan(nii.affine);
  const trans = transformasiKeRAS(ornt);
  const ras = terapkanOrientasi(nii.data, nii.dim, trans, Float32Array);

  const stat = normalisasiPerVolume(ras.data);

  const rh = rencanaSumbu(ras.dim[0], target);
  const rw = rencanaSumbu(ras.dim[1], target);
  const irisan = potongLapisKeIrisan(ras.data, ras.dim, rh, rw, stat.terkecil);

  // Jarak antar voxel setelah penyusunan ulang orientasi.
  const voxelRAS = [0, 0, 0];
  for (let a = 0; a < 3; a++) voxelRAS[trans[a][0]] = nii.voxel[a];

  return {
    irisan,                       // Float32Array, tata letak irisan
    tinggi: target,
    lebar: target,
    nIrisan: ras.dim[2],
    dimRAS: ras.dim,
    voxelRAS,
    trans,
    rencanaH: rh,
    rencanaW: rw,
    stat,
    kodeOrientasi: kodeAxcodes(ornt),
  };
}

/** Kembalikan label hasil inferensi ke orientasi dan ukuran berkas asal. */
export function balikkanKeAsal(label, pra, dimAsal) {
  const diRAS = balikkanPotongLapis(label, pra.dimRAS, pra.rencanaH,
                                    pra.rencanaW);
  const asal = balikkanOrientasi(diRAS, pra.dimRAS, pra.trans, Uint8Array);
  if (asal.dim[0] !== dimAsal[0] || asal.dim[1] !== dimAsal[1]
      || asal.dim[2] !== dimAsal[2]) {
    throw new Error('Ukuran hasil pembalikan tidak sama dengan berkas asal.');
  }
  return asal.data;
}

/** Ambil satu irisan sebagai Float32Array (tinggi x lebar), tata letak baris. */
export function ambilIrisan(pra, d) {
  const n = pra.tinggi * pra.lebar;
  return pra.irisan.subarray(d * n, (d + 1) * n);
}

function kodeAxcodes(ornt) {
  const huruf = [['R', 'L'], ['A', 'P'], ['S', 'I']];
  return ornt.map(([sumbu, tanda]) => huruf[sumbu][tanda === 1 ? 0 : 1])
    .join('');
}
