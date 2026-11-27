/**
 * Pembentuk permukaan dari volume label.
 *
 * Meshing tidak dikerjakan langsung pada kisi voxel asli. Jarak voxel data
 * ini sangat tidak seragam, yaitu sekitar 0,47 mm di dalam bidang irisan
 * tetapi 3,15 mm antar irisan, sehingga permukaan yang dibentuk langsung dari
 * label biner akan tampak bertingkat seperti undakan. Karena itu label lebih
 * dahulu diubah menjadi medan keterisian bernilai pecahan, dicuplik ulang ke
 * kisi yang hampir seragam dengan interpolasi trilinear, lalu dihaluskan.
 * Permukaannya kemudian diambil pada aras 0,5 dengan metode surface nets,
 * dan titik potong rusuknya dihitung dengan interpolasi, bukan dipatok di
 * tengah rusuk.
 *
 * Penghalusan ini hanya memengaruhi tampilan. Volume zona tetap dihitung
 * dari label asli pada ruang voxel berkas masukan.
 *
 * Volume masukan bertata letak kolom, yaitu indeks = i + nx * (j + ny * k).
 */

const ARAS = 0.5;

// Sudut kubus: indeks = x + 2y + 4z
const SUDUT = [
  [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
  [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
];

// Dua belas rusuk sebagai pasangan indeks sudut.
const RUSUK = [
  [0, 1], [2, 3], [4, 5], [6, 7],   // sejajar sumbu x
  [0, 2], [1, 3], [4, 6], [5, 7],   // sejajar sumbu y
  [0, 4], [1, 5], [2, 6], [3, 7],   // sejajar sumbu z
];

/* ------------------------------------------------------------------ */
/* Kisi cuplikan ulang                                                 */
/* ------------------------------------------------------------------ */

/**
 * Tentukan kisi hampir seragam yang akan dipakai untuk meshing.
 * Jarak kisinya dipilih dari anggaran jumlah sel, supaya volume besar tidak
 * membuat peramban tersendat.
 */
export function siapkanKisi(dim, voxel, anggaran = 700000) {
  const panjang = [dim[0] * voxel[0], dim[1] * voxel[1], dim[2] * voxel[2]];
  const isi = panjang[0] * panjang[1] * panjang[2];
  let jarak = Math.cbrt(Math.max(isi, 1) / anggaran);
  jarak = Math.min(Math.max(jarak, 0.45), 2.5);

  const ukuran = panjang.map((p) => Math.max(3, Math.ceil(p / jarak) + 1));
  return { dim: ukuran, jarak: [jarak, jarak, jarak] };
}

/**
 * Bangun medan keterisian satu kelas pada kisi cuplikan ulang.
 * Nilai 1 berarti sepenuhnya di dalam zona, 0 sepenuhnya di luar.
 */
export function medanKelas(label, dim, voxel, kelas, kisi) {
  const [nx, ny, nz] = dim;
  const nxy = nx * ny;
  const [mx, my, mz] = kisi.dim;
  const medan = new Float32Array(mx * my * mz);

  const di = (i, j, k) => (label[i + nx * j + nxy * k] === kelas ? 1 : 0);

  for (let k = 0; k < mz; k++) {
    const w = (k * kisi.jarak[2]) / voxel[2];
    const w0 = Math.floor(w);
    const fw = w - w0;
    const wa = Math.min(Math.max(w0, 0), nz - 1);
    const wb = Math.min(Math.max(w0 + 1, 0), nz - 1);

    for (let j = 0; j < my; j++) {
      const v = (j * kisi.jarak[1]) / voxel[1];
      const v0 = Math.floor(v);
      const fv = v - v0;
      const va = Math.min(Math.max(v0, 0), ny - 1);
      const vb = Math.min(Math.max(v0 + 1, 0), ny - 1);

      const dasar = mx * (j + my * k);
      for (let i = 0; i < mx; i++) {
        const u = (i * kisi.jarak[0]) / voxel[0];
        const u0 = Math.floor(u);
        const fu = u - u0;
        const ua = Math.min(Math.max(u0, 0), nx - 1);
        const ub = Math.min(Math.max(u0 + 1, 0), nx - 1);

        const c00 = di(ua, va, wa) * (1 - fu) + di(ub, va, wa) * fu;
        const c10 = di(ua, vb, wa) * (1 - fu) + di(ub, vb, wa) * fu;
        const c01 = di(ua, va, wb) * (1 - fu) + di(ub, va, wb) * fu;
        const c11 = di(ua, vb, wb) * (1 - fu) + di(ub, vb, wb) * fu;

        const c0 = c00 * (1 - fv) + c10 * fv;
        const c1 = c01 * (1 - fv) + c11 * fv;
        medan[dasar + i] = c0 * (1 - fw) + c1 * fw;
      }
    }
  }
  return medan;
}

/** Penghalusan medan dengan inti 1-2-1 terpisah per sumbu. */
export function haluskanMedan(medan, dim, putaran = 2) {
  const [mx, my, mz] = dim;
  let a = medan;
  let b = new Float32Array(medan.length);

  const lintas = (sumbu, masuk, keluar) => {
    const langkah = sumbu === 0 ? 1 : (sumbu === 1 ? mx : mx * my);
    const batas = dim[sumbu];
    for (let k = 0; k < mz; k++) {
      for (let j = 0; j < my; j++) {
        for (let i = 0; i < mx; i++) {
          const t = i + mx * (j + my * k);
          const p = [i, j, k][sumbu];
          const kiri = p > 0 ? masuk[t - langkah] : masuk[t];
          const kanan = p < batas - 1 ? masuk[t + langkah] : masuk[t];
          keluar[t] = 0.25 * kiri + 0.5 * masuk[t] + 0.25 * kanan;
        }
      }
    }
  };

  for (let p = 0; p < putaran; p++) {
    for (let s = 0; s < 3; s++) {
      lintas(s, a, b);
      const tukar = a; a = b; b = tukar;
    }
  }
  return a;
}

/* ------------------------------------------------------------------ */
/* Surface nets pada medan pecahan                                     */
/* ------------------------------------------------------------------ */

/**
 * Bentuk permukaan aras 0,5 dari medan keterisian.
 *
 * @param {Float32Array} medan nilai pecahan, tata letak kolom
 * @param {number[]} dim ukuran kisi medan
 * @param {number[]} jarak jarak kisi dalam mm
 */
export function bangunPermukaan(medan, dim, jarak) {
  const [nx, ny, nz] = dim;
  const nxy = nx * ny;
  const nilai = (i, j, k) => medan[i + nx * j + nxy * k];

  const selX = nx - 1;
  const selY = ny - 1;
  const selZ = nz - 1;
  const kosong = {
    posisi: new Float32Array(0), indeks: new Uint32Array(0),
    normal: new Float32Array(0),
  };
  if (selX < 1 || selY < 1 || selZ < 1) return kosong;

  const titikSel = new Int32Array(selX * selY * selZ).fill(-1);
  const posisi = [];
  const s = new Float32Array(8);

  for (let k = 0; k < selZ; k++) {
    for (let j = 0; j < selY; j++) {
      for (let i = 0; i < selX; i++) {
        let nDalam = 0;
        for (let c = 0; c < 8; c++) {
          const [dx, dy, dz] = SUDUT[c];
          s[c] = nilai(i + dx, j + dy, k + dz);
          if (s[c] >= ARAS) nDalam++;
        }
        if (nDalam === 0 || nDalam === 8) continue;

        let sx = 0, sy = 0, sz = 0, n = 0;
        for (let e = 0; e < 12; e++) {
          const a = RUSUK[e][0];
          const b = RUSUK[e][1];
          const va = s[a];
          const vb = s[b];
          if ((va >= ARAS) === (vb >= ARAS)) continue;

          // Titik potong dihitung dengan interpolasi, sehingga permukaannya
          // tidak terpaku pada tengah rusuk.
          const beda = vb - va;
          let t = Math.abs(beda) < 1e-9 ? 0.5 : (ARAS - va) / beda;
          t = Math.min(Math.max(t, 0), 1);

          sx += SUDUT[a][0] + (SUDUT[b][0] - SUDUT[a][0]) * t;
          sy += SUDUT[a][1] + (SUDUT[b][1] - SUDUT[a][1]) * t;
          sz += SUDUT[a][2] + (SUDUT[b][2] - SUDUT[a][2]) * t;
          n++;
        }
        if (n === 0) continue;

        titikSel[i + selX * (j + selY * k)] = posisi.length / 3;
        posisi.push(
          (i + sx / n) * jarak[0],
          (j + sy / n) * jarak[1],
          (k + sz / n) * jarak[2]
        );
      }
    }
  }

  if (posisi.length === 0) return kosong;

  const indeks = [];
  const ambil = (i, j, k) => titikSel[i + selX * (j + selY * k)];
  const segiEmpat = (a, b, c, d, balik) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (balik) indeks.push(a, c, b, a, d, c);
    else indeks.push(a, b, c, a, c, d);
  };

  for (let k = 0; k < selZ; k++) {
    for (let j = 0; j < selY; j++) {
      for (let i = 0; i < selX; i++) {
        const d0 = nilai(i, j, k) >= ARAS;

        if (j > 0 && k > 0 && d0 !== (nilai(i + 1, j, k) >= ARAS)) {
          segiEmpat(ambil(i, j, k), ambil(i, j - 1, k),
                    ambil(i, j - 1, k - 1), ambil(i, j, k - 1), !d0);
        }
        if (i > 0 && k > 0 && d0 !== (nilai(i, j + 1, k) >= ARAS)) {
          segiEmpat(ambil(i, j, k), ambil(i, j, k - 1),
                    ambil(i - 1, j, k - 1), ambil(i - 1, j, k), !d0);
        }
        if (i > 0 && j > 0 && d0 !== (nilai(i, j, k + 1) >= ARAS)) {
          segiEmpat(ambil(i, j, k), ambil(i - 1, j, k),
                    ambil(i - 1, j - 1, k), ambil(i, j - 1, k), !d0);
        }
      }
    }
  }

  const pos = new Float32Array(posisi);
  const idx = new Uint32Array(indeks);
  return { posisi: pos, indeks: idx, normal: hitungNormal(pos, idx) };
}

/** Normal titik dari rerata normal segitiga yang memakainya. */
export function hitungNormal(posisi, indeks) {
  const normal = new Float32Array(posisi.length);
  for (let t = 0; t < indeks.length; t += 3) {
    const a = indeks[t] * 3;
    const b = indeks[t + 1] * 3;
    const c = indeks[t + 2] * 3;

    const ux = posisi[b] - posisi[a];
    const uy = posisi[b + 1] - posisi[a + 1];
    const uz = posisi[b + 2] - posisi[a + 2];
    const vx = posisi[c] - posisi[a];
    const vy = posisi[c + 1] - posisi[a + 1];
    const vz = posisi[c + 2] - posisi[a + 2];

    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;

    for (const o of [a, b, c]) {
      normal[o] += nx;
      normal[o + 1] += ny;
      normal[o + 2] += nz;
    }
  }
  for (let i = 0; i < normal.length; i += 3) {
    const p = Math.hypot(normal[i], normal[i + 1], normal[i + 2]) || 1;
    normal[i] /= p;
    normal[i + 1] /= p;
    normal[i + 2] /= p;
  }
  return normal;
}

/** Penghalusan posisi titik dengan rerata tetangga pada jaring. */
export function perhalus(posisi, indeks, putaran = 2, bobot = 0.5) {
  const n = posisi.length / 3;
  if (n === 0) return { posisi, normal: new Float32Array(0) };

  // Daftar tetangga disimpan sebagai larik rata supaya tidak membuat
  // ratusan ribu objek Set pada jaring besar.
  const derajat = new Uint8Array(n);
  for (let t = 0; t < indeks.length; t += 3) {
    derajat[indeks[t]] += 2;
    derajat[indeks[t + 1]] += 2;
    derajat[indeks[t + 2]] += 2;
  }
  const mulai = new Uint32Array(n + 1);
  for (let v = 0; v < n; v++) mulai[v + 1] = mulai[v] + derajat[v];
  const isi = new Uint32Array(mulai[n]);
  const isian = mulai.slice(0, n);
  const tambah = (a, b) => { isi[isian[a]++] = b; };
  for (let t = 0; t < indeks.length; t += 3) {
    const a = indeks[t], b = indeks[t + 1], c = indeks[t + 2];
    tambah(a, b); tambah(a, c);
    tambah(b, a); tambah(b, c);
    tambah(c, a); tambah(c, b);
  }

  let kini = posisi;
  for (let p = 0; p < putaran; p++) {
    const lanjut = new Float32Array(kini.length);
    for (let v = 0; v < n; v++) {
      const a = mulai[v];
      const z = mulai[v + 1];
      if (z === a) {
        lanjut[v * 3] = kini[v * 3];
        lanjut[v * 3 + 1] = kini[v * 3 + 1];
        lanjut[v * 3 + 2] = kini[v * 3 + 2];
        continue;
      }
      let sx = 0, sy = 0, sz = 0;
      for (let q = a; q < z; q++) {
        const u = isi[q] * 3;
        sx += kini[u]; sy += kini[u + 1]; sz += kini[u + 2];
      }
      const m = z - a;
      lanjut[v * 3] = kini[v * 3] + bobot * (sx / m - kini[v * 3]);
      lanjut[v * 3 + 1] = kini[v * 3 + 1] + bobot * (sy / m - kini[v * 3 + 1]);
      lanjut[v * 3 + 2] = kini[v * 3 + 2] + bobot * (sz / m - kini[v * 3 + 2]);
    }
    kini = lanjut;
  }
  return { posisi: kini, normal: hitungNormal(kini, indeks) };
}

/* ------------------------------------------------------------------ */
/* Pemangkasan volume                                                  */
/* ------------------------------------------------------------------ */

/** Kotak pembatas label bukan-latar, dengan marjin. */
export function kotakPembatas(label, dim, marjin = 4) {
  const [nx, ny, nz] = dim;
  const nxy = nx * ny;
  let i0 = nx, i1 = -1, j0 = ny, j1 = -1, k0 = nz, k1 = -1;

  for (let k = 0; k < nz; k++) {
    for (let j = 0; j < ny; j++) {
      const baris = nx * j + nxy * k;
      for (let i = 0; i < nx; i++) {
        if (label[baris + i] !== 0) {
          if (i < i0) i0 = i;
          if (i > i1) i1 = i;
          if (j < j0) j0 = j;
          if (j > j1) j1 = j;
          if (k < k0) k0 = k;
          if (k > k1) k1 = k;
        }
      }
    }
  }
  if (i1 < 0) return null;

  return {
    i0: Math.max(0, i0 - marjin), i1: Math.min(nx - 1, i1 + marjin),
    j0: Math.max(0, j0 - marjin), j1: Math.min(ny - 1, j1 + marjin),
    k0: Math.max(0, k0 - marjin), k1: Math.min(nz - 1, k1 + marjin),
  };
}

/** Potong volume label mengikuti kotak pembatas. */
export function potongVolume(label, dim, kotak) {
  const [nx, ny] = dim;
  const nxy = nx * ny;
  const mx = kotak.i1 - kotak.i0 + 1;
  const my = kotak.j1 - kotak.j0 + 1;
  const mz = kotak.k1 - kotak.k0 + 1;
  const keluar = new Uint8Array(mx * my * mz);

  for (let k = 0; k < mz; k++) {
    for (let j = 0; j < my; j++) {
      const dari = kotak.i0 + nx * (kotak.j0 + j) + nxy * (kotak.k0 + k);
      keluar.set(label.subarray(dari, dari + mx), mx * (j + my * k));
    }
  }
  return { label: keluar, dim: [mx, my, mz] };
}
