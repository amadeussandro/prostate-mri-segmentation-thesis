/**
 * Pembaca berkas NIfTI-1 dan NIfTI-2 sederhana.
 *
 * Hanya bagian yang dipakai jalur segmentasi ini yang dibaca, yaitu ukuran
 * matriks, tipe data, jarak antar voxel, faktor skala intensitas, dan matriks
 * affine. Berkas berkompresi gzip dikenali dari dua bita pertamanya dan
 * dibuka memakai DecompressionStream bawaan peramban, sehingga tidak ada
 * pustaka luar yang perlu diunduh.
 *
 * Data dikembalikan sebagai Float32Array satu dimensi dengan tata letak
 * kolom, yaitu indeks = i + nx * (j + ny * k), sama seperti urutan
 * penyimpanan NIfTI itu sendiri.
 */

const TIPE = {
  2:   { nama: 'uint8',   bita: 1, baca: (dv, o, le) => dv.getUint8(o) },
  4:   { nama: 'int16',   bita: 2, baca: (dv, o, le) => dv.getInt16(o, le) },
  8:   { nama: 'int32',   bita: 4, baca: (dv, o, le) => dv.getInt32(o, le) },
  16:  { nama: 'float32', bita: 4, baca: (dv, o, le) => dv.getFloat32(o, le) },
  64:  { nama: 'float64', bita: 8, baca: (dv, o, le) => dv.getFloat64(o, le) },
  256: { nama: 'int8',    bita: 1, baca: (dv, o, le) => dv.getInt8(o) },
  512: { nama: 'uint16',  bita: 2, baca: (dv, o, le) => dv.getUint16(o, le) },
  768: { nama: 'uint32',  bita: 4, baca: (dv, o, le) => dv.getUint32(o, le) },
};

/** Buka gzip bila perlu. Mengembalikan ArrayBuffer mentah. */
export async function bukaGzip(buffer) {
  const b = new Uint8Array(buffer);
  if (b.length < 2 || b[0] !== 0x1f || b[1] !== 0x8b) return buffer;

  if (typeof DecompressionStream !== 'function') {
    throw new Error(
      'Peramban ini tidak mendukung DecompressionStream, sehingga berkas ' +
      '.nii.gz tidak dapat dibuka. Coba Chrome, Edge, atau Firefox versi baru.'
    );
  }

  const aliran = new Blob([buffer]).stream()
    .pipeThrough(new DecompressionStream('gzip'));
  return await new Response(aliran).arrayBuffer();
}

/** Kuaternion NIfTI menjadi matriks rotasi 3x3 (baris-utama). */
function kuaternionKeRotasi(b, c, d) {
  const sisa = 1.0 - (b * b + c * c + d * d);
  const a = sisa > 1e-7 ? Math.sqrt(sisa) : 0.0;
  return [
    [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
    [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
    [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - b * b - c * c],
  ];
}

/**
 * Baca satu berkas NIfTI.
 *
 * @param {ArrayBuffer} bufferMentah isi berkas, boleh masih ter-gzip
 * @returns {Promise<object>} { dim, voxel, affine, data, tipe, ... }
 */
export async function bacaNifti(bufferMentah) {
  const buf = await bukaGzip(bufferMentah);
  if (buf.byteLength < 352) {
    throw new Error('Berkas terlalu pendek untuk sebuah NIfTI.');
  }
  const dv = new DataView(buf);

  // Endianness ditentukan dari sizeof_hdr: 348 (NIfTI-1) atau 540 (NIfTI-2).
  let le = true;
  let ukuranHdr = dv.getInt32(0, true);
  let versi = 1;
  if (ukuranHdr === 348) {
    le = true;
  } else if (dv.getInt32(0, false) === 348) {
    le = false;
  } else if (ukuranHdr === 540) {
    le = true; versi = 2;
  } else if (dv.getInt32(0, false) === 540) {
    le = false; versi = 2;
  } else {
    throw new Error(
      'Berkas ini bukan NIfTI yang dikenali. Pastikan yang diunggah adalah ' +
      'citra T2-weighted berformat .nii atau .nii.gz.'
    );
  }

  const h = versi === 1
    ? bacaKepala1(dv, le)
    : bacaKepala2(dv, le);

  const [nx, ny, nz] = h.dim;
  if (!(nx > 0 && ny > 0 && nz > 0)) {
    throw new Error('Ukuran matriks pada kepala NIfTI tidak masuk akal.');
  }

  const t = TIPE[h.datatype];
  if (!t) {
    throw new Error('Tipe data NIfTI ' + h.datatype + ' belum didukung.');
  }

  const jum = nx * ny * nz;
  const perlu = h.voxOffset + jum * t.bita;
  if (buf.byteLength < perlu) {
    throw new Error(
      'Isi berkas lebih pendek daripada yang dinyatakan kepalanya ' +
      '(' + buf.byteLength + ' bita, butuh ' + Math.ceil(perlu) + ').'
    );
  }

  // Pembacaan voxel, sekaligus menerapkan skala intensitas bila ada.
  const pakaiSkala = h.sclSlope !== 0 && !(h.sclSlope === 1 && h.sclInter === 0)
    && Number.isFinite(h.sclSlope);
  const data = new Float32Array(jum);
  let o = h.voxOffset;
  for (let i = 0; i < jum; i++) {
    data[i] = t.baca(dv, o, le);
    o += t.bita;
  }
  if (pakaiSkala) {
    for (let i = 0; i < jum; i++) data[i] = data[i] * h.sclSlope + h.sclInter;
  }

  return {
    dim: [nx, ny, nz],
    voxel: [Math.abs(h.pixdim[1]), Math.abs(h.pixdim[2]),
            Math.abs(h.pixdim[3])],
    affine: h.affine,
    data,
    tipeAsli: t.nama,
    nSlice: nz,
    versi,
  };
}

function bacaKepala1(dv, le) {
  const dim = [dv.getInt16(42, le), dv.getInt16(44, le), dv.getInt16(46, le)];
  const pixdim = [];
  for (let i = 0; i < 8; i++) pixdim.push(dv.getFloat32(76 + i * 4, le));

  const h = {
    dim,
    pixdim,
    datatype: dv.getInt16(70, le),
    voxOffset: Math.max(352, Math.round(dv.getFloat32(108, le))),
    sclSlope: dv.getFloat32(112, le),
    sclInter: dv.getFloat32(116, le),
    qformCode: dv.getInt16(252, le),
    sformCode: dv.getInt16(254, le),
    quatern: [dv.getFloat32(256, le), dv.getFloat32(260, le),
              dv.getFloat32(264, le)],
    qoffset: [dv.getFloat32(268, le), dv.getFloat32(272, le),
              dv.getFloat32(276, le)],
    srow: [
      [dv.getFloat32(280, le), dv.getFloat32(284, le),
       dv.getFloat32(288, le), dv.getFloat32(292, le)],
      [dv.getFloat32(296, le), dv.getFloat32(300, le),
       dv.getFloat32(304, le), dv.getFloat32(308, le)],
      [dv.getFloat32(312, le), dv.getFloat32(316, le),
       dv.getFloat32(320, le), dv.getFloat32(324, le)],
    ],
  };
  h.affine = susunAffine(h);
  return h;
}

function bacaKepala2(dv, le) {
  const g = (o) => Number(dv.getBigInt64(o, le));
  const dim = [g(16 + 8), g(16 + 16), g(16 + 24)];
  const pixdim = [];
  for (let i = 0; i < 8; i++) pixdim.push(dv.getFloat64(104 + i * 8, le));

  const h = {
    dim,
    pixdim,
    datatype: dv.getInt16(12, le),
    voxOffset: Math.max(544, Number(dv.getBigInt64(168, le))),
    sclSlope: dv.getFloat64(176, le),
    sclInter: dv.getFloat64(184, le),
    qformCode: dv.getInt32(344, le),
    sformCode: dv.getInt32(348, le),
    quatern: [dv.getFloat64(352, le), dv.getFloat64(360, le),
              dv.getFloat64(368, le)],
    qoffset: [dv.getFloat64(376, le), dv.getFloat64(384, le),
              dv.getFloat64(392, le)],
    srow: [
      [dv.getFloat64(400, le), dv.getFloat64(408, le),
       dv.getFloat64(416, le), dv.getFloat64(424, le)],
      [dv.getFloat64(432, le), dv.getFloat64(440, le),
       dv.getFloat64(448, le), dv.getFloat64(456, le)],
      [dv.getFloat64(464, le), dv.getFloat64(472, le),
       dv.getFloat64(480, le), dv.getFloat64(488, le)],
    ],
  };
  h.affine = susunAffine(h);
  return h;
}

/**
 * Pilih affine mengikuti urutan yang dipakai nibabel: sform bila kodenya
 * positif, lalu qform, dan terakhir skala pixdim belaka.
 */
function susunAffine(h) {
  if (h.sformCode > 0) {
    const s = h.srow;
    return [
      [s[0][0], s[0][1], s[0][2], s[0][3]],
      [s[1][0], s[1][1], s[1][2], s[1][3]],
      [s[2][0], s[2][1], s[2][2], s[2][3]],
      [0, 0, 0, 1],
    ];
  }

  if (h.qformCode > 0) {
    const R = kuaternionKeRotasi(h.quatern[0], h.quatern[1], h.quatern[2]);
    const qfac = h.pixdim[0] < 0 ? -1 : 1;
    const d = [h.pixdim[1], h.pixdim[2], h.pixdim[3] * qfac];
    return [
      [R[0][0] * d[0], R[0][1] * d[1], R[0][2] * d[2], h.qoffset[0]],
      [R[1][0] * d[0], R[1][1] * d[1], R[1][2] * d[2], h.qoffset[1]],
      [R[2][0] * d[0], R[2][1] * d[1], R[2][2] * d[2], h.qoffset[2]],
      [0, 0, 0, 1],
    ];
  }

  return [
    [h.pixdim[1], 0, 0, 0],
    [0, h.pixdim[2], 0, 0],
    [0, 0, h.pixdim[3], 0],
    [0, 0, 0, 1],
  ];
}

/**
 * Tulis volume label menjadi berkas NIfTI-1 ter-gzip.
 *
 * @param {Uint8Array} label nilai 0, 1, atau 2 dengan tata letak kolom
 * @param {number[]} dim [nx, ny, nz]
 * @param {number[]} voxel jarak antar voxel dalam mm
 * @param {number[][]} affine matriks 4x4
 * @returns {Promise<Blob>}
 */
export async function tulisNifti(label, dim, voxel, affine) {
  const [nx, ny, nz] = dim;
  const kepala = new ArrayBuffer(352);
  const dv = new DataView(kepala);
  const le = true;

  dv.setInt32(0, 348, le);
  dv.setInt16(40, 3, le);                 // dim[0] = jumlah sumbu
  dv.setInt16(42, nx, le);
  dv.setInt16(44, ny, le);
  dv.setInt16(46, nz, le);
  for (let i = 4; i < 8; i++) dv.setInt16(40 + i * 2, 1, le);
  dv.setInt16(70, 2, le);                 // datatype uint8
  dv.setInt16(72, 8, le);                 // bitpix
  dv.setFloat32(76, 1, le);               // pixdim[0] = qfac
  dv.setFloat32(80, voxel[0], le);
  dv.setFloat32(84, voxel[1], le);
  dv.setFloat32(88, voxel[2], le);
  for (let i = 4; i < 8; i++) dv.setFloat32(76 + i * 4, 0, le);
  dv.setFloat32(108, 352, le);            // vox_offset
  dv.setFloat32(112, 1, le);              // scl_slope
  dv.setFloat32(116, 0, le);              // scl_inter
  dv.setFloat32(124, 2, le);              // cal_max
  dv.setFloat32(128, 0, le);              // cal_min
  dv.setInt8(123, 2 | (1 << 3));          // xyzt_units: mm + detik
  dv.setInt16(252, 0, le);                // qform_code = 0
  dv.setInt16(254, 1, le);                // sform_code = scanner anat

  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 4; c++) {
      dv.setFloat32(280 + r * 16 + c * 4, affine[r][c], le);
    }
  }
  const magic = new Uint8Array(kepala, 344, 4);
  magic.set([0x6e, 0x2b, 0x31, 0x00]);    // "n+1\0"

  const isi = new Uint8Array(352 + label.length);
  isi.set(new Uint8Array(kepala), 0);
  isi.set(label, 352);

  if (typeof CompressionStream === 'function') {
    const aliran = new Blob([isi]).stream()
      .pipeThrough(new CompressionStream('gzip'));
    return await new Response(aliran).blob();
  }
  return new Blob([isi], { type: 'application/octet-stream' });
}
