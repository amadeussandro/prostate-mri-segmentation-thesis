/**
 * Perbandingan hasil model terhadap anotasi pembaca ahli.
 *
 * Metrik dihitung pada ruang voxel berkas asal, yaitu ruang yang sama dengan
 * tempat angka pada skripsi dilaporkan. Peraga ini tidak memiliki jawaban
 * yang benar; berkas rujukan harus disediakan pengguna, dan apa pun yang
 * diunggah diperlakukan sebagai rujukan apa adanya.
 */

const WARNA = {
  sepakat: [47, 158, 110],
  model: [192, 86, 43],
  acuan: [59, 110, 165],
};

/**
 * Dice dan IoU satu kelas antara dua volume label.
 * Mengembalikan null bila kelas itu tidak ada pada keduanya, sebab pada
 * keadaan itu Dice tidak terdefinisi.
 */
export function ukurKelas(a, b, kelas) {
  let na = 0, nb = 0, irisan = 0;
  for (let i = 0; i < a.length; i++) {
    const pa = a[i] === kelas;
    const pb = b[i] === kelas;
    if (pa) na++;
    if (pb) nb++;
    if (pa && pb) irisan++;
  }
  if (na + nb === 0) return null;
  const gabung = na + nb - irisan;
  return {
    dice: (2 * irisan) / (na + nb),
    iou: gabung === 0 ? 1 : irisan / gabung,
    voxelModel: na,
    voxelAcuan: nb,
    irisan,
  };
}

/**
 * Ukur seluruh kelas sekaligus, termasuk kelenjar utuh (gabungan CG dan PZ).
 *
 * @param {Uint8Array} model label hasil model, ruang voxel asal
 * @param {Uint8Array} acuan label pembaca ahli, ruang voxel asal
 * @param {number[]} voxel jarak antar voxel dalam mm
 */
export function ukurSemua(model, acuan, voxel) {
  if (model.length !== acuan.length) {
    throw new Error(
      'Ukuran berkas anotasi tidak sama dengan citra yang disegmentasi.'
    );
  }

  const utuhModel = new Uint8Array(model.length);
  const utuhAcuan = new Uint8Array(acuan.length);
  for (let i = 0; i < model.length; i++) {
    utuhModel[i] = model[i] ? 1 : 0;
    utuhAcuan[i] = acuan[i] ? 1 : 0;
  }

  const mm3 = voxel[0] * voxel[1] * voxel[2];
  const cg = ukurKelas(model, acuan, 1);
  const pz = ukurKelas(model, acuan, 2);
  const utuh = ukurKelas(utuhModel, utuhAcuan, 1);

  const makro = (cg && pz) ? (cg.dice + pz.dice) / 2 : null;

  return {
    cg, pz, utuh, makro,
    volume: {
      cgModel: cg ? (cg.voxelModel * mm3) / 1000 : 0,
      cgAcuan: cg ? (cg.voxelAcuan * mm3) / 1000 : 0,
      pzModel: pz ? (pz.voxelModel * mm3) / 1000 : 0,
      pzAcuan: pz ? (pz.voxelAcuan * mm3) / 1000 : 0,
    },
    nilaiAsing: nilaiAsing(acuan),
  };
}

/** Nilai selain 0, 1, dan 2 pada berkas rujukan, bila ada. */
function nilaiAsing(acuan) {
  const jumpa = new Set();
  for (let i = 0; i < acuan.length; i++) {
    const v = acuan[i];
    if (v !== 0 && v !== 1 && v !== 2) jumpa.add(v);
    if (jumpa.size > 6) break;
  }
  return [...jumpa];
}

/**
 * Dice per irisan untuk grafik. Dihitung pada tata letak irisan ruang
 * praproses, supaya nomor irisannya sejalan dengan penggeser tampilan.
 */
export function dicePerIrisan(model, acuan, bidang, nIrisan, kelas) {
  const hasil = [];
  for (let d = 0; d < nIrisan; d++) {
    const o = d * bidang;
    let na = 0, nb = 0, ir = 0;
    for (let i = 0; i < bidang; i++) {
      const pa = model[o + i] === kelas;
      const pb = acuan[o + i] === kelas;
      if (pa) na++;
      if (pb) nb++;
      if (pa && pb) ir++;
    }
    hasil.push(na + nb === 0 ? null : (2 * ir) / (na + nb));
  }
  return hasil;
}

/* ------------------------------------------------------------------ */
/* Tampilan                                                            */
/* ------------------------------------------------------------------ */

/**
 * Gambar peta kesepakatan satu irisan: hijau bila keduanya sepakat,
 * jingga bila hanya model, biru bila hanya pakar.
 */
export function gambarKesepakatan(ctx, gambar, pra, model, acuan, d,
                                  wilayah, jendela) {
  const { h0, hN, w0, wN } = wilayah;
  const bidang = pra.tinggi * pra.lebar;
  const dasar = d * bidang;
  const px = gambar.data;

  let t = 0;
  for (let h = 0; h < hN; h++) {
    const baris = dasar + (h0 + h) * pra.lebar + w0;
    for (let w = 0; w < wN; w++) {
      const v = pra.irisan[baris + w];
      let abu = ((v - jendela.bawah) / jendela.lebar) * 255;
      abu = abu < 0 ? 0 : (abu > 255 ? 255 : abu);

      const km = model[baris + w];
      const ka = acuan[baris + w];
      let r = abu, g = abu, b = abu;

      if (km !== 0 || ka !== 0) {
        let c = null;
        let alfa = 0.52;
        if (km !== 0 && ka !== 0 && km === ka) c = WARNA.sepakat;
        else if (km !== 0 && ka === 0) c = WARNA.model;
        else if (km === 0 && ka !== 0) c = WARNA.acuan;
        else { c = [150, 150, 150]; alfa = 0.45; }  // keduanya ada, beda zona
        r = abu * (1 - alfa) + c[0] * alfa;
        g = abu * (1 - alfa) + c[1] * alfa;
        b = abu * (1 - alfa) + c[2] * alfa;
      }
      px[t++] = r; px[t++] = g; px[t++] = b; px[t++] = 255;
    }
  }
  ctx.putImageData(gambar, 0, 0);
}

/** Grafik batang Dice per irisan untuk kedua zona. */
export function gambarGrafik(kanvas, deretCG, deretPZ) {
  const ctx = kanvas.getContext('2d');
  const L = kanvas.width;
  const T = kanvas.height;
  const kiri = 46, kanan = 14, atas = 18, bawah = 34;
  const lebar = L - kiri - kanan;
  const tinggi = T - atas - bawah;
  const n = deretCG.length;

  ctx.clearRect(0, 0, L, T);
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, L, T);

  // sumbu dan garis bantu
  ctx.strokeStyle = '#e4e8ef';
  ctx.fillStyle = '#8793a3';
  ctx.font = '12px ui-monospace, Menlo, Consolas, monospace';
  ctx.lineWidth = 1;
  for (let v = 0; v <= 1.0001; v += 0.25) {
    const y = atas + tinggi * (1 - v);
    ctx.beginPath();
    ctx.moveTo(kiri, y);
    ctx.lineTo(L - kanan, y);
    ctx.stroke();
    ctx.textAlign = 'right';
    ctx.fillText(v.toFixed(2).replace('.', ','), kiri - 8, y + 4);
  }

  const lebarSlot = lebar / Math.max(n, 1);
  const lebarBatang = Math.max(2, Math.min(11, lebarSlot / 2 - 1.5));

  const batang = (deret, warna, geser) => {
    ctx.fillStyle = warna;
    for (let d = 0; d < n; d++) {
      const v = deret[d];
      if (v === null) continue;
      const x = kiri + d * lebarSlot + lebarSlot / 2 + geser;
      const t = tinggi * v;
      ctx.fillRect(x - lebarBatang / 2, atas + tinggi - t, lebarBatang, t);
    }
  };
  batang(deretCG, '#c0562b', -lebarBatang / 2 - 1);
  batang(deretPZ, '#3b6ea5', lebarBatang / 2 + 1);

  // sumbu nomor irisan
  ctx.fillStyle = '#8793a3';
  ctx.textAlign = 'center';
  const langkah = Math.max(1, Math.round(n / 10));
  for (let d = 0; d < n; d += langkah) {
    ctx.fillText(String(d + 1), kiri + d * lebarSlot + lebarSlot / 2,
                 T - 14);
  }
  ctx.textAlign = 'left';
  ctx.fillText('irisan', kiri, T - 2);
}
