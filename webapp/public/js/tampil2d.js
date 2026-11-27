/**
 * Penampil irisan dua dimensi beserta lapisan zona.
 *
 * Yang digambar adalah daerah asli citra, bukan seluruh bidang 442 x 442,
 * sebab bagian pelapis di luar daerah asli bernilai tetap dan hanya akan
 * tampak sebagai bingkai kosong yang lebar.
 */

// Sama dengan warna zona pada gambar laporan.
const WARNA = {
  1: [192, 86, 43],     // central gland
  2: [59, 110, 165],    // peripheral zone
};

let ctx = null;
let kanvas = null;
let gambar = null;
let keadaan = null;

export function siapkan(elemenKanvas) {
  kanvas = elemenKanvas;
  ctx = kanvas.getContext('2d', { alpha: false });
}

/**
 * Pasang volume yang akan ditampilkan.
 *
 * @param {object} pra hasil praproses()
 * @param {Uint8Array} label volume label bertata letak irisan
 */
export function pasang(pra, label) {
  const rh = pra.rencanaH;
  const rw = pra.rencanaW;

  // Daerah pada bidang 442 x 442 yang benar-benar berisi citra asli.
  const h0 = rh.op === 'pad' ? rh.mulai : 0;
  const hN = rh.op === 'pad' ? rh.asal : rh.target;
  const w0 = rw.op === 'pad' ? rw.mulai : 0;
  const wN = rw.op === 'pad' ? rw.asal : rw.target;

  keadaan = {
    pra, label,
    h0, hN, w0, wN,
    bidang: pra.tinggi * pra.lebar,
    jendela: hitungJendela(pra, h0, hN, w0, wN),
  };

  kanvas.width = wN;
  kanvas.height = hN;
  gambar = ctx.createImageData(wN, hN);
  return { lebar: wN, tinggi: hN, nIrisan: pra.nIrisan };
}

/**
 * Rentang tampilan dari persentil 1 dan 99 supaya kontrasnya stabil.
 *
 * Yang dicuplik hanya daerah citra asli. Pada berkas 232 x 232 yang dilapis
 * ke 442 x 442, hampir tiga perempat bidangnya adalah pelapis bernilai tetap;
 * ikut menghitungnya akan menarik batas bawah jendela ke nilai pelapis dan
 * memampatkan kontras jaringan.
 */
function hitungJendela(pra, h0, hN, w0, wN) {
  const bidang = pra.tinggi * pra.lebar;
  const perIrisan = hN * wN;
  const langkah = Math.max(1,
    Math.floor((perIrisan * pra.nIrisan) / 200000));

  const cuplik = [];
  let hitung = 0;
  for (let d = 0; d < pra.nIrisan; d++) {
    const dasar = d * bidang;
    for (let h = 0; h < hN; h++) {
      const baris = dasar + (h0 + h) * pra.lebar + w0;
      for (let w = 0; w < wN; w++, hitung++) {
        if (hitung % langkah === 0) cuplik.push(pra.irisan[baris + w]);
      }
    }
  }
  cuplik.sort((a, b) => a - b);
  const amb = (q) => cuplik[Math.min(cuplik.length - 1,
    Math.max(0, Math.round((q / 100) * (cuplik.length - 1))))];
  const bawah = amb(1);
  const atas = amb(99);
  return { bawah, lebar: (atas - bawah) || 1 };
}

/**
 * Gambar satu irisan.
 *
 * @param {number} d nomor irisan
 * @param {boolean} pakaiLapis tampilkan lapisan zona
 * @param {number} alfa keburaman lapisan, 0 sampai 1
 */
export function gambarIrisan(d, pakaiLapis, alfa) {
  if (!keadaan) return;
  const { pra, label, h0, hN, w0, wN, bidang, jendela } = keadaan;
  const dasar = d * bidang;
  const px = gambar.data;

  let t = 0;
  for (let h = 0; h < hN; h++) {
    const baris = dasar + (h0 + h) * pra.lebar + w0;
    for (let w = 0; w < wN; w++) {
      const v = pra.irisan[baris + w];
      let abu = ((v - jendela.bawah) / jendela.lebar) * 255;
      abu = abu < 0 ? 0 : (abu > 255 ? 255 : abu);

      let r = abu, g = abu, b = abu;
      if (pakaiLapis && label) {
        const k = label[baris + w];
        if (k !== 0) {
          const c = WARNA[k];
          r = abu * (1 - alfa) + c[0] * alfa;
          g = abu * (1 - alfa) + c[1] * alfa;
          b = abu * (1 - alfa) + c[2] * alfa;
        }
      }
      px[t++] = r;
      px[t++] = g;
      px[t++] = b;
      px[t++] = 255;
    }
  }
  ctx.putImageData(gambar, 0, 0);
}

/** Irisan dengan luas zona terbesar, dipakai sebagai tampilan awal. */
export function irisanTerbaik() {
  if (!keadaan || !keadaan.label) return 0;
  const { label, pra, bidang } = keadaan;
  let terbaik = 0;
  let besar = -1;
  for (let d = 0; d < pra.nIrisan; d++) {
    let n = 0;
    const dasar = d * bidang;
    for (let i = 0; i < bidang; i++) if (label[dasar + i] !== 0) n++;
    if (n > besar) { besar = n; terbaik = d; }
  }
  return terbaik;
}

export function perbaruiLabel(label) {
  if (keadaan) keadaan.label = label;
}

/**
 * Keterangan wilayah dan jendela kontras yang sedang dipakai, supaya
 * tampilan pembanding memakai penyetelan yang sama persis.
 */
export function konteks() {
  if (!keadaan) return null;
  const { h0, hN, w0, wN, jendela, bidang } = keadaan;
  return { wilayah: { h0, hN, w0, wN }, jendela, bidang };
}
