/**
 * Pemberitahuan sembul (toast) dan dialog.
 *
 * Dipakai untuk mengabarkan hal-hal yang terjadi di luar titik pandang
 * pengguna, misalnya berkas selesai dibaca, model selesai diunduh, atau
 * segmentasi rampung ketika pengguna sedang menggulir ke bagian lain.
 * Pesan galat yang menghentikan pekerjaan tetap ditampilkan sebagai panel
 * di dalam halaman, bukan hanya sembul, supaya tidak hilang begitu saja.
 */

const WADAH_ID = 'wadah-sembul';
const LAMA = { info: 4200, sukses: 4200, ingat: 6500, galat: 8000 };

const IKON = {
  info: 'M10 2a8 8 0 100 16 8 8 0 000-16zm0 3.1a1.15 1.15 0 110 2.3 '
      + '1.15 1.15 0 010-2.3zM8.95 9h2.1v6h-2.1z',
  sukses: 'M10 2a8 8 0 100 16 8 8 0 000-16zm4.1 5.6l-4.9 5.2a.9.9 0 '
        + '01-1.3.02L5.9 10.7a.9.9 0 111.3-1.25l1.33 1.4 4.26-4.5a.9.9 0 '
        + '111.31 1.25z',
  ingat: 'M10 1.8l8.6 15.1a.9.9 0 01-.78 1.35H2.18a.9.9 0 01-.78-1.35z'
       + 'M9 7.2h2v5H9zm0 6.3h2v2H9z',
  galat: 'M10 2a8 8 0 100 16 8 8 0 000-16zM9 5.6h2v6H9zm0 7.4h2v2H9z',
};

function wadah() {
  let w = document.getElementById(WADAH_ID);
  if (!w) {
    w = document.createElement('div');
    w.id = WADAH_ID;
    w.className = 'wadah-sembul';
    w.setAttribute('role', 'status');
    w.setAttribute('aria-live', 'polite');
    document.body.appendChild(w);
  }
  return w;
}

/**
 * Tampilkan satu pemberitahuan.
 *
 * @param {string} judul baris pertama, singkat
 * @param {object} pilihan { jenis, rincian, lama, kunci }
 *   jenis   : 'info' | 'sukses' | 'ingat' | 'galat'
 *   rincian : baris kedua, boleh dikosongkan
 *   lama    : milidetik; 0 berarti menetap sampai ditutup
 *   kunci   : bila diisi, sembul dengan kunci sama akan diganti, bukan
 *             ditumpuk. Berguna bagi kabar kemajuan yang diperbarui.
 */
export function sembul(judul, pilihan = {}) {
  const jenis = pilihan.jenis || 'info';
  const w = wadah();

  let el = pilihan.kunci
    ? w.querySelector('[data-kunci="' + pilihan.kunci + '"]') : null;
  const baru = !el;

  if (baru) {
    el = document.createElement('div');
    el.className = 'sembul kaca';
    if (pilihan.kunci) el.dataset.kunci = pilihan.kunci;
    el.innerHTML =
      '<svg class="sembul-ikon" viewBox="0 0 20 20" aria-hidden="true">'
      + '<path d=""/></svg>'
      + '<div class="sembul-teks"><strong></strong><span></span></div>'
      + '<button class="sembul-tutup" type="button" aria-label="Tutup">'
      + '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M3 3l8 8M11 3l-8 8"'
      + ' stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>'
      + '</svg></button>';
    el.querySelector('.sembul-tutup')
      .addEventListener('click', () => tutup(el));
    w.appendChild(el);
    requestAnimationFrame(() => el.classList.add('masuk'));
  }

  el.dataset.jenis = jenis;
  el.querySelector('.sembul-ikon path').setAttribute('d', IKON[jenis]);
  el.querySelector('strong').textContent = judul;
  const sp = el.querySelector('span');
  sp.textContent = pilihan.rincian || '';
  sp.style.display = pilihan.rincian ? '' : 'none';

  const lama = pilihan.lama === undefined ? LAMA[jenis] : pilihan.lama;
  clearTimeout(el._jam);
  if (lama > 0) el._jam = setTimeout(() => tutup(el), lama);

  // Jangan biarkan menumpuk tak terbatas.
  const semua = [...w.children];
  if (semua.length > 4) tutup(semua[0]);

  return el;
}

function tutup(el) {
  if (!el || el._tutup) return;
  el._tutup = true;
  clearTimeout(el._jam);
  el.classList.remove('masuk');
  el.classList.add('keluar');
  setTimeout(() => el.remove(), 260);
}

/** Tutup sembul dengan kunci tertentu, bila ada. */
export function tutupKunci(kunci) {
  const w = document.getElementById(WADAH_ID);
  if (!w) return;
  tutup(w.querySelector('[data-kunci="' + kunci + '"]'));
}

export const kabar = {
  info: (j, r, o) => sembul(j, { ...o, jenis: 'info', rincian: r }),
  sukses: (j, r, o) => sembul(j, { ...o, jenis: 'sukses', rincian: r }),
  ingat: (j, r, o) => sembul(j, { ...o, jenis: 'ingat', rincian: r }),
  galat: (j, r, o) => sembul(j, { ...o, jenis: 'galat', rincian: r }),
};
