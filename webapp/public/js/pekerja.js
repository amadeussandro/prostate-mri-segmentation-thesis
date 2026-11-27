/**
 * Pekerja inferensi.
 *
 * Berjalan di luar utas utama supaya antarmuka tetap tanggap selama
 * segmentasi. Setiap anggota ensemble adalah berkas ONNX tersendiri yang
 * sudah memuat softmax, sehingga penggabungannya di sini hanyalah perataan
 * peluang. Untuk TTA, masukan dibalik pada sumbu kiri-kanan, lalu keluaran
 * hasil pembalikan itu dibalik kembali sebelum dirata-ratakan. Urutan ini
 * sama dengan SoftmaxEnsemble.forward pada repositori penelitian.
 */

import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.mjs';

ort.env.wasm.wasmPaths =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
ort.env.wasm.numThreads = 1;     // tanpa isolasi lintas asal, utas tunggal
ort.env.logLevel = 'error';

let sesi = [];
let penyediaTerpakai = 'wasm';

function kabar(jenis, muatan) {
  self.postMessage(Object.assign({ jenis }, muatan));
}

/** Coba WebGPU lebih dulu, mundur ke WASM bila tidak tersedia. */
async function buatSesi(url, mauWebGPU) {
  const urutan = mauWebGPU ? ['webgpu', 'wasm'] : ['wasm'];
  let galatTerakhir = null;
  for (const p of urutan) {
    try {
      const s = await ort.InferenceSession.create(url, {
        executionProviders: [p],
        graphOptimizationLevel: 'all',
      });
      penyediaTerpakai = p;
      return s;
    } catch (e) {
      galatTerakhir = e;
    }
  }
  throw galatTerakhir || new Error('Sesi ONNX gagal dibuat.');
}

async function muat({ berkas, webgpu }) {
  sesi = [];
  for (let i = 0; i < berkas.length; i++) {
    kabar('muat-maju', {
      ke: i, dari: berkas.length, berkas: berkas[i],
    });
    sesi.push(await buatSesi(berkas[i], webgpu));
  }
  kabar('siap', { penyedia: penyediaTerpakai, jumlah: sesi.length });
}

/** Balikkan buffer (C, H, W) atau (1, H, W) pada sumbu H. */
function balikH(sumber, kanal, H, W) {
  const keluar = new Float32Array(sumber.length);
  const bidang = H * W;
  for (let c = 0; c < kanal; c++) {
    const dasar = c * bidang;
    for (let h = 0; h < H; h++) {
      const dari = dasar + h * W;
      const ke = dasar + (H - 1 - h) * W;
      keluar.set(sumber.subarray(dari, dari + W), ke);
    }
  }
  return keluar;
}

async function jalankan({ irisan, tinggi, lebar, nIrisan, tta }) {
  if (!sesi.length) throw new Error('Model belum dimuat.');

  const H = tinggi;
  const W = lebar;
  const bidang = H * W;
  const label = new Uint8Array(bidang * nIrisan);
  const nLintasan = sesi.length * (tta ? 2 : 1);

  const total = new Float32Array(3 * bidang);
  const mulai = performance.now();

  for (let d = 0; d < nIrisan; d++) {
    const potong = irisan.subarray(d * bidang, (d + 1) * bidang);
    const x = new ort.Tensor('float32', potong, [1, 1, H, W]);
    const xBalik = tta
      ? new ort.Tensor('float32', balikH(potong, 1, H, W), [1, 1, H, W])
      : null;

    total.fill(0);
    for (const s of sesi) {
      const a = await s.run({ irisan: x });
      const pa = a.peluang.data;
      for (let i = 0; i < total.length; i++) total[i] += pa[i];

      if (tta) {
        const b = await s.run({ irisan: xBalik });
        const pb = balikH(b.peluang.data, 3, H, W);
        for (let i = 0; i < total.length; i++) total[i] += pb[i];
      }
    }

    // argmax tiga kelas; pembagian dengan jumlah lintasan tidak mengubah
    // urutan, jadi tidak perlu dikerjakan.
    const dasar = d * bidang;
    for (let i = 0; i < bidang; i++) {
      const p0 = total[i];
      const p1 = total[bidang + i];
      const p2 = total[2 * bidang + i];
      let k = 0;
      let besar = p0;
      if (p1 > besar) { besar = p1; k = 1; }
      if (p2 > besar) { k = 2; }
      label[dasar + i] = k;
    }

    const lewat = (performance.now() - mulai) / 1000;
    kabar('maju', {
      ke: d + 1,
      dari: nIrisan,
      detik: lewat,
      perkiraanSisa: (lewat / (d + 1)) * (nIrisan - d - 1),
      lintasan: nLintasan,
    });
  }

  self.postMessage(
    { jenis: 'selesai', label, detik: (performance.now() - mulai) / 1000 },
    [label.buffer]
  );
}

self.onmessage = async (ev) => {
  const { perintah } = ev.data;
  try {
    if (perintah === 'muat') await muat(ev.data);
    else if (perintah === 'jalan') await jalankan(ev.data);
    else throw new Error('Perintah tidak dikenal: ' + perintah);
  } catch (e) {
    kabar('galat', { pesan: (e && e.message) ? e.message : String(e) });
  }
};
