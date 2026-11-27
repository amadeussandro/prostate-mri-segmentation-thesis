/**
 * Perhitungan ukuran zona.
 *
 * Volume dihitung pada ruang voxel berkas asal, yaitu ruang yang sama dengan
 * tempat metrik dilaporkan pada penelitian. Prapemrosesan tidak melakukan
 * resampling, sehingga satu voxel pada ruang itu tetap bernilai hasil kali
 * ketiga jarak voxelnya.
 */

/**
 * @param {Uint8Array} label volume label ruang asal
 * @param {number[]} voxel jarak antar voxel dalam mm
 */
export function hitungVolume(label, voxel) {
  let nCG = 0;
  let nPZ = 0;
  for (let i = 0; i < label.length; i++) {
    const k = label[i];
    if (k === 1) nCG++;
    else if (k === 2) nPZ++;
  }

  const mm3 = voxel[0] * voxel[1] * voxel[2];
  const cg = (nCG * mm3) / 1000;
  const pz = (nPZ * mm3) / 1000;

  return {
    voxelCG: nCG,
    voxelPZ: nPZ,
    cg,
    pz,
    kelenjar: cg + pz,
    mm3PerVoxel: mm3,
  };
}

/**
 * Kerapatan PSA, yaitu PSA serum dibagi volume kelenjar.
 * Ambang yang lazim dipakai pada praktik klinis adalah 0,15 ng/mL per mL.
 */
export function kerapatanPSA(psa, volumeKelenjarMl) {
  if (!(psa > 0) || !(volumeKelenjarMl > 0)) return null;
  const nilai = psa / volumeKelenjarMl;
  return { nilai, diAtasAmbang: nilai >= 0.15 };
}

/** Angka dengan koma sebagai pemisah desimal. */
export function angka(x, desimal = 1) {
  if (x === null || x === undefined || !Number.isFinite(x)) return '--';
  return x.toFixed(desimal).replace('.', ',');
}
