/**
 * Penampil tiga dimensi hasil rekonstruksi.
 *
 * Permukaan kedua zona dibentuk dari medan keterisian yang sudah dicuplik
 * ulang ke kisi hampir seragam dan dihaluskan, sehingga bentuknya padat dan
 * tidak bertingkat mengikuti irisan. Zona dalam ditampilkan pekat, sedangkan
 * zona luar dibuat tembus pandang supaya keduanya terbaca sekaligus.
 *
 * Sumbu mengikuti ruang RAS: x ke kanan pasien, y ke anterior, z ke superior.
 * Karena three.js memakai y sebagai arah atas, seluruh kelompok objek diputar
 * seperempat lingkaran pada sumbu x.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

import {
  siapkanKisi, medanKelas, haluskanMedan, bangunPermukaan, perhalus,
  kotakPembatas, potongVolume,
} from './jaringpermukaan.js';

// Kelas 1 dan 2 adalah keluaran model. Kelas 3 adalah selubung kelenjar
// utuh, yaitu gabungan keduanya, bukan keluaran tersendiri. Kelas 4 adalah
// lesi dari anotasi pembaca ahli; model penelitian ini tidak menyegmentasi
// lesi, sehingga lapisan itu hanya ada bila penggunanya menyediakannya.
const WARNA = {
  1: 0xc0562b,   // central gland
  2: 0x3b6ea5,   // peripheral zone
  3: 0x93a0b2,   // kelenjar utuh
  4: 0xb3271e,   // lesi, anotasi pakar
};

// Makin ke luar makin tembus pandang, supaya seluruhnya terbaca bersamaan.
const KEBURAMAN = { 1: 0.9, 2: 0.46, 3: 0.15, 4: 1.0 };

// Sudut pandang baku, dinyatakan pada ruang dunia three.js setelah kelompok
// diputar: x ke kanan pasien, y ke superior, z ke anterior.
export const ARAH = {
  anterior: [0.0, 0.18, 1.0],
  kiri: [-1.0, 0.16, 0.12],
  posterior: [0.0, 0.18, -1.0],
  kanan: [1.0, 0.16, 0.12],
  serong: [0.46, 0.3, 0.86],
};

let pemandangan = null;
let kamera = null;
let perender = null;
let kendali = null;
let kelompok = null;
let jaring = {};
let jangkauanObjek = 0;
let adaLesi = false;

export function siapkan(kanvas) {
  if (perender) return;

  perender = new THREE.WebGLRenderer({
    canvas: kanvas, antialias: true, alpha: true,
  });
  perender.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  perender.outputColorSpace = THREE.SRGBColorSpace;
  perender.toneMapping = THREE.ACESFilmicToneMapping;
  perender.toneMappingExposure = 1.0;

  pemandangan = new THREE.Scene();

  kamera = new THREE.PerspectiveCamera(38, 1, 0.1, 4000);
  kamera.position.set(0, 0, 220);

  kendali = new OrbitControls(kamera, kanvas);
  kendali.enableDamping = true;
  kendali.dampingFactor = 0.075;
  kendali.rotateSpeed = 0.85;
  kendali.autoRotate = true;
  kendali.autoRotateSpeed = 0.75;
  kendali.addEventListener('start', () => { kendali.autoRotate = false; });

  // Pencahayaan lembut tanpa sorotan tajam, meniru render ilustrasi anatomi.
  pemandangan.add(new THREE.HemisphereLight(0xffffff, 0xbcc7d6, 2.1));

  const utama = new THREE.DirectionalLight(0xffffff, 1.35);
  utama.position.set(80, 130, 160);
  pemandangan.add(utama);

  const isi = new THREE.DirectionalLight(0xe6eefc, 0.75);
  isi.position.set(-150, -30, -70);
  pemandangan.add(isi);

  const tepi = new THREE.DirectionalLight(0xfff2e2, 0.55);
  tepi.position.set(-50, 100, -150);
  pemandangan.add(tepi);

  kelompok = new THREE.Group();
  kelompok.rotation.x = -Math.PI / 2;     // z superior menjadi arah atas
  pemandangan.add(kelompok);

  ukurUlang(kanvas);
  // Pengubahan ukuran ditunda sesaat. Saat bilah sisi membuka, lebar isi
  // berubah selama sepertiga detik dan pengamat ini terpanggil puluhan kali;
  // tanpa penundaan, konteks WebGL diukur ulang pada tiap bingkai.
  let jamUkur = 0;
  new ResizeObserver(() => {
    clearTimeout(jamUkur);
    jamUkur = setTimeout(() => ukurUlang(kanvas), 80);
  }).observe(kanvas.parentElement);

  const putar = () => {
    requestAnimationFrame(putar);
    kendali.update();
    perender.render(pemandangan, kamera);
  };
  putar();
}

function ukurUlang(kanvas) {
  const induk = kanvas.parentElement;
  if (!induk) return;
  const l = Math.max(1, induk.clientWidth);
  const t = Math.max(1, induk.clientHeight);
  perender.setSize(l, t, false);
  kamera.aspect = l / t;
  kamera.updateProjectionMatrix();
}

/**
 * Bangun ulang tampilan dari volume label.
 *
 * @param {Uint8Array} label volume label ruang RAS, tata letak kolom
 * @param {number[]} dim [nx, ny, nz]
 * @param {number[]} voxel jarak antar voxel dalam mm
 */
/**
 * @param {Uint8Array} label label model, ruang RAS, tata letak kolom
 * @param {number[]} dim [nx, ny, nz]
 * @param {number[]} voxel jarak antar voxel dalam mm
 * @param {Uint8Array|null} lesi anotasi lesi pembaca ahli, ruang dan ukuran
 *   sama dengan label; boleh dikosongkan
 */
export function perbarui(label, dim, voxel, lesi = null) {
  bersihkan();

  const kotak = kotakPembatas(label, dim, 3);
  if (!kotak) return { adaIsi: false };

  const potong = potongVolume(label, dim, kotak);
  const kisi = siapkanKisi(potong.dim, voxel);

  // Kelenjar utuh disiapkan sebagai volume biner tersendiri.
  const utuh = new Uint8Array(potong.label.length);
  for (let i = 0; i < utuh.length; i++) utuh[i] = potong.label[i] ? 1 : 0;

  // Lesi dipotong dengan kotak yang sama supaya kisinya sejajar.
  let lesiPotong = null;
  if (lesi) {
    const biner = new Uint8Array(lesi.length);
    for (let i = 0; i < lesi.length; i++) biner[i] = lesi[i] ? 1 : 0;
    const p = potongVolume(biner, dim, kotak);
    let ada = false;
    for (let i = 0; i < p.label.length; i++) {
      if (p.label[i]) { ada = true; break; }
    }
    if (ada) lesiPotong = p.label;
  }
  adaLesi = !!lesiPotong;

  const urutan = lesiPotong ? [3, 2, 1, 4] : [3, 2, 1];
  for (const kelas of urutan) {
    const sumber = kelas === 3 ? utuh : (kelas === 4 ? lesiPotong
                                                     : potong.label);
    const cari = (kelas === 3 || kelas === 4) ? 1 : kelas;
    let medan = medanKelas(sumber, potong.dim, voxel, cari, kisi);
    medan = haluskanMedan(medan, kisi.dim, 2);

    const mentah = bangunPermukaan(medan, kisi.dim, kisi.jarak);
    if (mentah.indeks.length === 0) continue;

    const halus = perhalus(mentah.posisi, mentah.indeks, 2, 0.5);

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(halus.posisi, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(halus.normal, 3));
    geo.setIndex(new THREE.BufferAttribute(mentah.indeks, 1));

    const tembus = KEBURAMAN[kelas] < 1;
    const bahan = new THREE.MeshStandardMaterial({
      color: WARNA[kelas],
      roughness: 0.74,
      metalness: 0.0,
      transparent: tembus,
      opacity: KEBURAMAN[kelas],
      side: tembus ? THREE.DoubleSide : THREE.FrontSide,
      depthWrite: !tembus,
    });

    const m = new THREE.Mesh(geo, bahan);
    m.renderOrder = { 4: 0, 1: 1, 2: 2, 3: 3 }[kelas];
    m.visible = true;
    jaring[kelas] = m;
    kelompok.add(m);
  }

  if (!Object.keys(jaring).length) return { adaIsi: false };

  // Pusatkan pada titik asal. Perhitungannya di ruang lokal kelompok, sebab
  // kelompoknya sudah diputar.
  const kotakLokal = new THREE.Box3();
  for (const m of Object.values(jaring)) {
    m.geometry.computeBoundingBox();
    kotakLokal.union(m.geometry.boundingBox);
  }
  if (kotakLokal.isEmpty()) return { adaIsi: false };

  const pusat = kotakLokal.getCenter(new THREE.Vector3());
  const ukuran = kotakLokal.getSize(new THREE.Vector3());
  for (const m of Object.values(jaring)) {
    m.geometry.translate(-pusat.x, -pusat.y, -pusat.z);
    m.geometry.computeBoundingSphere();
  }

  jangkauanObjek = Math.max(ukuran.x, ukuran.y, ukuran.z);
  const jarak = jarakPandang();
  kamera.near = Math.max(0.1, jangkauanObjek / 100);
  kamera.far = jarak * 12;
  kendali.target.set(0, 0, 0);
  kendali.minDistance = jangkauanObjek * 0.35;
  kendali.maxDistance = jangkauanObjek * 6;
  lihatDari('serong');
  kendali.autoRotate = true;

  return { adaIsi: true, adaLesi, ukuranMm: [ukuran.x, ukuran.y, ukuran.z] };
}

function jarakPandang() {
  return 1.75 * (jangkauanObjek / 2)
    / Math.tan((kamera.fov * Math.PI / 180) / 2);
}

/** Arahkan kamera ke salah satu sudut pandang baku. */
export function lihatDari(nama) {
  const a = ARAH[nama] || ARAH.serong;
  const d = jarakPandang() || 200;
  const p = Math.hypot(a[0], a[1], a[2]) || 1;
  kamera.position.set(a[0] / p * d, a[1] / p * d, a[2] / p * d);
  kamera.updateProjectionMatrix();
  kendali.autoRotate = false;
  kendali.update();
}

export function tampilkanKelas(kelas, tampak) {
  if (jaring[kelas]) jaring[kelas].visible = tampak;
}

function bersihkan() {
  for (const m of Object.values(jaring)) {
    kelompok.remove(m);
    m.geometry.dispose();
    m.material.dispose();
  }
  jaring = {};
}
