# Laporan Multi-Agent Musuh — Hybrid Orchestrator + Negosiasi Sungai (Opsi D)

Kode: `src/mas.py` · Tes: `tests/test_mas.py` · Eksperimen: `src/run_mas_experiments.py`

## 1. Masalah

Di game, tiap musuh menjalankan A\* sendiri menuju pemain. Kayu apung di sungai hanya bisa diinjak sekali: setelah diinjak ia tenggelam selama 5 turn dan biayanya naik dari 1 menjadi 5 (`sungai.WOOD_RESPAWN_TURNS`). Dua musuh yang melewati kayu yang sama dalam jendela itu saling menjebak: yang tiba belakangan membayar 4 turn tambahan atau memutar lewat batu.

## 2. Tiga mode (tombol **M**)

| Mode | Pengambil keputusan | Komunikasi |
|---|---|---|
| Independen | tiap musuh, A\* sendiri | tidak ada |
| Centralized | Orchestrator | satu arah (`DIRECTIVE`) |
| Hybrid | Orchestrator memberi prioritas umum, pasangan musuh memutuskan konflik | dua arah lewat Shared Message Board |

### 2.1 Deteksi konflik (dipakai Centralized dan Hybrid)

Tiap turn, tiap musuh menghitung jalur A\*-nya dan waktu tiba di tiap petak. Langkah pertama terjadi di turn `wait+1`; setelah masuk petak berbiaya `c`, langkah berikutnya `c` turn kemudian (cocok dengan `_step_single_enemy`). Dua musuh **berkonflik** pada sel kayu `w` bila:

- `w` masih mengapung sekarang,
- keduanya lewat `w` dalam `HORIZON = 14` turn,
- selisih waktu tiba `|k_i − k_j| ≤ SINK_WINDOW = 5`.

Batas 5 diverifikasi terhadap `RiverWorld` nyata oleh tes `test_jendela_tenggelam_cocok_dengan_KB_sungai`: diinjak di `t`, biaya 5 pada `t+1…t+5`, kembali 1 di `t+6`.

Untuk tiap peserta dihitung: `base` (biaya jalur sekarang), `detour` (biaya jalur bila sel konflik diblokir, ∞ bila tak ada jalan), dan `trap = 4 × jumlah sel konflik` (kerugian bila tetap menginjak kayu tenggelam). Bila `leader` menyeberang duluan, yang lain mengalah dengan biaya tambahan `extra = min(detour − base, trap)`; opsi `detour` dipilih bila `detour − base < trap`, selain itu `cross_anyway`.

### 2.2 Centralized (rancangan sendiri)

Orchestrator memutuskan sepihak dengan aturan prioritas: musuh yang tiba lebih awal menyeberang, yang lain **wajib memutar** bila ada jalan (walau memutar lebih mahal dari jebakan). Tidak membandingkan biaya dan tidak menerima balasan. Keputusan dikirim sebagai `DIRECTIVE` dan menjadi komitmen yang memblokir sel konflik pada A\* sang pengalah.

### 2.3 Hybrid: protokol negosiasi (maks. 2 putaran)

```
Putaran 1   CLAIM   (kedua agent: eta, biaya, tambahan bila memutar)
            PROPOSE (inisiator = yang tiba lebih awal: "saya dulu")
            ACCEPT  (responden)  ──────────────────────────────►  COMMIT
            COUNTER (responden: "tukar, hemat X turn")
Putaran 2   ACCEPT / REJECT (inisiator meninjau counter) ─ACCEPT─►  COMMIT
                                                         ─REJECT─►  FALLBACK ke A*
```

Aturan `RuleBackend`: responden hanya meng-COUNTER bila tukar peran menghemat ≥ `SWAP_MARGIN = 1` turn; inisiator menerima counter bila tidak lebih mahal dari usulan awalnya. Orchestrator tetap hadir: mengirim `DIRECTIVE` urutan prioritas (jalur terpendek dulu) hanya saat urutan berubah.

### 2.4 Pengaman risiko (coordination overhead, error propagation)

- Maks. `MAX_ROUNDS = 2` putaran (terbukti oleh struktur protokol dan tes `test_batas_putaran_selalu_le_2`).
- Anggaran `TURN_BUDGET_S = 50 ms` per turn dan `MAX_NEGOTIATIONS_PER_TURN = 3`; lewat anggaran → fallback A\*.
- Gagal sepakat, backend timeout, atau respons tidak valid → `FALLBACK`, pasangan itu pakai A\* biasa dan masuk cooldown 3 turn.
- Komitmen kedaluwarsa bila: waktunya habis, kayu sudah tenggelam (pemimpin sudah lewat; A\* kembali memakai biaya nyata), pemimpin tidak lagi melewati kayu itu, atau salah satu agent mati.
- Pengalah yang tak punya jalan memutar otomatis kembali ke A\* tanpa blokir.

### 2.5 Antarmuka LLM

`LLMBackend(complete, timeout_s)` memanggil `complete(prompt) -> str` buatan pengguna dan mewajibkan satu objek JSON `{"performative", "leader", "reason"}`. Jawaban divalidasi: performatif harus sah untuk fasenya dan `leader` harus peserta negosiasi. Timeout, JSON rusak, atau jawaban tidak sah menimbulkan fallback; 3 kegagalan beruntun mematikan backend dan negosiasi berikutnya dipegang `RuleBackend`. Game tetap berjalan sepenuhnya offline tanpa LLM. **Catatan:** pemanggilan bersifat sinkron, jadi LLM yang lambat bisa menahan frame sampai `timeout_s` per panggilan; pakai timeout kecil.

> Bagian LLM diuji dengan fungsi tiruan (valid, lambat, rusak, tidak sah). Belum diuji dengan model sungguhan.

Tampilan panel **B** (Papan Pesan) saat negosiasi tukar peran berlangsung:

![Papan Pesan Multi-Agent](img/mas_papan_pesan.png)

## 3. Eksperimen

`python src/run_mas_experiments.py --seeds 80` (≈35 detik). Peta, posisi musuh, dan pasang identik untuk ketiga mode (dipasangkan per seed). Pemain diam, duel dimatikan; musuh "tiba" bila jaraknya (Chebyshev) ≤ 1 dari pemain. Skenario **default** memakai spawn bawaan game; skenario **bank** menaruh semua musuh di tepi kanan peta sehingga mereka harus menyeberang bersama.

**Skenario bank (80 peta)**

| Mode | Rata-rata tiba (turn) | Tiba musuh terakhir | Jebakan kayu / peta | Pesan / peta | Negosiasi / peta | ms MAS / turn |
|---|---|---|---|---|---|---|
| Independen | 24.05 | 31.20 | 0.65 | 0 | 0 | 0 |
| Centralized | 23.19 | 29.39 | 0.19 | 19.1 | 0 | 1.85 |
| Hybrid | 23.24 | 29.25 | 0.20 | 60.1 | 9.3 | 2.01 |

- Centralized vs Independen: −0.86 ± 0.15 (SE) turn pada rata-rata tiba; lebih cepat di 56 peta, lebih lambat di 13, sama di 11.
- Hybrid vs Independen: −0.81 ± 0.17 (SE); lebih cepat di 51, lebih lambat di 21, sama di 8.
- **Hybrid vs Centralized: +0.05 ± 0.09 (SE)**, yaitu tidak ada perbedaan yang terukur.

**Skenario default (80 peta)**

| Mode | Rata-rata tiba | Tiba terakhir | Jebakan / peta | Pesan / peta |
|---|---|---|---|---|
| Independen | 13.90 | 23.44 | 0.16 | 0 |
| Centralized | 13.63 | 22.49 | 0.05 | 2.6 |
| Hybrid | 13.63 | 22.44 | 0.03 | 12.4 |

Selisih terhadap Independen −0.27 ± 0.06 (Centralized) dan −0.27 ± 0.07 (Hybrid); Hybrid vs Centralized +0.00 ± 0.05.

Seberapa sering negosiasi mengubah keputusan (60 peta, Hybrid): skenario bank 543 negosiasi, 107 di antaranya (±20%) menukar peran; skenario default 75 negosiasi, 14 tukar peran.

## 4. Kesimpulan

1. **Koordinasi membantu.** Dibanding A\* independen, kedua mode terkoordinasi mengurangi jebakan kayu tenggelam sekitar 70% (0.65 → ~0.2 per peta di skenario bank) dan mempercepat kedatangan rata-rata ±0.8 turn. Besarnya kecil: sungai hanya satu bagian rute.
2. **Negosiasi tidak terbukti lebih baik dari Orchestrator sederhana.** Selisih Hybrid vs Centralized berada dalam kisaran galat (0.05 ± 0.09), sementara Hybrid memakai ±3× lebih banyak pesan dan komputasi sedikit lebih besar. Ini sejalan dengan catatan materi tentang coordination overhead.
3. **Alasan yang masuk akal (belum diuji terpisah):** `RuleBackend` dan Orchestrator memakai informasi biaya yang sama dan lengkap. Dengan informasi lengkap, negosiasi hanya mereproduksi keputusan optimizer terpusat. Keunggulan negosiasi baru mungkin muncul bila agent punya informasi privat (mis. HP, rencana pribadi) atau bila penalaran LLM menambah pertimbangan yang tidak ada di aturan. Itu di luar yang diuji di sini.
4. Pada ±20% negosiasi, tukar peran memang menghemat biaya konflik (contoh terukur di tes: 4 → 2 turn), tetapi penghematan lokal itu tidak muncul sebagai selisih yang jelas pada waktu tiba keseluruhan.

## 5. Batasan

- Pemain diam selama eksperimen; dengan pemain bergerak, jalur musuh terus berubah dan konflik lebih jarang bertahan.
- Konflik hanya mencakup kayu apung antar-musuh. Pemain yang menginjak kayu juga menenggelamkannya, tetapi tidak ikut dinegosiasikan.
- Orchestrator Centralized sengaja sederhana (prioritas tanpa hitung biaya). Orchestrator pengoptimal biaya akan memberi hasil yang kemungkinan setara Hybrid dengan `RuleBackend`.
- Musuh yang terkunci CSP tetap ikut mengejar di kode game saat ini (`_pass_turns` tidak memeriksa kunci), sehingga ikut dikoordinasikan juga. Itu perilaku bawaan, tidak diubah.
- Angka eksperimen deterministik per seed, tetapi bergantung pada generator peta dan seed yang dipakai.
