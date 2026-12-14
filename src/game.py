"""
Kejar-Kejaran di Desa — Pathfinding pemain -> musuh (UCS vs A*)
Pygame. Grafik memakai sprite sheet asli (TX_Plant, TX_Shadow_Plant, TX_Props,
TX_Shadow, TX_Player, TX_Tileset_Grass) — taruh ke-6 file PNG tsb di folder
yang sama dengan game.py ini supaya bisa jalan.

Kontrol:
    - Panah / WASD  : gerakkan pemain (tahan utk jalan terus, melambat di semak)
    - Klik kiri     : pindah ke petak yang bisa dilewati
    - 1             : algoritma A*
    - 2             : algoritma UCS
    - H             : ganti heuristik A* (manhattan/euclidean/chebyshev/octile)
    - G             : nyala/mati gerak diagonal (8 arah)
    - I             : buka/tutup pop up debug (dashboard); layar bersih bila ditutup
    - E             : mode PLANNER (butuh pop up I terbuka) — node yang dieksplorasi + jalur pemain -> musuh
    - TAB           : pilih target debug: SEMUA musuh -> musuh 1 -> musuh 2 -> ... (tiap musuh beda warna)
    - L             : ganti angka di petak saat debug (urutan / g / h / f / panah / mati)
    - F             : layar penuh / jendela
    - SPACE         : lewati 1 turn — musuh melangkah & waktu sungai maju
    SISTEM TURN adalah satu-satunya sistem waktu: masuk tile berbiaya c memakan c turn (rumput 1, semak 3,
    pasang 1/3, sungai dalam 5, kayu 1). Tiap turn semua musuh melangkah (musuh juga menunggu sesuai biaya
    tile yang ia masuki), pasang berganti, dan kayu yang tenggelam muncul lagi setelah sebanyak biayanya.
    - N             : peta baru
    - R             : reset posisi (respawn)
    - O             : Mode Otomatis — pemain mengejar musuh termudah (greedy)
    - P             : Local Search (Hill Climbing + SA) dibanding greedy & brute-force
    - C             : CSP (backtracking + MRV + LCV + AC-3); tekan lagi = ganti margin
    - X             : tutup panel hasil P / C
    - K             : panel KB sungai (aturan FOL/CNF + hasil ASK)
    - J             : panel rencana: PDDL vs A* vs MEU (MDP) ke musuh target
    - U             : ganti planner Mode Otomatis (PDDL -> A* -> MEU)
    - M             : ganti mode musuh (Independen A* -> Centralized Orchestrator -> Hybrid Negosiasi)
    - B             : panel Papan Pesan Multi-Agent (metrik + pesan terakhir)
    - ESC           : keluar
"""

import heapq
import itertools
import math
from dataclasses import replace
import os
import random
import sys
import time

import pygame

import pertarungan as combat  # logika pertarungan giliran (minimax/alpha-beta/dll)
import optimasi                  # banyak musuh: Local Search (Hill Climbing/SA) & CSP (backtracking)
import sungai                    # sungai dinamis: KB FOL/CNF (TELL/ASK), planner PDDL, MDP/MEU
import mas                       # multi-agent musuh: Orchestrator + negosiasi sungai (Opsi D)

# ---------------------------------------------------------------------------
# Konfigurasi dasar
# ---------------------------------------------------------------------------
ROWS, COLS, CELL = int(16*1.2), int(22*1.2), int(32*1.2)

# Tipe medan
GRASS, TREE, PROP, BUSH = 0, 1, 2, 3
ROCK, TIDE, DEEP, WOOD = sungai.ROCK, sungai.TIDE, sungai.DEEP, sungai.WOOD   # tile sungai
BUSH_COST = 3  # biaya melintasi semak dalam pathfinding (dulunya sungai)
BUSH_PATCH_COUNT = (4, 6)   # jumlah lingkaran semak per peta (min, maks)
BUSH_RADIUS = (2.0, 3.0)    # jari-jari tiap lingkaran semak (dalam petak)

MAP_W, MAP_H = COLS * CELL, ROWS * CELL
PANEL_W = 340                                # lebar dashboard (pop up) di sisi kanan peta
SCREEN_W, SCREEN_H = MAP_W + PANEL_W, MAP_H  # ukuran jendela saat dashboard tampil (debug nyala)
CLEAN_W = MAP_W                              # ukuran jendela saat dashboard tersembunyi (layar bersih)
FPS = 60
CHAR_H = int(CELL * 1.2)  # tinggi render karakter (px) — sprite TX_Player.png diskalakan ke tinggi ini
# Debug: isi angka di tiap petak (ganti dengan tombol L) & warna node yang di-expand
LABEL_MODES = ["order", "g", "h", "f", "arrow", "off"]
LABEL_NAMES = {
    "order": "urutan expand", "g": "g (biaya dari pemain)", "h": "h (perkiraan ke target)",
    "f": "f = g + h", "arrow": "panah ke induk", "off": "tanpa angka",
}
# Transparansi node debug (0-255). Mode 'semua musuh' sengaja jauh lebih transparan +
# tiap musuh punya cincin outline sendiri, supaya node yang saling tumpang-tindih tetap terbaca.
DBG_EXPAND_ALPHA_SINGLE, DBG_EXPAND_ALPHA_ALL = 105, 48
DBG_FRONTIER_ALPHA_SINGLE, DBG_FRONTIER_ALPHA_ALL = 40, 0
DBG_PLAYER_COLOR = (80, 220, 120)

HEURISTIC_NAMES = ["octile", "manhattan", "euclidean", "chebyshev"]

MOVE_ANIM_MS = 260     # lama animasi "jalan" ditampilkan setelah 1 langkah
WALK_FRAME_MS = 90     # lama tiap frame animasi jalan

SS = 2  # faktor supersampling untuk gambar karakter (dirender besar lalu diperkecil agar halus)

# --- Kecepatan ---
COMBAT_TURN_DELAY = 0.8      # jeda (detik) sebelum giliran NPC di pertarungan dieksekusi
AUTO_STEP_MS = 160           # jeda antar langkah pemain saat Mode Otomatis (ms; 1 langkah = c turn)
CSP_MARGINS = (optimasi.LOCK_MARGIN, 0.5, 1.0, 1.3)   # margin CSP yang dicoba bergantian (tombol C); pertama = margin KUNCI di game
PLANNERS = ("PDDL", "A*", "MEU")   # planner rute Mode Otomatis (tombol U)
ENEMY_RING_BASE, ENEMY_RING_STEP, ENEMY_RING_TOL = 6, 3, 0   # musuh ke-i di jarak (langkah) BASE + i*STEP dari spawn pemain, toleransi +-TOL -> urutan tiba = urutan kesulitan
ENEMY_MIN_DIST_FROM_PLAYER = 7   # jarak minimum spawn musuh roster ke titik spawn pemain (petak)
RESPAWN_MIN_NPC_DIST = 6   # jarak aman minimum (Euclid, dlm petak) respawn pemain ke SEMUA musuh hidup
RESPAWN_MAX_TRIES = 100    # batas percobaan acak sebelum beralih ke fallback (titik terjauh dari musuh)
ENEMY_COLORS = [(230,120,120),(230,190,110),(140,210,140),(130,180,230),(200,140,230)]  # warna label tiap musuh


# ---------------------------------------------------------------------------
# Aset sprite — dipotong dari sprite sheet TX_*.png yang disertakan
# (TX_Plant, TX_Shadow_Plant, TX_Props, TX_Shadow, TX_Player, TX_Tileset_Grass)
# ---------------------------------------------------------------------------
ASSET_DIR = os.path.dirname(os.path.abspath(__file__))

# Kotak potong (x0, y0, x1, y1) hasil deteksi otomatis pada tiap sheet 512x512
# (128x128 utk TX_Player, 256x256 utk TX_Tileset_Grass).
PLANT_BOXES = {
    "tree0": (24, 14, 137, 153), "tree1": (161, 17, 256, 153), "tree2": (295, 31, 374, 151),
    "bush0": (38, 198, 60, 217), "bush1": (98, 195, 125, 220), "bush2": (156, 190, 194, 222),
    "bush3": (216, 185, 263, 227), "bush4": (282, 186, 321, 231), "bush5": (346, 190, 386, 225),
}
SHADOW_PLANT_BOXES = {
    "tree0": (48, 100, 134, 152), "tree1": (173, 105, 255, 151), "tree2": (304, 111, 378, 151),
    "bush0": (39, 207, 61, 219), "bush1": (99, 205, 127, 222), "bush2": (160, 206, 197, 223),
    "bush3": (220, 205, 266, 229), "bush4": (285, 209, 323, 233), "bush5": (348, 198, 389, 227),
}
PROPS_BOXES = {
    "chest": (387, 2, 414, 63), "crate": (160, 18, 192, 64), "barrel": (163, 86, 189, 125),
    "urn_small": (162, 153, 190, 189), "urn_tall": (165, 217, 186, 251),
    "rock1": (353, 269, 447, 341), "rock2": (164, 288, 189, 315), "rock3": (227, 303, 253, 343),
}
SHADOW_PROPS_BOXES = {
    "chest": (387, 15, 419, 63), "crate": (160, 30, 199, 64), "barrel": (163, 98, 194, 125),
    "urn_small": (163, 165, 193, 191), "urn_tall": (165, 232, 188, 251),
    "rock1": (353, 269, 450, 341), "rock2": (164, 299, 192, 315), "rock3": (231, 319, 261, 343),
}
PLAYER_BOXES = {
    "front": (6, 14, 27, 58), "back": (38, 10, 59, 58), "side": (69, 13, 90, 58),
    "shadow": (99, 32, 126, 60),
}

TREE_KEYS = ["tree0", "tree1", "tree2"]
BUSH_KEYS = ["bush0", "bush1", "bush2", "bush3", "bush4", "bush5"]
PROP_KEYS = ["chest", "crate", "barrel", "urn_small", "urn_tall", "rock1", "rock2", "rock3"]

# Target tinggi render tiap prop (px, sebelum dikali skala CELL) -> lebar
# ikut menyesuaikan proporsi aslinya.
PROP_TARGET_H = {
    "chest": 1.15, "crate": 1.15, "barrel": 1.05,
    "urn_small": 0.95, "urn_tall": 1.15,
    "rock1": 0.85, "rock2": 0.55, "rock3": 0.6,
}

TREE_TARGET_H = 2.7   # x CELL — pohon menjulang di atas petaknya
BUSH_TARGET_H = 1.35  # x CELL — semak dibuat cukup besar agar terkesan rimbun/lebar
CHAR_ANIM_PAD = 5      # px ruang ekstra di atas sprite karakter utk animasi "hop"


def _load_sheet(name):
    path = os.path.join(ASSET_DIR, name.replace("\\", os.sep))   # jalur 'assets\\x.png' juga jalan di Linux/macOS
    return pygame.image.load(path).convert_alpha()


def _crop(sheet, box):
    x0, y0, x1, y1 = box
    surf = pygame.Surface((x1 - x0, y1 - y0), pygame.SRCALPHA)
    surf.blit(sheet, (0, 0), area=pygame.Rect(x0, y0, x1 - x0, y1 - y0))
    return surf


def _scaled_pair(img, shadow, target_h, smooth=True):
    """Skalakan sprite objek & bayangannya dengan faktor yang SAMA (diturunkan
    dari tinggi target objek) supaya proporsi bayangan tetap pas."""
    w, h = img.get_size()
    scale = target_h / max(1, h)
    fn = pygame.transform.smoothscale if smooth else pygame.transform.scale
    img2 = fn(img, (max(1, round(w * scale)), max(1, round(h * scale))))
    sw, sh = shadow.get_size()
    shadow2 = fn(shadow, (max(1, round(sw * scale)), max(1, round(sh * scale))))
    return img2, shadow2


def tint_surface(surf, color):
    """Beri warna pada sprite (mis. musuh vs pemain) tanpa merusak alpha."""
    out = surf.copy()
    tint = pygame.Surface(out.get_size(), pygame.SRCALPHA)
    tint.fill(color)
    out.blit(tint, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    return out


def make_shadow_blob(w, h):
    surf = pygame.Surface((max(1, w), max(1, h)), pygame.SRCALPHA)
    pygame.draw.ellipse(surf, (10, 12, 8, 100), (0, 0, max(1, w), max(1, h)))
    return surf


def make_character_frames(base_imgs):
    """base_imgs: dict facing -> Surface dasar (sudah diskalakan ke CHAR_H).
    TX_Player.png cuma menyediakan 1 gambar statis per arah hadap, jadi
    animasi "jalan" disimulasikan lewat sedikit gerakan naik-turun (hop) per
    frame — bayangannya sendiri digambar terpisah & tetap diam di tanah,
    sehingga gerakannya tetap terlihat jelas per arah (depan/belakang/samping)."""
    lifts = (0, 3, 0, 5)  # px terangkat, per frame animasi jalan
    out = {}
    for facing, img in base_imgs.items():
        w, h = img.get_size()
        frames = []
        for lift in lifts:
            canvas = pygame.Surface((w, h + CHAR_ANIM_PAD), pygame.SRCALPHA)
            canvas.blit(img, (0, CHAR_ANIM_PAD - lift))
            frames.append(canvas)
        out[facing] = frames
    return out


# ---------------------------------------------------------------------------
# Assets: dimuat & dipotong dari sprite sheet asli saat startup
# ---------------------------------------------------------------------------
class Assets:
    def __init__(self):
        plant_sheet = _load_sheet("assets\\TX_Plant.png")
        shadow_plant_sheet = _load_sheet("assets\\TX_Shadow_Plant.png")
        props_sheet = _load_sheet("assets\\TX_Props.png")
        shadow_sheet = _load_sheet("assets\\TX_Shadow.png")
        player_sheet = _load_sheet("assets\\TX_Player.png")
        grass_sheet = _load_sheet("assets\\TX_Tileset_Grass.png")

        # --- tanah rumput (dipotong dari area rumput bersih di tileset) ---
        grass_swatches = [(152, 4, 184, 36), (188, 8, 220, 40), (216, 38, 248, 70)]
        self.grass = [
            pygame.transform.scale(_crop(grass_sheet, box), (CELL, CELL))
            for box in grass_swatches
        ]

        # --- pohon (dipakai utk petak TREE, penghalang) ---
        self.trees, self.tree_shadows = [], []
        for k in TREE_KEYS:
            img = _crop(plant_sheet, PLANT_BOXES[k])
            sh = _crop(shadow_plant_sheet, SHADOW_PLANT_BOXES[k])
            img2, sh2 = _scaled_pair(img, sh, CELL * TREE_TARGET_H)
            self.trees.append(img2)
            self.tree_shadows.append(sh2)

        # --- semak (dipakai utk petak BUSH, bisa dilewati tapi melambat) ---
        self.bushes, self.bush_shadows = [], []
        for k in BUSH_KEYS:
            img = _crop(plant_sheet, PLANT_BOXES[k])
            sh = _crop(shadow_plant_sheet, SHADOW_PLANT_BOXES[k])
            img2, sh2 = _scaled_pair(img, sh, CELL * BUSH_TARGET_H)
            self.bushes.append(img2)
            self.bush_shadows.append(sh2)

        # --- properti kecil (peti/kotak/guci/batu) — pengganti "rumah" ---
        self.props, self.prop_shadows = {}, {}
        for k in PROP_KEYS:
            img = _crop(props_sheet, PROPS_BOXES[k])
            sh = _crop(shadow_sheet, SHADOW_PROPS_BOXES[k])
            img2, sh2 = _scaled_pair(img, sh, CELL * PROP_TARGET_H[k])
            self.props[k] = img2
            self.prop_shadows[k] = sh2
        self.prop_kinds = PROP_KEYS

        # --- karakter (pemain & musuh, dari TX_Player.png) ---
        player_base = {
            facing: _scaled_pair(
                _crop(player_sheet, PLAYER_BOXES[facing]),
                _crop(player_sheet, PLAYER_BOXES["shadow"]),
                CHAR_H, smooth=False,
            )[0]
            for facing in ("front", "back", "side")
        }

        self.player_frames = make_character_frames(player_base)

        # --- musuh roster (optimasi.py): sprite SAMA, cuma warna beda tiap karakter ---
        self.roster_frames = []
        for color in ENEMY_COLORS:
            tinted = {f: tint_surface(img, (*color, 255)) for f, img in player_base.items()}
            self.roster_frames.append(make_character_frames(tinted))

        shadow_crop = _crop(player_sheet, PLAYER_BOXES["shadow"])
        front_crop = _crop(player_sheet, PLAYER_BOXES["front"])
        _, self.char_shadow = _scaled_pair(front_crop, shadow_crop, CHAR_H, smooth=False)


# ---------------------------------------------------------------------------
# Util grid
# ---------------------------------------------------------------------------
def in_bounds(r, c):
    return 0 <= r < ROWS and 0 <= c < COLS


def is_passable(grid, r, c):
    return in_bounds(r, c) and grid[r][c] not in (TREE, PROP)


RIVER = None   # sungai.RiverWorld aktif (di-set Game.new_map); None = biaya statis


def terrain_cost(grid, r, c):
    t = grid[r][c]
    if t in sungai.RIVER_TILES:   # biaya sungai DIAMBIL DARI KB lewat ASK (dinamis: pasang, kayu tenggelam)
        return RIVER.cost(r, c) if RIVER is not None else sungai.static_cost(t)
    return BUSH_COST if t == BUSH else 1


ORTH = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DIAG = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def neighbors_of(grid, r, c, diagonal):
    dirs = ORTH + DIAG if diagonal else ORTH
    out = []
    for dr, dc in dirs:
        nr, nc = r + dr, c + dc
        if not is_passable(grid, nr, nc):
            continue
        if dr != 0 and dc != 0:
            if not is_passable(grid, r + dr, c) or not is_passable(grid, r, c + dc):
                continue
        out.append((nr, nc))
    return out


def move_cost(grid, r, c, nr, nc):
    base = terrain_cost(grid, nr, nc)
    diagonal = (r != nr and c != nc)
    return base * math.sqrt(2) if diagonal else base


HEURISTICS = {
    "manhattan": lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1]),
    "euclidean": lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1]),
    "chebyshev": lambda a, b: max(abs(a[0] - b[0]), abs(a[1] - b[1])),
    "octile": lambda a, b: (
        (lambda dx, dy: (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy))(
            abs(a[0] - b[0]), abs(a[1] - b[1])
        )
    ),
    "zero": lambda a, b: 0,
}


def search(grid, start, goal, diagonal, heuristic_fn, blocked=None):
    """A* generik; UCS = A* dengan heuristik nol. `blocked` (opsional) = himpunan sel yang tidak
    boleh dilewati (dipakai multi-agent untuk komitmen "memutar"); start/goal tidak pernah diblokir. Selain jalur, hasilnya memuat
    data debug: 'visited' (node yang di-expand, berurutan), 'frontier' (open list
    yang belum di-expand) dan 'info' {node: (urutan, g, h, induk)}."""
    t0 = time.perf_counter()
    g_score = {start: 0.0}
    came_from = {}
    counter = 0
    open_heap = [(heuristic_fn(start, goal), counter, start)]
    closed = set()
    visited = []
    info = {}
    generated = 1  # berapa kali node dimasukkan ke open list
    nodes_expanded = 0

    def pack(path, cost):
        frontier = []
        for _, _, n in open_heap:
            if n not in closed and n not in info:
                info[n] = (None, g_score[n], heuristic_fn(n, goal), came_from.get(n))
                frontier.append(n)
        return {
            "path": path,
            "cost": cost,
            "nodes": nodes_expanded,
            "time_ms": (time.perf_counter() - t0) * 1000,
            "visited": visited,
            "frontier": frontier,
            "info": info,
            "generated": generated,
            "start": start,
            "goal": goal,
        }

    while open_heap:
        f, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)
        nodes_expanded += 1
        visited.append(current)
        info[current] = (nodes_expanded, g_score[current], heuristic_fn(current, goal), came_from.get(current))

        if current == goal:
            path = [current]
            k = current
            while k in came_from:
                k = came_from[k]
                path.append(k)
            path.reverse()
            return pack(path, g_score[current])

        for nr, nc in neighbors_of(grid, *current, diagonal):
            nb = (nr, nc)
            if nb in closed or (blocked and nb in blocked and nb != goal):
                continue
            g2 = g_score[current] + move_cost(grid, current[0], current[1], nr, nc)
            if nb not in g_score or g2 < g_score[nb] - 1e-9:
                g_score[nb] = g2
                came_from[nb] = current
                counter += 1
                generated += 1
                heapq.heappush(open_heap, (g2 + heuristic_fn(nb, goal), counter, nb))

    return pack(None, math.inf)


# ---------------------------------------------------------------------------
# Pembuatan peta
# ---------------------------------------------------------------------------
def blank_grid():
    return [[GRASS] * COLS for _ in range(ROWS)]


def place_props(g):
    """Sebar properti kecil (peti/kotak/guci) satu-petak sebagai penghalang —
    tidak ada lagi bentuk bangunan/rumah."""
    count = 14
    placed = tries = 0
    while placed < count and tries < 300:
        tries += 1
        r = random.randint(1, ROWS - 2)
        c = random.randint(1, COLS - 2)
        if g[r][c] != GRASS:
            continue
        g[r][c] = PROP
        placed += 1


def place_trees(g):
    count = 34
    placed = tries = 0
    while placed < count and tries < 400:
        tries += 1
        r, c = random.randint(0, ROWS - 1), random.randint(0, COLS - 1)
        if g[r][c] != GRASS:
            continue
        g[r][c] = TREE
        placed += 1


def place_bush_patches(g, keep_away):
    """Semak berupa beberapa LINGKARAN terpisah (bukan lagi satu jalur panjang).
    Tiap lingkaran bisa dilewati tapi mahal (BUSH_COST), jadi pathfinder harus
    memilih: menerobos semak atau memutar lewat rumput. Di sinilah beda
    heuristik terlihat (jumlah node, bentuk jalur, biaya).
    Lingkaran pertama sengaja di tengah-atas peta (di jalur lurus menuju
    musuh); sisanya acak dan tidak saling menempel."""
    circles = []  # (baris pusat, kolom pusat, jari-jari)
    target = random.randint(*BUSH_PATCH_COUNT)
    tries = 0
    while len(circles) < target and tries < 300:
        tries += 1
        rad = random.uniform(*BUSH_RADIUS)
        if not circles:
            cr, cc = random.randint(1, 2), COLS // 2 + random.randint(-3, 3)
        else:
            m = math.ceil(rad)  # pusat dijaga agar lingkaran utuh di dalam peta
            cr, cc = random.randint(m, ROWS - 1 - m), random.randint(m, COLS - 1 - m)
        if any(math.hypot(cr - sr, cc - sc) < rad + 2.5 for sr, sc in keep_away):
            continue  # jangan menutupi titik spawn
        if any(math.hypot(cr - r2, cc - c2) < rad + rad2 + 1.5 for r2, c2, rad2 in circles):
            continue  # sisakan celah rumput antar lingkaran
        circles.append((cr, cc, rad))
    for cr, cc, rad in circles:
        for r in range(ROWS):
            for c in range(COLS):
                if math.hypot(r - cr, c - cc) <= rad:
                    g[r][c] = BUSH

def count_passable(g):
    return sum(1 for r in range(ROWS) for c in range(COLS) if g[r][c] not in (TREE, PROP))


def largest_component_size(g):
    seen = [[False] * COLS for _ in range(ROWS)]
    best = 0
    for r0 in range(ROWS):
        for c0 in range(COLS):
            if g[r0][c0] in (TREE, PROP) or seen[r0][c0]:
                continue
            size = 0
            stack = [(r0, c0)]
            seen[r0][c0] = True
            while stack:
                cr, cc = stack.pop()
                size += 1
                for dr, dc in ORTH:
                    nr, nc = cr + dr, cc + dc
                    if not in_bounds(nr, nc) or g[nr][nc] in (TREE, PROP) or seen[nr][nc]:
                        continue
                    seen[nr][nc] = True
                    stack.append((nr, nc))
            best = max(best, size)
    return best


FIXED_PLAYER_SPAWN = (ROWS // 2, 3)          # kiri, tengah vertikal, 3 petak dari tepi peta


def nearest_passable_cell(passable, tr, tc):
    return min(passable, key=lambda p: math.hypot(p[0] - tr, p[1] - tc))


def farthest_passable_cell(passable, frm):
    return max(passable, key=lambda p: max(abs(p[0] - frm[0]), abs(p[1] - frm[1])))


def bfs_steps(grid, start):
    """Jarak dalam LANGKAH (8 arah, sama dgn gerak pengejaran musuh) dari start ke tiap petak."""
    dist, q = {start: 0}, [start]
    for cur in q:
        for nb in neighbors_of(grid, cur[0], cur[1], True):
            if nb not in dist:
                dist[nb] = dist[cur] + 1
                q.append(nb)
    return dist


def generate_map():
    attempts = 0
    g = blank_grid()
    while True:
        g = blank_grid()
        place_bush_patches(g, [FIXED_PLAYER_SPAWN])
        place_props(g)
        place_trees(g)
        attempts += 1
        if largest_component_size(g) >= count_passable(g) * 0.85 or attempts >= 20:
            break
    sungai.carve_river(g)   # sungai vertikal di tengah: jembatan batu, kayu apung, air dalam, area pasang
    passable = [(r, c) for r in range(ROWS) for c in range(COLS) if g[r][c] not in (TREE, PROP)]
    return g, passable


# ---------------------------------------------------------------------------
# Game
# ---------------------------------------------------------------------------
class Game:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Kejar-Kejaran di Desa — A* vs UCS (Pygame)")
        self.fullscreen = False
        self.debug_mode = False      # overlay planner/pathfinding (node di-expand + jalur), tombol E
        self.show_panel = False      # pop up dashboard (debug biasa), tombol I
        # Transisi halus: semua digambar ke kanvas lebar penuh, lalu dipotong sesuai lebar jendela saat ini.
        self.panel_p = 0.0           # progres pop up 0..1 (menuju 1 bila show_panel)
        self.dbg_fade = 0.0          # progres fade overlay planner 0..1 (menuju 1 bila debug_mode)
        self.view_x = 0              # geser tampilan (mode layar penuh: peta dipusatkan)
        self._win_w = CLEAN_W
        self.canvas = pygame.Surface((SCREEN_W, SCREEN_H))
        self.screen = self.canvas
        self.window = pygame.display.set_mode((CLEAN_W, SCREEN_H))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 16)
        self.font_small = pygame.font.SysFont("consolas", 13)
        self.font_tiny = pygame.font.SysFont("consolas", 11)
        self.assets = Assets()
        
        self.font_bold = pygame.font.SysFont("consolas", 14, bold=True)
        self.font_title = pygame.font.SysFont("consolas", 18, bold=True)

        # state tampilan debug / dashboard
        self.label_mode = 0        # indeks LABEL_MODES (angka di petak saat debug), tombol L
        self._dbg_layer = None     # cache lapisan debug: dibangun ulang hanya saat hasil/label/target berubah
        self._dbg_key = None
        self.debug_target = None   # None = SEMUA musuh; angka = index musuh yang dipilih (tombol TAB)
        self.search_results = {}   # {idx musuh: hasil search() pemain -> musuh}, dihitung ulang otomatis
        self._search_key = None
        self._compare_key = None   # cache tabel perbandingan algoritma
        self._compare_rows = []
        self._dim_layer = pygame.Surface((MAP_W, MAP_H), pygame.SRCALPHA)
        self._dim_layer.fill((0, 0, 0, 70))           # redupkan peta saat debug supaya warna node menonjol
        self._bush_tint = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
        self._bush_tint.fill((10, 50, 25, 85))        # alas gelap tipis di petak semak

        self.algo = "astar"          # "astar" | "ucs"
        self.heuristic = "octile"
        self.diagonal = True
        self.debug_mode = False      # tampilkan node yang di-expand + jalur

        self.fullscreen = False

        self.toast_text = ""
        self.toast_until = 0.0

        # --- pertarungan (dipicu saat pemain bersentuhan dengan musuh, lihat check_enemy_contact) ---
        self.in_combat = False
        self.combat = None            # pertarungan.CombatState
        self.combat_log = []          # beberapa baris log aksi terakhir (ditampilkan di modal)
        self.combat_debug = None      # hasil choose_npc_action() terakhir -> overlay debug
        self.combat_algo = "alphabeta"          # "minimax" | "alphabeta" | "early_stop" | "expectimax"
        self.combat_depth = 4
        self.combat_eval = "hp_diff"            # kunci ke combat.EVAL_FUNCTIONS
        self.combat_pending_action = None       # aksi NPC yg sudah diputuskan, menunggu delay sebelum dieksekusi
        self.combat_turn_timer = 0.0
        self.combat_enemy_idx = None             # index musuh di self.enemies yang sedang dilawan
        self._multi_eval_fn = None                # gaya tarung musuh saat ini (cuma dipakai kalau combat_enemy_idx terisi)

        # --- banyak musuh: Local Search (Hill Climbing/SA) & CSP (lihat optimasi.py) ---
        self.player_stats = optimasi.DEFAULT_PLAYER_STATS   # naik tiap menang (reward)
        self.enemies = []            # [{"idx","pos","alive"}] - diisi spawn_enemies()
        self.auto_mode = False
        self.auto_path = None
        self.auto_timer = 0.0
        self.last_search_info = None # hasil Local Search/CSP terakhir -> panel (draw_opt_panel), tombol P / C
        self.csp_margin_idx = 0      # tombol C: tiap tekan memakai margin berikutnya dari CSP_MARGINS
        self.carry_hp = None         # HP awal duel berikutnya (None = penuh); lihat optimasi.POST_FIGHT_RECOVERY
        self.auto_force = False      # True = rem prediksi-kalah Mode Otomatis dilewati (tekan O lagi)
        self.river = None            # sungai.RiverWorld (KB + waktu + pasang), dibuat di new_map()
        self.planner = PLANNERS[0]   # planner rute Mode Otomatis: PDDL | A* | MEU (tombol U)
        self.mas = mas.MultiAgentSystem(mas.INDEPENDENT)   # perilaku kolektif musuh (tombol M), lihat mas.py
        self._auto_key = self._mdp_key = self._mdp = None
        
        # arah hadap & animasi
        self.player_facing = "front"
        self.player_last_move = -9999.0

        # pra-render variasi tekstur tetap acak per-tile agar konsisten
        self.grass_variant = [[random.randint(0, 2) for _ in range(COLS)] for _ in range(ROWS)]
        self.bush_variant = [[random.randint(0, len(self.assets.bushes) - 1) for _ in range(COLS)] for _ in range(ROWS)]
        self.tree_variant = [[random.randint(0, len(self.assets.trees) - 1) for _ in range(COLS)] for _ in range(ROWS)]
        self.prop_variant = [[random.choice(self.assets.prop_kinds) for _ in range(COLS)] for _ in range(ROWS)]

        self.new_map()

    # ---------------- Map lifecycle ----------------
    def new_map(self):
        global RIVER
        self.grid, self.passable = generate_map()
        self.river = RIVER = sungai.RiverWorld(self.grid, seed=random.randrange(1 << 30))
        self.mas.reset()             # papan pesan, komitmen & metrik MAS berlaku per peta
        self._auto_key = self._mdp_key = None
        self.player = nearest_passable_cell(self.passable, *FIXED_PLAYER_SPAWN)
        self.player_stats = optimasi.DEFAULT_PLAYER_STATS
        self.spawn_enemies()
        self.debug_target = None
        self._search_key = None
        self.refresh_search()
        self.auto_mode = False
        self.auto_path = None
        self.last_search_info = None   # hasil lama tidak berlaku utk peta baru
        self.carry_hp, self.auto_force = None, False

    def spawn_enemies(self):
        """Sebar ENEMY_ROSTER (optimasi.py) di petak yang bisa dilewati — minimal
        ENEMY_MIN_DIST_FROM_PLAYER petak dari spawn pemain & saling berjauhan."""
        n = len(optimasi.ENEMY_ROSTER)
        self.enemies = []
        for i in range(n):
            self.enemies.append(self._new_enemy_entry(i, self._random_enemy_position(ring_idx=i)))

    def _random_enemy_position(self, exclude_enemy=None, ring_idx=None):
        """Cari 1 posisi acak yang SAH — konstrain sama persis dgn spawn_enemies:
        >=ENEMY_MIN_DIST_FROM_PLAYER dari spawn pemain, >=3 dari musuh lain
        yg masih hidup. Dipakai saat spawn awal
        DAN saat reposisi musuh setelah pemain kalah/seri lawan dia."""
        others = [e for e in self.enemies if e is not exclude_enemy and e.get("alive", True)]
        # CINCIN JARAK: musuh ke-ring_idx ditaruh ~ BASE + idx*STEP langkah dari pemain, jadi
        # yang paling mudah (idx kecil) paling dekat & tiba duluan; yang tersulit paling jauh.
        if ring_idx is not None:
            dist = bfs_steps(self.grid, nearest_passable_cell(self.passable, *FIXED_PLAYER_SPAWN))
            target = ENEMY_RING_BASE + ring_idx * ENEMY_RING_STEP
            for tol in range(ENEMY_RING_TOL, ENEMY_RING_TOL + 4):   # longgarkan bertahap kalau peta padat
                cand = [p for p, d in dist.items() if abs(d - target) <= tol and self._spawnable(p)
                        and all(math.hypot(p[0] - o["pos"][0], p[1] - o["pos"][1]) >= 3 for o in others)]
                if cand:
                    return random.choice(cand)
        for _ in range(600):
            r, c = random.randint(1, ROWS - 2), random.randint(1, COLS - 2)
            pos = nearest_passable_cell(self.passable, r, c)
            if not self._spawnable(pos):
                continue
            if math.hypot(pos[0] - FIXED_PLAYER_SPAWN[0], pos[1] - FIXED_PLAYER_SPAWN[1]) < ENEMY_MIN_DIST_FROM_PLAYER:
                continue
            if any(math.hypot(pos[0] - o["pos"][0], pos[1] - o["pos"][1]) < 3 for o in others):
                continue
            return pos
        # peta terlalu padat & 600 percobaan gagal -> longgarkan jarak antar musuh,
        # tapi jarak minimum ke pemain TETAP dijaga
        for _ in range(200):
            pos = nearest_passable_cell(self.passable, random.randint(1, ROWS - 2), random.randint(1, COLS - 2))
            if math.hypot(pos[0] - FIXED_PLAYER_SPAWN[0], pos[1] - FIXED_PLAYER_SPAWN[1]) >= ENEMY_MIN_DIST_FROM_PLAYER and self._spawnable(pos):
                return pos
        return nearest_passable_cell(self.passable, random.randint(1, ROWS - 2), random.randint(1, COLS - 2))

    @staticmethod
    def _new_enemy_entry(idx, pos):
        return {"idx": idx, "pos": pos, "alive": True,
                "facing": "front", "last_move": 0.0, "flip": False,
                "path": None, "wait": 0}

    def alive_enemies(self):
        return [e for e in self.enemies if e["alive"]]

    def is_locked(self, idx):
        """CSP di gameplay: musuh TERKUNCI selama kekuatan pemain < LOCK_MARGIN x kekuatan musuh
        (syarat yang sama dgn domain CSP di optimasi.py). Menang -> stat naik -> kunci terbuka.
        Musuh terkunci tidak mengejar, tidak dipilih Mode Otomatis, dan tidak memulai duel."""
        return optimasi.is_locked(self.player_stats, optimasi.ENEMY_ROSTER[idx])

    def check_enemy_contact(self):
        if self.in_combat:
            return
        for e in self.enemies:
            if e["alive"] and e["pos"] == self.player:
                if self.is_locked(e["idx"]):
                    self.show_toast(f"{optimasi.ENEMY_ROSTER[e['idx']].name} TERKUNCI — stat belum cukup (syarat CSP)", duration=1.5)
                    continue
                self.start_multi_combat(e["idx"])
                return

    def start_multi_combat(self, enemy_idx):
        enemy_stats = optimasi.ENEMY_ROSTER[enemy_idx]
        combat.PLAYER_STATS_OVERRIDE = self.player_stats
        combat.NPC_STATS_OVERRIDE = enemy_stats
        self.combat_enemy_idx = enemy_idx
        self.in_combat = True
        self._multi_eval_fn = optimasi.ENEMY_EVAL_FN[enemy_idx]   # gaya tarung musuh ini, TIDAK menimpa self.combat_eval
        self.combat = combat.new_combat(player_hp=self.carry_hp, npc_starts=False)   # pemain menyerang duluan (kontak terjadi karena pemain/musuh bertemu)
        self.combat_log = [f"{enemy_stats.name} menghadang — pertarungan dimulai!"]
        self.combat_debug = None
        self.combat_pending_action = None
        if self.combat.to_move:
            self._combat_npc_decide()
        else:
            self._combat_preview_debug()

    def _combat_preview_debug(self):
        """Pemain jalan duluan -> isi kartu debug LANGSUNG saat duel mulai dengan
        pratinjau analisis NPC (seandainya NPC yang jalan sekarang), supaya overlay
        tidak kosong sebelum NPC mengambil keputusan nyata."""
        eval_fn = self._multi_eval_fn or combat.EVAL_FUNCTIONS[self.combat_eval]
        est = combat.NPC_STATS_OVERRIDE if self.combat_enemy_idx is not None else None
        _, dbg = combat.choose_npc_action(
            replace(self.combat, to_move=True), algorithm=self.combat_algo,
            depth=est.depth if est else self.combat_depth, eval_fn=eval_fn)
        dbg["preview"] = True
        self.combat_debug = dbg

    # ---------------- Respawn acak yang aman ----------------
    def _respawn_candidates(self):
        """Semua petak AMAN untuk respawn: rumput murni (bukan pohon, properti, semak, maupun
        tile sungai batu/pasang/dalam/kayu), masih di dalam peta, tidak sedang ditempati musuh,
        dan TERHUBUNG ke wilayah awal (BFS) supaya pemain tidak lahir di kantong tertutup."""
        start = nearest_passable_cell(self.passable, *FIXED_PLAYER_SPAWN)
        reachable = bfs_steps(self.grid, start)
        occupied = {e["pos"] for e in self.enemies if e["alive"]}
        return [p for p in reachable
                if in_bounds(*p) and self.grid[p[0]][p[1]] == GRASS and p not in occupied]

    @staticmethod
    def _dist_to_nearest(pos, points):
        return min((math.hypot(pos[0] - q[0], pos[1] - q[1]) for q in points), default=math.inf)

    def pick_respawn_position(self):
        """Pilih posisi respawn: acak -> aman (grid) -> jauh dari semua musuh hidup.
        Maks RESPAWN_MAX_TRIES percobaan; kalau gagal, ambil petak aman TERJAUH dari musuh terdekat."""
        cands = self._respawn_candidates()
        if not cands:   # peta ekstrem: tidak ada rumput aman -> perilaku lama (spawn tetap)
            return nearest_passable_cell(self.passable, *FIXED_PLAYER_SPAWN)
        npcs = [e["pos"] for e in self.enemies if e["alive"]]
        if not npcs:
            return random.choice(cands)
        for _ in range(RESPAWN_MAX_TRIES):
            pos = random.choice(cands)
            if self._dist_to_nearest(pos, npcs) >= RESPAWN_MIN_NPC_DIST:
                return pos
        return max(cands, key=lambda p: self._dist_to_nearest(p, npcs))   # fallback

    def respawn(self):
        self.player = self.pick_respawn_position()
        self.player_facing = "front"
        self.auto_path = None       # rute Mode Otomatis lama tidak berlaku dari posisi baru
        self._search_key = None     # paksa hitung ulang jalur A*/UCS debug

    # ---------------- Search / stats ----------------
    # ---------------- Sungai dinamis (sungai.py): waktu, KB, planner PDDL, MDP/MEU ----------------
    def _spawnable(self, pos):
        """Musuh tidak boleh lahir di tile sungai (kayu akan langsung tenggelam / air dalam)."""
        return self.grid[pos[0]][pos[1]] not in sungai.RIVER_TILES

    def advance_river_time(self):
        """Satu TURN waktu sungai: pasang berganti, kayu tenggelam / muncul lagi.
        Perubahan biaya = REPLANNING TRIGGER (lihat _on_cost_update)."""
        if self.river is None or not self.river.has_river:
            return
        if self.river.advance():
            self._on_cost_update()

    def _on_cost_update(self):
        """Biaya tile berubah -> buang rute lama & cache pencarian; rute dihitung ulang (PDDL/A*)."""
        self.auto_path = None
        self._auto_key = None
        self._search_key = None

    def river_on_enter(self, r, c):
        """TELL(KB, SteppedOn(x,y,t)) saat SIAPA PUN (pemain/musuh) menginjak sel kayu."""
        if self.river is not None and self.grid[r][c] == WOOD:
            if self.river.step_on(r, c):
                self.show_toast(f"Kayu diinjak — tenggelam {sungai.WOOD_RESPAWN_TURNS} turn (biaya 1 -> 5), lalu muncul lagi", duration=2.5)
                self._on_cost_update()

    # ---------------- SISTEM TURN (sistem waktu utama) ----------------
    def turn_cost(self, r, c):
        """Jumlah turn untuk MASUK ke tile (r,c) = biaya tile itu (dibaca dari KB untuk sungai)."""
        return sungai.turns_for_cost(terrain_cost(self.grid, r, c))

    def _tile_name(self, r, c):
        t = self.grid[r][c]
        if t in sungai.RIVER_TILES:
            return sungai.TILE_NAMES[t]
        return "Semak" if t == BUSH else "Rumput"

    def _pass_turns(self, n):
        """Majukan `n` turn. Tiap turn: semua musuh hidup melangkah (atau menunggu bila sedang
        melewati tile berbiaya tinggi), lalu waktu sungai maju 1 tick (pasang berganti, kayu
        tenggelam / muncul lagi). Berhenti lebih awal kalau duel dimulai."""
        for _ in range(n):
            if self.in_combat:
                break
            self.mas.plan_turn(self._mas_views(), self._mas_env())   # koordinasi musuh (no-op di mode Independen)
            for e in self.enemies:
                if e["alive"]:
                    self._step_single_enemy(e)
            self.advance_river_time()
            self.check_enemy_contact()

    def _neighbors_fn(self):
        return lambda r, c: neighbors_of(self.grid, r, c, self.diagonal)

    # ---------------- Multi-Agent musuh (mas.py): Orchestrator + negosiasi sungai ----------------
    def _mas_views(self):
        return [mas.AgentView(e["idx"], optimasi.ENEMY_ROSTER[e["idx"]].name, e["pos"], e.get("wait", 0))
                for e in self.enemies if e["alive"]]

    def _mas_env(self):
        def plan(start, goal, blocked=frozenset()):
            res = search(self.grid, start, goal, self.diagonal, self.current_heuristic_fn(), blocked=blocked)
            return res["path"], res["cost"]
        wood = self.river.kb.wood
        return mas.Env(plan=plan,
                       turn_cost=lambda cell: self.turn_cost(cell[0], cell[1]),
                       wood_state=lambda cell: self.river.kb.wood_state(cell[0], cell[1], self.river.t) if cell in wood else None,
                       now=lambda: self.river.t,
                       goal=lambda: self.player)

    def cycle_mas_mode(self):
        self.mas.cycle_mode()
        self.show_toast(f"Musuh: {mas.MODE_LABELS[self.mas.mode]}", duration=2.0)

    def show_mas_board(self):
        """Tombol B: metrik MAS + pesan terakhir di Shared Message Board."""
        self.last_search_info = {"title": "MULTI-AGENT · PAPAN PESAN (Modul 10 & 11)", "lines": self.mas.summary_lines()}

    def _cost_hyp(self, r, c, high):
        """Biaya sel jika pasang = high (dipakai MDP). Non-sungai: semak 3 / lainnya 1."""
        t = self.grid[r][c]
        if t in sungai.RIVER_TILES:
            return self.river.cost_hyp(r, c, high)
        return BUSH_COST if t == BUSH else 1

    def _pddl_plan(self, start, goal):
        return sungai.plan_pddl(self.river, self._neighbors_fn(), start, goal,
                                lambda r, c: terrain_cost(self.grid, r, c),
                                cache_key=("pddl", self.diagonal, id(self.grid)))

    def _meu_path(self, start, goal):
        key = (goal, self.river.sunk_signature(), self.diagonal, id(self.grid))
        if self._mdp_key != key:
            cells = [(r, c) for r in range(ROWS) for c in range(COLS) if is_passable(self.grid, r, c)]
            self._mdp = sungai.RiverMDP(cells, self._neighbors_fn(), self._cost_hyp, goal).solve()
            self._mdp_key = key
        path, _ = self._mdp.rollout(start, self.river.high)
        return path if path and path[-1] == goal else None

    def _plan_path(self, start, goal):
        """Rute Mode Otomatis menurut planner aktif: PDDL (planner STRIPS atas state PDDL),
        A* (search biasa dgn biaya dari KB) atau MEU (kebijakan MDP). Dipanggil ulang otomatis
        saat biaya berubah (replanning trigger)."""
        if self.river is not None and self.river.has_river:
            if self.planner == "PDDL":
                res = self._pddl_plan(start, goal)
                if res["ok"]:
                    return res["path"]
            elif self.planner == "MEU":
                path = self._meu_path(start, goal)
                if path:
                    return path
        res = search(self.grid, start, goal, self.diagonal, self.current_heuristic_fn())
        return res["path"] or [start]

    def _path_costs(self, path):
        """(biaya dgn pasang SEKARANG, biaya-HARAPAN dgn pasang berantai Markov) utk sebuah jalur."""
        now = exp = 0.0
        pu, pd = self.river.p_up, self.river.p_down
        ph = 1.0 if self.river.high else 0.0
        for a, b in zip(path, path[1:]):
            f = math.sqrt(2) if (a[0] != b[0] and a[1] != b[1]) else 1.0
            now += f * terrain_cost(self.grid, b[0], b[1])
            ph = ph * (1 - pd) + (1 - ph) * pu                      # P(pasang tinggi) saat tiba di b
            exp += f * ((1 - ph) * self._cost_hyp(b[0], b[1], False) + ph * self._cost_hyp(b[0], b[1], True))
        return now, exp

    def cycle_planner(self):
        self.planner = PLANNERS[(PLANNERS.index(self.planner) + 1) % len(PLANNERS)]
        self._on_cost_update()
        self.show_toast(f"Planner Mode Otomatis: {self.planner}", duration=2.0)

    def show_river_kb(self):
        """Tombol K: aturan KB (FOL -> CNF), keadaan fluent sekarang, dan contoh ASK."""
        if self.river is None or not self.river.has_river:
            self.show_toast("Peta ini tidak punya sungai")
            return
        kb, w = self.river.kb, self.river
        fl, sk = w.wood_counts()
        lines = [(f"t={w.t} · pasang {'TINGGI' if w.high else 'RENDAH'} · kayu: {fl} apung, {sk} tenggelam", "acc")]
        lines += [(txt, "txt") for txt in kb.rules_text("cnf")]
        probes = {}
        for rr in range(ROWS):
            for cc in range(COLS):
                probes.setdefault(self.grid[rr][cc], (rr, cc))
        for tile in (TIDE, DEEP, ROCK, WOOD):
            if tile in probes:
                rr, cc = probes[tile]
                safe, cost = kb.ask(rr, cc, w.t)
                lines.append((f"ASK {sungai.TILE_NAMES[tile]}({rr},{cc}) -> aman={safe}, biaya={cost}",
                            "good" if safe else "bad"))
        lines.append(("TELL: tide(t,high) · step(x,y,t)   ASK: (aman?, biaya) sebelum A*", "dim"))
        self.last_search_info = {"title": "KB SUNGAI · FOL/CNF (Modul 07)", "lines": lines}

    def show_river_plan(self):
        """Tombol J: bandingkan rencana PDDL, A*, dan MEU (MDP) menuju musuh target."""
        if self.river is None or not self.river.has_river:
            self.show_toast("Peta ini tidak punya sungai")
            return
        target = self._easiest_alive_enemy() or (min(self.alive_enemies(), key=lambda e: math.hypot(
            e["pos"][0] - self.player[0], e["pos"][1] - self.player[1])) if self.alive_enemies() else None)
        if target is None:
            self.show_toast("Tidak ada musuh hidup sebagai target")
            return
        goal, w = target["pos"], self.river
        name = optimasi.ENEMY_ROSTER[target["idx"]].name
        t0 = time.perf_counter()
        pl = self._pddl_plan(self.player, goal)
        t_pl = (time.perf_counter() - t0) * 1000
        a_path = search(self.grid, self.player, goal, self.diagonal, self.current_heuristic_fn())["path"] or [self.player]
        t0 = time.perf_counter()
        m_path = self._meu_path(self.player, goal) or a_path
        t_m = (time.perf_counter() - t0) * 1000
        lines = [(f"Target: {name} di {goal} · t={w.t} · pasang {'TINGGI' if w.high else 'RENDAH'}", "acc")]
        n_wood = sum(1 for a in pl["plan"] if a.name == "STEP_ON_WOOD")
        pn, pe = self._path_costs(pl["path"])
        an, ae = self._path_costs(a_path)
        mn, me = self._path_costs(m_path)
        lines.append((f"PDDL: {len(pl['plan'])} aksi (STEP_ON_WOOD x{n_wood}) · biaya {pn:.1f} · harapan {pe:.1f} · {t_pl:.0f} ms", "good"))
        lines.append((f"A*  : {len(a_path) - 1} langkah · biaya {an:.1f} · harapan {ae:.1f}", "txt"))
        lines.append((f"MEU : {len(m_path) - 1} langkah · biaya {mn:.1f} · harapan {me:.1f} · {t_m:.0f} ms (MDP {self._mdp.iterations if self._mdp else 0} iter)", "txt"))
        shown = 0
        for a in pl["plan"]:
            if a.name == "STEP_ON_WOOD" and shown < 4:
                lines.append((f"  • STEP_ON_WOOD {a.frm} -> {a.to}", "dim"))
                shown += 1
        lines.append((f"Planner Mode Otomatis: {self.planner} (U = ganti)", "dim"))
        lines.append(("harapan = jalur tetap; MEU dijalankan sbg kebijakan (replan tiap tick)", "dim"))
        self.last_search_info = {"title": "RENCANA · PDDL vs A* vs MEU (Modul 08/09)", "lines": lines}

    def draw_river_badge(self):
        """Lencana kiri-atas peta: pasang, waktu, planner, kondisi kayu."""
        if self.river is None or not self.river.has_river or self.in_combat:
            return
        w = self.river
        fl, sk = w.wood_counts()
        high = w.high
        box = pygame.Surface((236, 56), pygame.SRCALPHA)
        box.fill((22, 34, 26, 215))
        self.screen.blit(box, (12, 12))
        pygame.draw.rect(self.screen, (44, 61, 47), (12, 12, 236, 56), 2)
        col = (120, 190, 240) if high else (215, 195, 140)
        self.screen.blit(self.font_small.render(f"Pasang: {'TINGGI' if high else 'RENDAH'}   t={w.t}", True, col), (20, 16))
        self.screen.blit(self.font_tiny.render(f"Planner: {self.planner} · kayu {fl} apung / {sk} tenggelam", True, (200, 215, 195)), (20, 34))
        mt = self.mas.metrics
        self.screen.blit(self.font_tiny.render(f"Musuh [M]: {mas.MODE_SHORT[self.mas.mode]} · jebakan kayu {mt.sunk_entries}", True, (255, 220, 110)), (20, 49))

    def _draw_river_tile(self, x, y, r, c, tile):
        """Gambar tile sungai ORGANIK: sudut membulat di tepi darat, warna air bertingkat menurut
        jarak ke pantai, riak beranimasi, batu & kayu berbentuk tidak seragam (acak deterministik)."""
        w = self.river
        st = w.style.get((r, c)) or {"depth": 0, "land": (False, False, False, False)}
        n_land, s_land, w_land, e_land = st["land"]
        depth = st["depth"]
        rect = pygame.Rect(x, y, CELL, CELL)
        rad = int(CELL * 0.5)
        corners = dict(border_top_left_radius=rad if (n_land and w_land) else 0,
                        border_top_right_radius=rad if (n_land and e_land) else 0,
                        border_bottom_left_radius=rad if (s_land and w_land) else 0,
                        border_bottom_right_radius=rad if (s_land and e_land) else 0)
        h = (r * 73856093 ^ c * 19349663) & 0xFFFF
        tick = pygame.time.get_ticks() / 1000.0
        water = ((88, 160, 206), (60, 126, 182), (42, 98, 158), (30, 76, 134))[depth]
        foam = (206, 228, 240)
        scr = self.screen

        if tile == TIDE and not w.high:
            pygame.draw.rect(scr, (204, 184, 128), rect, **corners)
            for k in range(4):
                px = x + 5 + ((h >> k) * 7 + k * 11) % (CELL - 10)
                py = y + 5 + ((h >> (k + 2)) * 5 + k * 13) % (CELL - 10)
                pygame.draw.circle(scr, (176, 156, 100), (px, py), 1 + (h >> k) % 2)
        elif tile == TIDE:
            pygame.draw.rect(scr, (92, 158, 204), rect, **corners)
            off = int(math.sin(tick * 2.2 + h) * 3)
            pygame.draw.line(scr, (150, 200, 232), (x + 5, y + CELL // 2 + off), (x + CELL - 6, y + CELL // 2 + off), 2)
        else:
            pygame.draw.rect(scr, water, rect, **corners)
            for k in range(2):
                ox = int((tick * (10 + 4 * k) + h * (k + 1)) % (CELL - 12))
                oy = 6 + ((h >> (3 * k)) % (CELL - 14))
                pygame.draw.line(scr, tuple(min(255, v + 34) for v in water),
                                 (x + 4 + ox, y + oy), (x + 4 + ox + 8 + 3 * k, y + oy), 2)

        edge = foam if tile != TIDE or w.high else (150, 128, 84)
        for flag, p0, p1 in ((n_land, (x + 2, y + 1), (x + CELL - 3, y + 1)),
                             (s_land, (x + 2, y + CELL - 2), (x + CELL - 3, y + CELL - 2)),
                             (w_land, (x + 1, y + 2), (x + 1, y + CELL - 3)),
                             (e_land, (x + CELL - 2, y + 2), (x + CELL - 2, y + CELL - 3))):
            if flag:
                pygame.draw.line(scr, edge, p0, p1, 2)

        cx, cy = x + CELL // 2, y + CELL // 2
        if tile == ROCK:
            def blob(scale, dx, dy):
                pts = []
                for k in range(9):
                    ang = k * 2 * math.pi / 9
                    rr = CELL * 0.34 * scale * (0.82 + 0.36 * (((h >> k) & 3) / 3.0))
                    pts.append((cx + dx + math.cos(ang) * rr * 1.1,
                                cy + dy + math.sin(ang) * rr * 0.85))
                return pts
            pygame.draw.polygon(scr, (24, 56, 100), blob(1.05, 1, 4))
            pygame.draw.polygon(scr, (116, 118, 126), blob(1.0, 0, 0))
            pygame.draw.polygon(scr, (156, 158, 164), blob(0.62, -2, -3))
            pygame.draw.circle(scr, (96, 132, 84), (cx + 5 - (h % 5), cy + 4), 3)
        elif tile == WOOD:
            state = w.kb.wood_state(r, c, w.t)
            ang = (((h % 31) - 15) * math.pi / 180.0)
            if state != "sunk":
                ang += math.sin(tick * 1.6 + h) * 0.04
            bob = math.sin(tick * 2.0 + h) * 1.5 if state != "sunk" else 0
            half_l, half_t = CELL * 0.43, CELL * 0.17

            def rot(px, py):
                return (cx + px * math.cos(ang) - py * math.sin(ang),
                        cy + bob + px * math.sin(ang) + py * math.cos(ang))

            body = [rot(-half_l, -half_t), rot(half_l, -half_t),
                    rot(half_l, half_t), rot(-half_l, half_t)]
            if state == "sunk":
                pygame.draw.polygon(scr, (44, 56, 86), body)
                pygame.draw.polygon(scr, (84, 66, 42), body, 1)
                rem = w.kb.sunk_remaining(r, c, w.t)          # hitung mundur turn sampai kayu muncul lagi
                if rem:
                    lbl = self.font_tiny.render(str(rem), True, (210, 224, 240))
                    scr.blit(lbl, (cx - lbl.get_width() // 2, cy - lbl.get_height() // 2))
            else:
                pygame.draw.polygon(scr, (88, 58, 30), [(px, py + 3) for px, py in body])
                pygame.draw.polygon(scr, (152, 102, 54), body)
                pygame.draw.line(scr, (190, 138, 82),
                                 rot(-half_l + 3, -half_t + 3),
                                 rot(half_l - 3, -half_t + 3), 2)
                ex, ey = rot(half_l, 0)
                pygame.draw.ellipse(scr, (196, 150, 94),
                                    pygame.Rect(ex - 3, ey - half_t, 6, half_t * 2))
                pygame.draw.ellipse(scr, (120, 80, 42),
                                    pygame.Rect(ex - 3, ey - half_t, 6, half_t * 2), 1)

    def current_heuristic_fn(self):
        return HEURISTICS["zero"] if self.algo == "ucs" else HEURISTICS[self.heuristic]

    def refresh_search(self):
        """Hitung jalur pemain -> TIAP musuh hidup (algoritma/heuristik aktif). Hanya
        dihitung ulang kalau posisi pemain/musuh, algoritma, heuristik, gerak diagonal
        atau peta berubah, jadi aman dipanggil tiap frame."""
        alive = tuple((e["idx"], e["pos"]) for e in self.enemies if e["alive"])
        key = (self.player, alive, self.algo, self.heuristic, self.diagonal, id(self.grid),
               self.river.version if self.river else 0)
        if key == self._search_key:
            return
        self._search_key = key
        fn = self.current_heuristic_fn()
        self.search_results = {idx: search(self.grid, self.player, pos, self.diagonal, fn)
                            for idx, pos in alive}
        if self.debug_target not in self.search_results:
            self.debug_target = None   # musuh yang dipilih sudah mati -> kembali ke SEMUA

    def debug_selection(self):
        """[(idx musuh, hasil search)] yang sedang ditampilkan di debug (satu / semua)."""
        if self.debug_target is not None and self.debug_target in self.search_results:
            return [(self.debug_target, self.search_results[self.debug_target])]
        return sorted(self.search_results.items())

    def debug_target_label(self):
        if self.debug_target is None:
            return "Semua musuh"
        return optimasi.ENEMY_ROSTER[self.debug_target].name

    def cycle_debug_target(self):
        """TAB: Semua -> musuh hidup pertama -> ... -> terakhir -> Semua."""
        options = [None] + sorted(self.search_results)
        i = options.index(self.debug_target) if self.debug_target in options else 0
        self.debug_target = options[(i + 1) % len(options)]
        self.show_toast(f"Target debug: {self.debug_target_label()}")

    @staticmethod
    def enemy_color(idx):
        return ENEMY_COLORS[idx % len(ENEMY_COLORS)]

    def show_toast(self, msg, duration=0.9):
        self.toast_text = msg
        self.toast_until = time.perf_counter() + duration

    def _combat_npc_decide(self):
        eval_fn = self._multi_eval_fn or combat.EVAL_FUNCTIONS[self.combat_eval]
        est = combat.NPC_STATS_OVERRIDE if self.combat_enemy_idx is not None else None
        action, dbg = combat.choose_npc_action(
            self.combat, algorithm=self.combat_algo,
            depth=est.depth if est else self.combat_depth, eval_fn=eval_fn,
            mistake=est.mistake if est else 0.0)
        self.combat_debug = dbg
        self.combat_pending_action = action
        self.combat_turn_timer = COMBAT_TURN_DELAY
        self.combat_log.append(f"Giliran NPC... ({combat.ACTION_LABEL[action]}?)")

    def _combat_npc_resolve(self):
        action = self.combat_pending_action
        self.combat_pending_action = None
        self.combat, event = combat.apply_action(self.combat, action)
        self.combat_log.append(combat.describe_event(event))
        self._combat_check_end()

    def combat_player_action(self, action):
        if not self.in_combat or self.combat.to_move or self.combat_pending_action:
            return
        self.combat, event = combat.apply_action(self.combat, action)
        self.combat_log.append(combat.describe_event(event))
        if not self._combat_check_end() and self.combat.to_move:
            self._combat_npc_decide()

    def _poll_combat(self, dt):
        if not self.in_combat or self.combat_pending_action is None:
            return
        self.combat_turn_timer -= dt
        if self.combat_turn_timer <= 0:
            self._combat_npc_resolve()
    
    def _combat_check_end(self):
        """Kalau pertarungan sudah terminal: tampilkan hasil. Return True kalau
        sudah berakhir. Menang -> reward stat & musuh hilang dari peta."""
        if not self.combat.is_terminal():
            return False
        w = self.combat.winner()
        self.in_combat = False

        if self.combat_enemy_idx is not None:
            enemy = self.enemies[self.combat_enemy_idx]
            enemy_name = optimasi.ENEMY_ROSTER[self.combat_enemy_idx].name
            if w is False:   # pemain menang
                enemy["alive"] = False
                before = self.player_stats
                self.player_stats = optimasi.apply_reward(before)
                after = self.player_stats
                self.show_toast(
                    f"{enemy_name} dikalahkan! "
                    f"HP maks +{after.max_hp - before.max_hp}  "
                    f"Damage +{after.atk_min - before.atk_min}/+{after.atk_max - before.atk_max}  "
                    f"Peluang kena +{(after.hit_base - before.hit_base)*100:.0f}%/+{(after.hit_cap - before.hit_cap)*100:.0f}%",
                    duration=5.0)
                self.auto_path = None  # paksa hitung ulang rute/urutan Local Search
                self.carry_hp = optimasi.recover_hp(self.combat.player_hp, after.max_hp)   # None = HP penuh
                self.auto_force = False
            else:  # pemain kalah ATAU seri -> mundur dulu, kalau tidak bisa
                    # langsung ke-trigger lagi tiap frame krn masih nempel di sel musuh
                self.show_toast(f"Kalah lawan {enemy_name}. Coba lagi nanti." if w is True
                                else "Seri (HP imbang saat batas giliran habis).", duration=5.0)
                enemy["pos"] = self._random_enemy_position(exclude_enemy=enemy, ring_idx=enemy["idx"])
                enemy["path"] = None
                enemy["wait"] = 0
                self.respawn()   # SETELAH musuh dipindah, agar jarak aman dihitung dari posisi musuh terbaru
                self.carry_hp = None   # kalah/seri -> mundur ke spawn & pulih penuh
            combat.PLAYER_STATS_OVERRIDE = None
            combat.NPC_STATS_OVERRIDE = None
            self.combat_enemy_idx = None
            self._multi_eval_fn = None
            return True

        return True

    def toggle_auto_mode(self):
        if not self.auto_mode:
            self.auto_mode = True
            self.auto_force = False
            self.auto_path = None
            if not self.alive_enemies():
                self.auto_mode = False
                self.show_toast("Semua musuh sudah dikalahkan!")
                return
            self.show_toast("Mode Otomatis AKTIF — mengejar musuh termudah dulu")
            return
        self.auto_force = not self.auto_force
        self.auto_path = None
        if self.auto_force:
            self.show_toast("Mode Otomatis: lewati musuh yang diprediksi kalah")
        else:
            self.show_toast("Mode Otomatis: kembali ke target termudah yang bisa dicoba")

    # ---------------- Panel hasil Local Search & CSP (tombol P / C) ----------------
    def _alive_roster(self):
        """(ids, roster): index ENEMY_ROSTER & Stats dari musuh yang MASIH HIDUP."""
        ids = [e["idx"] for e in self.alive_enemies()]
        return ids, [optimasi.ENEMY_ROSTER[i] for i in ids]

    @staticmethod
    def _fmt_order(order, ids):
        """order lokal [2,0,1] + ids [0,1,3] -> '4 > 1 > 2' (nomor musuh = index roster + 1)."""
        return " > ".join(str(ids[k] + 1) for k in order)

    def run_local_search(self):
        """Tombol P: Hill Climbing & Simulated Annealing mencari urutan lawan terbaik atas
        musuh yang masih hidup, dibandingkan dengan brute-force (optimum pasti) dan urutan
        greedy yang dipakai Mode Otomatis. Biaya = HP terkuras (duel menang) + penalti
        (500 + HP musuh) tiap duel yang DIPREDIKSI kalah; prediksi mulai dari HP penuh."""
        ids, roster = self._alive_roster()
        if len(roster) < 2:
            self.show_toast("Local Search butuh minimal 2 musuh hidup")
            return
        base, n = self.player_stats, len(roster)
        detail = lambda o: optimasi.evaluate_order_detail(list(o), base, roster)
        cost_of = lambda o: detail(o)[0]

        t = time.perf_counter()
        hc_o, hc_c, _ = optimasi.hill_climbing(roster, base, restarts=12, seed=3)
        t_hc = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        sa_o, sa_c, _ = optimasi.simulated_annealing(roster, base, iterations=400, seed=3)
        t_sa = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        bf_o = min(itertools.permutations(range(n)), key=cost_of)
        bf_c = cost_of(bf_o)
        t_bf = (time.perf_counter() - t) * 1000
        gr_o = sorted(range(n), key=lambda k: optimasi.power(roster[k]))   # pilihan Mode Otomatis
        gr_c = cost_of(gr_o)

        f = lambda o: self._fmt_order(o, ids)
        col = lambda c: "good" if c <= bf_c + 1e-6 else "bad"
        gap = lambda c: "optimal" if c <= bf_c + 1e-6 else f"+{c - bf_c:.0f} dari optimal"
        win = lambda o: f"menang {detail(o)[1]}/{n}"
        self.last_search_info = {
            "title": "LOCAL SEARCH · urutan lawan terbaik",
            "lines": [
                (f"Hill Climbing : {f(hc_o)}", col(hc_c)),
                (f"   biaya {hc_c:.0f} · {win(hc_o)} · {t_hc:.0f} ms · {gap(hc_c)}", "dim"),
                (f"Sim. Annealing: {f(sa_o)}", col(sa_c)),
                (f"   biaya {sa_c:.0f} · {win(sa_o)} · {t_sa:.0f} ms · {gap(sa_c)}", "dim"),
                (f"Brute-force   : {f(bf_o)}", "acc"),
                (f"   biaya {bf_c:.0f} · {win(bf_o)} · {t_bf:.0f} ms · optimum pasti", "dim"),
                (f"Greedy (O)    : {f(gr_o)}", col(gr_c)),
                (f"   biaya {gr_c:.0f} · {win(gr_o)} · {gap(gr_c)}", "dim"),
                ("Angka = nomor musuh · Biaya = HP hilang + penalti kalah", "dim"),
                (f"Pemulihan HP antar duel: {optimasi.POST_FIGHT_RECOVERY:.0%} (optimasi.POST_FIGHT_RECOVERY)", "dim"),
            ],
        }

    def run_csp(self):
        """Tombol C: CSP (backtracking + MRV + LCV + AC-3) mencari urutan lawan yang SAH.
        Tiap tekan memakai margin syarat stat berikutnya (CSP_MARGINS), sehingga terlihat
        kapan soal feasible dan kapan AC-3 menolaknya sebelum backtracking jalan."""
        ids, roster = self._alive_roster()
        if not roster:
            self.show_toast("Semua musuh sudah dikalahkan!")
            return
        margin = CSP_MARGINS[self.csp_margin_idx % len(CSP_MARGINS)]
        self.csp_margin_idx += 1
        order, log = optimasi.backtracking_search(roster, self.player_stats, margin=margin)
        lines = [(f"Syarat: kekuatan pemain >= {margin} x kekuatan musuh", "dim")]
        if order is None:
            lines.append(("TIDAK ADA SOLUSI", "bad"))
            lines.append(("Tidak ada urutan yang memenuhi syarat stat minimum.", "txt"))
            if log["nodes"] == 0:
                lines.append(("Ditolak AC-3/domain awal: 0 node backtracking.", "acc"))
        else:
            base = self.player_stats
            cost = optimasi.evaluate_order(order, base, roster)
            gr_o = sorted(range(len(roster)), key=lambda k: optimasi.power(roster[k]))
            gr_c = optimasi.evaluate_order(gr_o, base, roster)
            lines.append((f"SOLUSI: {self._fmt_order(order, ids)}", "good"))
            lines.append((f"Biaya HP urutan ini {cost:.0f} (greedy {gr_c:.0f})", "txt"))
            lines.append(("CSP menjamin urutan SAH, bukan yang paling hemat.", "dim"))
        lines.append((f"Node {log['nodes']} · backtrack {log['backtracks']} · revisi AC-3 {log['ac3_revisions']}", "txt"))
        lines.append(("Tekan C lagi = margin berikutnya.", "dim"))
        self.last_search_info = {"title": "CSP · backtracking + MRV + LCV + AC-3", "lines": lines}

    def _easiest_alive_enemy(self):
        """Local Search (greedy): dari musuh yang masih hidup, pilih yang
        paling 'mudah' SAAT INI — dihitung ulang tiap kali dipanggil, jadi
        otomatis menyesuaikan begitu stat pemain naik (habis menang) atau ada
        musuh yang mati. optimasi.power() dipakai sbg skor kekuatan musuh;
        makin kecil = makin mudah."""
        alive = [e for e in self.alive_enemies() if not self.is_locked(e["idx"])]
        if not alive:
            return None
        if self.auto_force:
            hp_now = self.carry_hp if self.carry_hp is not None else self.player_stats.max_hp
            candidates = [e for e in alive if optimasi.predict_duel(self.player_stats, optimasi.ENEMY_ROSTER[e["idx"]], player_hp=hp_now)[0] > 0]
            if candidates:
                alive = candidates
        return min(alive, key=lambda e: optimasi.power(optimasi.ENEMY_ROSTER[e["idx"]]))

    def _step_single_enemy(self, e):
        """Satu turn musuh `e`: langkah A*/UCS menuju pemain. SISTEM TURN: setelah masuk tile berbiaya c,
        musuh menunggu c-1 turn berikutnya (sama seperti pemain). Tidak menumpuk dgn musuh lain."""
        if e.get("wait", 0) > 0:
            e["wait"] -= 1
            return
        blocked = self.mas.blocked_for(e["idx"])      # komitmen "memutar" hasil Orchestrator / negosiasi
        res = search(self.grid, e["pos"], self.player, self.diagonal, self.current_heuristic_fn(), blocked=blocked)
        if not res["path"] and blocked:               # tak ada jalan memutar -> fallback ke A* biasa
            res = search(self.grid, e["pos"], self.player, self.diagonal, self.current_heuristic_fn())
        path = res["path"] or [e["pos"]]
        if len(path) <= 1:
            return
        nxt = path[1]
        occupied_by_others = {o["pos"] for o in self.enemies if o["alive"] and o is not e}
        if nxt in occupied_by_others:
            return  # petak dituju lagi ditempati musuh lain -> tunggu
        dr, dc = nxt[0] - e["pos"][0], nxt[1] - e["pos"][1]
        e["facing"], e["flip"] = self._facing_from_delta(dr, dc)
        e["pos"] = nxt
        e["last_move"] = time.perf_counter()
        e["wait"] = self.turn_cost(nxt[0], nxt[1]) - 1
        self.mas.note_move(e["idx"], self.grid[nxt[0]][nxt[1]] == WOOD, e["wait"] + 1)   # metrik jebakan kayu
        self.river_on_enter(nxt[0], nxt[1])

    def _poll_auto_mode(self, dt):
        if not self.auto_mode or self.in_combat:
            return
        target_enemy = self._easiest_alive_enemy()
        if target_enemy is None:
            self.auto_mode = False
            self.auto_path = None
            self.show_toast("Mode Otomatis selesai — semua musuh terjangkau sudah dikalahkan!")
            return
        goal = target_enemy["pos"]
        key = (goal, self.river.version if self.river else 0, self.planner, self.diagonal)
        if not self.auto_path or self.auto_path[-1] != goal or self.auto_path[0] != self.player or key != self._auto_key:
            self.auto_path = self._plan_path(self.player, goal)   # PDDL / A* / MEU; ulang saat biaya berubah
            self._auto_key = key
        self.auto_timer += dt * 1000
        if self.auto_timer < AUTO_STEP_MS:
            return
        self.auto_timer = 0.0
        if len(self.auto_path) > 1:
            nr, nc = self.auto_path[1]
            if self.try_move_player(nr, nc) and self.auto_path:   # 1 langkah = c turn (c = biaya tile tujuan)
                self.auto_path.pop(0)
        self.check_enemy_contact()

    @staticmethod
    def _facing_from_delta(dr, dc):
        """Sprite 'side' sumbernya (TX_Player.png) secara alami menghadap
        KIRI, jadi flip=True dipakai saat bergerak ke KANAN (dc > 0)."""
        if dc != 0:
            return "side", dc > 0
        if dr > 0:
            return "front", False
        if dr < 0:
            return "back", False
        return "front", False

    def try_move_player(self, r, c):
        """Satu langkah pemain memakan `turn_cost` turn = biaya tile tujuan (rumput 1, semak 3,
        pasang 1/3, sungai dalam 5, kayu 1). Selama turn berjalan semua musuh melangkah dan waktu
        sungai maju (lihat _pass_turns)."""
        if not is_passable(self.grid, r, c):
            return False
        dr, dc = r - self.player[0], c - self.player[1]
        facing, flip = self._facing_from_delta(dr, dc)
        self.player_facing = facing
        if dc != 0:
            self._player_flip_state = flip
        cost = self.turn_cost(r, c)                  # biaya dibaca SEBELUM waktu maju
        self.player = (r, c)
        self.player_last_move = time.perf_counter()
        self.river_on_enter(r, c)
        if cost > 1:
            self.show_toast(f"{self._tile_name(r, c)}: {cost} turn", duration=1.2)
        self._pass_turns(cost)
        return True

    # ---------------- Drawing ----------------
    def draw_tile(self, r, c):
        """Lapisan tanah: selalu rumput. Semak (BUSH) kini digambar sebagai
        objek dekor di atas rumput (lihat _draw_bush_unit) supaya ikut
        di-y-sort dengan pohon/properti/karakter."""
        x, y = c * CELL, r * CELL
        img = self.assets.grass[self.grass_variant[r][c]]
        self.screen.blit(img, (x, y))
        if self.grid[r][c] in sungai.RIVER_TILES and self.river is not None:   # sungai: digambar prosedural
            self._draw_river_tile(x, y, r, c, self.grid[r][c])
            return
        if self.grid[r][c] == BUSH:  # batas lingkaran semak jadi terlihat jelas
            self.screen.blit(self._bush_tint, (x, y))

    def _draw_tree_unit(self, r, c):
        x, y = c * CELL, r * CELL
        idx = self.tree_variant[r][c]
        img = self.assets.trees[idx]
        sh = self.assets.tree_shadows[idx]
        base = (x + CELL // 2, y + CELL)
        # bayangan selalu digambar dulu (di bawah), lalu objeknya di atas -> pohon
        # tidak pernah tertutup bayangannya sendiri.
        self.screen.blit(sh, sh.get_rect(midbottom=base))
        self.screen.blit(img, img.get_rect(midbottom=base))

    def _draw_prop_unit(self, r, c):
        x, y = c * CELL, r * CELL
        kind = self.prop_variant[r][c]
        img = self.assets.props[kind]
        sh = self.assets.prop_shadows[kind]
        base = (x + CELL // 2, y + CELL)
        self.screen.blit(sh, sh.get_rect(midbottom=base))
        self.screen.blit(img, img.get_rect(midbottom=base))

    def _draw_bush_unit(self, r, c):
        x, y = c * CELL, r * CELL
        idx = self.bush_variant[r][c]
        img = self.assets.bushes[idx]
        sh = self.assets.bush_shadows[idx]
        base = (x + CELL // 2, y + CELL)
        self.screen.blit(sh, sh.get_rect(midbottom=base))
        self.screen.blit(img, img.get_rect(midbottom=base))

    def _draw_character_unit(self, cell, facing, last_move_time, frames_dict, flip):
        """Gambar bayangan lalu sprite karakter, presisi menempel di kaki
        (tanpa offset satu blok) — bayangan tidak pernah menutupi sprite
        pemiliknya karena selalu digambar duluan (lapisan lebih bawah)."""
        r, c = cell
        base = (c * CELL + CELL // 2, r * CELL + CELL)
        shadow = self.assets.char_shadow
        self.screen.blit(shadow, shadow.get_rect(midbottom=base))

        img = self._anim_frame(facing, last_move_time, frames_dict)
        if flip:
            img = pygame.transform.flip(img, True, False)
        self.screen.blit(img, img.get_rect(midbottom=base))

    def _draw_enemy_marker_unit(self, enemy):
        """Musuh dari roster banyak-musuh (optimasi.py): sprite SAMA dgn karakter
        lain (TX_Player.png), cuma warnanya beda per musuh (lihat Assets.roster_frames),
        + nama di bawahnya."""
        stats = optimasi.ENEMY_ROSTER[enemy["idx"]]
        frames = self.assets.roster_frames[enemy["idx"] % len(self.assets.roster_frames)]
        self._draw_character_unit(enemy["pos"], enemy.get("facing", "front"),
                                    enemy.get("last_move", 0.0), frames, enemy.get("flip", False))
        r, c = enemy["pos"]
        cx = c * CELL + CELL // 2
        tag = self.font_tiny.render(stats.name, True, (255, 255, 255))
        shd = self.font_tiny.render(stats.name, True, (0, 0, 0))
        pos = tag.get_rect(midtop=(cx, r * CELL + CELL + 1))
        self.screen.blit(shd, pos.move(1, 1))
        self.screen.blit(tag, pos)

    def draw_decor_and_entities(self):
        """Y-sort: semua objek (pohon, properti, pemain, musuh) digambar
        terurut berdasarkan baris petaknya, sehingga objek yang lebih 'dekat'
        (baris lebih besar/bawah layar) digambar belakangan -> tampak di
        depan objek yang lebih 'jauh' (baris lebih kecil/atas layar).
        Saat baris sama, karakter diprioritaskan tampil di depan dekor."""
        units = []
        for r in range(ROWS):
            for c in range(COLS):
                t = self.grid[r][c]
                if t == TREE:
                    units.append(((r, 0), self._draw_tree_unit, (r, c)))
                elif t == PROP:
                    units.append(((r, 0), self._draw_prop_unit, (r, c)))
                elif t == BUSH:
                    units.append(((r, 0), self._draw_bush_unit, (r, c)))

        units.append((
            (self.player[0], 1), self._draw_character_unit,
            (self.player, self.player_facing, self.player_last_move,
            self.assets.player_frames, self._player_flip()),
        ))
        for e in self.enemies:
            if e["alive"]:
                units.append(((e["pos"][0], 1), self._draw_enemy_marker_unit, (e,)))

        units.sort(key=lambda u: u[0])
        for _, fn, args in units:
            fn(*args)

    @staticmethod
    def _lerp(c1, c2, t):
        return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))

    def _build_debug_layer(self):
        """Gambar seluruh visual debug ke SATU lapisan transparan (di-cache). Satu musuh
        terpilih -> tampilan detail; SEMUA musuh -> tiap musuh satu warna, node di-expand
        dibuat lebih transparan + diberi cincin outline berwarna (inset beda per musuh)
        supaya node yang tumpang-tindih antar musuh tetap kelihatan semua."""
        sel = self.debug_selection()
        multi = len(sel) > 1
        mode = LABEL_MODES[self.label_mode]
        layer = pygame.Surface((MAP_W, MAP_H), pygame.SRCALPHA)
        exp_alpha = DBG_EXPAND_ALPHA_ALL if multi else DBG_EXPAND_ALPHA_SINGLE
        fr_alpha = DBG_FRONTIER_ALPHA_ALL if multi else DBG_FRONTIER_ALPHA_SINGLE

        def cell_rect(cell, inset=1):
            return (cell[1] * CELL + inset, cell[0] * CELL + inset, CELL - 2 * inset, CELL - 2 * inset)

        def center(cell):
            return (cell[1] * CELL + CELL // 2, cell[0] * CELL + CELL // 2)

        def fmt(v):
            if multi:
                return f"{v:.0f}"
            return f"{v:.0f}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"

        def shade(col, k):          # k<1 gelapkan, k>1 -> campur putih
            if k <= 1:
                return tuple(int(c * k) for c in col)
            t = min(1.0, k - 1)
            return tuple(int(c + (255 - c) * t) for c in col)

        # 1) frontier: kotak BERONGGA berwarna musuh (belum di-expand)
        for k, (idx, res) in enumerate(sel):
            col = self.enemy_color(idx)
            inset = 1 + (k * 3 if multi else 0)
            for cell in res["frontier"]:
                if fr_alpha:
                    layer.fill((*col, fr_alpha), cell_rect(cell, inset))
                pygame.draw.rect(layer, (*col, 150 if multi else 210), cell_rect(cell, inset), 1 if multi else 2)

        # 2) node di-expand: warna musuh TRANSPARAN, gradasi gelap -> terang menurut urutan
        #    + cincin outline (di mode semua musuh, tiap musuh cincinnya masuk lebih dalam)
        for k, (idx, res) in enumerate(sel):
            col = self.enemy_color(idx)
            visited = res["visited"]
            last = max(1, len(visited) - 1)
            inset = 1 + (k * 3 if multi else 0)
            for i, cell in enumerate(visited):
                tone = shade(col, 0.55 + 0.45 * (i / last) + (0.25 * (i / last) if not multi else 0))
                layer.fill((*tone, exp_alpha), cell_rect(cell, inset))
                pygame.draw.rect(layer, (*col, 235 if multi else 170), cell_rect(cell, inset), 2 if multi else 1)

        # 3) mode panah: garis pendek dari tiap petak menuju induknya (parent), warna musuh
        if mode == "arrow":
            for idx, res in sel:
                col = (*self.enemy_color(idx), 255)
                for cell, (order, g, h, parent) in res["info"].items():
                    if parent is None:
                        continue
                    (cx, cy), (px, py) = center(cell), center(parent)
                    d = math.hypot(px - cx, py - cy) or 1
                    ex, ey = cx + (px - cx) / d * CELL * 0.38, cy + (py - cy) / d * CELL * 0.38
                    pygame.draw.line(layer, col, (cx, cy), (ex, ey), 2)
                    pygame.draw.circle(layer, col, (int(ex), int(ey)), 3)

        # 4) jalur akhir: garis tiap musuh dgn warna sendiri. Mode semua musuh: garis
        #    makin ke belakang makin TIPIS & digambar belakangan, jadi di segmen yang
        #    dipakai bersama warna-warnanya tampak berlapis (tidak saling menutupi).
        paths = [(idx, res["path"]) for idx, res in sel if res["path"] and len(res["path"]) > 1]
        n = len(paths)
        widths = [3 + 2 * (n - 1 - k) for k in range(n)] if multi else [5] * n
        for (idx, path), w in zip(paths, widths):
            pygame.draw.lines(layer, (20, 14, 0, 255), False, [center(p) for p in path], w + 4)
        for (idx, path), w in zip(paths, widths):
            col = self.enemy_color(idx)
            pts = [center(p) for p in path]
            pygame.draw.lines(layer, (*col, 255), False, pts, w)
            if not multi:
                for cell, pt in zip(path, pts):
                    pygame.draw.circle(layer, (*col, 255), pt, 3)
                    if self.grid[cell[0]][cell[1]] == BUSH:   # titik oranye = melewati semak
                        pygame.draw.circle(layer, (255, 110, 40, 255), pt, 6)
                        pygame.draw.circle(layer, (30, 20, 0, 255), pt, 6, 2)

        # 5) angka di tiap petak (urutan / g / h / f). Mode semua musuh: tiap musuh
        #    punya "slot" angka sendiri di dalam petak (grid 2x3) berwarna musuhnya.
        if mode in ("order", "g", "h", "f"):
            for k, (idx, res) in enumerate(sel):
                col = self.enemy_color(idx)
                for cell, (order, g, h, parent) in res["info"].items():
                    val = {"order": order, "g": g, "h": h, "f": g + h}[mode]
                    if val is None:
                        continue
                    s_ = str(val) if mode == "order" else fmt(val)
                    if multi:
                        txt = self.font_tiny.render(s_, True, shade(col, 1.45))
                        shd = self.font_tiny.render(s_, True, (0, 0, 0))
                        pos = (cell[1] * CELL + 3 + (k % 2) * (CELL // 2 - 2), cell[0] * CELL + 3 + (k // 2) * 12)
                    else:
                        txt = self.font_tiny.render(s_, True, (255, 255, 255) if order else (255, 232, 180))
                        shd = self.font_tiny.render(s_, True, (0, 0, 0))
                        pos = txt.get_rect(midbottom=(cell[1] * CELL + CELL // 2, cell[0] * CELL + CELL - 2)).topleft
                    layer.blit(shd, (pos[0] + 1, pos[1] + 1))
                    layer.blit(txt, pos)

        # 6) petak awal = pemain (P, hijau); target = tiap musuh (nomor, warna musuh)
        if sel:
            x, y = sel[0][1]["start"][1] * CELL, sel[0][1]["start"][0] * CELL
            pygame.draw.rect(layer, (*DBG_PLAYER_COLOR, 255), (x, y, CELL, CELL), 3)
            layer.fill((*DBG_PLAYER_COLOR, 255), (x, y, 14, 14))
            t = self.font_tiny.render("P", True, (10, 10, 10))
            layer.blit(t, t.get_rect(center=(x + 7, y + 7)))
        for idx, res in sel:
            col = self.enemy_color(idx)
            x, y = res["goal"][1] * CELL, res["goal"][0] * CELL
            pygame.draw.rect(layer, (*col, 255), (x, y, CELL, CELL), 3)
            layer.fill((*col, 255), (x, y, 14, 14))
            t = self.font_tiny.render(str(idx + 1), True, (10, 10, 10))
            layer.blit(t, t.get_rect(center=(x + 7, y + 7)))
        return layer

    def draw_debug_overlay(self):
        """Mode debug: peta diredupkan lalu ditimpa lapisan debug (node di-expand,
        frontier, jalur, angka). Digambar SETELAH dekor supaya semak/pohon tidak
        menutupi node."""
        if self.dbg_fade <= 0.01 or not self.search_results:
            return
        key = (self._search_key, self.label_mode, self.debug_target)
        if self._dbg_key != key:
            self._dbg_layer = self._build_debug_layer()
            self._dbg_key = key
        alpha = int(255 * self._ease(self.dbg_fade))   # fade in/out halus
        self._dim_layer.set_alpha(alpha)
        self._dbg_layer.set_alpha(alpha)
        self.screen.blit(self._dim_layer, (0, 0))
        self.screen.blit(self._dbg_layer, (0, 0))

    def get_compare_rows(self, res):
        """Jalankan SEMUA algoritma pada soal yang sama dengan hasil `res` (satu musuh
        terpilih: start/goal yang sama) untuk tabel perbandingan. Di-cache per soal."""
        key = (res["start"], res["goal"], self.diagonal, id(self.grid))
        if key != self._compare_key:
            rows = []
            for name in HEURISTIC_NAMES + ["ucs"]:
                fn = HEURISTICS["zero" if name == "ucs" else name]
                rows.append((name, search(self.grid, res["start"], res["goal"], self.diagonal, fn)))
            self._compare_key, self._compare_rows = key, rows
        return self._compare_rows

    def draw_debug_tooltip(self):
        """Arahkan mouse ke sebuah petak (mode debug) untuk melihat urutan expand, g, h, f,
        induk. Mode semua musuh: satu baris berwarna per musuh yang menjelajahi petak itu."""
        sel = self.debug_selection()
        if not self.debug_mode or not sel or not pygame.mouse.get_focused():
            return
        mx, my = pygame.mouse.get_pos()
        mx -= self.view_x
        c, r = mx // CELL, my // CELL
        if not in_bounds(r, c):
            return
        WHITE, GREEN, RED, BLUE, ORANGE, GRAY = (
            (255, 255, 255), (150, 210, 150), (255, 140, 120), (120, 200, 240), (255, 190, 90), (170, 180, 170))
        t = self.grid[r][c]
        lines = [(f"Petak baris {r}, kolom {c}", WHITE)]
        if t in (TREE, PROP):
            lines.append(("Penghalang (tidak bisa dilewati)", RED))
        else:
            if t in sungai.RIVER_TILES and self.river is not None:
                st = self.river.kb.wood_state(r, c, self.river.t) if t == WOOD else None
                rem = self.river.kb.sunk_remaining(r, c, self.river.t) if st == "sunk" else None
                nm = sungai.TILE_NAMES[t] + (f" (tenggelam, muncul lagi {rem} turn)" if rem else "")
                lines.append((f"{nm} (biaya {self.river.cost(r, c)})", BLUE))
            else:
                lines.append((f"Semak (biaya x{BUSH_COST})" if t == BUSH else "Rumput (biaya x1)", GREEN))
            if len(sel) == 1:
                idx, res = sel[0]
                node = res["info"].get((r, c))
                if node is None:
                    lines.append(("Belum dijelajahi", GRAY))
                else:
                    order, g, h, parent = node
                    lines.append((f"Di-expand ke-{order}" if order else "Frontier (belum di-expand)",
                                BLUE if order else ORANGE))
                    lines.append((f"g = {g:.2f}   biaya pemain ke petak ini", WHITE))
                    lines.append((f"h = {h:.2f}   " + ("UCS: tanpa heuristik" if self.algo == "ucs"
                                                    else "perkiraan ke musuh"), WHITE))
                    lines.append((f"f = {g + h:.2f}   (g + h)", WHITE))
                    lines.append((f"Induk: baris {parent[0]}, kolom {parent[1]}" if parent
                                else "Induk: - (petak awal)", GRAY))
            else:
                hit = False
                for idx, res in sel:
                    node = res["info"].get((r, c))
                    if node is None:
                        continue
                    hit = True
                    order, g, h, parent = node
                    nm = optimasi.ENEMY_ROSTER[idx].name[:11]
                    state = f"expand #{order}" if order else "frontier"
                    lines.append((f"{idx + 1}.{nm:<11s} {state:<11s} f={g + h:.1f}", self.enemy_color(idx)))
                if not hit:
                    lines.append(("Belum dijelajahi musuh mana pun", GRAY))
        w = max(self.font_small.size(s)[0] for s, _ in lines) + 16
        h_box = len(lines) * 17 + 10
        bx, by = min(mx + 16, MAP_W - w - 4), min(my + 16, MAP_H - h_box - 4)
        box = pygame.Surface((w, h_box), pygame.SRCALPHA)
        box.fill((14, 22, 18, 235))
        pygame.draw.rect(box, (120, 190, 235), box.get_rect(), 1)
        for i, (s, col) in enumerate(lines):
            box.blit(self.font_small.render(s, True, col), (8, 5 + i * 17))
        self.screen.blit(box, (bx, by))

    def _anim_frame(self, facing, last_move_time, frames_dict):
        now = time.perf_counter()
        elapsed_ms = (now - last_move_time) * 1000
        if elapsed_ms < MOVE_ANIM_MS:
            frame_idx = int(elapsed_ms // WALK_FRAME_MS) % 4
        else:
            frame_idx = 0  # pose diam
        return frames_dict[facing][frame_idx]

    def _player_flip(self):
        return getattr(self, "_player_flip_state", False)

        # ---------------- Dashboard (panel kanan) ----------------
    def _blit_right(self, font, text, color, right, y):
        s = font.render(text, True, color)
        self.screen.blit(s, (right - s.get_width(), y))

    def _card_title(self, x, y, text):
        self.screen.blit(self.font_bold.render(text, True, (140, 205, 150)), (x, y))
        pygame.draw.line(self.screen, (52, 74, 56), (x, y + 19), (x + PANEL_W - 24, y + 19), 1)
        return y + 25

    def _card_row(self, x, y, label, value, color=(235, 244, 230)):
        self.screen.blit(self.font_small.render(label, True, (150, 168, 145)), (x, y))
        self._blit_right(self.font_small, value, color, x + PANEL_W - 24, y)
        return y + 18

    def draw_hud(self):
        """Pop up dashboard di kanan peta (tombol I), disusun dari atas ke bawah dalam kartu-kartu
        berjudul: pengaturan, hasil, perbandingan algoritma, legenda debug, kontrol."""
        TXT, DIM = (235, 244, 230), (150, 168, 145)
        GOOD, BAD, ACC = (130, 230, 150), (255, 140, 110), (255, 220, 110)
        pygame.draw.rect(self.screen, (22, 34, 26), (MAP_W, 0, PANEL_W, SCREEN_H))
        pygame.draw.line(self.screen, (44, 61, 47), (MAP_W, 0), (MAP_W, SCREEN_H), 2)
        x, y, W = MAP_W + 12, 10, PANEL_W - 24
        sel = self.debug_selection()
        multi = len(sel) > 1

        self.screen.blit(self.font_title.render("KEJAR-KEJARAN DI DESA", True, TXT), (x, y))
        y += 32

        # --- pengaturan ---
        y = self._card_title(x, y, "PENGATURAN")
        y = self._card_row(x, y, "Algoritma", "UCS" if self.algo == "ucs" else f"A* ({self.heuristic})", ACC)
        y = self._card_row(x, y, "Gerak", "8 arah (diagonal)" if self.diagonal else "4 arah")
        y = self._card_row(x, y, "Mode", "Giliran (utama)")
        y = self._card_row(x, y, "Turn ke", str(self.river.t if self.river else 0))
        dbg_txt = f"AKTIF · {self.debug_target_label()}" if self.debug_mode else "mati"
        y = self._card_row(x, y, "Debug", dbg_txt, GOOD if self.debug_mode else DIM)
        y += 8

        if not sel:
            y = self._card_title(x, y, "HASIL PENCARIAN")
            y = self._card_row(x, y, "Musuh", "tidak ada", BAD)
            y += 18 * 5 + 8
        elif multi:
            # --- semua musuh: satu baris per musuh (warna = warna garis di peta) ---
            y = self._card_title(x, y, "HASIL PENCARIAN · SEMUA MUSUH")
            W = PANEL_W - 24
            COL = {"node": 150, "cost": 205, "path": 245, "bush": 283, "ms": W}
            self.screen.blit(self.font_tiny.render("Musuh", True, DIM), (x, y))
            for key, label in (("node", "Node"), ("cost", "Biaya"), ("path", "Jalur"), ("bush", "Smk"), ("ms", "ms")):
                self._blit_right(self.font_tiny, label, DIM, x + COL[key], y)
            y += 16
            for idx, res in sel:
                col = self.enemy_color(idx)
                pygame.draw.rect(self.screen, col, (x, y + 3, 10, 10))
                name = optimasi.ENEMY_ROSTER[idx].name
                self.screen.blit(self.font_small.render(name[:9], True, TXT), (x + 16, y))
                ok = bool(res["path"])
                in_bush = sum(1 for r_, c_ in res["path"] if self.grid[r_][c_] == BUSH) if ok else 0
                self._blit_right(self.font_small, str(res["nodes"]), TXT, x + COL["node"], y)
                self._blit_right(self.font_small, f"{res['cost']:.1f}" if ok else "-", ACC, x + COL["cost"], y)
                self._blit_right(self.font_small, str(len(res["path"])) if ok else "-", TXT, x + COL["path"], y)
                self._blit_right(self.font_small, str(in_bush), BAD if in_bush else GOOD, x + COL["bush"], y)
                self._blit_right(self.font_small, f"{res['time_ms']:.2f}", DIM, x + COL["ms"], y)
                y += 18
            self.screen.blit(self.font_tiny.render("TAB: pilih 1 musuh utk detail", True, DIM), (x, y))
            y += 22
        else:
            idx, res = sel[0]
            col = self.enemy_color(idx)
            # --- hasil pencarian pemain -> musuh terpilih ---
            y = self._card_title(x, y, "HASIL PENCARIAN")
            pygame.draw.rect(self.screen, col, (x, y + 3, 10, 10))
            self.screen.blit(self.font_small.render(f"{idx + 1}. {optimasi.ENEMY_ROSTER[idx].name}", True, TXT), (x + 16, y))
            y += 18
            if res["path"]:
                in_bush = sum(1 for r_, c_ in res["path"] if self.grid[r_][c_] == BUSH)
                y = self._card_row(x, y, "Node dieksplorasi", str(res["nodes"]))
                y = self._card_row(x, y, "Panjang jalur", f"{len(res['path'])} petak")
                y = self._card_row(x, y, "Biaya jalur", f"{res['cost']:.2f}", ACC)
                y = self._card_row(x, y, "Melewati semak", f"{in_bush} petak", BAD if in_bush else GOOD)
                y = self._card_row(x, y, "Waktu komputasi", f"{res['time_ms']:.2f} ms")
            else:
                y = self._card_row(x, y, "Jalur", "tidak ditemukan", BAD)
                y += 18 * 4
            y += 8

            # --- perbandingan semua algoritma pada soal yang sama ---
            y = self._card_title(x, y, "PERBANDINGAN ALGORITMA")
            W = PANEL_W - 24
            COL = {"node": 152, "cost": 214, "path": 262, "ms": W}  # tepi kanan tiap kolom
            self.screen.blit(self.font_tiny.render("Algoritma", True, DIM), (x, y))
            for key, label in (("node", "Node"), ("cost", "Biaya"), ("path", "Jalur"), ("ms", "ms")):
                self._blit_right(self.font_tiny, label, DIM, x + COL[key], y)
            y += 16
            rows = self.get_compare_rows(res)
            best_cost = min(r_["cost"] for _, r_ in rows)
            best_nodes = min(r_["nodes"] for _, r_ in rows)
            active = "ucs" if self.algo == "ucs" else self.heuristic
            for name, r_ in rows:
                if name == active:
                    pygame.draw.rect(self.screen, (44, 66, 50), (x - 6, y - 1, W + 12, 18), border_radius=3)
                ok = bool(r_["path"])
                label = "UCS" if name == "ucs" else f"A* {name}"
                self.screen.blit(self.font_small.render(label, True, ACC if name == active else TXT), (x, y))
                self._blit_right(self.font_small, str(r_["nodes"]), GOOD if r_["nodes"] == best_nodes else TXT, x + COL["node"], y)
                self._blit_right(self.font_small, f"{r_['cost']:.2f}" if ok else "-",
                                BAD if ok and r_["cost"] > best_cost + 1e-6 else TXT, x + COL["cost"], y)
                self._blit_right(self.font_small, str(len(r_["path"])) if ok else "-", TXT, x + COL["path"], y)
                self._blit_right(self.font_small, f"{r_['time_ms']:.2f}", DIM, x + COL["ms"], y)
                y += 18
            self.screen.blit(self.font_tiny.render("hijau: node tersedikit   merah: bukan optimal", True, DIM), (x, y))
            y += 22

        # --- legenda debug ---
        y = self._card_title(x, y, "LEGENDA DEBUG" + ("" if self.debug_mode else "  (tekan E)"))
        tc = TXT if self.debug_mode else DIM
        # contoh gradasi node di-expand: warna musuh, transparan (alpha mengikuti mode debug)
        a = DBG_EXPAND_ALPHA_ALL if multi else DBG_EXPAND_ALPHA_SINGLE
        swatch = pygame.Surface((34, 13), pygame.SRCALPHA)
        for i, col in enumerate(ENEMY_COLORS[:5]):
            swatch.fill((*col, a + 60), (i * 34 // 5, 0, 34 // 5 + 1, 13))
        pygame.draw.rect(self.screen, (60, 80, 62), (x, y + 2, 34, 13))
        self.screen.blit(swatch, (x, y + 2))
        self.screen.blit(self.font_small.render("Di-expand (transparan, angka)", True, tc), (x + 44, y))
        y += 18
        pygame.draw.rect(self.screen, (230, 190, 110), (x, y + 2, 34, 13), 2)
        self.screen.blit(self.font_small.render("Frontier (kotak berongga)", True, tc), (x + 44, y))
        y += 18
        for i, col in enumerate(ENEMY_COLORS[:3]):
            pygame.draw.line(self.screen, col, (x, y + 4 + i * 4), (x + 34, y + 4 + i * 4), 3)
        self.screen.blit(self.font_small.render("Jalur akhir (warna = musuh)", True, tc), (x + 44, y))
        y += 18
        pygame.draw.rect(self.screen, DBG_PLAYER_COLOR, (x, y + 1, 14, 14))
        t = self.font_tiny.render("P", True, (10, 10, 10))
        self.screen.blit(t, t.get_rect(center=(x + 7, y + 8)))
        pygame.draw.rect(self.screen, ENEMY_COLORS[0], (x + 20, y + 1, 14, 14))
        t = self.font_tiny.render("1", True, (10, 10, 10))
        self.screen.blit(t, t.get_rect(center=(x + 27, y + 8)))
        self.screen.blit(self.font_small.render("Pemain (P), musuh target (1-5)", True, tc), (x + 44, y))
        y += 18
        self.screen.blit(self.font_small.render(f"Angka: {LABEL_NAMES[LABEL_MODES[self.label_mode]]}", True, tc), (x, y))
        y += 26

        # --- kontrol ---
        y = self._card_title(x, y, "KONTROL")
        hints = [("WASD", "gerak"), ("Klik", "pindah"), ("1", "A*"), ("2", "UCS"), ("H", "heuristik"),
                ("G", "diagonal"), ("I", "popup debug"), ("E", "planner"), ("L", "label angka"), ("TAB", "target debug"),
                ("SPACE", "lewati"), ("N", "peta baru"), ("R", "reset"), ("F", "layar penuh"),
                ("O", "otomatis"), ("P", "local search"), ("C", "CSP"), ("X", "tutup panel"), ("K", "KB sungai"), ("J", "rencana"),
                ("U", "ganti plan"), ("ESC", "keluar")]
        for i, (k, d) in enumerate(hints):
            hx, hy = x + (i % 2) * (W // 2), y + (i // 2) * 16
            self.screen.blit(self.font_bold.render(k, True, ACC), (hx, hy))
            self.screen.blit(self.font_small.render(d, True, DIM), (hx + 54, hy))

        if self.toast_text and time.perf_counter() < self.toast_until:
            msg = self.font.render(self.toast_text, True, (255, 255, 255))
            box = pygame.Surface((msg.get_width() + 24, msg.get_height() + 14), pygame.SRCALPHA)
            box.fill((224, 83, 61, 235))
            box.blit(msg, (12, 7))
            self.screen.blit(box, (MAP_W // 2 - box.get_width() // 2, 12))

    def draw_opt_panel(self):
        """Kotak kiri-bawah peta berisi hasil Local Search (P) / CSP (C); tutup dengan X."""
        info = self.last_search_info
        if not info or self.in_combat:
            return
        colors = {"txt": (235, 244, 230), "dim": (150, 168, 145), "acc": (255, 220, 110),
                "good": (130, 230, 150), "bad": (255, 140, 110)}
        pad, lh = 12, 17
        max_w = MAP_W - 24 - 2 * pad
        lines = []
        for text, ck in info["lines"]:          # bungkus baris panjang (tanpa memotong teks)
            indent = ""
            while self.font_small.size(indent + text)[0] > max_w:
                cut = len(text)
                while cut > 1 and self.font_small.size(indent + text[:cut])[0] > max_w:
                    cut -= 1
                sp = text.rfind(" ", 0, cut)
                cut = sp if sp > 0 else cut
                lines.append((indent + text[:cut].rstrip(), ck))
                text = text[cut:].lstrip()
                indent = "    "
            lines.append((indent + text, ck))
        w = min(MAP_W - 24, max(430, max(self.font_small.size(t)[0] for t, _ in lines) + 2 * pad))
        h = pad * 2 + 24 + lh * len(lines) + 16
        x, y = 12, SCREEN_H - h - 12
        box = pygame.Surface((w, h), pygame.SRCALPHA)
        box.fill((22, 34, 26, 238))
        self.screen.blit(box, (x, y))
        pygame.draw.rect(self.screen, (44, 61, 47), (x, y, w, h), 2)
        cx, cy = x + pad, y + pad
        self.screen.blit(self.font_bold.render(info["title"], True, colors["acc"]), (cx, cy))
        cy += 24
        for text, ck in lines:
            self.screen.blit(self.font_small.render(text, True, colors[ck]), (cx, cy))
            cy += lh
        self.screen.blit(self.font_tiny.render("X: tutup panel", True, colors["dim"]), (cx, cy + 2))

    def draw_combat_overlay(self):
        """Modal pertarungan giliran: HP bar kedua pihak, log aksi terakhir, dan
        kartu debug NPC (aksi dipertimbangkan + skor + node count, lihat pertarungan.py)."""
        if not self.in_combat:
            return
        W, H = 560, 580
        x0, y0 = (MAP_W - W) // 2, (MAP_H - H) // 2
        box = pygame.Surface((W, H), pygame.SRCALPHA)
        box.fill((10, 16, 12, 235))
        pygame.draw.rect(box, (255, 210, 90), box.get_rect(), 2)
        pad = 18
        lawan_nama = optimasi.ENEMY_ROSTER[self.combat_enemy_idx].name if self.combat_enemy_idx is not None else "NPC"
        box.blit(self.font_title.render(f"PERTARUNGAN vs {lawan_nama}!", True, (255, 220, 110)), (pad, pad))
        y = pad + 34

        def hp_bar(surf, x, y, w, h, hp, max_hp, color):
            """Skala bar: minimal 100 (biar musuh HP-rendah tidak kelihatan
            'penuh' padahal lemah), tapi menyesuaikan (lebih besar) kalau HP
            maks musuh/pemain saat ini LEBIH dari 100."""
            scale = max(100, max_hp)
            pygame.draw.rect(surf, (40, 20, 20), (x, y, w, h))
            fill_w = int(w * max(0, hp) / scale)
            pygame.draw.rect(surf, color, (x, y, fill_w, h))
            pygame.draw.rect(surf, (230, 230, 220), (x, y, w, h), 1)

        if self.combat_enemy_idx is not None:
            player_max = self.player_stats.max_hp
            npc_max = optimasi.ENEMY_ROSTER[self.combat_enemy_idx].max_hp
        else:
            player_max = combat.PLAYER_MAX_HP
            npc_max = combat.NPC_MAX_HP

        box.blit(self.font_small.render(f"Pemain  HP {self.combat.player_hp}/{player_max}", True, (235, 244, 230)), (pad, y))
        hp_bar(box, pad, y + 18, W - 2 * pad, 14, self.combat.player_hp, player_max, (90, 200, 120))
        y += 42
        box.blit(self.font_small.render(f"{lawan_nama[:8]:<8s}HP {self.combat.npc_hp}/{npc_max}", True, (235, 244, 230)), (pad, y))
        hp_bar(box, pad, y + 18, W - 2 * pad, 14, self.combat.npc_hp, npc_max, (220, 100, 90))
        y += 48

        for line in self.combat_log[-3:]:
            box.blit(self.font_small.render(line, True, (200, 210, 195)), (pad, y))
            y += 18
        y += 6

        if self.combat_debug:
            y = combat.render_combat_debug_card(box, self.font_bold, self.font_tiny, pad, y, W - 2 * pad, self.combat_debug)

        if self.combat_pending_action:
            prompt = f"Giliran NPC... ({self.combat_turn_timer:.1f}s)"
            color = (170, 190, 170)
        else:
            prompt = "1 Serang   2 Bertahan   3 Pulihkan   4 Tangkis"
            color = (255, 220, 110)
        box.blit(self.font_small.render(prompt, True, color), (pad, H - 28))
        self.screen.blit(box, (x0, y0))

    def draw(self):
        self.refresh_search()
        self.screen.fill((20, 30, 20))
        for r in range(ROWS):
            for c in range(COLS):
                self.draw_tile(r, c)
        self.draw_decor_and_entities()
        self.draw_debug_overlay()
        self.draw_debug_tooltip()
        if self.panel_p > 0.001:
            self.draw_hud()          # dashboard pop up hanya saat debug; selain itu layar bersih
        self.draw_river_badge()
        self.draw_opt_panel()
        self.draw_combat_overlay()
        self.present()

    # ---------------- Input / loop ----------------
    def handle_key(self, key):
        if self.in_combat:  # 1-4 pilih aksi, tombol lain (gerak dsb) diabaikan saat bertarung
            combat_keys = {pygame.K_1: combat.Action.ATTACK, pygame.K_2: combat.Action.DEFEND,
                            pygame.K_3: combat.Action.HEAL, pygame.K_4: combat.Action.PARRY}
            if key in combat_keys:
                self.combat_player_action(combat_keys[key])
            elif key == pygame.K_ESCAPE:
                pygame.quit()
                sys.exit(0)
            return
        move_map = {
            pygame.K_UP: (-1, 0), pygame.K_w: (-1, 0),
            pygame.K_DOWN: (1, 0), pygame.K_s: (1, 0),
            pygame.K_LEFT: (0, -1), pygame.K_a: (0, -1),
            pygame.K_RIGHT: (0, 1), pygame.K_d: (0, 1),
        }
        if key in move_map:
            self.auto_mode = False
            dr, dc = move_map[key]
            nr, nc = self.player[0] + dr, self.player[1] + dc
            self.try_move_player(nr, nc)
            return
        if key == pygame.K_1:
            self.algo = "astar"
        elif key == pygame.K_2:
            self.algo = "ucs"
        elif key == pygame.K_h:
            i = HEURISTIC_NAMES.index(self.heuristic)
            self.heuristic = HEURISTIC_NAMES[(i + 1) % len(HEURISTIC_NAMES)]
        elif key == pygame.K_g:
            self.diagonal = not self.diagonal
        elif key == pygame.K_i:
            self.show_panel = not self.show_panel
            if not self.show_panel:
                self.debug_mode = False  # tutup pop up -> mode planner ikut mati
            self.apply_display()         # jendela melebar/menyempit mengikuti pop up
        elif key == pygame.K_e:
            if not self.show_panel:
                self.show_toast("Buka debug dulu dengan tombol I, lalu tekan E untuk mode planner", duration=2.5)
            else:
                self.debug_mode = not self.debug_mode
        elif key == pygame.K_l:
            self.label_mode = (self.label_mode + 1) % len(LABEL_MODES)
        elif key == pygame.K_TAB:
            self.refresh_search()
            self.cycle_debug_target()
        elif key == pygame.K_t:
            self.show_toast("Sistem GILIRAN (turn) adalah sistem utama — mode real-time dihapus", duration=2.5)
        elif key == pygame.K_o:
            self.toggle_auto_mode()
        elif key == pygame.K_p:
            self.run_local_search()
        elif key == pygame.K_c:
            self.run_csp()
        elif key == pygame.K_x:
            self.last_search_info = None
        elif key == pygame.K_k:
            self.show_river_kb()
        elif key == pygame.K_j:
            self.show_river_plan()
        elif key == pygame.K_u:
            self.cycle_planner()
        elif key == pygame.K_m:
            self.cycle_mas_mode()
        elif key == pygame.K_b:
            self.show_mas_board()
        elif key == pygame.K_f:
            self.toggle_fullscreen()
        elif key == pygame.K_SPACE:
            self._pass_turns(1)          # lewati 1 turn: musuh melangkah, waktu sungai maju
        elif key == pygame.K_n:
            self.new_map()
        elif key == pygame.K_r:
            self.respawn()
        elif key == pygame.K_ESCAPE:
            pygame.quit()
            sys.exit(0)

    @staticmethod
    def _ease(p):
        return p * p * (3 - 2 * p)   # smoothstep: pelan di awal dan akhir

    def window_w(self):
        """Lebar tampilan saat ini (animasi): peta saja -> peta + pop up."""
        return CLEAN_W + round(PANEL_W * self._ease(self.panel_p))

    def apply_display(self):
        """Pasang mode layar. Mode jendela: lebar mengikuti animasi pop up.
        Mode layar penuh: ukuran tetap selebar penuh, tampilan dipotong dan dipusatkan."""
        w = SCREEN_W if self.fullscreen else self.window_w()
        if self.fullscreen:
            for flags in (pygame.FULLSCREEN | pygame.SCALED, pygame.FULLSCREEN, 0):
                try:
                    self.window = pygame.display.set_mode((w, SCREEN_H), flags)
                    break
                except pygame.error:
                    continue
            else:
                self.fullscreen = False
                w = self.window_w()
                self.window = pygame.display.set_mode((w, SCREEN_H))
        else:
            self.window = pygame.display.set_mode((w, SCREEN_H))
        self._win_w = w

    def update_transitions(self, dt):
        """Majukan animasi pop up (0.3 dtk) dan fade overlay planner (0.25 dtk)."""
        tgt = 1.0 if self.show_panel else 0.0
        step = dt / 0.30
        self.panel_p = min(tgt, self.panel_p + step) if tgt > self.panel_p else max(tgt, self.panel_p - step)
        tgt = 1.0 if self.debug_mode else 0.0
        step = dt / 0.25
        self.dbg_fade = min(tgt, self.dbg_fade + step) if tgt > self.dbg_fade else max(tgt, self.dbg_fade - step)
        if not self.fullscreen and self._win_w != self.window_w():
            self.apply_display()

    def present(self):
        """Tampilkan kanvas ke jendela (dipotong sesuai lebar animasi)."""
        cur_w = self.window_w()
        if self.fullscreen:
            self.view_x = (SCREEN_W - cur_w) // 2
            self.window.fill((0, 0, 0))
            self.window.blit(self.canvas, (self.view_x, 0), area=(0, 0, cur_w, SCREEN_H))
        else:
            self.view_x = 0
            self.window.blit(self.canvas, (0, 0), area=(0, 0, self._win_w, SCREEN_H))
        pygame.display.flip()

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self.apply_display()

    def handle_click(self, pos):
        if self.in_combat:
            return
        x, y = pos
        x -= self.view_x
        if x < 0 or y >= ROWS * CELL:
            return
        c, r = x // CELL, y // CELL
        if in_bounds(r, c):
            self.try_move_player(r, c)

    def run(self):
        while True:
            dt = self.clock.tick(FPS) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit(0)
                elif event.type == pygame.KEYDOWN:
                    self.handle_key(event.key)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.handle_click(event.pos)

            self.update_transitions(dt)
            self._poll_combat(dt)
            self._poll_auto_mode(dt)
            self.check_enemy_contact()

            self.draw()


if __name__ == "__main__":
    Game().run()