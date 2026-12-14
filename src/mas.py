# -*- coding: utf-8 -*-
"""
mas.py — MULTI-AGENT SYSTEM musuh: Hybrid Orchestrator + Negosiasi Sungai (Opsi D, Modul 10 & 11).
Murni Python (tanpa pygame) supaya mudah dites; game.py hanya menyuplai `Env` (callback A*, biaya
turn, status kayu, waktu).

Tiga mode (toggle di game: tombol M) untuk eksperimen perbandingan:

    INDEPENDENT  tiap musuh menjalankan A* sendiri (perilaku asli game / "Opsi A biasa").
    CENTRALIZED  Orchestrator melihat semua musuh dan MEMERINTAH. Konflik kayu diselesaikan satu
                 arah dengan aturan prioritas: musuh yang tiba lebih awal menyeberang duluan, yang
                 lain WAJIB memutar (selama ada jalan). Tidak ada pesan antar-agent.
    HYBRID       Orchestrator memberi instruksi umum (urutan prioritas), lalu dua musuh yang
                 jalurnya bertabrakan di kayu yang sama NEGOSIASI lewat Shared Message Board
                 (maks. MAX_ROUNDS putaran) dan memilih siapa menyeberang duluan, dengan
                 membandingkan biaya memutar vs biaya terjebak kayu tenggelam (5 turn).

Konflik kayu: kayu hanya bisa diinjak sekali sebelum tenggelam SINK_WINDOW turn. Dua musuh
bertabrakan bila keduanya akan menginjak sel kayu yang sama dan selisih waktu tibanya
<= SINK_WINDOW (yang tiba belakangan akan mendapati kayu tenggelam: biaya 5 bukan 1).

Mitigasi risiko (coordination overhead & error propagation):
    * negosiasi dibatasi MAX_ROUNDS putaran (propose -> respond [-> counter -> confirm]);
    * anggaran waktu per turn TURN_BUDGET_S dan batas MAX_NEGOTIATIONS_PER_TURN;
    * backend LLM punya timeout; respons telat / rusak / tidak valid => FALLBACK ke A* biasa
      untuk pasangan itu (+ cooldown agar tidak mencoba ulang tiap turn);
    * komitmen kedaluwarsa otomatis (waktu, kayu sudah dilewati, jalur pemimpin berubah).
"""
import json
import math
import re
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field

import sungai

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------
INDEPENDENT, CENTRALIZED, HYBRID = "independent", "centralized", "hybrid"
MODES = (INDEPENDENT, CENTRALIZED, HYBRID)
MODE_LABELS = {INDEPENDENT: "Independen (A*)", CENTRALIZED: "Centralized (Orchestrator)",
               HYBRID: "Hybrid (Negosiasi)"}
MODE_SHORT = {INDEPENDENT: "Independen", CENTRALIZED: "Centralized", HYBRID: "Hybrid"}

MAX_ROUNDS = 2                      # batas keras putaran negosiasi
HORIZON = 14                        # hanya konflik yang terjadi dalam N turn ke depan yang dipedulikan
SINK_WINDOW = sungai.WOOD_RESPAWN_TURNS                      # kayu tenggelam selama ini (turn)
TRAP_PENALTY = sungai.COST_WOOD_SUNK - sungai.COST_WOOD_FLOATING   # kerugian 1 sel kayu tenggelam (5 - 1)
SWAP_MARGIN = 1.0                   # counter-proposal hanya bila menghemat >= ini (turn)
MAX_NEGOTIATIONS_PER_TURN = 3
PAIR_COOLDOWN = 3                   # turn jeda sebelum pasangan yang gagal dinegosiasi dicoba lagi
TURN_BUDGET_S = 0.05                # anggaran waktu negosiasi per turn (detik) -> lewat = fallback
BOARD_CAPACITY = 300

# Performatif pesan
DIRECTIVE, CLAIM, PROPOSE, ACCEPT, COUNTER, REJECT, COMMIT, FALLBACK = (
    "DIRECTIVE", "CLAIM", "PROPOSE", "ACCEPT", "COUNTER", "REJECT", "COMMIT", "FALLBACK")
ORCH = "ORCH"


# ---------------------------------------------------------------------------
# Shared Message Board (Shared Message Pool)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Message:
    turn: int
    thread: str
    rnd: int
    sender: object          # indeks musuh (int) atau ORCH
    to: object              # indeks musuh, "ALL", atau ORCH
    kind: str
    body: dict = field(default_factory=dict)

    def short(self, names=None):
        """Format pesan untuk ditampilkan sebagai satu baris pada papan."""
        def who(x):
            """Ubah ID pengirim atau penerima menjadi nama tampilan."""
            if isinstance(x, int):
                return (names or {}).get(x, "E%d" % x)
            return str(x)
        txt = {
            DIRECTIVE: lambda b: b.get("text", ""),
            CLAIM: lambda b: "eta=%s cost=%s detour+%s" % (b.get("eta"), b.get("base_cost"), b.get("detour_pen")),
            PROPOSE: lambda b: "%s menyeberang duluan" % who(b.get("leader")),
            ACCEPT: lambda b: "setuju: %s dulu" % who(b.get("leader")),
            COUNTER: lambda b: "usul tukar: %s dulu (%s)" % (who(b.get("leader")), b.get("reason", "")),
            REJECT: lambda b: "tolak usul tukar",
            COMMIT: lambda b: "sepakat %s dulu; %s %s" % (who(b.get("leader")), who(b.get("yielder")), b.get("mode")),
            FALLBACK: lambda b: "fallback A*: %s" % b.get("reason", ""),
        }[self.kind](self.body)
        return "t%d R%d %s->%s %s: %s" % (self.turn, self.rnd, who(self.sender), who(self.to), self.kind, txt)


class MessageBoard:
    """Papan pesan bersama: semua agent & Orchestrator membaca/menulis di sini."""

    def __init__(self, capacity=BOARD_CAPACITY):
        """Siapkan buffer pesan dengan kapasitas maksimum."""
        self._msgs = deque(maxlen=capacity)
        self.total = 0
        self.by_kind = Counter()

    def post(self, turn, thread, rnd, sender, to, kind, **body):
        """Tambahkan pesan baru dan perbarui penghitung total serta jenisnya."""
        m = Message(turn, thread, rnd, sender, to, kind, body)
        self._msgs.append(m)
        self.total += 1
        self.by_kind[kind] += 1
        return m

    def recent(self, n=8):
        """Ambil paling banyak `n` pesan terbaru."""
        return list(self._msgs)[-n:]

    def thread(self, thread_id):
        """Ambil semua pesan yang termasuk dalam thread tertentu."""
        return [m for m in self._msgs if m.thread == thread_id]

    def clear(self):
        """Kosongkan pesan dan seluruh penghitung papan."""
        self._msgs.clear()
        self.total = 0
        self.by_kind.clear()


# ---------------------------------------------------------------------------
# Antarmuka dunia (disuplai game.py) & data agent
# ---------------------------------------------------------------------------
@dataclass
class Env:
    plan: callable          # (start, goal, blocked: frozenset) -> (path | None, cost)
    turn_cost: callable     # (cell) -> turn yang dibutuhkan untuk MASUK sel itu sekarang
    wood_state: callable    # (cell) -> "floating" | "sunk" | None (bukan kayu)
    now: callable           # () -> turn dunia saat ini
    goal: callable          # () -> sel yang dikejar (pemain)


@dataclass
class AgentView:
    idx: int
    name: str
    pos: tuple
    wait: int = 0           # sisa turn menunggu sebelum bisa melangkah lagi


def arrival_turns(path, wait, turn_cost):
    """{sel: turn ke-k (1 = turn berikutnya) saat agen MELANGKAH masuk sel itu}.
    Cocok dengan game: langkah pertama di turn wait+1; setelah masuk sel berbiaya c, agen
    menunggu c-1 turn, jadi langkah berikutnya c turn kemudian."""
    out, k = {}, wait + 1
    for cell in path[1:]:
        out.setdefault(cell, k)
        k += turn_cost(cell)
    return out


# ---------------------------------------------------------------------------
# Konflik & komitmen
# ---------------------------------------------------------------------------
@dataclass
class Conflict:
    a: int                  # inisiator = yang tiba lebih awal (seri -> indeks kecil)
    b: int
    cells: frozenset
    eta: dict               # idx -> turn tiba paling awal di salah satu sel konflik
    base: dict              # idx -> biaya jalur tanpa batasan
    detour: dict            # idx -> biaya jalur bila sel konflik DIBLOKIR (inf bila tak ada jalan)
    trap: dict              # idx -> kerugian bila tetap menginjak kayu yang sudah tenggelam
    names: dict

    def detour_pen(self, i):
        """Hitung tambahan biaya jika agent `i` memilih memutar."""
        return self.detour[i] - self.base[i]

    def yield_option(self, leader):
        """Bila `leader` menyeberang duluan, yang lain mengalah: pilih yang lebih murah antara
        MEMUTAR (detour) dan TETAP MENYEBERANG di kayu tenggelam (cross_anyway)."""
        y = self.b if leader == self.a else self.a
        pen, trap = self.detour_pen(y), self.trap[y]
        if pen < trap:
            return {"yielder": y, "mode": "detour", "extra": pen}
        return {"yielder": y, "mode": "cross_anyway", "extra": trap}


@dataclass
class Commitment:
    cells: frozenset
    leader: int
    yielder: int
    mode: str               # "detour" | "cross_anyway"
    expires: int            # turn dunia terakhir komitmen berlaku
    thread: str


# ---------------------------------------------------------------------------
# Backend negosiasi: rule-based (default, offline) & antarmuka LLM
# ---------------------------------------------------------------------------
class BackendError(Exception):
    pass


class BackendTimeout(BackendError):
    pass


class BackendBusy(BackendError):
    """Backend sedang dibatasi laju / kuota (mis. HTTP 429). Negosiasi fallback ke A*,
    tetapi tidak dihitung sebagai kegagalan LLM."""


class RuleBackend:
    """Negosiasi berbasis aturan (deterministik, offline). Tiga fase:
       propose : inisiator mengusulkan dirinya menyeberang duluan (siapa cepat dia dulu)
       respond : responden SETUJU, atau COUNTER (tukar) bila tukar menghemat >= SWAP_MARGIN turn
       confirm : inisiator meninjau counter; setuju bila tidak lebih mahal dari usulan awalnya"""
    name = "rule"

    def decide(self, phase, ctx):
        """Pilih usulan, respons, atau konfirmasi negosiasi memakai aturan tetap."""
        a, b, opts = ctx["initiator"], ctx["responder"], ctx["options"]
        if phase == "propose":
            return {"performative": PROPOSE, "leader": a,
                    "reason": "siapa cepat dia dulu (ETA lebih awal)"}
        prop = ctx["proposal"]
        other = b if prop == a else a
        if phase == "respond":
            if opts[other]["extra"] + SWAP_MARGIN <= opts[prop]["extra"]:
                saving = opts[prop]["extra"] - opts[other]["extra"]
                return {"performative": COUNTER, "leader": other,
                        "reason": "tukar hemat %.1f turn" % saving}
            return {"performative": ACCEPT, "leader": prop, "reason": "usulan cukup baik"}
        if phase == "confirm":
            if opts[prop]["extra"] <= opts[ctx["original"]]["extra"]:
                return {"performative": ACCEPT, "leader": prop, "reason": "tukar tidak lebih mahal"}
            return {"performative": REJECT, "leader": ctx["original"], "reason": "tukar lebih mahal"}
        raise BackendError("fase tidak dikenal: %r" % (phase,))


ALLOWED = {"propose": (PROPOSE,), "respond": (ACCEPT, COUNTER), "confirm": (ACCEPT, REJECT)}


def build_prompt(phase, ctx):
    """Prompt untuk backend LLM. Jawaban HARUS berupa satu objek JSON."""
    return (
        "Kamu adalah agent musuh dalam game kejar-kejaran. Dua musuh akan menginjak kayu apung yang "
        "sama di sungai (kayu hanya bisa diinjak sekali, lalu tenggelam %d turn dan biayanya jadi 5). "
        "Sepakati siapa yang menyeberang duluan; yang lain memutar (lewat batu) atau tetap menyeberang.\n"
        "Fase: %s. Putaran: %d dari maks %d.\n"
        "Data (JSON): %s\n"
        "Balas HANYA JSON: {\"performative\": one of %s, \"leader\": <id agent yang menyeberang duluan>, "
        "\"reason\": \"<singkat>\"}" % (SINK_WINDOW, phase, ctx["round"], MAX_ROUNDS,
                                        json.dumps(ctx, default=str), list(ALLOWED[phase])))


class LLMBackend:
    """Antarmuka LLM. `complete(prompt:str)->str` disuplai pengguna (mis. pembungkus API/model lokal).
    Game tetap jalan offline: tanpa `complete` pakai RuleBackend. Respons telat (> timeout_s),
    bukan JSON, atau tidak valid => BackendError/BackendTimeout => negosiasi FALLBACK ke A*.
    Sirkuit pemutus: setelah `max_failures` kegagalan beruntun backend dimatikan dan jatuh ke RuleBackend."""
    name = "llm"

    def __init__(self, complete, timeout_s=0.5, max_failures=3, fallback=None):
        """Siapkan pemanggil LLM, batas waktu, circuit breaker, dan backend fallback."""
        self.complete = complete
        self.timeout_s = timeout_s
        self.max_failures = max_failures
        self.failures = 0
        self.disabled = False
        self.fallback = fallback or RuleBackend()
        self._pool = ThreadPoolExecutor(max_workers=1)

    def decide(self, phase, ctx):
        """Minta keputusan LLM, validasi hasil, dan catat kegagalan backend."""
        if self.disabled:
            return self.fallback.decide(phase, ctx)
        try:
            fut = self._pool.submit(self.complete, build_prompt(phase, ctx))
            try:
                text = fut.result(timeout=self.timeout_s)
            except FutureTimeout:
                raise BackendTimeout("LLM melewati %.2fs" % self.timeout_s)
            out = self._validate(phase, ctx, text)
        except BackendBusy:
            raise
        except BackendError:
            self._fail()
            raise
        except Exception as exc:                     # complete() sendiri error
            self._fail()
            raise BackendError("LLM error: %s" % exc)
        self.failures = 0
        return out

    def _fail(self):
        """Tambah penghitung kegagalan dan nonaktifkan backend jika ambang tercapai."""
        self.failures += 1
        if self.failures >= self.max_failures:
            self.disabled = True

    @staticmethod
    def _validate(phase, ctx, text):
        """Parse dan validasi JSON keputusan LLM untuk fase negosiasi aktif."""
        try:
            s = text.strip()
            if s.startswith("```"):
                s = s.strip("`").lstrip("json").strip()
            data = json.loads(s)
            perf, leader = data["performative"], int(data["leader"])
        except (ValueError, KeyError, TypeError, AttributeError):
            raise BackendError("respons LLM bukan JSON yang valid")
        if perf not in ALLOWED[phase]:
            raise BackendError("performatif %r tidak boleh di fase %s" % (perf, phase))
        if leader not in (ctx["initiator"], ctx["responder"]):
            raise BackendError("leader %r bukan peserta negosiasi" % leader)
        return {"performative": perf, "leader": leader, "reason": str(data.get("reason", ""))[:200]}


# ---------------------------------------------------------------------------
# Pembatas laju untuk backend LLM (kuota API)
# ---------------------------------------------------------------------------
class RateLimiter:
    """Pembatas laju lokal berjendela geser 60 detik. Jika kuota tidak cukup,
    negosiasi langsung fallback ke A* tanpa memanggil API."""

    def __init__(self, rpm, clock=time.monotonic, per_negotiation=3):
        """Siapkan kuota per menit, jam yang dapat diinjeksi, dan biaya per negosiasi."""
        self.rpm, self.clock, self.per_negotiation = rpm, clock, per_negotiation
        self._stamps = deque()
        self._blocked_until = 0.0

    def blocked_for(self):
        """Sisa detik sampai kuota diperkirakan pulih setelah 429."""
        return max(0.0, self._blocked_until - self.clock())

    def try_reserve(self, n=None):
        """Cadangkan slot permintaan jika kuota jendela 60 detik masih cukup."""
        n = self.per_negotiation if n is None else n
        now = self.clock()
        if now < self._blocked_until:
            return False
        while self._stamps and now - self._stamps[0] >= 60.0:
            self._stamps.popleft()
        if len(self._stamps) + n > self.rpm:
            return False
        self._stamps.extend([now] * n)
        return True

    def block(self, seconds):
        """Tahan permintaan baru sampai durasi tunggu yang diminta API berakhir."""
        self._blocked_until = max(self._blocked_until, self.clock() + seconds)


_RETRY_RE = re.compile(
    r"retry in ([0-9]+(?:\.[0-9]+)?)s|retryDelay['\"]?\s*:\s*['\"]?([0-9]+(?:\.[0-9]+)?)s",
    re.I,
)


def is_rate_limit_error(exc):
    """True untuk HTTP 429, RESOURCE_EXHAUSTED (Gemini), atau RateLimitError (Anthropic)."""
    text = str(exc)
    return (getattr(exc, "status_code", None) == 429 or "429" in text
            or "RESOURCE_EXHAUSTED" in text or type(exc).__name__ == "RateLimitError")


def retry_after_seconds(exc, default=60.0, cap=300.0):
    """Waktu tunggu yang diminta API; bila tidak ada, gunakan `default`."""
    match = _RETRY_RE.search(str(exc))
    seconds = float(next(group for group in match.groups() if group)) if match else default
    return min(cap, seconds + 1.0)


def rate_limited(complete, limiter):
    """Bungkus `complete(prompt)->str` dengan pembatas laju dan penanganan 429."""
    def wrapper(prompt):
        """Tolak panggilan saat dibatasi, atau teruskan prompt ke backend."""
        wait = limiter.blocked_for()
        if wait > 0:
            raise BackendBusy("kuota API belum pulih, tunggu %.0fs" % wait)
        if "Fase: propose" in prompt and not limiter.try_reserve():
            raise BackendBusy("batas laju lokal %d permintaan/menit" % limiter.rpm)
        try:
            return complete(prompt)
        except BackendError:
            raise
        except Exception as exc:
            if is_rate_limit_error(exc):
                seconds = retry_after_seconds(exc)
                limiter.block(seconds)
                raise BackendBusy("429 dari API, tunggu %.0fs" % seconds) from exc
            raise
    return wrapper


# ---------------------------------------------------------------------------
# Metrik eksperimen
# ---------------------------------------------------------------------------
@dataclass
class Metrics:
    """Simpan penghitung negosiasi, fallback, keputusan, dan dampak perjalanan."""
    negotiations: int = 0
    rounds_total: int = 0
    max_rounds: int = 0
    agreements: int = 0
    swaps: int = 0              # leader berbeda dari usulan awal (FCFS)
    fallbacks: int = 0
    timeouts: int = 0
    busy: int = 0               # dibatasi laju/kuota; bukan kegagalan LLM
    directives: int = 0
    detours: int = 0            # komitmen "memutar" yang dibuat
    sunk_entries: int = 0       # musuh masuk kayu tenggelam (jebakan biaya 5)
    sunk_turns: int = 0         # turn yang hilang karenanya (biaya - 1)

    def lines(self):
        """Ubah metrik saat ini menjadi baris ringkasan untuk panel game."""
        return ["negosiasi %d (rata2 %.1f putaran, maks %d) · sepakat %d · tukar %d · fallback %d · timeout %d · dibatasi %d"
                % (self.negotiations, (self.rounds_total / self.negotiations) if self.negotiations else 0.0,
                   self.max_rounds, self.agreements, self.swaps, self.fallbacks, self.timeouts, self.busy),
                "direktif %d · komitmen memutar %d · JEBAKAN kayu tenggelam %d (hilang %d turn)"
                % (self.directives, self.detours, self.sunk_entries, self.sunk_turns)]


# ---------------------------------------------------------------------------
# Sistem multi-agent
# ---------------------------------------------------------------------------
class MultiAgentSystem:
    def __init__(self, mode=INDEPENDENT, backend=None, clock=time.perf_counter):
        """Inisialisasi orchestrator, backend, papan pesan, dan state koordinasi."""
        self.mode = mode
        self.backend = backend or RuleBackend()
        self.clock = clock
        self.board = MessageBoard()
        self.metrics = Metrics()
        self.commitments = []
        self._cool = {}
        self._priority = None
        self.names = {}

    # ---- kontrol ----
    def set_mode(self, mode):
        """Ganti mode koordinasi dan reset state agar metrik tidak tercampur."""
        if mode not in MODES:
            raise ValueError("mode tidak dikenal: %r" % (mode,))
        self.mode = mode
        self.reset()          # papan & metrik per mode, agar panel/angka perbandingan tidak tercampur

    def cycle_mode(self):
        """Pindah ke mode berikutnya dalam urutan mode yang tersedia."""
        self.set_mode(MODES[(MODES.index(self.mode) + 1) % len(MODES)])
        return self.mode

    def reset(self):
        """Peta baru: kosongkan papan, komitmen, dan metrik (mode dipertahankan)."""
        self.board.clear()
        self.metrics = Metrics()
        self.commitments, self._cool, self._priority = [], {}, None

    def blocked_for(self, idx):
        """Sel yang HARUS dihindari agent `idx` pada A*-nya turn ini (hasil komitmen memutar)."""
        out = set()
        for cm in self.commitments:
            if cm.yielder == idx and cm.mode == "detour":
                out |= cm.cells
        return frozenset(out)

    def note_move(self, idx, is_wood, turns):
        """Dipanggil game tiap musuh melangkah; mencatat jebakan kayu tenggelam (semua mode)."""
        if is_wood and turns >= sungai.UNSAFE_COST:
            self.metrics.sunk_entries += 1
            self.metrics.sunk_turns += turns - 1

    # ---- siklus per turn ----
    def plan_turn(self, views, env):
        """Dipanggil game SEBELUM semua musuh melangkah di tiap turn."""
        self.names = {v.idx: v.name for v in views}
        if self.mode == INDEPENDENT:
            return
        now, t0 = env.now(), self.clock()
        goal = env.goal()
        paths = {}
        for v in views:
            path, cost = env.plan(v.pos, goal, frozenset())
            if path:
                paths[v.idx] = (path, cost)
        live = [v for v in views if v.idx in paths]
        self._expire(views, paths, env, now)
        if len(live) < 2:
            return
        if self.mode == HYBRID:
            self._post_priority(live, paths, now)
        conflicts = self._detect(live, paths, env, now)
        conflicts.sort(key=lambda c: (min(c.eta.values()), c.a, c.b))
        for c in conflicts[:MAX_NEGOTIATIONS_PER_TURN]:
            if self.clock() - t0 > TURN_BUDGET_S:
                self.metrics.timeouts += 1
                self._cool[(c.a, c.b)] = now + PAIR_COOLDOWN
                continue
            if self.mode == HYBRID:
                self._negotiate(c, now)
            else:
                self._order(c, now)

    # ---- deteksi konflik ----
    def _detect(self, live, paths, env, now):
        """Temukan pasangan agent yang memperebutkan kayu pada waktu berdekatan."""
        etas = {v.idx: arrival_turns(paths[v.idx][0], v.wait, env.turn_cost) for v in live}
        by_idx = {v.idx: v for v in live}
        goal = env.goal()
        out = []
        for i, vi in enumerate(live):
            for vj in live[i + 1:]:
                if self._pair_busy(vi.idx, vj.idx, now):
                    continue
                shared = {}
                for cell, ki in etas[vi.idx].items():
                    kj = etas[vj.idx].get(cell)
                    if (kj is not None and ki <= HORIZON and kj <= HORIZON
                            and env.wood_state(cell) == "floating"
                            and abs(ki - kj) <= SINK_WINDOW):
                        shared[cell] = (ki, kj)
                if not shared:
                    continue
                first_i = min(k[0] for k in shared.values())
                first_j = min(k[1] for k in shared.values())
                a, b = (vi.idx, vj.idx) if (first_i, vi.idx) <= (first_j, vj.idx) else (vj.idx, vi.idx)
                cells = frozenset(shared)
                eta = {vi.idx: first_i, vj.idx: first_j}
                base = {v: paths[v][1] for v in (a, b)}
                detour, trap = {}, {}
                for v in (a, b):
                    p, cost = env.plan(by_idx[v].pos, goal, cells)
                    detour[v] = cost if p else math.inf
                    trap[v] = TRAP_PENALTY * len(cells)
                out.append(Conflict(a, b, cells, eta, base, detour, trap, dict(self.names)))
        return out

    def _pair_busy(self, i, j, now):
        """Periksa apakah pasangan agent sedang cooldown atau masih punya komitmen."""
        if self._cool.get((min(i, j), max(i, j)), -1) >= now:
            return True
        return any({cm.leader, cm.yielder} == {i, j} for cm in self.commitments)

    def _expire(self, views, paths, env, now):
        """Hapus komitmen yang kedaluwarsa, tidak relevan, atau sudah terpenuhi."""
        alive = {v.idx for v in views}
        keep = []
        for cm in self.commitments:
            if now > cm.expires or cm.leader not in alive or cm.yielder not in alive:
                continue
            if any(env.wood_state(c) == "sunk" for c in cm.cells):     # pemimpin sudah lewat: biarkan A* menilai biaya nyata
                continue
            lp = paths.get(cm.leader)
            if lp is not None and not (cm.cells & set(lp[0])):          # pemimpin sudah tidak lewat sana
                continue
            keep.append(cm)
        self.commitments = keep

    # ---- Orchestrator ----
    def _post_priority(self, live, paths, now):
        """Instruksi umum Orchestrator (mode HYBRID): urutan prioritas = jalur terpendek dulu.
        Diposting hanya bila urutan berubah, agar papan tidak banjir."""
        order = tuple(v.idx for v in sorted(live, key=lambda v: (paths[v.idx][1], v.idx)))
        if order != self._priority:
            self._priority = order
            self.board.post(now, "orch", 0, ORCH, "ALL", DIRECTIVE, priority=list(order),
                            text="kejar pemain; prioritas " + ">".join(self.names.get(i, str(i))[:5] for i in order))
            self.metrics.directives += 1

    def _order(self, c, now):
        """CENTRALIZED: Orchestrator memutuskan sepihak berdasarkan prioritas (ETA lebih awal dulu);
        yang lain WAJIB memutar bila ada jalan. Tanpa perbandingan biaya & tanpa pesan balasan."""
        thread = "c%d:%dv%d" % (now, c.a, c.b)
        y = c.b
        mode = "detour" if math.isfinite(c.detour[y]) else "cross_anyway"
        expires = now + c.eta[c.a] + SINK_WINDOW + 1
        self.commitments.append(Commitment(c.cells, c.a, y, mode, expires, thread))
        self.board.post(now, thread, 0, ORCH, y, DIRECTIVE, action=mode.upper(), avoid=sorted(c.cells),
                        text="%s: %s (hindari kayu %s)" % (c.names.get(y, y), mode, sorted(c.cells)[0]))
        self.board.post(now, thread, 0, ORCH, c.a, DIRECTIVE, action="PROCEED", text="lanjut menyeberang")
        self.metrics.directives += 2
        if mode == "detour":
            self.metrics.detours += 1

    # ---- Negosiasi (HYBRID) ----
    def _ctx(self, c, phase, rnd, proposal=None, original=None):
        """Susun konteks konflik dalam format yang dipakai backend negosiasi."""
        agents = {}
        for i in (c.a, c.b):
            d = c.detour[i]
            agents[i] = {"name": c.names.get(i, str(i)), "eta": c.eta[i], "base_cost": round(c.base[i], 2),
                         "detour_cost": None if not math.isfinite(d) else round(d, 2),
                         "trap_penalty": c.trap[i]}
        opts = {l: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in c.yield_option(l).items()}
                for l in (c.a, c.b)}
        return {"phase": phase, "round": rnd, "cells": sorted(c.cells), "initiator": c.a, "responder": c.b,
                "agents": agents, "options": opts, "proposal": proposal, "original": original}

    def _negotiate(self, c, now):
        """Jalankan negosiasi bounded dan buat komitmen atau fallback untuk konflik."""
        m, thread = self.metrics, "n%d:%dv%d" % (now, c.a, c.b)
        m.negotiations += 1
        rounds = 1
        for i in (c.a, c.b):                                   # putaran 1: kedua agent mengumumkan klaim
            self.board.post(now, thread, 1, i, "ALL", CLAIM, eta=c.eta[i], base_cost=round(c.base[i], 1),
                            detour_pen=round(c.detour_pen(i), 1) if math.isfinite(c.detour[i]) else "inf",
                            cells=sorted(c.cells))
        try:
            prop = self.backend.decide("propose", self._ctx(c, "propose", 1))
            self.board.post(now, thread, 1, c.a, c.b, PROPOSE, leader=prop["leader"], reason=prop["reason"])
            resp = self.backend.decide("respond", self._ctx(c, "respond", 1, proposal=prop["leader"]))
            if resp["performative"] == ACCEPT:
                self.board.post(now, thread, 1, c.b, c.a, ACCEPT, leader=prop["leader"], reason=resp["reason"])
                leader = prop["leader"]
            else:                                               # putaran 2: counter-proposal -> konfirmasi
                rounds = 2
                self.board.post(now, thread, 1, c.b, c.a, COUNTER, leader=resp["leader"], reason=resp["reason"])
                conf = self.backend.decide("confirm", self._ctx(c, "confirm", 2, proposal=resp["leader"],
                                                                original=prop["leader"]))
                if conf["performative"] != ACCEPT:
                    self.board.post(now, thread, 2, c.a, c.b, REJECT, leader=prop["leader"], reason=conf["reason"])
                    raise BackendError("tidak sepakat dalam %d putaran" % MAX_ROUNDS)
                self.board.post(now, thread, 2, c.a, c.b, ACCEPT, leader=resp["leader"], reason=conf["reason"])
                leader = resp["leader"]
                m.swaps += int(leader != prop["leader"])
        except BackendError as exc:
            self._fallback(c, thread, now, rounds, exc)
            return
        opt = c.yield_option(leader)
        expires = now + min(c.eta.values()) + SINK_WINDOW + 1
        self.commitments.append(Commitment(c.cells, leader, opt["yielder"], opt["mode"], expires, thread))
        self.board.post(now, thread, rounds, leader, "ALL", COMMIT, leader=leader, yielder=opt["yielder"],
                        mode=opt["mode"], extra=round(opt["extra"], 1))
        m.agreements += 1
        m.rounds_total += rounds
        m.max_rounds = max(m.max_rounds, rounds)
        if opt["mode"] == "detour":
            m.detours += 1

    def _fallback(self, c, thread, now, rounds, exc):
        """Catat kegagalan negosiasi, cooldown pasangan, dan pesan fallback A*."""
        m = self.metrics
        m.fallbacks += 1
        m.rounds_total += rounds
        m.max_rounds = max(m.max_rounds, rounds)
        if isinstance(exc, BackendTimeout):
            m.timeouts += 1
        elif isinstance(exc, BackendBusy):
            m.busy += 1
        self._cool[(c.a, c.b)] = now + PAIR_COOLDOWN
        self.board.post(now, thread, rounds, ORCH, "ALL", FALLBACK, reason=str(exc))

    # ---- tampilan ----
    def summary_lines(self, n_msgs=5):
        """Bangun daftar teks dan warna untuk panel status multi-agent."""
        out = [("Mode: %s · backend: %s · pesan: %d" % (MODE_LABELS[self.mode], self.backend.name, self.board.total), "acc")]
        out += [(ln, "txt") for ln in self.metrics.lines()]
        msgs = self.board.recent(n_msgs)
        if not msgs:
            out.append(("(papan pesan kosong — M: ganti mode)", "dim"))
        for msg in msgs:
            out.append((msg.short(self.names), "good" if msg.kind in (COMMIT, ACCEPT) else
                        "bad" if msg.kind in (FALLBACK, REJECT) else "dim"))
        withr = [m for m in self.board.recent(BOARD_CAPACITY)
                 if m.kind in (PROPOSE, ACCEPT, COUNTER, REJECT) and m.body.get("reason")][-3:]
        if withr:             # jawaban backend (teks bebas bila LLM; kalimat tetap bila RuleBackend)
            out.append(("Alasan terakhir dari backend '%s':" % self.backend.name, "acc"))
            for m in withr:
                who = self.names.get(m.sender, "E%s" % m.sender) if isinstance(m.sender, int) else str(m.sender)
                out.append(("  %s (%s): %s" % (who[:10], m.kind, m.body["reason"]), "txt"))
        return out