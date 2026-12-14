# -*- coding: utf-8 -*-
"""Tes mas.py (Orchestrator + negosiasi sungai + antarmuka LLM).  python -m unittest discover -s tests -v
Bagian unit memakai dunia mini buatan sendiri (tanpa pygame); bagian integrasi butuh pygame."""
import heapq
import math
import os
import random
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import mas as M      # noqa: E402
import sungai as S   # noqa: E402

try:
    import pygame  # noqa: F401
    import game
    HAVE = True
except Exception:    # pragma: no cover
    HAVE = False

# ---------------------------------------------------------------------------
# Dunia mini: 7 baris x 9 kolom. Pemain di (3,0). Sungai di kolom 4:
#   (3,4) = KAYU apung (biaya 1, sekali injak lalu 5) — satu-satunya jalan pintas
#   (0,4) = BATU (jembatan, biaya 1) di baris atas;  sisanya air dalam (biaya 5)
# ---------------------------------------------------------------------------
ROWS, COLS = 7, 9
WOOD = (3, 4)
ROCK = (0, 4)
GOAL = (3, 0)


def cell_cost(cell, wood_sunk=False):
    if cell == WOOD:
        return 5 if wood_sunk else 1
    if cell == ROCK:
        return 1
    return 5 if cell[1] == 4 else 1


def make_env(wood_sunk=False, goal=GOAL, now=0, plan_counter=None):
    def plan(start, goal_, blocked=frozenset()):
        if plan_counter is not None:
            plan_counter[0] += 1
        dist, prev, pq = {start: 0.0}, {}, [(0.0, start)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == goal_:
                path = [u]
                while u in prev:
                    u = prev[u]
                    path.append(u)
                return path[::-1], d
            if d > dist[u]:
                continue
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = (u[0] + dr, u[1] + dc)
                if not (0 <= v[0] < ROWS and 0 <= v[1] < COLS) or (v in blocked and v != goal_):
                    continue
                nd = d + cell_cost(v, wood_sunk)
                if nd < dist.get(v, math.inf) - 1e-9:
                    dist[v], prev[v] = nd, u
                    heapq.heappush(pq, (nd, v))
        return None, math.inf
    return M.Env(plan=plan, turn_cost=lambda c: cell_cost(c, wood_sunk),
                 wood_state=lambda c: ("sunk" if wood_sunk else "floating") if c == WOOD else None,
                 now=lambda: now, goal=lambda: goal)


def views(*specs):
    return [M.AgentView(i, n, pos, w) for i, n, pos, w in specs]


# Near = dekat jembatan batu (memutar murah, +2), Far = jauh dari batu (memutar mahal, +4 atau lebih).
# SWAP : Near tiba lebih awal (inisiator) tapi memutar murah -> menukar peran menghemat 2 turn.
# SAMA : kedua musuh memutar sama mahalnya (= jebakan 4) -> tak ada alasan menukar.
SWAP = views((0, "Near", (1, 5), 0), (1, "Far", (5, 6), 0))
SAMA = views((0, "Far", (3, 6), 0), (1, "Near", (2, 6), 0))


class TestPrimitives(unittest.TestCase):
    def test_arrival_turns_mengikuti_aturan_turn_game(self):
        # rumput 1, kayu 1, lalu air dalam 5, lalu rumput: langkah ke-i terjadi di wait+1+sum(biaya sebelumnya)
        path = [(3, 7), (3, 6), (3, 5), (4, 5), (4, 4), (4, 3)]
        costs = {(3, 6): 1, (3, 5): 1, (4, 5): 1, (4, 4): 5, (4, 3): 1}
        out = M.arrival_turns(path, wait=2, turn_cost=lambda c: costs[c])
        self.assertEqual([out[c] for c in path[1:]], [3, 4, 5, 6, 11])

    def test_jendela_tenggelam_cocok_dengan_KB_sungai(self):
        """SINK_WINDOW harus sama dgn perilaku nyata RiverWorld: diinjak di t -> biaya 5 pada t+1..t+W, 1 lagi di t+W+1."""
        g = [[S.GRASS] * 6 for _ in range(3)]
        g[1][2] = S.WOOD
        w = S.RiverWorld(g, seed=1, p_up=0.0, p_down=1.0)
        w.advance()
        t_step = w.t
        w.step_on(1, 2)
        seen = {}
        for _ in range(M.SINK_WINDOW + 2):
            w.advance()
            seen[w.t - t_step] = w.cost(1, 2)
        for dt in range(1, M.SINK_WINDOW + 1):
            self.assertEqual(seen[dt], S.COST_WOOD_SUNK, "dt=%d" % dt)
        self.assertEqual(seen[M.SINK_WINDOW + 1], S.COST_WOOD_FLOATING)
        self.assertEqual(M.TRAP_PENALTY, 4)

    def test_board(self):
        b = M.MessageBoard(capacity=3)
        for i in range(5):
            b.post(i, "th", 1, 0, "ALL", M.CLAIM, eta=i)
        self.assertEqual(b.total, 5)
        self.assertEqual(len(b.recent(10)), 3)       # kapasitas membatasi memori, bukan hitungan total
        self.assertEqual(b.by_kind[M.CLAIM], 5)


class TestModes(unittest.TestCase):
    def run_turn(self, mode, vs, backend=None, **envkw):
        s = M.MultiAgentSystem(mode, backend=backend)
        s.plan_turn(vs, make_env(**envkw))
        return s

    def test_independen_tidak_koordinasi(self):
        s = self.run_turn(M.INDEPENDENT, SWAP)
        self.assertEqual(s.board.total, 0)
        self.assertEqual(s.blocked_for(0), frozenset())
        self.assertEqual(s.blocked_for(1), frozenset())

    def test_tanpa_konflik_tidak_ada_negosiasi(self):
        far_apart = views((0, "A", (3, 6), 0), (1, "B", (3, 8), 0))   # B tiba jauh setelah jendela tenggelam A
        # A tiba di kayu turn 2; B turn 4 -> selisih 2 <= 5 => konflik. Buat B jauh: tunggu lama.
        far_apart[1].wait = 12
        s = self.run_turn(M.HYBRID, far_apart)
        self.assertEqual(s.metrics.negotiations, 0)

    def test_hybrid_fcfs_diterima_putaran_1(self):
        """Dua musuh sama-sama memutar mahal: tak ada gunanya tukar -> setuju usulan awal dalam 1 putaran."""
        vs = views((0, "A", (3, 6), 0), (1, "B", (3, 7), 0))
        s = self.run_turn(M.HYBRID, vs)
        m = s.metrics
        self.assertEqual((m.negotiations, m.agreements, m.swaps, m.fallbacks), (1, 1, 0, 0))
        self.assertEqual(m.max_rounds, 1)
        cm = s.commitments[0]
        self.assertEqual((cm.leader, cm.yielder), (0, 1))                   # A tiba duluan -> A menyeberang duluan
        kinds = [x.kind for x in s.board.recent(20) if x.kind != M.DIRECTIVE]
        self.assertEqual(kinds, [M.CLAIM, M.CLAIM, M.PROPOSE, M.ACCEPT, M.COMMIT])

    def test_hybrid_tukar_peran_bila_menghemat(self):
        """Near tiba duluan tapi memutar murah (+2); Far memutar mahal -> Far menyeberang, Near mengalah (COUNTER, 2 putaran)."""
        s = self.run_turn(M.HYBRID, SWAP)
        m = s.metrics
        self.assertEqual((m.negotiations, m.agreements, m.swaps, m.fallbacks), (1, 1, 1, 0))
        self.assertEqual(m.max_rounds, 2)
        cm = s.commitments[0]
        self.assertEqual(cm.leader, 1)                                      # Far menyeberang duluan
        self.assertEqual((cm.yielder, cm.mode), (0, "detour"))              # Near memutar lewat batu
        self.assertEqual(s.blocked_for(0), frozenset({WOOD}))
        self.assertEqual(s.blocked_for(1), frozenset())
        kinds = [x.kind for x in s.board.recent(20) if x.kind != M.DIRECTIVE]
        self.assertEqual(kinds, [M.CLAIM, M.CLAIM, M.PROPOSE, M.COUNTER, M.ACCEPT, M.COMMIT])

    def test_hybrid_biaya_total_lebih_kecil_dari_fcfs(self):
        """Keputusan hybrid pada skenario SWAP menghemat (4 - 2) turn dibanding siapa-cepat-dia-dulu."""
        env = make_env()
        s = M.MultiAgentSystem(M.HYBRID)
        s.names = {0: "Near", 1: "Far"}
        paths = {v.idx: env.plan(v.pos, env.goal(), frozenset()) for v in SWAP}
        c = s._detect(SWAP, paths, env, 0)[0]
        fcfs, best = c.yield_option(c.a)["extra"], min(c.yield_option(c.a)["extra"], c.yield_option(c.b)["extra"])
        self.assertEqual((fcfs, best), (4, 2.0))

    def test_hybrid_mengalah_dgn_menyeberang_tetap_bila_memutar_lebih_mahal(self):
        """Kedua musuh jauh dari batu: memutar (>4) lebih mahal dari jebakan (4) -> yielder cross_anyway, tak ada blokir."""
        vs = views((0, "A", (4, 6), 0), (1, "B", (4, 7), 0))
        s = self.run_turn(M.HYBRID, vs)
        self.assertEqual(s.commitments[0].mode, "cross_anyway")
        self.assertEqual(s.blocked_for(0) | s.blocked_for(1), frozenset())

    def test_centralized_prioritas_sepihak_tanpa_pesan_agent(self):
        s = self.run_turn(M.CENTRALIZED, SAMA)
        cm = s.commitments[0]
        self.assertEqual((cm.leader, cm.yielder), (0, 1))                   # yang tiba duluan menang, tanpa hitung biaya
        self.assertEqual(s.board.by_kind[M.DIRECTIVE], 2)
        for k in (M.CLAIM, M.PROPOSE, M.COUNTER, M.ACCEPT):
            self.assertEqual(s.board.by_kind[k], 0)

    def test_komitmen_tidak_dinegosiasi_ulang_dan_kedaluwarsa(self):
        s = M.MultiAgentSystem(M.HYBRID)
        s.plan_turn(SWAP, make_env(now=0))
        old = s.commitments[0]
        s.plan_turn(SWAP, make_env(now=1))
        self.assertEqual(s.metrics.negotiations, 1)                         # turn berikutnya tidak mengulang
        self.assertIn(old, s.commitments)
        s.plan_turn(SWAP, make_env(now=old.expires + 1))                    # lewat masa berlaku
        self.assertNotIn(old, s.commitments)

    def test_komitmen_lepas_saat_kayu_sudah_tenggelam(self):
        s = M.MultiAgentSystem(M.HYBRID)
        s.plan_turn(SWAP, make_env(now=0))
        self.assertEqual(s.blocked_for(0), frozenset({WOOD}))
        s.plan_turn(SWAP, make_env(now=1, wood_sunk=True))                  # pemimpin sudah lewat -> A* pakai biaya nyata
        self.assertEqual(s.blocked_for(0), frozenset())

    def test_batas_putaran_selalu_le_2(self):
        rng = random.Random(3)
        s = M.MultiAgentSystem(M.HYBRID)
        for t in range(60):
            vs = views((0, "A", (rng.randint(1, 5), rng.randint(5, 8)), 0), (1, "B", (rng.randint(1, 5), rng.randint(5, 8)), rng.randint(0, 3)))
            s.commitments, s._cool = [], {}
            s.plan_turn(vs, make_env(now=t))
        self.assertGreater(s.metrics.negotiations, 5)
        self.assertLessEqual(s.metrics.max_rounds, M.MAX_ROUNDS)

    def test_anggaran_waktu_per_turn_memicu_fallback(self):
        ticks = iter(range(0, 1000))
        s = M.MultiAgentSystem(M.HYBRID, clock=lambda: next(ticks) * 1.0)   # tiap panggilan clock = +1 detik
        s.plan_turn(SAMA, make_env())
        self.assertEqual(s.metrics.negotiations, 0)
        self.assertEqual(s.metrics.timeouts, 1)
        self.assertEqual(s.blocked_for(0) | s.blocked_for(1), frozenset())  # A* biasa


class TestLLMBackend(unittest.TestCase):
    def hybrid(self, complete, **kw):
        return M.MultiAgentSystem(M.HYBRID, backend=M.LLMBackend(complete, **kw))

    def test_llm_valid_dipakai(self):
        calls = []

        def complete(prompt):
            calls.append(prompt)
            phase = "propose" if "Fase: propose" in prompt else "respond"
            return '{"performative": "%s", "leader": 0, "reason": "ok"}' % ("PROPOSE" if phase == "propose" else "ACCEPT")
        s = self.hybrid(complete)
        s.plan_turn(SAMA, make_env())
        self.assertEqual((s.metrics.agreements, s.metrics.fallbacks), (1, 0))
        self.assertEqual(len(calls), 2)
        self.assertEqual(s.commitments[0].leader, 0)
        self.assertIn("Fase: propose", calls[0])

    def test_llm_timeout_fallback_ke_astar(self):
        import time as _t
        s = self.hybrid(lambda p: (_t.sleep(0.3), "{}")[1], timeout_s=0.02)
        s.plan_turn(SAMA, make_env())
        self.assertEqual((s.metrics.agreements, s.metrics.fallbacks, s.metrics.timeouts), (0, 1, 1))
        self.assertEqual(s.commitments, [])
        self.assertEqual(s.blocked_for(0) | s.blocked_for(1), frozenset())
        self.assertEqual(s.board.recent(1)[0].kind, M.FALLBACK)

    def test_llm_respons_rusak_atau_tidak_valid_fallback(self):
        for bad in ("bukan json", '{"performative": "ACCEPT", "leader": 0}',            # fase propose butuh PROPOSE
                    '{"performative": "PROPOSE", "leader": 99}', '[]'):
            s = self.hybrid(lambda p, b=bad: b)
            s.plan_turn(SAMA, make_env())
            self.assertEqual((s.metrics.agreements, s.metrics.fallbacks), (0, 1), bad)
            self.assertEqual(s.blocked_for(1), frozenset())

    def test_cooldown_dan_sirkuit_pemutus(self):
        be = M.LLMBackend(lambda p: "rusak", max_failures=2)
        s = M.MultiAgentSystem(M.HYBRID, backend=be)
        s.plan_turn(SAMA, make_env(now=0))
        s.plan_turn(SAMA, make_env(now=1))                  # pasangan masih cooldown -> tidak mencoba LLM lagi
        self.assertEqual(s.metrics.fallbacks, 1)
        s.plan_turn(SAMA, make_env(now=0 + M.PAIR_COOLDOWN + 1))
        self.assertEqual(s.metrics.fallbacks, 2)
        self.assertTrue(be.disabled)                             # 2 gagal beruntun -> LLM dimatikan
        s.plan_turn(SAMA, make_env(now=20))                 # kini RuleBackend yang memutuskan
        self.assertEqual(s.metrics.agreements, 1)


# Teks error Gemini dengan kuota habis.
ERR_429 = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Quota exceeded. "
           "Please retry in 55.528384318s.', 'status': 'RESOURCE_EXHAUSTED', "
           "'details': [{'retryDelay': '55s'}]}}")


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class TestRateLimit(unittest.TestCase):
    def test_parse_rate_limit_and_retry_delay(self):
        error = Exception(ERR_429)
        self.assertTrue(M.is_rate_limit_error(error))
        self.assertAlmostEqual(M.retry_after_seconds(error), 56.528, places=2)
        self.assertEqual(M.retry_after_seconds(Exception("'retryDelay': '55s'")), 56.0)
        self.assertEqual(M.retry_after_seconds(Exception("429 without retry info")), 61.0)
        self.assertFalse(M.is_rate_limit_error(Exception("connection failed")))

    def test_sliding_window_reserves_per_negotiation(self):
        clock = FakeClock()
        limiter = M.RateLimiter(6, clock=clock)
        self.assertTrue(limiter.try_reserve())
        self.assertTrue(limiter.try_reserve())
        self.assertFalse(limiter.try_reserve())
        clock.t += 59.0
        self.assertFalse(limiter.try_reserve())
        clock.t += 1.5
        self.assertTrue(limiter.try_reserve())

    def test_followup_phases_use_reserved_slots(self):
        clock, calls = FakeClock(), []
        limiter = M.RateLimiter(3, clock=clock)
        complete = M.rate_limited(lambda prompt: calls.append(prompt) or "ok", limiter)
        complete("Fase: propose. x")
        complete("Fase: respond. x")
        complete("Fase: confirm. x")
        self.assertEqual(len(calls), 3)
        with self.assertRaises(M.BackendBusy):
            complete("Fase: propose. x")
        self.assertEqual(len(calls), 3)

    def test_429_blocks_until_retry_time(self):
        clock, calls = FakeClock(), []

        def api(prompt):
            calls.append(prompt)
            raise Exception(ERR_429)

        complete = M.rate_limited(api, M.RateLimiter(15, clock=clock))
        with self.assertRaises(M.BackendBusy):
            complete("Fase: propose. x")
        with self.assertRaises(M.BackendBusy):
            complete("Fase: propose. x")
        self.assertEqual(len(calls), 1)
        clock.t += 57.0
        with self.assertRaises(M.BackendBusy):
            complete("Fase: propose. x")
        self.assertEqual(len(calls), 2)

    def test_non_rate_limit_errors_propagate(self):
        complete = M.rate_limited(
            lambda prompt: (_ for _ in ()).throw(RuntimeError("connection failed")),
            M.RateLimiter(15),
        )
        with self.assertRaises(RuntimeError):
            complete("Fase: propose. x")

    def test_429_does_not_count_as_backend_failure(self):
        clock = FakeClock()
        backend = M.LLMBackend(
            M.rate_limited(lambda prompt: (_ for _ in ()).throw(Exception(ERR_429)),
                           M.RateLimiter(15, clock=clock)),
            max_failures=2,
        )
        ctx = {"phase": "propose", "round": 1, "cells": [[3, 4]], "initiator": 0, "responder": 1,
               "agents": {}, "options": {}, "proposal": None, "original": None}
        for _ in range(2):
            with self.assertRaises(M.BackendBusy):
                backend.decide("propose", ctx)
        self.assertEqual(backend.failures, 0)
        self.assertFalse(backend.disabled)

    def test_busy_falls_back_and_counts_limited_negotiation(self):
        clock = FakeClock()
        backend = M.LLMBackend(
            M.rate_limited(lambda prompt: (_ for _ in ()).throw(Exception(ERR_429)),
                           M.RateLimiter(15, clock=clock)),
            max_failures=2,
        )
        system = M.MultiAgentSystem(M.HYBRID, backend=backend)
        system.plan_turn(SAMA, make_env())
        self.assertEqual((system.metrics.fallbacks, system.metrics.busy), (1, 1))
        self.assertEqual(backend.failures, 0)
        self.assertFalse(backend.disabled)
        self.assertEqual(system.blocked_for(0) | system.blocked_for(1), frozenset())

    def test_llm_can_resume_after_retry_window(self):
        clock = FakeClock()
        limited = {"value": True}

        def api(prompt):
            if limited["value"]:
                raise Exception(ERR_429)
            phase = "propose" if "Fase: propose" in prompt else "respond"
            perf = "PROPOSE" if phase == "propose" else "ACCEPT"
            return '{"performative": "%s", "leader": 0, "reason": "ok"}' % perf

        backend = M.LLMBackend(M.rate_limited(api, M.RateLimiter(15, clock=clock)))
        system = M.MultiAgentSystem(M.HYBRID, backend=backend)
        system.plan_turn(SAMA, make_env(now=0))
        self.assertEqual((system.metrics.agreements, system.metrics.busy), (0, 1))
        limited["value"] = False
        clock.t += 60.0
        system.plan_turn(SAMA, make_env(now=M.PAIR_COOLDOWN + 1))
        self.assertEqual(system.metrics.agreements, 1)


@unittest.skipUnless(HAVE, "pygame tidak tersedia")
class TestGameIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        random.seed(11)
        cls.g = game.Game()

    def test_search_blocked(self):
        g = self.g
        g.new_map()
        start = g.player
        goal = next(p for p in g.passable if p != start and abs(p[0] - start[0]) + abs(p[1] - start[1]) >= 6)
        base = game.search(g.grid, start, goal, True, game.HEURISTICS["octile"])
        mid = base["path"][len(base["path"]) // 2]
        res = game.search(g.grid, start, goal, True, game.HEURISTICS["octile"], blocked=frozenset({mid}))
        if res["path"]:
            self.assertNotIn(mid, res["path"])
            self.assertGreaterEqual(res["cost"], base["cost"] - 1e-9)

    def test_toggle_mode_dan_pass_turns_semua_mode(self):
        g = self.g
        self.assertEqual(g.mas.mode, M.INDEPENDENT)
        seen = []
        for _ in range(3):
            g.cycle_mas_mode()
            seen.append(g.mas.mode)
            random.seed(2)
            g.new_map()
            g.in_combat = False
            g.check_enemy_contact = lambda: None
            g._pass_turns(40)
        self.assertEqual(seen, [M.CENTRALIZED, M.HYBRID, M.INDEPENDENT])
        g.show_mas_board()
        self.assertTrue(g.last_search_info["lines"])
        del g.check_enemy_contact

    def test_new_map_mereset_papan_dan_metrik(self):
        g = self.g
        g.mas.board.post(0, "x", 1, 0, "ALL", M.CLAIM)
        g.mas.metrics.negotiations = 5
        g.new_map()
        self.assertEqual((g.mas.board.total, g.mas.metrics.negotiations), (0, 0))

    def test_mode_deterministik_dan_independen_sama_dengan_perilaku_asli(self):
        """Mode Independen harus identik dgn game asli (tanpa blokir): jalur musuh sama dgn A* langsung."""
        g = self.g
        random.seed(4)
        g.new_map()
        g.mas.set_mode(M.INDEPENDENT)
        e = g.enemies[0]
        direct = game.search(g.grid, e["pos"], g.player, g.diagonal, g.current_heuristic_fn())["path"]
        self.assertEqual(g.mas.blocked_for(e["idx"]), frozenset())
        g._step_single_enemy(e)
        self.assertEqual(e["pos"], direct[1])


if __name__ == "__main__":
    unittest.main()
