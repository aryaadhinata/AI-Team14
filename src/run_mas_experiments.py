# -*- coding: utf-8 -*-
"""Eksperimen perbandingan perilaku musuh: Independen (A*) vs Centralized (Orchestrator) vs Hybrid (Negosiasi).

    python src/run_mas_experiments.py [--seeds 40] [--max-turns 150] [--scenario default|bank|both]

Setup (headless, tanpa jendela): peta, posisi musuh, dan pasang IDENTIK untuk ketiga mode (dipasangkan per seed).
Pemain DIAM di titik spawn; duel dimatikan. Sebuah musuh dianggap "tiba" bila jaraknya (Chebyshev) <= 1
dari pemain; musuh yang tiba dikeluarkan dari simulasi. Skenario:
    default : spawn bawaan game (musuh tersebar bertingkat; hanya sebagian harus menyeberang sungai)
    bank    : semua musuh dilahirkan di tepi kanan peta (seberang sungai) -> paksa mereka berebut kayu/batu
Metrik: rata-rata waktu tiba, waktu tiba musuh TERAKHIR (makespan), jumlah jebakan kayu tenggelam (masuk
kayu berbiaya 5), jumlah pesan di papan, dan ms komputasi MAS per turn.
"""
import argparse
import os
import random
import statistics as st
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import game  # noqa: E402
import mas  # noqa: E402


def place_bank(g, rng):
    """Pindahkan semua musuh ke tepi kanan peta (seberang sungai dari pemain)."""
    taken = []
    for e in g.enemies:
        for _ in range(500):
            r, c = rng.randint(1, game.ROWS - 2), rng.randint(game.COLS - 8, game.COLS - 2)
            pos = game.nearest_passable_cell(g.passable, r, c)
            if g._spawnable(pos) and all(abs(pos[0] - q[0]) + abs(pos[1] - q[1]) >= 3 for q in taken):
                e["pos"] = pos
                taken.append(pos)
                break


def run_once(g, seed, scenario, mode, max_turns):
    random.seed(seed)
    g.new_map()
    if scenario == "bank":
        place_bank(g, random.Random(seed * 7919 + 1))
    for e in g.enemies:
        e["wait"] = 0
    g.in_combat = False
    g.check_enemy_contact = lambda: None            # tanpa duel
    g.mas.set_mode(mode)
    spent = [0.0]
    orig = g.mas.plan_turn

    def timed(*a, **k):
        t0 = time.perf_counter()
        orig(*a, **k)
        spent[0] += time.perf_counter() - t0
    g.mas.plan_turn = timed
    arrivals = {}
    for turn in range(1, max_turns + 1):
        g._pass_turns(1)
        for e in g.enemies:
            if e["alive"] and max(abs(e["pos"][0] - g.player[0]), abs(e["pos"][1] - g.player[1])) <= 1:
                arrivals[e["idx"]] = turn
                e["alive"] = False
        if not g.alive_enemies():
            break
    g.mas.plan_turn = orig
    times = [arrivals.get(e["idx"], max_turns) for e in g.enemies]
    m = g.mas.metrics
    return {"mean": st.mean(times), "last": max(times), "unarrived": sum(1 for e in g.enemies if e["idx"] not in arrivals),
            "traps": m.sunk_entries, "msgs": g.mas.board.total, "nego": m.negotiations, "fallbacks": m.fallbacks,
            "swaps": m.swaps, "directives": m.directives, "detours": m.detours,
            "ms_turn": 1000 * spent[0] / max(1, turn)}


def report(scenario, results, seeds):
    print("\n" + "=" * 100)
    print("SKENARIO: %s  (%d peta, dipasangkan per seed)" % (scenario, len(seeds)))
    print("=" * 100)
    conflict_seeds = [s for s in seeds if results[mas.HYBRID][s]["nego"] + results[mas.CENTRALIZED][s]["directives"] > 0]
    for label, subset in (("SEMUA PETA", seeds), ("PETA DENGAN >=1 KONFLIK KAYU TERDETEKSI (%d)" % len(conflict_seeds), conflict_seeds)):
        if not subset:
            continue
        print("\n-- %s" % label)
        print("%-14s %10s %10s %9s %9s %8s %8s %9s" % ("mode", "rata2 tiba", "tiba akhir", "jebakan", "pesan", "negosiasi", "fallback", "ms/turn"))
        for mode in mas.MODES:
            rs = [results[mode][s] for s in subset]
            f = lambda k: st.mean(r[k] for r in rs)
            print("%-14s %10.2f %10.2f %9.2f %9.1f %8.2f %8.2f %9.2f" % (
                mas.MODE_SHORT[mode], f("mean"), f("last"), f("traps"), f("msgs"), f("nego"), f("fallbacks"), f("ms_turn")))
        base = results[mas.INDEPENDENT]
        for mode in (mas.CENTRALIZED, mas.HYBRID):
            d_mean = [results[mode][s]["mean"] - base[s]["mean"] for s in subset]
            d_last = [results[mode][s]["last"] - base[s]["last"] for s in subset]
            better = sum(1 for x in d_mean if x < -1e-9)
            worse = sum(1 for x in d_mean if x > 1e-9)
            se = (st.stdev(d_mean) / len(d_mean) ** 0.5) if len(d_mean) > 1 else float("nan")
            print("  %s vs Independen: selisih rata2 tiba %+.2f ± %.2f (SE) turn (lebih cepat di %d, lebih lambat di %d, sama di %d) · selisih tiba-akhir %+.2f"
                  % (mas.MODE_SHORT[mode], st.mean(d_mean), se, better, worse, len(subset) - better - worse, st.mean(d_last)))
        d_hc = [results[mas.HYBRID][s]["mean"] - results[mas.CENTRALIZED][s]["mean"] for s in subset]
        if len(d_hc) > 1:
            print("  Hybrid vs Centralized: selisih rata2 tiba %+.2f ± %.2f (SE) turn" % (st.mean(d_hc), st.stdev(d_hc) / len(d_hc) ** 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--scenario", choices=("default", "bank", "both"), default="both")
    args = ap.parse_args()
    random.seed(0)
    g = game.Game()
    seeds = list(range(1, args.seeds + 1))
    for scenario in (("default", "bank") if args.scenario == "both" else (args.scenario,)):
        results = {m: {s: run_once(g, s, scenario, m, args.max_turns) for s in seeds} for m in mas.MODES}
        report(scenario, results, seeds)


if __name__ == "__main__":
    main()
