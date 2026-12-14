# -*- coding: utf-8 -*-
"""Hybrid dengan RuleBackend vs Hybrid dengan LLM, peta sama (dipasangkan per seed).

Taruh di folder src/. Contoh:
    python src/run_llm_experiments.py --backend fake --seeds 3          (uji jalur, tanpa API)
    python src/run_llm_experiments.py --backend gemini --seeds 20 --trace bukti.jsonl
    python src/run_llm_experiments.py --backend gemini --rpm 30
"""
import argparse
import math
import statistics as st
import time

import run_mas_experiments as exp   # mengatur SDL dummy sebelum game diimpor
import game
import mas
import main_llm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("gemini", "claude", "fake"), default="gemini")
    ap.add_argument("--model", default=None)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--rpm", type=int, default=15, help="batas permintaan API per menit (0 = tanpa pembatas)")
    ap.add_argument("--delay", type=float, default=0.0, help="jeda antar panggilan (detik), untuk batas kuota API")
    ap.add_argument("--trace", default=None)
    ap.add_argument("--max-turns", type=int, default=150)
    args = ap.parse_args()
    args.quiet = True
    args.max_failures = 10 ** 9     # jangan diam-diam pindah ke RuleBackend di tengah eksperimen

    llm = main_llm.build_backend(args)
    calls = [0]
    complete = llm.complete

    def counted_complete(prompt):
        calls[0] += 1
        return complete(prompt)
    llm.complete = counted_complete

    decide = llm.decide

    def counted(phase, ctx):
        time.sleep(args.delay)
        return decide(phase, ctx)
    llm.decide = counted

    # anggaran 50 ms akan membuang negosiasi ke-2 dan ke-3 tiap turn bila LLM lambat
    mas.TURN_BUDGET_S = math.inf

    g = game.Game()
    rows = {"rule": [], "llm": []}
    for seed in range(args.seeds):
        for name, backend in (("rule", mas.RuleBackend()), ("llm", llm)):
            g.mas.backend = backend
            rows[name].append(exp.run_once(g, seed, "bank", mas.HYBRID, args.max_turns))
        print("seed %d selesai, total panggilan LLM: %d" % (seed, calls[0]), flush=True)

    print("\n%-6s %12s %10s %11s %10s %9s" % ("", "rata2 tiba", "jebakan", "negosiasi", "fallback", "tukar"))
    for name, data in rows.items():
        avg = {k: st.mean(d[k] for d in data) for k in ("mean", "traps", "nego", "fallbacks", "swaps")}
        print("%-6s %12.2f %10.2f %11.2f %10.2f %9.2f"
              % (name, avg["mean"], avg["traps"], avg["nego"], avg["fallbacks"], avg["swaps"]))
    diff = [a["mean"] - b["mean"] for a, b in zip(rows["llm"], rows["rule"])]
    se = st.stdev(diff) / math.sqrt(len(diff)) if len(diff) > 1 else 0.0
    print("LLM - Rule, rata2 tiba: %+.2f ± %.2f (SE) turn" % (st.mean(diff), se))


if __name__ == "__main__":
    main()
