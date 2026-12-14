# -*- coding: utf-8 -*-
"""Periksa berkas jejak LLM (JSONL dari `main_llm.py --trace`).
Pakai dari root repo:   python cek_llm.py bukti.jsonl
Menampilkan: jumlah panggilan, galat, latensi, dan seberapa sering jawaban LLM sama dengan RuleBackend
untuk KONTEKS YANG SAMA (dibaca ulang dari prompt yang tersimpan)."""
import json
import os
import statistics as st
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import mas  # noqa: E402


def ctx_from(prompt):
    raw = prompt.split("Data (JSON): ")[1].split("\nBalas HANYA")[0]
    ctx = json.loads(raw)
    for key in ("options", "agents"):                       # JSON mengubah kunci int menjadi string
        ctx[key] = {int(k): v for k, v in ctx[key].items()}
    return ctx


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "bukti.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if r.get("ok")]
    bad = [r for r in rows if not r.get("ok")]
    print("Berkas: %s | baris: %d | berhasil: %d | gagal: %d" % (path, len(rows), len(ok), len(bad)))
    if bad:
        print("\nGalat (dikelompokkan):")
        for msg, n in Counter(r.get("error", "?")[:70].replace("\n", " ") for r in bad).most_common():
            print("  %3dx  %s" % (n, msg))
    if ok:
        t = [r["detik"] for r in ok]
        print("\nLatensi panggilan berhasil: rata-rata %.2fs, maks %.2fs" % (st.mean(t), max(t)))
        print("Per fase:", dict(Counter(r["fase"] for r in ok)))

    rule, same, diffs, invalid = mas.RuleBackend(), 0, [], 0
    perf = Counter()
    for r in ok:
        try:
            ctx = ctx_from(r["prompt"])
            ans = mas.LLMBackend._validate(r["fase"], ctx, r["jawaban_mentah"])
        except Exception as exc:                            # jawaban tak lolos validator game
            invalid += 1
            print("  TIDAK VALID (%s): %s" % (exc, " ".join(str(r.get("jawaban_mentah"))[:80].split())))
            continue
        perf[ans["performative"]] += 1
        exp = rule.decide(r["fase"], ctx)
        if (ans["performative"], ans["leader"]) == (exp["performative"], exp["leader"]):
            same += 1
        else:
            diffs.append((r, ctx, ans, exp))
    n = len(ok) - invalid
    if n:
        print("\nJawaban valid: %d dari %d berhasil | performatif LLM: %s" % (n, len(ok), dict(perf)))
        print("Sama dengan RuleBackend pada konteks yang sama: %d/%d (%.0f%%)" % (same, n, 100.0 * same / n))
    for r, ctx, ans, exp in diffs:
        print("\n  BEDA di fase %s [%s]" % (r["fase"], r.get("waktu", "")))
        print("    LLM : %s leader=%s  | %s" % (ans["performative"], ans["leader"], ans["reason"]))
        print("    Aturan: %s leader=%s | %s" % (exp["performative"], exp["leader"], exp["reason"]))
        print("    biaya tambahan jika leader X: %s" % {k: v["extra"] for k, v in ctx["options"].items()})


if __name__ == "__main__":
    main()
