# -*- coding: utf-8 -*-
"""
main_llm.py - jalankan game dengan backend negosiasi musuh berbasis LLM (Claude).

    pip install anthropic
    export ANTHROPIC_API_KEY=...            # Windows (PowerShell): $env:ANTHROPIC_API_KEY="..."

    python src/main_llm.py --check                  # uji 1 panggilan ke Claude, tanpa membuka game
    python src/main_llm.py                          # game + Claude (mode musuh langsung Hybrid)
    python src/main_llm.py --backend gemini         # pakai Gemini (pip install google-genai, GEMINI_API_KEY)
    python src/main_llm.py --backend fake           # tanpa API: LLM palsu untuk uji jalur
    python src/main_llm.py --backend rule           # RuleBackend bawaan (tanpa LLM)
    python src/main_llm.py --model claude-sonnet-5-5 --timeout 4
    python src/main_llm.py --backend gemini --model gemini-3.5-flash-lite
    python src/main_llm.py --backend gemini --rpm 30
    python src/main_llm.py --backend gemini --timeout 10 --demo   # semua musuh di seberang sungai: negosiasi cepat terpicu
    python src/main_llm.py --backend gemini --trace bukti.jsonl   # simpan prompt + jawaban mentah tiap panggilan
    python src/main_llm.py --backend gemini --style "tulis alasan dalam bahasa Inggris, awali dengan kata AHOY"

LLM HANYA dipanggil bila dua musuh bertabrakan di kayu yang sama DAN mode musuh = Hybrid
(tombol M). Tekan B untuk melihat papan pesan; baris pertama menampilkan 'backend: llm' atau
'backend: rule' (bila LLM dimatikan sirkuit pemutus setelah gagal beruntun).
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mas  # noqa: E402

DEFAULT_MODELS = {"claude": "claude-haiku-5-5", "gemini": "gemini-3.5-flash-lite"}

SYSTEM_PROMPT = (
    "Kamu adalah modul keputusan untuk agent musuh dalam game. "
    "Balas HANYA dengan satu objek JSON valid, tanpa teks lain dan tanpa markdown."
)


def make_claude_complete(model, timeout_s):
    """Bangun fungsi complete(prompt)->str yang memanggil Claude lewat Anthropic SDK."""
    try:
        import anthropic
    except ImportError:
        sys.exit("Paket 'anthropic' belum terpasang. Jalankan: pip install anthropic")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY belum diatur di environment.")
    # max_retries=0: timeout & fallback sepenuhnya dikendalikan LLMBackend (mas.py).
    client = anthropic.Anthropic(timeout=timeout_s + 1.0, max_retries=0)

    def complete(prompt):
        msg = client.messages.create(
            model=model,
            max_tokens=150,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    return complete


def make_gemini_complete(model, timeout_s):
    """Bangun fungsi complete(prompt)->str yang memanggil Gemini lewat Google Gen AI SDK."""
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        sys.exit("Paket 'google-genai' belum terpasang. Jalankan: pip install google-genai")
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        sys.exit("GEMINI_API_KEY belum diatur di environment.")
    # Client membaca kunci dari GEMINI_API_KEY (atau GOOGLE_API_KEY). timeout HTTP dalam milidetik; Gemini mewajibkan minimal 10 detik
    # (batas tunggu game tetap --timeout lewat LLMBackend; panggilan lambat tetap jadi fallback).
    client = genai.Client(http_options=types.HttpOptions(timeout=int(max(10.0, timeout_s + 1.0) * 1000)))
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",   # minta keluaran JSON
        max_output_tokens=1024,                  # longgar: model 'thinking' ikut memakai kuota ini
    )

    def complete(prompt):
        resp = client.models.generate_content(model=model, contents=prompt, config=config)
        return resp.text or ""

    return complete


def fake_complete(prompt):
    """LLM palsu (tanpa API): selalu setuju pada usulan inisiator. Untuk menguji jalurnya."""
    phase = prompt.split("Fase: ")[1].split(".")[0]
    data = json.loads(prompt.split("Data (JSON): ")[1].split("\nBalas")[0])
    perf = {"propose": mas.PROPOSE, "respond": mas.ACCEPT, "confirm": mas.ACCEPT}[phase]
    return json.dumps({"performative": perf, "leader": data["initiator"], "reason": "fake"})


def logged(complete, label, trace_path=None, verbose=True):
    """Bungkus complete() agar tiap panggilan LLM dicatat di terminal (fase, durasi, hasil).
    Durasi dicatat sampai panggilan SELESAI, juga bila game sudah menyerah karena timeout."""
    def trace(**row):
        if trace_path:                       # jejak audit: satu baris JSON per panggilan
            row["waktu"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def wrapper(prompt):
        phase = prompt.split("Fase: ")[1].split(".")[0] if "Fase: " in prompt else "?"
        t0 = time.perf_counter()
        try:
            out = complete(prompt)
        except Exception as exc:
            dt = time.perf_counter() - t0
            if verbose:
                print("[LLM %s] fase=%s GAGAL setelah %.2fs: %s" % (label, phase, dt, exc), flush=True)
            trace(backend=label, fase=phase, detik=round(dt, 3), ok=False, error=str(exc), prompt=prompt)
            raise
        dt = time.perf_counter() - t0
        if verbose:
            print("[LLM %s] fase=%s %.2fs -> %s" % (label, phase, dt, " ".join(str(out).split())), flush=True)
        trace(backend=label, fase=phase, detik=round(dt, 3), ok=True, prompt=prompt, jawaban_mentah=out)
        return out
    return wrapper


def place_bank(g, rng):
    """Pindahkan semua musuh ke tepi kanan peta (seberang sungai dari pemain) supaya mereka
    berebut kayu/batu. Sama dengan skenario 'bank' di run_mas_experiments.py."""
    import game
    taken = []
    for e in g.enemies:
        for _ in range(500):
            r, c = rng.randint(1, game.ROWS - 2), rng.randint(game.COLS - 8, game.COLS - 2)
            pos = game.nearest_passable_cell(g.passable, r, c)
            if g._spawnable(pos) and all(abs(pos[0] - q[0]) + abs(pos[1] - q[1]) >= 3 for q in taken):
                e["pos"] = pos
                e["wait"] = 0
                taken.append(pos)
                break


def enable_demo(g):
    """Mode demo: tiap peta baru (juga tombol N) menaruh semua musuh di seberang sungai."""
    rng = random.Random()
    original_new_map = g.new_map

    def new_map():
        original_new_map()
        place_bank(g, rng)

    g.new_map = new_map
    place_bank(g, rng)


def build_backend(args):
    if args.backend == "rule":
        return mas.RuleBackend()
    if args.backend == "fake":
        complete = fake_complete
    elif args.backend == "gemini":
        complete = make_gemini_complete(args.model or DEFAULT_MODELS["gemini"], args.timeout)
    else:
        complete = make_claude_complete(args.model or DEFAULT_MODELS["claude"], args.timeout)
    if args.backend != "rule" and (not args.quiet or args.trace):
        complete = logged(complete, args.backend, args.trace, verbose=not args.quiet)
    if args.backend in ("claude", "gemini") and args.rpm > 0:
        complete = mas.rate_limited(complete, mas.RateLimiter(args.rpm))
    return mas.LLMBackend(complete, timeout_s=args.timeout, max_failures=args.max_failures)


def check(backend):
    """Satu negosiasi contoh (fase 'propose') untuk memastikan backend + API key berfungsi."""
    ctx = {"phase": "propose", "round": 1, "cells": [[9, 12]], "initiator": 0, "responder": 1,
           "agents": {0: {"name": "Pemburu Liar", "eta": 4, "base_cost": 14.0, "detour_cost": 19.0, "trap_penalty": 4},
                      1: {"name": "Penjaga Hutan", "eta": 6, "base_cost": 16.0, "detour_cost": 17.0, "trap_penalty": 4}},
           "options": {0: {"yielder": 1, "mode": "detour", "extra": 1.0},
                       1: {"yielder": 0, "mode": "cross_anyway", "extra": 4.0}},
           "proposal": None, "original": None}
    try:
        out = backend.decide("propose", ctx)
    except mas.BackendError as exc:
        sys.exit("GAGAL: %s" % exc)
    print("OK, backend=%s, jawaban: %s" % (backend.name, out))


def main():
    ap = argparse.ArgumentParser(description="Game Kejar-Kejaran di Desa dengan negosiasi musuh via LLM")
    ap.add_argument("--backend", choices=("claude", "gemini", "fake", "rule"), default="claude")
    ap.add_argument("--model", default=None,
                    help="nama model; bawaan: %s (pilih model yang cepat; nama model bisa berubah)" % DEFAULT_MODELS)
    ap.add_argument("--timeout", type=float, default=3.0, help="detik; lewat ini = fallback ke A*")
    ap.add_argument("--max-failures", type=int, default=3, help="gagal beruntun sebelum LLM dimatikan")
    ap.add_argument("--rpm", type=int, default=15,
                    help="batas permintaan/menit ke API (0 = tanpa pembatas); tiap negosiasi mencadangkan 3 permintaan")
    ap.add_argument("--mode", choices=mas.MODES, default=mas.HYBRID, help="mode musuh awal")
    ap.add_argument("--check", action="store_true", help="uji satu panggilan lalu keluar")
    ap.add_argument("--demo", action="store_true",
                    help="taruh semua musuh di seberang sungai agar negosiasi cepat terpicu")
    ap.add_argument("--quiet", action="store_true", help="jangan cetak log tiap panggilan LLM")
    ap.add_argument("--trace", metavar="FILE", help="simpan prompt dan jawaban mentah tiap panggilan (JSONL)")
    ap.add_argument("--style", help="instruksi gaya tambahan untuk kolom 'reason' (untuk membuktikan keluaran dari LLM)")
    args = ap.parse_args()
    if args.style:
        global SYSTEM_PROMPT
        SYSTEM_PROMPT += " Aturan tambahan untuk kolom reason: " + args.style

    backend = build_backend(args)
    if args.check:
        check(backend)
        return

    import game  # impor pygame hanya bila game benar-benar dijalankan
    g = game.Game()
    g.mas.backend = backend
    g.mas.set_mode(args.mode)
    if args.demo:
        enable_demo(g)
        print("DEMO: musuh di seberang sungai. Diam di sisi kiri dan tekan SPACE berulang kali untuk "
              "melewati turn; tekan B untuk papan pesan, N untuk peta baru.")
    print("Backend negosiasi: %s | mode musuh: %s | batas laju: %s" % (
        backend.name, mas.MODE_LABELS[g.mas.mode],
        "%d permintaan/menit" % args.rpm if args.backend in ("claude", "gemini") and args.rpm > 0 else "tidak ada"))
    g.run()


if __name__ == "__main__":
    main()