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

LLM HANYA dipanggil bila dua musuh bertabrakan di kayu yang sama DAN mode musuh = Hybrid
(tombol M). Tekan B untuk melihat papan pesan; baris pertama menampilkan 'backend: llm' atau
'backend: rule' (bila LLM dimatikan sirkuit pemutus setelah gagal beruntun).
"""
import argparse
import json
import os
import sys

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


def build_backend(args):
    if args.backend == "rule":
        return mas.RuleBackend()
    if args.backend == "fake":
        complete = fake_complete
    elif args.backend == "gemini":
        complete = make_gemini_complete(args.model or DEFAULT_MODELS["gemini"], args.timeout)
    else:
        complete = make_claude_complete(args.model or DEFAULT_MODELS["claude"], args.timeout)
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
    ap.add_argument("--mode", choices=mas.MODES, default=mas.HYBRID, help="mode musuh awal")
    ap.add_argument("--check", action="store_true", help="uji satu panggilan lalu keluar")
    args = ap.parse_args()

    backend = build_backend(args)
    if args.check:
        check(backend)
        return

    import game  # impor pygame hanya bila game benar-benar dijalankan
    g = game.Game()
    g.mas.backend = backend
    g.mas.set_mode(args.mode)
    print("Backend negosiasi: %s | mode musuh: %s" % (backend.name, mas.MODE_LABELS[g.mas.mode]))
    g.run()


if __name__ == "__main__":
    main()