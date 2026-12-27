"""Interactive CLI for Lazarus-CL (supports Apple Silicon MLX & PyTorch Nano demo)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import LazarusCLConfig
from .mlx_backend import HAS_MLX, RECOMMENDED_M5_PRO_MODELS


def _run_mlx_cli(model_id: str, storage_dir: str, max_ram_gb: float) -> None:
    from .mlx_backend import MLXLazarusAgent

    cfg = LazarusCLConfig()
    cfg.memory_budget.max_ram_gb = max_ram_gb
    print(f"[Lazarus-CL / Apple MLX] Chargement de {model_id} (plafond {max_ram_gb:.1f} Go)...")
    agent = MLXLazarusAgent(model_id=model_id, config=cfg, storage_dir=Path(storage_dir))
    print(
        "Prêt ! Commandes : /teach <fait>, /revise <question> | <vérité>, "
        "/solve <fn> | <desc> | <assert1 ; assert2>, /sleep [steps], /clear, /status, /quit"
    )

    while True:
        try:
            line = input("\nVous > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAu revoir !")
            break
        if not line:
            continue
        if line in {"/quit", "/exit"}:
            break
        if line.startswith("/teach "):
            fact = line[len("/teach ") :].strip()
            res = agent.teach(fact)
            print("[Éveil / Auto-édition SEAL]", json.dumps(res, ensure_ascii=False))
        elif line.startswith("/revise "):
            raw = line[len("/revise ") :].strip()
            parts = [p.strip() for p in raw.split("|")]
            if len(parts) < 2:
                print("Format : /revise <question ou sujet> | <nouvelle réponse vraie>")
                continue
            res = agent.revise_belief(prompt=parts[0], new_response=parts[1])
            print("[Révision de croyance]", json.dumps(res, ensure_ascii=False))
        elif line == "/clear":
            agent.reset_chat()
            print("[Historique de conversation effacé]")
        elif line.startswith("/solve "):
            from .autonomous_coder import CodingProblem

            raw_spec = line[len("/solve ") :].strip()
            parts = [p.strip() for p in raw_spec.split("|")]
            if len(parts) < 3:
                print("Format : /solve nom_fn | description du problème | assert nom_fn(2)==4 ; assert nom_fn(3)==9")
                continue
            fn_name, desc, raw_tests = parts[0], parts[1], parts[2]
            tests = [t.strip() for t in raw_tests.split(";") if t.strip()]
            prob = CodingProblem(
                problem_id=f"cli_{fn_name}",
                title=fn_name,
                description=desc,
                function_name=fn_name,
                tests=tests,
            )
            res = agent.solve_python_problem(prob)
            print("[Boucle Autonome]", json.dumps(res, ensure_ascii=False, indent=2))
        elif line.startswith("/sleep"):
            parts = line.split()
            steps = int(parts[1]) if len(parts) > 1 else None
            print("[Sommeil NREM + SDFT + O-LoRA en cours...]")
            rep = agent.sleep(steps=steps)
            print("[Rapport Sommeil]", json.dumps(rep.__dict__, ensure_ascii=False, indent=2))
        elif line == "/status":
            mem = agent.memory_guard.check(phase="status")
            print(
                json.dumps(
                    {
                        "model": model_id,
                        "episodes": len(agent.episodic),
                        "unconsolidated": len(agent.episodic.unconsolidated()),
                        "memory": mem,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            reply, surprise = agent.wake_chat(line)
            print(f"\nLazarus (surprise={surprise}) > {reply}")


def _run_nano_demo() -> None:
    """Quick self-contained Wake -> Teach -> Sleep demo on CPU (PyTorch)."""
    import torch
    from .engine import LazarusContinualLearner
    from .nano_lm import LazarusNanoLM, NanoLMConfig, SimpleWordTokenizer

    facts = [
        "lazarus runs on m5 pro with 24gb ram",
        "titans updates fast weights using surprise",
        "olora keeps task subspaces orthogonal",
        "sdft uses reverse kl with ema teacher",
    ]
    tok = SimpleWordTokenizer().fit(
        facts + ["Q: what is lazarus A: slm", "Q: what is titans A: fast weights"]
    )
    model = LazarusNanoLM(NanoLMConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_layers=2))
    learner = LazarusContinualLearner(model=model, tokenizer=tok, canary_texts=["Q: what is lazarus A: slm"])

    print("[Lazarus-CL / Nano PyTorch Demo] Phase d'Éveil (observation de 4 faits nouveaux)...")
    for f in facts:
        res = learner.observe(f, task_id="demo", force_store=True, auto_sleep=False)
        print(f"  + '{f}' -> surprise={res.surprise}, self_edits={res.n_episodes_added}")

    print("\n[Lazarus-CL] Phase de Sommeil (O-LoRA + SDFT + Replay + Canary)...")
    report = learner.sleep()
    print(json.dumps(report.__dict__, indent=2))
    print("\n[Status]", json.dumps(learner.status(), indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lazarus-CL Continual Learning CLI")
    parser.add_argument(
        "--backend",
        choices=["auto", "mlx", "nano"],
        default="auto",
        help="Backend d'exécution ('mlx' pour MacBook Pro M5 Pro, 'nano' pour démo PyTorch CPU).",
    )
    parser.add_argument(
        "--model",
        default=RECOMMENDED_M5_PRO_MODELS["qwen2.5-7b-4bit"]["repo"],
        help="Identifiant HuggingFace MLX (ex: mlx-community/Qwen3-8B-4bit).",
    )
    parser.add_argument("--storage-dir", default="models/lazarus_cl_state")
    parser.add_argument("--max-ram-gb", type=float, default=16.0)
    args = parser.parse_args(argv)

    backend = ("mlx" if HAS_MLX else "nano") if args.backend == "auto" else args.backend
    if backend == "mlx":
        _run_mlx_cli(args.model, args.storage_dir, args.max_ram_gb)
    else:
        _run_nano_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
