"""Unit and integration test suite for Lazarus-CL."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from lazarus_cl.config import (
    FastMemoryConfig,
    LazarusCLConfig,
    MemoryBudgetConfig,
    MemoryGuard,
    OLoRAConfig,
    SleepConfig,
)
from lazarus_cl.engine import LazarusContinualLearner
from lazarus_cl.episodic_memory import EpisodicMemoryBuffer
from lazarus_cl.fast_memory import TitansFastMemory
from lazarus_cl.mlx_backend import HAS_MLX, RECOMMENDED_M5_PRO_MODELS, require_mlx
from lazarus_cl.nano_lm import LazarusNanoLM, NanoLMConfig, SimpleWordTokenizer
from lazarus_cl.olora import OrthogonalLoRALinear
from lazarus_cl.self_editor import SelfEditor


def test_memory_guard_enforces_strict_ceiling() -> None:
    ok_guard = MemoryGuard(MemoryBudgetConfig(max_ram_gb=64.0, enforce_strict=True))
    res = ok_guard.check("test_ok")
    assert res["within_budget"] is True
    assert res["status"] == "ok"

    strict_tiny = MemoryGuard(MemoryBudgetConfig(max_ram_gb=0.0001, enforce_strict=True))
    with pytest.raises(MemoryError):
        strict_tiny.check("test_exceed")


def test_titans_fast_memory_reduces_surprise_online() -> None:
    torch.manual_seed(0)
    fm = TitansFastMemory(
        d_model=32,
        config=FastMemoryConfig(enabled=True, hidden_dim=32, memory_lr=0.12, forget_decay=0.01),
    )
    x = torch.randn(1, 6, 32)
    s0 = fm.online_update(x)
    for _ in range(15):
        s_last = fm.online_update(x)
    assert s_last < s0, f"Expected surprise to drop after repeated exposure: {s0} -> {s_last}"
    assert fm.update_count == 16

    fm.reset_fast_memory(retention_factor=0.5)
    assert fm.m_w1.abs().max().item() > 0.0
    fm.reset_fast_memory(retention_factor=0.0)
    assert fm.update_count == 0


def test_olora_orthogonality_commit_and_rollback() -> None:
    torch.manual_seed(1)
    layer = OrthogonalLoRALinear(
        in_features=24,
        out_features=24,
        config=OLoRAConfig(rank=4, alpha=8.0, max_subspaces=2),
    )
    assert layer.orthogonality_loss().item() == 0.0

    # Simulate task 1 training and commit
    with torch.no_grad():
        layer.lora_b.fill_(0.1)
    snap_before = layer.snapshot()
    layer.commit_subspace()
    assert len(layer._past_subspaces) == 1

    # Overlap with committed subspace produces strictly positive orthogonality loss
    with torch.no_grad():
        layer.lora_a.copy_(layer._past_subspaces[0])
    assert layer.orthogonality_loss().item() > 0.5

    # Commit multiple times to exercise SVD compression when exceeding max_subspaces
    for _ in range(3):
        with torch.no_grad():
            layer.lora_b.fill_(0.05)
        layer.commit_subspace()
    assert len(layer._past_subspaces) <= 2

    # Rollback restores exact prior state
    layer.restore(snap_before)
    assert len(layer._past_subspaces) == 0


def test_episodic_memory_retrieval_replay_and_persistence(tmp_path: Path) -> None:
    buf = EpisodicMemoryBuffer(capacity=5, embed_dim=64)
    buf.add("m5 pro bandwidth", "307 gbs", raw_fact="m5 pro has 307 gbs bandwidth", task_id="t1", surprise=3.0)
    buf.add("capital of france", "paris", raw_fact="paris is capital of france", task_id="t2", surprise=2.5)
    buf.add("bitnet weights", "ternary", raw_fact="bitnet uses ternary weights", task_id="t3", surprise=4.0)

    hits = buf.retrieve("m5 pro bandwidth", top_k=1)
    assert len(hits) == 1
    assert hits[0][0].response == "307 gbs"

    replay = buf.sample_balanced_replay(n_samples=4, exclude_task_id="t3")
    assert all(ep.task_id != "t3" for ep in replay)

    save_path = tmp_path / "episodic.json"
    buf.save(save_path)
    loaded = EpisodicMemoryBuffer.load(save_path)
    assert len(loaded) == len(buf)
    assert loaded.episodes[0].response == "307 gbs"


def test_self_editor_extracts_and_rejects_hallucinations() -> None:
    editor = SelfEditor(min_grounding_overlap=0.25)
    edit = editor.generate_self_edit("Titans is a surprise gated neural memory.")
    assert edit.grounded is True
    assert len(edit.qa_pairs) >= 1

    bad_editor = SelfEditor(
        generator_fn=lambda _: "Q: unrelated unicorn\nA: rainbow spaghetti",
        min_grounding_overlap=0.25,
    )
    bad_edit = bad_editor.generate_self_edit("Apple M5 Pro has 307 GB/s unified memory bandwidth.")
    assert bad_edit.grounded is False


def test_end_to_end_wake_sleep_and_canary_rollback() -> None:
    torch.manual_seed(7)
    texts = [
        "Q: apple framework A: mlx",
        "Q: m5 bandwidth A: 307 gbs",
        "europa moon is icy ocean",
        "Q: what is europa moon A: icy ocean",
    ]
    tok = SimpleWordTokenizer().fit(texts)
    model = LazarusNanoLM(
        NanoLMConfig(vocab_size=tok.vocab_size, d_model=48, n_heads=4, n_layers=2, max_seq_len=48)
    )
    cfg = LazarusCLConfig(
        sleep=SleepConfig(steps=15, batch_size=4, lr=5e-3, canary_max_degradation=5.0),
        auto_sleep_episode_threshold=10,
    )
    learner = LazarusContinualLearner(
        model=model,
        tokenizer=tok,
        config=cfg,
        canary_texts=["Q: apple framework A: mlx"],
    )
    wake = learner.observe("europa moon is icy ocean", task_id="space", force_store=True, auto_sleep=False)
    assert wake.stored_in_episodic is True
    assert wake.n_episodes_added >= 1

    rep = learner.sleep()
    assert rep.accepted is True
    assert rep.steps_run == 15
    assert rep.final_train_loss <= rep.initial_train_loss + 0.5


def test_mlx_backend_catalog_and_guard() -> None:
    assert "qwen3-8b-4bit" in RECOMMENDED_M5_PRO_MODELS
    assert "qwen2.5-7b-4bit" in RECOMMENDED_M5_PRO_MODELS
    for info in RECOMMENDED_M5_PRO_MODELS.values():
        assert info["sleep_ram_gb"] < 16.0
    if not HAS_MLX:
        with pytest.raises(RuntimeError):
            require_mlx()


def test_skill_library_sandbox_blocks_unsafe_code(tmp_path: Path) -> None:
    from lazarus_cl.skill_library import CrystallizedSkill, SkillLibrary, safe_eval_expr

    assert safe_eval_expr("2 * a + b", {"a": 3, "b": 4}) == 10
    # Security: arbitrary code execution / imports / huge exponents MUST be rejected
    with pytest.raises(ValueError):
        safe_eval_expr("__import__('os').system('echo pwned')", {"a": 1})
    with pytest.raises(ValueError):
        safe_eval_expr("a ** 999", {"a": 2})

    lib = SkillLibrary()
    skill = CrystallizedSkill(
        skill_id="s_alpha",
        domain="op_alpha",
        pattern_prefix="alpha",
        expression="2 * a + b",
        arg_names=["a", "b"],
        verified_examples=[([1, 2], 4), ([3, 1], 7)],
    )
    assert lib.register(skill) is True
    hit = lib.match_and_execute("op_alpha", "alpha 5 6")
    assert hit is not None and hit[1] == "16"

    p = tmp_path / "skills.json"
    lib.save(p)
    reloaded = SkillLibrary.load(p)
    assert len(reloaded) == 1
    assert reloaded.match_and_execute("op_alpha", "alpha 5 6")[1] == "16"


def test_autonomous_mind_four_stage_loop() -> None:
    from lazarus_cl.autonomous_mind import LazarusMind, Problem
    from lazarus_cl.metacognition import MetacognitiveMonitor

    torch.manual_seed(11)
    vocab = ["Q: a A: b", "alpha"] + [str(n) for n in range(0, 60)]
    tok = SimpleWordTokenizer().fit(vocab)
    model = LazarusNanoLM(
        NanoLMConfig(vocab_size=tok.vocab_size, d_model=48, n_heads=4, n_layers=2, max_seq_len=32)
    )
    cfg = LazarusCLConfig(
        sleep=SleepConfig(steps=15, batch_size=4, lr=5e-3, canary_max_degradation=5.0),
        auto_sleep_episode_threshold=100,
    )
    learner = LazarusContinualLearner(model=model, tokenizer=tok, config=cfg)
    mind = LazarusMind(
        learner=learner,
        monitor=MetacognitiveMonitor(entropy_threshold=0.8, consistency_threshold=0.8, n_rollouts=2),
        enable_system0=True,
    )

    # 1st encounter -> identifies gap -> learns rule 2*a + b -> solves & crystallizes S0
    p1 = Problem(
        problem_id="p1",
        domain="op_alpha",
        query="alpha 4 3",
        pattern_prefix="alpha",
        examples=[([1, 2], 4), ([3, 1], 7)],
        verifier=lambda ans: ans == "11",
    )
    tr1 = mind.solve_autonomously(p1, curriculum_size=8, consolidate_s1=True)
    assert tr1.stage3_learning_triggered is True
    assert tr1.stage3_discovered_rule == "2 * a + b"
    assert tr1.stage4_verified is True
    assert tr1.crystallized_s0 is True

    # 2nd encounter (unseen inputs, zero clues) -> instant System 0 resolution!
    p2 = Problem(
        problem_id="p2",
        domain="op_alpha",
        query="alpha 9 5",
        pattern_prefix="alpha",
        examples=[],
        verifier=lambda ans: ans == "23",
    )
    tr2 = mind.solve_autonomously(p2)
    assert tr2.system_used == "system0_skill"
    assert tr2.stage3_learning_triggered is False
    assert tr2.stage4_solution == "23"
    assert tr2.stage4_verified is True


def test_python_sandbox_security_timeout_and_assertions() -> None:
    from lazarus_cl.python_sandbox import PythonSandbox

    sb = PythonSandbox(timeout_sec=1.0)

    # 1. Valid passing function
    ok = sb.run_tests("def sq(x):\n    return x * x", ["assert sq(3) == 9", "assert sq(-2) == 4"])
    assert ok.passed is True
    assert ok.passed_tests == 2

    # 2. Failing assertion reports exact failure
    bad = sb.run_tests("def sq(x):\n    return x + x", ["assert sq(3) == 9"])
    assert bad.passed is False
    assert bad.error_type == "AssertionError"

    # 3. Security blocks forbidden imports, builtins, and dunders
    sec1 = sb.run_tests("import os\ndef f(): return os.getcwd()", ["assert f()"])
    assert sec1.passed is False and sec1.security_blocked is True
    sec2 = sb.run_tests("def f(): return open('/etc/passwd').read()", ["assert f()"])
    assert sec2.passed is False and sec2.security_blocked is True
    sec3 = sb.run_tests("def f(): return ().__class__.__mro__", ["assert f()"])
    assert sec3.passed is False and sec3.security_blocked is True

    # 4. Timeout protects against infinite loops
    to = sb.run_tests("def f():\n    while True:\n        pass", ["f()"])
    assert to.passed is False and to.error_type == "TimeoutError"


def test_autonomous_code_learner_self_corrects_and_crystallizes(tmp_path: Path) -> None:
    from lazarus_cl.autonomous_coder import AutonomousCodeLearner, CodingProblem, PythonSkillLibrary

    buf = EpisodicMemoryBuffer(capacity=50)
    skills = PythonSkillLibrary()

    # Simulated SLM: attempt 1 has a bug; attempt 2 reads the error trace and fixes it!
    calls = {"n": 0}

    def scripted_slm(prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "```python\ndef rle(s):\n    return s\n```"
        assert "AssertionError" in prompt
        return (
            "```python\n"
            "def rle(s):\n"
            "    if not s: return ''\n"
            "    out, ch, cnt = [], s[0], 1\n"
            "    for c in s[1:]:\n"
            "        if c == ch: cnt += 1\n"
            "        else: out.append(f'{ch}{cnt}'); ch, cnt = c, 1\n"
            "    out.append(f'{ch}{cnt}')\n"
            "    return ''.join(out)\n"
            "```"
        )

    learner = AutonomousCodeLearner(
        generator_fn=scripted_slm,
        episodic_buffer=buf,
        skill_library=skills,
        max_attempts=3,
    )
    prob = CodingProblem(
        problem_id="rle_test",
        title="RLE",
        description="Run-length encode string",
        function_name="rle",
        tests=["assert rle('aaabbc') == 'a3b2c1'", "assert rle('') == ''"],
    )

    tr1 = learner.solve_and_learn(prob)
    assert tr1.solved is True
    assert tr1.attempts == 2
    assert tr1.system_used == "system2_self_corrected"
    assert tr1.crystallized_s0 is True
    assert tr1.stored_for_sleep_s1 is True
    assert len(buf.unconsolidated()) == 1

    # 2nd call uses crystallized System 0 skill with ZERO LLM calls!
    tr2 = learner.solve_and_learn(prob)
    assert tr2.solved is True
    assert tr2.system_used == "system0_python_skill"
    assert tr2.attempts == 0
    assert calls["n"] == 2

    # Verify JSON persistence
    p = tmp_path / "python_skills.json"
    skills.save(p)
    reloaded = PythonSkillLibrary.load(p)
    assert len(reloaded) == 1


def test_colab_notebook_schema_valid() -> None:
    import json

    nb_path = Path("notebooks/colab_lazarus_autonomous_7b.ipynb")
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 6
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5


def test_fuzzy_judge_and_active_inference() -> None:
    from lazarus_cl.fuzzy_judge import MultiCriteriaJudge

    judge = MultiCriteriaJudge()

    # 1. Grounded high-consensus open-ended answer -> accept_and_consolidate
    v_ok = judge.evaluate(
        query="Why use MLX on M5 Pro?",
        candidates=[
            "MLX uses 307 GB/s unified memory bandwidth and GPU Neural Accelerators on M5 Pro.",
            "On M5 Pro, MLX exploits 307 GB/s unified memory bandwidth and GPU Neural Accelerators.",
        ],
        evidence=["MLX exploits 307 GB/s unified memory bandwidth and GPU Neural Accelerators on M5 Pro."],
    )
    assert v_ok.action == "accept_and_consolidate"

    # 2. Missing evidence + divergent candidates -> seek_evidence with clarifying question
    v_seek = judge.evaluate(
        query="What is the best battery policy for edge inference?",
        candidates=[
            "Always run 8B models at full clock speed continuously.",
            "Sleep every 10 minutes using 1B quantized weights.",
        ],
        evidence=[],
    )
    assert v_seek.action == "seek_evidence"
    assert v_seek.clarifying_question is not None and len(v_seek.clarifying_question) > 10

    # 3. Fabricated numbers contradicting evidence -> reject
    v_rej = judge.evaluate(
        query="What is the Lazarus RAM ceiling?",
        candidates=["Lazarus uses 256 GB RAM across 64 GPUs."],
        evidence=["Lazarus enforces a strict 16 GB RAM ceiling on MacBook Pro M5 Pro."],
    )
    assert v_rej.action == "reject"


def test_belief_revision_unlearns_wrong_belief_without_forgetting() -> None:
    from lazarus_cl.belief_revision import BeliefRevisionEngine
    from lazarus_cl.consolidation import _collate_texts, _lm_ce_loss

    torch.manual_seed(7)
    anchors = [("apple framework", "mlx"), ("capital japan", "tokyo")]
    wrong = ("pluto status", "major planet")
    truth = ("pluto status", "dwarf planet")

    corpus = [f"Q: {q} A: {a}" for q, a in anchors + [wrong, truth]]
    tok = SimpleWordTokenizer().fit(corpus)
    model = LazarusNanoLM(
        NanoLMConfig(
            vocab_size=tok.vocab_size,
            d_model=64,
            n_heads=4,
            n_layers=2,
            max_seq_len=32,
            olora=OLoRAConfig(rank=8, alpha=16.0, lambda_orth=0.5),
            fast_memory=FastMemoryConfig(enabled=True, hidden_dim=64),
        )
    )
    model.set_mode_base_pretrain()
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    init_texts = [f"Q: {q} A: {a}" for q, a in anchors + [wrong]]
    for _ in range(180):
        b = _collate_texts(init_texts, tok, 32, torch.device("cpu"))
        opt.zero_grad()
        _lm_ce_loss(model(b[:, :-1]), b[:, 1:], tok.pad_id).backward()
        opt.step()

    learner = LazarusContinualLearner(
        model=model,
        tokenizer=tok,
        canary_texts=[f"Q: {q} A: {a}" for q, a in anchors],
    )
    for q, a in anchors + [wrong]:
        ep = learner.episodic.add(prompt=q, response=a, raw_fact=f"{q} is {a}")
        ep.consolidated = True

    engine = BeliefRevisionEngine()
    res = engine.revise_belief(learner, prompt=truth[0], new_response=truth[1], steps=80, lr=5e-3)

    assert res.accepted is True
    assert res.contradictions_superseded == 1
    assert res.old_belief_loss_after > res.old_belief_loss_before
    assert res.new_belief_loss_after < res.new_belief_loss_before
    # Old wrong episode must be purged from episodic memory
    assert all(ep.response != "major planet" for ep in learner.episodic.episodes)


def test_jepa_world_model_anti_collapse_and_latent_planning() -> None:
    import random

    from lazarus_cl.world_model_jepa import GridWorldEnv, JEPAConfig, LatentWorldModelJEPA

    torch.manual_seed(11)
    rng = random.Random(11)
    env = GridWorldEnv(size=4, obstacles=[(0, 1), (1, 1)])
    wm = LatentWorldModelJEPA(JEPAConfig(state_dim=env.state_dim, latent_dim=24, hidden_dim=64, lr=4e-3))

    for _ in range(240):
        s_seq, a_seq = env.sample_trajectories(48, horizon=4, rng=rng)
        wm.train_rollout_step(s_seq, a_seq)

    states = torch.stack([env.encode_state(c) for c in env.free_cells()])
    health = wm.representation_health(states)
    assert health["collapsed"] is False
    assert health["mean_dim_std"] > 0.35

    # Verify latent MPC can plan around obstacle from (0,0) to (0,2)
    pos = (0, 0)
    goal = (0, 2)
    for _ in range(10):
        if pos == goal:
            break
        plan, _ = wm.plan_beam_mpc(env.encode_state(pos), env.encode_state(goal), horizon=6, beam_width=16)
        pos = env.step(pos, plan[0])
    assert pos == goal


def test_autonomous_coder_detects_cognitive_fixation() -> None:
    from lazarus_cl.autonomous_coder import AutonomousCodeLearner, CodingProblem
    from lazarus_cl.episodic_memory import EpisodicMemoryBuffer

    seen_prompts: list[str] = []

    def stubborn_then_fixed(prompt: str) -> str:
        seen_prompts.append(prompt)
        # First 2 attempts trigger identical ValueError -> 3rd prompt MUST flag fixation!
        if len(seen_prompts) <= 2:
            return "```python\ndef dbl(x):\n    raise ValueError('bad')\n```"
        return "```python\ndef dbl(x):\n    return x * 2\n```"

    coder = AutonomousCodeLearner(
        generator_fn=stubborn_then_fixed,
        episodic_buffer=EpisodicMemoryBuffer(),
        max_attempts=4,
    )
    prob = CodingProblem(
        problem_id="dbl_fix",
        title="Double",
        description="Return 2*x",
        function_name="dbl",
        tests=["assert dbl(2) == 4", "assert dbl(-3) == -6"],
    )
    tr = coder.solve_and_learn(prob)
    assert tr.solved is True
    assert tr.attempts == 3
    assert "FIXATION DÉTECTÉE" in seen_prompts[2]
    assert "assert dbl(-3) == -6" in seen_prompts[1]


def test_small_continual_reasoning_engine_bilevel_ttt_and_rollback() -> None:
    import random

    from lazarus_cl.continual_reasoning_engine import (
        ReasoningEngineConfig,
        ShiftingRulesArena,
        SmallContinualReasoningEngine,
    )

    torch.manual_seed(13)
    arena = ShiftingRulesArena(n_symbols=8, n_actions=4, seed=13)
    train_rules = arena.generate_train_rules(n_rules=16)
    ood_rules = arena.generate_ood_rules(train_rules, n_rules=2)

    cfg = ReasoningEngineConfig(d_model=32, ffn_mult=2, recurrent_steps=2)
    engine = SmallContinualReasoningEngine(cfg)
    slow_params = [p for n, p in engine.named_parameters() if "fast_" not in n]
    opt = torch.optim.AdamW(slow_params, lr=5e-3)

    # 1. Bi-level meta-training step improves post-TTT accuracy over pre-TTT
    rng = random.Random(13)
    metrics = {}
    for _ in range(15):
        batch = [arena.make_dataset(r, n_support=16, n_query=16, rng=rng) for r in rng.sample(train_rules, 3)]
        metrics = engine.bilevel_meta_train_step(batch, opt, inner_steps=4, inner_lr=0.25, second_order=True)
    assert metrics["post_ttt_acc"] > metrics["pre_ttt_acc"]

    # 2. Online learning on an unseen OOD rule + versioned RW-TTT atomic rollback
    sx, sy, qx, qy = arena.make_dataset(ood_rules[0], n_support=20, n_query=20, rng=rng)
    engine.reset_online_state()
    for r in range(10):
        engine.online_interact_and_learn(sx[r * 2 : (r + 1) * 2], sy[r * 2 : (r + 1) * 2], n_grad_steps=4)

    snap = engine.snapshot_fast_state()
    with torch.no_grad():
        logits_before = engine(qx).clone()

    # Poison weights with inverted labels, then roll back
    poison_y = (sy[:8] + 2) % 4
    engine.online_interact_and_learn(sx[:8], poison_y, n_grad_steps=6)
    engine.restore_fast_state(snap)
    with torch.no_grad():
        logits_after = engine(qx)
    assert torch.allclose(logits_before, logits_after, atol=1e-6)


def test_continual_reasoning_engine_shift_detection_and_plasticity_hygiene() -> None:
    import random

    from lazarus_cl.continual_reasoning_engine import (
        ReasoningEngineConfig,
        ShiftingRulesArena,
        SmallContinualReasoningEngine,
    )

    torch.manual_seed(29)
    rng = random.Random(29)
    arena = ShiftingRulesArena(n_symbols=8, n_actions=4, seed=29)
    rules = arena.generate_train_rules(n_rules=4)

    engine = SmallContinualReasoningEngine(ReasoningEngineConfig(d_model=32, ffn_mult=2, recurrent_steps=2))
    engine.reset_online_state()

    # Phase 1: learn rule 0 cleanly so surprise drops low
    sx1, sy1, _, _ = arena.make_dataset(rules[0], n_support=24, n_query=16, rng=rng)
    for r in range(12):
        engine.online_interact_and_learn(sx1[r * 2 : (r + 1) * 2], sy1[r * 2 : (r + 1) * 2], n_grad_steps=5)

    # Phase 2: abrupt rule shift (inverted labels on same input distribution -> high surprise spike!)
    sy_shift = (sy1[:6] + 2) % 4
    detected = False
    for r in range(3):
        info = engine.online_interact_and_learn(
            sx1[r * 2 : (r + 1) * 2],
            sy_shift[r * 2 : (r + 1) * 2],
            n_grad_steps=4,
            use_surprise_gate=True,
        )
        if bool(info["shift_detected"]):
            detected = True
    assert detected is True
    assert engine.shift_events >= 1

    # Plasticity diagnostics + Continual Backpropagation hygiene
    probe = torch.tensor(arena.sample_states(32, rng=rng), dtype=torch.long)
    diag = engine.plasticity_diagnostics(probe)
    assert "dormant_unit_ratio" in diag and "effective_rank" in diag and diag["slow_weight_norm"] > 0.0
    recycled = engine.apply_plasticity_hygiene(cbp_replace_rate=0.1)
    assert recycled >= 1


def test_lazarus_v3_mechanistic_probe_and_active_epistemic_selection() -> None:
    import random

    from lazarus_cl.lazarus_v3_engine import (
        MECHANISTIC_FEATURE_DIM,
        DeepTwoHopRuleArena,
        LazarusV3Config,
        LazarusV3Engine,
    )

    torch.manual_seed(31)
    rng = random.Random(31)
    arena = DeepTwoHopRuleArena(n_symbols=8, n_actions=4, seed=31)
    train_rules = arena.generate_train_rules(n_rules=12)

    cfg = LazarusV3Config(d_model=32, ffn_mult=2, max_recurrent_steps=3, recurrent_steps=3)
    engine = LazarusV3Engine(cfg)
    assert engine.mech_probe.net[0].in_features == MECHANISTIC_FEATURE_DIM

    slow_params = [p for n, p in engine.named_parameters() if "fast_" not in n]
    opt = torch.optim.AdamW(slow_params, lr=5e-3)
    metrics = {}
    for _ in range(12):
        batch = [arena.make_dataset(r, n_support=16, n_query=16, rng=rng) for r in rng.sample(train_rules, 3)]
        metrics = engine.bilevel_meta_train_step(batch, opt, inner_steps=3, inner_lr=0.28, second_order=True)
    assert metrics["post_ttt_acc"] > metrics["pre_ttt_acc"]

    pool_x = torch.tensor(arena.sample_states(16, rng=rng), dtype=torch.long)
    engine.eval()
    logits, val_prob, extras = engine.forward_v3(pool_x, use_adaptive_halting=False)
    assert logits.shape == (16, 4)
    assert val_prob.shape == (16,)
    assert bool(((val_prob > 0.0) & (val_prob < 1.0)).all().item())
    assert extras["mech_features"].shape == (16, MECHANISTIC_FEATURE_DIM)

    for strat in ("random", "softmax_entropy", "epistemic_mechanistic"):
        chosen = engine.select_most_informative_boards(pool_x, n_select=3, strategy=strat)
        assert len(chosen) == 3
        assert len(set(chosen)) == 3
        assert all(0 <= idx < 16 for idx in chosen)


def test_lazarus_v3_fast_weight_skill_bank_recall_and_zero_anchor() -> None:
    import random

    from lazarus_cl.lazarus_v3_engine import DeepTwoHopRuleArena, LazarusV3Config, LazarusV3Engine

    torch.manual_seed(41)
    rng = random.Random(41)
    arena = DeepTwoHopRuleArena(n_symbols=8, n_actions=4, seed=41)
    rules = arena.generate_train_rules(n_rules=4)

    engine = LazarusV3Engine(LazarusV3Config(d_model=32, ffn_mult=2, max_recurrent_steps=2, recurrent_steps=2))
    engine.reset_online_state(clear_skill_bank=True)

    # Master Rule 0 online so loss drops well below crystallization threshold
    sx, sy, _, _ = arena.make_dataset(rules[0], n_support=20, n_query=16, rng=rng)
    for r in range(10):
        engine.online_interact_and_learn(
            sx[r * 2 : (r + 1) * 2],
            sy[r * 2 : (r + 1) * 2],
            n_grad_steps=6,
            use_surprise_gate=False,
            use_skill_bank=False,
        )

    sk1 = engine.crystallize_current_regime()
    assert sk1 is not None
    assert len(engine.skill_bank) == 1
    assert sk1.memory_bytes == engine.count_parameters()["fast_skill_bytes"]

    # Cosine deduplication: crystallizing identical weights merges instead of duplicating
    sk2 = engine.crystallize_current_regime()
    assert sk2 is not None and len(engine.skill_bank) == 1

    # 1-shot recall on Rule 0 probe boards
    ret_match = engine.skill_bank.retrieve_and_blend(engine, sx[:6], sy[:6])
    assert ret_match["adopted"] is True
    assert float(ret_match["blend_loss"]) < float(ret_match["zero_loss"])
    assert ret_match["mode"] in {"one_shot_recall", "boltzmann_blend"}

    # Anti-negative-transfer: inverted labels (alien to Rule 0) must fall back to Zero-Delta Anchor!
    alien_y = (sy[:8] + 2) % 4
    ret_alien = engine.skill_bank.retrieve_and_blend(engine, sx[:8], alien_y)
    assert ret_alien["adopted"] is False
    assert ret_alien["mode"] == "clean_slate_zero_anchor"
    blended_zero = ret_alien["blended_fast"]
    assert all(float(t.abs().max().item()) == 0.0 for t in blended_zero.values())


def test_lazarus_v3_spectral_core_adaptive_halting_and_two_hop_arena() -> None:
    import random

    from lazarus_cl.lazarus_v3_engine import DeepTwoHopRuleArena, LazarusV3Config, LazarusV3Engine

    torch.manual_seed(53)
    rng = random.Random(53)
    arena = DeepTwoHopRuleArena(n_symbols=8, n_actions=4, seed=53)
    deep_train = arena.generate_deep_train_rules(n_rules=10)
    deep_ood = arena.generate_deep_ood_rules(deep_train, n_rules=4)
    assert len(deep_train) == 10 and len(deep_ood) == 4
    assert all(r.is_ood_family for r in deep_ood)

    hyb = arena.mutate_rule_hybrid(deep_ood[0])
    assert hyb.params != deep_ood[0].params
    alien = arena.make_alien_orthogonal_rule(deep_ood[:2], idx=0)
    assert alien.is_ood_family is True

    cfg = LazarusV3Config(
        d_model=32,
        ffn_mult=2,
        max_recurrent_steps=4,
        recurrent_steps=4,
        fast_norm_cap=1.5,
        halt_min_steps=2,
        halt_margin_threshold=0.0,
        halt_entropy_threshold=1.0,
        halt_tv_threshold=1.0,
    )
    engine = LazarusV3Engine(cfg)
    engine.eval()

    # Check spectral norm cap enforced during online TTT
    sx, sy, qx, _ = arena.make_dataset(deep_ood[0], n_support=12, n_query=16, rng=rng)
    engine.online_interact_and_learn(sx, sy, n_grad_steps=8, lr_override=2.0, use_surprise_gate=False)
    core_norm = float(engine.core.fc_down.fast_delta.norm().item())
    assert core_norm <= cfg.fast_norm_cap + 1e-4

    # Check Value-Guided Adaptive Halting exits early when threshold is met
    with torch.no_grad():
        lg_halt, _, ex_halt = engine.forward_v3(qx, use_adaptive_halting=True)
    assert lg_halt.shape == (16, 4)
    assert float(ex_halt["avg_steps"]) < 4.0
    assert len(engine.core.step_gammas()) == 4


def test_lazarus_v4_relational_slot_attention_bilevel_and_halting() -> None:
    import random

    from lazarus_cl.lazarus_v3_engine import DeepTwoHopRuleArena
    from lazarus_cl.lazarus_v4_relational import LazarusV4Config, RelationalSlotReasoningEngine

    torch.manual_seed(61)
    rng = random.Random(61)
    arena = DeepTwoHopRuleArena(n_symbols=8, n_actions=4, seed=61)
    train_rules = arena.generate_deep_train_rules(n_rules=10)
    ood_rules = arena.generate_deep_ood_rules(train_rules, n_rules=2)

    cfg = LazarusV4Config(
        d_model=24,
        n_heads=4,
        ffn_mult=2,
        max_recurrent_steps=3,
        recurrent_steps=3,
        fast_norm_cap=1.5,
        halt_min_steps=2,
        halt_margin_threshold=0.0,
        halt_entropy_threshold=1.0,
        halt_tv_threshold=1.0,
    )
    engine = RelationalSlotReasoningEngine(cfg)
    gammas_before = list(engine.core.step_gammas())

    slow_params = [p for n, p in engine.named_parameters() if "fast_delta" not in n and "fast_bias" not in n]
    opt = torch.optim.AdamW(slow_params, lr=5e-3)
    metrics = {}
    for _ in range(10):
        batch = [arena.make_dataset(r, n_support=16, n_query=16, rng=rng) for r in rng.sample(train_rules, 3)]
        metrics = engine.bilevel_meta_train_step(batch, opt, inner_steps=3, inner_lr=0.30, second_order=True)
    assert metrics["post_ttt_acc"] > metrics["pre_ttt_acc"]
    assert engine.core.step_gammas() != gammas_before

    sx, sy, qx, _ = arena.make_dataset(ood_rules[0], n_support=12, n_query=16, rng=rng)
    assert engine.encode_slot_tokens(qx).shape == (16, 5, 24)

    engine.online_interact_and_learn(sx, sy, n_grad_steps=6, lr_override=2.0, use_surprise_gate=False)
    for layer in (engine.core.q_proj, engine.core.v_proj, engine.core.fc_down):
        assert float(layer.fast_delta.norm().item()) <= cfg.fast_norm_cap + 1e-4

    engine.eval()
    with torch.no_grad():
        lg, val, ex = engine.forward_v3(qx, use_adaptive_halting=True, compute_probe=True)
    assert lg.shape == (16, 4) and val.shape == (16,)
    assert float(ex["avg_steps"]) < 3.0


def test_lora_skill_bank_boltzmann_zero_anchor_post_recall_and_persistence(tmp_path: Path) -> None:
    import numpy as np

    from lazarus_cl.lora_skill_bank import LoRASkillBank

    bank = LoRASkillBank(min_zero_anchor_gain=0.35, boltzmann_beta=4.0, min_obs_to_crystallize=4)

    w_a = {"l0_a": np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32), "l0_b": np.array([[1.0, 0.0]], dtype=np.float32)}
    w_b = {"l0_a": np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32), "l0_b": np.array([[0.0, 1.0]], dtype=np.float32)}

    sk_a = bank.crystallize(w_a, trailing_loss=0.25, n_obs=12, name="python_algo")
    sk_b = bank.crystallize(w_b, trailing_loss=0.30, n_obs=12, name="sql_query")
    assert sk_a is not None and sk_b is not None and len(bank) == 2

    # Cosine deduplication merges identical adapter without growing bank
    sk_dup = bank.crystallize(w_a, trailing_loss=0.20, n_obs=16, name="python_algo_v2")
    assert sk_dup is not None and len(bank) == 2

    # 1a. Mastered 1-shot recall (< 0.25) triggers Pure-Recall Lock (0 steps, 0.0 LR)
    def eval_match_a(cand: dict[str, np.ndarray]) -> float:
        return float(np.linalg.norm(cand["l0_a"] - w_a["l0_a"]) * 1.5 + 0.15)

    ret_a = bank.retrieve_and_blend(eval_match_a, shift_detected=True)
    assert ret_a.adopted is True
    assert ret_a.mode == "one_shot_recall"
    assert ret_a.recommended_steps == 0 and ret_a.recommended_lr_scale == 0.0

    # 1b. Moderate 1-shot recall (0.25 <= loss < 0.70) triggers 1 ultra-gentle step at 0.15x LR
    def eval_match_a_moderate(cand: dict[str, np.ndarray]) -> float:
        return float(np.linalg.norm(cand["l0_a"] - w_a["l0_a"]) * 1.5 + 0.45)

    ret_a_mod = bank.retrieve_and_blend(eval_match_a_moderate, shift_detected=True)
    assert ret_a_mod.adopted is True
    assert ret_a_mod.mode == "one_shot_recall"
    assert ret_a_mod.recommended_steps == 1 and ret_a_mod.recommended_lr_scale == 0.15

    # 2. Hybrid target between A and B -> Boltzmann compositional blend beats both single skills!
    target_hyb = 0.5 * w_a["l0_a"] + 0.5 * w_b["l0_a"]

    def eval_hybrid(cand: dict[str, np.ndarray]) -> float:
        return float(np.sum((cand["l0_a"] - target_hyb) ** 2) * 3.0 + 0.40)

    ret_h = bank.retrieve_and_blend(eval_hybrid, shift_detected=True)
    assert ret_h.adopted is True
    assert ret_h.mode == "boltzmann_blend"
    assert ret_h.selected_loss < ret_h.best_skill_loss
    assert ret_h.recommended_lr_scale == 0.50

    # 3. Alien task where Zero-Delta Anchor is within min_zero_anchor_gain -> clean slate!
    def eval_alien(cand: dict[str, np.ndarray]) -> float:
        return 1.20 if float(np.linalg.norm(cand["l0_a"])) == 0.0 else 1.05

    ret_alien = bank.retrieve_and_blend(eval_alien, shift_detected=True)
    assert ret_alien.adopted is False
    assert ret_alien.mode == "clean_slate_zero_anchor"
    assert all(float(np.max(np.abs(v))) == 0.0 for v in ret_alien.blended_weights.values())

    # 4. Bayesian inverse-surprise shift detection
    shift_ret = bank.should_trigger_bayesian_shift(current_surprise=2.1, ema_surprise=0.4, eval_loss_fn=eval_match_a)
    assert shift_ret is not None and shift_ret.adopted is True

    # 5. FP16 .npz + index.json disk persistence round-trip
    save_dir = tmp_path / "lora_bank"
    bank.save(save_dir)
    reloaded = LoRASkillBank.load(save_dir)
    assert len(reloaded) == 2
    assert reloaded.skills[0].name == "python_algo"
    assert np.allclose(reloaded.skills[0].weights["l0_a"], bank.skills[0].weights["l0_a"], atol=1e-2)


def test_lora_skill_bank_two_stage_prototype_prefilter() -> None:
    import numpy as np

    from lazarus_cl.lora_skill_bank import LoRASkillBank

    bank = LoRASkillBank(min_zero_anchor_gain=0.35, min_obs_to_crystallize=4)
    for i in range(6):
        w = np.zeros((6,), dtype=np.float32)
        w[i] = 1.0
        proto = np.zeros((6,), dtype=np.float32)
        proto[i] = 1.0
        sk = bank.crystallize({"l0_b": w}, trailing_loss=0.20, n_obs=10, name=f"sk_{i}", prototype=proto)
        assert sk is not None

    calls = 0

    def eval_target_4(cand: dict[str, np.ndarray]) -> float:
        nonlocal calls
        calls += 1
        target = np.zeros((6,), dtype=np.float32)
        target[4] = 1.0
        return float(np.linalg.norm(cand["l0_b"] - target) * 1.2 + 0.10)

    q_proto = np.array([0.0, 0.0, 0.0, 0.0, 0.99, 0.1], dtype=np.float32)
    ret = bank.retrieve_and_blend(eval_target_4, query_prototype=q_proto, prefilter_top_m=2, shift_detected=True)
    assert ret.adopted is True
    assert ret.best_skill_id == 4
    assert ret.recommended_steps == 0 and ret.recommended_lr_scale == 0.0
    assert calls == 5


def test_lora_skill_bank_low_nll_relative_margin_and_zero_anchor_lock() -> None:
    import numpy as np

    from lazarus_cl.lora_skill_bank import LoRASkillBank, post_recall_schedule

    # 1. Mastered clean-slate probe (< 0.25) must lock at 0 steps (prevents 4-shot overfitting)
    assert post_recall_schedule("clean_slate_zero_anchor", 0.18, base_steps=4, shift_detected=True) == (0, 0.0)
    assert post_recall_schedule("boltzmann_blend", 0.20, base_steps=4, shift_detected=True) == (0, 0.0)

    # 2. Low-NLL base regime (zero_loss=0.20 < min_zero_anchor_gain=0.35):
    #    relative margin = 0.30 * 0.20 = 0.06, so a skill achieving 0.08 MUST be adopted!
    bank = LoRASkillBank(min_zero_anchor_gain=0.35, min_obs_to_crystallize=4)
    w_a = {"l0_b": np.array([[1.0, 0.0]], dtype=np.float32)}
    bank.crystallize(w_a, trailing_loss=0.08, n_obs=12, name="low_nll_skill")

    def eval_low_nll(cand: dict[str, np.ndarray]) -> float:
        return float(0.08 + 0.12 * np.linalg.norm(cand["l0_b"] - w_a["l0_b"]))

    ret = bank.retrieve_and_blend(eval_low_nll, shift_detected=True)
    assert ret.adopted is True
    assert ret.mode == "one_shot_recall"
    assert ret.recommended_steps == 0 and ret.recommended_lr_scale == 0.0

    # 3. If skill gives only tiny gain (0.20 -> 0.17, gain 0.03 < 0.06), Zero-Anchor still rejects
    #    AND locks at 0 steps because zero_loss < 0.25!
    def eval_tiny_gain(cand: dict[str, np.ndarray]) -> float:
        return 0.20 if float(np.linalg.norm(cand["l0_b"])) == 0.0 else 0.17

    ret_rej = bank.retrieve_and_blend(eval_tiny_gain, shift_detected=True)
    assert ret_rej.adopted is False
    assert ret_rej.mode == "clean_slate_zero_anchor"
    assert ret_rej.recommended_steps == 0 and ret_rej.recommended_lr_scale == 0.0


def test_lora_skill_bank_bayesian_vmf_dual_gate_and_persistence(tmp_path: Path) -> None:
    import numpy as np

    from lazarus_cl.lora_skill_bank import LoRASkillBank

    rng = np.random.default_rng(7)
    bank = LoRASkillBank(
        min_zero_anchor_gain=0.35,
        min_obs_to_crystallize=4,
        domain_vmf_kappa=10.0,
        proto_ood_z_threshold=3.5,
    )

    # Two distinct domain manifolds in R^16 (mirrors DBpedia vs Yahoo)
    c0 = np.zeros(16, dtype=np.float32); c0[:4] = 1.0
    c1 = np.zeros(16, dtype=np.float32); c1[4:8] = 1.0
    embs_0 = [c0 + rng.normal(0, 0.05, size=16).astype(np.float32) for _ in range(20)]
    embs_1 = [c1 + rng.normal(0, 0.05, size=16).astype(np.float32) for _ in range(20)]

    w0 = {"l0_b": np.array([[1.0, 0.0]], dtype=np.float32)}
    w1 = {"l0_b": np.array([[0.0, 1.0]], dtype=np.float32)}
    bank.crystallize(w0, trailing_loss=0.15, n_obs=20, name="domain_0", prototype_embeddings=embs_0)
    bank.crystallize(w1, trailing_loss=0.40, n_obs=20, name="domain_1", prototype_embeddings=embs_1)

    # 1. O(1) Domain OOD Gate: orthogonal BoolQ-like query is rejected with ONLY 1 eval call (Zero-Anchor)!
    c_ood = np.zeros(16, dtype=np.float32); c_ood[8:12] = 1.0
    q_ood = [c_ood + rng.normal(0, 0.05, size=16).astype(np.float32) for _ in range(4)]
    ood_calls = 0

    def eval_format_trap(cand: dict[str, np.ndarray]) -> float:
        nonlocal ood_calls
        ood_calls += 1
        # Even if an adapter lowers format NLL from 1.5 -> 0.5, Domain OOD Gate must block it!
        return 1.50 if float(np.linalg.norm(cand["l0_b"])) == 0.0 else 0.50

    ret_ood = bank.retrieve_and_blend(eval_format_trap, query_embeddings=q_ood, shift_detected=True)
    assert ret_ood.adopted is False
    assert ret_ood.ood_rejected_by_domain is True
    assert ret_ood.domain_z_score is not None and ret_ood.domain_z_score < -3.5
    assert ood_calls == 1  # Zero skill evaluations needed!

    # 2. Low-NLL Domain-Verified Recall (DBpedia zero=0.0003 vs skill=0.0004):
    #    Unambiguous domain match + No-Regression Safety Invariant -> adopts domain_0 with 0 grad steps!
    q0 = [c0 + rng.normal(0, 0.05, size=16).astype(np.float32) for _ in range(4)]

    def eval_easy_probes(cand: dict[str, np.ndarray]) -> float:
        if float(np.linalg.norm(cand["l0_b"])) == 0.0:
            return 0.0003
        return 0.0004 if float(cand["l0_b"][0, 0]) > 0.5 else 0.02

    ret_d0 = bank.retrieve_and_blend(eval_easy_probes, query_embeddings=q0, shift_detected=True)
    assert ret_d0.adopted is True
    assert ret_d0.best_skill_id == 0
    assert ret_d0.mode == "one_shot_recall"
    assert ret_d0.recommended_steps == 0 and ret_d0.recommended_lr_scale == 0.0

    # 3. Noisy-NLL Tie-Breaking (Yahoo=4.85 vs AGNews=4.81, but Domain=Yahoo):
    #    vMF domain energy breaks the 0.04-nat probe noise tie cleanly!
    q1 = [c1 + rng.normal(0, 0.05, size=16).astype(np.float32) for _ in range(4)]

    def eval_noisy_tie(cand: dict[str, np.ndarray]) -> float:
        if float(np.linalg.norm(cand["l0_b"])) == 0.0:
            return 7.80
        if float(cand["l0_b"][0, 0]) > 0.5 and float(cand["l0_b"][0, 1]) < 0.5:
            return 4.81  # wrong domain slightly lower by noise
        if float(cand["l0_b"][0, 1]) > 0.5 and float(cand["l0_b"][0, 0]) < 0.5:
            return 4.85  # true domain
        return 5.10

    ret_d1 = bank.retrieve_and_blend(eval_noisy_tie, query_embeddings=q1, shift_detected=True)
    assert ret_d1.adopted is True
    assert ret_d1.best_skill_id == 1

    # 4. Shared-prompt Regime I invariance (Exp #011): identical manifold -> falls back to pure NLL & rejects alien!
    bank_shared = LoRASkillBank(min_zero_anchor_gain=0.35, min_obs_to_crystallize=4)
    bank_shared.crystallize(w0, trailing_loss=0.15, n_obs=20, name="alpha", prototype_embeddings=embs_0)
    bank_shared.crystallize(w1, trailing_loss=0.15, n_obs=20, name="beta", prototype_embeddings=embs_0)
    ret_alien_shared = bank_shared.retrieve_and_blend(
        lambda cand: 5.90 if float(np.linalg.norm(cand["l0_b"])) == 0.0 else 18.0,
        query_embeddings=q0,
        shift_detected=True,
    )
    assert ret_alien_shared.adopted is False
    assert ret_alien_shared.ood_rejected_by_domain is False

    # 5. Prototype & manifold stats survive disk save/load round-trip
    save_dir = tmp_path / "bayesian_bank"
    bank.save(save_dir)
    reloaded = LoRASkillBank.load(save_dir)
    assert reloaded.skills[0].prototype is not None
    assert reloaded.skills[0].proto_sim_mean is not None
    assert reloaded.skills[0].proto_sim_std is not None
    assert float(np.dot(reloaded.skills[0].prototype, bank.skills[0].prototype)) > 0.999


def test_lora_skill_bank_evt_scaling_and_variance_gated_prefilter() -> None:
    import numpy as np

    from lazarus_cl.lora_skill_bank import LoRASkillBank

    rng = np.random.default_rng(19)
    # 1. EVT margin scaling raises effective threshold as K grows (> 4), blocking OOD noise
    bank_fixed = LoRASkillBank(min_zero_anchor_gain=0.35, evt_scale=0.0, min_obs_to_crystallize=4)
    bank_evt = LoRASkillBank(min_zero_anchor_gain=0.35, evt_scale=0.35, min_obs_to_crystallize=4)
    for i in range(16):
        w = np.zeros((16,), dtype=np.float32)
        w[i] = 1.0
        bank_fixed.crystallize({"l0_b": w}, trailing_loss=0.20, n_obs=10, name=f"s_{i}")
        bank_evt.crystallize({"l0_b": w}, trailing_loss=0.20, n_obs=10, name=f"s_{i}")

    def eval_ood_drift(cand: dict[str, np.ndarray]) -> float:
        # Alien query: zero_loss=1.40, lucky 1-of-16 skill drops to 0.98 (gain=0.42 > 0.35, but < EVT margin ~0.76)
        if float(np.linalg.norm(cand["l0_b"])) == 0.0:
            return 1.40
        return 0.98 if float(cand["l0_b"][7]) > 0.5 else 1.55

    assert bank_fixed.retrieve_and_blend(eval_ood_drift, shift_detected=True).adopted is True
    assert bank_evt.retrieve_and_blend(eval_ood_drift, shift_detected=True).adopted is False

    # 2. Variance-Gated Adaptive Pre-Filtering: in shared-prompt Regime I (identical prototypes),
    #    prefilter_top_m=2 MUST NOT prune away the true skill #5!
    shared_c = np.ones(16, dtype=np.float32) / 4.0
    bank_shared = LoRASkillBank(min_zero_anchor_gain=0.35, min_obs_to_crystallize=4)
    for i in range(8):
        w = np.zeros((8,), dtype=np.float32)
        w[i] = 1.0
        embs = [shared_c + rng.normal(0, 0.02, size=16).astype(np.float32) for _ in range(12)]
        bank_shared.crystallize({"l0_b": w}, trailing_loss=0.20, n_obs=12, name=f"shared_{i}", prototype_embeddings=embs)

    q_embs = [shared_c + rng.normal(0, 0.02, size=16).astype(np.float32) for _ in range(4)]

    def eval_true_5(cand: dict[str, np.ndarray]) -> float:
        if float(np.linalg.norm(cand["l0_b"])) == 0.0:
            return 2.00
        return 0.15 if float(cand["l0_b"][5]) > 0.5 else 1.90

    ret_shared = bank_shared.retrieve_and_blend(
        eval_true_5, query_embeddings=q_embs, prefilter_top_m=2, shift_detected=True
    )
    assert ret_shared.adopted is True
    assert ret_shared.best_skill_id == 5
