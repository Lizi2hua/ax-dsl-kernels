"""Offline CPU unit tests for P0 (N-gram Prompt Lookup), P1 (T=16 Tree Spec), and P2 (Confidence Gate)."""

from __future__ import annotations

import random

import torch

from models.deepseek_v4_1_flash.deploy.dsv41_4chip_engine import (
    MultiStepKVSchedule,
    NgramPromptLookupDrafter,
    build_tree_verify_plan,
    compute_dspark_confidence_scores,
    decide_tree_vs_linear,
    resolve_tree_verify_outcome,
)


def test_p0_ngram_prompt_lookup_recency_and_bounds() -> None:
    drafter = NgramPromptLookupDrafter(min_match=4, max_ngram=6, min_drafts=4, max_drafts=12)
    # Prompt contains two occurrences of [10, 20, 30, 40]: older continuation [1,2,3,4,5], newer [91,92,93,94,95,96]
    prompt = [10, 20, 30, 40, 1, 2, 3, 4, 5, 99, 10, 20, 30, 40, 91, 92, 93, 94, 95, 96, 88, 10, 20, 30, 40]
    drafter.reset(prompt)
    out = drafter.propose(max_budget=10)
    assert out == [91, 92, 93, 94, 95, 96, 88, 10, 20, 30][:10]

    # Respects max_budget smaller than available continuation
    out_small = drafter.propose(max_budget=5)
    assert out_small == [91, 92, 93, 94, 95]

    # Returns None when budget < min_drafts or no match exists
    assert drafter.propose(max_budget=3) is None
    drafter.reset([1, 2, 3, 4, 5, 6, 7, 8])
    assert drafter.propose(max_budget=8) is None


def test_p1_tree_verify_plan_mask_main_and_branch_wins() -> None:
    # Tree: anchor(0) -> main chain [101, 102, 103, 104, 105] (nodes 1..5),
    # plus secondary branch from anchor: 201(node 6, parent 0) -> 202(node 7, parent 6) -> 203(node 8, parent 7),
    # plus secondary branch from node 1 (101): 302(node 9, parent 1) -> 303(node 10, parent 9).
    tree_tokens = [101, 102, 103, 104, 105, 201, 202, 203, 302, 303]
    tree_parents = [0, 1, 2, 3, 4, 0, 6, 7, 1, 9]
    tree_depths = [1, 2, 3, 4, 5, 1, 2, 3, 2, 3]

    # Case 1: odd carry tail (len=2: [prev_odd=77, anchor=88]), prefix=100
    plan = build_tree_verify_plan(
        prefix=100,
        tail=[77, 88],
        tree_tokens=tree_tokens,
        tree_parents=tree_parents,
        tree_depths=tree_depths,
        bucket_rows=16,
        context_len=4096,
    )
    assert plan.anchor_row == 1
    assert plan.main_linear_len == 7  # rows 0..6 = [77, 88, 101, 102, 103, 104, 105]
    assert plan.valid_count == 12
    assert plan.logical_positions[:7] == [100, 101, 102, 103, 104, 105, 106]
    # Secondary branch 201->202->203 at rows 7,8,9 has depths 1,2,3 -> positions 102,103,104
    assert plan.logical_positions[7:10] == [102, 103, 104]
    # Secondary branch 302->303 at rows 10,11 has depths 2,3 -> positions 103,104
    assert plan.logical_positions[10:12] == [103, 104]

    # Verify exact ancestor mask: row 8 (202) attends ONLY to {0, 1, 7, 8}, NOT main chain {2..6}!
    assert [c for c, v in enumerate(plan.tree_mask[8]) if v] == [0, 1, 7, 8]
    # Row 11 (303) attends ONLY to {0, 1, 2, 10, 11}, NOT {3..9}!
    assert [c for c, v in enumerate(plan.tree_mask[11]) if v] == [0, 1, 2, 10, 11]

    # Outcome A: Main chain wins 3 drafts (101, 102, 103) + bonus 999
    step_toks = [0] * 16
    step_toks[1] = 101  # anchor predicts 101 (row 2)
    step_toks[2] = 102  # row 2 predicts 102 (row 3)
    step_toks[3] = 103  # row 3 predicts 103 (row 4)
    step_toks[4] = 999  # row 4 predicts bonus 999
    acc, bonus, rows, is_branch, lin_len = resolve_tree_verify_outcome(plan, step_toks, max_accept_drafts=5)
    assert acc == [101, 102, 103]
    assert bonus == 999
    assert rows == [1, 2, 3, 4]
    assert not is_branch
    assert lin_len == 5  # rows 0..4 ([77, 88, 101, 102, 103])

    # Outcome B: Secondary branch from anchor wins (201 -> 202 -> 203 + bonus 555)
    step_toks_b = [0] * 16
    step_toks_b[1] = 201  # anchor predicts 201 (row 7!)
    step_toks_b[7] = 202  # row 7 predicts 202 (row 8)
    step_toks_b[8] = 203  # row 8 predicts 203 (row 9)
    step_toks_b[9] = 555  # row 9 predicts bonus 555
    acc_b, bonus_b, rows_b, is_branch_b, lin_len_b = resolve_tree_verify_outcome(plan, step_toks_b, max_accept_drafts=5)
    assert acc_b == [201, 202, 203]
    assert bonus_b == 555
    assert rows_b == [1, 7, 8, 9]
    assert is_branch_b
    assert lin_len_b == 2  # only [77, 88] were committed linearly

    # Verify MultiStepKVSchedule maintains even base & exact token sequence across 100 random branch/main wins
    rng = random.Random(42)
    sched = MultiStepKVSchedule(rows=32, buckets=(8, 16, 32), context_len=4096)
    sched.reset(base=10)
    sched.tail = [500]
    committed_stream = [0] * 10
    for step in range(100):
        tp = build_tree_verify_plan(
            prefix=sched.base,
            tail=sched.tail,
            tree_tokens=tree_tokens,
            tree_parents=tree_parents,
            tree_depths=tree_depths,
            bucket_rows=16,
            context_len=4096,
        )
        assert sched.base % 2 == 0
        assert tp.valid_count <= 16
        # Simulate either main chain win or secondary branch win
        fake_out = [900 + step] * 16
        mode = rng.choice(["main_0", "main_3", "branch_anchor", "branch_mid"])
        if mode == "main_3" and tp.main_linear_len >= tp.anchor_row + 4:
            fake_out[tp.anchor_row] = tp.token_ids[tp.anchor_row + 1]
            fake_out[tp.anchor_row + 1] = tp.token_ids[tp.anchor_row + 2]
            fake_out[tp.anchor_row + 2] = tp.token_ids[tp.anchor_row + 3]
        elif mode == "branch_anchor" and len(tp.node_children[tp.anchor_row]) >= 2:
            b0 = tp.node_children[tp.anchor_row][1]
            fake_out[tp.anchor_row] = tp.token_ids[b0]
            if tp.node_children[b0]:
                b1 = tp.node_children[b0][0]
                fake_out[b0] = tp.token_ids[b1]
        elif mode == "branch_mid" and tp.main_linear_len >= tp.anchor_row + 2:
            m0 = tp.anchor_row + 1
            fake_out[tp.anchor_row] = tp.token_ids[m0]
            if len(tp.node_children[m0]) >= 2:
                bm = tp.node_children[m0][1]
                fake_out[m0] = tp.token_ids[bm]
        acc_s, bon_s, rows_s, _, lin_s = resolve_tree_verify_outcome(tp, fake_out, max_accept_drafts=5)
        lin_toks = tp.token_ids[:lin_s]
        br_toks = [tp.token_ids[r] for r in rows_s if r >= lin_s]
        c_adv = sched.apply_tree_verify_step(lin_toks, br_toks, bon_s)
        committed_stream.extend(lin_toks[:c_adv])
        assert sched.base == len(committed_stream)
        assert sched.base % 2 == 0
        assert 1 <= len(sched.tail) <= 7


def test_p2_confidence_head_and_adaptive_gate() -> None:
    torch.manual_seed(0)
    k = 5
    mtp_res = torch.randn(k, 4, 5120, dtype=torch.bfloat16) * 0.05
    mtp_ar = torch.randn(k, 5120, dtype=torch.bfloat16) * 0.05
    mtp_post = torch.ones(k, 4, dtype=torch.float32) * 0.25
    mtp_comb = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(k, 1, 1)
    mtp_npre = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(k, 1)
    m_emb = torch.randn(64, 256, dtype=torch.float32) * 0.05
    conf_proj = torch.randn(1, 5376, dtype=torch.float32) * 0.02
    probs = compute_dspark_confidence_scores(
        mtp_res, mtp_ar, mtp_post, mtp_comb, mtp_npre, m_emb, conf_proj, [1, 2, 3, 4, 5]
    )
    assert len(probs) == 5
    assert all(0.0 <= p <= 1.0 for p in probs)

    # High confidence + large margin -> fast T=8 linear (False)
    assert not decide_tree_vs_linear([0.95, 0.92, 0.89, 0.8, 0.7], [4.0, 3.2, 3.0, 2.0, 1.5], enable_tree_spec=True, enable_conf_prune=True)
    # Uncertain confidence -> T=16 Tree Verify (True)
    assert decide_tree_vs_linear([0.55, 0.48, 0.40, 0.30, 0.25], [0.4, 0.3, 0.2, 0.1, 0.1], enable_tree_spec=True, enable_conf_prune=True)
    # Very low step-0 confidence + tiny margin -> skip T=16 overhead (False)
    assert not decide_tree_vs_linear([0.05, 0.10, 0.10, 0.10, 0.10], [0.05, 0.1, 0.1, 0.1, 0.1], enable_tree_spec=True, enable_conf_prune=True)
    # Tree spec disabled -> always False
    assert not decide_tree_vs_linear([0.5, 0.5, 0.5, 0.5, 0.5], [0.2] * 5, enable_tree_spec=False, enable_conf_prune=True)
