from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_nn_parity  # noqa: E402


def test_pytorch_models_match_golden_fixture():
    repo_root = Path(__file__).resolve().parent.parent.parent
    fixture_path = repo_root / "tests" / "fixtures" / "nn_parity_golden.txt"
    expected_lines = gen_nn_parity.generate_golden_lines(repo_root)
    existing_lines = fixture_path.read_text().splitlines()
    gen_nn_parity.assert_golden_lines_match(existing_lines, expected_lines, atol=1e-4)


def test_cflw_weights_all_f16_and_finite():
    repo_root = Path(__file__).resolve().parent.parent.parent
    b_tensors = gen_nn_parity.load_cflw_v1(repo_root / "weights" / "boundary_net.bin")
    assert len(b_tensors) in (83, 120), f"Expected 83 or 120 BoundaryNet tensors, got {len(b_tensors)}"
    for name, t in b_tensors.items():
        assert torch_is_finite(t), f"Non-finite values in boundary_net.bin:{name}"

    p_tensors = gen_nn_parity.load_cflw_v1(repo_root / "weights" / "path_scorer_net.bin")
    assert len(p_tensors) in (
        65,
        72,
        73,
        106,
    ), f"Expected 65, 72, 73, or 106 PathScorerNet tensors, got {len(p_tensors)}"
    for name, t in p_tensors.items():
        assert torch_is_finite(t), f"Non-finite values in path_scorer_net.bin:{name}"


def torch_is_finite(t):
    import torch

    return bool(torch.isfinite(t).all().item())


def test_path_scorer_net_dual_head_routing_and_t_scaling():
    import torch

    net = gen_nn_parity.PathScorerNet(use_se_head=True, use_pair_bias=True)
    net.eval()
    with torch.no_grad():
        net.temperature.fill_(2.0)
        net.se_temperature.fill_(0.5)
        net.head.weight.zero_()
        net.head.bias.fill_(1.2)
        net.se_head.out.weight.zero_()
        net.se_head.out.bias.fill_(-0.8)

    # 1. 4D locus-batched with token_mask and pair_rel
    tok4 = torch.randn(1, 3, 3, 12)
    gf4 = torch.zeros(1, 3, gen_nn_parity.PATH_GLOBAL_DIM)
    pr4 = torch.zeros(1, 3, 3, gen_nn_parity.PAIR_REL_DIM)
    pr4[0, 0, 0, 0] = 1.0
    pr4[0, 1, 1, 0] = 1.0
    pr4[0, 2, 2, 0] = 1.0
    tmask4 = torch.tensor(
        [
            [
                [True, False, False],
                [True, True, False],
                [True, True, True],
            ]
        ]
    )
    lmask4 = torch.tensor([[True, True, False]])
    raw4, scaled4 = net(tok4, gf4, token_mask=tmask4, locus_mask=lmask4, pair_rel=pr4)
    assert abs(float(raw4[0, 0]) - (-0.8)) < 1e-5
    assert abs(float(scaled4[0, 0]) - (-1.6)) < 1e-5
    assert abs(float(raw4[0, 1]) - 1.2) < 1e-5
    assert abs(float(scaled4[0, 1]) - 0.6) < 1e-5
    assert float(raw4[0, 2]) == 0.0 and float(scaled4[0, 2]) == 0.0

    # 2. 3D with token_mask=None and T > 1 -> uses global_feats[..., 19] >= 0.5
    tok3 = torch.randn(2, 3, 12)
    gf3 = torch.zeros(2, gen_nn_parity.PATH_GLOBAL_DIM)
    gf3[0, 19] = 1.0
    gf3[1, 19] = 0.0
    raw3, scaled3 = net(tok3, gf3, token_mask=None, joint_locus=True)
    assert abs(float(raw3[0]) - (-0.8)) < 1e-5
    assert abs(float(scaled3[0]) - (-1.6)) < 1e-5
    assert abs(float(raw3[1]) - 1.2) < 1e-5
    assert abs(float(scaled3[1]) - 0.6) < 1e-5

    # 3. 3D with token_mask=None and T <= 1 -> routes to se_head
    tok_se = torch.randn(2, 1, 12)
    gf_se = torch.zeros(2, gen_nn_parity.PATH_GLOBAL_DIM)
    raw_se, scaled_se = net(tok_se, gf_se, token_mask=None)
    assert torch.allclose(raw_se, torch.tensor([-0.8, -0.8]), atol=1e-5)
    assert torch.allclose(scaled_se, torch.tensor([-1.6, -1.6]), atol=1e-5)

    # 4. Tensor counts: single-head=65, dual-head=72, dual-head+pair-bias=73, unified=106
    net_single = gen_nn_parity.PathScorerNet(use_se_head=False, use_pair_bias=False)
    net_dual = gen_nn_parity.PathScorerNet(use_se_head=True, use_pair_bias=False)
    assert len(net_single.state_dict()) == 65
    assert len(net_dual.state_dict()) == 72
    assert len(net.state_dict()) == 73

    net_unified = gen_nn_parity.PathScorerNet(
        use_se_head=True,
        use_pair_bias=True,
        global_dim=gen_nn_parity.PATH_GLOBAL_DIM_EXTENDED,
        use_multiview_pool=True,
        num_locus_layers=2,
        use_locus_comp=True,
    )
    assert net_unified.has_multiview_pool()
    assert net_unified.num_locus_layers() == 2
    assert net_unified.has_locus_comp()
    assert net_unified.is_unified()
    assert len(net_unified.state_dict()) == 106


def test_unified_path_scorer_cflw_roundtrip_and_invariants(tmp_path):
    import torch
    from training.weight_io import load_cflw_fp16, save_cflw_fp16

    torch.manual_seed(20261227)
    sd = gen_nn_parity.build_deterministic_unified_state_dict()
    net = gen_nn_parity.PathScorerNet.from_state_dict_config(sd)
    net.load_state_dict(sd, strict=True)
    net.eval()

    bin_path = tmp_path / "unified_scorer.bin"
    cnt, _ = save_cflw_fp16(net.state_dict(), bin_path)
    assert cnt == 106
    reloaded_sd = load_cflw_fp16(bin_path)
    net2 = gen_nn_parity.PathScorerNet.from_state_dict_config(reloaded_sd)
    net2.load_state_dict(reloaded_sd, strict=True)
    net2.eval()

    # Check M=1 matches padded M=4 with locus_mask=[True, False, False, False]
    tok1 = torch.randn(1, 3, 12)
    gf1 = torch.randn(1, gen_nn_parity.PATH_GLOBAL_DIM_EXTENDED)
    gf1[0, 19] = 0.0
    tok4 = torch.zeros(1, 4, 5, 12)
    tok4[0, 0, :3, :] = tok1[0]
    tmask4 = torch.zeros(1, 4, 5, dtype=torch.bool)
    tmask4[0, 0, :3] = True
    gf4 = torch.zeros(1, 4, gen_nn_parity.PATH_GLOBAL_DIM_EXTENDED)
    gf4[0, 0] = gf1[0]
    lmask4 = torch.tensor([[True, False, False, False]])
    pr4 = torch.zeros(1, 4, 4, gen_nn_parity.PAIR_REL_DIM)
    pr4[0, 0, 0, 0] = 1.0

    with torch.no_grad():
        r1, s1 = net(tok1, gf1)
        r2, s2 = net2(tok1, gf1)
        r4, s4 = net2(tok4, gf4, token_mask=tmask4, locus_mask=lmask4, pair_rel=pr4)
    assert torch.allclose(r1, r2, atol=1e-6)
    assert torch.allclose(s1, s2, atol=1e-6)
    assert abs(float(r1[0]) - float(r4[0, 0])) < 5e-5
    assert abs(float(s1[0]) - float(s4[0, 0])) < 5e-5
    assert float(r4[0, 1]) == 0.0 and float(s4[0, 1]) == 0.0

    # Check linear post_bias folding shifts raw_logit linearly without disturbing base competition
    with torch.no_grad():
        net2.comp_head.post_bias.add_(0.75)
        r4_shift, _ = net2(tok4, gf4, token_mask=tmask4, locus_mask=lmask4, pair_rel=pr4)
    assert abs((float(r4_shift[0, 0]) - float(r4[0, 0])) - 0.75) < 5e-5
