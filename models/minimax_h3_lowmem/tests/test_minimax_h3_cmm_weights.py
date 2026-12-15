import ctypes
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from sgl_kernel_axera.minimax_h3 import cmm_weights
from sgl_kernel_axera.minimax_h3.arena import CmmArena
from sgl_kernel_axera.minimax_h3.cmm_weights import (
    FileWeightGroup,
    air_io,
    load_pack,
    load_pack_into,
    tensor_header,
    write_pack,
)


@pytest.fixture
def local_board(monkeypatch, tmp_path):
    monkeypatch.delenv("H3_CMM_DIRECT", raising=False)
    monkeypatch.delenv("H3_CMM_WEIGHT_DIR", raising=False)
    monkeypatch.setenv("SGLANG_AXERA_DIT_FP8BLOCK", str(tmp_path / "dit"))
    monkeypatch.setattr(cmm_weights, "_local_read_stack_available", lambda: True)
    return tmp_path / "cmm-weights"


def test_default_local_pack_requires_ready(local_board):
    with pytest.raises(ValueError, match="prepare_cmm_weights"):
        cmm_weights.pack_root()
    local_board.mkdir()
    (local_board / "READY").write_text("2\n")
    with pytest.raises(ValueError, match="incompatible"):
        cmm_weights.pack_root()
    (local_board / "READY").write_text("1\n")
    assert cmm_weights.pack_root("axera:0") == local_board


def test_pack_overrides_and_cpu_preparation(local_board, monkeypatch):
    custom = local_board.with_name("custom")
    custom.mkdir()
    (custom / "READY").write_text("1\n")
    monkeypatch.setenv("H3_CMM_WEIGHT_DIR", str(custom))
    assert cmm_weights.pack_root() == custom
    assert cmm_weights.pack_root("cpu") is None
    monkeypatch.setenv("H3_CMM_DIRECT", "0")
    assert cmm_weights.pack_root() is None
    monkeypatch.setenv("H3_CMM_DIRECT", "invalid")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        cmm_weights.pack_root()


def test_host_does_not_default_to_cmm(local_board, monkeypatch):
    monkeypatch.setattr(cmm_weights, "_local_read_stack_available", lambda: False)
    assert cmm_weights.pack_root() is None
    # H3_CMM_DIRECT=1 forces direct reads even where the BSP helper is absent;
    # the failure then surfaces in _native() as the fail-fast, not here.
    monkeypatch.setenv("H3_CMM_DIRECT", "1")
    local_board.mkdir()
    (local_board / "READY").write_text("1\n")
    assert cmm_weights.pack_root() == local_board


def test_packed_tree_roundtrip(tmp_path):
    raw = torch.arange(32, dtype=torch.uint8).view(4, 8)
    weights = {
        "matrix": raw.to(torch.bfloat16).T,
        "nested": [raw.view(torch.float4_e2m1fn_x2), True],
        "scalar": torch.tensor(7.0),
        "empty": raw[:0],
    }
    path = tmp_path / "tree.st"
    write_pack(path, weights)
    result = load_pack(path, "cpu")
    torch.testing.assert_close(result["matrix"], weights["matrix"])
    assert torch.equal(result["nested"][0].view(torch.uint8), raw)
    assert result["nested"][1] is True and result["scalar"].item() == 7 and result["empty"].shape == (0, 8)


def test_load_pack_into_cpu_arena_matches_direct_load(tmp_path):
    raw = torch.arange(64, dtype=torch.uint8)
    weights = {
        "a": raw.to(torch.bfloat16).view(4, 16),
        "b": [raw.view(torch.float4_e2m1fn_x2), 3],
    }
    path = tmp_path / "tree.st"
    write_pack(path, weights)
    arena = CmmArena("w", 1 << 16, device="cpu")
    head = arena.alloc(100, align=64)  # interior destination, not the slab base
    head.fill_(0x5A)
    staged = load_pack_into(arena, path)
    direct = load_pack(path, "cpu")
    torch.testing.assert_close(staged["a"], direct["a"])
    assert torch.equal(staged["b"][0].view(torch.uint8), direct["b"][0].view(torch.uint8))
    assert staged["b"][1] == 3
    assert head.eq(0x5A).all()  # the preceding region is untouched
    assert staged["a"].untyped_storage().data_ptr() == arena.slabs[0].data_ptr()


def test_truncated_pack_raises_before_allocation(tmp_path):
    path = tmp_path / "bad.st"
    write_pack(path, torch.ones(32))
    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size - 1)
    with pytest.raises(ValueError, match="packed weight data"):
        load_pack(path)


def test_dit_group_uses_file_order_not_module_order(tmp_path):
    path = tmp_path / "block.st"
    tensors = {key: torch.full((2, 32), value, dtype=torch.uint8) for value, key in enumerate(("a", "b", "c"))}
    save_file(tensors, str(path))
    header, start = tensor_header(path)
    group = FileWeightGroup(path, header, start, {"last": "c", "first": "a", "middle": "b"})
    assert group.offsets == {"first": 0, "middle": 64, "last": 128}
    assert torch.equal(group.host[128:], tensors["c"].flatten())
    group.host[0] = 99
    assert path.read_bytes()[start] == 0
    with pytest.raises(ValueError, match="incompatible FP8"):
        FileWeightGroup(path, header, start, {"first": "a", "last": "c"})


@pytest.mark.parametrize("layerwise", [False, True])
def test_dit_norms_share_the_direct_allocation(tmp_path, monkeypatch, layerwise):
    path = tmp_path / "block.pt"
    tensors = {key: torch.arange(32, dtype=torch.uint8) for key in ("qkv.codes", "out.codes", "fc1.codes", "fc2.codes")}
    norm_keys = ("norm1", "norm2", "q_norm", "k_norm")
    for index, key in enumerate((*norm_keys, "out.scales", "adaln_w", "adaln_b")):
        tensors[key] = torch.full((32,), index + 1, dtype=torch.bfloat16)
    save_file(tensors, path)
    reads = []

    def read_range(source, start, size, destination):
        reads.append((start, size))
        with source.open("rb") as stream:
            stream.seek(start)
            ctypes.memmove(destination, stream.read(size), size)

    monkeypatch.setattr(cmm_weights, "read_cmm", read_range)
    monkeypatch.setattr(
        torch,
        "axera",
        SimpleNamespace(current_stream=lambda: SimpleNamespace(synchronize=lambda: None)),
        raising=False,
    )
    weights, _ = cmm_weights.dit_block(path, 0, "cpu", layerwise, offline_adaln=True)
    assert len(reads) == (1 if layerwise else 2)
    for key in norm_keys:
        assert torch.equal(weights[key], tensors[key])
        assert weights[key].untyped_storage().data_ptr() == weights["out.scales"].untyped_storage().data_ptr()
    assert "adaln_w" not in weights and "adaln_b" not in weights


def test_air_does_not_parse_model_in_direct_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("H3_CMM_WEIGHT_DIR", str(tmp_path))
    source = tmp_path / "test.axmodel"
    source.write_bytes(b"hello")
    (tmp_path / "READY").write_text("1\n")
    (tmp_path / "audio-air.json").write_text(json.dumps({"size": 5, "io": [[["x", [2], "<f4"]], []]}))
    specs, kwargs = air_io(source, "audio", lambda _: pytest.fail("parsed weights on host"))
    assert specs[0][0][:2] == ("x", (2,)) and kwargs["axmodel_path"] == source


def test_read_cmm_enforces_expected_pa_and_inits_ax_sys_once(tmp_path, monkeypatch):
    payload = b"0123456789abcdef" * 4
    source = tmp_path / "blob.bin"
    source.write_bytes(payload)
    dest = (ctypes.c_ubyte * len(payload))()
    dest_addr = ctypes.addressof(dest)
    init_calls = []

    def get_dev_addr(_handle, length, desc_ptr):
        desc = desc_ptr._obj
        desc.device = 0
        desc.pa = 0x4000_0000
        desc.size = length
        return 0

    fake_runtime = SimpleNamespace(axclrtMemGetDevAddr=get_dev_addr)
    fake_native = SimpleNamespace(
        AX_SYS_Init=lambda: (init_calls.append(1), 0)[1],
        AX_SYS_Deinit=lambda: 0,
        AX_SYS_Mmap=lambda _pa, _size: dest_addr,
        AX_SYS_Munmap=lambda _addr, _size: 0,
    )
    monkeypatch.setattr(cmm_weights, "_native", lambda: (fake_runtime, fake_native))
    monkeypatch.setattr(cmm_weights, "_ax_sys_owner", None)

    with pytest.raises(RuntimeError, match="PA mismatch"):
        cmm_weights.read_cmm(source, 0, len(payload), ctypes.c_void_p(dest_addr), expected_pa=0x4000_0080)

    cmm_weights.read_cmm(source, 0, len(payload), ctypes.c_void_p(dest_addr), expected_pa=0x4000_0000)
    cmm_weights.read_cmm(source, 0, len(payload), ctypes.c_void_p(dest_addr), expected_pa=0x4000_0000)
    assert bytes(dest) == payload
    assert len(init_calls) == 1
    monkeypatch.setattr(cmm_weights, "_ax_sys_owner", None)


def test_arena_pack_slice_and_load_packs_into_parallel(tmp_path):
    raw = torch.arange(64, dtype=torch.uint8)
    paths = []
    for index in range(3):
        path = tmp_path / f"pack{index}.st"
        write_pack(path, {"a": raw.to(torch.bfloat16).view(4, 16), "tag": index})
        paths.append(path)
    arena = CmmArena("w", 1 << 18, device="cpu")
    with pytest.raises(ValueError, match="at least 1"):
        cmm_weights.load_packs_into(arena, paths, workers=0)
    trees = cmm_weights.load_packs_into(arena, paths, workers=3)
    assert [tree["tag"] for tree in trees] == [0, 1, 2]
    for path, tree in zip(paths, trees):
        direct = load_pack(path, "cpu")
        torch.testing.assert_close(tree["a"], direct["a"])
        assert tree["tag"] == direct["tag"]


def test_load_packs_into_surfaces_failed_fill(tmp_path, monkeypatch):
    raw = torch.arange(64, dtype=torch.uint8)
    paths = []
    for index in range(3):
        path = tmp_path / f"pack{index}.st"
        write_pack(path, {"a": raw.to(torch.bfloat16).view(4, 16)})
        paths.append(path)
    arena = CmmArena("w", 1 << 18, device="cpu")

    def failing_fill(path, flat, **kwargs):
        if path.name == "pack1.st":
            raise OSError("simulated SSD fault")

    monkeypatch.setattr(cmm_weights, "fill_pack_slice", failing_fill)
    with pytest.raises(OSError, match="SSD fault"):
        cmm_weights.load_packs_into(arena, paths, workers=2)
