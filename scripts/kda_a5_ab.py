"""A5 KDA development checks. Run without arguments for isolated bitwise A/B,
or pass --profile CASE under msprof to emit 5 warmups and 10 measured calls.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


# B, T, Hk, Hv, V. C uses BF16 state. The other decode cases use FP32.
DECODE = {
    "A": (1, 8, 8, 96, 128),
    "B": (2, 2, 2, 4, 128),
    "C": (1, 8, 2, 6, 128),
    "D": (1, 8, 1, 2, 128),
    "V256": (1, 8, 2, 6, 256),
    "zero": (1, 1, 2, 4, 128),
    "vfirst": (1, 8, 2, 6, 128),
    "slots": (1, 8, 2, 4, 256),
    "two_way": (1, 4, 4, 16, 128),
}
# V1 only. Include a full-chunk control and a mixed sequence with two tails.
PREFILL = {
    "tail1": [0, 1],
    "tail15": [0, 15],
    "tail16": [0, 16],
    "tail63": [0, 63],
    "fp16": [0, 127],
    "mixed": [0, 95, 127],
    "full": [0, 128],
}
# No cu_seqlens. Stay below the Stable launcher's V2 work threshold.
DENSE = {
    "dense": (1, 1024, 8, 96, 128),
    "dense_save": (2, 320, 2, 4, 128),
}
CASES = [*DECODE, *PREFILL, *DENSE]


def make_inputs(torch, name, device):
    gen = torch.Generator().manual_seed(20261206)
    decode = name in DECODE
    if decode:
        b, t, hk, hv, v = DECODE[name]
    elif name in DENSE:
        b, t, hk, hv, v = DENSE[name]
    else:
        b, t, hk, hv, v = 1, PREFILL[name][-1], 2, 96 if name == "tail63" else 4, 128
    dtype = torch.float16 if name == "fp16" else torch.bfloat16
    q = torch.randn(b, t, hk, 128, generator=gen)
    k = torch.randn(b, t, hk, 128, generator=gen)
    if name == "zero":
        q.zero_()
        k.zero_()
    elif not decode:
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
    value = torch.randn(b, t, hv, v, generator=gen) * 0.5
    gate = torch.randn(b, t, hv, 128, generator=gen)
    beta = torch.randn(b, t, hv, generator=gen)
    inputs = dict(q=q.to(dtype), k=k.to(dtype), v=value.to(dtype), g=gate,
                  beta=beta if decode else beta.sigmoid(), scale=128 ** -0.5,
                  use_gate_in_kernel=True, safe_gate=True, lower_bound=-5.0,
                  output_final_state=True, layout="BSND")
    if decode:
        shape = (b, hv, v, 128) if name == "vfirst" else (b, hv, 128, v)
        state = torch.randn(*shape, generator=gen) * 0.1
        inputs.update(initial_state=state.bfloat16() if name == "C" else state,
                      state_v_first=name == "vfirst", inplace_final_state=True,
                      use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
        if name == "slots":
            # Two live sequences, one empty sequence and two untouched slots.
            inputs.update(initial_state=torch.randn(6, hv, 128, v, generator=gen) * 0.1,
                          cu_seqlens=torch.tensor([0, 3, 3, 8], dtype=torch.int64),
                          ssm_state_indices=torch.tensor([0, 1, 1, 2, 2, 3, 2, 3], dtype=torch.int32),
                          use_qk_l2norm_in_kernel=False)
    elif name in PREFILL:
        inputs.update(cu_seqlens=PREFILL[name], disable_recompute=True)
    elif name == "dense_save":
        inputs.update(initial_state=torch.randn(b, hv, 128, v, generator=gen) * 0.1,
                      disable_recompute=True)
    inputs["A_log"] = torch.empty(hv).uniform_(0, 0.6, generator=gen)
    inputs["dt_bias"] = torch.empty(hv * 128).uniform_(-3, 0, generator=gen)
    return {k: x.to(device) if isinstance(x, torch.Tensor) else x for k, x in inputs.items()}


def run_device(args):
    import torch
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_kda_fwd, npu_recurrent_kda

    torch.npu.set_device(args.device)
    if "950" not in torch.npu.get_device_name(args.device):
        raise RuntimeError("This comparison requires Ascend 950")
    results = {}
    for name in ([args.profile] if args.profile else CASES):
        op = npu_recurrent_kda if name in DECODE else npu_chunk_kda_fwd
        inputs = make_inputs(torch, name, f"npu:{args.device}")
        # Prepare independent copies before profiling because decode mutates state.
        calls = [dict(inputs) for _ in range(15 if args.profile else 1)]
        for call in calls:
            if "initial_state" in call:
                call["initial_state"] = inputs["initial_state"].clone()
        torch.npu.synchronize()
        for i, call in enumerate(calls):
            outputs = op(**call)
            if i == 4:
                torch.npu.synchronize()
        torch.npu.synchronize()
        if not args.profile:
            if name in DECODE and "ssm_state_indices" not in inputs:
                # Explicit repeated slots retain the old per-step write path.
                # Use the same starting pool as the implicit-slot invocation.
                b, t = DECODE[name][:2]
                slots = torch.arange(b, dtype=torch.int32).repeat_interleave(t)
                reference = op(**dict(inputs, initial_state=inputs["initial_state"].clone(),
                                      ssm_state_indices=slots.to(inputs["q"].device)))
                for idx in (0, 1):
                    assert_same(torch, outputs[idx].cpu(), reference[idx].cpu(), (name, idx, "slots"))
            elif name == "slots":
                assert_same(torch, outputs[1][4:].cpu(), inputs["initial_state"][4:].cpu(), "unused slots")
            for idx, tensor in enumerate(outputs):
                if tensor is None:
                    continue
                cpu = tensor.cpu().contiguous()
                if not torch.isfinite(cpu).all():
                    raise RuntimeError(f"{name} output {idx} is non-finite")
                results[name, idx] = cpu
    if args.dump:
        torch.save(results, args.dump)


def assert_same(torch, x, y, key):
    if (x.shape != y.shape or x.dtype != y.dtype
            or not torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))):
        raise AssertionError(f"Bitwise mismatch in {key}")


def check(device):
    import torch

    # The two new paths run by default. Enable the opt-in experiments separately
    # so a mismatch can be attributed to one change per operator and case.
    modes = {
        "base": ("0", "0"),
        "default": ("1", "0"),
        "experimental": ("1", "1"),
    }
    with tempfile.TemporaryDirectory() as tmp:
        for label, (enabled, experimental) in modes.items():
            path = Path(tmp) / f"{label}.pt"
            env = dict(os.environ, FLA_RKDA_V_SPLIT=enabled, FLA_KDA_DENSE_STATE=enabled,
                       FLA_RKDA_BATCH_NORM=experimental, FLA_KDA_TAIL_WU=experimental)
            subprocess.run([sys.executable, __file__, "--device", str(device), "--dump", str(path)],
                           env=env, check=True)
            result = torch.load(path, map_location="cpu", weights_only=True)
            if label == "base":
                base = result
                for case in CASES:
                    required = (0, 1) if case in DECODE else (0, 1, 3, 4)
                    if case in PREFILL or case == "dense_save":
                        required = tuple(range(11))
                    if any((case, idx) not in base for idx in required):
                        raise AssertionError(f"Missing output in {case}")
                continue
            if base.keys() != result.keys():
                raise AssertionError(f"{label} output slots changed")
            for key, x in base.items():
                assert_same(torch, x, result[key], (label, *key))
            print(f"{label}: bitwise match for {len(base)} tensors. Confirm tiling selection in device logs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", choices=CASES)
    mode.add_argument("--dump", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dump or args.profile:
        run_device(args)
    else:
        check(args.device)
