import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def to_payload(t: torch.Tensor) -> dict:
    return {
        "shape": list(t.shape),
        "data": [float(v) for v in t.detach().cpu().numpy().reshape(-1)],
    }


def main() -> None:
    torch.manual_seed(12345)
    np.random.seed(12345)

    a = torch.tensor([[1.2, -0.5, 2.3], [0.7, 1.8, -1.1]], dtype=torch.float32)
    b_row = torch.tensor([0.5, -1.0, 0.25], dtype=torch.float32)
    b_col = torch.tensor([[2.0], [-0.5]], dtype=torch.float32)

    m1 = torch.randn(3, 4, dtype=torch.float32)
    m2 = torch.randn(4, 5, dtype=torch.float32)

    bm1 = torch.randn(2, 1, 3, 4, dtype=torch.float32)
    bm2 = torch.randn(1, 3, 4, 2, dtype=torch.float32)

    pos = torch.tensor([[0.5, 1.2, 3.4], [2.1, 0.8, 1.5]], dtype=torch.float32)
    act_in = torch.tensor([[-2.5, -0.5, 0.0, 0.7, 2.2], [1.1, -1.3, 0.3, -0.1, 3.0]], dtype=torch.float32)
    t3d = torch.randn(2, 3, 4, dtype=torch.float32)

    cases = {
        "broadcast_add": {"a": to_payload(a), "b": to_payload(b_row), "out": to_payload(a + b_row)},
        "broadcast_sub": {"a": to_payload(a), "b": to_payload(b_col), "out": to_payload(a - b_col)},
        "broadcast_mul": {"a": to_payload(a), "b": to_payload(b_row), "out": to_payload(a * b_row)},
        "broadcast_div": {"a": to_payload(a), "b": to_payload(b_col), "out": to_payload(a / b_col)},
        "reshape": {"x": to_payload(t3d), "target_shape": [3, 8], "out": to_payload(t3d.reshape(3, 8))},
        "transpose_2d": {"x": to_payload(m1), "out": to_payload(m1.t().contiguous())},
        "transpose_3d": {"x": to_payload(t3d), "dim0": 0, "dim1": 2, "out": to_payload(t3d.transpose(0, 2).contiguous())},
        "matmul_2d": {"a": to_payload(m1), "b": to_payload(m2), "out": to_payload(m1 @ m2)},
        "matmul_batched_broadcast": {"a": to_payload(bm1), "b": to_payload(bm2), "out": to_payload(bm1 @ bm2)},
        "sum_axis1_keepdim": {"x": to_payload(t3d), "out": to_payload(t3d.sum(dim=1, keepdim=True))},
        "mean_axis2_drop": {"x": to_payload(t3d), "out": to_payload(t3d.mean(dim=2, keepdim=False))},
        "var_axis1_unbiased": {"x": to_payload(t3d), "out": to_payload(t3d.var(dim=1, keepdim=True, unbiased=True))},
        "var_axis1_biased": {"x": to_payload(t3d), "out": to_payload(t3d.var(dim=1, keepdim=False, unbiased=False))},
        "exp": {"x": to_payload(act_in), "out": to_payload(torch.exp(act_in))},
        "ln": {"x": to_payload(pos), "out": to_payload(torch.log(pos))},
        "sqrt": {"x": to_payload(pos), "out": to_payload(torch.sqrt(pos))},
        "softmax_axis1": {"x": to_payload(act_in), "out": to_payload(F.softmax(act_in, dim=1))},
        "log_softmax_axis1": {"x": to_payload(act_in), "out": to_payload(F.log_softmax(act_in, dim=1))},
        "gelu_tanh": {"x": to_payload(act_in), "out": to_payload(F.gelu(act_in, approximate="tanh"))},
        "silu": {"x": to_payload(act_in), "out": to_payload(F.silu(act_in))},
    }

    out_path = Path(__file__).resolve().parents[1] / "fixtures" / "tensor_parity.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    print(f"Wrote {len(cases)} parity cases to {out_path}")


if __name__ == "__main__":
    main()
