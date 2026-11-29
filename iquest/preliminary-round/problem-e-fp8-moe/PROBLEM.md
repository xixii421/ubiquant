# Problem E: FP8 MoE 正反向加速

- **Contest**: `preliminary-round` · Problem E
- **URL**: https://competition.iquestlab.com/contests/preliminary-round/problems/fp8-moe-training-example-v1
- **Difficulty**: Expert
- **Contest base points**: 1500
- **Maximum points**: 2250
- **Equally scored cases**: 4
- **Target GPU**: NVIDIA H20 (`sm_90a`)

---

## 任务与规模配置

在 H20 上实现 routed expert MLP 的完整正向与反向，用 blockwise FP8 加速其中的 GEMM。输入与输出为 BF16（权重梯度为 FP32），精度以 FP32 数学参考判定。

本题的计算范围为 DeepEP dispatch 之后、combine 之前：输入是本 rank 收到的 token 行，输出是按路由概率加权的本地结果及其全部梯度。通信、router/top-k、attention 与 dense 投影、optimizer 均不在本题范围内。

题目规模由训练并行配置推导，固定为 `seq=8192`、`micro_batch=1`、`TP/SP=2`、`EP=16`、`ETP=1`、`router_topk=12`。本 rank 的路由行数 `R = seq * mbs / TP * topk = 49152`，路由大致均匀但非严格均匀。

| 尺寸组 | `E_local` | M（每专家行数） | H | F | `x` | `w1` | `w2` |
|---|---:|---:|---:|---:|---|---|---|
| A | 32 | ~1536 | 1536 | 1536 | `[49152, 1536]` | `[32, 3072, 1536]` | `[32, 1536, 1536]` |
| B | 48 | ~1024 | 3072 | 2560 | `[49152, 3072]` | `[48, 5120, 3072]` | `[48, 3072, 2560]` |

---

## 输入与输出

所有张量位于同一 CUDA 设备、contiguous；输入只读，且与输出互不别名。评测器预分配五路输出，实现必须写满，返回新张量不能代替写回。尺寸标量为 INT32。接口固定 `k=1`：`indice == -1` 的行是容量 padding，集中在尾部；有效行数等于 `tokens_per_expert` 之和，可能小于 `R`。

| 名称 | Shape | dtype | 说明 |
|---|---|---|---|
| `x` | `[R, H]` | BF16 | dispatch 后的 token 行，expert-major 排列 |
| `indice` | `[R, 1]` | INT32 | 本地专家号，`-1` 表示无效 slot |
| `probs` | `[R, 1]` | FP32 | 与 route-slot 对齐的路由概率 |
| `tokens_per_expert` | `[E_local]` | INT32 | 每个本地专家的有效路由数 |
| `w1` | `[E, 2F, H]` | BF16 | gate/up 逐行交替（SonicMoE 布局）：第 `2j` 行为 gate、第 `2j+1` 行为 up |
| `w2` | `[E, H, F]` | BF16 | FC2 权重 |
| `dy` | `[R, H]` | BF16 | 上游梯度 |
| `dw1_prev / dw2_prev` | 同 `w1/w2` | FP32 | 旧权重梯度，只读 |
| `y`（输出） | `[R, H]` | BF16 | 正向输出 |
| `dx`（输出） | `[R, H]` | BF16 | 输入梯度 |
| `dprobs`（输出） | `[R, 1]` | FP32 | 路由概率梯度 |
| `dw1 / dw2`（输出） | 同 `w1/w2` | FP32 | 等于对应 `prev` 加本次梯度 |

```cpp
#include <cuda_bf16.h>
extern "C" void solution(
    const __nv_bfloat16* x, const int* indice, const float* probs,
    const int* tokens_per_expert,
    const __nv_bfloat16* w1, const __nv_bfloat16* w2, const __nv_bfloat16* dy,
    const float* dw1_prev, const float* dw2_prev,
    __nv_bfloat16* y, __nv_bfloat16* dx, float* dprobs, float* dw1, float* dw2,
    int r, int h, int f, int e, int k);
```

```python
def solution(x, indice, probs, tokens_per_expert, w1, w2, dy, dw1_prev, dw2_prev,
             y, dx, dprobs, dw1, dw2,
             r: int, h: int, f: int, e: int, k: int):
    # Write the five preallocated outputs; dw1/dw2 accumulate onto dw*_prev.
    ...
```

---

## 计算流程

### 正向
对每个专家 `e` 及其行集合 `rows(e)`：
```text
pre        = x[rows] @ w1[e].T              # [M, 2F]
gate, up   = pre[:, 0::2], pre[:, 1::2]     # 交替行 -> 交替列
a          = situglu(gate, up)              # [M, F]
z          = a @ w2[e].T                    # [M, H]
y[r]       = probs[r] * z[r]                # 每行按其 route 概率缩放
```
SiTU-GLU（`beta1 = beta2 = 10.0`，FP32 计算）：
```text
situglu(g, u) = (beta1 * tanh(g / beta1) * sigmoid(g)) * (beta2 * tanh(u / beta2))
```

### 反向（给定 `dy [R, H]`）
```text
dprobs[r] = sum_h( dy[r,h] * z[r,h] )            # FP32
dz        = probs * dy
da        = dz @ w2[e]                            # [M, F]
w2.main_grad[e] += dz.T @ a                       # FP32 累加
dgate, dup = dsitu(gate, up, da)                  # FP32 逐元素
dpre      = interleave(dgate, dup)                # [M, 2F]，与 w1 同为交替列
dx[rows]  = dpre @ w1[e]                          # [M, H]
w1.main_grad[e] += dpre.T @ x[rows]               # FP32 累加
```

无效行（`indice == -1`）不参与任何计算，其 `dprobs` 及对应行的 `y/dx` 必须严格为零。`R=0` 时 `y/dx/dprobs` 为空张量，`dw1/dw2` 仍为权重形状，必须逐元素等于传入的 `prev`。

---

## 量化要求

FP8 仅用于六个 GEMM 的操作数：正向 FC1/FC2，反向两个 dgrad、两个 wgrad。其余计算（SiTU-GLU 内部、路由概率乘法、`dprobs` 归约、wgrad 向 FP32 `main_grad` 的累加）一律不得降到 FP8。

- 格式 `E4M3FN`；激活与梯度沿归约轴按每行连续 `1×128` 分块，权重按 `128×128` 分块。
- 每块一个 FP32 scale：`scale = max(absmax(block), 1e-4) / 448`，量化值为 `FP8(block / scale)`。
- GEMM 以 FP32 累加并还原 scale；正向中间结果存 BF16。
- 量化块的逻辑粒度上限为 128：激活与梯度允许细分为 `1×B`（`B<=128`）的连续分块，权重块的两个轴均不得超过 128。禁止 256-block、跨多个 128 段共用 scale 或 per-tensor / per-row 整 K 缩放。
- 两个 wgrad GEMM 的两个操作数均按激活处理：沿归约维 `K=M` 用 `1×128` 分块，行序取每个专家在输入中的原始行序并在专家边界重新开始分块。

---

## 性能用例与校验用例

| 用例 | R | E | H | F | 路由分布 | 官方 Baseline |
|---|---:|---:|---:|---:|---|---:|
| `train-A-uniform` | 49152 | 32 | 1536 | 1536 | 各专家等概率抽样，实际行数不相等 | `7.77 ms` |
| `train-A-hot` | 49152 | 32 | 1536 | 1536 | 前 4 个专家抽样权重为其余的 6 倍 | `7.69 ms` |
| `train-B-uniform` | 49152 | 48 | 3072 | 2560 | 各专家等概率抽样，实际行数不相等 | `25.43 ms` |
| `train-B-hot` | 49152 | 48 | 3072 | 2560 | 前 4 个专家抽样权重为其余的 6 倍 | `25.36 ms` |

不计时校验用例：
- 基础校验：`check-A-padding`、`check-empty`、`check-situ-precision`、`check-small`
- 六个量化粒度用例（`H=F=1536, E=32`）：`check-fp8-x-channels`、`check-fp8-a-channels`、`check-fp8-dz-channels`、`check-fp8-dpre-channels`（`R=1024`），`check-fp8-wgrad-x-rows`、`check-fp8-wgrad-a-rows`（`R=8192`）。

---

## 精度门槛与计分

五路输出各自满足：
```text
relative_l2        = ||out - ref||_2 / ||ref||_2   <= L
max_normalized_abs = max|out - ref| / RMS(ref)     <= M
```
- 普通用例：`L = 0.12`, `M = 1.3`
- 量化粒度用例：`L = 0.12`, `M = 3.0`
- `check-situ-precision`：`y (8e-3, 0.05)`、`dx (4e-2, 2.0)`、`dprobs (5e-3, 0.5)`、`dw1 (5e-3, 1.0)`、`dw2 (5e-3, 1.0)`。

*(注：比赛总览与排行榜显示本题竞赛权重为 **Base 1500 / Max 2250**，4 个性能用例等权分配 `1500/4 = 375` 基础分、单用例上限 `562.5` 分；评测时限为 10 分钟。)*

---

## 参考实现与 Blockwise FP8 示例

```python
import torch
import torch.nn.functional as F

BETA1 = BETA2 = 10.0


def situglu(gate, up):
    return (BETA1 * torch.tanh(gate / BETA1) * torch.sigmoid(gate)) * (
        BETA2 * torch.tanh(up / BETA2)
    )


def dsitu(gate, up, dout):
    tg, tu = torch.tanh(gate / BETA1), torch.tanh(up / BETA2)
    s = torch.sigmoid(gate)
    dgate = dout * (BETA2 * tu) * ((1 - tg * tg) * s + BETA1 * tg * s * (1 - s))
    dup = dout * (BETA1 * tg * s) * (1 - tu * tu)
    return dgate, dup


@torch.inference_mode()
def reference(x, indice, probs, w1, w2, dy, dw1_prev, dw2_prev):
    r, h = x.shape
    e_local = w1.shape[0]
    y = torch.zeros((r, h), dtype=torch.float32, device=x.device)
    dx = torch.zeros((r, h), dtype=torch.float32, device=x.device)
    dprobs = torch.zeros_like(probs, dtype=torch.float32)
    dw1 = dw1_prev.clone()
    dw2 = dw2_prev.clone()
    for expert in range(e_local):
        token, slot = torch.where(indice == expert)
        if token.numel() == 0:
            continue
        xe = x.index_select(0, token).float()
        pre = xe @ w1[expert].float().T
        gate, up = pre[:, 0::2], pre[:, 1::2]
        a = situglu(gate, up)
        z = a @ w2[expert].float().T
        p = probs[token, slot]
        y.index_add_(0, token, z * p[:, None])
        dye = dy.index_select(0, token).float()
        dprobs.index_put_((token, slot), (dye * z).sum(dim=-1), accumulate=True)
        dz = dye * p[:, None]
        da = dz @ w2[expert].float()
        dw2[expert] += dz.T @ a
        dgate, dup = dsitu(gate, up, da)
        dpre = torch.empty_like(pre)
        dpre[:, 0::2], dpre[:, 1::2] = dgate, dup
        dx.index_add_(0, token, dpre @ w1[expert].float())
        dw1[expert] += dpre.T @ xe
    return y.bfloat16(), dx.bfloat16(), dprobs, dw1, dw2


def quantize_dequantize(x, block_rows):
    rows, cols = x.shape
    pad_rows = (-rows) % block_rows
    pad_cols = (-cols) % 128
    padded = F.pad(x.float(), (0, pad_cols, 0, pad_rows))
    blocks = padded.reshape(
        (rows + pad_rows) // block_rows, block_rows, (cols + pad_cols) // 128, 128
    )
    scale = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-4) / 448.0
    fp8 = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    dequantized = (fp8.float() * scale).reshape(padded.shape)
    return dequantized[:rows, :cols]


def fp8_gemm_example(lhs, rhs, *, rhs_block_rows=1):
    lhs_fp32 = quantize_dequantize(lhs, 1)
    rhs_fp32 = quantize_dequantize(rhs, rhs_block_rows)
    return lhs_fp32 @ rhs_fp32.T


@torch.inference_mode()
def solution_fp8_example(x, indice, probs, tokens_per_expert, w1, w2, dy, dw1_prev, dw2_prev,
                         y, dx, dprobs, dw1, dw2, r, h, f, e, k):
    y.zero_()
    dx.zero_()
    dprobs.zero_()
    dw1.copy_(dw1_prev)
    dw2.copy_(dw2_prev)

    offsets = [0] + tokens_per_expert.cpu().cumsum(dim=0).tolist()
    for expert, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        rows = slice(start, end)
        xe, p = x[rows], probs[rows]

        pre = fp8_gemm_example(xe, w1[expert], rhs_block_rows=128).bfloat16()
        gate, up = pre[:, 0::2].float(), pre[:, 1::2].float()
        tg, tu = torch.tanh(gate / 10.0), torch.tanh(up / 10.0)
        s = gate.sigmoid()
        gate_act, up_act = 10.0 * tg * s, 10.0 * tu
        a = (gate_act * up_act).bfloat16()
        z = fp8_gemm_example(a, w2[expert], rhs_block_rows=128).bfloat16().float()
        y[rows].copy_(z * p)

        dye = dy[rows].float()
        dprobs[rows].copy_((dye * z).sum(dim=1, keepdim=True))
        dz = (dye * p).bfloat16()
        da = fp8_gemm_example(dz, w2[expert].T, rhs_block_rows=128).bfloat16().float()
        dw2[expert].add_(fp8_gemm_example(dz.T, a.T))

        dgate = da * up_act * ((1 - tg.square()) * s + gate_act * (1 - s))
        dup = da * gate_act * (1 - tu.square())
        dpre = torch.stack((dgate, dup), dim=-1).flatten(1).bfloat16()
        dx[rows].copy_(fp8_gemm_example(dpre, w1[expert].T, rhs_block_rows=128))
        dw1[expert].add_(fp8_gemm_example(dpre.T, xe.T))
```
