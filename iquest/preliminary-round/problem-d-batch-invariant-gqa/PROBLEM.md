# Problem D: Batch-invariant GQA

- **Contest**: `preliminary-round` · Problem D
- **URL**: https://competition.iquestlab.com/contests/preliminary-round/problems/batch-invariant-gqa-example-v1
- **Difficulty**: Expert
- **Contest base points**: 1000
- **Maximum points**: 1500
- **Equally scored cases**: 8
- **Target GPU**: NVIDIA H20 (`sm_90a`)

---

## 任务

在 H20 上实现 causal GQA forward。vLLM 的连续组批下，同一个请求可能单独执行，也可能与其他 prefill、decode 请求一起执行；较长的 prefill 还会被切成多轮，每轮只处理其中一段连续 query（chunked prefill）。本题要求：同一个逻辑 query 无论以哪种方式执行，`O` 与 `LSE` 都逐位一致；在满足一致性与数学精度的前提下，优化低并发下各种请求组合的性能。

---

## 输入与接口

所有张量位于同一 CUDA 设备，连续、row-major、packed varlen 布局，输入只读。head 维固定 `D=128`，Q/K/V 为 BF16，GQA 比例固定 `6:1`。性能用例使用 `Hq/Hkv=48/8`，正确性检查还包含 `6/1`。

| 输入 | shape | dtype | 含义 |
|---|---|---|---|
| `Q` | `[total_q, Hq, 128]` | BF16 | query |
| `K / V` | `[total_k, Hkv, 128]` | BF16 | 各请求的 KV |
| `cu_q / cu_k` | `[batch + 1]` | INT32 | 各请求起止偏移 |
| `q_pos` | `[total_q]` | INT32 | query 在所属请求中的绝对 token 位置 |
| `is_decode` | `[batch]` | INT32 | 调度器给出的请求阶段：`1=decode`，`0=prefill` |

规模约束：单请求 query 长度不超过 8192，KV 长度不超过 65536；`batch <= 7`、`total_q <= 8196`、`total_k <= 262144`。`cu_q`/`cu_k` 非递减，首项为 0，末项分别等于 `total_q`/`total_k`。空 KV 与负 `q_pos` 均为合法输入。

`is_decode` 给出每个请求的调度阶段：真正的 decode 为 1，prefill 的所有 chunk（包括单 token 尾段）为 0，因此阶段不能只凭 `seq_q=1` 推断。它是只读的提示信息，不改变 attention 的数学定义；实现可以按阶段选择不同的执行策略，但输出仍须满足全部一致性要求。同一逻辑 query 在所有一致性比较中保持相同阶段。

评测器预分配连续的 BF16 `o[total_q, Hq, 128]` 与 FP32 `lse[total_q, Hq]`，实现必须写满两路输出。入口签名：

```cpp
#include <cuda_bf16.h>
extern "C" void solution(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const int* cu_q, const int* cu_k, const int* q_pos, const int* is_decode,
    __nv_bfloat16* o, float* lse,
    int batch, int total_q, int total_k, int hq, int hkv, int d);
```

```python
def solution(q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
             batch: int, total_q: int, total_k: int,
             hq: int, hkv: int, d: int):
    # Write the supplied o and lse buffers.
    ...
```

---

## 计算定义

对 query 行 `t` 与 head `h`，设其所属请求的 KV 段长度为 `Lk`、`j` 为段内 key 下标，令 `g = h // 6`：

```text
visible = { j | 0 <= j < Lk, j <= q_pos[t] }
s[j] = dot(Q[t,h], K[j,g]) / sqrt(128)
O[t,h] = sum_j softmax(s)[j] * V[j,g]
LSE[t,h] = log(sum_j exp(s[j]))
```

LSE 使用自然对数。`q_pos` 是 query 在源请求中的绝对位置，与 packed 偏移无关；可见集为空时统一输出 `O=0`、`LSE=-inf`。本题不涉及 sink、dropout、backward、滑动窗口、paged KV 与 AppendKV。

---

## 逐位一致性与数学精度

- **逐位一致性**：评测器固定目标请求的 Q、可见 K/V 的原始位模式与逻辑顺序、绝对位置、scale 和 head 映射，只改变同伴请求的数量、prefill/decode 构成、请求顺序和 packed 偏移。此时每个逻辑 query 的 `O` 与 `LSE`，必须与同一实现单独执行完整源请求得到的对应行**逐字节相同**（区分 `+0/-0`，无 ULP 容差）。chunked prefill 的首段、中间段、尾段（含单 query 尾段）同样必须逐字节一致。
- **数学精度**（FP64 参考）：
  ```text
  abs(O - O_ref) <= 5e-3 + 2e-2 * abs(O_ref)
  abs(LSE - LSE_ref) <= 1e-3 + 1e-3 * abs(LSE_ref)
  ```
  另外检查输出形状、dtype、连续布局、O 为有限值、空行 LSE 的位置、重复执行结果一致，以及输入原始字节不被修改。

---

## 八个性能用例

均使用 `Hq/Hkv=48/8`、`D=128`，`batch < 8`：

| 名称 | 组批内容 | 官方 Baseline |
|---|---|---:|
| `decode_b2_k512` | `B=2`、各 `Q=1`、`KV=512` | `12.96 μs` |
| `decode_b1_k8192` | `B=1`、`Q=1`、`KV=8K` | `22.34 μs` |
| `decode_b1_k65536` | `B=1`、`Q=1`、`KV=64K` | `92.03 μs` |
| `decode_b4_varlen` | `B=4`、各 `Q=1`、`KV=4K/16K/32K/64K` | `155.73 μs` |
| `mixed_decode_prefill4096` | 同一条 `64K` decode + `Q=4096`、`KV=8K` chunked prefill | `2.79 ms` |
| `mixed_decode_dominant` | 上述四条不同 KV 长度的 decode + `Q=16`、`KV=512` 的 prefill 尾段 | `164.95 μs` |
| `prefill_b1_q8192` | `B=1`、`Q=KV=8192`；完整初始 prefill | `3.98 ms` |
| `prefill_b4_q2048` | `B=4`、各 `Q=2048`、`KV=8K` | `6.23 ms` |

另有八个正确性与一致性场景：请求换序、decode 的同伴变化、prefill 的同伴变化、空行与短序列（含 6/1 GQA）、不同 KV 长度、prefill 首段、prefill 中间段、prefill 尾段。

---

## 计时与计分

每个性能用例在预热后采集 100 个样本，取中位数作为实测耗时。每次采样前刷新 Q/K/V 的值并刷新 L2。

*(注：比赛总览与排行榜显示本题竞赛权重为 **Base 1000 / Max 1500**，8 个性能用例等权分配 `1000/8 = 125` 基础分、单用例上限 `187.5` 分；题面正文公式以 1500/2250 举例。)*

---

## 样例

Run 使用 `Lq=1`、`Lk=127`、`Hq/Hkv=6/1` 的随机 decode 样例，不计入成绩。手算例子：`batch=1`、`Hq=6`、`Hkv=1`、`D=128`，Q、K 全零，`cu_q=[0,2]`、`cu_k=[0,2]`、`q_pos=[-1,1]`、`V[0,0,:]=1`、`V[1,0,:]=3` -> 第 0 行 `O=0, LSE=-inf`；第 1 行 `O=2, LSE=ln(2) ≈ 0.69314718`。

---

## 参考实现

```python
import math
import torch


@torch.inference_mode()
def attention(q, k, v, cu_q, cu_k, q_pos, *, dtype=torch.float32):
    q_offsets, k_offsets = cu_q.cpu().tolist(), cu_k.cpu().tolist()
    positions = q_pos.cpu().tolist()
    total_q, hq, d = q.shape
    hkv = k.shape[1]
    group = hq // hkv
    output = torch.zeros((total_q, hq, d), dtype=dtype, device=q.device)
    lse = torch.full((total_q, hq), -math.inf, dtype=dtype, device=q.device)
    scale = 1.0 / math.sqrt(d)
    for b in range(len(q_offsets) - 1):
        k_start, k_end = k_offsets[b:b + 2]
        for row in range(q_offsets[b], q_offsets[b + 1]):
            visible = max(0, min(k_end - k_start, positions[row] + 1))
            if not visible:
                continue
            for head in range(hkv):
                heads = slice(head * group, (head + 1) * group)
                qq = q[row, heads].to(dtype).contiguous()
                kk = k[k_start:k_start + visible, head].to(dtype).contiguous()
                vv = v[k_start:k_start + visible, head].to(dtype).contiguous()
                scores = (qq @ kk.T) * scale
                output[row, heads] = scores.softmax(-1) @ vv
                lse[row, heads] = scores.logsumexp(-1)
    return output, lse


def forward(q, k, v, cu_q, cu_k, q_pos):
    output, lse = attention(q, k, v, cu_q, cu_k, q_pos)
    return output.bfloat16().contiguous(), lse.float().contiguous()


def solution(q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
             batch, total_q, total_k, hq, hkv, d):
    output, logs = forward(q, k, v, cu_q, cu_k, q_pos)
    o.copy_(output)
    lse.copy_(logs)
```
