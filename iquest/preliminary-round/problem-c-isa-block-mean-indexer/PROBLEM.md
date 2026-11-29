# Problem C: ISA Block-Mean Indexer：稀疏选择的打分与 Top-K

- **Contest**: `preliminary-round` · Problem C
- **URL**: https://competition.iquestlab.com/contests/preliminary-round/problems/isa-block-mean-indexer-v1
- **Difficulty**: Expert
- **Contest base points**: 1500
- **Maximum points**: 2250
- **Equally scored cases**: 4
- **Target GPU**: NVIDIA H20 (`sm_90a`)

---

## 背景与任务

目标 GPU：H20。本题考察完整的 indexer 计算与选择流程。

Indexer-based Sparse Attention（ISA）是一类长上下文稀疏 attention 结构：一个轻量的 Indexer 先对历史位置打分，为每个 query 选出 top-k 个该读的 KV 位置；主 attention 再用自己的 Q/K/V 只在选中的位置上计算输出。

本题只考察 Indexer，不涉及主 attention。稀疏粒度为 Block Mean（按块均值打分）；选择结果为 shared top-k：每个 query 只产生一份 token 选择列表，供主 attention 的所有 head 共用。

给定若干新 token 的 hidden states，以及这些 token 之前已缓存的原始 indexer key，为每个 query 计算它应当选中的 token id 列表。

"原始"指 norm 和 RoPE 之前的 indexer key。这是必须的：块均值要在归一化之前做，所以缓存里不能存归一化后的 key。

---

## 符号

| 符号 | 含义 | 取值 |
|---|---|---|
| `B` | batch 中的序列数 | 见用例 |
| `Tq` | 每条序列的新 token 数（即 query 数） | 见用例 |
| `Tc` | 每条序列已缓存的 token 数 | 见用例 |
| `E` | hidden size | 3072 |
| `H` | indexer head 数 | 8 |
| `D` | indexer head dim | 128 |
| `Bk` | 逻辑选择块大小 | 4 |
| `K` | top-k 预算（token 槽位数） | 2176 |

本题所有序列等长，KV 连续存放（不分页）。`K / Bk = 544`：每个 query 固定保留最近 32 个可见块，再从这段后缀之外按分数选择最多 512 个块。

---

## 计算流程

1. **投影**：对新 token 的 hidden states `x`（`[Tq, E]`）：
   ```text
   iq     = x @ Wq^T   →  [Tq, H, D]
   ik_new = x @ Wk^T   →  [Tq, D]      # 每个 token 只有一个 indexer key，不分 head
   ik     = concat(cached_ik, ik_new)  →  [Tc+Tq, D]    # 原始，未 norm 未 RoPE
   ```
2. **Query 侧**：query `i` 的绝对位置是 `p = Tc + i`，它可见的 key 范围是 `[0, p]`：
   ```text
   iq = partial_rope(rmsnorm(iq, q_norm_w), p)
   ```
3. **块均值与 Key 侧**：逻辑块 `n` 覆盖 token `[n·Bk, n·Bk + Bk)`。对 query `i`：
   ```text
   end  = min(n·Bk + Bk, p + 1)
   cnt  = max(end - n·Bk, 1)
   mean = (Σ_{t=n·Bk}^{end-1} ik[t]) / cnt       # FP32 累加
   mean = bf16(mean)                             # 除法后强制回舍一次 BF16
   key  = partial_rope(rmsnorm(mean, k_norm_w), n·Bk)
   ```
4. **打分**：
   ```text
   score[i][n] = (Σ_h relu(iq[i,h] · key_n)) · D^(-1/2)
   score[i][n] = -inf    若 n·Bk > p            # 该块尚不可见
   ```
   各 head 权重固定为 1，不含逐 head 加权投影，也不额外乘 `H^(-1/2)`；保留上式中的 `D^(-1/2)`。
5. **Top-k 选择与展开**：top-k 在块粒度进行，每个 query 的块预算为 `K / Bk = 544`：最近 32 个可见块构成固定后缀，其余 512 个名额由分数竞争产生。先确定固定后缀：
   ```text
   visible_blocks = floor(p / Bk) + 1
   suffix_start   = max(0, visible_blocks - 32)
   forced_blocks  = [suffix_start, visible_blocks)
   competitive    = [0, suffix_start)
   ```
   `forced_blocks` 全部必选；再对 `competitive` 中的块按 `score[i][n]` 取 `top-min(512, suffix_start)`，同分时块索引小的优先。固定后缀不占用这 512 个竞争名额，不会与竞争块重复。可见块不超过 544 个时全选。

   每个选中的块展开为可见 token：块 `n` 贡献 `[n·Bk, min(n·Bk+Bk, p+1))`。最后按 token id 升序排列，不足 `K` 个用 `-1` 补齐。

### 固定常量

```text
rope_dim    = D × 0.5 = 64           # partial RoPE，只旋转前 64 维，其余原样保留
rope_base   = 1e4                     # 与主 attention 的 RoPE 相互独立
norm_eps    = 1e-5                    # q_norm 与 k_norm 共用
fixed_suffix_blocks = 32              # 必选的最近可见块数
```

- **RMSNorm**：`x · rsqrt(mean(x²) + eps) · weight`，方差在 FP32 下计算。
- **Partial RoPE**：设 `inv_freq[j] = rope_base^(-2j/rope_dim)`，`j = 0..rope_dim/2-1`；`freqs = outer(pos, inv_freq)`，`emb = cat(freqs, freqs)`；对前 `rope_dim` 维做 `x·cos(emb) + rotate_half(x)·sin(emb)`，其中 `rotate_half(x) = cat(-x[half:], x[:half])`、`half = rope_dim/2`；第 `rope_dim` 维之后的通道不旋转、原样拼回。
- **三处容易写错的地方**：
  1. 块均值是按 query 因果截断的。含 `p` 的那个块只平均可见部分，所以它的 key 依赖于 `i`；而更早的块与 query 无关。
  2. 均值在 FP32 除法后要回舍一次 BF16。
  3. Key 的 RoPE 用块起点位置 `n·Bk`，不是 token 位置；Query 的 RoPE 用它自己的绝对位置 `p`。

---

## 接口

```cpp
#include <cuda_runtime.h>
#include <cuda_bf16.h>

extern "C" void solution(
    const __nv_bfloat16* hidden_new,   // [B, Tq, E]
    const __nv_bfloat16* cached_ik,    // [B, Tc, D]   原始 indexer key
    const __nv_bfloat16* w_q,          // [H*D, E]
    const __nv_bfloat16* w_k,          // [D, E]
    const __nv_bfloat16* q_norm_w,     // [D]
    const __nv_bfloat16* k_norm_w,     // [D]
    int* out,                          // [B, Tq, K]
    int batch, int t_q, int t_c, int hidden, int n_heads, int head_dim,
    int block_size, int topk);
```

```python
def solution(hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w, out,
             batch: int, t_q: int, t_c: int, hidden: int, n_heads: int,
             head_dim: int, block_size: int, topk: int):
    ...
```

| 张量 | 形状 | dtype |
|---|---|---|
| `hidden_new` | `[B, Tq, 3072]` | BF16 |
| `cached_ik` | `[B, Tc, 128]` | BF16 |
| `w_q / w_k` | `[1024, 3072] / [128, 3072]` | BF16 |
| `q_norm_w / k_norm_w` | `[128]` | BF16 |
| `out` | `[B, Tq, 2176]` | INT32 |

---

## 正确性

评测器的规范参考将输入 BF16 的实际值提升到 FP32，投影、RMSNorm、RoPE、点积及 head 求和均在 FP32 下计算，关闭 TF32 和 autocast。唯一强制的低精度中间回舍是步骤 3 的块均值：FP32 均值转 BF16（round-to-nearest-even）后再提升为 FP32。

判定分三步：
1. **结构检查**：`out` 每行按 token id 严格升序，`-1` 只出现在尾部；所有非 `-1` 的 id 落在 `[0, p]` 内；id 恰好构成若干完整的可见块；不同块个数等于 `min(544, floor(p/Bk) + 1)`；最近 `min(32, floor(p/Bk) + 1)` 个可见块全部出现。
2. **块集合比对**：由 id 反推出块集合，与参考的块集合完全一致则通过。
3. **截断带豁免**：若存在差异，则对称差中的每个块 `n` 必须满足：
   ```text
   |score[n] - score_cutoff| <= 1e-2 + 1e-2 * max|score_visible|
   ```
   若该 query 所有可见块的参考分数完全相同，必须与参考集合完全一致，不使用容差带豁免。

---

## 性能用例

| 用例 | B | Tq | Tc | 场景 | 官方 Baseline |
|---|---:|---:|---:|---|---:|
| `prefill_8k` | 1 | 8192 | 0 | 整段 prefill，`seq_kv = 8k` | `400.72 μs` |
| `prefill_chunk_8k_32k` | 1 | 8192 | 24576 | chunked prefill，`seq_kv = 32k`，偏移 `24k` | `1.05 ms` |
| `decode_b8_16k` | 8 | 8 | 16384 | 低并发 decode，每序列 8 个 query（多 token 预测） | `42.56 μs` |
| `decode_b32_128k` | 32 | 8 | 131072 | 长上下文 decode，每序列 8 个 query（多 token 预测） | `404.51 μs` |

另有不计时的正确性检查：非 4 对齐的历史长度、544 块总预算边界、固定后缀必选、全同分行（零分与非零同分），以及带符号的 norm 权重。

---

## 计时与计分

每个性能用例在预热后采集 100 个 GPU 时间样本，取中位数作为实测耗时。

*(注：比赛总览与排行榜显示本题竞赛权重为 **Base 1500 / Max 2250**，4 个性能用例等权分配 `1500/4 = 375` 基础分、单用例上限 `562.5` 分；题面正文公式以 1000/1500 举例。)*

---

## 样例

Run 使用 `B=1`、`Tq=3`、`Tc=5` 的随机样例，不计入成绩。三个 query 的绝对位置分别为 5、6、7，可见块均不超过 544 个，按规则全选：输出三行分别为 `0..5`、`0..6`、`0..7` 的连续 token id，随后用 `-1` 补齐到 2176。

---

## 参考实现

```python
import torch


def rms_norm(x, weight, eps=1e-5):
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + eps) * weight


def partial_rope(x, position, rope_dim=64, base=1e4):
    j = torch.arange(0, rope_dim, 2, dtype=torch.float32)
    inv_freq = 1.0 / base ** (j / rope_dim)
    freqs = position * inv_freq
    emb = torch.cat((freqs, freqs))
    half = rope_dim // 2
    rotary, rest = x[..., :rope_dim], x[..., rope_dim:]
    rotated = torch.cat((-rotary[..., half:], rotary[..., :half]), dim=-1)
    return torch.cat((rotary * emb.cos() + rotated * emb.sin(), rest), dim=-1)


@torch.inference_mode()
def indexer_one(hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w,
                block_size=4, topk=2176, n_suffix=32, n_competitive=512):
    hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w = (
        t.float() for t in (hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w))
    head_dim = w_k.shape[0]
    n_heads = w_q.shape[0] // head_dim
    t_q = hidden_new.shape[0]
    t_c = cached_ik.shape[0]

    ik = torch.cat((cached_ik, hidden_new @ w_k.T))                # 原始 key，未 norm 未 RoPE
    iq_all = (hidden_new @ w_q.T).view(t_q, n_heads, head_dim)
    out = torch.full((t_q, topk), -1, dtype=torch.int32)
    for i in range(t_q):
        p = t_c + i                                                # query 的绝对位置
        iq = partial_rope(rms_norm(iq_all[i], q_norm_w), p)        # [H, D]
        num_blocks = p // block_size + 1                           # 可见块数
        scores = torch.empty(num_blocks)
        for n in range(num_blocks):
            start = n * block_size
            end = min(start + block_size, p + 1)                   # 含 p 的块按因果截断
            mean = ik[start:end].mean(dim=0)                       # FP32 累加
            mean = mean.bfloat16().float()                         # 除法后回舍一次 BF16
            key = partial_rope(rms_norm(mean, k_norm_w), start)    # 位置用块起点
            scores[n] = (iq @ key).relu().sum() * head_dim ** -0.5
        suffix_start = max(0, num_blocks - n_suffix)
        order = sorted(range(suffix_start), key=lambda n: (-scores[n], n))
        chosen = sorted(order[:n_competitive] + list(range(suffix_start, num_blocks)))
        ids = [t for n in chosen
               for t in range(n * block_size, min(n * block_size + block_size, p + 1))]
        out[i, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return out


def solution(hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w, out,
             batch, t_q, t_c, hidden, n_heads, head_dim, block_size, topk):
    for b in range(batch):
        out[b] = indexer_one(hidden_new[b], cached_ik[b], w_q, w_k,
                             q_norm_w, k_norm_w, block_size, topk)
```
