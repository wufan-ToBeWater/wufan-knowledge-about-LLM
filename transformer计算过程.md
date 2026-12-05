下面是一份可直接复制到文档中的总结，覆盖两个问题：**Transformer 如何一次性计算所有输入 token**，以及 **decode 阶段只有一个 token 时如何计算**。内容按“先讲原理、再讲形状、最后对比”的顺序组织，尽量详细且易懂。

---

# Transformer 并行计算与 Decode 单 Token 计算总结

## 0. 符号约定

为避免混淆，先统一符号：

- $n$：输入序列的 token 数，也就是序列长度。
- $d_{\text{model}}$：模型隐藏维度，即每个 token 向量的长度。
- $h$：注意力头数。
- $d_k$：**每个注意力头里 Query/Key 向量的维度**，不是 token 数，也不是模型总维度。
- $d_v$：每个注意力头里 Value 向量的维度，通常 $d_v=d_k$。
- 标准多头注意力中：  
$$
  d_k=d_v=\frac{d_{\text{model}}}{h}
$$
- $t$：decode 阶段当前缓存中的 token 总数，包含历史 token 和新来的 1 个 token。

可以记成一句话：

> **行代表 token，列代表特征维度。**  
> $n$ 决定有多少行，$d_k$ 决定 Q/K 每行有多长。

---

# 一、Transformer 是怎么一次性把所有输入 token 计算完的

## 1. 核心思想：把逐 token 递推换成矩阵批量运算

RNN 必须按时间步逐个 token 计算，因为后一个 token 依赖前一个 token 的隐藏状态。Transformer 不一样：

- token 之间没有天然的串行递推依赖；
- 每个 token 的 Q、K、V 都用同一组权重矩阵计算；
- 所有 token 可以拼成一个矩阵，用矩阵乘法一次算完；
- token 之间的依赖关系由注意力矩阵一次性表达。

所以 Transformer 的“一次性算完所有输入 token”，指的是：

> **在每一层内部，对所有 token 位置并行计算；不是把所有层也同时算完。层与层之间仍然是串行的。**

第 $l$ 层的输出是第 $l+1$ 层的输入，因此层间必须按顺序算；但每一层内部，$n$ 个 token 是一起算的。

---

## 2. 第 1 步：线性投影，一次性得到所有 token 的 Q、K、V

输入矩阵：

$$
X\in\mathbb{R}^{n\times d_{\text{model}}}
$$

每一行是一个 token 的向量。例如 $n=4$ 个 token，每个 token 是 8 维，则 $X$ 是 $4\times 8$。

三个可学习权重矩阵：

$$
W_Q\in\mathbb{R}^{d_{\text{model}}\times d_k}
$$

$$
W_K\in\mathbb{R}^{d_{\text{model}}\times d_k}
$$

$$
W_V\in\mathbb{R}^{d_{\text{model}}\times d_v}
$$

计算：

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

形状变化：

$$
(n\times d_{\text{model}})\times(d_{\text{model}}\times d_k)\rightarrow(n\times d_k)
$$

所以：

$$
Q,K\in\mathbb{R}^{n\times d_k},\quad V\in\mathbb{R}^{n\times d_v}
$$

关键点：

- 一次矩阵乘法就同时算出所有 $n$ 个 token 的 Q、K、V；
- 第 $i$ 行就是第 $i$ 个 token 的 query/key/value；
- 不需要写 for 循环逐个 token 算；
- $d_k$ 是每个 token 的 Q/K 向量长度，也是后面点积的维度，和 $n$ 无关。

---

## 3. 第 2 步：用 $QK^\top$ 一次性算出所有 token 对之间的注意力分数

先看 $K^\top$：

$$
K\in\mathbb{R}^{n\times d_k}\Rightarrow K^\top\in\mathbb{R}^{d_k\times n}
$$

于是：

$$
QK^\top\in\mathbb{R}^{n\times n}
$$

形状变化：

$$
(n\times d_k)\times(d_k\times n)\rightarrow(n\times n)
$$

这个 $n\times n$ 矩阵的第 $(i,j)$ 个元素是：

$$
(QK^\top)_{ij}=q_i\cdot k_j
$$

也就是第 $i$ 个 token 的 query 和第 $j$ 个 token 的 key 的点积。

**一次矩阵乘法得到全部 $n^2$ 个 token 对的关系分数**，这是“一次性算完所有 token”的核心。

然后除以 $\sqrt{d_k}$：

$$
S=\frac{QK^\top}{\sqrt{d_k}}\in\mathbb{R}^{n\times n}
$$

再按行做 softmax：

$$
A=\operatorname{softmax}(S)\in\mathbb{R}^{n\times n}
$$

第 $i$ 行表示第 $i$ 个 token 对所有 $n$ 个 token 的注意力权重，行和为 1。

### 为什么要除以 $\sqrt{d_k}$

点积：

$$
q_i\cdot k_j=\sum_{r=1}^{d_k}q_{i,r}k_{j,r}
$$

是 $d_k$ 个乘积之和。如果每个分量独立、均值 0、方差 1，则点积方差约为 $d_k$。$d_k$ 越大，点积数值越容易变大；送进 softmax 后容易接近 one-hot，softmax 饱和，梯度变小，训练不稳定。除以 $\sqrt{d_k}$ 可以把方差拉回大约 1，使 softmax 处于更平滑的区域。

注意：**这里的 $d_k$ 是每个头的 Q/K 维度，不是序列长度 $n$。**

### 因果 mask

解码器训练时，会在 softmax 前把 $S$ 的上三角，也就是未来位置，设成 $-\infty$。这样 softmax 后未来位置的权重为 0。但矩阵仍然是 $n\times n$，仍然是整块并行计算，只是遮住了不该看的位置。

---

## 4. 第 3 步：用注意力权重对 V 加权求和，一次性得到所有位置的输出

现在有：

$$
A\in\mathbb{R}^{n\times n},\quad V\in\mathbb{R}^{n\times d_v}
$$

计算：

$$
O=AV\in\mathbb{R}^{n\times d_v}
$$

形状变化：

$$
(n\times n)\times(n\times d_v)\rightarrow(n\times d_v)
$$

第 $i$ 行是：

$$
o_i=\sum_{j=1}^{n}A_{ij}v_j
$$

也就是第 $i$ 个 token 根据它对所有 token 的注意力权重，把所有 token 的 value 加权求和。

**所有 $n$ 个位置的输出一次性算完**，因为这是一次矩阵乘法，不是逐 token 循环。

---

## 5. 多头版本：$d_k$ 和形状怎么变

实际 Transformer 用多头注意力。设头数 $h$，每个头有：

$$
d_k=d_v=\frac{d_{\text{model}}}{h}
$$

每个头 $r$ 有自己的投影矩阵：

$$
W_Q^{(r)},W_K^{(r)}\in\mathbb{R}^{d_{\text{model}}\times d_k}
$$

$$
W_V^{(r)}\in\mathbb{R}^{d_{\text{model}}\times d_v}
$$

对每个头：

$$
Q^{(r)}=XW_Q^{(r)}\in\mathbb{R}^{n\times d_k}
$$

$$
K^{(r)}=XW_K^{(r)}\in\mathbb{R}^{n\times d_k}
$$

$$
V^{(r)}=XW_V^{(r)}\in\mathbb{R}^{n\times d_v}
$$

$$
A^{(r)}=\operatorname{softmax}\left(\frac{Q^{(r)}K^{(r)\top}}{\sqrt{d_k}}\right)\in\mathbb{R}^{n\times n}
$$

$$
O^{(r)}=A^{(r)}V^{(r)}\in\mathbb{R}^{n\times d_v}
$$

然后把 $h$ 个头的输出按最后一维拼接：

$$
O=\operatorname{Concat}(O^{(1)},\dots,O^{(h)})\in\mathbb{R}^{n\times(h\cdot d_v)}
$$

因为：

$$
h\cdot d_v=d_{\text{model}}
$$

所以：

$$
O\in\mathbb{R}^{n\times d_{\text{model}}}
$$

最后再乘输出投影：

$$
Y=OW_O,\quad W_O\in\mathbb{R}^{d_{\text{model}}\times d_{\text{model}}}
$$

得到：

$$
Y\in\mathbb{R}^{n\times d_{\text{model}}}
$$

形状回到和输入 $X$ 一致，便于残差连接。

关键点：

- $d_k$ 是“每个头”的 Q/K 维度，不是整个模型的维度；
- 例如 $d_{\text{model}}=512$，$h=8$，则 $d_k=64$；
- 每个头的注意力矩阵仍然是 $n\times n$，但 Q/K/V 每行只有 64 维；
- 8 个头各自算一套 $n\times n$ 注意力，最后拼回 512 维。

---

## 6. FFN、残差、LayerNorm 也是逐位置并行

多头注意力输出后，还要经过：

- 输出投影；
- 残差连接；
- LayerNorm；
- FFN；
- 再做残差和 LayerNorm。

FFN 对每个 token 独立应用同一组权重，等价于对 $n\times d_{\text{model}}$ 矩阵做矩阵乘法。残差和 LayerNorm 也是按 token 或按行操作。这些都不需要 token 间串行等待。

位置编码或 RoPE 等机制会在输入或注意力中注入位置信息，使模型在并行计算的同时仍能区分先后顺序。

---

## 7. 单头 shape 链总结

$$
X:(n,d_{\text{model}})
$$

$$
\downarrow
$$

$$
Q,K:(n,d_k),\quad V:(n,d_v)
$$

$$
\downarrow
$$

$$
QK^\top:(n,n)
$$

$$
\downarrow
$$

$$
A:(n,n)
$$

$$
\downarrow
$$

$$
O=AV:(n,d_v)
$$

多头则是每个头重复这条链，最后拼接成 $(n,d_{\text{model}})$。

---

## 8. 数字例子

设 $n=4$，$d_{\text{model}}=8$，单头，$d_k=d_v=8$。

1. $X$：$4\times 8$
2. $W_Q,W_K,W_V$：$8\times 8$
3. $Q,K,V$：$4\times 8$
4. $QK^\top$：$(4\times 8)\times(8\times 4)=4\times 4$
5. softmax 后 $A$：$4\times 4$
6. $AV$：$(4\times 4)\times(4\times 8)=4\times 8$
7. 输出 $O$：$4\times 8$

如果是多头，设 $h=2$，则 $d_k=d_v=4$：

1. 每个头 $Q^{(r)},K^{(r)}$：$4\times 4$
2. 每个头 $Q^{(r)}K^{(r)\top}$：$(4\times 4)\times(4\times 4)=4\times 4$
3. 每个头 $A^{(r)}$：$4\times 4$
4. 每个头 $O^{(r)}=A^{(r)}V^{(r)}$：$(4\times 4)\times(4\times 4)=4\times 4$
5. 两个头拼接：$4\times 8$
6. 输出投影后：$4\times 8$

---

## 9. 这一部分的一句话总结

> **Transformer 把“逐 token 递推”换成了“整段序列的矩阵运算”：用一次线性投影得到所有 token 的 Q、K、V，用 $QK^\top$ 一次得到所有 token 对的注意力分数，用 $AV$ 一次得到所有位置的新表示。层与层之间仍然串行，但每一层内部所有 token 高度并行，这正是 GPU 擅长的计算模式。**

---

# 二、Decode 阶段只有一个 token 时怎么计算

## 1. Decode 和 Prefill 的根本区别

自回归生成分两个阶段：

- **Prefill 阶段**：一次性处理整个 prompt，所有输入 token 一起算，注意力矩阵是 $n\times n$。
- **Decode 阶段**：每次只输入上一个生成的 token，Query 只有 1 行，Key/Value 是缓存中所有历史 token 的拼接。

decode 阶段每一步只输入**一个 token**，不是整段序列。

核心机制是 **KV Cache**：

> 历史 token 的 K、V 已经算过并缓存起来，decode 时直接复用，不重新计算。只算新 token 的 Q、K、V，然后把新的 K、V 追加进缓存。

---

## 2. Decode 单步的设定

- $d_{\text{model}}$：隐藏维度
- $d_k=d_v=d_{\text{model}}/h$：每个头的 Q/K/V 维度
- $t$：当前缓存中的 token 总数，包含历史 $t-1$ 个和新来的 1 个
- 新 token 的输入向量：

$$
x_{\text{new}}\in\mathbb{R}^{1\times d_{\text{model}}}
$$

只有一行。

---

## 3. 第 1 步：只算新 token 的 q、k、v

$$
q_{\text{new}}=x_{\text{new}}W_Q\in\mathbb{R}^{1\times d_k}
$$

$$
k_{\text{new}}=x_{\text{new}}W_K\in\mathbb{R}^{1\times d_k}
$$

$$
v_{\text{new}}=x_{\text{new}}W_V\in\mathbb{R}^{1\times d_v}
$$

形状变化：

$$
(1\times d_{\text{model}})\times(d_{\text{model}}\times d_k)\rightarrow(1\times d_k)
$$

注意：

- 不是把整段序列再乘一遍；
- 只乘这一个新 token；
- 这是 decode 阶段计算量远小于 prefill 的原因。

---

## 4. 第 2 步：把新 k、v 追加进 KV Cache

缓存里原本存着历史 token 的 K、V：

$$
K_{\text{cache}}\in\mathbb{R}^{(t-1)\times d_k}
$$

$$
V_{\text{cache}}\in\mathbb{R}^{(t-1)\times d_v}
$$

追加新 token 后：

$$
K_{\text{all}}=\begin{bmatrix}K_{\text{cache}}\\k_{\text{new}}\end{bmatrix}\in\mathbb{R}^{t\times d_k}
$$

$$
V_{\text{all}}=\begin{bmatrix}V_{\text{cache}}\\v_{\text{new}}\end{bmatrix}\in\mathbb{R}^{t\times d_v}
$$

关键点：

> 历史 token 的 k、v 直接复用，不重新投影。这是 decode 能逐步推进而不爆算力的关键。

---

## 5. 第 3 步：用 1 行的 q 和 t 行的 K 算注意力分数

$$
q_{\text{new}}\in\mathbb{R}^{1\times d_k}
$$

$$
K_{\text{all}}^\top\in\mathbb{R}^{d_k\times t}
$$

所以：

$$
q_{\text{new}}K_{\text{all}}^\top\in\mathbb{R}^{1\times t}
$$

形状变化：

$$
(1\times d_k)\times(d_k\times t)\rightarrow(1\times t)
$$

这个 $1\times t$ 向量的第 $j$ 个元素是：

$$
q_{\text{new}}\cdot k_j
$$

即新 token 对第 $j$ 个历史 token，含自己的注意力原始分数。

**只有 1 行，不是 $n\times n$。** 这是 decode 和 prefill 在形状上的根本区别。

然后除以 $\sqrt{d_k}$，softmax 按这一行归一化：

$$
a_{\text{new}}=\operatorname{softmax}\left(\frac{q_{\text{new}}K_{\text{all}}^\top}{\sqrt{d_k}}\right)\in\mathbb{R}^{1\times t}
$$

decode 阶段**不需要因果 mask**：新 token 只能看到缓存中的过去 token 和自己，天然满足因果性，不存在“看到未来”的问题。

---

## 6. 第 4 步：用 1 行的注意力权重对 t 行的 V 加权求和

$$
a_{\text{new}}\in\mathbb{R}^{1\times t}
$$

$$
V_{\text{all}}\in\mathbb{R}^{t\times d_v}
$$

$$
o_{\text{new}}=a_{\text{new}}V_{\text{all}}\in\mathbb{R}^{1\times d_v}
$$

形状变化：

$$
(1\times t)\times(t\times d_v)\rightarrow(1\times d_v)
$$

展开就是：

$$
o_{\text{new}}=\sum_{j=1}^{t}a_{\text{new},j}\,v_j
$$

得到的是**这一个新 token** 聚合了全部历史上下文后的表示。只有 1 行输出，不是 $n$ 行。

---

## 7. 第 5 步：后续 FFN、残差、LayerNorm

这些也是对**这一个 token** 做：

$$
o_{\text{new}}\in\mathbb{R}^{1\times d_v}
\rightarrow\text{输出投影}\rightarrow\mathbb{R}^{1\times d_{\text{model}}}
$$

然后过 FFN、残差、LayerNorm，形状始终是 $1\times d_{\text{model}}$。

最后接 LM head 得到词表上的 logits，采样出下一个 token，再进入下一轮 decode。

---

## 8. 多头版本

每个头独立做上面的过程：

$$
q_{\text{new}}^{(r)}\in\mathbb{R}^{1\times d_k}
$$

$$
K_{\text{all}}^{(r)}\in\mathbb{R}^{t\times d_k}
$$

$$
V_{\text{all}}^{(r)}\in\mathbb{R}^{t\times d_v}
$$

$$
a_{\text{new}}^{(r)}\in\mathbb{R}^{1\times t}
$$

$$
o_{\text{new}}^{(r)}\in\mathbb{R}^{1\times d_v}
$$

$h$ 个头拼接：

$$
o_{\text{new}}=\operatorname{Concat}(o_{\text{new}}^{(1)},\dots,o_{\text{new}}^{(h)})\in\mathbb{R}^{1\times d_{\text{model}}}
$$

每个头都缓存自己的 $K^{(r)},V^{(r)}$，形状为 $(t,d_k)$，拼起来就是 $(t,d_{\text{model}})$。

KV Cache 的总大小约为：

$$
2\times L\times t\times d_{\text{model}}
$$

其中：

- 2 表示 K 和 V；
- $L$ 是层数；
- $t$ 是当前缓存 token 数；
- $d_{\text{model}}$ 是隐藏维度。

实际还要乘以数据类型字节数。

---

## 9. Batch 版本

如果一次 decode 多条序列，batch 大小为 $B$：

- 新 token 输入：$B\times 1\times d_{\text{model}}$
- $q_{\text{new}}$：$B\times 1\times d_k$
- $K_{\text{all}}$：$B\times t\times d_k$
- 注意力分数：$B\times 1\times t$
- 输出：$B\times 1\times d_v$

每条序列有自己的 KV Cache，长度可以不同，用 padding/mask 处理。

---

## 10. Decode 数字例子

设 $d_{\text{model}}=8$，单头，$d_k=d_v=8$。已经生成了 3 个 token，缓存里 $t-1=3$ 行。现在来第 4 个 token。

1. $x_{\text{new}}$：$1\times 8$
2. $q_{\text{new}},k_{\text{new}},v_{\text{new}}$：各 $1\times 8$
3. 追加后 $K_{\text{all}},V_{\text{all}}$：$4\times 8$
4. $q_{\text{new}}K_{\text{all}}^\top$：$(1\times 8)\times(8\times 4)=1\times 4$
5. softmax 后 $a_{\text{new}}$：$1\times 4$
6. $a_{\text{new}}V_{\text{all}}$：$(1\times 4)\times(4\times 8)=1\times 8$
7. 输出 $o_{\text{new}}$：$1\times 8$

整个过程只算了一个新 token 的投影、一次 $1\times 4$ 点积、一次 $1\times 4$ 加权求和。历史 3 个 token 的 K、V 直接从缓存读，不重算。

---

## 11. 这一部分的一句话总结

> **Decode 阶段每次只输入 1 个 token，Query 只有 1 行；它和 KV Cache 里 $t$ 行的 Key 做点积得到 $1\times t$ 的注意力分数，softmax 后对 $t$ 行的 Value 加权求和得到 $1\times d_v$ 的输出。历史 token 的 K、V 复用缓存，不重新计算；注意力矩阵从 prefill 的 $n\times n$ 变成 decode 的 $1\times t$，这就是自回归生成能逐步推进的计算形态。**

---

# 三、Prefill 与 Decode 对比表

| 项目 | Prefill | Decode（单步） |
|---|---|---|
| 输入 token 数 | $n$，整个 prompt | 1，上一个生成的 token |
| Q 形状 | $n\times d_k$ | $1\times d_k$ |
| K/V 来源 | 全部新算 | 历史缓存 + 新算 1 行 |
| K/V 形状 | $n\times d_k$ | $t\times d_k$ |
| 注意力分数 | $n\times n$ | $1\times t$ |
| 是否需要因果 mask | 需要，遮未来 | 不需要，天然因果 |
| 输出形状 | $n\times d_v$ | $1\times d_v$ |
| 计算量级 | $O(n^2 d)$ | $O(t d)$ |

---

# 四、整体一句话总结

> **Transformer 在 prefill 或训练阶段，把整段序列拼成矩阵，用 $QK^\top$ 一次算出所有 token 对的注意力，用 $AV$ 一次更新所有位置，因此所有输入 token 在每一层内是并行计算的；而在 decode 阶段，每次只来 1 个新 token，Query 只有 1 行，它和 KV Cache 中 $t$ 行的历史 Key 做点积得到 $1\times t$ 的注意力分数，再对 $t$ 行 Value 加权求和，历史 K/V 不重算。前者是“整段并行”，后者是“单 token 增量计算 + KV Cache 复用”。**

---

# 输出投影（Attention Output Projection）是怎么计算的

这里说的“输出投影”指多头注意力最后那个 $W_O$：把各头拼接后的输出映射回 $d_{\text{model}}$ 维，得到注意力层的最终输出。

## 0. 符号约定

沿用前面的符号：

- $n$：token 数（prefill 时是整段长度；decode 时是 1）。
- $d_{\text{model}}$：模型隐藏维度。
- $h$：注意力头数。
- $d_k=d_v=d_{\text{model}}/h$：每个头的 Q/K/V 维度。
- $t$：decode 阶段缓存中的 token 总数。

先记住一句话：

> **输出投影不改变 token 数，只把“各头拼接后的特征”混合并映射回 $d_{\text{model}}$ 维；每个 token 独立做，token 之间不交互。**

---

## 1. 它接在哪一步之后

多头注意力每个头算完后，得到 $h$ 个输出：

$$
O^{(r)}=A^{(r)}V^{(r)}\in\mathbb{R}^{n\times d_v},\quad r=1,\dots,h
$$

把它们按最后一维拼接：

$$
O=\operatorname{Concat}(O^{(1)},\dots,O^{(h)})\in\mathbb{R}^{n\times(h d_v)}
$$

因为 $h d_v=d_{\text{model}}$，所以：

$$
O\in\mathbb{R}^{n\times d_{\text{model}}}
$$

注意：拼接后的 $O$ 虽然形状已经是 $n\times d_{\text{model}}$，但它只是把各头结果“并排摆好”，各头之间还没有混合。输出投影就是做这个混合的。

---

## 2. 输出投影的矩阵和形状

可学习权重矩阵：

$$
W_O\in\mathbb{R}^{(h d_v)\times d_{\text{model}}}
$$

也就是：

$$
W_O\in\mathbb{R}^{d_{\text{model}}\times d_{\text{model}}}
$$

计算：

$$
Y=OW_O
$$

形状变化：

$$
(n\times d_{\text{model}})\times(d_{\text{model}}\times d_{\text{model}})\rightarrow(n\times d_{\text{model}})
$$

所以：

$$
Y\in\mathbb{R}^{n\times d_{\text{model}}}
$$

关键点：

- 输出投影是**一次矩阵乘法**，所有 $n$ 个 token 同时算；
- 输入行数 $n$ 不变，输出行数还是 $n$；
- 特征维度从 $h d_v$ 变回 $d_{\text{model}}$（数值上通常相等，但语义上是从“多头拼接空间”回到“模型隐藏空间”）；
- 每个 token 的输出只由它自己的拼接向量决定，**不同 token 之间没有交互**。

---

## 3. 逐行看：第 $i$ 个 token 的输出是什么

$O$ 的第 $i$ 行是第 $i$ 个 token 的拼接向量：

$$
o_i=\operatorname{Concat}(o_i^{(1)},\dots,o_i^{(h)})\in\mathbb{R}^{1\times d_{\text{model}}}
$$

输出投影后：

$$
y_i=o_iW_O\in\mathbb{R}^{1\times d_{\text{model}}}
$$

展开就是：

$$
y_i=\sum_{j=1}^{d_{\text{model}}}o_{i,j}\,W_O[j,:]
$$

也就是用第 $i$ 个 token 的拼接向量，对 $W_O$ 的每一行做加权求和，得到一个新的 $d_{\text{model}}$ 维向量。

**每个 token 都是同样操作，互不依赖，所以可以整矩阵并行。**

---

## 4. 按头分块看：输出投影到底在“混合”什么

这是理解 $W_O$ 最关键的一步。把 $W_O$ 按行切成 $h$ 块，每块对应一个头：

$$
W_O=\begin{bmatrix}
W_O^{(1)}\\
W_O^{(2)}\\
\vdots\\
W_O^{(h)}
\end{bmatrix},
\quad W_O^{(r)}\in\mathbb{R}^{d_v\times d_{\text{model}}}
$$

于是：

$$
Y=OW_O=\sum_{r=1}^{h}O^{(r)}W_O^{(r)}
$$

形状上：

$$
O^{(r)}W_O^{(r)}:(n\times d_v)\times(d_v\times d_{\text{model}})\rightarrow(n\times d_{\text{model}})
$$

然后 $h$ 个 $(n\times d_{\text{model}})$ 矩阵相加。

这说明：

> **输出投影 = 每个头先各自映射到 $d_{\text{model}}$ 空间，再把 $h$ 个头的结果相加。**

所以 $W_O$ 有两个作用：

1. **跨头混合**：让模型学习每个头对最终表示的贡献权重，而不是简单拼接；
2. **维度映射**：把每个头的 $d_v$ 维输出映射到 $d_{\text{model}}$ 维空间，使各头结果可以在同一空间相加。

如果 $W_O$ 是简单拼接后的恒等映射，各头就只是并列摆放，模型无法学习“哪个头该起多大作用”。$W_O$ 提供了这个可学习加权。

---

## 5. Prefill 阶段：所有 token 一次算完

Prefill 时 $n$ 是整段 prompt 长度。输出投影就是：

$$
O\in\mathbb{R}^{n\times d_{\text{model}}}
$$

$$
W_O\in\mathbb{R}^{d_{\text{model}}\times d_{\text{model}}}
$$

$$
Y=OW_O\in\mathbb{R}^{n\times d_{\text{model}}}
$$

一次矩阵乘法，$n$ 行同时算完。每一行对应一个 token，行与行之间没有依赖。

按头分块写：

$$
Y=\sum_{r=1}^{h}O^{(r)}W_O^{(r)}
$$

每个 $O^{(r)}$ 是 $n\times d_v$，每个 $W_O^{(r)}$ 是 $d_v\times d_{\text{model}}$，$h$ 个结果相加。

---

## 6. Decode 阶段：只有 1 行

Decode 时新 token 只有 1 个，各头输出拼接后：

$$
o_{\text{new}}\in\mathbb{R}^{1\times d_{\text{model}}}
$$

输出投影：

$$
y_{\text{new}}=o_{\text{new}}W_O\in\mathbb{R}^{1\times d_{\text{model}}}
$$

形状变化：

$$
(1\times d_{\text{model}})\times(d_{\text{model}}\times d_{\text{model}})\rightarrow(1\times d_{\text{model}})
$$

按头分块：

$$
y_{\text{new}}=\sum_{r=1}^{h}o_{\text{new}}^{(r)}W_O^{(r)}
$$

其中：

$$
o_{\text{new}}^{(r)}\in\mathbb{R}^{1\times d_v},\quad W_O^{(r)}\in\mathbb{R}^{d_v\times d_{\text{model}}}
$$

每个头贡献一个 $1\times d_{\text{model}}$ 向量，$h$ 个相加。

关键点：

- 输出投影**不需要 KV Cache**。它不涉及历史 token，只对当前 token 的拼接向量做一次线性变换；
- 计算量很小：一次 $1\times d_{\text{model}}$ 乘 $d_{\text{model}}\times d_{\text{model}}$；
- 和历史 token 没有任何交互，历史信息已经在注意力那一步被聚合进 $o_{\text{new}}$ 了。

---

## 7. 为什么输出投影不改变 token 数

矩阵乘法 $OW_O$ 中：

- $O$ 的行是 token，列是特征；
- $W_O$ 是特征到特征的变换；
- 右乘 $W_O$ 只混合**列**，也就是特征维度，不改变**行**，也就是 token 数。

所以输入 $n$ 行，输出还是 $n$ 行；decode 输入 1 行，输出还是 1 行。

---

## 8. 数字例子

### Prefill 例子

设 $n=4$，$d_{\text{model}}=8$，$h=2$，$d_v=4$。

1. 两个头输出：$O^{(1)},O^{(2)}$ 各 $4\times 4$
2. 拼接：$O$ 为 $4\times 8$
3. $W_O$：$8\times 8$
4. $Y=OW_O$：$(4\times 8)\times(8\times 8)=4\times 8$

按头分块：

- $W_O^{(1)},W_O^{(2)}$ 各 $4\times 8$
- $O^{(1)}W_O^{(1)}$：$(4\times 4)\times(4\times 8)=4\times 8$
- $O^{(2)}W_O^{(2)}$：$(4\times 4)\times(4\times 8)=4\times 8$
- 两者相加：$4\times 8$

### Decode 例子

已经生成 3 个 token，现在来第 4 个。

1. 两个头输出：$o_{\text{new}}^{(1)},o_{\text{new}}^{(2)}$ 各 $1\times 4$
2. 拼接：$o_{\text{new}}$ 为 $1\times 8$
3. $W_O$：$8\times 8$
4. $y_{\text{new}}=o_{\text{new}}W_O$：$(1\times 8)\times(8\times 8)=1\times 8$

按头分块：

- $o_{\text{new}}^{(1)}W_O^{(1)}$：$(1\times 4)\times(4\times 8)=1\times 8$
- $o_{\text{new}}^{(2)}W_O^{(2)}$：$(1\times 4)\times(4\times 8)=1\times 8$
- 两者相加：$1\times 8$

---

## 9. 输出投影之后接什么

得到 $Y\in\mathbb{R}^{n\times d_{\text{model}}}$，也就是 decode 时 $1\times d_{\text{model}}$ 后，通常接：

1. 残差连接：$X+Y$，形状仍是 $n\times d_{\text{model}}$；
2. LayerNorm；
3. FFN；
4. 再做残差和 LayerNorm。

这些也都是逐 token 操作，不改变 token 数。

---

## 10. 和 LM head 的区别

“输出投影”这个词有时也指最后把隐藏状态映射到词表的 **LM head**。两者不要混淆：

| | Attention 输出投影 $W_O$ | LM head $W_{\text{lm}}$ |
|---|---|---|
| 位置 | 每个注意力层内部 | 整个模型最后 |
| 输入 | 多头拼接输出 $O$ | 最后一层隐藏状态 |
| 权重形状 | $d_{\text{model}}\times d_{\text{model}}$ | $d_{\text{model}}\times V$，$V$ 是词表大小 |
| 输出形状 | $n\times d_{\text{model}}$，decode 为 $1\times d_{\text{model}}$ | $n\times V$，decode 为 $1\times V$ |
| 作用 | 混合各头、映射回隐藏空间 | 得到每个词表 token 的 logits |
| 是否改变 token 数 | 不改变 | 不改变 |
| decode 时 | 每层都做一次，只对 1 行 | 最后做一次，只对 1 行 |

LM head 的计算也是同样的矩阵乘法：

$$
\text{logits}=YW_{\text{lm}}
$$

prefill 时：

$$
(n\times d_{\text{model}})\times(d_{\text{model}}\times V)\rightarrow(n\times V)
$$

decode 时：

$$
(1\times d_{\text{model}})\times(d_{\text{model}}\times V)\rightarrow(1\times V)
$$

然后对 $1\times V$ 的 logits 做 softmax/采样，得到下一个 token。

---

## 11. 一句话总结

> **输出投影 $W_O$ 接在多头的 Concat 之后，用一次矩阵乘法 $Y=OW_O$ 把所有 token 的拼接向量映射回 $d_{\text{model}}$ 维；按头分块看，它就是 $Y=\sum_r O^{(r)}W_O^{(r)}$，即每个头先各自映射到 $d_{\text{model}}$ 空间再相加，实现跨头混合。Prefill 时一次算完 $n$ 行，decode 时只算 $1$ 行；它不改变 token 数，不需要 KV Cache，token 之间也不交互。**

---

# 残差连接（Residual Connection）计算过程总结

## 0. 符号约定

- $n$：token 数（prefill 时是整段长度；decode 时是 1）。
- $d_{\text{model}}$：模型隐藏维度。
- $X$：某个子层的输入，形状 $n\times d_{\text{model}}$，decode 时为 $1\times d_{\text{model}}$。
- $\operatorname{SubLayer}(X)$：该子层的输出，例如多头注意力或 FFN 的输出，形状同样是 $n\times d_{\text{model}}$。

先记住一句话：

> **残差连接就是把子层的输入和子层的输出逐元素相加：$X+\operatorname{SubLayer}(X)$。它不改变形状，不混合 token，也不混合特征维度，只是把两条形状相同的张量按位置加起来。**

---

## 1. 它接在哪一步

Transformer 的一个基本块通常长这样（以 Pre-LN 为例）：

$$
X' = X + \operatorname{MultiHeadAttention}(\operatorname{LayerNorm}(X))
$$

$$
X'' = X' + \operatorname{FFN}(\operatorname{LayerNorm}(X'))
$$

也就是说，**每个子层（注意力和 FFN）后面都跟一个残差连接**。残差连接的两个操作数是：

- 子层的输入 $X$；
- 子层的输出 $\operatorname{SubLayer}(X)$。

两者形状必须完全一致，才能逐元素相加。标准 Transformer 里子层输入输出都是 $d_{\text{model}}$ 维，所以可以直接加；如果维度不一致，需要额外投影，但标准结构不需要。

---

## 2. 核心计算：逐元素相加

设：

$$
X\in\mathbb{R}^{n\times d_{\text{model}}}
$$

$$
Y=\operatorname{SubLayer}(X)\in\mathbb{R}^{n\times d_{\text{model}}}
$$

残差连接：

$$
Z=X+Y\in\mathbb{R}^{n\times d_{\text{model}}}
$$

逐元素写：

$$
Z_{i,j}=X_{i,j}+Y_{i,j}
$$

其中：

- $i$ 是 token 下标，$i=1,\dots,n$；
- $j$ 是特征维度下标，$j=1,\dots,d_{\text{model}}$。

关键点：

- **不是矩阵乘法**，没有 $W$，没有求和约简；
- 第 $i$ 个 token 的第 $j$ 维，只和同一个 token 的同一维相加；
- 不同 token 之间不交互；
- 不同特征维度之间不交互；
- 形状完全不变：输入 $n\times d_{\text{model}}$，输出还是 $n\times d_{\text{model}}$。

---

## 3. 形状变化

$$
X:(n,d_{\text{model}})
$$

$$
Y:(n,d_{\text{model}})
$$

$$
\downarrow
$$

$$
Z=X+Y:(n,d_{\text{model}})
$$

decode 时：

$$
x_{\text{new}}:(1,d_{\text{model}})
$$

$$
y_{\text{new}}:(1,d_{\text{model}})
$$

$$
\downarrow
$$

$$
z_{\text{new}}=x_{\text{new}}+y_{\text{new}}:(1,d_{\text{model}})
$$

**行数不变，列数不变。** 这是残差连接和线性层、注意力最直观的区别：它不改变任何维度。

---

## 4. 逐行看：第 $i$ 个 token 发生了什么

第 $i$ 个 token 的子层输入：

$$
x_i\in\mathbb{R}^{1\times d_{\text{model}}}
$$

子层输出：

$$
y_i\in\mathbb{R}^{1\times d_{\text{model}}}
$$

残差连接：

$$
z_i=x_i+y_i\in\mathbb{R}^{1\times d_{\text{model}}}
$$

展开：

$$
z_{i,j}=x_{i,j}+y_{i,j},\quad j=1,\dots,d_{\text{model}}
$$

第 $i$ 个 token 的残差连接**只用到它自己的 $x_i$ 和 $y_i$**，和其他 token 的输入输出无关。所以 $n$ 个 token 可以完全并行地各自相加。

---

## 5. Prefill 阶段：所有 token 一次加完

Prefill 时 $n$ 是整段 prompt 长度。子层输入 $X$ 和子层输出 $Y$ 都是 $n\times d_{\text{model}}$。

$$
Z=X+Y
$$

这是一次逐元素加法，$n\times d_{\text{model}}$ 个元素同时加。每一行对应一个 token，行与行之间没有依赖。

用矩阵写法就是：

$$
Z=\begin{bmatrix}
x_1+y_1\\
x_2+y_2\\
\vdots\\
x_n+y_n
\end{bmatrix}
\in\mathbb{R}^{n\times d_{\text{model}}}
$$

每一行独立，所以 GPU 上可以整块并行。

---

## 6. Decode 阶段：只有 1 行

Decode 时新 token 只有 1 个。它的子层输入是：

$$
x_{\text{new}}\in\mathbb{R}^{1\times d_{\text{model}}}
$$

子层输出是：

$$
y_{\text{new}}\in\mathbb{R}^{1\times d_{\text{model}}}
$$

残差连接：

$$
z_{\text{new}}=x_{\text{new}}+y_{\text{new}}\in\mathbb{R}^{1\times d_{\text{model}}}
$$

就是两个 $1\times d_{\text{model}}$ 向量逐元素相加。

关键点：

- 残差连接**不需要 KV Cache**；
- 不涉及历史 token；
- 只对当前这 1 个 token 的输入和输出相加；
- 计算量就是 $d_{\text{model}}$ 次加法，非常小。

历史信息已经在注意力子层里被聚合进 $y_{\text{new}}$ 了；残差连接只是把“子层输入”和“子层输出”相加，不额外访问历史。

---

## 7. 和 LayerNorm 的顺序：Pre-LN 与 Post-LN

残差连接通常和 LayerNorm 一起出现，顺序有两种常见写法。

### Post-LN（原始 Transformer）

$$
Z=\operatorname{LayerNorm}(X+\operatorname{SubLayer}(X))
$$

先残差相加，再做 LayerNorm。

### Pre-LN（现在更常见）

$$
Z=X+\operatorname{SubLayer}(\operatorname{LayerNorm}(X))
$$

先对子层输入做 LayerNorm，再进子层，最后残差相加。残差连接本身仍然是 $X+\operatorname{SubLayer}(\cdots)$，只是子层的输入先被归一化了。

无论哪种，**残差连接这一步都是“形状相同的两个张量逐元素相加”**，不改变形状，不混合 token。

---

## 8. 为什么需要残差连接

从计算角度看，残差连接提供了一条“恒等路径”：

$$
Z=X+Y
$$

- 如果子层学到的东西暂时没用，$Y$ 可以接近 0，$Z\approx X$，信息可以直接传过去；
- 反向传播时，梯度可以通过恒等路径直接回传，不必完全穿过子层的非线性变换，缓解深层网络的梯度消失；
- 让网络更容易学习“在原有表示上做增量修改”，而不是每层都从头重建表示。

这些是训练层面的好处；计算层面它始终只是逐元素加法。

---

## 9. 数字例子

### Prefill 例子

设 $n=4$，$d_{\text{model}}=8$。

1. 子层输入 $X$：$4\times 8$
2. 子层输出 $Y$：$4\times 8$
3. 残差连接 $Z=X+Y$：$4\times 8$

逐元素：

$$
Z_{1,1}=X_{1,1}+Y_{1,1}
$$

$$
Z_{1,2}=X_{1,2}+Y_{1,2}
$$

……

$$
Z_{4,8}=X_{4,8}+Y_{4,8}
$$

共 $4\times 8=32$ 次加法，没有乘法，没有跨 token 求和。

### Decode 例子

已经生成 3 个 token，现在来第 4 个。

1. 新 token 子层输入 $x_{\text{new}}$：$1\times 8$
2. 新 token 子层输出 $y_{\text{new}}$：$1\times 8$
3. 残差连接 $z_{\text{new}}=x_{\text{new}}+y_{\text{new}}$：$1\times 8$

就是 8 次逐元素加法。历史 3 个 token 不参与这一步。

---

## 10. 残差连接之后接什么

得到 $Z\in\mathbb{R}^{n\times d_{\text{model}}}$，decode 时 $1\times d_{\text{model}}$ 后，通常接：

- Post-LN：接 LayerNorm；
- Pre-LN：直接进入下一个子层，下一个子层入口再 LayerNorm；
- 然后是 FFN 或下一层注意力。

这些后续操作也都是逐 token 的，不改变 token 数。

---

## 11. 和其他步骤的对比

| 操作 | 是否矩阵乘法 | 是否混合 token | 是否混合特征维度 | 是否改变形状 | decode 是否用 KV Cache |
|---|---|---|---|---|---|
| 线性投影 $XW$ | 是 | 否 | 是 | 列数可能变 | 否 |
| 注意力 $QK^\top$ | 是 | 是（token 两两交互） | 是（点积） | 变成 $n\times n$ | 用（读历史 K/V） |
| 输出投影 $OW_O$ | 是 | 否 | 是（跨头混合） | 列数回到 $d_{\text{model}}$ | 否 |
| 残差连接 $X+Y$ | 否 | 否 | 否（逐元素） | 不变 | 否 |
| LayerNorm | 否 | 否 | 是（按 token 归一化） | 不变 | 否 |

残差连接是表里唯一“既不混合 token、也不混合特征维度、还不改变形状”的操作。

---

## 12. 一句话总结

> **残差连接就是把子层输入和子层输出逐元素相加：$Z=X+\operatorname{SubLayer}(X)$。它不做矩阵乘法，不混合 token，不混合特征维度，形状始终保持 $n\times d_{\text{model}}$；prefill 时 $n$ 行同时加，decode 时只对当前 1 行加，不需要 KV Cache。它的作用是提供一条恒等路径，让信息和梯度可以直接流过子层。**

---

# 附：Attention 和 FFN 的残差连接确认

## 1. Attention 的残差连接

标准写法（Pre-LN，现在最常见）：

$$
X' = X + \operatorname{Attention}(\operatorname{LayerNorm}(X))
$$

这里：

- $X$：进入这个注意力子层之前的张量，形状 $n\times d_{\text{model}}$；
- $\operatorname{LayerNorm}(X)$：先归一化，再送进 attention；
- $\operatorname{Attention}(\cdots)$：多头注意力算出的输出 $Y$，形状同样是 $n\times d_{\text{model}}$；
- 残差连接：$X + Y$，逐元素相加。

所以准确说法是：

> **残差连接把“子层入口的 $X$”和“子层出口的 $Y$”按元素相加。**  
> 不是把“经过 LayerNorm 后的那个输入”和 $Y$ 相加。

如果“输入到 attention 的 X”指的是**子层入口的原始 $X$**，那是对的；如果指的是**已经过 LayerNorm 的输入**，那就不对——残差连接跨过的是整个子层，包括它内部的 LayerNorm 和注意力计算。

Post-LN 写法是：

$$
X' = \operatorname{LayerNorm}(X + \operatorname{Attention}(X))
$$

这里 attention 直接吃 $X$，残差仍然是 $X + \operatorname{Attention}(X)$，只是加完之后才做 LayerNorm。无论 Pre-LN 还是 Post-LN，**残差加的都是子层入口的 $X$ 和子层出口的 $Y$**。

---

## 2. FFN 的残差连接

完全同样的结构。Pre-LN 下：

$$
X'' = X' + \operatorname{FFN}(\operatorname{LayerNorm}(X'))
$$

这里：

- $X'$：进入 FFN 子层之前的张量；
- $\operatorname{FFN}(\operatorname{LayerNorm}(X'))$：FFN 的输出 $Y'$；
- 残差连接：$X' + Y'$，逐元素相加。

所以 FFN 也是一样的：

> **把 FFN 子层的输入 $X'$ 和 FFN 子层的输出 $Y'$ 按元素相加。**

Post-LN 下则是：

$$
X'' = \operatorname{LayerNorm}(X' + \operatorname{FFN}(X'))
$$

残差仍然是 $X' + \operatorname{FFN}(X')$。

---

## 3. 共同点

Attention 和 FFN 的残差连接在计算上完全同构：

| | Attention 子层 | FFN 子层 |
|---|---|---|
| 子层输入 | $X$ | $X'$ |
| 子层输出 | $Y=\operatorname{Attention}(\cdots)$ | $Y'=\operatorname{FFN}(\cdots)$ |
| 残差连接 | $X+Y$ | $X'+Y'$ |
| 形状 | 都是 $n\times d_{\text{model}}$ | 都是 $n\times d_{\text{model}}$ |
| 运算 | 逐元素相加 | 逐元素相加 |
| 是否混合 token | 否 | 否 |
| 是否改变形状 | 否 | 否 |

decode 时 $n=1$，就是两个 $1\times d_{\text{model}}$ 向量逐元素相加。

---

## 4. 一句话确认

> **是的：Attention 的残差连接是把“进入该子层之前的 $X$”和“Attention 算出的 $Y$”逐元素相加；FFN 的残差连接是把“进入 FFN 之前的 $X'$”和“FFN 算出的 $Y'$”逐元素相加。两者结构相同，形状不变，都是 $d_{\text{model}}$ 维逐元素加法。唯一要注意的是：Pre-LN 下子层内部会先对输入做 LayerNorm，但残差加的是 LayerNorm 之前的那个子层入口张量，不是归一化后的版本。**

---

# LayerNorm（层归一化）是怎么计算的

## 0. 符号约定

沿用前面的符号：

- $n$：token 数（prefill 时是整段长度；decode 时是 1）。
- $d_{\text{model}}$：模型隐藏维度，也就是每个 token 向量的长度。
- $X\in\mathbb{R}^{n\times d_{\text{model}}}$：LayerNorm 的输入，第 $i$ 行是第 $i$ 个 token 的向量。
- $x_i\in\mathbb{R}^{1\times d_{\text{model}}}$：第 $i$ 个 token 的向量。
- $\gamma\in\mathbb{R}^{d_{\text{model}}}$：可学习的缩放参数。
- $\beta\in\mathbb{R}^{d_{\text{model}}}$：可学习的平移参数。
- $\epsilon$：防止除零的小常数。

先记住一句话：

> **LayerNorm 对每个 token 独立地做归一化：在这个 token 的 $d_{\text{model}}$ 个特征维度上算均值、方差，标准化后再用可学习的 $\gamma,\beta$ 缩放平移。它不混合 token，不改变形状，prefill 时 $n$ 个 token 各自独立归一化，decode 时只对当前 1 个 token 做同样操作。**

---

## 1. 它接在哪一步

LayerNorm 在 Transformer 里出现两次，每个子层入口或出口各一次。以 Pre-LN 为例：

$$
X' = X + \operatorname{Attention}(\operatorname{LayerNorm}(X))
$$

$$
X'' = X' + \operatorname{FFN}(\operatorname{LayerNorm}(X'))
$$

也就是说，**每个子层（注意力和 FFN）之前都会先对输入做 LayerNorm**。Post-LN 则是先做子层和残差，再 LayerNorm。无论哪种顺序，LayerNorm 本身的计算完全一样。

---

## 2. 核心计算：对每个 token 独立做四步

对第 $i$ 个 token 的向量 $x_i\in\mathbb{R}^{1\times d_{\text{model}}}$，LayerNorm 做四步。

### 第 1 步：算这个 token 的均值

$$
\mu_i=\frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}}x_{i,j}
$$

注意：**均值是在这个 token 自己的 $d_{\text{model}}$ 个特征上算的**，不是跨 token，也不是跨 batch。

### 第 2 步：算这个 token 的方差

$$
\sigma_i^2=\frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}}(x_{i,j}-\mu_i)^2
$$

同样只在这个 token 的特征维度上算。

### 第 3 步：标准化

$$
\hat{x}_{i,j}=\frac{x_{i,j}-\mu_i}{\sqrt{\sigma_i^2+\epsilon}}
$$

把每个特征减均值、除标准差。$\epsilon$ 防止方差为 0 时除零。

### 第 4 步：可学习的缩放和平移

$$
y_{i,j}=\gamma_j\hat{x}_{i,j}+\beta_j
$$

其中 $\gamma_j,\beta_j$ 是**按特征维度共享**的可学习参数，所有 token 用同一组 $\gamma,\beta$。这一步让模型可以恢复或调整归一化后的尺度和偏移，避免归一化过度限制表示能力。

最终：

$$
y_i=\operatorname{LayerNorm}(x_i)\in\mathbb{R}^{1\times d_{\text{model}}}
$$

---

## 3. 形状变化

输入：

$$
X:(n,d_{\text{model}})
$$

输出：

$$
Y:(n,d_{\text{model}})
$$

**形状完全不变。** LayerNorm 不改变 token 数，也不改变特征维度，只是把每个 token 的向量重新缩放平移。

decode 时：

$$
x_{\text{new}}:(1,d_{\text{model}})
$$

$$
\downarrow
$$

$$
y_{\text{new}}:(1,d_{\text{model}})
$$

同样不变。

---

## 4. 逐行看：第 $i$ 个 token 发生了什么

第 $i$ 个 token 的输入：

$$
x_i=[x_{i,1},x_{i,2},\dots,x_{i,d_{\text{model}}}]
$$

LayerNorm 只在这个向量内部做统计：

1. 算这 $d_{\text{model}}$ 个数的均值 $\mu_i$；
2. 算这 $d_{\text{model}}$ 个数的方差 $\sigma_i^2$；
3. 每个数减 $\mu_i$、除 $\sqrt{\sigma_i^2+\epsilon}$；
4. 每个数乘 $\gamma_j$、加 $\beta_j$。

第 $i$ 个 token 的归一化**只用到它自己的 $d_{\text{model}}$ 个特征**，和其他 token 无关。所以 $n$ 个 token 可以完全并行地各自归一化。

---

## 5. Prefill 阶段：所有 token 各自独立归一化

Prefill 时 $n$ 是整段 prompt 长度。输入 $X$ 是 $n\times d_{\text{model}}$。

对每一行 $i$ 独立做：

$$
\mu_i=\frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}}x_{i,j}
$$

$$
\sigma_i^2=\frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}}(x_{i,j}-\mu_i)^2
$$

$$
y_{i,j}=\gamma_j\frac{x_{i,j}-\mu_i}{\sqrt{\sigma_i^2+\epsilon}}+\beta_j
$$

矩阵写法可以理解为：

$$
Y=\gamma\odot\frac{X-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta
$$

其中 $\mu,\sigma^2$ 是逐行的统计量，$\gamma,\beta$ 按列广播。每一行独立，所以 GPU 上可以整块并行。

---

## 6. Decode 阶段：只有 1 行

Decode 时新 token 只有 1 个。输入：

$$
x_{\text{new}}\in\mathbb{R}^{1\times d_{\text{model}}}
$$

对它做同样的四步：

$$
\mu_{\text{new}}=\frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}}x_{\text{new},j}
$$

$$
\sigma_{\text{new}}^2=\frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}}(x_{\text{new},j}-\mu_{\text{new}})^2
$$

$$
y_{\text{new},j}=\gamma_j\frac{x_{\text{new},j}-\mu_{\text{new}}}{\sqrt{\sigma_{\text{new}}^2+\epsilon}}+\beta_j
$$

输出：

$$
y_{\text{new}}\in\mathbb{R}^{1\times d_{\text{model}}}
$$

关键点：

- LayerNorm **不需要 KV Cache**；
- 不涉及历史 token；
- 只对当前这 1 个 token 的 $d_{\text{model}}$ 个特征做统计和归一化；
- 计算量就是 $d_{\text{model}}$ 次加减乘除，很小。

历史信息已经在注意力子层里被聚合进当前 token 的表示；LayerNorm 只是对这个表示做逐特征归一化，不额外访问历史。

---

## 7. 和 BatchNorm 的区别

这是理解 LayerNorm 的关键对比：

| | LayerNorm | BatchNorm |
|---|---|---|
| 归一化维度 | 每个 token 的特征维度 | 每个特征维度上的 batch 维度 |
| 统计量 | 每个 token 自己的均值、方差 | 整个 batch 在某个特征上的均值、方差 |
| 是否依赖 batch 大小 | 否 | 是 |
| 训练/推理行为 | 一致 | 训练用 batch 统计，推理用滑动平均 |
| 是否混合 token | 否 | 是（跨 batch 样本） |
| 适合序列模型 | 是 | 不太适合，尤其变长序列 |

LayerNorm 对每个 token 独立归一化，不依赖 batch，也不混合 token，所以适合 Transformer 这种变长序列和自回归生成。

---

## 8. 数字例子

设 $d_{\text{model}}=4$，某个 token 的输入：

$$
x_i=[1.0,\ 2.0,\ 3.0,\ 4.0]
$$

### 第 1 步：均值

$$
\mu_i=\frac{1+2+3+4}{4}=2.5
$$

### 第 2 步：方差

$$
\sigma_i^2=\frac{(1-2.5)^2+(2-2.5)^2+(3-2.5)^2+(4-2.5)^2}{4}
$$

$$
=\frac{2.25+0.25+0.25+2.25}{4}=1.25
$$

标准差：

$$
\sigma_i=\sqrt{1.25}\approx1.118
$$

### 第 3 步：标准化（取 $\epsilon=0$ 简化）

$$
\hat{x}_i=\left[\frac{1-2.5}{1.118},\frac{2-2.5}{1.118},\frac{3-2.5}{1.118},\frac{4-2.5}{1.118}\right]
$$

$$
\approx[-1.342,\ -0.447,\ 0.447,\ 1.342]
$$

### 第 4 步：缩放平移

设 $\gamma=[1,1,1,1]$，$\beta=[0,0,0,0]$，则：

$$
y_i\approx[-1.342,\ -0.447,\ 0.447,\ 1.342]
$$

如果 $\gamma=[2,2,2,2]$，$\beta=[1,1,1,1]$，则：

$$
y_i\approx[-1.684,\ 0.106,\ 1.894,\ 3.684]
$$

整个过程只用了这个 token 自己的 4 个数，没有跨 token，没有跨 batch。

---

## 9. LayerNorm 之后接什么

得到 $Y\in\mathbb{R}^{n\times d_{\text{model}}}$，decode 时 $1\times d_{\text{model}}$ 后，通常接：

- Pre-LN：直接进入注意力或 FFN 子层；
- Post-LN：残差相加之后做 LayerNorm，然后进入下一层；
- 后续操作也都是逐 token 的，不改变 token 数。

---

## 10. 和其他步骤的对比

| 操作 | 是否矩阵乘法 | 是否混合 token | 是否混合特征维度 | 是否改变形状 | decode 是否用 KV Cache |
|---|---|---|---|---|---|
| 线性投影 $XW$ | 是 | 否 | 是 | 列数可能变 | 否 |
| 注意力 $QK^\top$ | 是 | 是（token 两两交互） | 是（点积） | 变成 $n\times n$ | 用（读历史 K/V） |
| 输出投影 $OW_O$ | 是 | 否 | 是（跨头混合） | 列数回到 $d_{\text{model}}$ | 否 |
| 残差连接 $X+Y$ | 否 | 否 | 否（逐元素） | 不变 | 否 |
| LayerNorm | 否 | 否 | 是（按 token 归一化） | 不变 | 否 |

LayerNorm 和残差连接都不混合 token、不改变形状，但区别是：

- **残差连接**：逐元素相加，不混合特征维度；
- **LayerNorm**：在特征维度上算均值方差并归一化，**混合了特征维度**，但不混合 token。

---

## 11. 一句话总结

> **LayerNorm 对每个 token 独立做归一化：在这个 token 的 $d_{\text{model}}$ 个特征上算均值、方差，标准化后用可学习的 $\gamma,\beta$ 缩放平移。它不混合 token，不改变形状 $n\times d_{\text{model}}$；prefill 时 $n$ 个 token 各自独立归一化，decode 时只对当前 1 个 token 做同样操作，不需要 KV Cache。它和残差连接的区别是：残差连接逐元素相加、不混合特征维度；LayerNorm 在特征维度上做统计归一化、混合了特征维度。**

---

# Transformer 整体计算流程梳理

## 0. 总览

一次完整的前向计算，从输入 token 到输出下一个 token 的 logits，经过：

```text
token ids
→ token embedding + 位置编码
→ L 层 Transformer（每层：LayerNorm → 多头注意力 → 残差 → LayerNorm → FFN → 残差）
→ 最终 LayerNorm
→ LM head
→ logits → 采样
```

其中每一层内部的所有 token 在 prefill 阶段是并行计算的；decode 阶段每次只算 1 个新 token，历史 K/V 从缓存读取。

---

## 1. 输入表示

1. token ids 查 embedding 表，得到每个 token 的向量。
2. 加入位置信息（位置编码或 RoPE 等），使模型能区分顺序。
3. 得到输入矩阵：

$$
X\in\mathbb{R}^{n\times d_{\text{model}}}
$$

prefill 时 $n$ 是整段 prompt 长度；decode 时 $n=1$。

---

## 2. 重复 L 层 Transformer

每一层做同样的两段子层计算，顺序为 Pre-LN 结构：

### 2.1 注意力子层

1. **LayerNorm**：对 $X$ 每个 token 独立归一化，形状不变。
2. **多头注意力**：
   - 线性投影得到所有 token 的 $Q,K,V$；
   - 每个头算 $QK^\top/\sqrt{d_k}$，softmax 得注意力权重；
   - 权重对 $V$ 加权求和，得到各头输出；
   - 各头拼接后乘输出投影 $W_O$，得到注意力输出 $Y$，形状 $n\times d_{\text{model}}$。
3. **残差连接**：$X+Y$，逐元素相加，形状不变。

### 2.2 FFN 子层

1. **LayerNorm**：对残差后的结果每个 token 独立归一化。
2. **FFN**：逐 token 做两层线性变换加非线性激活，输入输出都是 $d_{\text{model}}$ 维。
3. **残差连接**：把 FFN 子层入口的张量和 FFN 输出逐元素相加，形状不变。

一层结束后，输出仍是 $n\times d_{\text{model}}$，进入下一层。

---

## 3. 最终 LayerNorm

L 层结束后，通常再做一次 LayerNorm，得到最终隐藏状态：

$$
H\in\mathbb{R}^{n\times d_{\text{model}}}
$$

---

## 4. LM head

把隐藏状态映射到词表空间：

$$
\text{logits}=HW_{\text{lm}}
$$

形状：

$$
(n\times d_{\text{model}})\times(d_{\text{model}}\times V)\rightarrow(n\times V)
$$

$V$ 是词表大小。prefill 时得到 $n\times V$，decode 时得到 $1\times V$。

---

## 5. 输出与采样

- 训练/prefill：每个位置都有 logits，可算 loss 或取最后一个位置。
- decode：对 $1\times V$ 的 logits 做 softmax/采样，得到下一个 token，追加进序列，进入下一轮 decode。

---

## 6. Prefill 与 Decode 的流程差异

| 环节 | Prefill | Decode（单步） |
|---|---|---|
| 输入 | 整段 prompt，$n$ 个 token | 上一步生成的 1 个 token |
| 每层注意力 | $Q,K,V$ 全部新算，注意力矩阵 $n\times n$ | 只算新 token 的 $Q,K,V$，K/V 追加进缓存；注意力分数 $1\times t$ |
| 因果 mask | 需要，遮住未来位置 | 不需要，天然只看过去 |
| 残差/LayerNorm/FFN | 对 $n$ 个 token 并行做 | 只对 1 个 token 做 |
| 输出 | $n\times V$ logits | $1\times V$ logits |
| KV Cache | 不涉及（或用于后续 decode） | 每层读取历史 K/V，只追加新的一行 |

---

## 7. 形状流一句话版

$$
(n,d_{\text{model}})
\rightarrow \text{每层：LN → Attention → 残差 → LN → FFN → 残差}
\rightarrow (n,d_{\text{model}})
\rightarrow \text{LN}
\rightarrow (n,d_{\text{model}})
\rightarrow \text{LM head}
\rightarrow (n,V)
$$

decode 时把 $n$ 换成 1，注意力内部从 $n\times n$ 变成 $1\times t$，K/V 来自缓存。

---

## 8. 整体一句话总结

> **Transformer 的前向计算是：token 嵌入加位置信息后进入 L 层，每层先 LayerNorm 再做多头注意力并残差相加，再 LayerNorm 做 FFN 并残差相加；所有层结束后做最终 LayerNorm，经 LM head 映射到词表得到 logits。Prefill 时整段 $n$ 个 token 在每层内并行计算，注意力矩阵为 $n\times n$；Decode 时每次只输入 1 个新 token，Q 只有 1 行，K/V 从 KV Cache 读取并追加，注意力分数为 $1\times t$，逐 token 生成。**

---

下面用与前文相同的方式解释 **FFN** 和 **MoE** 的计算过程。FFN 是 Transformer 每层里注意力之后的那个逐 token 前馈网络；MoE 则是把 FFN 替换成“多个专家 FFN + 路由器”的结构。两者都不混合 token，但 MoE 多了逐 token 的专家路由。

---

# 一、FFN（前馈网络）是怎么计算的

## 0. 符号约定

- $n$：token 数（prefill 时是整段长度；decode 时是 1）。
- $d_{\text{model}}$：模型隐藏维度。
- $d_{\text{ff}}$：FFN 中间层维度，通常 $d_{\text{ff}}=4d_{\text{model}}$ 或类似比例。
- $X\in\mathbb{R}^{n\times d_{\text{model}}}$：FFN 的输入，第 $i$ 行是第 $i$ 个 token 的向量。
- $x_i\in\mathbb{R}^{1\times d_{\text{model}}}$：第 $i$ 个 token 的向量。
- $W_1\in\mathbb{R}^{d_{\text{model}}\times d_{\text{ff}}}$：第一层线性权重。
- $W_2\in\mathbb{R}^{d_{\text{ff}}\times d_{\text{model}}}$：第二层线性权重。
- $\sigma(\cdot)$：非线性激活函数，如 GELU、ReLU、SiLU 等。

先记住一句话：

> **FFN 对每个 token 独立地做“升维 → 非线性激活 → 降维”：$y_i=\sigma(x_iW_1)W_2$。它不混合 token，形状从 $d_{\text{model}}$ 先变到 $d_{\text{ff}}$，再变回 $d_{\text{model}}$；prefill 时 $n$ 个 token 并行做，decode 时只对当前 1 个 token 做。**

---

## 1. 它接在哪一步

在 Transformer 每层里，FFN 接在注意力子层和它的残差连接之后。以 Pre-LN 为例：

$$
X' = X + \operatorname{Attention}(\operatorname{LayerNorm}(X))
$$

$$
X'' = X' + \operatorname{FFN}(\operatorname{LayerNorm}(X'))
$$

也就是说，FFN 是每层的第二个子层。它的输入是注意力子层残差后的结果，输出再和 FFN 子层入口做残差连接。

---

## 2. 核心计算：逐 token 的两层线性变换

对第 $i$ 个 token 的向量 $x_i\in\mathbb{R}^{1\times d_{\text{model}}}$：

### 第 1 步：升维

$$
h_i=x_iW_1\in\mathbb{R}^{1\times d_{\text{ff}}}
$$

形状：

$$
(1\times d_{\text{model}})\times(d_{\text{model}}\times d_{\text{ff}})\rightarrow(1\times d_{\text{ff}})
$$

### 第 2 步：非线性激活

$$
a_i=\sigma(h_i)\in\mathbb{R}^{1\times d_{\text{ff}}}
$$

逐元素应用激活函数，形状不变。

### 第 3 步：降维

$$
y_i=a_iW_2\in\mathbb{R}^{1\times d_{\text{model}}}
$$

形状：

$$
(1\times d_{\text{ff}})\times(d_{\text{ff}}\times d_{\text{model}})\rightarrow(1\times d_{\text{model}})
$$

合起来：

$$
y_i=\sigma(x_iW_1)W_2
$$

关键点：

- 第 $i$ 个 token 的 FFN 只用它自己的 $x_i$；
- 不同 token 之间不交互；
- 所有 token 共用同一组 $W_1,W_2$；
- 形状先升到 $d_{\text{ff}}$，再降回 $d_{\text{model}}$。

---

## 3. 形状变化

输入：

$$
X:(n,d_{\text{model}})
$$

升维：

$$
H=XW_1:(n,d_{\text{ff}})
$$

激活：

$$
A=\sigma(H):(n,d_{\text{ff}})
$$

降维：

$$
Y=AW_2:(n,d_{\text{model}})
$$

所以整体：

$$
(n,d_{\text{model}})\rightarrow(n,d_{\text{ff}})\rightarrow(n,d_{\text{model}})
$$

**token 数 $n$ 不变，特征维度先升后降，最后回到 $d_{\text{model}}$。**

decode 时：

$$
x_{\text{new}}:(1,d_{\text{model}})
\rightarrow(1,d_{\text{ff}})
\rightarrow(1,d_{\text{model}})
$$

---

## 4. 逐行看：第 $i$ 个 token 发生了什么

第 $i$ 个 token：

$$
x_i\in\mathbb{R}^{1\times d_{\text{model}}}
$$

$$
h_i=x_iW_1\in\mathbb{R}^{1\times d_{\text{ff}}}
$$

$$
a_i=\sigma(h_i)\in\mathbb{R}^{1\times d_{\text{ff}}}
$$

$$
y_i=a_iW_2\in\mathbb{R}^{1\times d_{\text{model}}}
$$

第 $i$ 个 token 的 FFN 只用到它自己的 $x_i$，和其他 token 无关。所以 $n$ 个 token 可以完全并行地各自过 FFN。

---

## 5. Prefill 阶段：所有 token 一次算完

Prefill 时 $n$ 是整段 prompt 长度。输入 $X$ 是 $n\times d_{\text{model}}$。

$$
H=XW_1\in\mathbb{R}^{n\times d_{\text{ff}}}
$$

$$
A=\sigma(H)\in\mathbb{R}^{n\times d_{\text{ff}}}
$$

$$
Y=AW_2\in\mathbb{R}^{n\times d_{\text{model}}}
$$

两次矩阵乘法，所有 $n$ 行同时算。每一行对应一个 token，行与行之间没有依赖。

---

## 6. Decode 阶段：只有 1 行

Decode 时新 token 只有 1 个：

$$
x_{\text{new}}\in\mathbb{R}^{1\times d_{\text{model}}}
$$

$$
h_{\text{new}}=x_{\text{new}}W_1\in\mathbb{R}^{1\times d_{\text{ff}}}
$$

$$
a_{\text{new}}=\sigma(h_{\text{new}})\in\mathbb{R}^{1\times d_{\text{ff}}}
$$

$$
y_{\text{new}}=a_{\text{new}}W_2\in\mathbb{R}^{1\times d_{\text{model}}}
$$

关键点：

- FFN **不需要 KV Cache**；
- 不涉及历史 token；
- 只对当前这 1 个 token 做两次线性变换和一次激活；
- 历史信息已经在注意力子层里被聚合进当前 token 的表示。

---

## 7. SwiGLU 等变体（简要）

有些模型用 SwiGLU 代替标准 FFN：

$$
\operatorname{FFN}(x)=\left(\sigma(xW_1)\odot xW_3\right)W_2
$$

其中 $W_3$ 是另一组升维权重，$\odot$ 是逐元素乘。形状仍然是：

$$
(n,d_{\text{model}})\rightarrow(n,d_{\text{ff}})\rightarrow(n,d_{\text{model}})
$$

只是中间多了一条门控分支，计算仍是逐 token 独立的。为简洁，下面 MoE 部分按标准 FFN 讲，但每个专家也可以是 SwiGLU。

---

## 8. 数字例子

设 $n=4$，$d_{\text{model}}=8$，$d_{\text{ff}}=32$。

1. $X$：$4\times 8$
2. $W_1$：$8\times 32$
3. $H=XW_1$：$(4\times 8)\times(8\times 32)=4\times 32$
4. $A=\sigma(H)$：$4\times 32$
5. $W_2$：$32\times 8$
6. $Y=AW_2$：$(4\times 32)\times(32\times 8)=4\times 8$

decode 时把 $4$ 换成 $1$：

1. $x_{\text{new}}$：$1\times 8$
2. $h_{\text{new}}$：$1\times 32$
3. $a_{\text{new}}$：$1\times 32$
4. $y_{\text{new}}$：$1\times 8$

---

## 9. FFN 之后接什么

得到 $Y\in\mathbb{R}^{n\times d_{\text{model}}}$，decode 时 $1\times d_{\text{model}}$ 后，通常接：

- 残差连接：把 FFN 子层入口的 $X'$ 和 $Y$ 逐元素相加；
- LayerNorm（Post-LN）或进入下一层（Pre-LN）；
- 下一层 Transformer。

---

## 10. FFN 一句话总结

> **FFN 对每个 token 独立做“升维 → 激活 → 降维”：$y_i=\sigma(x_iW_1)W_2$，形状从 $n\times d_{\text{model}}$ 变到 $n\times d_{\text{ff}}$ 再变回 $n\times d_{\text{model}}$。它不混合 token，prefill 时 $n$ 行并行，decode 时只算 1 行，不需要 KV Cache。**

---

# 二、MoE（混合专家）是怎么计算的

## 0. 符号约定

- $n$：token 数（prefill 时是整段长度；decode 时是 1）。
- $d_{\text{model}}$：模型隐藏维度。
- $E$：专家数量。
- $k$：每个 token 激活的专家数，通常 $k\ll E$，例如 $k=2$。
- $e=1,\dots,E$：专家下标。
- $\operatorname{FFN}_e(\cdot)$：第 $e$ 个专家，本身是一个 FFN，有自己的 $W_1^{(e)},W_2^{(e)}$。
- $W_g\in\mathbb{R}^{d_{\text{model}}\times E}$：路由器权重。
- $x_i\in\mathbb{R}^{1\times d_{\text{model}}}$：第 $i$ 个 token 的向量。

先记住一句话：

> **MoE 把原来的一个 FFN 换成 $E$ 个专家 FFN，再加一个路由器。每个 token 先由路由器打分，选出 top-$k$ 个专家，只让这 $k$ 个专家分别对该 token 做 FFN，最后按路由权重加权求和。它仍然逐 token 独立，不混合 token；但参数量是 $E$ 份 FFN，每 token 只激活其中 $k$ 份。**

---

## 1. 它接在哪一步

MoE 通常**替换 Transformer 每层里的 FFN 子层**，注意力子层不变。以 Pre-LN 为例：

$$
X' = X + \operatorname{Attention}(\operatorname{LayerNorm}(X))
$$

$$
X'' = X' + \operatorname{MoE}(\operatorname{LayerNorm}(X'))
$$

也就是说，MoE 是 FFN 的替代品，输入输出形状和 FFN 完全一致，都是 $n\times d_{\text{model}}$。

---

## 2. 核心计算：路由 → 选专家 → 专家计算 → 加权求和

对第 $i$ 个 token 的向量 $x_i\in\mathbb{R}^{1\times d_{\text{model}}}$：

### 第 1 步：路由器打分

$$
g_i=x_iW_g\in\mathbb{R}^{1\times E}
$$

形状：

$$
(1\times d_{\text{model}})\times(d_{\text{model}}\times E)\rightarrow(1\times E)
$$

$g_i$ 的第 $e$ 个元素是第 $i$ 个 token 对第 $e$ 个专家的路由分数。

### 第 2 步：选 top-$k$ 个专家

对 $g_i$ 做 softmax 或取 top-$k$ 后归一化，得到路由权重。常见做法：

$$
p_i=\operatorname{softmax}(g_i)\in\mathbb{R}^{1\times E}
$$

然后取分数最高的 $k$ 个专家，记为集合 $\mathcal{T}_i$，$|\mathcal{T}_i|=k$。对这 $k$ 个权重重新归一化：

$$
\alpha_{i,e}=\frac{p_{i,e}}{\sum_{e'\in\mathcal{T}_i}p_{i,e'}},\quad e\in\mathcal{T}_i
$$

其他专家权重为 0。

关键点：

- 每个 token 独立选专家；
- 不同 token 可以选不同专家；
- 只有被选中的 $k$ 个专家参与该 token 的计算；
- 路由选择是离散的，但权重 $\alpha_{i,e}$ 可微，梯度可以通过加权和回传。

### 第 3 步：被选中的专家分别计算

对每个 $e\in\mathcal{T}_i$：

$$
y_{i,e}=\operatorname{FFN}_e(x_i)\in\mathbb{R}^{1\times d_{\text{model}}}
$$

每个专家是一个独立 FFN：

$$
\operatorname{FFN}_e(x_i)=\sigma(x_iW_1^{(e)})W_2^{(e)}
$$

形状：

$$
(1\times d_{\text{model}})\rightarrow(1\times d_{\text{ff}})\rightarrow(1\times d_{\text{model}})
$$

### 第 4 步：加权求和

$$
y_i=\sum_{e\in\mathcal{T}_i}\alpha_{i,e}\,y_{i,e}\in\mathbb{R}^{1\times d_{\text{model}}}
$$

只有 $k$ 个专家参与求和，其他专家不计算、不贡献。

合起来：

$$
y_i=\sum_{e\in\mathcal{T}_i}\alpha_{i,e}\,\operatorname{FFN}_e(x_i)
$$

---

## 3. 形状变化

输入：

$$
X:(n,d_{\text{model}})
$$

路由分数：

$$
G=XW_g:(n,E)
$$

每个 token 选 top-$k$，得到：

- 专家索引：$n\times k$
- 路由权重：$n\times k$

对每个专家 $e$，处理分配给它的 token 集合 $S_e$：

$$
X_{S_e}:(|S_e|,d_{\text{model}})
$$

$$
Y_{S_e}=\operatorname{FFN}_e(X_{S_e}):(|S_e|,d_{\text{model}})
$$

最后按原 token 顺序和权重合并：

$$
Y:(n,d_{\text{model}})
$$

整体形状：

$$
(n,d_{\text{model}})\rightarrow(n,E)\rightarrow\text{top-}k\rightarrow\text{按专家分组}\rightarrow(n,d_{\text{model}})
$$

**token 数 $n$ 不变，输出维度仍是 $d_{\text{model}}$，和 FFN 一致。**

decode 时 $n=1$：

$$
x_{\text{new}}:(1,d_{\text{model}})
\rightarrow g_{\text{new}}:(1,E)
\rightarrow\text{top-}k
\rightarrow k\text{ 个专家各算一次}
\rightarrow y_{\text{new}}:(1,d_{\text{model}})
$$

---

## 4. 逐 token 看：第 $i$ 个 token 发生了什么

第 $i$ 个 token：

1. 用路由器算 $g_i=x_iW_g\in\mathbb{R}^{1\times E}$；
2. 选出 top-$k$ 专家 $\mathcal{T}_i$，得到权重 $\alpha_{i,e}$；
3. 对每个 $e\in\mathcal{T}_i$，算 $y_{i,e}=\operatorname{FFN}_e(x_i)$；
4. 加权求和 $y_i=\sum_{e\in\mathcal{T}_i}\alpha_{i,e}y_{i,e}$。

第 $i$ 个 token 的 MoE **只用到它自己的 $x_i$**，和其他 token 无关。不同 token 可以走不同专家组合，但彼此不交互。

---

## 5. Prefill 阶段：按专家分组计算

Prefill 时 $n$ 是整段 prompt 长度。所有 token 先各自路由：

$$
G=XW_g\in\mathbb{R}^{n\times E}
$$

每个 token 选 top-$k$，得到 $n\times k$ 的专家分配。然后**按专家分组**：

- 专家 1 收集所有选中它的 token，拼成 $X_{S_1}$，算 $\operatorname{FFN}_1(X_{S_1})$；
- 专家 2 收集所有选中它的 token，拼成 $X_{S_2}$，算 $\operatorname{FFN}_2(X_{S_2})$；
- ……
- 专家 $E$ 同理。

每个专家只处理分配给自己的 token 子集，形状是 $|S_e|\times d_{\text{model}}$。算完后按原 token 顺序和路由权重把各专家输出加权合并回 $n\times d_{\text{model}}$。

关键点：

- 不是所有 token 都过所有专家；
- 每个 token 只过 $k$ 个专家；
- 不同专家处理的 token 数可能不同；
- 实现上需要 gather/scatter 或类似的分发合并操作；
- 容量因子 capacity factor 会限制每个专家最多处理多少 token，超出可能 drop 或溢出。

---

## 6. Decode 阶段：只有 1 个 token

Decode 时新 token 只有 1 个：

$$
x_{\text{new}}\in\mathbb{R}^{1\times d_{\text{model}}}
$$

### 第 1 步：路由

$$
g_{\text{new}}=x_{\text{new}}W_g\in\mathbb{R}^{1\times E}
$$

### 第 2 步：选 top-$k$

选出 $k$ 个专家 $\mathcal{T}_{\text{new}}$，权重 $\alpha_{\text{new},e}$。

### 第 3 步：只算这 $k$ 个专家

对每个 $e\in\mathcal{T}_{\text{new}}$：

$$
y_{\text{new},e}=\operatorname{FFN}_e(x_{\text{new}})\in\mathbb{R}^{1\times d_{\text{model}}}
$$

### 第 4 步：加权求和

$$
y_{\text{new}}=\sum_{e\in\mathcal{T}_{\text{new}}}\alpha_{\text{new},e}\,y_{\text{new},e}\in\mathbb{R}^{1\times d_{\text{model}}}
$$

关键点：

- decode 时只对当前 1 个 token 路由；
- 只激活 $k$ 个专家，其他 $E-k$ 个专家不计算；
- **不需要 KV Cache**，MoE 不涉及历史 token；
- 每个被选中的专家只处理 1 个 token，计算量是 $k$ 份单 token FFN；
- 路由是逐 token 的，不依赖历史 token 的路由结果。

---

## 7. 训练时的路由与负载均衡（简要）

MoE 的路由有两个训练上的特殊点：

1. **top-$k$ 选择是离散的**，本身不可微；但梯度可以通过加权和 $\sum\alpha_{i,e}y_{i,e}$ 回传到路由器权重 $W_g$ 和被选中专家的参数。未被选中的专家在该 token 上没有梯度。
2. **负载均衡**：如果路由器总把 token 送给少数专家，其他专家训不到，浪费参数。通常加一个辅助负载均衡损失，鼓励每个专家分到的 token 数接近均匀。推理时也可能用容量因子限制每个专家最多处理多少 token。

这些是训练/实现层面的机制；计算流程仍然是“路由 → top-$k$ → 专家 FFN → 加权求和”。

---

## 8. 数字例子

设 $n=4$，$d_{\text{model}}=8$，$E=4$ 个专家，$k=2$，每个专家 $d_{\text{ff}}=16$。

### Prefill 例子

1. $X$：$4\times 8$
2. $W_g$：$8\times 4$
3. $G=XW_g$：$(4\times 8)\times(8\times 4)=4\times 4$
4. 每个 token 选 top-2 专家，例如：
   - token 1 选专家 1、3
   - token 2 选专家 2、4
   - token 3 选专家 1、2
   - token 4 选专家 3、4
5. 按专家分组：
   - 专家 1 处理 token 1、3：$2\times 8\rightarrow2\times 16\rightarrow2\times 8$
   - 专家 2 处理 token 2、3：$2\times 8\rightarrow2\times 16\rightarrow2\times 8$
   - 专家 3 处理 token 1、4：$2\times 8\rightarrow2\times 16\rightarrow2\times 8$
   - 专家 4 处理 token 2、4：$2\times 8\rightarrow2\times 16\rightarrow2\times 8$
6. 每个 token 把自己的 2 个专家输出按权重加权求和，得到 $4\times 8$。

### Decode 例子

1. $x_{\text{new}}$：$1\times 8$
2. $g_{\text{new}}=x_{\text{new}}W_g$：$1\times 4$
3. 选 top-2，例如专家 2、3，权重 $\alpha_{\text{new},2},\alpha_{\text{new},3}$
4. 专家 2：$1\times 8\rightarrow1\times 16\rightarrow1\times 8$
5. 专家 3：$1\times 8\rightarrow1\times 16\rightarrow1\times 8$
6. 加权求和：$y_{\text{new}}=\alpha_{\text{new},2}y_{\text{new},2}+\alpha_{\text{new},3}y_{\text{new},3}$，形状 $1\times 8$

只有 2 个专家被激活，另外 2 个不计算。

---

## 9. MoE 之后接什么

得到 $Y\in\mathbb{R}^{n\times d_{\text{model}}}$，decode 时 $1\times d_{\text{model}}$ 后，和 FFN 一样：

- 残差连接：把 MoE 子层入口的 $X'$ 和 $Y$ 逐元素相加；
- LayerNorm（Post-LN）或进入下一层（Pre-LN）；
- 下一层 Transformer。

---

## 10. FFN 与 MoE 对比

| 项目 | FFN | MoE |
|---|---|---|
| 结构 | 一个 FFN | $E$ 个专家 FFN + 路由器 |
| 每 token 用几个 FFN | 1 个 | top-$k$ 个，通常 $k\ll E$ |
| 参数量 | 1 份 FFN | $E$ 份 FFN + 路由器 |
| 每 token 计算量 | 1 份 FFN | 约 $k$ 份 FFN |
| 是否逐 token 独立 | 是 | 是 |
| 是否混合 token | 否 | 否（路由逐 token） |
| 是否有离散选择 | 否 | 是（top-$k$ 专家选择） |
| 训练额外机制 | 无 | 负载均衡损失、容量因子等 |
| 形状 | $n\times d_{\text{model}}\rightarrow n\times d_{\text{ff}}\rightarrow n\times d_{\text{model}}$ | $n\times d_{\text{model}}\rightarrow n\times E\rightarrow$ 分组专家 $\rightarrow n\times d_{\text{model}}$ |
| decode 时 | 1 个 token 过 1 个 FFN | 1 个 token 过 top-$k$ 个专家 |
| 是否用 KV Cache | 否 | 否 |

---

## 11. 整体一句话总结

> **FFN 是逐 token 的“升维 → 激活 → 降维”，所有 token 共享同一组权重；MoE 把这一个 FFN 换成 $E$ 个专家 FFN 加一个路由器，每个 token 先由路由器打分、选 top-$k$ 个专家，只让这 $k$ 个专家分别做 FFN，再按路由权重加权求和。两者都不混合 token、输出形状都是 $n\times d_{\text{model}}$；prefill 时所有 token 并行，MoE 需要按专家分组计算；decode 时只处理 1 个 token，MoE 只激活 top-$k$ 个专家，不需要 KV Cache。MoE 的参数量是 $E$ 份 FFN，但每 token 只激活其中 $k$ 份。**
