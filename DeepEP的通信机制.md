可以把 DeepEP 的 MoE 通信理解成两次方向相反的 **token all to all**：

```mermaid
sequenceDiagram
    participant S as 原始 token 所在 rank
    participant D as DeepEP 通信缓冲区
    participant E as 目标 rank 的专家
    participant R as 原始 token 所在 rank

    S->>S: Router 计算 top-k expert
    S->>D: dispatch：发送 token 激活和路由信息
    D->>E: 按目标 expert 排列接收 token
    E->>E: Expert GEMM / SwiGLU
    E->>D: combine：发送 expert 输出
    D->>R: 返回原始 token 对应的 expert 输出
    R->>R: top-k 输出累加，恢复 token 顺序
```

DeepEP 官方把这两个操作定义为 EP 场景下的 dispatch/combine all-to-all 原语。[DeepEP README](https://github.com/deepseek-ai/DeepEP/blob/main/README.md)

## 1. dispatch：把 token 发到 expert 所在 rank

以本模型 `T=8192` 为例：

- CP8 后，每个 rank 在 MoE dispatcher 入口有 `8192 / 8 = 1024` 个 token；
- hidden size 是 5120；
- 每个 token 选择 6 个 routed expert；
- 384 个 expert 分布在 8 个 EP rank 上，每个 rank 负责一部分 expert。

### 第一步：Router 产生路由信息

每个 rank 上先得到：

```text
hidden_states: [1024, 5120]
topk_ids:      [1024, 6]
topk_weights:  [1024, 6]
```

`topk_ids` 表示每个 token 选择了哪些 expert。

DeepEP 先执行 `get_dispatch_layout()`，计算：

- 每个源 rank 要发多少 token 到每个目标 rank；
- 每个目标 rank 的每个 expert 要接收多少 token；
- token 到 rank、token 到 expert 的映射；
- 后续 combine 需要使用的 handle 和索引。

这一阶段主要是**路由规划**，还不是完整的激活数据传输。

### 第二步：dispatch 前量化

在当前 HCU 路径中，BF16 激活已经先量化成：

```text
activation: INT8 [1024, 5120]
scale:      FP32 [1024, 1]
```

所以当前 DeepEP dispatch 的大块数据已经是 INT8，而不是 BF16。

### 第三步：按目标 EP rank 发送

DeepEP 根据 expert 所属 rank，把 token 放入不同目标 rank 的通信缓冲区。

关键点是：

> 如果一个 token 命中了同一个目标 rank 上的多个 expert，激活通常只需要发送一份，目标 rank 再根据 expert 元数据复用它。

因此通信量不是简单的：

```text
token 数 × topk 数
```

而更接近：

```text
token 发往的不同目标 rank 数
```

本次实测平均每个 token 约有 **3.8 个跨 rank 副本**，而不是 6 个。

### 第四步：目标 rank 形成 expert-major 布局

目标 rank 收到数据后，DeepEP 将 token 排列成适合专家计算的布局：

```text
expert 0 的 token
expert 1 的 token
expert 2 的 token
...
```

同时返回：

- 接收激活；
- 对应的 expert id；
- top-k 权重；
- 每个本地 expert 的 token 数；
- combine 所需的 handle。

随后本地 expert GEMM 才能处理这些 token。

## 2. combine：把 expert 输出发回原始 token rank

专家计算完成后，每个目标 rank 上得到 expert 输出。

当前模型中，combine 输入审计为：

```text
BF16 [received_tokens, 5120]
```

例如 8192 token、第 20 层，某个 rank 可能收到约 8145 行，另一个 rank 只收到约 906 行。

### 第一步：准备 expert 输出

DeepEP 的 combine 输入是每个 expert 处理后的输出。

在当前 SGLang/HCU 路径中，top-k 权重已经作用到 expert 输出，之后 `Buffer.combine` 主要执行加法归约。因此当前 combine kernel 看到的是：

```text
多个 expert 输出
    ↓
返回原始 token 所在 rank
    ↓
按原始 token index 做加法累加
```

通用 DeepEP API 也支持传递 top-k 权重，但当前这条 HCU 路径中，权重处理已经在 combine 前完成。

### 第二步：利用 dispatch 返回的 handle

dispatch 生成的 handle 保存了：

- 原始 token 属于哪个 rank；
- token 原来的位置；
- 每个副本来自哪个 rank；
- 通信缓冲区的读写位置；
- channel 的 head/tail 信息。

combine 不需要重新计算完整路由，只需根据 handle 把 expert 输出反向发送。

### 第三步：反向 all-to-all

expert 输出沿着与 dispatch 相反的方向返回：

```text
原始 rank 0 的 token
    ← rank 1 的 expert 输出
    ← rank 2 的 expert 输出
    ← rank 5 的 expert 输出
```

每个原始 token 最终会收到它选中的多个 expert 输出。

### 第四步：归约并恢复顺序

DeepEP combine kernel 完成：

1. 读取通信缓冲区；
2. 等待必要的远端数据到达；
3. 根据原始 token index 找到输出位置；
4. 对多个 expert 输出做累加；
5. 恢复为原始 token 顺序。

最终输出回到：

```text
[1024, 5120] BF16
```

这部分结果继续进入后面的 Transformer 层。

## 3. DeepEP 内部可以对应到哪些 kernel

本次 f14r1n16 的 GPU 时间线中，主要看到：

```text
get_dispatch_layout
notify_dispatch
dispatch
cached_notify_combine_kernel
combine
```

可以粗略对应为：

| Kernel | 作用 |
|---|---|
| `get_dispatch_layout` | 统计 token 到各 rank/expert 的分布 |
| `notify_dispatch` | 通知或等待 dispatch 数据到达 |
| `dispatch` | 实际搬运、整理 token 激活 |
| `cached_notify_combine_kernel` | combine 阶段等待远端数据就绪 |
| `combine` | 读取 expert 输出、返回原始 rank、归约累加 |

其中最容易误判的是：

```text
cached_notify_combine_kernel
```

它包含明显的等待成分。

8192 token、第 20 层实测：

- `cached_notify_combine_kernel`：约 2.79 ms；
- 真正的 `intranode::combine<BF16>`：约 0.63 ms；
- 正常 rank 的完整 combine 区间：约 3.57 ms。

因此，3.57 ms 不能直接称为通信链路传输时间。

## 4. 当前实现里的异步关系

DeepEP API 是异步接口：

```python
event = buffer.dispatch(...)
event.current_stream_wait()
```

combine 也是类似：

```python
event = buffer.combine(...)
event.current_stream_wait()
```

也就是说：

- DeepEP kernel 可以先在通信 stream 上启动；
- Python API 先返回 event；
- 后续计算在需要数据时等待 event。

理论上可以与其他独立计算重叠。

不过在当前模型的目标层时间线中：

- routed expert 计算没有和 dispatch kernel 重叠；
- expert 计算也没有和 combine 数据处理 kernel 重叠；
- 早到 rank 的 combine 等待与晚到 rank 的 expert 计算存在跨 rank 并发。

所以当前实际执行更接近：

```text
dispatch
  ↓
expert compute
  ↓
combine
```

而不是：

```text
dispatch 与 expert compute 重叠
expert compute 与 combine 重叠
```

## 5. 一句话总结

- **dispatch**：根据 Router 结果，把 token 激活发送到 expert 所属 rank，并整理成 expert-major 布局。
- **combine**：把 expert 输出反向发送回 token 原始 rank，并按原始 token 做归约。
- dispatch 的激活当前已经是 **INT8 + scale**。
- combine 当前仍是 **BF16**。
- combine 的完整耗时中，`notify` 等待其他 rank 的部分可能远大于真正的 `combine` 数据处理 kernel。