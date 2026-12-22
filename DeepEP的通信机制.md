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

## 一、DeepEP combine 的数据到底是怎么传输的？
**跨卡数据传输就发生在 `intranode::combine<BF16>` kernel 内部。这个 kernel 同时承担发送、接收、归约三个任务。**

我检查了 `a14r4n13` 节点的硬件拓扑、容器中实际安装的 DeepEP 动态库、GPU 指令和 SGLang 调用代码，确认当前环境使用的是：

项目 | 当前实现

DeepEP 版本 | 1.1.1+das.opt1.dtk2610

通信模式 | DeepEP normal

卡间物理链路 | HSW

跨进程显存访问 | HIP IPC

数据传输方式 | GPU P2P 直接访问远端显存

Dispatch 数据类型 | INT8 + FP32 scale

Combine 数据类型 | BF16

是否通过 RCCL 传输 MoE 数据 | 否

### 1. 初始化阶段：建立跨卡显存访问能力
假设有 8 个 rank，每个 rank 都在自己的 HCU 显存中申请一块通信缓冲区。

```
Rank 0 显存                    Rank 1 显存
┌─────────────────┐           ┌─────────────────┐
│ Expert 输出      │           │ Expert 输出      │
├─────────────────┤           ├─────────────────┤
│ DeepEP Buffer 0 │           │ DeepEP Buffer 1 │
└─────────────────┘           └─────────────────┘
         ↑                             ↑
         └────────── HSW ──────────────┘
```
DeepEP 初始化时，通过 HIP IPC 交换显存句柄。当前动态库中可以看到：

```
hipIpcGetMemHandle()
hipIpcOpenMemHandle()
hipIpcCloseMemHandle()
```
建立映射后，每个 rank 都持有类似下面的指针数组：

```
buffer_ptrs[0]  // Rank 0 的通信缓冲区
buffer_ptrs[1]  // Rank 1 的通信缓冲区
...
buffer_ptrs[7]  // Rank 7 的通信缓冲区
```
所以，Rank 4 上的 GPU kernel 可以直接向 Rank 0 的通信缓冲区写数据。

**这条远端显存写指令执行时，硬件就会通过 HSW 链路完成实际的跨卡数据传输。**

CPU 负责初始化和发射 kernel，通信数据不需要经过 CPU 内存中转。

---

### 2. Expert 计算结束后，先在本卡进行一次归约
假设 Rank 0 的某个 token 选择了 6 个专家。

Expert | 所在 Rank | Router weight

E1 | Rank 1 | 0.10

E2 | Rank 1 | 0.15

E3 | Rank 3 | 0.20

E4 | Rank 4 | 0.25

E5 | Rank 4 | 0.20

E6 | Rank 4 | 0.10

专家计算完成后，当前 HCU 版 SGLang 会执行 `ep_gather_kernel`，先将同一 rank 上属于同一 token 的专家结果加权求和。

```
Rank 1：
    Y1 = 0.10 × E1 + 0.15 × E2

Rank 3：
    Y3 = 0.20 × E3

Rank 4：
    Y4 = 0.25 × E4 + 0.20 × E5 + 0.10 × E6
```
每个 `Y` 都是一个 `[5120]` 的 BF16 向量。

因此，6 个专家只需要返回 3 份结果。

```
Rank 1 ───── Y1 ─────┐
                     │
Rank 3 ───── Y3 ─────┼──→ Rank 0
                     │
Rank 4 ───── Y4 ─────┘
```
最终 Rank 0 再进行一次跨 rank 归约。

```
Y = Y1 + Y3 + Y4
```
当前实际执行流程为：

```
Expert GEMM
    ↓
ep_gather_kernel
    ↓
本卡专家加权归约
    ↓
cached_notify_combine_kernel
    ↓
intranode::combine<BF16>
    ├── 跨卡发送
    ├── 跨卡接收
    ├── 跨 rank 归约
    └── 输出写回
```

---

### 3. `cached_notify_combine_kernel` 具体做什么？
这个 kernel 主要负责 combine 开始前的协调工作，包括：

- 等待各个 rank 到达通信阶段；
- 清理或初始化通信队列状态；
- 准备后续接收所需的索引信息；
- 保证上一阶段使用的通信缓冲区可以安全复用。
这里需要修正一下之前的解释。**notify 主要等待各 rank 进入 combine 并完成通信准备，BF16 主体数据的搬运发生在后面的 combine kernel 中。**

例如第 20 层：

```
时间 ──────────────────────────────────────────────→

Rank 0  [Expert 计算] [--------- notify 等待 ---------][Combine]

Rank 1  [Expert 计算----] [------ notify 等待 --------][Combine]

Rank 4  [----------- Expert 计算 -------------------][N][Combine]
```
Rank 4 的专家计算时间最长，其他 rank 提前进入 notify 后，需要等待它。

这与之前人为给 Rank 4 增加 2 ms 延迟，Rank 0 的 notify 也增加约 2 ms 的实验结果一致。

---

### 4. `intranode::combine<BF16>` 如何发送和接收数据？
DeepEP 在同一个 kernel 中安排不同的线程块分别负责发送和接收。

以 Rank 4 将专家结果返回 Rank 0 为例。

```
                  Rank 4 HCU
┌────────────────────────────────────┐
│                                    │
│  Expert 加权归约结果 BF16           │
│              ↓                     │
│       Combine Sender               │
│              ↓                     │
│       读取本地显存数据               │
│                                    │
└──────────────┬─────────────────────┘
               │
               │ HSW 跨卡写入
               │
               ▼
                  Rank 0 HCU
┌────────────────────────────────────┐
│                                    │
│       DeepEP 通信缓冲区              │
│     ┌──────────────────────┐       │
│     │ 来自 Rank 1 的结果    │       │
│     │ 来自 Rank 3 的结果    │       │
│     │ 来自 Rank 4 的结果    │       │
│     └──────────┬───────────┘       │
│                ↓                   │
│        Combine Receiver            │
│                ↓                   │
│           加法归约                  │
│                ↓                   │
│           BF16 输出                 │
└────────────────────────────────────┘
```
发送端的逻辑可以简化为以下伪代码：

```
// 当前在 Rank 4 上执行
auto remote_buffer = buffer_ptrs[0];

// 读取 Rank 4 本地专家计算结果
data = local_expert_output[token_idx];

// 通过 HSW 写入 Rank 0 的显存
remote_buffer[slot] = data;

// 通知接收端数据已经准备完成
update_tail();
```
接收端的逻辑：

```
// 当前在 Rank 0 上执行
wait_until_data_ready();

float sum = 0;

for (int rank : selected_ranks) {
    sum += local_recv_buffer[rank][slot];
}

output[token_idx] = bf16(sum);

update_head();
```
我在当前安装的 gfx936 DeepEP 二进制中也核对到了对应的向量读取、写入指令，包括 `global_load_dwordx4` 和 `flat_store_dwordx4`。公开的 [DeepEP intranode 源码](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/csrc/kernels/intranode.cu#L514-L748)可以作为流程参考，HCU 定制版本的具体指令实现有所不同。

### 5. 通信缓冲区为什么需要 head 和 tail？
DeepEP 使用类似环形队列的机制管理通信数据。

```
通信缓冲区

         head                    tail
           ↓                       ↓
┌────┬────┬────┬────┬────┬────┬────┬────┐
│ 空 │ 空 │ T1 │ T2 │ T3 │ T4 │ 空 │ 空 │
└────┴────┴────┴────┴────┴────┴────┘
```

- `head` 表示接收端已经消费到哪里。
- `tail` 表示发送端已经发布的数据范围。
- 发送端发现缓冲区满了，需要等待接收端释放空间。
- 接收端发现所需数据还没有写完，需要等待发送端发布数据。
因此，**把数据写入远端通信缓冲区，就是跨卡传输过程，但接收端还需要确认数据已经可见、可以安全读取。**

这也意味着，`intranode::combine<BF16>` 内部本身仍然存在等待。

之前测到的全层 23.439 ms 包含：

内部操作 | INT8 压缩能否优化

读取本卡 BF16 专家输出 | 取决于量化融合位置

HSW 跨卡传输 | 可以，理论载荷接近减半

通信缓冲区写入 | 可以

等待远端队列空间 | 可能改善

等待接收数据就绪 | 可能改善

读取通信缓冲区 | 可以

加法归约 | 基本不变，可能增加反量化开销

BF16 输出写回 | 基本不变

combine 前的 notify 等待 | 无法直接消除专家计算导致的等待

所以不能将全部 23.439 ms 当成可以通过压缩减半的时间。
