结合你指定的 [KVServe_DCU_Release_1213](</public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release>) 代码，下面详细解释 SGLang 在 **Prefill 和 Decode 分离部署（PD 分离）**模式下，原生 KVCache 的传输原理，也就是你之前性能测试中 raw 组采用的传输方式。

这里主要分析 SGLang + Mooncake + RDMA 的传输链路。该版本可运行的 raw 基线针对 Qwen3.8，GLM-5.3-Flash 的适配在这个目录中主要是设计指南。两者可以共用下面介绍的传输机制，但具体缓存结构有所不同。

# 一、SGLang 原生 KVCache 传输的核心原理

SGLang 原生 KVCache 传输的核心是 **预分配显存、提前注册内存、交换目标地址、合并连续页面、通过 RDMA 直接写入远端显存**。

Prefill 节点负责计算输入 prompt，生成各层 KVCache。Decode 节点提前为该请求分配好 KVCache 存储空间，并将目标页面信息发送给 Prefill 节点。

Prefill 节点计算完成后，通过 Mooncake Transfer Engine，将本地显存中的 KVCache 直接写入 Decode 节点对应的显存位置。

整个过程不需要额外进行 KVServe 量化压缩、打包、解压缩和反量化。

整体架构如下。

![ ]() 
```text
                         Client / Router
                                │
                    同一个请求，相同的 Room ID
                     ┌──────────┴──────────┐
                     ▼                     ▼
              Prefill 节点              Decode 节点
              ┌───────────┐           ┌───────────┐
              │ 请求调度器 │           │ 请求调度器 │
              └─────┬─────┘           └─────┬─────┘
                    │                       │
              执行 Prefill              预分配 KVCache
                    │                       │
                    │◄──────────────────────┤
                    │    目标页号、状态槽号  │
                    │                       │
              ┌─────▼─────┐           ┌─────▼─────┐
              │ 本地 HBM   │           │ 远端 HBM   │
              │ KVCache   │           │ KVCache   │
              └─────┬─────┘           └─────▲─────┘
                    │                       │
                    └──── Mooncake RDMA ────┘
                          直接写入显存
                    │                       │
                    ├──────传输完成通知─────►│
                    │                       │
               释放请求资源              开始 Decode
```

整个过程可以分成七个阶段。

| 阶段 | 主要工作 |
|---|---|
| 第一阶段 | 初始化 KVCache 显存池 |
| 第二阶段 | 初始化 Mooncake，注册显存 |
| 第三阶段 | 建立 Prefill 和 Decode 之间的连接 |
| 第四阶段 | Decode 预分配 KVCache 页面 |
| 第五阶段 | Prefill 计算 KVCache，生成传输任务 |
| 第六阶段 | Mooncake 通过 RDMA 批量传输 |
| 第七阶段 | 确认传输完成，Decode 开始推理 |

# 二、第一阶段：初始化 KVCache 显存池

## 2.1 KVCache 在显存中如何存储

SGLang 启动模型时，会根据模型结构、显存容量、KVCache 数据类型、并行方式等信息，提前申请一大片显存，用于存储后续请求产生的 KVCache。

这块显存称为 KVCache Pool。

SGLang 采用分页管理机制，将 KVCache 显存池划分为多个大小固定的 Page。

在你指定的版本中，raw 启动脚本使用的 Page Size 是 **64 tokens**。

因此，不同输入长度对应的逻辑页数如下。

| 输入长度 | 每页 token 数 | 所需页数 |
|---|---:|---:|
| 4K | 64 | 64 |
| 8K | 64 | 128 |
| 16K | 64 | 256 |
| 32K | 64 | 512 |
| 64K | 64 | 1024 |
| 128K | 64 | 2048 |

以 32K 输入为例，一个请求需要使用 512 个逻辑页面。

这些页面在物理显存中不一定连续。

```text
KVCache 显存池

┌──────────┬──────────┬──────────┬──────────┬──────────┐
│ Page 0   │ Page 1   │ Page 2   │ Page 3   │ Page 4   │
│ 请求 A   │ 请求 B   │ 请求 A   │ 空闲     │ 请求 C   │
├──────────┼──────────┼──────────┼──────────┼──────────┤
│ Page 5   │ Page 6   │ Page 7   │ Page 8   │ Page 9   │
│ 请求 B   │ 请求 A   │ 请求 A   │ 请求 C   │ 空闲     │
└──────────┴──────────┴──────────┴──────────┴──────────┘
```

例如，请求 A 的 KVCache 可能分布在物理页 0、2、6、7 上。

SGLang 通过请求与物理页之间的映射关系，保证模型按照正确的 token 顺序访问这些缓存。

## 2.2 SGLang 如何管理这些页面

主要有三个核心组成部分。

| 组成部分 | 作用 |
|---|---|
| ReqToTokenPool | 记录每个请求的逻辑 token 对应哪些物理存储位置 |
| TokenToKVPool | 真正存储各层 KVCache 数据的显存池 |
| TokenToKVPoolAllocator | 负责物理页面的分配和回收 |

三者的关系如下。

```text
请求 Request A
       │
       ▼
ReqToTokenPool
       │
       │ 查询物理页面
       ▼
Page 0 → Page 2 → Page 6 → Page 7
       │
       ▼
TokenToKVPool
       │
       ▼
实际的 K、V 数据
```

这种设计有一个非常重要的特点。

**SGLang 可以直接根据页面编号计算出 KVCache 的显存地址。**

因此，在传输时，不需要先将一个请求所有分散的 KVCache 收集到一块连续的临时显存中。

对应源码：[memory_pool.py](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/python/sglang/srt/mem_cache/memory_pool.py)、[common.py](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/python/sglang/srt/mem_cache/common.py:54)。

# 三、第二阶段：初始化 Mooncake 并注册显存

这是 SGLang 原生传输性能较高的一个重要原因。

## 3.1 初始化 Mooncake Transfer Engine

Prefill 和 Decode 节点启动时，每个参与传输的 Rank 都会初始化 Mooncake Transfer Engine。

它主要负责以下工作。

- 管理本地和远端的传输连接。
- 管理设备内存注册。
- 选择对应的 RDMA 网卡。
- 提交批量数据传输任务。
- 等待传输完成并返回状态。

当前代码中，Mooncake 默认使用 RDMA 协议，并支持通过设备配置选择对应的 HCA。

以 TP8 的部署方式为例，该版本提供的网络配置如下。

| DCU | RDMA 网卡 |
|---|---|
| DCU 0、1 | shca_0 |
| DCU 2、3 | shca_1 |
| DCU 4、5 | shca_2 |
| DCU 6、7 | shca_3 |

Prefill 和 Decode 两端都可以按照这个方式配置。

这样可以让多个 Rank 的 KVCache 通过多张 RDMA 网卡并行传输。

## 3.2 为什么需要注册显存

RDMA 网卡需要获得访问指定内存区域的能力，才能直接读取或者写入其中的数据。

因此，SGLang 会在服务初始化阶段，将 KVCache 显存池的信息提供给 Mooncake 进行注册。

注册的信息主要包括：

| 信息 | 作用 |
|---|---|
| KVCache 基地址 | 确定缓存池从哪里开始 |
| KVCache 总字节数 | 确定可访问的内存范围 |
| 每页字节数 | 用于后续计算页面地址 |
| 辅助数据缓冲区 | 存储首 token、采样结果等信息 |
| 附加状态缓冲区 | 存储 GDN、KDA 等模型状态 |

其中，基地址和总字节数用于底层内存注册，每页字节数等布局信息由 SGLang 用于组织传输。

注册后的效果可以理解为：

```text
Prefill DCU HBM                   Decode DCU HBM
┌──────────────────┐             ┌──────────────────┐
│                  │             │                  │
│   KVCache Pool   │             │   KVCache Pool   │
│                  │             │                  │
│   已注册内存区域  │             │   已注册内存区域  │
│                  │             │                  │
└────────┬─────────┘             └────────▲─────────┘
         │                                │
    RDMA 网卡 ─────── IB 网络 ─────── RDMA 网卡
```

**同一块 KVCache 显存池注册完成后，后续请求可以反复使用。**

每个新请求主要进行页面分配和索引交换，无须重新注册整个 KVCache 显存池。只有内存池发生变化、连接失效或服务重新初始化等情况，才需要重新处理相关注册。

这就将显存注册的固定开销分摊到了大量请求中。

对应源码：[mooncake_transfer_engine.py](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py:109)、[显存注册逻辑](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/raw_compat/srt/disaggregation/mooncake/conn.py:567)。

# 四、第三阶段：建立 Prefill 和 Decode 之间的连接

SGLang 将传输过程分为控制面和数据面。

| 类型 | 通信方式 | 传输内容 |
|---|---|---|
| 控制面 | HTTP | 服务发现、拓扑信息、Rank 地址 |
| 控制面 | ZMQ | 显存基地址、页号、请求信息、完成通知 |
| 数据面 | Mooncake RDMA | 实际 KVCache 和相关状态数据 |

这样设计的好处是，大规模 KVCache 数据不需要通过 HTTP、JSON 或 Python 对象进行序列化传输。

## 4.1 Bootstrap Server

Prefill 端会建立一个 Bootstrap Server，负责提供服务发现和连接建立功能。

Prefill 各个 Rank 会向 Bootstrap Server 注册自己的信息，主要包括：

- IP 地址和通信端口。
- TP Rank 和 TP Size。
- DP、CP、PP 等并行拓扑信息。
- KVCache Page Size。
- KVCache 数据类型。
- KVCache 内存布局。

Decode 端通过 Bootstrap Server 获取 Prefill 服务的信息，确定自己应该和哪些 Prefill Rank 建立连接。

以两端都是 TP8、DP1、PP1 的情况为例，通常采用一一对应的传输方式。

```text
Prefill                            Decode

Rank 0  ────────────────────────►  Rank 0
Rank 1  ────────────────────────►  Rank 1
Rank 2  ────────────────────────►  Rank 2
Rank 3  ────────────────────────►  Rank 3
Rank 4  ────────────────────────►  Rank 4
Rank 5  ────────────────────────►  Rank 5
Rank 6  ────────────────────────►  Rank 6
Rank 7  ────────────────────────►  Rank 7
```

每个 Rank 负责传输自己持有的 KVCache 数据。

不需要先将 8 个 Rank 的 KVCache 聚合到 Rank 0，再由 Rank 0 统一发送。

对于 Prefill 和 Decode 的注意力并行规模不一致的情况，SGLang 还存在按 Head 切片、多个 Rank 映射、MLA 副本选择等其他传输路径。

## 4.2 Session 注册及复用

Decode 第一次与某个 Prefill Rank 建立连接时，需要将自己的长期缓冲区信息发送给 Prefill。

其中包括：

- Mooncake Session ID。
- 各层 KVCache 的显存基地址。
- 各类状态缓冲区的基地址。
- 辅助数据缓冲区的基地址。
- 每页、每个状态槽的数据大小。
- TP Rank、层编号和布局信息。

Prefill 收到后，将这些信息保存在本地的连接管理表中。

后续请求如果仍然使用相同的连接和内存池，就可以复用这些信息。

这里有三个不同的概念需要区分。

| 信息 | 生命周期 | 是否每个请求都需要 |
|---|---|---|
| 显存注册 | 显存池生命周期 | 否 |
| Session 和缓冲区基地址注册 | 连接生命周期 | 通常不需要 |
| 请求目标页号和状态槽号 | 请求生命周期 | 需要 |

因此，**SGLang 原生路径本身已经具备连接和 Session 信息复用能力。**

对应源码：[连接管理及 Rank 映射](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/python/sglang/srt/disaggregation/common/conn.py:713)、[连接池复用](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/python/sglang/srt/disaggregation/common/conn.py:1824)。

# 五、第四阶段：Decode 预分配 KVCache 页面

这是整个 PD 分离传输过程中非常关键的一步。

## 5.1 同一个请求同时发送给 P 和 D

在这个版本的测试客户端中，一个推理请求会同时发送给 Prefill 和 Decode 两个服务。

两边的请求携带相同的 Bootstrap Room ID。

Room ID 可以理解为一次请求交接的唯一标识，帮助 Prefill 和 Decode 在大量并发请求中找到彼此对应的传输任务。

```text
                 Request A
                Room ID = 1001
                 /          \
                /            \
               ▼              ▼
         Prefill 节点       Decode 节点
         Room = 1001       Room = 1001
```

Prefill 负责准备计算，Decode 则提前准备接收空间。

## 5.2 Decode 提前分配目标页面

假设当前请求输入长度为 32768 tokens，每页 64 tokens。

在 Decode 没有命中可复用前缀的情况下，需要分配：

$$
32768 \div 64 = 512\ \text{Pages}
$$

Decode 从自己的 KVCache Pool 中申请 512 个物理页面，并建立请求与物理页面的映射关系。

例如：

| 逻辑页号 | Prefill 物理页号 | Decode 物理页号 |
|---:|---:|---:|
| 0 | 100 | 800 |
| 1 | 101 | 801 |
| 2 | 102 | 802 |
| 3 | 300 | 803 |
| 4 | 301 | 900 |
| 5 | 302 | 901 |

这里的 Prefill 和 Decode 物理页号完全可以不同。

只要它们对应相同的逻辑 token 位置即可。

除了 KVCache 页面，Decode 还需要根据模型类型分配：

- 请求管理槽位。
- 首 token 元数据槽位。
- 线性注意力状态槽位。
- 稀疏注意力索引缓冲区对应的存储位置。
- 其他模型需要的附加状态。

如果 Decode 当前没有足够的显存，请求会继续留在预分配队列中等待。

## 5.3 Decode 告诉 Prefill 应该写到哪里

目标页面分配完成后，Decode 通过 ZMQ 将本次请求的目标信息发送给 Prefill。

主要包括：

| 信息 | 示例 |
|---|---|
| Room ID | 1001 |
| Session ID | Decode 对应的 Mooncake 会话 |
| 目标物理页号 | 800、801、802、803、900、901…… |
| 辅助数据槽号 | 15 |
| 线性注意力状态槽号 | 36 |
| Decode 已缓存的前缀长度 | 0 或实际命中长度 |

由于 Prefill 已经知道 Decode 的显存基地址和每页大小，因此只需要获得目标页号，即可计算远端写入地址。

**Decode 预先决定数据最终存放的位置，Prefill 负责向这些位置写入数据。**

这种方式也称为发送端主动写入，即 Push 模式。

对应源码：[Decode 预分配逻辑](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/raw_compat/srt/disaggregation/decode.py:1385)、[请求元数据发送逻辑](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/raw_compat/srt/disaggregation/mooncake/conn.py:3497)。

# 六、第五阶段：Prefill 计算 KVCache 并生成传输任务

## 6.1 Prefill 计算 KVCache

Prefill 节点执行输入 prompt 的模型前向计算。

对于普通注意力模型，每一层都会根据输入 Hidden States 计算 Q、K、V。

其中：

- Q 用于当前注意力计算。
- K 和 V 保存到 KVCache 中，供后续 Decode 使用。

因此，Prefill 完成后，需要将各层历史 token 对应的 KVCache 交给 Decode。

同时，Prefill 通常还会计算并采样出第一个输出 token。

Decode 接收到历史 KVCache 和首 token 后，就能够继续生成后面的 token，无须重新执行整个输入序列的 Prefill 计算。

## 6.2 Prefill 支持分块计算和分块发送

SGLang 支持 Chunked Prefill，可以把长输入划分为多个计算块。

例如，假设输入为 32K，Chunked Prefill 设置为 8K。

那么可以划分为四个 Chunk。

| Chunk | Token 范围 | 对应页数 |
|---|---|---:|
| Chunk 1 | 0～8191 | 128 |
| Chunk 2 | 8192～16383 | 128 |
| Chunk 3 | 16384～24575 | 128 |
| Chunk 4 | 24576～32767 | 128 |

当前 Chunk 计算完成后，已经生成的 KVCache 可以交给后台传输线程。

Prefill 调度器可以继续执行下一个 Chunk 的计算。

理想情况下，执行时序如下。

```text
时间 ─────────────────────────────────────────────►

Prefill 计算
        [计算 Chunk1][计算 Chunk2][计算 Chunk3][计算 Chunk4]

RDMA 传输
                    [发送 Chunk1][发送 Chunk2][发送 Chunk3][发送 Chunk4]

Decode
                                                          [开始推理]
```

这种方式可以实现部分计算与通信重叠。

具体重叠程度取决于调度方式、输入长度、Bootstrap 是否完成以及传输线程的执行情况。

该版本 raw 启动脚本中配置的 Chunked Prefill 为 32768，因此上述 8K 是用于解释机制的示例。

## 6.3 为什么要按整页发送

假设某个 Chunk 计算完成了 10000 个 token。

每页 64 tokens，则：

$$
10000 = 156 \times 64 + 16
$$

其中有 156 个完整页面，剩余 16 个 token 位于未填满的页面。

对于非最后一个 Chunk，SGLang 会优先发送已经完整的 156 个页面，将剩余部分留给下一次传输。

原因是下一次 Prefill 计算还可能继续写入这个未完成的页面，提前发送会导致 Decode 收到尚未完成的数据。

最后一个 Chunk 才会处理剩余尾页。

## 6.4 如何保证计算完成后再发送

DCU 上的模型计算通常是异步执行的。

CPU 已经提交计算任务，并不意味着 DCU 已经完成了 KVCache 写入。

因此，SGLang 会通过设备 Event 建立计算和传输之间的依赖关系。

```text
DCU 执行 Prefill
        │
        ▼
写入本地 KVCache
        │
        ▼
记录计算完成 Event
        │
        ▼
传输线程等待 Event
        │
        ▼
允许 RDMA 读取 KVCache
```

这样可以避免 RDMA 网卡读取仍然处于计算或写入过程中的缓存。

对应源码：[Prefill 分块发送逻辑](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/raw_compat/srt/disaggregation/prefill.py:2475)。

# 七、第六阶段：Mooncake 如何通过 RDMA 传输 KVCache

这一部分是 SGLang 原生传输的核心，也是理解 raw 为什么有时比 KVServe 压缩传输更快的关键。

## 7.1 根据页号直接计算源地址和目标地址

假设某一层 KVCache 在 Prefill 和 Decode 显存中的起始地址分别为：

- Prefill 基地址为 $P_{\text{base}}$。
- Decode 基地址为 $D_{\text{base}}$。
- 每页字节数为 $S$。

对于 Prefill 物理页 $i$，Decode 物理页 $j$，实际传输的地址为：

源地址：$P_{\text{base}} + i \times S$

目标地址：$D_{\text{base}} + j \times S$

因此，一次数据传输只需要确定三个核心参数。

| 参数 | 含义 |
|---|---|
| Source Address | Prefill 本地显存地址 |
| Destination Address | Decode 远端显存地址 |
| Length | 需要传输的字节数 |

Mooncake 根据这些参数执行远程内存写入。

这个过程中，SGLang 无须将实际 KVCache 内容复制到 Python 或 CPU 内存中进行处理。

CPU 主要负责准备页号、地址和传输描述信息。

## 7.2 连续页面合并

如果一个请求有 512 个页面，逐页调用 RDMA 传输接口，会产生大量提交开销。

因此，SGLang 原生实现会对连续物理页面进行合并。

需要注意的是，**源页面和目标页面必须同时连续，才能合并成一个连续传输块。**

例如：

| 逻辑页 | Prefill 物理页 | Decode 物理页 |
|---:|---:|---:|
| 0 | 100 | 800 |
| 1 | 101 | 801 |
| 2 | 102 | 802 |
| 3 | 103 | 803 |
| 4 | 300 | 900 |
| 5 | 301 | 901 |
| 6 | 302 | 902 |
| 7 | 500 | 1000 |

原本需要描述 8 个独立页面。

经过连续页合并后，只需要描述以下 3 个传输块。

| 传输块 | 源起始页 | 目标起始页 | 连续页数 |
|---|---:|---:|---:|
| Block 1 | 100 | 800 | 4 |
| Block 2 | 300 | 900 | 3 |
| Block 3 | 500 | 1000 | 1 |

示意图如下。

```text
Prefill HBM                         Decode HBM

Page 100 ┐                         ┌ Page 800
Page 101 │                         │ Page 801
Page 102 ├────── Block 1 ─────────►├ Page 802
Page 103 ┘                         └ Page 803

Page 300 ┐                         ┌ Page 900
Page 301 ├────── Block 2 ─────────►├ Page 901
Page 302 ┘                         └ Page 902

Page 500 ─────── Block 3 ─────────►  Page 1000
```

连续页合并不会减少 KVCache 的实际字节数，但可以减少：

- 传输描述符数量。
- CPU 地址计算和提交开销。
- 底层小块数据传输的管理开销。
- Mooncake 处理传输任务的开销。

如果一个请求的 512 个页面在两端都完全连续，那么对于某一个独立的层缓冲区，理论上只需要一个连续传输块。

对应源码：[连续页面合并算法](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/python/sglang/srt/disaggregation/common/utils.py:233)。

## 7.3 将多个层的 KVCache 合并成一次批量提交

除了连续页合并，SGLang 还会进一步进行跨层批量提交。

以该版本 Qwen3.8 的 12 个全注意力层为例。

每层分别存储 K 和 V，因此一个 Rank 具有 24 个主 KV 缓冲区。

假设每个缓冲区经过连续页合并后，都产生 3 个传输块。

那么一个请求的主 KVCache 需要：

$$
12 \times 2 \times 3=72\ \text{个传输块}
$$

SGLang 可以将这 72 个传输块的源地址、目标地址、长度整理成三个地址列表，一次性提交给 Mooncake。

```text
Layer 0 K ── 3 个传输块 ──┐
Layer 0 V ── 3 个传输块 ──┤
Layer 1 K ── 3 个传输块 ──┤
Layer 1 V ── 3 个传输块 ──┤
                         ├──► Mooncake Batch Transfer
        ...              │
Layer 11 K ─ 3 个传输块 ──┤
Layer 11 V ─ 3 个传输块 ──┘
```

在默认的普通显存池路径下，同一个 Chunk 的主 KVCache 可以跨层合并提交。

如果启用了特殊内存池，代码也支持通过线程池按层并行提交。

需要区分的是，一次批量 API 调用并不代表底层只发送一个 RDMA 网络包。Mooncake 仍然需要根据各个地址范围和底层传输限制执行实际的数据搬运。

这种机制的关键优势是：

**合并的是传输描述符，无须额外复制和拼接 KVCache 本身。**

对应源码：[主 KVCache 批量传输实现](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/raw_compat/srt/disaggregation/mooncake/conn.py:900)。

## 7.4 RDMA 直接写入 Decode 的目标缓存

在当前跨节点 RDMA 路径及设备支持直接访问的条件下，主 KVCache 的数据流如下。

```text
Prefill DCU HBM
       │
       │ RDMA 网卡直接读取
       ▼
Prefill RDMA 网卡
       │
       │ InfiniBand 网络
       ▼
Decode RDMA 网卡
       │
       │ 直接写入目标地址
       ▼
Decode DCU HBM
       │
       ▼
模型直接使用 KVCache
```

从 SGLang 这一层来看，主 KVCache 的正常直接传输路径不需要以下处理。

| 操作 | 原生直接传输是否需要 |
|---|---|
| 将 KVCache 复制到 CPU | 不需要 |
| 将分散的 KVCache Gather 到临时连续显存 | 不需要 |
| KVCache 额外量化 | 不需要 |
| KVCache 压缩编码 | 不需要 |
| 压缩数据包组装 | 不需要 |
| Decode 解压缩 | 不需要 |
| Decode 反量化 | 不需要 |
| 解压结果 Scatter 写回原生 KVCache | 不需要 |

这也是原生路径通常被称为直接传输、零中间拷贝路径的原因。KVCache 仍然需要经过网卡和网络完成实际的数据搬运。

## 7.5 原生传输到底是同步还是异步

这里需要从两个层面理解。

**从 SGLang 调度器角度看，传输是异步的。**

Prefill 调度器将传输任务放入后台队列后，可以继续调度其他请求或计算后续 Chunk。

**从 Mooncake 传输线程角度看，批量写入接口是同步的。**

后台传输线程提交一批 RDMA 写入任务后，会等待这批任务完成，再继续执行后续操作。

该版本源码中，传输队列默认数量为 4，每个队列由后台 Worker 处理，并配有线程池。

```text
Prefill Scheduler
        │
        ├── Request A ──► Queue 0 ──► Worker 0 ──► RDMA
        │
        ├── Request B ──► Queue 1 ──► Worker 1 ──► RDMA
        │
        ├── Request C ──► Queue 2 ──► Worker 2 ──► RDMA
        │
        └── Request D ──► Queue 3 ──► Worker 3 ──► RDMA
```

上图展示的是不同队列可以并行工作的情况。实际代码会根据目标 Session 进行队列分配，同一组目标 Session 的请求通常会进入同一个队列，因此不会保证四个请求同时使用四个 Worker。

这种设计使得模型计算与数据传输能够部分重叠，同时也保证传输任务的顺序和状态管理。

对应源码：[传输线程初始化](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/raw_compat/srt/disaggregation/mooncake/conn.py:237)、[后台传输 Worker](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/raw_compat/srt/disaggregation/mooncake/conn.py:2108)。

# 八、原生传输除了 KVCache，还需要传输哪些数据

对于普通 Transformer，主要传输每一层的 K 和 V。

但对于 Qwen3.8、GLM-5.3-Flash 这些混合注意力模型，仅传输主 KVCache 无法保证 Decode 正确继续执行。

## 8.1 Qwen3.8 的传输内容

你指定的 1213 版本针对原生 SGLang 增加了必要的状态兼容处理。

| 数据类型 | 主要作用 | 组织方式 |
|---|---|---|
| Main KV | 全注意力层历史 K、V | 按 Page |
| QSA Pages | 稀疏注意力索引数据 | 按 Page |
| QSA Ring | 稀疏注意力环形缓存和位置状态 | 按请求槽位 |
| QSA FP8 | 可选的 FP8 索引缓存 | 按 Page |
| GDN Recurrent | 线性注意力递归状态 | 按状态槽位 |
| GDN Conv | 线性注意力卷积状态 | 按状态槽位 |
| PLE | N-gram 和短卷积等上下文状态 | 按槽位 |
| Aux | 首 token、缓存命中信息、采样信息 | 按元数据槽位 |

这里的 raw 基线保留原生传输机制，同时补充了厂商镜像中缺失的部分状态注册和传输逻辑。

## 8.2 GLM-5.3-Flash 的传输内容

根据该版本的 GLM 适配指南，GLM-5.3-Flash 包含 45 层，其中 11 层为稀疏 MLA，34 层为 KDA 线性注意力。

其需要关注的缓存主要有以下几类。

| 数据类型 | 作用 | 数据量变化 |
|---|---|---|
| MLA KV Latent | 保存历史注意力所需的潜在表示 | 随输入长度增长 |
| 稀疏注意力 Index | 支持历史 token 的稀疏检索 | 随输入长度及池化方式变化 |
| KDA Recurrent State | 保存线性注意力累积状态 | 主要由模型结构决定 |
| KDA Conv State | 保存短卷积历史窗口 | 主要由模型结构决定 |
| MTP Draft KV | 推测解码使用的附加缓存 | 取决于 MTP 配置 |
| Aux | 首 token、采样等信息 | 相对较小 |

GLM 与普通 MHA 模型的一个重要区别是，MLA 通常将历史信息存储在一个组合缓存中，每层可以对应一个主要 KV 缓冲区。

SGLang 的 Mooncake 传输实现支持这两种不同的布局。

```text
普通 MHA/GQA                      MLA

Layer 0 K Buffer                 Layer 0 KV Buffer
Layer 0 V Buffer
Layer 1 K Buffer                 Layer 1 KV Buffer
Layer 1 V Buffer
Layer 2 K Buffer                 Layer 2 KV Buffer
Layer 2 V Buffer
```

对于 KDA 这类线性注意力层，还需要传输请求最终的递归和卷积状态，才能保证 Decode 从正确的历史状态继续执行。

这些附加状态通常在最后一个 Chunk 发送时统一处理。

对应资料：[Qwen 原生状态兼容层](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/raw_compat/qwen_raw_state_compat.py)、[GLM-5.3-Flash 适配指南](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/GLM_5_3_FLASH_PORTING.md)。

# 九、第七阶段：传输完成后 Decode 如何开始推理

## 9.1 发送最后一个 Chunk

正常的主 KVCache 传输过程中，中间 Chunk 主要发送已经完成的 KVCache 页面。

当发送最后一个 Chunk 时，Prefill 还需要处理附加状态和辅助元数据。

整体顺序如下。

```text
发送最后一批主 KVCache
           │
           ▼
发送模型附加状态
  GDN / KDA / QSA 等
           │
           ▼
发送辅助数据 Aux
           │
           ▼
确认 Mooncake 传输成功
           │
           ▼
向 Decode 发送完成通知
```

辅助数据中包含：

- Prefill 生成的第一个输出 token。
- Prefill 缓存命中的 token 数量。
- 请求对应的 Room ID。
- 可选的 Logprob 信息。
- 可选的推测解码信息和 Hidden States。

## 9.2 传输状态管理

SGLang 使用一套状态机制追踪每个请求的传输进度。

| 状态 | 含义 |
|---|---|
| Bootstrapping | 正在建立请求连接、交换目标信息 |
| WaitingForInput | 已完成必要的连接准备，等待数据 |
| Transferring | 数据传输中或等待数据就绪 |
| Success | 相关数据传输成功 |
| Failed | 传输失败 |

在常规直接 RDMA 传输路径中，Prefill 会在完成最后一批主 KV、附加状态和辅助数据传输后，向 Decode 发送最终成功通知。

**通常不需要每传输一个页面，就让 Decode 返回一个应用层 ACK，再发送下一页。**

底层 RDMA 自身的完成机制，以及某些特殊 Staging 和 Hidden State 路径的确认机制，仍然存在。

## 9.3 多卡如何保证接收完整

以双端 TP8 为例，Decode 必须保证所有相关 Rank 的 KVCache 都已经接收完成，才能安全进入下一步推理。

例如：

| Decode Rank | 传输状态 |
|---|---|
| Rank 0 | Success |
| Rank 1 | Success |
| Rank 2 | Success |
| Rank 3 | Success |
| Rank 4 | Success |
| Rank 5 | Success |
| Rank 6 | Transferring |
| Rank 7 | Success |

即使其余 7 个 Rank 已经完成，整个请求仍然需要等待 Rank 6。

SGLang 会通过跨 Rank 的状态归约，使参与计算的 Rank 对请求状态达成一致。

同时，Decode 还会检查元数据中的 Room ID，确认接收到的数据属于当前请求，避免错误使用其他请求的缓存。

因此，多卡传输的最终完成时间通常受最慢 Rank 的影响。

## 9.4 Decode 直接使用接收到的 KVCache

由于之前已经完成目标显存预分配，而且 RDMA 已经直接把数据写入目标缓存池，因此 Decode 无须再次搬运主 KVCache。

Decode 只需要完成请求状态提交、准备模型执行所需的元数据，并将请求加入 Decode Batch。

```text
收到传输成功通知
        │
        ▼
检查所有 Rank 是否完成
        │
        ▼
校验 Room ID 和辅助数据
        │
        ▼
取得 Prefill 生成的首 token
        │
        ▼
构建已完成 Prefill 的请求状态
        │
        ▼
加入 Decode Running Batch
        │
        ▼
生成第二个及后续 token
```

Prefill 端确认传输成功后，也可以解除该请求占用的缓存引用，允许相关页面被缓存管理器保留复用或回收。

对应源码：[Decode 传输完成处理](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/raw_compat/srt/disaggregation/decode.py:2993)、[跨 Rank 状态同步](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/raw_compat/srt/disaggregation/utils.py:191)。

# 十、开启共享前缀后，原生 KVCache 是怎么传输的

这一部分与你之前的性能测试关系非常大。

**Prefill 命中共享前缀缓存，并不意味着 Prefill 到 Decode 的 KVCache 传输量会相应减少。**

需要分别考虑 Prefill 和 Decode 两端的缓存情况。

## 10.1 Prefill 命中，Decode 未命中

假设测试条件如下。

| 参数 | 数值 |
|---|---:|
| 输入长度 | 32768 tokens |
| 共享前缀 | 32640 tokens |
| 新增输入 | 128 tokens |
| Page Size | 64 |
| 前缀页数 | 510 |
| 新增页数 | 2 |

Prefill 已经缓存了前面 32640 个 token，因此只需要计算新增的 128 个 token。

但是，如果 Decode 没有缓存这段历史前缀，仍然需要获得完整的 32768 tokens 对应的 KVCache。

```text
Prefill
┌───────────────────────────────┬─────────┐
│ 已缓存前缀 32640 tokens        │ 新增128 │
│ 无须重复计算                   │ 需计算  │
└───────────────────────────────┴─────────┘
                │                    │
                │ 510 Pages          │ 2 Pages
                ▼                    ▼
Decode
┌───────────────────────────────┬─────────┐
│ 接收全部前缀 KVCache           │ 接收新增 │
└───────────────────────────────┴─────────┘
```

此时：

- Prefill 实际新增计算量为 128 tokens。
- Prefill 到 Decode 的主 KVCache 传输量仍然对应 32768 tokens。
- 实际传输页面数量仍为 512 页。

该版本 raw 基线的启动配置正是 Prefill 开启缓存、Decode 关闭 Radix Cache。

因此，这种测试条件下共享前缀主要减少 Prefill 计算量。

## 10.2 Prefill 和 Decode 都命中共享前缀

如果 Decode 开启了兼容的前缀缓存复用功能，并且已经命中了 32640 tokens，那么 Decode 可以将命中的前缀长度告诉 Prefill。

Prefill 根据 Decode 返回的前缀长度，跳过已经存在的主 KVCache 页面。

```text
Prefill
┌───────────────────────────────┬─────────┐
│ 已缓存前缀 32640 tokens        │ 新增128 │
└───────────────────────────────┴────┬────┘
                                    │
                               只传 2 Pages
                                    │
                                    ▼
Decode
┌───────────────────────────────┬─────────┐
│ 本地已有前缀 KVCache           │ 接收新增 │
└───────────────────────────────┴─────────┘
```

理论上，主 KVCache 的传输量变化如下。

| 指标 | Decode 未命中 | Decode 命中 |
|---|---:|---:|
| 输入长度 | 32768 | 32768 |
| Prefill 新增计算 token | 128 | 128 |
| 需要传输的主 KV token | 32768 | 128 |
| 需要传输的主 KV 页面 | 512 | 2 |
| 主 KV 传输量占比 | 100% | 0.39% |
| 主 KV 传输量减少比例 | — | **99.61%** |

这只是主 KVCache 的理论减少比例。模型附加状态、索引缓存和辅助信息可能仍然需要单独传输。

从源码来看，SGLang 的通用 PD 框架已经具备 Decode 前缀匹配、锁定命中页面、返回前缀长度以及按增量页面发送的机制。具体模型还需要满足相应的缓存复用约束。

## 10.3 Prefill 还支持提前发送已缓存的前缀

即使 Decode 没有命中缓存，SGLang 也可以利用 Prefill 已经存在的前缀 KVCache，提前启动传输。

例如，Prefill 已命中 32640 tokens，只剩 128 tokens 需要计算。

普通串行流程如下。

```text
计算新增128 tokens
        │
        ▼
传输全部32768 tokens KVCache
        │
        ▼
Decode
```

原生框架支持的提前发送流程如下。

```text
时间 ─────────────────────────────────────────►

Prefill 计算
        [计算新增128 tokens]

RDMA
        [发送32640 tokens前缀 KVCache][发送新增 KV]

Decode
                                      [开始推理]
```

源码中的提前发送逻辑会在模型本轮前向计算之前尝试提交已驻留设备、符合页面对齐要求的前缀 KVCache。

这种优化减少的是计算和传输串行等待的时间，不会减少前缀的实际传输字节数。

对应源码：[提前发送缓存前缀](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/raw_compat/srt/disaggregation/prefill.py:2436)、[Decode 前缀匹配](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/sglang/raw_compat/srt/disaggregation/decode.py:910)。

# 十一、以 32K 输入为例，原生传输的数据量有多大

以该版本 Qwen3.8 TP8 的原生缓存布局为例，其性能验收脚本中明确使用了如下数据量。

| 参数 | 数值 |
|---|---:|
| 主注意力层数 | 12 |
| 每 Rank 的 KV Head 数 | 1 |
| Head Dimension | 256 |
| KVCache 类型 | FP8 |
| 每页 token 数 | 64 |
| 每 Rank 每页主 KV 大小 | 393216 Bytes |
| 每 Rank 每页 QSA 索引大小 | 49152 Bytes |

其中，每个 Rank 的主 KVCache 每页大小为：

$$
12\times 2\times64\times256\times1
=393216\ \text{Bytes}
$$

32K 输入对应 512 页，因此每个 Rank 需要传输的主 KVCache 为：

$$
512\times393216=192\ \text{MiB}
$$

整个 TP8 的主 KVCache 传输量为：

$$
192\times8=1536\ \text{MiB}
$$

再加上 QSA：

$$
512\times49152\times8=192\ \text{MiB}
$$

可以得到以下理论数据量。

| 数据类型 | 单 Rank | TP8 合计 |
|---|---:|---:|
| 主 KVCache | 192 MiB | 1536 MiB |
| QSA 索引页 | 24 MiB | 192 MiB |
| 合计 | 216 MiB | 1728 MiB |

**单个 32K 请求，仅主 KVCache 和 QSA 索引页就需要传输约 1.69 GiB。**

如果按照你之前采用的每波 20 个请求，并且 Decode 没有前缀复用，则仅这两类数据的传输量就达到：

$$
1.6875\times20=33.75\ \text{GiB}
$$

此外，还需要传输 GDN、卷积状态、PLE 和其他辅助数据。

以上数字根据该版本 Qwen 的缓存布局计算，不能直接作为 GLM-5.3-Flash 的实际传输量。

计算依据：[raw_clean_analyze.py](/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1213/kvserve-dcu-release/benchmarks/common/retained/raw_clean_analyze.py:40)。

# 十二、为什么 SGLang 原生传输有时比 KVServe 量化压缩更快

结合前面的传输原理，可以看到，SGLang 原生数据传输路径本身已经比较精简。

两种方式的主要数据流如下。

```text
SGLang RAW
─────────────────────────────────────────────

Prefill KVCache
       │
       ▼
连续页面合并
       │
       ▼
生成批量传输地址
       │
       ▼
RDMA 直接写入远端 KVCache
       │
       ▼
Decode 使用
```

```text
KVServe 典型量化压缩传输
─────────────────────────────────────────────

Prefill KVCache
       │
       ▼
Gather 分散数据
       │
       ▼
量化、压缩、打包
       │
       ▼
压缩数据缓冲区
       │
       ▼
RDMA 传输
       │
       ▼
Decode 压缩数据缓冲区
       │
       ▼
解压缩、反量化
       │
       ▼
Scatter 写回原生 KVCache
       │
       ▼
Decode 使用
```

两者的主要区别如下。

| 对比项 | SGLang 原生 RAW | KVServe 量化压缩 |
|---|---|---|
| 显存提前注册 | 支持 | 支持 |
| Session 复用 | 支持 | 取决于具体实现 |
| 连续页合并 | 支持 | 取决于具体实现 |
| 跨层批量提交 | 支持 | 取决于具体实现 |
| 额外量化编码 | 无 | 有 |
| 额外解码恢复 | 无 | 有 |
| 中间数据缓冲区 | 主 KV 直接路径无需额外缓冲区 | 通常需要 |
| 写入最终 KVCache | RDMA 直接写入 | 通常需要恢复写回 |
| 网络传输量 | 较大 | 较小 |
| 额外 HBM 读写 | 较少 | 较多 |
| 额外算子执行 | 较少 | 较多 |
| 计算与传输重叠 | 支持 | 取决于流水线实现 |
| 应用层逐帧 READY/ACK | 常规直接路径不需要 | 取决于传输协议 |

如果暂时忽略计算和通信重叠，将原生传输时间简化为：

$$
T_{\text{raw}}=T_{\text{调度}}+T_{\text{地址组织}}+T_{\text{RDMA}}+T_{\text{完成同步}}
$$

将压缩传输时间简化为：

$$
T_{\text{kvserve}}=
T_{\text{调度}}
+T_{\text{编码}}
+T_{\text{压缩后RDMA}}
+T_{\text{恢复}}
+T_{\text{额外同步}}
$$

那么，KVServe 要获得端到端性能提升，必须满足：

$$
\boxed{
\text{网络传输节省的时间}
>
\text{额外编码时间}+\text{恢复时间}+\text{额外同步时间}
}
$$

实际执行中，还需要考虑这些操作有多少能够与模型计算和其他传输任务重叠，最终影响的是请求关键路径上的等待时间。

举一个假设的例子。

| 耗时组成 | RAW | KVServe |
|---|---:|---:|
| 编码耗时 | 0 ms | 15 ms |
| RDMA 耗时 | 50 ms | 10 ms |
| 恢复耗时 | 0 ms | 20 ms |
| 调度及同步耗时 | 3 ms | 15 ms |
| 合计 | **53 ms** | **60 ms** |

尽管 KVServe 实现了 5 倍网络数据压缩，传输阶段的总耗时仍然可能增加。

这也解释了为什么之前某些测试中，KVServe 的实际压缩比已经很高，但 TTFT 和吞吐依然不如 raw。

**SGLang 原生传输最值得关注的五个设计点是：**

1. **显存池提前注册**，避免每个请求重复注册显存。
2. **Decode 预分配最终目标页面**，允许 Prefill 直接写入模型使用的缓存位置。
3. **连续页面合并和跨层批量提交**，减少大量小粒度传输的管理成本。
4. **后台传输线程和提前发送缓存前缀**，实现计算与通信重叠。
5. **常规路径按请求完成通知**，避免引入额外的逐页应用层握手。

这五点共同构成了 SGLang 原生 KVCache 传输路径的性能基础。