# KVServe P/D原始trace阅读指南

以本轮KVServe＋G1、G3关闭的原始trace为例。实际请求为64K输入、1024输出；P chunk=8192，P缓存关闭，D graph开启、实际每rank BS8。按服务实例数，这是1P1D：P占一个节点，单个D实例跨两个节点。历史目录名1p2d采用节点数口径。

## 1. 先打开哪些文件

| 用途 | 原文件链接 |
|---|---|
| P rank0，f14r1n16 | [P_rank0_full.trace.json.gz](../1p2d-trace-kv-g1-g3off-64k-noprefix-bs8-r13-r16-r09/selected/P_rank0_full.trace.json.gz) |
| D rank0，a14r4n13 | [D0_rank0_full.trace.json.gz](../1p2d-trace-kv-g1-g3off-64k-noprefix-bs8-r13-r16-r09/selected/D0_rank0_full.trace.json.gz) |
| D rank8，a14r4n09 | [D1_rank8_full.trace.json.gz](../1p2d-trace-kv-g1-g3off-64k-noprefix-bs8-r13-r16-r09/selected/D1_rank8_full.trace.json.gz) |

selected下是原文件符号链接；全部原文件在对应full_capture目录。初学可先看[P0和D0]，再检查D1和迟到rank。50–56MiB的[较小D浏览文件](../1p2d-trace-kv-g1-g3off-64k-noprefix-bs8-r13-r16-r09/view_selected/)裁去了早期等待和后段生成，只适合局部练习；分析尾部和整段耗时应使用full原文件。

可使用[Perfetto UI](https://ui.perfetto.dev/)。通过Open trace file或拖入文件加载；选择事件后F聚焦选中范围，W/S缩放，A/D平移。点击事件，详情显示在Current Selection中。这些操作见[官方UI文档](https://perfetto.dev/docs/visualization/perfetto-ui)。如本地查看器不识别gzip，可先解压一份JSON副本，原文件保留。

先分别查看单个rank，掌握其轨道与阶段，再跨rank对齐。CPU嵌套层数、GPU stream数量、事件颜色各有含义；颜色本身不能判断性能好坏。

## 2. 最值得看的六类元素

| 元素 | 在本轮搜索什么 | 主要回答什么问题 |
|---|---|---|
| 阶段/步骤标记 | DIAG_STEP，mode=EXTEND/DECODE/IDLE，local_bs | 当前处于什么阶段、实际batch多少、在比较同一种工作吗？ |
| CPU函数与算子 | run_batch、aten::…、alloc_extend、compile | CPU在准备数据、提交GPU任务、编译，还是等待？ |
| GPU kernel | glm_encode、glm_decode、GEMM、sparse_attn、KDA | GPU实际执行了什么、单次多久、重复几次？ |
| GPU memcpy | HtoD、DtoH、DtoD，bytes，stream | 搬什么数据，是否有小拷贝/同步或中间暂存？ |
| 模型通信 | ncclDevKernel…、deep_ep::…dispatch/combine | TP/CP/EP协作是否占时，是否在等迟到rank？ |
| 间隔与尾部 | 相邻step间距、hipEventSynchronize、小batch/IDLE | 单步外还有什么停顿，最后是谁拖住整组？ |

CPU算子有Call stack时，在选中事件详情/Arguments里查看。它表示调用来源；并不意味着该CPU算子的duration都是CPU执行指令的时间，也可能包含等待GPU。

同名DIAG_STEP可能出现在CPU user_annotation与GPU gpu_user_annotation轨道。比较前先确认轨道和类别；两者不一定覆盖完全相同的异步执行范围。

## 3. P端：先看prefill，再看编码和交接

### 练习A：一个prefill子步

打开P rank0原文件，搜索并定位CPU轨道上的：

	DIAG_STEP mode=EXTEND local_bs=1 forward=966 model_step=966

这个子步CPU区间约459.07ms，下一个EXTEND开始距它约468.97ms。

- local_bs=1表示这一子步处理一条序列。
- 8192是本轮chunk上限。64K请求分块完成prefill，单个EXTEND不等于完整64K请求。
- 在相同时间范围展开GPU stream，能看到多层计算及通信，不是只有一个模型kernel。
- 可搜索DeepGemm_W8A8、sparse_attn_fwd_kernel、flash_kda、ncclDevKernel_AllGather、ReduceScatter、deep_ep::intranode等。这些名称在本轮P原文件中实际存在。

先观察连续几个子步的周期是否接近，再放大某个变慢子步。CPU区间变长时，查看CPU调用栈和同期GPU：可能是提交/准备变慢，也可能是等待GPU完成。不要只看一个最宽的框就下结论。

### 练习B：G1编码

搜索GPU kernel glm_encode，选择其中一次并放大。它是P生成原生FP8 KV后的额外传输编码，融合gather、原生FP8恢复、MixHQ量化和位打包。当前P rank0原文件抓到7次，其余P rank各4次；采集窗口只有10个prefill子步，没有覆盖全部140请求的全部编码。

编码由传输后台路径触发，可能位于另一CPU线程/GPU stream。它不必嵌套在同一条CPU DIAG_STEP框中。可结合glm_pd.py:send_chunk、glm_frames.py:encode、glm_hip_codec.py:encode的调用和发送日志查看；索引准备、Draft原生搬运、同步、READY/ACK都不等于glm_encode本体。

P侧AllGather/ReduceScatter/DeepEP是模型内部并行通信；P→D KV RDMA是另一条路径。GPU memcpy和模型通信kernel都不能直接当作KV网络传输量。

## 4. D端：按恢复、稳定生成、长尾三个区域看

### 练习C：输入KV恢复

打开D rank0原文件，搜索GPU kernel glm_decode。

- 本文件64次，GPU累计21.607ms；不是每轮模型生成都调用一次。
- 首次墙钟12:34:15.731390，末次结束12:34:50.875636。
- 首个BS8模型步骤为12:35:47.972409，最后一次恢复早约57.10秒。
- 第一处位于GPU stream218，单次0.431519ms；其他部分约0.0555ms。

这里的墙钟为北京时间；查看器可能显示trace相对时间。搜索kernel并用F聚焦更直接。事件零散是因为分帧、分P rank、分请求到达。本轮等待全部140份KV就绪后才放行模型，因此glm_decode与后续graph分开。完整位置见[GLM_DECODE_LOCATION.md](GLM_DECODE_LOCATION.md)。

附近一个真实窗口的memcpy为：

| 方向/大小 | 本例含义 |
|---|---|
| HtoD 328B | 41个目标页索引×8B |
| DtoH 36B | frame header回读CPU进行解析检查 |
| HtoD 88B | 11层的int64偏移表 |
| 两次DtoD，各1,385,472B | Draft原生payload和scatter暂存，41页×64token×528B |

[原始邻域事件](restore_memcpy_neighborhood.json)和实际restore源码支持这些对应关系。小拷贝字节少，也应关注同步/调用成本；DtoD可能反映额外暂存。RDMA直接写GPU的字节不一定以这些Memcpy事件呈现。

### 练习D：真正的BS8模型生成

在D rank0原文件搜索CPU步骤：

	DIAG_STEP mode=DECODE local_bs=8 forward=1860 model_step=1860

它是第80个真实BS8步骤，CPU区间81.514ms，相邻BS8起点间隔84.188ms；对应3次graph launch、约2030个GPU kernel。

1. 先看此步骤和前后几个步骤的间隔，建立稳定基线。本轮约83ms/轮。
2. 看CPU运行时的hipGraphLaunch。它的duration是主机API调用时间，不是graph的全部GPU执行时间。
3. 展开GPU stream查看GEMM、attention、DeepEP dispatch/combine、quant/norm/mHC等实际kernel。
4. 当前开启MTP，一轮可能推进多个token；三次graph launch与draft/verify流程有关。不能把83ms/轮直接称作83ms/token。

TPOT应取请求的(末token到达−首token到达)/(输出数−1)，或结合每轮推进量与停顿解释。CPU步骤、GPU kernel之和、相邻步骤周期、客户端TPOT是不同口径。

第一轮BS8约1.4秒，包含初始化/编译。评价稳定计算时与后面的普通步骤分开；评价用户完整体验时，这些停顿仍需计入。

### 练习E：找一个慢步骤的真正发起点

在D rank0搜索model_step=1892，即第112个BS8步骤：该rank CPU步骤约485ms，可见约456ms的hipEventSynchronize。

下一步不能只得出“synchronize慢”。打开同组D rank11原文件，在相同时间范围检查CPU栈：allocator.alloc_extend→Triton compile约457ms发生在其模型提交前。其他rank等待它到达后续协作。这才是本次找到的停顿发起点之一。

DeepEP通信kernel变长也可能包含等待迟到peer，不等于网络带宽下降。关联箭头可辅助定位；本轮ROCtracer存在duplicate-flow日志，判断时仍需核对时间、stream及重复模式。

### 练习F：看尾部，不要只盯rank0

BS8步骤结束后继续向右看：batch会减小，一些rank进入IDLE。IDLE表示该rank本地没有真实生成请求；同一D服务的其他rank可能仍在生成，它仍可能参与EP/DP协作。

本轮rank12有明显长尾，请求138做了342轮MTP验证。应结合rank12及客户端请求日志查看最后完成时间。只看rank0的IDLE，不能判断整个D服务已空闲。

## 5. 每次点击事件，固定检查这些字段

| 字段 | 读法 |
|---|---|
| name | 先确认是模型计算、codec、搬运还是通信 |
| category/track | 区分CPU、cuda_runtime、kernel、gpu_memcpy、user_annotation |
| 起点与duration | 看单次耗时，以及和前后事件的关系；先确认单位 |
| pid/tid/rank/device | 区分CPU线程、GPU设备与stream；GPU轨道的tid不能直接当CPU线程号 |
| bytes/kind | memcpy的字节数和HtoD/DtoH/DtoD方向 |
| Call stack | 追到调用来源，尤其慢同步和编译 |
| correlation/External id | 辅助CPU→GPU归属；结合时间和轨道验证 |

原始Chrome JSON的ts/dur以微秒记录；Perfetto SQL的ts/dur为纳秒。CPU父函数通常包含子函数时间，多条GPU stream还可能重叠，因此不能把所有框时长直接相加作为端到端延迟。[Perfetto SQL时间字段说明](https://perfetto.dev/docs/analysis/sql-tables)

## 6. 可选：用SQL检查一个kernel的次数与时间

在只打开D rank0原文件的Perfetto SQL中执行：

```sql
SELECT name, COUNT(*) AS calls,
	   ROUND(SUM(dur) / 1e6, 3) AS total_ms,
	   ROUND(MIN(dur) / 1e3, 3) AS min_us,
	   ROUND(MAX(dur) / 1e3, 3) AS max_us
FROM slice
WHERE name = 'glm_decode'
GROUP BY name;
```

本原文件预期64次、累计约21.607ms。该值是kernel执行时长累计，不是整个输入KV的交接墙钟，也不是请求TPOT。

## 7. 形成结论前，最后核对

- 对比的是同一阶段、真实batch、输入/上下文长度、MTP设置和预热状态吗？
- 是单步计算变慢，还是步间空隙、冷编译、通信等peer、长尾请求变多？
- 观察来自单rank还是整个TP/EP服务？
- 当前采集有全KV屏障、P停止profiler的约41–44秒干扰，不能据此直接评价正常流水TTFT/吞吐。
- TTFT、TPOT、JCT和吞吐应由客户端/请求日志核算；trace负责解释时间花在哪里。本轮相同输入下DP路由不完全一致，接受率变化的上游原因仍需要控制路由和无损消融验证。

完整结论与数据见[REPORT.md](REPORT.md)，有限BS8重叠采集方案见[BS8_PIPELINE_CAPTURE_PLAN.md](BS8_PIPELINE_CAPTURE_PLAN.md)。
