# WarpInfer

A lightweight C11/CUDA LLM inference engine with FlashAttention prefill, paged KV cache, and CUDA Graph decoding.

用 C11 与 CUDA 运行 Llama 风格稠密模型以及 Mixtral 风格 Top-2 MoE。
GPU 前向支持分块 FlashAttention Prefill、分页 KV、前缀复用和 CUDA Graph Decode。
KV-Fabric 负责外部存储与数据传输；本仓库负责 GPU 常驻 KV 和推理计算。

## 架构与代码入口

```text
src/main.c / engine.c      C11 CLI、调度、前缀复用、抢占重算、CPU/CUDA 显式分支
src/model.c               稠密和 MoE CPU 前向、legacy FP32、NVM1 与 NVQ1 checkpoint mmap
src/cache.c               原有块 ID、引用计数、空闲页 LRU 和前缀哈希链
src/cuda_runtime.c        C11 GPU 权重和缓冲区、Flash Prefill、Paged Decode、Graph
src/operators/            CUDA GEMV、RMSNorm、Flash Prefill、Paged Attention、RoPE 与 MoE
include/nv_cuda.h         Host 所有权和 Device buffer 分离的扁平 C 结构
include/nv_attention.h    Paged Attention 的薄 C ABI 和设备数据布局
benchmarks/round2/        独立 FP64 参考、随机测试、计时、NCU/Nsys 分析
benchmarks/operators/     三算子原始基准和验收数据
```

单 token Decode 的调用链为 `nv_engine_step → nv_cuda_forward → nv_cuda_step`。

```text
Embedding → RMSNorm → QKV SGEMV → RoPE + Paged KV Store
          → Paged Decode Attention → O SGEMV + Residual
          → RMSNorm → Gate/Up SGEMV → SwiGLU → Down SGEMV + Residual
          → 重复层 → Final RMSNorm → Classifier SGEMV → CPU Sampling
```

Host 仍为 C11；CUDA `.cu` 只暴露 C ABI。无 class、RAII、虚函数、vtable 或 ctx
分发层。第一轮两个算子从 MiniInfer-C 迁入，保留 `mi_*` C ABI；未复制其存储实现。

## 页布局与 Graph

CPU 调度器继续使用 `block_table[logical] → physical_id` 和现有页引用/LRU。
GPU 每个物理块独立分配，包含全部层；每层页载荷为 `[K/V, token, kv_head, dim]`，
设备页指针表允许物理页不连续。完整前缀只读共享，当前写入页须独占。
启用 CUDA 后释放未使用的 CPU KV 张量，保留其块管理元数据。

Decode Step 只读设备 token、seq_len 和 Block Table；shape、页池和地址固定。
所有显存分配、页表准备及 pinned 元数据上传均在捕获外；上传事件保护 staging，
同一 stream 保证 KV 写入先于 Attention。Graph 内只有 Kernel/Memset。
CPU 采样需要 logits 回读，发生在 Graph 外。改变 batch/模型形状/容量需重新实例化。

## 三个核心算子

| 算子 | 组织与复用 | 适用边界 |
| --- | --- | --- |
| SGEMV | 4 warps/CTA、1 warp/row，向量化 W/X，shuffle 归约 | 低 batch Decode；高 batch 用复用 W 的 GEMM 更合适 |
| RMSNorm | 256 threads/row，输入驻留寄存器，warp/shared 归约和向量读写 | hidden 1..16384；处理非对齐、奇数尾部及平方和溢出 |
| Paged Attention | warp/head/split，64-token 分段 Online Softmax；256-thread 合并 CTA 共享权重 | MHA/GQA/MQA、非连续页、partial tail；D≤256、容量≤65536 |

FP32、FP16、BF16 前向的归约使用 FP32 累加。CUDA 加载浮点 checkpoint 时可将 FP32 权重转为 FP16 或 BF16。

## INT8 权重量化

`tools/quantize.py` 使用 Python 标准库，将 legacy FP32 或 NVM1 转为 NVQ1，适用于稠密模型和 Top-2 MoE。
Embedding、输出分类器和各投影矩阵按输出行做对称量化。每行保存一个 FP32 scale
`s = max(abs(w)) / 127` 和一组取值在 `[-127, 127]` 的 INT8 权重 `q = round(w / s)`。
全零行使用零 scale。Checkpoint 中的 RMSNorm 和 MoE 路由权重保留 FP32。

```sh
python3 tools/download.py --model 15m
python3 tools/quantize.py models/stories15M.bin models/stories15M-int8.nvq

build/nanovllm models/stories15M-int8.nvq -i "Once upon a time" -n 32 -t 0
build-cuda/nanovllm_cuda models/stories15M-int8.nvq \
  -i "Once upon a time" -n 32 -t 0 --flash-prefill --cuda-graph --batch 1 --dtype f16
```

模型加载器按文件头自动识别 INT8。CPU 直接读取 mmap 中的 INT8 矩阵，CUDA 将 INT8 矩阵和 scale 上传到显存。
投影算子用浮点激活与 INT8 权重做点积，以 FP32 累加并乘行 scale。CUDA 的 `--dtype` 选择激活和 KV 缓存等
浮点张量精度。INT8 的 FlashAttention Prefill 投影使用批量 INT8 GEMV，浮点 checkpoint 的稠密投影使用 cuBLAS GEMM。
在现有 `stories15M` checkpoint 上，文件大小由 60,816,028 字节降至 15,402,412 字节。

NVQ1 文件头由 `NVQ1` 标识和 NVM1 的配置字段组成，稠密模型的专家数为 0。
张量顺序沿用 NVM1，稠密模型省略路由矩阵。每个量化矩阵顺序存放行优先 INT8 数据、补齐到 4 字节边界的填充、
随后是连续的 FP32 行 scale。共享分类器复用 embedding。NVQ1 不保存 legacy RoPE 表。

## FlashAttention Prefill 与 Top-2 MoE

`--flash-prefill` 启用单请求多 token Prefill，每块最多 128 token，受剩余调度预算和页容量限制。
QKV 与稠密投影使用 cuBLAS GEMM，RoPE 和分页 KV 写入按绝对位置执行。手写 CUDA 注意力算子让
4 个 query 共享 16 个 KV token 的分块读取，用 Online Softmax 合并各块。Prefill 直接读写已有页池，
可接着已复用的前缀计算。生成沿用单 token 的 Paged Decode，`--cuda-graph` 可同时启用。

MoE 在一张 GPU 上对每个 token 选择两个 SwiGLU 专家，以归一化得分混合输出。
专家权重常驻显存，GPU 只对路由选中的两个专家执行投影。CPU 前向也实现了相同的路由和专家计算。

NVM1 文件头由 `NVM1` 标识、原 7 个模型配置 `int32`、专家数 `int32`、RMSNorm epsilon 和 RoPE theta 两个 `float32` 构成。
张量沿用 legacy 顺序，在 FFN Norm 后写入 `[layers, experts, dim]` 路由矩阵，三个 FFN 张量增加专家维，省去旧 RoPE 表。
`tools/mixtral.py` 将兼容的 Mixtral safetensors 转成 NVM1，并把 Q/K 权重的 RoPE 从分半排列转换为邻接对。

## 构建与测试

CPU 版本需要 C11 编译器和 Python 3。测试在本地生成小模型和词表。

```sh
make -j4
make test
```

CUDA 版本需要 CMake 和 CUDA Toolkit。下面使用 RTX 5060 Ti 对应的架构 `120`，其他 GPU 请替换对应的架构编号。

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DNANO_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-cuda -j4
ctest --test-dir build-cuda --output-on-failure
```

性能采集和验证入口见 [算子测试](benchmarks/operators/README.md) 和 [冷 L2 与 CUDA Graph 评测](benchmarks/audit/README.md)。

## 运行预训练模型

```sh
python3 tools/download.py --model 260k
build-cuda/nanovllm_cuda models/stories260K.bin -z models/tok512.bin \
  -i "Once upon a time" -n 32 -t 0 --cuda-graph
python3 benchmarks/round2/verify_pretrained.py build-cuda models benchmarks/operators/runs/pretrained
```

预训练 MoE 示例使用 [TinyMoE-100M-2x8](https://huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained)，
支持同时启用 FlashAttention Prefill 和 Graph Decode。导出和文本分词使用 Python，模型前向由 C/CUDA 执行。

```sh
python3 -m pip install numpy safetensors tokenizers
python3 tools/download.py --model tinymoe
python3 tools/mixtral.py export models/tinymoe models/tinymoe/model.nvm
python3 tools/mixtral.py generate build-cuda/nanovllm_cuda models/tinymoe/model.nvm \
  models/tinymoe/tokenizer.json "Once upon a time, a little fox lived in the woods." \
  --flash-prefill --cuda-graph --dtype f32 --batch 1 --budget 128 -n 32 -t 0
```

`flash_prefill_tokens` 显示由多 token Prefill 处理的位置数。`ctest` 的 `flash_moe` 用例覆盖前缀复用、
非连续页、三种 dtype 下的 logits 和 KV，以及 Top-2 路由和权重。TinyStories 出处见 [third_party](third_party/README.md)。
