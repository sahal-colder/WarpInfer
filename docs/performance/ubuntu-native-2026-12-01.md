# WarpInfer 原生 Ubuntu 实测复核（2026-12-01）

性能与主测试实际执行于 2026-11-30 23:33–23:44（Australia/Perth）；2026-12-01 恢复整理并补充执行路径检查。被测 GitHub main 完整 SHA：`62cdb2448eb24358e8dfbbc099dd929bd38435e2`。这是本次新测结果，不复用仓库已有同日历史报告中的数字。报告提交另行记录，不能与被测 SHA 混淆。

旧 `/home/wty/nanovllm` remote 为旧仓库，非 main 分支且有未跟踪文件；Infra 有大量本地改动。均原样保留。本次单独 clone WarpInfer/main，测试前干净，生产源码未修改。构建、权重、完整日志、telemetry、profiler 二进制位于仓库外 `/home/wty/native-validation/2026-11-30/`。公开摘要 CSV 不含 PID、主机名、私有绝对路径。

## 环境与构建

Ubuntu 22.04.5 LTS，Linux `6.8.0-149-generic` x86_64，`systemd-detect-virt=none`。i7-13700H，14 核 / 20 逻辑 CPU，约 15.35 GiB RAM。RTX 4060 Laptop，8188 MiB，24 SM，CC 8.9，L2=33,554,432 bytes。Driver 615.71.09，NVCC 13.4.92，运行时 cuBLAS 130800。GCC 11.4.0，CMake 3.22.1，Python 3.12.15。

Make 默认 `-O3 -std=c11 -Wall -Wextra -Wpedantic`，无 OPENMP。CUDA Release 为 `-O3 -DNDEBUG`，架构 89，设备算子 `-lineinfo`，构建 `-j4`，未启用 fast-math。GPU 作业串行；审计 guard 每秒记录外部 compute 进程、时钟、温度、主存和显存。未锁频、未绑核；审计遥测观察到 SM 630–2580 MHz、显存 7001–8001 MHz、42–53°C（含进程间空闲）。不能把这些笔记本动态频率结果外推为服务器上限。

主机开始已有约 1.24 GiB Swap，性能 guard 显式 `NV_BENCH_MAX_SWAP_MIB=2048`；仍保留 3 GiB 主存和 1 GiB 显存检查。算子审计最低 MemAvailable 9823 MiB。没有清空系统 Swap。Sanitizer 使用上游默认小 fixture，不对 16 层模型运行昂贵 Racecheck。

本报告不测存储/网络吞吐。权重从 UMIS RPEYJ1T24MKN2QWY NVMe 的 ext4 系统分区加载，模型加载排除于算子/Decode 计时。

## 正确性与实际 GPU 路径

| 入口 | 通过 | 失败 | 跳过 |
|---|---:|---:|---:|
| make test：tokenizer / engine / CLI 三条验收入口 | 3 | 0 | 0 |
| CUDA Release CTest（含 CPU、fixture） | 9 | 0 | 0 |

Make 不提供细分 testcase 总数，3 指三条验收命令。CTest 的 `gemv_rms`、`attention`、`decode`、`flash_moe` 均实际运行，没有 77 跳过。Flash/MoE 日志逐 dtype 检查 chunk/Graph logits 和物理 KV，Top-2 专家 ID、权重归一与 ties 通过，调度器使用 FlashAttention 并复用 20 前缀 token。Decode 覆盖 CPU/GPU token 一致性、Graph/eager、紧张页池、抢占和动态页表。

Attention、Decode 的 Memcheck 以及 SGEMV/RMS 的 Memcheck 均 `ERROR SUMMARY: 0 errors`；两组 Racecheck 均 `0 errors, 0 warnings`。这不等于对全部新 Flash/MoE 路径做了 sanitizer 覆盖。

三轮大型 FP16 审计均校验位置 127/128/129/143/144，eager/Graph logits bitwise 一致；独立 CPU FP64 对照检查全部 logits 与 16,777,216 个物理 KV 槽。第一轮完整动态检查 max abs=0.0078125、max rel=18.1045365、KV abs=0.000244140625。参考接近零时相对误差可能很大，按混合绝对/相对容差验收，不能宣称与 CPU bitwise 相等。

## 算子：同形状、同 dtype、明确缓存策略

每轮 SGEMV/RMS 各方法预热 10 次，20 次 replay × 5 个独立 event=100 调用。三轮分别保留，未将多个 P95 平均。以下是第一轮；全部三轮在摘要 CSV。方法按形状轮换先后，但单算子方法没有逐调用配对。

SGEMV 为 8192×4096、B1；cuBLAS 同存储 dtype、pedantic FP32 累加、无 TF32。RMSNorm 为 128×4096，baseline 与 optimized 均 256 threads/row，优化侧向量访存/输入驻留。审计每元素对照 CPU FP64。hot 指固定指针重复且不驱逐，并不保证 64/128 MiB 权重能放入 32 MiB L2；cold 每调用前同 stream 驱逐 128 MiB（4×L2），驱逐在 start event 前，属于软件驱逐。

| 缓存 | 算子 | dtype | baseline P50/P95 µs | optimized P50/P95 µs | cuBLAS P50/P95 µs |
|---|---|---|---:|---:|---:|
| hot | sgemv | f32 | 618.496/619.520 | 619.360/620.544 | 618.592/620.544 |
| hot | sgemv | f16 | 311.296/312.000 | 316.416/317.440 | 311.296/311.520 |
| hot | sgemv | bf16 | 272.384/273.408 | 278.528/279.552 | 272.384/273.408 |
| hot | rmsnorm | f32 | 8.192/8.192 | 6.144/6.816 | — |
| hot | rmsnorm | f16 | 7.168/8.192 | 5.120/6.144 | — |
| hot | rmsnorm | bf16 | 7.168/7.168 | 5.120/5.216 | — |
| cold | sgemv | f32 | 708.608/713.568 | 620.544/712.704 | 558.080/564.224 |
| cold | sgemv | f16 | 403.456/408.576 | 409.600/414.688 | 288.768/294.912 |
| cold | sgemv | bf16 | 351.392/356.384 | 360.448/364.512 | 287.776/293.888 |
| cold | rmsnorm | f32 | 25.600/26.624 | 18.432/19.456 | — |
| cold | rmsnorm | f16 | 19.456/20.480 | 12.288/13.312 | — |
| cold | rmsnorm | bf16 | 19.456/20.480 | 12.288/13.312 | — |

本次不能声称手写 SGEMV 普遍胜过 cuBLAS：例如 cold FP16 optimized P95=414.688 µs，cuBLAS=294.912 µs。RMSNorm 的优化在该形状有收益。有效带宽仅按逻辑唯一字节/延迟计算，不等于 DRAM 实测流量。

Paged Attention：H16/KV4/D128；FP32 B1/S4096，FP16/BF16 B2/S32768（第二序列32765），各方法预热10次、100个event调用。对照为本项目未分段标量与未分段向量消融，不是成熟 Attention 库；split 为64-token分段加merge，计时覆盖两段，二者之间不驱逐。

| dtype / B / S | 缓存 | scalar P50/P95 µs | split vec4 P50/P95 µs | unsplit vec4 P50/P95 µs |
|---|---|---:|---:|---:|
| f32/1/4096 | hot | 2010.112/2010.304 | 91.136/92.160 | 1818.624/1819.648 |
| f32/1/4096 | cold | 2918.400/3038.208 | 121.856/125.952 | 3095.552/3098.624 |
| f16/2/32768 | hot | 22903.809/22917.120 | 1172.480/1239.040 | 25192.448/25206.783 |
| f16/2/32768 | cold | 23240.704/23255.039 | 1165.312/1178.624 | 25069.569/25078.785 |
| bf16/2/32768 | hot | 22956.032/22967.297 | 1193.984/1227.776 | 25138.176/25149.441 |
| bf16/2/32768 | cold | 23314.432/23325.697 | 1167.360/1178.624 | 24720.575/24727.648 |

## 完整 Decode step 与 CUDA Graph

两种确定性随机权重模型：4层 d512/FFN1536/H8/KV2/vocab512，16层 d1024/FFN2816/H16/KV4/vocab8192；FP16、B1、seq129。不是训练模型生成，也不能换算成生成 tokens/s。每 scope 双方各预热20次，100组配对交错并交替谁先；每样本先驱逐并同步，再开始墙钟。

compute 覆盖 GPU 计算提交到完成，不含元数据上传/采样；full_cpu_greedy 含3次H2D、logits/error D2H和CPU argmax；full_gpu_greedy 含3次H2D、GPU argmax和4-byte token/error回传；两个 full 均计 Host staging 拷贝，传输也纳入 Graph。

| 轮 | 层数 | scope | eager P50/P95 µs | Graph P50/P95 µs | P95降低 |
|---|---:|---|---:|---:|---:|
| 1 | 4 | compute | 426.705/453.227 | 401.972/425.929 | 6.02% |
| 1 | 4 | full_cpu_greedy | 434.444/439.715 | 408.599/411.547 | 6.41% |
| 1 | 4 | full_gpu_greedy | 434.527/440.029 | 406.360/410.404 | 6.73% |
| 1 | 16 | compute | 2721.139/2951.763 | 2612.129/2820.359 | 4.45% |
| 1 | 16 | full_cpu_greedy | 2789.575/2799.584 | 2678.118/2685.976 | 4.06% |
| 1 | 16 | full_gpu_greedy | 2737.247/2744.414 | 2626.589/2632.007 | 4.10% |
| 2 | 4 | compute | 422.528/452.827 | 394.702/425.641 | 6.00% |
| 2 | 4 | full_cpu_greedy | 433.909/440.771 | 407.678/411.527 | 6.63% |
| 2 | 4 | full_gpu_greedy | 433.946/439.422 | 406.403/408.470 | 7.04% |
| 2 | 16 | compute | 2749.896/2949.599 | 2640.494/2816.139 | 4.52% |
| 2 | 16 | full_cpu_greedy | 2817.697/2825.096 | 2708.250/2713.990 | 3.93% |
| 2 | 16 | full_gpu_greedy | 2766.533/2773.130 | 2654.508/2660.717 | 4.05% |
| 3 | 4 | compute | 419.732/450.291 | 393.439/425.655 | 5.47% |
| 3 | 4 | full_cpu_greedy | 432.612/438.901 | 407.835/411.197 | 6.31% |
| 3 | 4 | full_gpu_greedy | 433.415/439.191 | 405.965/409.541 | 6.75% |
| 3 | 16 | compute | 2719.220/3068.943 | 2609.130/2897.260 | 5.59% |
| 3 | 16 | full_cpu_greedy | 2786.337/2795.117 | 2675.061/2682.983 | 4.01% |
| 3 | 16 | full_gpu_greedy | 2734.647/2743.517 | 2622.776/2629.312 | 4.16% |

三轮完整 GPU-greedy step 的 P95：4层降低6.73%/7.04%/6.75%，16层降低4.10%/4.05%/4.16%。这是相同 workload 的小幅稳定改善，不能将算子数十倍的 scalar 对照加速解释成完整推理加速。原入口仅导出分位数，逐 event 原始数组未落盘；本次保留每轮 CSV、命令及遥测，没有伪造单调用样本。

## Profiler、失败与恢复

NSys 成功导出原生报告和 SQLite；FP16 小模型每模式5步，eager 255次kernel API、Graph 5次Graph API，各255个GPU kernel；每步主机提交51→1，GPU kernel数未减少。跟踪中的GPU间隙22.149%→12.849%，含event/同步/插桩开销，只作归因，不替代未插桩延迟。

NCU 权限可用；首次 basic 捕获实际命中初始化参考的 cuBLAS SGEMV（623.2 µs 插桩时长），不能冒充 optimized kernel 或稳态性能。原生 `.ncu-repz` 与导出CSV保留本地。

`tools/validate_cuda.sh` 全部测试、4项sanitizer及144行Attention/6行Decode已执行，但最终退出1：其 `summarize.py` 写死“out of 8”，当前实际9项。保留原失败；在仓库外复制**验证部分**，仅改期望8→9并省略旧模板报告 prose，重新验证完整grid、字节数、分位数、9项CTest及sanitizer摘要，退出0。未把上游入口整体声称为退出0，未更改生产源码或用历史报告填充。

## 复现与归档

```bash
git clone https://github.com/sahal-colder/WarpInfer.git WarpInfer
cd WarpInfer && git checkout 62cdb2448eb24358e8dfbbc099dd929bd38435e2
W=/absolute/path/outside/repositories
make BUILD="$W/warp-make" test
cmake -S . -B "$W/warp-cuda" -DNANO_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$W/warp-cuda" -j4
ctest --test-dir "$W/warp-cuda" --output-on-failure --verbose
python3 benchmarks/audit/make_model.py "$W/warp-cuda/fixtures/audit16.bin"
# r=1,2,3；输出均使用新目录，串行执行
NV_BENCH_MAX_SWAP_MIB=2048 python3 benchmarks/audit/run_audit.py --build "$W/warp-cuda" --out "$W/audit-r1"
NV_BENCH_MAX_SWAP_MIB=2048 python3 benchmarks/audit/run_decode.py "$W/warp-cuda" "$W/audit-r1"
NV_CUDA_ARCH=89 bash tools/validate_cuda.sh "$W/warp-cuda" "$W/sanitizers"
NV_BENCH_MAX_SWAP_MIB=2048 bash benchmarks/round2/profile_graph.sh "$W/warp-cuda/bench_decode" "$W/warp-cuda/fixtures/perf.bin" "$W/nsys" f16
```

本机总入口 `run_warp.py`、逐阶段退出码 `results/warp-commands.json`、环境/完整SHA、JUnit XML、外部汇总修复脚本、模型hash及所有原始产物均位于上述仓库外归档。摘要：[ubuntu-native-2026-12-01-summary.csv](ubuntu-native-2026-12-01-summary.csv)。

本次未在 WarpInfer 测预训练模型生成 TTFT 或生成 tokens/s；KV-Fabric 的训练模型跨Worker测量另报。量化、多GPU、双机RDMA、真实服务端并发均不能由本报告推定。

## 12月1日补充执行路径与定向NCU

本次另对test_flash_moe做NSys采集并导出SQLite，共4327次GPU kernel；其中nv_flash_prefill_kernel=86、nv_moe_route_kernel=67、nv_moe_add_kernel=66，直接确认Flash Prefill/Top-2 MoE确实在GPU执行。
随后用kernel-name regex:mi_gemv_vec4_kernel、launch-count1、cache-control all定向捕获FP32 optimized SGEMV。单次插桩duration=547.808µs，DRAM=246.988Gbyte/s，DRAM吞吐峰值比例=96.575%，achieved occupancy=98.232%。这些是一次NCU硬件计数，不是稳态P50/P95，也没有覆盖所有算子/dtype。原始单位来自NCU导出unit行。
