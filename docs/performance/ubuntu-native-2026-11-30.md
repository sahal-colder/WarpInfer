# 原生 Ubuntu 性能实测：WarpInfer（2026-11-30）

测试日期：2026-11-30，Australia/Perth。被测 GitHub main 完整 SHA：`b6c77f49f5be41eeacfe02f0035086f7df3c519a`。克隆后、测试前工作树为空；未修改生产代码。原 nanovllm 的 remote 是旧 `sahal-colder/nanovllm.git`，位于非 main 分支并有 3 个未跟踪工具，因此保留原目录，使用独立 clone。

本报告全部数字来自本次主机实测；不引用仓库历史性能数字。原始日志、权重、编译目录、NCU/NSys 二进制及 SQLite 均在仓库外的本次任务 `work/` 内。公开 CSV 去除了本机绝对路径、PID 和机器名；原始样本继续保留在本机。

## 环境与构建

Ubuntu 22.04.5 LTS；Linux `6.8.0-149-generic` x86_64；`systemd-detect-virt` 返回 `none`，不是 WSL/容器/虚拟机。Core i7-13700H，14 核 / 20 逻辑线程；RAM 16,090,580 KiB，约 15.35 GiB。RTX 4060 Laptop GPU，8188 MiB，24 SM，CC 8.9，L2 33,554,432 bytes，128-bit 显存总线。Driver 615.71.09，NVCC 13.4.92，运行时 cuBLAS 130800。GCC 11.4.0，CMake 3.22.1，Python 3.12.15，NumPy 2.5.4。

CUDA Release 使用 `-DNANO_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release`；C/CUDA Release 优化为 `-O3 -DNDEBUG`，算子带 `-lineinfo`，未启用 fast-math。构建并行度 3；Make CPU 采用仓库默认 `-O3 -std=c11 -Wall -Wextra -Wpedantic`，未启用 OPENMP。

GPU 进程守卫每秒采集温度、时钟、显存、主存、Swap 和外部计算进程，所有 GPU 工作串行执行；桌面图形进程保留。未锁频，笔记本 DVFS/温度变化限制跨轮可比性。开始时系统已有约 1.5 GiB Swap，guard 的主机已有 Swap 上限显式设为 2048 MiB；保留 3 GiB 可用主存和 1 GiB 显存检查。Sanitizer 单独使用 6 GiB/零 Swap 的用户 systemd scope、nice +10、Racecheck 1 个分析线程；不把已有系统 Swap 当作作业换页。

本报告不测试存储/网络性能；模型从本机 ext4 文件加载，但加载时间不包含在推理计时中。

## 正确性与 GPU 执行证据

| 测试入口 | 通过 | 失败 | 跳过 |
|---|---:|---:|---:|
| `make test` 的 tokenizer / engine / CLI 验收命令 | 3 | 0 | 0 |
| CUDA Release CTest（含 CPU 与 fixture 项） | 9 | 0 | 0 |

`make test` 无 CTest 统计，上表的 3 是三条验收入口，整体退出码为 0。CTest 的 `gemv_rms`、`attention`、`decode`、`flash_moe` 均实际运行，未以 77 跳过。Decode 覆盖 f32/f16/bf16、Graph/eager、页边界、抢占和 GPU/CPU token 一致性。Flash/MoE 覆盖 Top-2 专家、归一权重与 ties、chunk/Graph logits/物理 KV 槽及 FlashAttention 调度。

NSys 单独捕获 `test_flash_moe`，SQLite 记录 3555 次 GPU kernel，其中有 `nv_flash_prefill_kernel`、`nv_moe_route_kernel`、`nv_moe_add_kernel` 和 Attention partition/merge，确认相关用例确在 GPU 执行。小模型 Decode 跟踪每模式 5 步：eager 为 255 次 kernel API，Graph 为 5 次 Graph API；每步主机提交 51 → 1。该插桩跟踪仅用来验证执行路径，不作为无插桩延迟。

Sanitizer 本次独立执行结果：

| 入口 | 退出码 | 完成摘要 | 运行秒数（插桩） |
|---|---|---|---|
| decoder-memcheck | 0 | 0 errors | 6.377 |
| operators-memcheck | 0 | 0 errors | 3.269 |
| flash-moe-memcheck | 0 | 0 errors | 3.271 |
| large-envelope-memcheck | 0 | 0 errors | 16.100 |
| decoder-racecheck | 0 | 0 hazards displayed (0 errors, 0 warnings) | 88.508 |
| operators-racecheck | 0 | 0 hazards displayed (0 errors, 0 warnings) | 16.903 |
| flash-moe-racecheck | 0 | 0 hazards displayed (0 errors, 0 warnings) | 74.730 |
| large-envelope-racecheck | 0 | 0 hazards displayed (0 errors, 0 warnings) | 47.415 |

数值通过指满足仓库既定混合容差，不意味着浮点误差为零。完整 16 层 FP16 动态入口检查 5 个动态位置与 16,777,216 个物理 KV 槽；性能运行日志的最终最大 logits abs error 为 0.0078125，KV abs error 为 0.000244140625，Graph/eager 动态 logits 逐位一致。近零参考值会放大 max-relative-error，不单独以相对误差判定失败。大模型 BF16 不属于本次性能/完整验证矩阵。

## 单算子：基线、缓存与实测

SGEMV 为 M8192 × K4096、B1，三种存储 dtype，FP32 累加。`baseline` 为 scalar，`optimized` 为 vec4；cuBLAS 使用相同存储精度、pedantic FP32 累加，无 TF32。RMSNorm 为 128×4096（128 行），两侧均为 256 threads/row 与 warp/block reduction；优化侧采用向量访问和输入寄存器驻留。每方法先预热 10 次，20 次 Graph replay × inner 5 = 100 个 CUDA-event 样本。算子各方法分组运行，未逐次交替，不能排除全部顺序/DVFS 偏差。

热 L2：相同指针预热后重复调用、不驱逐。冷 L2：每次调用前在同一 stream 读改写 128 MiB（4×L2）驱逐区，驱逐位于计时 event 之前；这是软件驱逐，不是关闭硬件缓存。f32 GEMV 权重 128 MiB，f16/bf16 为 64 MiB；热标签不代表所有权重都能驻留 L2。以下均为 µs，`P50/P95`。

| SGEMV dtype | L2 | scalar | vec4 | cuBLAS |
|---|---|---|---|---|
| f32 | hot | 618.496/619.520 | 619.520/620.544 | 618.496/619.520 |
| f32 | cold | 708.608/712.704 | 619.520/709.632 | 558.080/564.224 |
| f16 | hot | 272.384/273.408 | 278.528/279.552 | 272.384/273.408 |
| f16 | cold | 403.456/407.552 | 408.576/413.696 | 288.768/293.888 |
| bf16 | hot | 272.384/273.408 | 278.528/279.552 | 272.384/273.408 |
| bf16 | cold | 351.232/356.352 | 360.448/364.448 | 287.744/293.792 |

| RMSNorm dtype | L2 | baseline | optimized |
|---|---|---|---|
| f32 | hot | 8.064/8.192 | 6.144/7.168 |
| f32 | cold | 25.888/27.584 | 18.432/19.456 |
| f16 | hot | 7.168/7.392 | 6.144/6.144 |
| f16 | cold | 19.456/20.480 | 12.288/13.312 |
| bf16 | hot | 8.192/8.192 | 6.144/6.144 |
| bf16 | cold | 19.456/20.480 | 12.288/13.312 |

FP16 冷 SGEMV 的 vec4 本次比 scalar 略慢，且两者都慢于同精度 cuBLAS；不能据此宣称所有自写算子均胜过库。RMSNorm 的冷缓存结果支持本次形状的优化收益。

Paged Attention：H16/KV4/D128，FP32 B1/S4096；FP16/BF16 B2，实际长度 [32768,32765]。后者唯一 KV 127.994 MiB。每方法预热 10 次、100 个 event 样本。`serial_online` 是每 query head 一个 warp 的未分段标量基线；`unsplit_vec4` 为保留向量访问但取消分段的消融；`split_online_vec4` 采用 64-token 分段再 merge。它们不代表与成熟 Attention 库的对照。页表乱序、页尾投毒，均独立对照 CPU FP64，按各 dtype 的既定容差验证。表内 µs，P50/P95。

| dtype | L2 | 未分段 scalar | 未分段 vec4 | 分段 vec4 + merge |
|---|---|---|---|---|
| f32 | hot | 2010.112/2010.240 | 1819.648/1819.648 | 91.136/92.160 |
| f32 | cold | 3033.088/3039.456 | 3163.136/3170.016 | 121.856/124.928 |
| f16 | hot | 23108.608/23124.992 | 24676.352/24684.544 | 1044.480/1215.488 |
| f16 | cold | 23245.825/23261.185 | 25057.280/25067.520 | 1177.600/1184.768 |
| bf16 | hot | 23176.191/23193.760 | 24716.288/24723.455 | 1215.488/1222.656 |
| bf16 | cold | 23289.856/23301.121 | 25005.056/25015.039 | 1155.072/1178.624 |

NCU 24 个捕获成功、导出 28 条 kernel 指标行。Attention 使用 application replay / cache-control none，应用自身驱逐，partition 与 merge 之间保持正常依赖；算子使用 cache-control all。FP32 分段 Attention partition 的 DRAM 读取在热缓存捕获为 0 byte，冷缓存为 16.824960 Mbyte，支持驱逐确实改变了访存条件。NCU 指标保留原始单位，partition 和 merge 分列；不把 profiler pass 延迟与无插桩延迟混用。

## 完整 Decode 单步：Graph 开关对照

随机权重，FP16、B1、seq129；小模型 4 层 d512/FFN1536/H8/KV2/vocab512，大模型 16 层 d1024/FFN2816/H16/KV4/vocab8192。每个 scope 两侧各预热 20 次，100 组成对样本、每组交替先后顺序；每个样本先驱逐 128 MiB 并同步，再开始 wall/event 计时。固定输入重复一步，不能换算为预训练模型生成 tokens/s。

`compute` 只含提交至计算完成；`full_cpu_greedy` 包含 3 次 H2D、logits/error D2H 与 CPU argmax；`full_gpu_greedy` 包含 3 次 H2D、GPU argmax 和 4-byte token/error 回传，两种 full 模式均将传输纳入 Graph，host staging 也计时。以下为 wall µs（P50/P95），同 scope 内比较。

| 模型 | scope | eager | Graph |
|---|---|---|---|
| decode-small-f16 | compute | 422.096/451.916 | 395.418/423.705 |
| decode-small-f16 | full_cpu_greedy | 436.259/441.266 | 408.433/411.933 |
| decode-small-f16 | full_gpu_greedy | 435.040/440.272 | 406.821/409.720 |
| decode-large-f16 | compute | 2722.426/3002.638 | 2611.267/2891.739 |
| decode-large-f16 | full_cpu_greedy | 2791.435/2800.272 | 2678.821/2685.536 |
| decode-large-f16 | full_gpu_greedy | 2738.896/2746.051 | 2625.293/2632.473 |

另做 3 轮、每模式每 scope 20 个样本，轮间交替大小模型顺序，轮内继续配对交替 Graph/eager。逐轮 P50/P95 均保留在 decode-rounds CSV，未把多个分位数合成为一个总体分位数。大模型 full_gpu_greedy 的三轮 P50 eager/Graph 分别为 2764.305/2654.361、2738.224/2626.262、2737.562/2627.406 µs；小模型重复轮绝对延迟高于主矩阵，提示时钟/热状态变化。此处只支持本机、当前形状的收益，不能承诺稳定百分比或其他 GPU 的性能。

## 预训练模型生成（独立计时）

`karpathy/tinyllamas` 固定 revision 的 stories15M，权重 SHA256 `cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a`，匹配 tokenizer SHA256 `50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361`。FP16，B1，文本 `Once upon a time`，含 BOS 输入 5 tokens，输出严格 32 tokens，greedy、ignore EOS、关闭前缀缓存、token_budget=1、未启用 Flash Prefill。每模式 2 次独立引擎预热后，10 轮交替 Graph/eager；各轮新建引擎，权重加载、分词、引擎初始化、权重上传和请求入队在计时外。

TTFT 从第一次 `nv_engine_step` 前到首次生成 token 可被 host 观察；含该请求首次 Graph 捕获成本。生成速度为首 token 之后的 31 tokens / (最后完成时间 − 首 token 时间)，不含输出打印。总 output tokens/s 另按 32 / 完整调度耗时保留在 CSV。未主动驱逐 L2，不与前面的冷缓存单步混用。所有 20 份 32-token 输出 ID 完全一致；这是同精度 Graph/eager 一致性，不额外宣称 FP16 与 CPU FP32 逐位一致。

| 模式 | TTFT P50 ms | TTFT P95 ms | 生成 tokens/s P50 | 生成 tokens/s P95 |
|---|---|---|---|---|
| eager | 1.996 | 2.021 | 2167.056 | 2193.699 |
| Graph | 2.093 | 2.142 | 2441.356 | 2462.984 |

Graph 的稳态生成更快，但本例 TTFT 更高，不能把单步 Graph 收益直接等同于 TTFT 改善。P95 速度是速率分布的上分位，不是尾延迟。

## 复现命令与证据范围

所有 BUILD/RUN/WEIGHTS 都必须在仓库外；下列 `SRC` 指向本报告被测 SHA 的干净 clone。

```bash
git clone --branch main https://github.com/sahal-colder/WarpInfer.git "$SRC"
git -C "$SRC" checkout b6c77f49f5be41eeacfe02f0035086f7df3c519a
make -C "$SRC" BUILD="$RUN/make" -j2 test
cmake -S "$SRC" -B "$BUILD" -DNANO_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD" -j3
ctest --test-dir "$BUILD" -V --output-junit "$RUN/ctest.xml"
python3 "$SRC/benchmarks/audit/make_model.py" "$BUILD/fixtures/audit16.bin"
export NV_BENCH_MAX_SWAP_MIB=2048
python3 "$SRC/benchmarks/audit/run_audit.py" --build "$BUILD" --out "$RUN/audit"
python3 "$SRC/benchmarks/audit/run_decode.py" "$BUILD" "$RUN/audit"
# 三轮：模型顺序 small/large、large/small、small/large；每次输出重定向到独立文件
"$BUILD/bench_decode" --audit-decode "$BUILD/fixtures/perf.bin" f16 20
"$BUILD/bench_decode" --audit-decode "$BUILD/fixtures/audit16.bin" f16 20
python3 "$SRC/benchmarks/audit/profile_audit.py" "$BUILD" --out "$RUN/ncu"
bash "$SRC/benchmarks/round2/profile_graph.sh" "$BUILD/bench_decode" "$BUILD/fixtures/perf.bin" "$RUN/nsys" f16
python3 "$SRC/benchmarks/round2/analyze_nsys.py" "$RUN/nsys/decode-graph.sqlite"
python3 "$SRC/tools/download.py" --model 15m --directory "$WEIGHTS"
# 每项分别运行 memcheck/racecheck；racecheck 加 --racecheck-num-workers 1
# EXE/ARGS：bench_decode --test-all FIXTURES；bench_operators --test；
# test_flash_moe FIXTURES；bench_decode --validate-decode AUDIT16 f16
python3 "$SRC/benchmarks/audit/guard_command.py" "$RUN/telemetry.jsonl" --  systemd-run --user --scope --quiet -p MemoryMax=6G -p MemorySwapMax=0 nice -n 10  compute-sanitizer --tool memcheck --error-exitcode 99 --log-file "$RUN/check.log" "$EXE" "${ARGS[@]}"
```

环境记录工具第一次因期望文件名 `gemv-rms*validation.log` 未找到而退出 1；算子与 Decode 两个阶段标记均已 complete，不受此工具失败影响。随后在仓库外将实际完成的 `operators-hot.log` 链接为该文件名，重跑环境记录成功。工具硬编码的 `source_state=Uncommitted working tree` 不适用于本次干净 clone；本报告以测试前 `git status --porcelain` 为空及完整 Git SHA 为准。没有重命名失败结果为通过。

预训练测量使用仓库外 API helper，直接链接该 SHA 的 `libnano_cuda.a/libnano_model.a/libnano_operators.a`；helper SHA256：`aad8dc1abc7260137ab801e34bbb5a19c87f9d76e008e356f0b278578ede017e`。源码如下，使用同一 CUDA build 的库以 cc -O3 编译，链接 cudart/cublas/stdc++/m；不改变生产库。

```c
#define _POSIX_C_SOURCE 200809L
#include "nv.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <string.h>
#include <assert.h>
static uint64_t now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return (uint64_t)t.tv_sec*1000000000+t.tv_nsec; }
int main(int argc,char **argv) {
    assert(argc==3); NvModel m; nv_model_load(&m,argv[1]);
    NvTokenizer t; nv_tokenizer_load(&t,argv[2],m.config.vocab_size);
    int n; int *prompt=nv_encode(&t,"Once upon a time",&n); int reference[32]={0};
    puts("round,position,graph,dtype,input_tokens,output_tokens,ttft_ns,total_ns,decode_tokens_s,output_ids");
    for(int round=-2;round<10;round++) for(int position=0;position<2;position++) {
        int graph=(round+position+2)%2;
        NvEngine e; nv_engine_init(&e,&m,(NvOptions){32,16,1,1,0});
        assert(nv_engine_use_cuda(&e,1,graph));
        assert(nv_engine_add(&e,prompt,n,32,(NvSampling){0,1,1,1})==0);
        uint64_t first=0,start=now();
        while(nv_engine_step(&e)) if(!first && e.generated_tokens) first=now();
        uint64_t end=now(); NvSequence *s=e.requests[0]; assert(s->num_tokens==n+32 && first);
        int *ids=s->tokens+n;
        if(round==-2 && position==0) memcpy(reference,ids,sizeof(reference));
        assert(!memcmp(reference,ids,sizeof(reference)));
        if(round>=0) {
            printf("%d,%d,%d,f16,%d,32,%llu,%llu,%.9g,\"",round+1,position+1,graph,n,(unsigned long long)(first-start),(unsigned long long)(end-start),31e9/(end-first));
            for(int j=0;j<32;j++) printf("%s%d",j?" ":"",ids[j]);
            puts("\""); fflush(stdout);
        }
        nv_engine_free(&e);
    }
    free(prompt); nv_tokenizer_free(&t); nv_model_free(&m); return 0;
}
```

公开证据：

- [operators CSV](ubuntu-native-2026-11-30-operators.csv)
- [attention CSV](ubuntu-native-2026-11-30-attention.csv)
- [decode-rounds CSV](ubuntu-native-2026-11-30-decode-rounds.csv)
- [pretrained-samples CSV](ubuntu-native-2026-11-30-pretrained-samples.csv)
- [ncu CSV](ubuntu-native-2026-11-30-ncu.csv)
- [validation CSV](ubuntu-native-2026-11-30-validation.csv)

算子/Attention 的仓库入口只输出聚合分位数，未保留其每次 event 的原始数组；Decode 保留主矩阵和 3 个独立重复轮的分位数，预训练测量保留每轮原始时长与输出 ID 哈希。原始 token ID 和日志在本机保留。Sanitizer、NCU、NSys 各自独立于性能运行。未测路径：其他 GPU、真实大模型服务、多 GPU、线上并发、物理 RDMA、GPUDirect、原始 NVMe；本报告不对此作性能推断。

追加平台实测：[单机多进程 CUDA IPC/Host staging 对照及硬件能力检测](ubuntu-native-2026-11-30-hardware-followup.md)。该补测不改变上述推理结果的适用范围。

## 请求级指标与项目优势补测

真实模型的TTFT/TTOT/QPS、P50/P95/P99、完整生成正确性及匹配基线见[请求级指标补测](ubuntu-native-2026-11-30-serving-metrics.md)。该页保留适用边界、保存跳过和未获收益的对照；原主报告数据不被覆盖。
