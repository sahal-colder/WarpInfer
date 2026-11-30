# 原生 Ubuntu 请求级指标与项目优势：WarpInfer（2026-11-30）

实际测试日期 2026-11-30（Australia/Perth）。生产代码被测 SHA：`b6c77f49f5be41eeacfe02f0035086f7df3c519a`；本轮 checkout 为 `b734c1cb16e9ec62146c834e00b3fcc35bb6712f`，两者之间仅报告/CSV 变化，链接的生产库不变。主报告包含 make test、CUDA Release/CTest、算子、完整 Decode step、Memcheck/Racecheck 和 profiler：[完整测试报告](ubuntu-native-2026-11-30.md)；[单机多进程 GPU 平台补测](ubuntu-native-2026-11-30-hardware-followup.md)。本页补齐请求级 TTFT、TTOT、QPS 与尾延迟，不能与不同模型的 KV-Fabric QPS 横向比较。

## 可以证明的项目优势

- **Flash Prefill 降低完整生成的 Prefill 成本**：stories15M FP16、输入128/输出32、并发1，eager→Graph＋Flash，TTFT P50 57.301→1.939 ms（降低96.62%），TTOT P50 73.602→18.311 ms；窗口吞吐 13.584→54.599 req/s（4.02倍）。这是预训练15M小模型、本机 C API 边界内的结果。
- **优化保留输出一致性**：本轮2,340个请求覆盖三模式、两输入长度、三并发度和30轮，逐个输出32个 token，跨模式/轮次及相同提示的跨并发配置 ID 一致；Flash 计数器确认实际走批量 GPU Prefill。另跑原仓库260K预训练验证，CPU/eager/Graph 的4提示×32输出全部一致。
- **算子和请求分层验收**：原主报告的热/冷 L2、FP32/FP16/BF16、基线与 GPU sanitizer/profiler 证据保留。Graph 单独开关的请求级收益不稳定，下面保留回退项；不能把纯 forward 或算子收益当作整个生成的收益。

## 环境、构建与验收

原生 Ubuntu 22.04.5 LTS，Linux 6.8.0-149-generic，systemd-detect-virt=none；i7-13700H（14 核/20 线程），RAM 15.35 GiB；单张 RTX 4060 Laptop 8188 MiB，CC 8.9，Driver 615.71.09，NVCC 13.4.92；GCC 11.4.0、CMake 3.22.1。Release -O3/-DNDEBUG，CUDA arch=89，无 fast-math，构建并行度3，性能进程没有锁频。CPU 线程与每项计时边界见下文。笔记本动态频率、图形桌面和共享主机构成适用边界。

构建、权重、原始逐请求日志、workload token IDs、资源遥测、完整 profiler、裸盘快照及外部 helper 均留在仓库外。只上传本报告和脱敏摘要/逐轮 CSV；原有 Infra、nanovllm 工作保留。测试是本次实际执行，不沿用简历中的历史数字。

沿用主报告的 `-DNANO_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release` 对象库，未重编改动生产代码。make test 三个入口通过；CUDA CTest 9通过/0失败/0跳过，Attention、Decode、Flash Prefill/Top-2 MoE 在 GPU 上执行；8个 Memcheck/Racecheck 入口均0错误。本轮新增 helper 的生成验收为2,340通过/0 ID不一致/0提前终止；260K预训练校验1入口通过，4提示每模式32 tokens。三模式的抢占及前缀缓存命中计数均0。

stories15M 权重 SHA256 `cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a`，tokenizer `50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361`。不是 Qwen3B，也不是线上服务容量证明。

## Workload 与计时边界

TTFT=请求开始至首个 token；TTLT=至最后一个 token；TTOT=至请求完整结束；TPOT=(TTLT−TTFT)/(输出 token 数−1)。ITL 是观察到的相邻 token/chunk 间隔。QPS=成功完成请求数/完整测量窗口 wall 时间，输出 tokens/s=成功输出 token 总数/同一窗口时间，均不是 1/P50。多轮 QPS 按总完成数/总时间合并。

分位数采用 nearest-rank，不平均各轮 P95。表格 `P50/P95` 单位均为 ms；CSV 另含 P99、TTLT、ITL 和逐轮原值。每配置30个请求时 P99 就是最大值，不能作为稳定生产 SLA。所有百分比只比较同模型、同输入和采样设置的对应项。

三模式为 FP16 eager、FP16 Graph、FP16 Graph＋Flash Prefill；均 greedy、ignore EOS、固定seed123、关闭前缀缓存。输入32/128 tokens，由同一英文句子的 token 序列循环并在末8 tokens按请求序号移位；包含BOS，输出严格32。并发1/4/8、页长16、128页。每种输入/并发分别保留三个引擎；各模式5批完整预热，随后30轮，模式顺序逐轮旋转，共540批/2,340请求。同批请求由同一step观察，时间相关；每配置只有30个独立批窗口，不能把并发数倍增后的行数当作独立统计重复。

权重加载/上传、引擎初始化、首次Graph捕获及预热、分词和请求入队在计时外。begin 紧邻首个 nv_engine_step；TTFT/TTLT 为每次 step 返回后主机观察 token 的时刻，TTOT 为本批引擎排空返回。Prefill token_budget=32×并发，全部首token出现后切为1×并发，使 Decode 每轮每请求产生一个可观察 token。QPS 窗口包含 Prefill、CPU采样、元数据、GPU同步和引擎step；不含HTTP/TCP与入队。这是固定同时到达的一批请求，非开放流量压测；引擎对多个请求逐一 forward，不是批量 GEMM。没有显式 L2 驱逐，不能标成冷 L2；每轮完全重算提示，无KV前缀复用。

## 请求指标

| 输入/输出 | 并发 | 模式 | n | TTFT P50/P95 | TTOT P50/P95 | TPOT P50/P95 | req/s | 输出tokens/s |
|---|---|---|---|---|---|---|---|---|
| 32/32 | 1 | f16_eager | 30 | 11.730/11.882 | 26.665/26.899 | 0.480/0.487 | 37.585 | 1202.712 |
| 32/32 | 1 | f16_graph | 30 | 11.110/11.405 | 26.941/27.301 | 0.509/0.514 | 37.107 | 1187.427 |
| 32/32 | 1 | f16_graph_flash | 30 | 0.503/0.548 | 14.293/14.465 | 0.445/0.450 | 69.835 | 2234.732 |
| 32/32 | 4 | f16_eager | 120 | 46.042/46.258 | 104.912/105.391 | 1.899/1.908 | 38.115 | 1219.693 |
| 32/32 | 4 | f16_graph | 120 | 44.156/44.335 | 106.256/106.588 | 2.004/2.012 | 37.653 | 1204.885 |
| 32/32 | 4 | f16_graph_flash | 120 | 1.700/1.747 | 57.351/57.664 | 1.795/1.805 | 69.714 | 2230.856 |
| 32/32 | 8 | f16_eager | 240 | 92.493/93.051 | 216.604/217.691 | 4.004/4.029 | 36.914 | 1181.252 |
| 32/32 | 8 | f16_graph | 240 | 83.885/84.531 | 205.307/206.363 | 3.913/3.933 | 38.959 | 1246.698 |
| 32/32 | 8 | f16_graph_flash | 240 | 3.302/3.384 | 121.970/122.768 | 3.829/3.853 | 65.568 | 2098.163 |
| 128/32 | 1 | f16_eager | 30 | 57.301/57.576 | 73.602/74.031 | 0.525/0.531 | 13.584 | 434.678 |
| 128/32 | 1 | f16_graph | 30 | 62.532/62.861 | 81.596/81.930 | 0.614/0.618 | 12.253 | 392.101 |
| 128/32 | 1 | f16_graph_flash | 30 | 1.939/1.980 | 18.311/18.428 | 0.527/0.532 | 54.599 | 1747.153 |
| 128/32 | 4 | f16_eager | 120 | 232.368/233.109 | 308.170/309.576 | 2.447/2.458 | 12.979 | 415.314 |
| 128/32 | 4 | f16_graph | 120 | 223.611/224.689 | 297.079/298.299 | 2.368/2.378 | 13.458 | 430.664 |
| 128/32 | 4 | f16_graph_flash | 120 | 7.657/7.679 | 79.738/80.267 | 2.326/2.342 | 50.135 | 1604.333 |
| 128/32 | 8 | f16_eager | 240 | 486.126/487.310 | 645.326/646.897 | 5.138/5.153 | 12.395 | 396.653 |
| 128/32 | 8 | f16_graph | 240 | 469.729/473.869 | 619.947/624.249 | 4.847/4.860 | 12.901 | 412.836 |
| 128/32 | 8 | f16_graph_flash | 240 | 15.784/15.870 | 166.346/166.817 | 4.855/4.870 | 48.119 | 1539.798 |

Graph 单独开启在部分配置比 eager 慢；本请求边界包含主机采样、同步和元数据开销，不能推断 Graph 普遍提高服务吞吐。Graph＋Flash 与 Graph 比较才隔离出本实现的 Prefill 批处理选项；与 eager 比较展示完整组合。微基准的纯 Decode step 和 NCU DRAM 指标见主报告，未与本表混用。

## 复现与数据

```bash
export RUN=/path/to/external-run
export SRC="$RUN/src/WarpInfer"
cmake -S "$SRC" -B "$RUN/build/warp-cuda" -DCMAKE_BUILD_TYPE=Release -DNANO_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$RUN/build/warp-cuda" -j3
ctest --test-dir "$RUN/build/warp-cuda" --output-on-failure
cc -O3 -UNDEBUG -I "$SRC/include" "$RUN/resume-metrics/warp_requests.c" -o "$RUN/resume-metrics/build/warp_requests" -Wl,--start-group "$RUN/build/warp-cuda/libnano_model.a" "$RUN/build/warp-cuda/libnano_operators.a" "$RUN/build/warp-cuda/libnano_cuda.a" -Wl,--end-group -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcublas -lcudart -lstdc++ -lm -lpthread -ldl -lrt
export NV_BENCH_MAX_SWAP_MIB=2048
python3 "$SRC/benchmarks/audit/guard_command.py" "$RUN/resume-metrics/results/post-telemetry.jsonl" -- "$RUN/resume-metrics/build/warp_requests" "$RUN/weights/stories15m/stories15M.bin" "$RUN/weights/stories15m/tokenizer.bin" > "$RUN/resume-metrics/logs/warp-serving.stdout"
python3 "$SRC/benchmarks/audit/guard_command.py" "$RUN/resume-metrics/results/post-telemetry.jsonl" -- python3 "$SRC/benchmarks/round2/verify_pretrained.py" "$RUN/build/warp-cuda" "$RUN/resume-metrics/weights260k" "$RUN/resume-metrics/results/pretrained260k"
```

逐请求CSV以输出ID的SHA256代替完整ID；完整ID和核对记录留在本机。窗口表保留逐轮次序/吞吐，摘要由逐请求值重算。多进程 CUDA IPC、Soft-RoCE 与真实只读裸盘对照属于另一份平台报告；本机只有1张GPU且GPUDirectRDMASupported=0，未验证多GPU、双机物理RDMA或GPUDirect RDMA。

| CSV | SHA256 |
|---|---|
| [warp-summary.csv](ubuntu-native-2026-11-30-serving/warp-summary.csv) | 09e610d9058082f7414c105036d3c8a8bef293d3b9cfa624320bbd11e6724715 |
| [warp-requests.csv](ubuntu-native-2026-11-30-serving/warp-requests.csv) | d9bce6114f9d959bbcf3dc37fd39f4e341eeb2dce0ed3fd99c44dfaedb959db8 |
| [warp-windows.csv](ubuntu-native-2026-11-30-serving/warp-windows.csv) | e6c9433efb6e62c5bf779e70563d3867a2441157672a32425601210fa7ce2e72 |

## 仓库外复现实验源码

下面折叠块提供实验 helper；它们直接链接/调用被测生产库，未修改生产算法。Python 里的模型和 venv 路径改为环境变量，其余实验逻辑与实测版本相同。`RUN` 为仓库外实验根目录，脚本放在 `$RUN/resume-metrics/`，仓库在 `$RUN/src/`，构建在 `$RUN/build/`。原实测 helper 的 SHA256 一并列出。

<details><summary>warp_requests.c（原实测 SHA256 a9a6547e025b620b7a7e7d768392fa52a8a9316536349d69a69133279e347bc0）</summary>

```c
#define _POSIX_C_SOURCE 200809L
#include "nv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <assert.h>
static uint64_t now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
int main(int argc,char **argv){
 assert(argc==3);NvModel model;nv_model_load(&model,argv[1]);NvTokenizer tok;nv_tokenizer_load(&tok,argv[2],model.config.vocab_size);
 int words;int *base=nv_encode(&tok,"Once upon a time there was a little girl who lived in a small village. She liked to play with her friends and read stories.",&words);
 puts("input_tokens,output_tokens,concurrency,round,position,mode,request,ttft_ns,ttlt_ns,ttot_ns,decode_tokens_s,batch_wall_ns,batch_qps,batch_output_tokens_s,preemptions,reused,flash_prefill_tokens,forward_tokens,output_ids,itl_ns");
 int sizes[]={32,128},concs[]={1,4,8};const char *names[]={"f16_eager","f16_graph","f16_graph_flash"};
 for(int shape=0;shape<2;shape++)for(int ci=0;ci<3;ci++){
  int length=sizes[shape],c=concs[ci];int prompts[8][128];
  for(int j=0;j<c;j++){prompts[j][0]=1;for(int k=1;k<length;k++)prompts[j][k]=base[1+((k-1+(k>=length-8?j:0))%(words-1))];}
  NvEngine engines[3];
  for(int m=0;m<3;m++){nv_engine_init(&engines[m],&model,(NvOptions){128,16,c,c*32,0});assert(nv_engine_use_cuda(&engines[m],1,m!=0));if(m==2)assert(nv_engine_use_flash_prefill(&engines[m]));}
  for(int round=-5;round<30;round++)for(int order=0;order<3;order++){
   int mode=(round+order+6)%3;NvEngine *ep=&engines[mode];ep->options.token_budget=c*32;int ids[8];
   for(int j=0;j<c;j++){ids[j]=nv_engine_add(ep,prompts[j],length,32,(NvSampling){0,1,123,1});assert(ids[j]>=0);}
   uint64_t stamps[8][32]={{0}};int observed[8]={0};uint64_t before_flash=ep->flash_prefill_tokens,before_forward=ep->forward_tokens;uint64_t begin=now();
   while(nv_engine_step(ep)){
    uint64_t stamp=now();int first=1;for(int j=0;j<c;j++){int n=ep->requests[ids[j]]->num_tokens-length;assert(n<=32);while(observed[j]<n)stamps[j][observed[j]++]=stamp;if(!n)first=0;}if(first)ep->options.token_budget=c;
   }
   uint64_t end=now();assert(!ep->preemptions && !ep->cache.hits);assert((mode==2)==(ep->flash_prefill_tokens>before_flash));assert(ep->forward_tokens-before_forward==(uint64_t)c*(length+31));
   if(round>=0)for(int j=0;j<c;j++){
    assert(observed[j]==32 && stamps[j][31]>stamps[j][0]);
    printf("%d,32,%d,%d,%d,%s,%d,%llu,%llu,%llu,%.9g,%llu,%.9g,%.9g,%llu,%llu,%llu,%llu,\"",length,c,round+1,order+1,names[mode],j,(unsigned long long)(stamps[j][0]-begin),(unsigned long long)(stamps[j][31]-begin),(unsigned long long)(end-begin),31e9/(stamps[j][31]-stamps[j][0]),(unsigned long long)(end-begin),c*1e9/(end-begin),c*32e9/(end-begin),(unsigned long long)ep->preemptions,(unsigned long long)ep->cache.hits,(unsigned long long)(ep->flash_prefill_tokens-before_flash),(unsigned long long)(ep->forward_tokens-before_forward));
    for(int k=0;k<32;k++)printf("%s%d",k?" ":"",ep->requests[ids[j]]->tokens[length+k]);
    printf("\",\"");for(int k=1;k<32;k++)printf("%s%llu",k==1?"":" ",(unsigned long long)(stamps[j][k]-stamps[j][k-1]));puts("\"");
   }
   fflush(stdout);
  }
  for(int m=0;m<3;m++)nv_engine_free(&engines[m]);
 }
 free(base);nv_tokenizer_free(&tok);nv_model_free(&model);return 0;
}
```

</details>
