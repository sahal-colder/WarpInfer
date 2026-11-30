# 单机多进程 GPU 平台补测（2026-11-30）

测试日期 2026-11-30，Australia/Perth。按用户限定的“只有这一台 Linux，做分进程测试”，运行独立 producer/consumer CUDA 上下文。WarpInfer 生产库被测 SHA 保持 `b6c77f49f5be41eeacfe02f0035086f7df3c519a`，本轮没有改动/调用引擎来声称多 GPU 推理；这是平台传输微基准，独立于主报告的 Decode 和生成性能。

环境与主报告相同：原生 Ubuntu22.04.5、Linux6.8.0-149-generic、i7-13700H、单张 RTX4060 Laptop 8188MiB/CC8.9、Driver615.71.09、NVCC13.4.92。独立 CUDA 能力探针实测 `cuda_device_count=1`，GPUDirectRDMASupported 查询成功但值为0；初始无物理 RDMA HCA。多进程不等同于多 GPU，未执行 GPUDirect RDMA 数据面。

## CUDA IPC 对照

程序在任何 CUDA 初始化前 fork，producer/consumer 各自初始化 device0 上的独立上下文。producer 用 CUDA kernel 生成确定性载荷并保持源显存存活；consumer 分配自己的目标显存。IPC 路径通过 cudaIpcGetMemHandle/OpenMemHandle 共享 producer 显存，IPC event 协调后 D2D 到 consumer 私有显存；Host staging 路径由 producer D2H 到共享 mmap/pinned host 内存，控制消息确认后 consumer H2D 到自己的显存。两侧均包括相同 Unix socket 控制往返和最终 stream synchronize。

每个尺寸两路径各预热5次，30组成对样本、逐轮交替顺序。wall 计时从 consumer 发命令前至最终同步，排除进程启动、上下文/分配/IPC handle 导入与计时后的逐字节验证。每个样本计时后把目标回读至 host，核对全部 bytes；180/180 成功。consumer event 只涵盖 consumer 端 GPU 工作，不能与含 producer D2H 的 wall 时间混用；CSV 同时保存两个进程的 CPU 时间。显存源重复使用、无 L2 驱逐，未锁频、图形桌面保留，方法/尺寸以外不外推。

下表 P50/P95 为 nearest-rank wall 时延，逻辑吞吐=payload/P50；较高 IPC GiB/s 是同一 GPU 显存复制的结果，不是 PCIe、RDMA 或跨 GPU 带宽。

| payload bytes | 路径 | n | P50 µs | P95 µs | 逻辑 GiB/s |
|---|---|---|---|---|---|
| 4096 | shared_host_staging | 30 | 17.616 | 26.077 | 0.217 |
| 4096 | cuda_ipc_d2d | 30 | 14.228 | 16.065 | 0.268 |
| 1048576 | shared_host_staging | 30 | 233.637 | 263.280 | 4.180 |
| 1048576 | cuda_ipc_d2d | 30 | 52.685 | 111.927 | 18.536 |
| 16777216 | shared_host_staging | 30 | 3256.026 | 3551.230 | 4.799 |
| 16777216 | cuda_ipc_d2d | 30 | 165.289 | 261.275 | 94.531 |

## 复现

以下 helper 完整源码保存在仓库外编译，NVCC `-O3 -lineinfo -arch=sm_89`。各 payload 独立执行以保证 fork 前未初始化 CUDA。通过主报告相同 guard 监测本程序进程树，两个 CUDA 进程都属于该测试，不放行外部 GPU 作业；计时日志/原始输出不放入源码仓库。

```bash
nvcc -O3 -lineinfo -arch=sm_89 "$RUN/cuda_ipc_bench.cu" -o "$RUN/cuda_ipc_bench"
export NV_BENCH_MAX_SWAP_MIB=2048
for BYTES in 4096 1048576 16777216; do
 python3 "$SRC/benchmarks/audit/guard_command.py" "$RUN/telemetry.jsonl" -- "$RUN/cuda_ipc_bench" "$BYTES" > "$RUN/ipc-$BYTES.csv"
done
```

helper 源码 SHA256：`c4ff18a72955499082fe0edb88661e805794ad0c17396d9d279ba8fa3bd6c8ed`。

```cpp
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#define CUDA(x) do{cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));exit(1);}}while(0)
static uint64_t clock_ns(clockid_t clock){timespec t;clock_gettime(clock,&t);return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;}
static void exact(int fd,void *buf,size_t n,bool send){char *p=(char*)buf;while(n){ssize_t k=send?write(fd,p,n):read(fd,p,n);if(k<=0){perror("IPC control");exit(1);}p+=k;n-=k;}}
__global__ void fill(unsigned char *p,size_t n){for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)p[i]=(unsigned char)((i*17u)^(i>>9)^0xa5u);}
struct handles{cudaIpcMemHandle_t memory;cudaIpcEventHandle_t event;};
struct ack{uint64_t producer_cpu_ns;};
int main(int argc,char **argv){
 if(argc!=2)return 2;size_t bytes=strtoull(argv[1],nullptr,10);if(!bytes||bytes%4096||bytes>67108864)return 2;
 void *host=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);if(host==MAP_FAILED)return 1;
 int fd[2];if(socketpair(AF_UNIX,SOCK_STREAM,0,fd))return 1;pid_t producer=fork();if(producer<0)return 1;
 if(!producer){
  close(fd[0]);CUDA(cudaSetDevice(0));CUDA(cudaHostRegister(host,bytes,cudaHostRegisterPortable));
  unsigned char *source;CUDA(cudaMalloc(&source,bytes));cudaStream_t stream;CUDA(cudaStreamCreate(&stream));
  fill<<<256,256,0,stream>>>(source,bytes);CUDA(cudaGetLastError());CUDA(cudaStreamSynchronize(stream));
  cudaEvent_t ready;CUDA(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming|cudaEventInterprocess));
  handles h;CUDA(cudaIpcGetMemHandle(&h.memory,source));CUDA(cudaIpcGetEventHandle(&h.event,ready));exact(fd[1],&h,sizeof(h),true);
  for(;;){char mode;ssize_t n=read(fd[1],&mode,1);if(n<=0||mode=='Q')break;uint64_t start=clock_ns(CLOCK_PROCESS_CPUTIME_ID);
   if(mode=='H'){CUDA(cudaMemcpyAsync(host,source,bytes,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));}
   else if(mode=='I'){CUDA(cudaEventRecord(ready,stream));}else return 2;
   ack a{clock_ns(CLOCK_PROCESS_CPUTIME_ID)-start};exact(fd[1],&a,sizeof(a),true);
  }
  CUDA(cudaEventDestroy(ready));CUDA(cudaStreamDestroy(stream));CUDA(cudaFree(source));CUDA(cudaHostUnregister(host));close(fd[1]);munmap(host,bytes);return 0;
 }
 close(fd[1]);CUDA(cudaSetDevice(0));CUDA(cudaHostRegister(host,bytes,cudaHostRegisterPortable));
 handles h;exact(fd[0],&h,sizeof(h),false);void *remote;CUDA(cudaIpcOpenMemHandle(&remote,h.memory,cudaIpcMemLazyEnablePeerAccess));
 cudaEvent_t ready,start,stop;CUDA(cudaIpcOpenEventHandle(&ready,h.event));CUDA(cudaEventCreate(&start));CUDA(cudaEventCreate(&stop));
 unsigned char *dest;CUDA(cudaMalloc(&dest,bytes));cudaStream_t stream;CUDA(cudaStreamCreate(&stream));unsigned char *actual=(unsigned char*)malloc(bytes);
 fprintf(stderr,"producer_pid=%d consumer_pid=%d single_cuda_device=0 payload=%zu\n",producer,getpid(),bytes);
 puts("payload_bytes,round,position,path,wall_ns,consumer_event_ms,consumer_cpu_ns,producer_cpu_ns,verified_bytes");
 for(int round=-5;round<30;round++)for(int position=0;position<2;position++){
  bool ipc=(round+position+6)%2;char mode=ipc?'I':'H';uint64_t cpu=clock_ns(CLOCK_PROCESS_CPUTIME_ID),begin=clock_ns(CLOCK_MONOTONIC);
  exact(fd[0],&mode,1,true);ack a;exact(fd[0],&a,sizeof(a),false);
  CUDA(cudaEventRecord(start,stream));
  if(ipc){CUDA(cudaStreamWaitEvent(stream,ready,0));CUDA(cudaMemcpyAsync(dest,remote,bytes,cudaMemcpyDeviceToDevice,stream));}
  else {CUDA(cudaMemcpyAsync(dest,host,bytes,cudaMemcpyHostToDevice,stream));}
  CUDA(cudaEventRecord(stop,stream));CUDA(cudaStreamSynchronize(stream));uint64_t end=clock_ns(CLOCK_MONOTONIC),used=clock_ns(CLOCK_PROCESS_CPUTIME_ID)-cpu;
  float ms;CUDA(cudaEventElapsedTime(&ms,start,stop));CUDA(cudaMemcpy(actual,dest,bytes,cudaMemcpyDeviceToHost));
  for(size_t i=0;i<bytes;i++)if(actual[i]!=(unsigned char)((i*17u)^(i>>9)^0xa5u)){fprintf(stderr,"payload mismatch at %zu\n",i);return 1;}
  if(round>=0)printf("%zu,%d,%d,%s,%llu,%.9g,%llu,%llu,%zu\n",bytes,round+1,position+1,ipc?"cuda_ipc_d2d":"shared_host_staging",(unsigned long long)(end-begin),ms,(unsigned long long)used,(unsigned long long)a.producer_cpu_ns,bytes);
 }
 CUDA(cudaIpcCloseMemHandle(remote));char quit='Q';exact(fd[0],&quit,1,true);close(fd[0]);int status;waitpid(producer,&status,0);if(!WIFEXITED(status)||WEXITSTATUS(status))return 1;
 CUDA(cudaStreamDestroy(stream));CUDA(cudaEventDestroy(ready));CUDA(cudaEventDestroy(start));CUDA(cudaEventDestroy(stop));CUDA(cudaFree(dest));CUDA(cudaHostUnregister(host));free(actual);munmap(host,bytes);return 0;
}
```

[180 个逐轮样本](ubuntu-native-2026-11-30-hardware-followup-cuda-ipc-samples.csv)。原始 PID、显存/主存/温度/时钟 telemetry 保留本机，不上传主机标识。

真实专用 Samsung NVMe 只读 SPDK PCIe/io_uring 与新一轮 RXE 多进程测试见 [KV-Fabric 硬件补测](https://github.com/sahal-colder/kv-fabric/blob/main/docs/performance/ubuntu-native-2026-11-30-hardware-followup.md)。本轮发现此前 `lsblk` 未显示的 VFIO 专用盘，已修正 KV-Fabric 主报告。

边界：单 GPU IPC 实测完成；跨 GPU P2P/NCCL、多 GPU Decode 和 GPUDirect RDMA 数据面未测。能力检测结果不会计作这些数据面用例通过。
