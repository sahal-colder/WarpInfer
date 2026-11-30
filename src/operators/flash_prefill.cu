#include "nv_attention.h"
#include "attention_shape.cuh"
#include "vector.cuh"
#include <math.h>

constexpr int QUERY_TILE = 4;
constexpr int KV_TILE = 16;

// Four causal query rows reuse each K/V tile. Only running softmax state and
// the output accumulator survive a tile, so there is no global score buffer.
template<typename T,int CHANNELS>
__global__ void nv_flash_prefill_kernel(const T *q,T *out,NvAttention a,int start,int rows) {
    extern __shared__ float shared[];
    T *keys=reinterpret_cast<T*>(shared), *values=keys+KV_TILE*a.head_dim;
    int tid=threadIdx.x, lane=tid%32, head=blockIdx.y, dim=a.head_dim;
    int first=blockIdx.x*QUERY_TILE, row=first+tid/32;
    int kv_head=head/(a.heads/a.kv_heads), pos=start+row;
    int end=start+min(first+QUERY_TILE,rows);
    size_t query_offset=((size_t)row*a.heads+head)*dim;

    float query[CHANNELS]={}, result[CHANNELS]={};
    #pragma unroll
    for(int i=0;i<CHANNELS;i++) {
        int channel=lane+i*32;
        if(row<rows&&channel<dim) query[i]=mi_read(q[query_offset+channel]);
    }
    float maximum=-INFINITY, denominator=0.f, scale=rsqrtf((float)dim);
    for(int base=0;base<end;base+=KV_TILE) {
        int count=min(KV_TILE,end-base);
        for(int i=tid;i<count*dim;i+=blockDim.x) {
            int token=base+i/dim, channel=i%dim;
            int physical=a.d_block_table[token/a.page_tokens];
            const T *page=physical>=0&&physical<a.num_pages?(const T*)a.d_pages[physical]:nullptr;
            if(!page) {
                atomicOr(a.d_error,2);
                keys[i]=values[i]=mi_cast<T>(0.f);
            } else {
                size_t offset=((size_t)(token%a.page_tokens)*a.kv_heads+kv_head)*dim+channel;
                keys[i]=page[offset];
                values[i]=page[(size_t)a.page_tokens*a.kv_heads*dim+offset];
            }
        }
        __syncthreads();

        int valid=min(count,pos+1-base);
        if(row<rows&&valid>0) {
            float scores[KV_TILE]={}, next_max=maximum;
            #pragma unroll
            for(int j=0;j<KV_TILE;j++) if(j<valid) {
                float dot=0.f;
                #pragma unroll
                for(int i=0;i<CHANNELS;i++) {
                    int channel=lane+i*32;
                    if(channel<dim) dot=fmaf(query[i],mi_read(keys[j*dim+channel]),dot);
                }
                dot=mi_warp_sum(dot);
                scores[j]=__shfl_sync(0xffffffff,dot,0)*scale;
                next_max=fmaxf(next_max,scores[j]);
            }
            float old_scale=__expf(maximum-next_max);
            denominator*=old_scale;
            #pragma unroll
            for(int i=0;i<CHANNELS;i++) result[i]*=old_scale;
            #pragma unroll
            for(int j=0;j<KV_TILE;j++) if(j<valid) {
                float weight=__expf(scores[j]-next_max);
                denominator+=weight;
                #pragma unroll
                for(int i=0;i<CHANNELS;i++) {
                    int channel=lane+i*32;
                    if(channel<dim) result[i]=fmaf(weight,mi_read(values[j*dim+channel]),result[i]);
                }
            }
            maximum=next_max;
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<CHANNELS;i++) {
        int channel=lane+i*32;
        if(row<rows&&channel<dim) out[query_offset+channel]=mi_cast<T>(result[i]/denominator);
    }
}

template<typename T>
static void launch(const void *q,void *out,NvAttention a,int start,int rows,cudaStream_t stream) {
    dim3 grid((rows-1)/QUERY_TILE+1,a.heads);
    size_t shared=2*KV_TILE*a.head_dim*sizeof(T);
    #define RUN(N) nv_flash_prefill_kernel<T,N><<<grid,32*QUERY_TILE,shared,stream>>>( \
        (const T*)q,(T*)out,a,start,rows)
    if(a.head_dim<=32) RUN(1);
    else if(a.head_dim<=64) RUN(2);
    else if(a.head_dim<=128) RUN(4);
    else RUN(8);
    #undef RUN
}

extern "C" cudaError_t nv_flash_prefill(mi_dtype dtype,const void *q,void *out,
    NvAttention a,int start,int rows,cudaStream_t stream) {
    if(!nv_shape_ok(a)||a.batch!=1||!q||!out||!a.d_pages||!a.d_block_table||!a.d_error||
        start<0||rows<1||rows>a.max_blocks*a.page_tokens-start) return cudaErrorInvalidValue;
    size_t align=dtype==MI_F32?4:2;
    if((uintptr_t)q%align||(uintptr_t)out%align) return cudaErrorInvalidValue;
    switch(dtype) {
    case MI_F32: launch<float>(q,out,a,start,rows,stream); break;
    case MI_F16: launch<__half>(q,out,a,start,rows,stream); break;
    case MI_BF16: launch<__nv_bfloat16>(q,out,a,start,rows,stream); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
