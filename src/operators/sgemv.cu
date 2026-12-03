#include "miniinfer/operators.h"
#include "../cuda_ops.h"
#include "vector.cuh"
#include <type_traits>

/* Scalar, one CTA per row: deliberately simple reference GPU implementation. */
template<typename T> __global__ void mi_gemv_scalar_kernel(const T *w,const T *x,T *y,
    int m,int k,int lda,int xs,int ys) {
    const int row=blockIdx.x,b=blockIdx.y,t=threadIdx.x;
    float sum=0.f;
    for(size_t j=t;j<(size_t)k;j+=256)sum=fmaf(mi_read(w[(size_t)row*lda+j]),mi_read(x[(size_t)b*xs+j]),sum);
    __shared__ float tmp[256];
    tmp[t]=sum; __syncthreads();
    for(int d=128;d;d>>=1){if(t<d)tmp[t]+=tmp[t+d];__syncthreads();}
    if(!t)y[(size_t)b*ys+row]=mi_cast<T>(tmp[0]);
}

/* Four independent rows/CTA, one warp/row. No shared memory or CTA barrier.
 * Each warp covers adjacent 4-element groups, including scalar guarded tails.
 * W and X alignment is checked independently: offset views stay valid. */
template<typename T,bool ROUTED=false,typename W=T> __global__ void mi_gemv_vec4_kernel(
    const W *w,const T *x,T *y,int m,int k,int lda,int xs,int ys,const int32_t *ids,
    int shared_input,const float *scales) {
    const int lane=threadIdx.x&31,row=blockIdx.x*4+(threadIdx.x>>5),b=blockIdx.y;
    if(row>=m)return; // whole warp takes the same branch
    const size_t weight_row=ROUTED?(size_t)ids[b]*m+row:row;
    const T *input=x+(size_t)(ROUTED&&shared_input?b/2:b)*xs;
    float sum=0.f;
    for(size_t j=lane*4;j<(size_t)k;j+=128){
        const float4 a=mi_load_guarded(w+weight_row*lda+j,k-j);
        const float4 v=mi_load_guarded(input+j,k-j);
        sum=fmaf(a.x,v.x,sum);sum=fmaf(a.y,v.y,sum);
        sum=fmaf(a.z,v.z,sum);sum=fmaf(a.w,v.w,sum);
    }
    sum=mi_warp_sum(sum);
    if(!lane) {
        if(std::is_same<W,int8_t>::value) sum*=scales[weight_row];
        y[(size_t)b*ys+row]=mi_cast<T>(sum);
    }
}
template<typename T> static void launch(bool opt,const void *w,const void *x,void *y,
    int m,int k,int b,int lda,int xs,int ys,cudaStream_t s) {
    if(opt)mi_gemv_vec4_kernel<<<dim3((m-1)/4+1,b),128,0,s>>>((const T*)w,(const T*)x,(T*)y,m,k,lda,xs,ys,nullptr,0,nullptr);
    else mi_gemv_scalar_kernel<<<dim3(m,b),256,0,s>>>((const T*)w,(const T*)x,(T*)y,m,k,lda,xs,ys);
}
static cudaError_t dispatch(bool opt,mi_dtype dt,const void *w,const void *x,void *y,
    int m,int k,int b,int lda,int xs,int ys,cudaStream_t s) {
    if(!w||!x||!y||m<=0||k<=0||b<=0||b>65535||lda<k||xs<k||ys<m)return cudaErrorInvalidValue;
    const size_t align=dt==MI_F32?4:2;
    if((uintptr_t)w%align||(uintptr_t)x%align||(uintptr_t)y%align)return cudaErrorInvalidValue;
    switch(dt){
    case MI_F32:launch<float>(opt,w,x,y,m,k,b,lda,xs,ys,s);break;
    case MI_F16:launch<__half>(opt,w,x,y,m,k,b,lda,xs,ys,s);break;
    case MI_BF16:launch<__nv_bfloat16>(opt,w,x,y,m,k,b,lda,xs,ys,s);break;
    default:return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
extern "C" cudaError_t mi_sgemv_baseline(mi_dtype d,const void*w,const void*x,void*y,
    int m,int k,int b,int lda,int xs,int ys,cudaStream_t s){return dispatch(false,d,w,x,y,m,k,b,lda,xs,ys,s);}
extern "C" cudaError_t mi_sgemv_optimized(mi_dtype d,const void*w,const void*x,void*y,
    int m,int k,int b,int lda,int xs,int ys,cudaStream_t s){return dispatch(true,d,w,x,y,m,k,b,lda,xs,ys,s);}

extern "C" cudaError_t nv_expert_gemv(mi_dtype dtype,const void *w,const void *x,void *y,
    int m,int k,int routes,const int32_t *ids,int shared_input,cudaStream_t stream) {
    dim3 grid((m-1)/4+1,routes);
    #define RUN(T) mi_gemv_vec4_kernel<T,true><<<grid,128,0,stream>>>( \
        (const T*)w,(const T*)x,(T*)y,m,k,k,k,m,ids,shared_input,nullptr)
    switch(dtype) {
    case MI_F32: RUN(float); break;
    case MI_F16: RUN(__half); break;
    case MI_BF16: RUN(__nv_bfloat16); break;
    default: return cudaErrorInvalidValue;
    }
    #undef RUN
    return cudaGetLastError();
}

extern "C" cudaError_t nv_int8_gemv(mi_dtype dtype,const int8_t *w,const float *scales,
    const void *x,void *y,int m,int k,int rows,const int32_t *ids,int shared_input,cudaStream_t stream) {
    dim3 grid((m-1)/4+1,rows);
    #define RUN(T) do { \
        if(ids) mi_gemv_vec4_kernel<T,true,int8_t><<<grid,128,0,stream>>>( \
            w,(const T*)x,(T*)y,m,k,k,k,m,ids,shared_input,scales); \
        else mi_gemv_vec4_kernel<T,false,int8_t><<<grid,128,0,stream>>>( \
            w,(const T*)x,(T*)y,m,k,k,k,m,nullptr,0,scales); \
    } while(0)
    switch(dtype) {
    case MI_F32: RUN(float); break;
    case MI_F16: RUN(__half); break;
    case MI_BF16: RUN(__nv_bfloat16); break;
    default: return cudaErrorInvalidValue;
    }
    #undef RUN
    return cudaGetLastError();
}
