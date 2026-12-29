#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using BF=__nv_bfloat16;
template<int C> struct alignas(2*C) Vec {BF data[C];};
template<int K,int C,int T,int U>
__global__ void vec(const BF *__restrict__ x, const uintptr_t *__restrict__ tables, const int64_t *__restrict__ end,
 const int64_t *__restrict__ ids,BF *__restrict__ y,int N,int rows) {
  const int e=rows<128?int(ids[blockIdx.y]):int(blockIdx.y);
  const int lo=e?int(end[e-1]):0;
  if (int(end[e])-lo!=1) return;
  constexpr int D=16/C,R=T/D;
  const int tid=threadIdx.x,lane=tid%D;
  const int col=R*blockIdx.x+tid/D;
  const Vec<C> *w=reinterpret_cast<const Vec<C>*>(tables[e])+col*(K/C);
  const Vec<C> *in=reinterpret_cast<const Vec<C>*>(x+lo*K);
  float s[C]={};
  #pragma unroll U
  for(int a=0;a<K/C;a+=D){
    const auto p=in[a+lane];const auto q=w[a+lane];
    #pragma unroll
    for (int j=0;j<C;j++)s[j]=__fmaf_rn(__bfloat162float(p.data[j]),__bfloat162float(q.data[j]),s[j]);
  }
  #pragma unroll
  for (int h=D/2;h>=1;h/=2) {
     #pragma unroll
     for(int j=0;j<C;j++)s[j]=__fadd_rn(s[j],__shfl_down_sync(0xffffffffu,s[j],h,D));
  }
  #pragma unroll
  for(int h=C/2;h>=1;h/=2){
    #pragma unroll
    for(int j=0;j<h;j++)s[j]=__fadd_rn(s[j],s[j+h]);
  }
  if(lane==0)y[lo*N+col]=__float2bfloat16_rn(s[0]);
}
#define TEST(I,C,T,U) case I: {dim3 g(N/(C*T/16),rows<128?rows:128); \
if(K==2048) vec<2048,C,T,U><<<g,T,0,stream>>>(x,points,end,ids,y,N,rows); \
else vec<768,C,T,U><<<g,T,0,stream>>>(x,points,end,ids,y,N,rows); break;}
extern "C" int dispatch(const BF* x,const uintptr_t* points,const int64_t* end,const int64_t* ids,
 BF* y,int N,int K,int rows,cudaStream_t stream,int opt){
   if(!((N==768&&K==2048)||(N==2048&&K==768)))return -1;
   switch(opt){
     TEST(0,1,128,8)
     TEST(1,2,128,8)
     TEST(2,4,128,4)
     TEST(3,8,128,4)
     TEST(4,4,64,8)
     TEST(5,8,64,4)
     TEST(6,8,32,4)
     TEST(7,2,128,16)
     TEST(8,4,128,8)
     TEST(9,8,128,8)
     TEST(10,4,128,16)
     TEST(11,8,64,8)
     TEST(12,8,64,16)
     TEST(13,4,64,4)
     TEST(14,8,32,8)
     TEST(15,8,32,16)
     default:return -1;
   }
   return (int)cudaGetLastError();
}
