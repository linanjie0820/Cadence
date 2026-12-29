// The PyTorch CUDA handle, stream, layout, and native per-expert operands are retained.
#include <cublas_v2.h>
#include <stdint.h>
extern "C" int expert_mm(uintptr_t handle, const uintptr_t* w, int e, int rows,
  const int* ends, uintptr_t a, uintptr_t b, int n, int k, int algo) {
  int i=0;
  const float alpha=1.0f,beta=0.0f;
  if (!handle||!a||!b||e!=128||ends[e-1]!=rows||!((n==2048&&k==768)||(n==768&&k==2048))) return -1;
  for (int j=0;j<e;j++) {
    int stop=ends[j], m=stop-i;
    if(m<0||stop>rows||!w[j])return -2;
    if (m>0){
      auto err=cublasGemmEx(reinterpret_cast<cublasHandle_t>(handle),CUBLAS_OP_T,CUBLAS_OP_N,
         n,m,k,&alpha,reinterpret_cast<void*>(w[j]),CUDA_R_16BF,k,
         reinterpret_cast<void*>(a+2ULL*i*k),CUDA_R_16BF,k,&beta,
         reinterpret_cast<void*>(b+2ULL*i*n),CUDA_R_16BF,n,CUBLAS_COMPUTE_32F,
         algo?CUBLAS_GEMM_DEFAULT_TENSOR_OP:CUBLAS_GEMM_DEFAULT);
      if(err!=CUBLAS_STATUS_SUCCESS)return (int)err;
    }
    i=stop;
  }
  return 0;
}
