// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <sstream>
namespace {
__global__ void checksum_kernel(uint64_t seed,int rounds,uint64_t*out){
  uint64_t x=seed+threadIdx.x+uint64_t(blockIdx.x)*blockDim.x;
  for(int i=0;i<rounds;i++){x^=x<<13;x^=x>>7;x^=x<<17;}
  atomicAdd((unsigned long long*)out,(unsigned long long)x);
}
__global__ void straggler_kernel(uint64_t seed,int rounds,uint64_t*out){
  uint64_t x=seed+threadIdx.x;for(int i=0;i<rounds*4;i++){x=(x*6364136223846793005ULL)+1;atomicAdd((unsigned long long*)out,x&1);}
}
__global__ void cooperative_kernel(uint64_t seed,int rounds,uint64_t*out){
  extern __shared__ uint64_t lds[];uint64_t x=seed+threadIdx.x+uint64_t(blockIdx.x)*blockDim.x;
  for(int i=0;i<rounds;i++){x^=x<<13;x^=x>>7;x^=x<<17;}lds[threadIdx.x]=x;__syncthreads();
  for(unsigned stride=blockDim.x/2;stride;stride>>=1){if(threadIdx.x<stride)lds[threadIdx.x]^=lds[threadIdx.x+stride];__syncthreads();}
  if(threadIdx.x==0)atomicXor((unsigned long long*)out,(unsigned long long)lds[0]);
}
__global__ void context_kernel(uint64_t seed,int rounds,uint64_t*out){
  __shared__ uint64_t lds[256];uint64_t x=seed^threadIdx.x;
  for(int i=0;i<rounds;i++){x=x*2862933555777941757ULL+3037000493ULL;}
  lds[threadIdx.x]=x;__syncthreads();atomicXor((unsigned long long*)out,(unsigned long long)lds[threadIdx.x]);
}
}
namespace cwsr {
bool run_workload(int device,int kind,uint64_t seed,int iterations,double*ms,uint64_t*sum,std::string*err){
  hipStream_t stream=nullptr;uint64_t*dev=nullptr;hipEvent_t a=nullptr,b=nullptr;
  auto cleanup=[&](std::string* cleanup_error){
    auto note=[&](hipError_t s,const char*w){if(s!=hipSuccess&&cleanup_error&&cleanup_error->empty())*cleanup_error=std::string(w)+": "+hipGetErrorString(s);};
    if(dev){note(hipFree(dev),"hipFree");dev=nullptr;}if(a){note(hipEventDestroy(a),"hipEventDestroy");a=nullptr;}
    if(b){note(hipEventDestroy(b),"hipEventDestroy");b=nullptr;}if(stream){note(hipStreamDestroy(stream),"hipStreamDestroy");stream=nullptr;}
  };
  try{
    auto ck=[&](hipError_t s,const char*w){if(s!=hipSuccess)throw std::runtime_error(std::string(w)+": "+hipGetErrorString(s));};
    ck(hipSetDevice(device),"hipSetDevice");ck(hipStreamCreate(&stream),"hipStreamCreate");
    ck(hipEventCreate(&a),"hipEventCreate");ck(hipEventCreate(&b),"hipEventCreate");
    ck(hipMalloc(&dev,sizeof(uint64_t)),"hipMalloc");ck(hipMemsetAsync(dev,0,sizeof(uint64_t),stream),"hipMemsetAsync");
    ck(hipEventRecord(a,stream),"hipEventRecord");
    int rounds=kind==2?max(1000,iterations*1000):max(100,iterations*100);
    if(kind==2)straggler_kernel<<<64,256,0,stream>>>(seed,rounds,dev);
    else if(kind==3){
      int coop=0,sm=0;ck(hipDeviceGetAttribute(&coop,hipDeviceAttributeCooperativeLaunch,device),"cooperative attribute");
      ck(hipDeviceGetAttribute(&sm,hipDeviceAttributeMultiprocessorCount,device),"multiprocessor attribute");
      if(!coop)throw std::runtime_error("cooperative launch unsupported");
      void*args[]={&seed,&rounds,&dev};ck(hipLaunchCooperativeKernel((void*)cooperative_kernel,dim3(std::max(1,std::min(sm,64))),dim3(256),args,256*sizeof(uint64_t),stream),"hipLaunchCooperativeKernel");
    }else if(kind==8)context_kernel<<<64,256,0,stream>>>(seed,rounds,dev);
    else if(kind==4){for(int i=0;i<std::max(1,iterations);++i)checksum_kernel<<<1,64,0,stream>>>(seed+i,16,dev);}
    else checksum_kernel<<<64,256,0,stream>>>(seed,rounds,dev);
    ck(hipGetLastError(),"kernel launch");ck(hipEventRecord(b,stream),"hipEventRecord");
    ck(hipEventSynchronize(b),"hipEventSynchronize");float f=0;ck(hipEventElapsedTime(&f,a,b),"hipEventElapsedTime");*ms=f;
    ck(hipMemcpyAsync(sum,dev,sizeof(uint64_t),hipMemcpyDeviceToHost,stream),"hipMemcpyAsync");
    ck(hipStreamSynchronize(stream),"hipStreamSynchronize");
    if(kind==8){
      const uint64_t first=*sum;ck(hipMemsetAsync(dev,0,sizeof(uint64_t),stream),"hipMemsetAsync");
      context_kernel<<<64,256,0,stream>>>(seed,rounds,dev);ck(hipGetLastError(),"context kernel relaunch");
      ck(hipMemcpyAsync(sum,dev,sizeof(uint64_t),hipMemcpyDeviceToHost,stream),"hipMemcpyAsync");
      ck(hipStreamSynchronize(stream),"hipStreamSynchronize");
      if(*sum!=first)throw std::runtime_error("context-derived checksum changed across repeated execution");
    }
    std::string ce;cleanup(&ce);if(!ce.empty())throw std::runtime_error(ce);return true;
  }catch(const std::exception&e){if(err)*err=e.what();std::string ce;cleanup(&ce);if(err&&!ce.empty())*err+="; cleanup: "+ce;return false;}
}
}
