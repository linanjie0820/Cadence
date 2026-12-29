CUDA_HOME ?= /usr/local/cuda
NVCC := $(CUDA_HOME)/bin/nvcc
.PHONY: all
all: direct.so vec.so

direct.so: direct.cpp
	$(NVCC) -O3 -shared -Xcompiler -fPIC -std=c++17 $< -lcublas -o $@

vec.so: vec.cu
	$(NVCC) -O3 -shared -Xcompiler -fPIC -std=c++17 -arch=sm_80 $< -o $@
