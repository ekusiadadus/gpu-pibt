NVCC ?= nvcc
CUDA_ARCH ?= native
PYTHON ?= python3
REFERENCE := .reference/pypibt
REFERENCE_COMMIT := a3c97f60413c6619a29a5022969896bc54877edc

.PHONY: all reference test clean
all: gpu_pibt/libgpu_pibt.so

gpu_pibt/libgpu_pibt.so: gpu_pibt/kernels.cu gpu_pibt/portfolio.cuh include/gpu_pibt/gpu_pibt.h
	$(NVCC) -arch=$(CUDA_ARCH) -std=c++17 -O3 --fmad=false -Xcompiler=-fPIC --shared -o $@ $<

reference:
	git init -q $(REFERENCE)
	git -C $(REFERENCE) fetch --depth 1 https://github.com/Kei18/pypibt.git $(REFERENCE_COMMIT)
	git -C $(REFERENCE) checkout --detach $(REFERENCE_COMMIT)

test: all
	@test "$$(git -C $(REFERENCE) rev-parse HEAD 2>/dev/null)" = "$(REFERENCE_COMMIT)" || { echo "Run make reference first"; exit 1; }
	$(PYTHON) -m pytest $(PYTEST_ARGS)

clean:
	rm -f gpu_pibt/libgpu_pibt.so
