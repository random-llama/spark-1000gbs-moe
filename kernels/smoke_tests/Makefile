# Clean-room standalone CUDA smoke suite for spark-1000gbs-moe
# Supports sm_121a (NVIDIA GB10 / DGX Spark), sm_90a (Hopper), and sm_89 (Ada).
NVCC       ?= nvcc
ARCH       ?= sm_121a
NVCC_FLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -I.. -Xptxas -v -lineinfo
TIMEOUT    ?= timeout 30s

BINS := smoke_coalesced_topk smoke_igdrem_l15 smoke_head_margin

.PHONY: all test memcheck synccheck libk2 clean

all: $(BINS)

smoke_coalesced_topk: smoke_coalesced_topk.cu ../dsv41_coupled_moe_routing.cuh
	$(NVCC) $(NVCC_FLAGS) $< -o $@

smoke_igdrem_l15: smoke_igdrem_l15.cu ../dsv41_coupled_moe_routing.cuh
	$(NVCC) $(NVCC_FLAGS) $< -o $@

smoke_head_margin: smoke_head_margin.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

libk2: ../k2_transcode_eaq216.cu
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC -shared -Xptxas -v $< -o libk2_transcode_eaq216.so

test: $(BINS)
	$(TIMEOUT) ./smoke_coalesced_topk
	$(TIMEOUT) ./smoke_igdrem_l15
	$(TIMEOUT) ./smoke_head_margin

memcheck: $(BINS)
	$(TIMEOUT) compute-sanitizer --tool memcheck --error-exitcode 1 ./smoke_coalesced_topk
	$(TIMEOUT) compute-sanitizer --tool memcheck --error-exitcode 1 ./smoke_igdrem_l15

synccheck: $(BINS)
	$(TIMEOUT) compute-sanitizer --tool synccheck --error-exitcode 1 ./smoke_coalesced_topk
	$(TIMEOUT) compute-sanitizer --tool synccheck --error-exitcode 1 ./smoke_igdrem_l15

clean:
	rm -f $(BINS) libk2_transcode_eaq216.so
