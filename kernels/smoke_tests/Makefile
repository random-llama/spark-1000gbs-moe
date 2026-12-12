# Clean-room standalone CUDA smoke suite for spark-1000gbs-moe
# Supports sm_121a (NVIDIA GB10 / DGX Spark), sm_90a (Hopper), and sm_89 (Ada).
NVCC       ?= nvcc
ARCH       ?= sm_121a
NVCC_FLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -I.. -Xptxas -v -lineinfo
TIMEOUT    ?= timeout 30s

BINS := smoke_coalesced_topk smoke_igdrem_l15 smoke_head_margin smoke_local_topk64_refill smoke_anchor_invariance

.PHONY: all test memcheck synccheck racecheck libk2 clean

all: $(BINS)

smoke_coalesced_topk: smoke_coalesced_topk.cu ../dsv41_coupled_moe_routing.cuh
	$(NVCC) $(NVCC_FLAGS) $< -o $@

smoke_igdrem_l15: smoke_igdrem_l15.cu ../dsv41_coupled_moe_routing.cuh
	$(NVCC) $(NVCC_FLAGS) $< -o $@

smoke_head_margin: smoke_head_margin.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

smoke_local_topk64_refill: smoke_local_topk64_refill.cu ../dsv41_local_topk64_refill.cuh
	$(NVCC) $(NVCC_FLAGS) $< -o $@

smoke_anchor_invariance: smoke_anchor_invariance.cu ../dsv41_coupled_moe_routing.cuh ../k2_transcode_eaq216.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

libk2: ../k2_transcode_eaq216.cu
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC -shared -Xptxas -v $< -o libk2_transcode_eaq216.so

test: $(BINS)
	$(TIMEOUT) ./smoke_coalesced_topk
	$(TIMEOUT) ./smoke_igdrem_l15
	$(TIMEOUT) ./smoke_head_margin
	$(TIMEOUT) ./smoke_local_topk64_refill
	$(TIMEOUT) ./smoke_anchor_invariance

memcheck: $(BINS)
	$(TIMEOUT) compute-sanitizer --tool memcheck --error-exitcode 1 ./smoke_coalesced_topk
	$(TIMEOUT) compute-sanitizer --tool memcheck --error-exitcode 1 ./smoke_igdrem_l15
	$(TIMEOUT) compute-sanitizer --tool memcheck --error-exitcode 1 ./smoke_local_topk64_refill
	$(TIMEOUT) compute-sanitizer --tool memcheck --error-exitcode 1 ./smoke_anchor_invariance

synccheck: $(BINS)
	$(TIMEOUT) compute-sanitizer --tool synccheck --error-exitcode 1 ./smoke_coalesced_topk
	$(TIMEOUT) compute-sanitizer --tool synccheck --error-exitcode 1 ./smoke_igdrem_l15
	$(TIMEOUT) compute-sanitizer --tool synccheck --error-exitcode 1 ./smoke_local_topk64_refill
	$(TIMEOUT) compute-sanitizer --tool synccheck --error-exitcode 1 ./smoke_anchor_invariance

racecheck: $(BINS)
	$(TIMEOUT) compute-sanitizer --tool racecheck --error-exitcode 1 ./smoke_anchor_invariance

clean:
	rm -f $(BINS) libk2_transcode_eaq216.so
