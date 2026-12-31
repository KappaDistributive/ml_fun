# Builds every examples/*.cu with bin/cucc: nvcc if available, else the CPU
# simulator. Force a backend with `make CUDASIM=1` (sim) or `make CUDASIM=0`.
CUCC     := bin/cucc
ARCH     ?= native
CUFLAGS  ?= -O2 -g -arch=$(ARCH)
BUILD    := build

SRCS := $(wildcard examples/*.cu)
BINS := $(patsubst examples/%.cu,$(BUILD)/%,$(SRCS))
HDRS := $(wildcard examples/*.cuh) $(wildcard cudasim/include/*.h)

export CUDASIM

.PHONY: all run clean
all: $(BINS)

$(BUILD)/%: examples/%.cu $(HDRS) $(CUCC) | $(BUILD)
	$(CUCC) $(CUFLAGS) $< -o $@

$(BUILD):
	mkdir -p $@

run: all
	@set -e; for b in $(BINS); do echo "== $$b"; ./$$b; done

clean:
	rm -rf $(BUILD)
