# Common tasks. `make help` lists them.

BLOOD ?= blood
PYTHON ?= python3

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB_EXT := dylib
else
LIB_EXT := so
endif

LIB_DIR := python/src/blood_geometry/_lib
LIB := $(LIB_DIR)/libblood_geometry.$(LIB_EXT)
BLOOD_SOURCES := $(wildcard pkg/geo_cabi/*.blood) workspace.blood package.lock

.PHONY: help deps check test asan lib pytest wheel bench orbit clean

help:
	@echo "make deps    - fetch the locked Incantation packages (once after cloning; needs the network)"
	@echo "make check   - type-check and lint the Blood packages"
	@echo "make test    - run the Blood tests"
	@echo "make asan    - run the Blood tests under the address sanitizer"
	@echo "make lib     - build the shared library into the Python package"
	@echo "make pytest  - build the library and run the Python tests"
	@echo "make wheel   - build a wheel into python/dist"
	@echo "make bench   - run the benchmarks and rewrite docs/benchmarks.md"
	@echo "make orbit   - run the interactive terminal globe and 3D viewer"
	@echo "make clean   - remove build output"
	@echo "Set BLOOD_CPU=generic for a library that runs on any 64-bit CPU."

# package.lock pins the Incantation packages.
deps:
	$(BLOOD) pkg fetch

check:
	$(BLOOD) check
	$(BLOOD) lint

test:
	$(BLOOD) test

asan:
	$(BLOOD) test --asan

lib: $(LIB)

$(LIB): $(BLOOD_SOURCES)
	mkdir -p $(LIB_DIR) build
	$(BLOOD) build geo_cabi --release --emit cdylib --rt-prefix geo --emit-header build/geo.h -o $(LIB)

pytest: lib
	cd python && PYTHONPATH=src $(PYTHON) -m pytest -q
	PYTHONPATH=python/src $(PYTHON) -m pytest -q examples/orbit

orbit: PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,$(PYTHON))
ifeq ($(UNAME_S),Darwin)
orbit: build/orbit_metal.dylib

build/orbit_metal.dylib: examples/orbit/metal.m
	mkdir -p build
	/usr/bin/clang -O3 -fobjc-arc -dynamiclib -framework Foundation -framework Metal $< -o $@
endif
orbit: lib
	@PYTHONPATH=python/src $(PYTHON) -m examples.orbit $(ARGS)

wheel: lib
	rm -rf python/src/blood_geometry/_licenses python/build
	mkdir -p python/src/blood_geometry/_licenses/blood python/src/blood_geometry/_licenses/incantation
	cp LICENSE THIRD-PARTY-NOTICES.md python/src/blood_geometry/_licenses/
	cp licenses/blood/* python/src/blood_geometry/_licenses/blood/
	cp licenses/incantation/LICENSE python/src/blood_geometry/_licenses/incantation/
	cp README.md python/README.md
	cd python && $(PYTHON) -m build --wheel --outdir dist
	rm -f python/README.md

bench: lib
	PYTHONPATH=python/src $(PYTHON) bench/run.py

clean:
	rm -rf build python/build python/dist python/src/blood_geometry/_lib python/src/blood_geometry/_licenses
	rm -rf python/src/*.egg-info python/.pytest_cache python/.hypothesis
