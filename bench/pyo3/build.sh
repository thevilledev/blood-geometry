#!/bin/sh
# Run from the repository root after make lib. Only the comparison needs this.
set -eu
lib="$PWD/python/src/blood_geometry/_lib"
export PYO3_PYTHON="$(command -v python)" PYO3_BUILD_EXTENSION_MODULE=1
set -- -L "native=$lib" -C "link-arg=-Wl,-rpath,$lib"
case "$(uname -s)" in
    Darwin) ext=dylib; set -- "$@" -C link-arg=-Wl,-undefined,dynamic_lookup ;;
    Linux) ext=so ;;
esac
cargo rustc --manifest-path bench/pyo3/Cargo.toml --release --locked --target-dir build/pyo3 -- "$@"
cp "build/pyo3/release/libbench_pyo3.$ext" build/bench_pyo3.so
