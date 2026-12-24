# Build the 0.2.9 binding against the vendor image's TVM FFI. Nonfatal
# diagnostics print caller-controlled text in C++ before Python sees it.
set -euo pipefail
mkdir /tmp/xgrammar
cd /tmp/xgrammar
tar -xzf /tmp/xgrammar.tar.gz --strip-components=1
grep -Fq '~LogMessage() { std::cerr' cpp/support/logging.h
sed -i '/~LogMessage() { std::cerr/c\  ~LogMessage() = default;' cpp/support/logging.h
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
cmake --build build --parallel 2 --target xgrammar_bindings
strip --strip-unneeded python/xgrammar/libxgrammar_bindings.so
