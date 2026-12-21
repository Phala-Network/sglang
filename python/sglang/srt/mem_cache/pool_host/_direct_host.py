"""Stream-ordered host work for fragmented layer-first CUDA transfers."""

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

# A Python CUDA callback can deadlock on the GIL while the submitting thread
# waits for the stream. The callback owns its row map and only runs memcpy.
# Pool storage is leased through the L2 finish event. Scratch lives for the
# process lifetime. No CUDA calls (including tensor destructors) in callbacks.
_HOST_COPY = r"""
#include <pybind11/numpy.h>
#include <cstring>
#include <memory>
#include <vector>
#ifdef USE_CUDA_RUNTIME
#include <cuda_runtime_api.h>
#endif

namespace py = pybind11;
using Ids = py::array_t<int64_t, py::array::c_style>;

struct Rows {
  std::vector<int64_t> host, device;
  Rows(Ids h, Ids d) : host(h.data(), h.data() + h.size()),
                       device(d.data(), d.data() + d.size()) {}
};

struct Copy {
  std::shared_ptr<Rows> rows;
  char *pool, *stage;
  size_t start, count, width;
  bool load;

  void run() const {
    if (!pool || load) {
      std::memcpy(stage, rows->device.data() + start, count * sizeof(int64_t));
    }
    if (!pool) return;  // Backup needs the device ids before the GPU gather.
    char* packed = stage + count * sizeof(int64_t);
    for (size_t i = 0; i < count; ++i) {
      char* row = pool + rows->host[start + i] * width;
      if (load) std::memcpy(packed, row, width);
      else std::memcpy(row, packed, width);
      packed += width;
    }
  }
};

void enqueue(std::shared_ptr<Rows> rows, uintptr_t pool, uintptr_t stage,
             size_t start, size_t count, size_t width, bool load, int64_t stream) {
  Copy copy{rows, reinterpret_cast<char*>(pool), reinterpret_cast<char*>(stage),
            start, count, width, load};
  if (stream == -1) return copy.run();  // synchronous CPU execution
#ifdef USE_CUDA_RUNTIME
  auto work = new Copy(std::move(copy));
  auto status = cudaLaunchHostFunc(reinterpret_cast<cudaStream_t>(stream),
      [](void* data) {
        std::unique_ptr<Copy> op(static_cast<Copy*>(data));
        op->run();
      }, work);
  if (status != cudaSuccess) {
    delete work;
    throw std::runtime_error(cudaGetErrorString(status));
  }
#else
  throw std::runtime_error("CUDA runtime unavailable");
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<Rows, std::shared_ptr<Rows>>(m, "Rows")
      .def(py::init<Ids, Ids>())
      .def("enqueue", &enqueue);
}
"""


def _build_name(source, torch_version, cuda_version):
    inputs = (source, torch_version, cuda_version, sys.implementation.cache_tag)
    digest = hashlib.sha256(repr(inputs).encode()).hexdigest()
    return f"hicache_direct_{digest}"


def _receipt(name, data):
    return hashlib.sha256(name.encode() + data).digest()


def _load_verified(name, cache, build):
    from sglang.srt.utils.cpp_extension_loader import _extension_build_lock

    # The persistent JIT volume cannot authenticate its own digest. Keep this
    # small extension and its receipt in private container-local storage. TP
    # workers share a build, but never load a file directly from the cache.
    cache.mkdir(mode=0o700, exist_ok=True)
    info = cache.lstat()
    if cache.is_symlink() or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise PermissionError(f"Unsafe HiCache build directory: {cache}")
    with _extension_build_lock(cache / name), TemporaryDirectory(dir=cache) as tmp:
        binary = cache / f"{name}.so"
        receipt = cache / f"{name}.sha256"
        if binary.is_file() and receipt.is_file():
            data = binary.read_bytes()
            if _receipt(name, data) == receipt.read_bytes():
                snapshot = Path(tmp) / binary.name
                snapshot.write_bytes(data)
                spec = importlib.util.spec_from_file_location(name, snapshot)
                if spec is None or spec.loader is None:
                    raise ImportError(f"No extension loader for {name}")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module
        # Fresh directory also excludes stale ninja inputs and object files.
        module = build(tmp)
        artifact = Path(module.__file__)
        digest = _receipt(name, artifact.read_bytes())
        artifact.replace(binary)
        stamp = Path(tmp) / receipt.name
        stamp.write_bytes(digest)
        stamp.replace(receipt)
        return module


def host_copy():
    from torch.utils.cpp_extension import CUDA_HOME, load_inline

    cuda = CUDA_HOME is not None and torch.version.cuda is not None
    if torch.cuda.is_available() and not cuda:
        raise RuntimeError("CUDA runtime headers are required for staged copies")
    name = _build_name(
        _HOST_COPY, torch.__version__, torch.version.cuda if cuda else None
    )

    def build(directory):
        return load_inline(
            name=name,
            build_directory=directory,
            cpp_sources=_HOST_COPY,
            no_implicit_headers=True,
            extra_cflags=["-DUSE_CUDA_RUNTIME"] if cuda else [],
            extra_include_paths=[f"{CUDA_HOME}/include"] if cuda else [],
            extra_ldflags=[f"-L{CUDA_HOME}/lib64", "-lcudart"] if cuda else [],
            with_cuda=False,
        )

    return _load_verified(name, Path(f"/tmp/sglang-hicache-{os.geteuid()}"), build)
