"""Stream-ordered host work for fragmented layer-first CUDA transfers."""

import logging
from functools import cache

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


@cache
def host_copy():
    try:
        return _compile()
    except (ImportError, OSError, RuntimeError) as exc:
        logging.getLogger(__name__).warning(
            "HiCache host helper unavailable, using per-run direct copies: %s", exc
        )
        return None


def _compile():
    from torch.utils.cpp_extension import CUDA_HOME, load_inline

    cuda = CUDA_HOME is not None and torch.version.cuda is not None
    if torch.cuda.is_available() and not cuda:
        raise RuntimeError("CUDA runtime headers are required for staged copies")
    return load_inline(
        name="hicache_direct_host_copy",
        cpp_sources=_HOST_COPY,
        no_implicit_headers=True,
        extra_cflags=["-DUSE_CUDA_RUNTIME"] if cuda else [],
        extra_include_paths=[f"{CUDA_HOME}/include"] if cuda else [],
        extra_ldflags=[f"-L{CUDA_HOME}/lib64", "-lcudart"] if cuda else [],
        with_cuda=False,
    )
