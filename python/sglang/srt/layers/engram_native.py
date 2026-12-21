"""Native hash and gather of TD-private Engram rows for prefill staging.

The torch path returns to the GIL after every operator, so its workers mostly wait
for each other. Here a worker makes one GIL-free call for its whole token range.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import torch

# The hash must match EngramHasher.hash_windows, including torch's negative indices
# and floor modulo. Errors carry no token or row ids.
_SOURCE = r"""
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Ints = py::array_t<int64_t, py::array::c_style>;
using Bools = py::array_t<bool, py::array::c_style>;
using Bytes = py::array_t<uint8_t, py::array::c_style>;

class Stager {
 public:
  // multipliers [layers, n], primes [layers, n - 1, heads], offsets [layers, cols].
  Stager(Ints token_map, Ints multipliers, Ints primes, Ints offsets,
         std::vector<Bytes> tables, std::vector<int64_t> row_starts,
         int64_t col_lo, int64_t cols, int64_t pad_id, int64_t image_id,
         int64_t image_shift)
      : token_map_(token_map), multipliers_(multipliers), primes_(primes),
        offsets_(offsets), tables_(tables), row_starts_(row_starts),
        layers_(tables.size()), ngram_(multipliers.shape(1)),
        heads_(primes.shape(2)), all_cols_(offsets.shape(1)), col_lo_(col_lo),
        cols_(cols), record_(tables.at(0).shape(1)), pad_id_(pad_id),
        image_id_(image_id), image_shift_(image_shift) {
    if (multipliers.shape(0) != layers_ || primes.shape(0) != layers_ ||
        offsets.shape(0) != layers_ || int64_t(row_starts.size()) != layers_ ||
        primes.shape(1) != ngram_ - 1 || all_cols_ != (ngram_ - 1) * heads_ ||
        col_lo < 0 || cols < 1 || col_lo + cols > all_cols_)
      throw std::invalid_argument("inconsistent Engram layout");
    for (const auto& table : tables_)
      if (table.shape(1) != record_)
        throw std::invalid_argument("inconsistent Engram record size");
  }

  // Fill out[lo:hi] with the records of token windows [lo, hi).
  void stage(Ints tokens, Bools blocked, Bytes out, int64_t lo, int64_t hi) const {
    const int64_t n = tokens.shape(0);
    if (tokens.ndim() != 2 || tokens.shape(1) != ngram_ || blocked.ndim() != 2 ||
        blocked.shape(0) != n || blocked.shape(1) != ngram_ || out.ndim() != 4 ||
        out.shape(0) != n || out.shape(1) != layers_ || out.shape(2) != cols_ ||
        out.shape(3) != record_ || lo < 0 || lo > hi || hi > n)
      throw std::invalid_argument("inconsistent Engram staging shapes");
    const int64_t* token = tokens.data();
    const bool* block = blocked.data();
    uint8_t* dst = out.mutable_data();
    py::gil_scoped_release release;
    std::vector<const uint8_t*> source(kTokens * layers_ * cols_);
    for (int64_t a = lo; a < hi; a += kTokens) {
      const int64_t b = std::min(a + kTokens, hi);
      hash_rows(token + a * ngram_, block + a * ngram_, b - a, source.data());
      copy_rows(source.data(), (b - a) * layers_ * cols_,
                dst + a * layers_ * cols_ * record_);
    }
  }

 private:
  static constexpr int64_t kTokens = 64;  // Arbitrary; its row pointers fit in L1.
  static constexpr int64_t kAhead = 16;   // Arbitrary; rows prefetched per worker.

  // The source record of every (token, layer, local column), in output order.
  void hash_rows(const int64_t* token, const bool* block, int64_t count,
                 const uint8_t** source) const {
    const int64_t vocab = token_map_.shape(0);
    std::vector<int64_t> window(ngram_);
    for (int64_t t = 0; t < count; ++t, token += ngram_, block += ngram_) {
      bool image_seen = false;
      for (int64_t s = 0; s < ngram_; ++s) {
        int64_t id = token[s];
        bool pad = block[s];
        if (image_id_ >= 0) {
          if (id >= image_shift_) id = image_id_;
          pad = image_seen = image_seen || pad || id == image_id_;
        }
        if (id < 0) id += vocab;
        if (id < 0 || id >= vocab) throw std::out_of_range("Engram token id");
        window[s] = pad ? pad_id_ : token_map_.data()[id];
      }
      for (int64_t l = 0; l < layers_; ++l, source += cols_)
        hash_layer(window.data(), l, source);
    }
  }

  void hash_layer(const int64_t* window, int64_t l, const uint8_t** source) const {
    const int64_t* multipliers = multipliers_.data() + l * ngram_;
    const int64_t* primes = primes_.data() + l * all_cols_;
    const int64_t* offsets = offsets_.data() + l * all_cols_;
    const int64_t rows = tables_[l].shape(0);
    uint64_t rolling = uint64_t(window[0]) * uint64_t(multipliers[0]);
    for (int64_t s = 1; s < ngram_; ++s) {
      rolling ^= uint64_t(window[s]) * uint64_t(multipliers[s]);
      const int64_t first = std::max((s - 1) * heads_, col_lo_);
      const int64_t last = std::min(s * heads_, col_lo_ + cols_);
      for (int64_t c = first; c < last; ++c) {
        int64_t row = int64_t(rolling) % primes[c];
        if (row < 0) row += primes[c];
        row += offsets[c] - row_starts_[l];
        if (row < 0 || row >= rows) throw std::out_of_range("Engram row id");
        source[c - col_lo_] = tables_[l].data() + row * record_;
      }
    }
  }

  // Rows are random, so each is a DRAM and TLB miss unless fetched ahead.
  void copy_rows(const uint8_t* const* source, int64_t count, uint8_t* dst) const {
    for (int64_t i = 0; i < std::min(kAhead, count); ++i) prefetch(source[i]);
    for (int64_t i = 0; i < count; ++i) {
      if (i + kAhead < count) prefetch(source[i + kAhead]);
      std::memcpy(dst + i * record_, source[i], record_);
    }
  }

  void prefetch(const uint8_t* row) const {
    for (int64_t b = 0; b < record_; b += 64) __builtin_prefetch(row + b);
    __builtin_prefetch(row + record_ - 1);
  }

  const Ints token_map_, multipliers_, primes_, offsets_;
  const std::vector<Bytes> tables_;
  const std::vector<int64_t> row_starts_;
  const int64_t layers_, ngram_, heads_, all_cols_, col_lo_, cols_, record_;
  const int64_t pad_id_, image_id_, image_shift_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<Stager>(m, "Stager")
      .def(py::init<Ints, Ints, Ints, Ints, std::vector<Bytes>,
                    std::vector<int64_t>, int64_t, int64_t, int64_t, int64_t,
                    int64_t>())
      // noconvert: a converted output would be a temporary copy.
      .def("stage", &Stager::stage, py::arg("tokens").noconvert(),
           py::arg("blocked").noconvert(), py::arg("out").noconvert(),
           py::arg("lo"), py::arg("hi"));
}
"""


def load_engram_native() -> Any:
    """Build the extension, or load this container's verified copy of it."""
    from torch.utils.cpp_extension import load_inline

    from sglang.srt.mem_cache.pool_host._direct_host import _load_verified

    inputs = (_SOURCE, torch.__version__, sys.implementation.cache_tag)
    name = f"engram_native_{hashlib.sha256(repr(inputs).encode()).hexdigest()}"

    def build(directory):
        return load_inline(
            name=name,
            build_directory=directory,
            cpp_sources=_SOURCE,
            no_implicit_headers=True,
            extra_cflags=["-O3"],
            with_cuda=False,
        )

    return _load_verified(name, Path(f"/tmp/sglang-engram-{os.geteuid()}"), build)
