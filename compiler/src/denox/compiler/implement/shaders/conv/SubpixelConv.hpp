#pragma once

#include "denox/memory/container/uvec2.hpp"
#include "denox/memory/tensor/FilterTensor.hpp"
#include "denox/memory/tensor/FitlerDescriptor.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// A nearest 2x upsample followed by a stride 1 conv is, for each of the four
// output phases, a conv on the low-res input whose taps are sums of the
// original taps.
namespace denox::compiler::shaders::subpixel {

// low-res offset of tap t for output phase p, relative to the output pixel / 2
inline int offset(uint32_t phase, uint32_t tap, uint32_t padding) {
  const int v = static_cast<int>(phase + tap) - static_cast<int>(padding);
  return v >= 0 ? v / 2 : -((1 - v) / 2);
}

inline uint32_t tap_index(uint32_t phase, uint32_t tap, uint32_t padding) {
  return static_cast<uint32_t>(offset(phase, tap, padding) -
                               offset(phase, 0, padding));
}

// low-res taps along one axis, the most of both phases
inline uint32_t taps(uint32_t kernel, uint32_t padding) {
  return std::max(tap_index(0, kernel - 1, padding),
                  tap_index(1, kernel - 1, padding)) +
         1;
}

inline memory::FilterShape phase_shape(const memory::FilterShape &shape,
                                       memory::uvec2 padding) {
  return {taps(shape.s, padding.x), taps(shape.r, padding.y), shape.c, shape.k};
}

// The four phase filters of input channels [c0, c0 + desc.shape.c), phase
// (px, py) at index py * 2 + px, each laid out as desc.
inline std::vector<std::byte> pack(const memory::FilterTensor &W,
                                   memory::uvec2 padding,
                                   const memory::FilterDescriptor &desc,
                                   uint32_t c0) {
  const memory::FilterShape &shape = desc.shape;
  std::vector<std::byte> raw;
  raw.reserve(4 * desc.byteSize());
  std::vector<float> sums(static_cast<std::size_t>(shape.r) * shape.s *
                          shape.c * shape.k);
  const auto sum = [&](uint32_t s, uint32_t r, uint32_t c,
                       uint32_t k) -> float & {
    return sums[((static_cast<std::size_t>(r) * shape.s + s) * shape.c + c) *
                    shape.k +
                k];
  };
  for (uint32_t py = 0; py < 2; ++py) {
    for (uint32_t px = 0; px < 2; ++px) {
      std::ranges::fill(sums, 0.0f);
      for (uint32_t r = 0; r < W.shape().r; ++r) {
        const uint32_t tr = tap_index(py, r, padding.y);
        for (uint32_t s = 0; s < W.shape().s; ++s) {
          const uint32_t ts = tap_index(px, s, padding.x);
          for (uint32_t c = 0; c < shape.c; ++c) {
            for (uint32_t k = 0; k < shape.k; ++k) {
              sum(ts, tr, c, k) += static_cast<float>(W.at(s, r, c0 + c, k));
            }
          }
        }
      }
      memory::FilterTensor filter{desc};
      for (uint32_t r = 0; r < shape.r; ++r) {
        for (uint32_t s = 0; s < shape.s; ++s) {
          for (uint32_t c = 0; c < shape.c; ++c) {
            for (uint32_t k = 0; k < shape.k; ++k) {
              filter.at(s, r, c, k) = sum(s, r, c, k);
            }
          }
        }
      }
      raw.insert(raw.end(), filter.span().begin(), filter.span().end());
    }
  }
  return raw;
}

} // namespace denox::compiler::shaders::subpixel
