#pragma once

#include <cassert>
#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

struct Start {
  std::size_t val;
};

struct End {
  std::size_t val;
};

struct Step {
  std::size_t val;
};

// convenience helper struct
struct ViewLayout {
  std::size_t offset;
  std::vector<std::size_t> stride;
  std::vector<std::size_t> shape;
};

// offset = offset_orig + inner_product(stride, view_range.start)
// num_elem = range / stride + (range % stride == 0) ? 0 : 1
// stride_new = inner_product(stride, step)
ViewLayout compute_view_layout(
    size_t src_offset, std::vector<size_t> const &src_stride,
    std::vector<size_t> const &src_shape,
    std::vector<std::tuple<Start, End, Step>> const &view_range) {
  assert(src_stride.size() == src_shape.size());
  assert(view_range.size() == src_shape.size());

  size_t n = view_range.size();
  size_t view_offset = src_offset;
  std::vector<size_t> view_stride(n);
  std::vector<size_t> view_shape(n);
  bool is_empty = false;

  for (size_t i = 0; i < n; ++i) {
    auto [start, end, step] = view_range[i];

    assert(start.val <= end.val);
    assert(end.val <= src_shape[i]);
    // todo: support negative step
    assert(step.val > 0);

    size_t d = end.val - start.val;
    size_t s = step.val;
    size_t num_elem = d / s + ((d % s == 0) ? 0 : 1);

    if (num_elem == 0) {
      is_empty = true;
    } else {
      view_offset += src_stride[i] * start.val;
    }

    view_shape[i] = num_elem;
    view_stride[i] = src_stride[i] * s;
  }

  if (is_empty) {
    view_offset = 0;
  }

  return ViewLayout{
      .offset = view_offset,
      .stride = std::move(view_stride),
      .shape = std::move(view_shape),
  };
}
