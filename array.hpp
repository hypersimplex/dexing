//! array with indexing capability
//! todo: Copy-on-Write support
#pragma once

#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <tuple>
#include <vector>

namespace dexing {

inline std::size_t checked_mul(std::size_t a, std::size_t b) {
  if (b != 0) {
    assert(a <= std::numeric_limits<std::size_t>::max() / b);
  }
  return a * b;
}

inline std::size_t checked_add(std::size_t a, std::size_t b) {
  assert(a <= std::numeric_limits<std::size_t>::max() - b);
  return a + b;
}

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
// num_elem = ceil(range / stride)
// stride_new = inner_product(stride, step)
inline ViewLayout compute_view_layout(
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
      view_offset =
          checked_add(view_offset, checked_mul(src_stride[i], start.val));
    }

    view_shape[i] = num_elem;
    view_stride[i] = checked_mul(src_stride[i], s);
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

template <class TyElem>
  requires std::default_initializable<TyElem>
struct ArrayData {
  std::vector<TyElem> data;
};

template <class TyElem>
  requires std::default_initializable<TyElem>
class Array {
public:
  Array(std::vector<std::size_t> dims, TyElem const &val);

  // deep copy on relevant data from original backing data
  Array(Array const &other);
  Array &operator=(Array const &other);

  Array(Array &&other) = default;
  Array &operator=(Array &&other) = default;

  // todo: deep-copy if shared, otherwise shallow
  // Array &operator=(TyElem const &val){}

  TyElem &index(std::span<const std::size_t> idx);
  TyElem const &index(std::span<const std::size_t> idx) const;

  TyElem &index_linear(std::size_t idx);
  TyElem const &index_linear(std::size_t idx) const;

  std::size_t volume_logical() const;
  std::size_t volume_physical() const;

  // shallow copy
  //
  // take a possibly subview with:
  // (start, end, step)
  // where the interval is half open interval `[start, end)`
  //
  // currently supports step > 0
  Array view(std::vector<std::tuple<Start, End, Step>> const &view_range) const;

  // shallow copy
  Array view() const;

  // convert relative linear logical index to linear offset of backing data
  static std::vector<std::size_t>
  linear_to_indexed(std::vector<std::size_t> const &dims, std::size_t idx);

  // compute linear offset of the backing data from relative logical linear
  // index
  std::size_t linear_to_offset(std::size_t idx) const;

  // convert relative logical linear index to linear offset of backing data
  std::size_t indexed_to_offset(std::span<const std::size_t> idx) const;

  // physical linear offset of the backing data
  std::size_t get_offset() const {
    assert(array_data != nullptr);
    return offset;
  }

  std::vector<std::size_t> const &get_stride() const {
    assert(array_data != nullptr);
    return stride;
  }
  std::vector<std::size_t> const &get_shape() const {
    assert(array_data != nullptr);
    return shape;
  }

  // todo: remove this
  std::uint64_t use_count() const {
    return static_cast<std::uint64_t>(array_data.use_count());
  }

private:
  Array(std::shared_ptr<ArrayData<TyElem>> data, std::size_t off,
        std::vector<std::size_t> strides, std::vector<std::size_t> dims);

  std::shared_ptr<ArrayData<TyElem>> array_data;
  std::size_t offset = 0;
  std::vector<std::size_t> stride;
  std::vector<std::size_t> shape;
};

} // namespace dexing

#include "array.tpp"
