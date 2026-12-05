#pragma once

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "array.hpp"

namespace dexing {

template <class TyElem>
  requires std::default_initializable<TyElem>
Array<TyElem>::Array(std::vector<std::size_t> dims, TyElem const &val) {
  std::size_t vol = std::ranges::contains(dims, std::size_t{0}) ? 0 : 1;
  if (vol != 0) {
    for (std::size_t dim : dims) {
      vol = checked_mul(vol, dim);
    }
  }

  array_data = std::make_shared<ArrayData<TyElem>>();
  array_data->data.resize(vol, val);

  offset = 0;

  for (std::int64_t idx = static_cast<std::int64_t>(dims.size()) - 1; idx >= 0;
       --idx) {
    std::size_t dim_idx = static_cast<std::size_t>(idx);
    if (dim_idx + 1 == dims.size()) {
      stride.push_back(1);
    } else {
      std::size_t s = checked_mul(stride.back(), dims[dim_idx + 1]);
      stride.push_back(s);
    }
  }
  std::ranges::reverse(stride);

  shape = std::move(dims);
}

template <class TyElem>
  requires std::default_initializable<TyElem>
Array<TyElem>::Array(Array const &other) {
  assert(other.array_data != nullptr);
  offset = 0;

  shape = other.shape;

  for (std::int64_t idx = static_cast<std::int64_t>(shape.size()) - 1; idx >= 0;
       --idx) {
    std::size_t dim_idx = static_cast<std::size_t>(idx);
    if (dim_idx + 1 == shape.size()) {
      stride.push_back(1);
    } else {
      std::size_t s = checked_mul(stride.back(), shape[dim_idx + 1]);
      stride.push_back(s);
    }
  }
  std::ranges::reverse(stride);

  std::size_t vol = std::ranges::contains(shape, std::size_t{0}) ? 0 : 1;
  if (vol != 0) {
    for (std::size_t dim : shape) {
      vol = checked_mul(vol, dim);
    }
  }

  array_data = std::make_shared<ArrayData<TyElem>>();
  array_data->data.resize(vol);

  for (size_t i = 0; i < vol; ++i) {
    auto idx_cur = linear_to_offset(i);
    auto idx_other = other.linear_to_offset(i);
    array_data->data[idx_cur] = other.array_data->data[idx_other];
  }
}

template <class TyElem>
  requires std::default_initializable<TyElem>
Array<TyElem> &Array<TyElem>::operator=(Array const &other) {
  assert(other.array_data != nullptr);
  *this = Array(other);
  return *this;
}

template <class TyElem>
  requires std::default_initializable<TyElem>
Array<TyElem>::Array(std::shared_ptr<ArrayData<TyElem>> data, std::size_t off,
                     std::vector<std::size_t> strides,
                     std::vector<std::size_t> dims)
    : array_data(std::move(data)), offset(off), stride(std::move(strides)),
      shape(std::move(dims)) {}

template <class TyElem>
  requires std::default_initializable<TyElem>
TyElem &Array<TyElem>::index(std::span<const std::size_t> idx) {
  assert(array_data != nullptr);
  return array_data->data[indexed_to_offset(idx)];
}

template <class TyElem>
  requires std::default_initializable<TyElem>
TyElem const &Array<TyElem>::index(std::span<const std::size_t> idx) const {
  assert(array_data != nullptr);
  return array_data->data[indexed_to_offset(idx)];
}

template <class TyElem>
  requires std::default_initializable<TyElem>
TyElem &Array<TyElem>::index_linear(std::size_t idx) {
  assert(array_data != nullptr);
  return array_data->data[linear_to_offset(idx)];
}

template <class TyElem>
  requires std::default_initializable<TyElem>
TyElem const &Array<TyElem>::index_linear(std::size_t idx) const {
  assert(array_data != nullptr);
  return array_data->data[linear_to_offset(idx)];
}

template <class TyElem>
  requires std::default_initializable<TyElem>
std::size_t Array<TyElem>::volume_logical() const {
  assert(array_data != nullptr);
  std::size_t vol = 1;
  for (std::size_t dim : shape) {
    vol = checked_mul(vol, dim);
  }
  return vol;
}

template <class TyElem>
  requires std::default_initializable<TyElem>
std::size_t Array<TyElem>::volume_physical() const {
  assert(array_data != nullptr);
  std::size_t vol = 1;
  for (std::int64_t i = static_cast<std::int64_t>(stride.size()) - 1; i >= 0;
       --i) {
    std::size_t dim_idx = static_cast<std::size_t>(i);
    if (shape[dim_idx] == 0) {
      return 0;
    }
    // stride of 0 means broadcast is in effect
    // which means indexing on this dimension does not advance
    // the actual backing index
    vol = checked_mul(vol, stride[dim_idx] == 0 ? 1 : shape[dim_idx]);
  }
  return vol;
}

// take a view of the current array
// using the open half interval, [start, end), and step
template <class TyElem>
  requires std::default_initializable<TyElem>
Array<TyElem> Array<TyElem>::view(
    std::vector<std::tuple<Start, End, Step>> const &view_range) const {
  assert(array_data != nullptr);
  ViewLayout layout = compute_view_layout(offset, stride, shape, view_range);
  return Array<TyElem>(array_data, layout.offset, std::move(layout.stride),
                       std::move(layout.shape));
}

// take a view of the current array
// using the open half interval, [start, end), and step
template <class TyElem>
  requires std::default_initializable<TyElem>
Array<TyElem> Array<TyElem>::view() const {
  assert(array_data != nullptr);
  return Array<TyElem>(array_data, offset, stride, shape);
}

template <class TyElem>
  requires std::default_initializable<TyElem>
std::vector<std::size_t>
Array<TyElem>::linear_to_indexed(std::vector<std::size_t> const &dims,
                                 std::size_t idx) {
  std::vector<std::size_t> ret(dims.size());
  for (std::int64_t i = static_cast<std::int64_t>(dims.size()) - 1; i >= 0;
       --i) {
    std::size_t dim_idx = static_cast<std::size_t>(i);
    assert(dims[dim_idx] > 0);
    ret[dim_idx] = idx % dims[dim_idx];
    idx /= dims[dim_idx];
  }
  assert(idx == 0); // idx must be < volume_logical()
  return ret;
}

template <class TyElem>
  requires std::default_initializable<TyElem>
std::size_t Array<TyElem>::linear_to_offset(std::size_t idx) const {
  assert(array_data != nullptr);

  // algo:
  // - convert relative linear index to coordinate indices
  // - compute inner product of strides and coordinates
  // - add existing linear offset to result

  assert(idx < volume_logical());

  std::size_t off_cur = offset;
  for (std::int64_t i = static_cast<std::int64_t>(shape.size()) - 1; i >= 0;
       --i) {
    std::size_t dim_idx = static_cast<std::size_t>(i);
    std::size_t coord = idx % shape[dim_idx];
    idx /= shape[dim_idx];
    off_cur += stride[dim_idx] * coord;
  }
  return off_cur;
}

template <class TyElem>
  requires std::default_initializable<TyElem>
std::size_t
Array<TyElem>::indexed_to_offset(std::span<const std::size_t> idx) const {
  assert(array_data != nullptr);
  // algo:
  // - inner product of strides and indices
  // - add existing offset
  assert(idx.size() == stride.size());
  std::size_t offset_relative = offset;
  for (std::size_t i = 0; i < idx.size(); ++i) {
    assert(idx[i] < shape[i]);
    offset_relative += stride[i] * idx[i];
  }
  return offset_relative;
}

} // namespace dexing
