#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "common.hpp"
#include "tensor.hpp"

template <class TyElem>
Tensor<TyElem>::Tensor(std::vector<std::size_t> dims, TyElem const &val) {
  std::size_t vol = std::ranges::contains(dims, std::size_t{0}) ? 0 : 1;
  if (vol != 0) {
    for (std::size_t dim : dims) {
      vol *= dim;
    }
  }

  tensor_data_ = std::make_shared<TensorData<TyElem>>();
  tensor_data_->data.resize(vol, val);

  offset_ = 0;

  for (std::int64_t idx = static_cast<std::int64_t>(dims.size()) - 1; idx >= 0;
       --idx) {
    std::size_t dim_idx = static_cast<std::size_t>(idx);
    if (dim_idx + 1 == dims.size()) {
      stride_.push_back(1);
    } else {
      std::size_t s = stride_.back() * dims[dim_idx + 1];
      stride_.push_back(s);
    }
  }
  std::ranges::reverse(stride_);

  shape_ = std::move(dims);
}

template <class TyElem> Tensor<TyElem>::Tensor(Tensor const &other) {
  offset_ = 0;

  shape_ = other.shape_;

  for (std::int64_t idx = static_cast<std::int64_t>(shape_.size()) - 1;
       idx >= 0; --idx) {
    std::size_t dim_idx = static_cast<std::size_t>(idx);
    if (dim_idx + 1 == shape_.size()) {
      stride_.push_back(1);
    } else {
      std::size_t s = stride_.back() * shape_[dim_idx + 1];
      stride_.push_back(s);
    }
  }
  std::ranges::reverse(stride_);

  std::size_t vol = std::ranges::contains(shape_, std::size_t{0}) ? 0 : 1;
  if (vol != 0) {
    for (std::size_t dim : shape_) {
      vol *= dim;
    }
  }

  tensor_data_ = std::make_shared<TensorData<TyElem>>();
  tensor_data_->data.resize(vol);

  for (size_t i = 0; i < vol; ++i) {
    auto idx_cur = linear_to_offset(i);
    auto idx_other = other.linear_to_offset(i);
    tensor_data_->data[idx_cur] = other.tensor_data_->data[idx_other];
  }
}

template <class TyElem>
Tensor<TyElem> &Tensor<TyElem>::operator=(Tensor const &other) {
  *this = Tensor(other);
  return *this;
}

template <class TyElem>
Tensor<TyElem>::Tensor(std::shared_ptr<TensorData<TyElem>> tensor_data,
                       std::size_t offset, std::vector<std::size_t> stride,
                       std::vector<std::size_t> shape)
    : tensor_data_(std::move(tensor_data)), offset_(offset),
      stride_(std::move(stride)), shape_(std::move(shape)) {}

template <class TyElem>
TyElem &Tensor<TyElem>::index(std::span<const std::size_t> idx) {
  return tensor_data_->data[indexed_to_offset(idx)];
}

template <class TyElem>
TyElem const &Tensor<TyElem>::index(std::span<const std::size_t> idx) const {
  return tensor_data_->data[indexed_to_offset(idx)];
}

template <class TyElem> TyElem &Tensor<TyElem>::index_linear(std::size_t idx) {
  return tensor_data_->data[linear_to_offset(idx)];
}

template <class TyElem>
TyElem const &Tensor<TyElem>::index_linear(std::size_t idx) const {
  return tensor_data_->data[linear_to_offset(idx)];
}

template <class TyElem> std::size_t Tensor<TyElem>::volume_logical() const {
  std::size_t vol = 1;
  for (std::size_t dim : shape_) {
    vol *= dim;
  }
  return vol;
}

template <class TyElem> std::size_t Tensor<TyElem>::volume_physical() const {
  std::size_t vol = 1;
  for (std::int64_t i = static_cast<std::int64_t>(stride_.size()) - 1; i >= 0;
       --i) {
    std::size_t dim_idx = static_cast<std::size_t>(i);
    if (shape_[dim_idx] == 0) {
      return 0;
    }
    // stride of 0 means broadcast is in effect
    // which means indexing on this dimension does not advance
    // the actual backing index
    vol = vol * (stride_[dim_idx] == 0 ? 1 : shape_[dim_idx]);
  }
  return vol;
}

// take a view of the current tensor
// using the open half interval, [start, end), and step
template <class TyElem>
Tensor<TyElem> Tensor<TyElem>::view(
    std::vector<std::tuple<Start, End, Step>> const &view_range) const {
  ViewLayout layout = compute_view_layout(offset_, stride_, shape_, view_range);
  return Tensor<TyElem>(tensor_data_, layout.offset, std::move(layout.stride),
                        std::move(layout.shape));
}

// take a view of the current tensor
// using the open half interval, [start, end), and step
template <class TyElem> Tensor<TyElem> Tensor<TyElem>::view() const {
  return Tensor<TyElem>(tensor_data_, offset_, stride_, shape_);
}

template <class TyElem>
std::vector<std::size_t>
Tensor<TyElem>::linear_to_indexed(std::vector<std::size_t> const &shape,
                                  std::size_t idx) {
  std::vector<std::size_t> ret(shape.size());
  for (std::int64_t i = static_cast<std::int64_t>(shape.size()) - 1; i >= 0;
       --i) {
    std::size_t dim_idx = static_cast<std::size_t>(i);
    assert(shape[dim_idx] > 0);
    ret[dim_idx] = idx % shape[dim_idx];
    idx /= shape[dim_idx];
  }
  assert(idx == 0); // idx must be < volume_logical()
  return ret;
}

template <class TyElem>
std::size_t Tensor<TyElem>::linear_to_offset(std::size_t idx) const {

  // algo:
  // - convert relative linear index to coordinate indices
  // - compute inner product of strides and coordinates
  // - add existing linear offset to result

  assert(idx < volume_logical());

  std::size_t off_cur = offset_;
  for (std::int64_t i = static_cast<std::int64_t>(shape_.size()) - 1; i >= 0;
       --i) {
    std::size_t dim_idx = static_cast<std::size_t>(i);
    std::size_t coord = idx % shape_[dim_idx];
    idx /= shape_[dim_idx];
    off_cur += stride_[dim_idx] * coord;
  }
  return off_cur;
}

template <class TyElem>
std::size_t
Tensor<TyElem>::indexed_to_offset(std::span<const std::size_t> idx) const {
  // algo:
  // - inner product of strides and indices
  // - add existing offset
  assert(idx.size() == stride_.size());
  std::size_t offset_relative = offset_;
  for (std::size_t i = 0; i < idx.size(); ++i) {
    assert(idx[i] < shape_[i]);
    offset_relative += stride_[i] * idx[i];
  }
  return offset_relative;
}
