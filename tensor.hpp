//! tensor and indexing capability
//! todo: Copy-on-Write support
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <tuple>
#include <vector>

#include "common.hpp"

template <class TyElem> struct TensorData {
  std::vector<TyElem> data;
};

template <class TyElem> class Tensor {
public:
  Tensor(std::vector<std::size_t> dims, TyElem const &val);

  // deep copy on relevant data from original backing data
  Tensor(Tensor const &other);
  Tensor &operator=(Tensor const &other);

  Tensor(Tensor &&other) = default;
  Tensor &operator=(Tensor &&other) = default;

  // todo: deep-copy if shared, otherwise shallow
  // Tensor &operator=(TyElem const &val){}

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
  Tensor
  view(std::vector<std::tuple<Start, End, Step>> const &view_range) const;

  // shallow copy
  Tensor view() const;

  // convert relative linear logical index to linear offset of backing data
  static std::vector<std::size_t>
  linear_to_indexed(std::vector<std::size_t> const &shape, std::size_t idx);

  // compute linear offset of the backing data from relative logical linear
  // index
  std::size_t linear_to_offset(std::size_t idx) const;

  // convert relative logical linear index to linear offset of backing data
  std::size_t indexed_to_offset(std::span<const std::size_t> idx) const;

  // physical linear offset of the backing data
  std::size_t offset() const { return offset_; }

  std::vector<std::size_t> const &stride() const { return stride_; }
  std::vector<std::size_t> const &shape() const { return shape_; }

  // todo: remove this
  std::uint64_t use_count() const {
    return static_cast<std::uint64_t>(tensor_data_.use_count());
  }

private:
  Tensor(std::shared_ptr<TensorData<TyElem>> tensor_data, std::size_t offset,
         std::vector<std::size_t> stride, std::vector<std::size_t> shape);

  std::shared_ptr<TensorData<TyElem>> tensor_data_;
  std::size_t offset_ = 0;
  std::vector<std::size_t> stride_;
  std::vector<std::size_t> shape_;
};

#include "tensor.tpp"
