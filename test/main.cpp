#include <cassert>
#include <cstdint>
#include <print>
#include <string>
#include <utility>
#include <vector>

#include "tensor.hpp"

using namespace std;

using Idx = vector<size_t>;

template <class T>
Tensor<T> make_tensor(vector<size_t> shape, vector<T> const &vals) {
  Tensor<T> t(std::move(shape), vals[0]);
  assert(t.volume_logical() == vals.size());
  for (size_t i = 0; i < vals.size(); ++i) {
    t.index_linear(i) = vals[i];
  }
  return t;
}

template <class T>
void expect_tensor(Tensor<T> const &t, vector<size_t> const &expected_shape,
                   vector<T> const &expected_vals) {
  assert(t.get_shape() == expected_shape);
  assert(t.volume_logical() == expected_vals.size());
  for (size_t i = 0; i < expected_vals.size(); ++i) {
    assert(t.index_linear(i) == expected_vals[i]);
  }
}

void test_indexing() {
  Tensor<int64_t> t({2, 3}, 7);
  t.index(Idx{0, 2}) = 30;
  t.index_linear(4) = 50;

  Tensor<int64_t> const &ct = t;
  expect_tensor<int64_t>(ct, {2, 3}, {7, 7, 30, 7, 50, 7});
  assert(ct.index(Idx{1, 1}) == 50);
}

void test_views() {
  // 3x4 grid: [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
  Tensor<int64_t> base =
      make_tensor<int64_t>({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});

  // Rows {0, 2}, Cols {1, 3} -> [[2, 4], [10, 12]]
  Tensor<int64_t> const v1 =
      base.view({{Start{0}, End{3}, Step{2}}, {Start{1}, End{4}, Step{2}}});
  expect_tensor<int64_t>(v1, {2, 2}, {2, 4, 10, 12});

  // Second row of v1 -> [[10, 12]]
  Tensor<int64_t> v2 =
      v1.view({{Start{1}, End{2}, Step{1}}, {Start{0}, End{2}, Step{1}}});
  expect_tensor<int64_t>(v2, {1, 2}, {10, 12});
}

void test_shared_storage() {
  Tensor<int64_t> base = make_tensor<int64_t>({2, 3}, {1, 2, 3, 4, 5, 6});
  // deep copy
  Tensor<int64_t> copy = base;
  // shallow view
  Tensor<int64_t> sub =
      base.view({{Start{0}, End{2}, Step{1}}, {Start{1}, End{3}, Step{1}}});
  assert(base.use_count() == 2);

  sub.index(Idx{1, 0}) = 50;
  copy.index(Idx{0, 2}) = 30;

  expect_tensor<int64_t>(base, {2, 3}, {1, 2, 3, 4, 50, 6});
  expect_tensor<int64_t>(copy, {2, 3}, {1, 2, 30, 4, 5, 6});
  expect_tensor<int64_t>(sub, {2, 2}, {2, 3, 50, 6});
}

template <class T>
concept CanInstantiateTensor = requires { typename Tensor<T>; };

template <class T>
concept CanInstantiateTensorData = requires { typename TensorData<T>; };

struct NonDefaultConstructible {
  int val;
  explicit NonDefaultConstructible(int v) : val(v) {}
  NonDefaultConstructible() = delete;
};

static_assert(CanInstantiateTensor<int64_t>);
static_assert(CanInstantiateTensor<string>);
static_assert(!CanInstantiateTensor<NonDefaultConstructible>);
static_assert(!CanInstantiateTensorData<NonDefaultConstructible>);

void test_types_and_edge_shapes() {
  Tensor<string> ts({2, 2}, "a");
  Tensor<string> col =
      ts.view({{Start{0}, End{2}, Step{1}}, {Start{1}, End{2}, Step{1}}});
  col.index(Idx{1, 0}) = "b";
  expect_tensor<string>(ts, {2, 2}, {"a", "a", "a", "b"});

  Tensor<int64_t> scalar({}, 12);
  Tensor<int64_t> scalar_view = scalar.view({});
  scalar_view.index({}) = 99;
  expect_tensor<int64_t>(scalar, {}, {99});

  Tensor<int64_t> non_empty({3, 4}, 1);
  Tensor<int64_t> empty = non_empty.view(
      {{Start{3}, End{3}, Step{1}}, {Start{1}, End{4}, Step{1}}});
  expect_tensor<int64_t>(empty, {0, 3}, {});
}

int main() {
  test_indexing();
  test_views();
  test_shared_storage();
  test_types_and_edge_shapes();
  println("All tests passed.");
  return 0;
}
