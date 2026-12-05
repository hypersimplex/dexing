#include <cassert>
#include <cstdint>
#include <print>
#include <string>
#include <utility>
#include <vector>

#include "array.hpp"

using namespace std;
using namespace dexing;

using Idx = vector<size_t>;

template <class T>
Array<T> make_array(vector<size_t> shape, vector<T> const &vals) {
  Array<T> t(std::move(shape), vals[0]);
  assert(t.volume_logical() == vals.size());
  for (size_t i = 0; i < vals.size(); ++i) {
    t.index_linear(i) = vals[i];
  }
  return t;
}

template <class T>
void expect_array(Array<T> const &t, vector<size_t> const &expected_shape,
                  vector<T> const &expected_vals) {
  assert(t.get_shape() == expected_shape);
  assert(t.volume_logical() == expected_vals.size());
  for (size_t i = 0; i < expected_vals.size(); ++i) {
    assert(t.index_linear(i) == expected_vals[i]);
  }
}

void test_indexing() {
  Array<int64_t> t({2, 3}, 7);
  t.index(Idx{0, 2}) = 30;
  t.index_linear(4) = 50;

  Array<int64_t> const &ct = t;
  expect_array<int64_t>(ct, {2, 3}, {7, 7, 30, 7, 50, 7});
  assert(ct.index(Idx{1, 1}) == 50);
}

void test_views() {
  // 3x4 grid: [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
  Array<int64_t> base =
      make_array<int64_t>({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});

  // Rows {0, 2}, Cols {1, 3} -> [[2, 4], [10, 12]]
  Array<int64_t> const v1 =
      base.view({{Start{0}, End{3}, Step{2}}, {Start{1}, End{4}, Step{2}}});
  expect_array<int64_t>(v1, {2, 2}, {2, 4, 10, 12});

  // Second row of v1 -> [[10, 12]]
  Array<int64_t> v2 =
      v1.view({{Start{1}, End{2}, Step{1}}, {Start{0}, End{2}, Step{1}}});
  expect_array<int64_t>(v2, {1, 2}, {10, 12});
}

void test_shared_storage() {
  Array<int64_t> base = make_array<int64_t>({2, 3}, {1, 2, 3, 4, 5, 6});
  // deep copy
  Array<int64_t> copy = base;
  // shallow view
  Array<int64_t> sub =
      base.view({{Start{0}, End{2}, Step{1}}, {Start{1}, End{3}, Step{1}}});
  assert(base.use_count() == 2);

  sub.index(Idx{1, 0}) = 50;
  copy.index(Idx{0, 2}) = 30;

  expect_array<int64_t>(base, {2, 3}, {1, 2, 3, 4, 50, 6});
  expect_array<int64_t>(copy, {2, 3}, {1, 2, 30, 4, 5, 6});
  expect_array<int64_t>(sub, {2, 2}, {2, 3, 50, 6});
}

template <class T>
concept CanInstantiateArray = requires { typename Array<T>; };

template <class T>
concept CanInstantiateArrayData = requires { typename ArrayData<T>; };

struct NonDefaultConstructible {
  int val;
  explicit NonDefaultConstructible(int v) : val(v) {}
  NonDefaultConstructible() = delete;
};

static_assert(CanInstantiateArray<int64_t>);
static_assert(CanInstantiateArray<string>);
static_assert(!CanInstantiateArray<NonDefaultConstructible>);
static_assert(!CanInstantiateArrayData<NonDefaultConstructible>);

void test_types_and_edge_shapes() {
  Array<string> ts({2, 2}, "a");
  Array<string> col =
      ts.view({{Start{0}, End{2}, Step{1}}, {Start{1}, End{2}, Step{1}}});
  col.index(Idx{1, 0}) = "b";
  expect_array<string>(ts, {2, 2}, {"a", "a", "a", "b"});

  Array<int64_t> scalar({}, 12);
  Array<int64_t> scalar_view = scalar.view({});
  scalar_view.index({}) = 99;
  expect_array<int64_t>(scalar, {}, {99});

  Array<int64_t> non_empty({3, 4}, 1);
  Array<int64_t> empty = non_empty.view(
      {{Start{3}, End{3}, Step{1}}, {Start{1}, End{4}, Step{1}}});
  expect_array<int64_t>(empty, {0, 3}, {});
  assert(empty.volume_physical() == 0);

  Array<int64_t> moved = std::move(non_empty);
  assert(non_empty.use_count() == 0);
  non_empty = moved;
  assert(non_empty.use_count() == 1);
  assert(non_empty.volume_logical() == 12);

  Array<int64_t> moved2 = std::move(non_empty);
  non_empty = std::move(moved2);
  assert(non_empty.use_count() == 1);
  assert(non_empty.volume_logical() == 12);
}

int main() {
  test_indexing();
  test_views();
  test_shared_storage();
  test_types_and_edge_shapes();
  println("All tests passed.");
  return 0;
}
