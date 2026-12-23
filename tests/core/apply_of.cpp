// sg::apply_of: how a descriptor is applied. Specializing it for a kind of
// node mounts states on every such node (sg::mount) without writing them in
// the graph.
// Build: g++ -std=c++20 -I inc tests/core/apply_of.cpp -o apply_of
#include <sg/core/dag.hpp>
#include <cassert>
#include <cstdio>

struct label_t {};
struct count_t {};

// A state answering label with C.
template <char C> struct labeled {
  template <typename T> struct apply : sg::state::apply<T, apply<T>> {
    using base = sg::state::apply<T, apply<T>>;
    template <typename... A>
    constexpr apply(labeled, A &&...rest)
        : base{sg::state{}, std::forward<A>(rest)...} {}
    using T::query;
    constexpr char query(typename base::address, label_t) const { return C; }
  };
};
// A node holding a number.
template <int Kind> struct item {
  int n;
  template <typename T> struct apply : sg::node::apply<T, apply<T>> {
    using base = sg::node::apply<T, apply<T>>;
    int n;
    template <typename... A>
    constexpr apply(item i, A &&...rest)
        : base{std::forward<A>(rest)...}, n(i.n) {}
    using T::query;
    constexpr int query(typename base::address, count_t) const { return n; }
  };
};
// Every item<1> gets labeled<'a'> then labeled<'b'> (the last answers first).
template <typename T>
struct sg::apply_of<item<1>, T> : sg::mount<item<1>, T, labeled<'a'>, labeled<'b'>> {};

// A node written as a class template, without a struct around it; the
// descriptor mounts labeled<'e'> on it.
template <typename T> struct plain : sg::node::apply<T, plain<T>> {
  using sg::node::apply<T, plain<T>>::apply;
  using T::query;
  constexpr int query(typename plain::address, count_t) const { return 7; }
};
using plain_d = sg::empty_descriptor<plain, labeled<'e'>>;

template <typename G, std::size_t N, typename Q>
concept answered = requires(const G &g) { g.template query<N>(Q{}); };

int main() {
  sg::dag g{item<0>{3}, item<1>{4}, sg::connection.upper_to<0>(),
    item<1>{5}, labeled<'c'>{}, sg::connection.upper_to<1>()};
  using G = decltype(g);
  static_assert(G::node_count == 3);
  static_assert(!answered<G, 0, label_t>);
  assert(g.query<1>(count_t{}) == 4 && g.query<1>(label_t{}) == 'b');
  // A state written in the graph sits above the mounted ones.
  assert(g.query<2>(count_t{}) == 5 && g.query<2>(label_t{}) == 'c');
  static_assert(G::reaches(0, 2));
  sg::dag h{item<0>{3}, plain_d{}, sg::connection.upper_to<0>(),
    sg::empty_descriptor<plain>{}};
  assert(h.query<1>(count_t{}) == 7 && h.query<1>(label_t{}) == 'e');
  assert(h.query<2>(count_t{}) == 7);
  static_assert(!answered<decltype(h), 2, label_t>);
  // A descriptor struct carrying data (item<0>{6}), with a state mounted;
  // item<1> keeps its apply_of mounts under it.
  sg::dag k{sg::struct_descriptor<item<0>, labeled<'f'>>{{6}},
    sg::struct_descriptor<item<1>, labeled<'g'>>{{8}}};
  assert(k.query<0>(count_t{}) == 6 && k.query<0>(label_t{}) == 'f');
  assert(k.query<1>(count_t{}) == 8 && k.query<1>(label_t{}) == 'g');
  std::printf("apply_of: ok\n");
}
