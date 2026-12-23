// Levels: a layer opens a level found by its identity type; the nearest
// opening wins, and it stays open while its parents are still the nearest of
// their kind. node, state and connection indices are levels.
#include <sg/core/dag.hpp>

#include <cassert>
#include <cstdio>
#include <type_traits>

template <int V> struct tagged {
  template <typename T> struct apply : sg::state::apply<T, apply<T>> {
    using base = sg::state::apply<T, apply<T>>;
    int value = V;
    template <typename... A>
    constexpr apply(tagged, A &&...rest)
        : base{sg::state{}, std::forward<A>(rest)...} {}
    // The node this state belongs to, by level.
    static constexpr std::size_t owner = sg::level_index<base, sg::node>;
  };
};

// User levels: device -> index_source -> pool. device_t is the identity of
// every device_t::of<Impl>; ring and swapchain would share index_source.
struct device_t {
  template <typename Impl> struct of {
    template <typename T>
    struct apply : sg::level<device_t>::apply<sg::node::apply<T, apply<T>>> {
      using base = sg::level<device_t>::apply<sg::node::apply<T, apply<T>>>;
      template <typename... A>
      constexpr apply(of, A &&...rest) : base{std::forward<A>(rest)...} {}
    };
  };
  template <typename Impl> constexpr of<Impl> operator()(Impl &) const {
    return {};
  }
};
inline constexpr device_t device{};

struct index_source {};
struct ring {
  template <typename T>
  struct apply : sg::level<index_source, device_t>::apply<
                   sg::node::apply<T, apply<T>>> {
    using base = sg::level<index_source, device_t>::apply<
      sg::node::apply<T, apply<T>>>;
    template <typename... A>
    constexpr apply(ring, A &&...rest) : base{std::forward<A>(rest)...} {}
  };
};
struct pool {
  template <typename T>
  struct apply : sg::level<pool, index_source, device_t>::apply<
                   sg::node::apply<T, apply<T>>> {
    using base = sg::level<pool, index_source, device_t>::apply<
      sg::node::apply<T, apply<T>>>;
    template <typename... A>
    constexpr apply(pool, A &&...rest) : base{std::forward<A>(rest)...} {}
  };
};
struct impl_a {};
struct impl_b {};
impl_a a;
impl_b b;

int main() {
  using sg::connection;
  // Node 0 has a state, an upper connection with two states, and is also
  // the source of a from_to declared after node 1, between node 1's own.
  sg::dag g{
    sg::node{}, tagged<1>{},                               // node 0
      connection.upper_to<>(), tagged<2>{}, tagged<3>{},   //   conn 0 of 0
    sg::node{}, connection.upper_to<>(), tagged<4>{},      // node 1, conn 0
      connection.from_to<0, 1>(), tagged<5>{},             //   conn 1 of 0
      connection.upper_to(std::index_sequence<2>{}),       //   conn 1 of 1
    sg::node{}, tagged<6>{}};                              // node 2
  using G = decltype(g);
  static_assert(G::node_count == 3);
  static_assert(G::get_state_count<0>() == 1 && G::get_state_count<2>() == 1);
  // Numbered per source node, wherever declared.
  static_assert(G::get_connection_count<0>() == 2);
  static_assert(G::get_connection_count<1>() == 2);
  static_assert(std::is_same_v<decltype(G::get_connection_indices<0, 1>()),
    std::index_sequence<1>>);
  static_assert(G::get_connection_state_count<0, 0>() == 2);
  static_assert(G::get_connection_state_count<0, 1>() == 1);
  static_assert(G::get_connection_state_count<1, 0>() == 1);
  static_assert(G::get_connection_state_count<1, 1>() == 0);
  assert((g.get_connection_state<0, 0, 1>()->value == 3));
  assert((g.get_connection_state<0, 1, 0>()->value == 5));
  assert((g.get_connection_state<1, 0, 0>()->value == 4));
  assert((g.get_state<2, 0>()->value == 6));
  static_assert(
    std::remove_pointer_t<decltype(g.get_state<2, 0>())>::owner == 2);
  // from_to<0, 1>: node 0 depends on node 1, which depends on node 2.
  static_assert(G::reaches(1, 0) && G::reaches(2, 1) && !G::reaches(0, 1));
  static_assert(std::is_same_v<G::order_type, std::index_sequence<2, 1, 0>>);

  // A new device closes the ring and pool opened under the previous one.
  {
    sg::graph u{device(a), ring{}, pool{}, device(b), ring{}, pool{}};
    using U = decltype(u);
    using P0 = std::remove_pointer_t<decltype(u.get_node<2>())>;
    using D1 = std::remove_pointer_t<decltype(u.get_node<3>())>;
    using P1 = std::remove_pointer_t<decltype(u.get_node<5>())>;
    static_assert(sg::level_index<P0, device_t> == 0);
    static_assert(sg::level_index<P0, index_source> == 1);
    static_assert(sg::level_index<D1, device_t> == 3);
    static_assert(!sg::level_open<D1, index_source>);
    static_assert(!sg::level_open<D1, pool>);
    static_assert(sg::level_index<P1, pool> == 5);
    static_assert(U::node_count == 6);
    // sg::graph{device(a), ring{}, pool{}, device(b), pool{}} does not
    // compile: "level: a parent level is not open here".
  }
  std::printf("ok\n");
}
