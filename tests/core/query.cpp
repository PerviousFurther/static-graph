// Queries are asked at an address. A layer answers query(base::address, tag):
// index_sequence<its node>, or <node, connection> after a connection.
// query<N>(tag) asks node N, query<N, C>(tag) its connection C, and
// query<N, Level>(tag) the nearest open Level that node N sees.
// Build: g++ -std=c++20 -I inc tests/core/query.cpp -o query
#include <sg/core/dag.hpp>
#include <cassert>
#include <cstdio>

struct get_pool_t {};
struct get_device_t {};

// A state that answers Q with V.
template <typename Q> struct answers {
  int value;
  template <typename T> struct apply : sg::state::apply<T, apply<T>> {
    using base = sg::state::apply<T, apply<T>>;
    int value;
    template <typename... A>
    constexpr apply(answers a, A &&...rest)
        : base{sg::state{}, std::forward<A>(rest)...}, value(a.value) {}

    using T::query;
    constexpr int query(
      typename base::address, Q) const noexcept {
      return value;
    }
  };
};

// A node that opens a level identified by itself.
struct scope_node {
  template <typename T>
  struct apply : sg::level<scope_node>::apply<sg::node::apply<T, apply<T>>> {
    using base = sg::level<scope_node>::apply<sg::node::apply<T, apply<T>>>;
    template <typename... A>
    constexpr apply(scope_node, A &&...rest) : base{std::forward<A>(rest)...} {}
  };
};

// A pass that owns a private pool: its apply is a stack of a head node and
// the pool state, so the pool belongs to the pass's node.
struct staging_head {
  template <typename T> struct apply : sg::node::apply<T, apply<T>> {
    using base = sg::node::apply<T, apply<T>>;
    template <typename... A>
    constexpr apply(staging_head, A &&...rest)
        : base{std::forward<A>(rest)...} {}
  };
};
struct staging_upload_pass {
  template <typename T>
  struct apply : sg::stack<T, staging_head, answers<get_pool_t>> {
    using base = sg::stack<T, staging_head, answers<get_pool_t>>;
    template <typename... A>
    constexpr apply(staging_upload_pass, A &&...rest)
        : base{answers<get_pool_t>{42}, staging_head{},
            std::forward<A>(rest)...} {}
  };
};

template <typename G, std::size_t N, typename Q>
concept answered = requires(const G &g) { g.template query<N>(Q{}); };
template <typename G, std::size_t N, typename L, typename Q>
concept answered_at = requires(const G &g) { g.template query<N, L>(Q{}); };

int main() {
  sg::dag g{sg::node{}, answers<get_device_t>{1}, answers<get_pool_t>{7},
    answers<get_pool_t>{8}, // the nearest state of node 0 wins
    staging_upload_pass{}, sg::connection.upper_to<0>(),
    sg::node{}, sg::connection.upper_to<1>()};
  using G = decltype(g);
  static_assert(G::node_count == 3);
  assert(g.query<0>(get_pool_t{}) == 8);
  assert(g.query<0>(get_device_t{}) == 1);
  assert(g.query<1>(get_pool_t{}) == 42); // the pass's private pool
  // Node 0's states do not answer for node 1, nor node 1's for node 2.
  static_assert(!answered<G, 1, get_device_t>);
  static_assert(!answered<G, 2, get_pool_t>);

  // By level: a node that opens a level answers for every later node that
  // sees it, not for earlier ones; a later opening replaces it.
  {
    using sg::connection;
    sg::dag s{sg::node{},                                      // 0
      scope_node{}, answers<get_device_t>{1},                  // 1: opens it
      sg::node{}, answers<get_pool_t>{7}, connection.upper_to<1>(), // 2
      sg::node{}, connection.upper_to<2>(),                    // 3
      scope_node{}, answers<get_device_t>{2},                  // 4: reopens
      sg::node{}, connection.upper_to<4>()};                   // 5
    using S = decltype(s);
    static_assert(!answered_at<S, 0, scope_node, get_device_t>);
    assert((s.query<1, scope_node>(get_device_t{}) == 1));
    assert((s.query<3, scope_node>(get_device_t{}) == 1));
    assert(s.query<2>(get_pool_t{}) == 7);
    static_assert(!answered<S, 3, get_pool_t>);
    static_assert(!answered<S, 3, get_device_t>); // not without the level
    assert((s.query<5, scope_node>(get_device_t{}) == 2));
    assert(s.query<5>(sg::at_level<scope_node>, get_device_t{}) == 2);
  }

  // Connection variants: states after a connection answer at (node,
  // connection), not as the node, so neither leaks nor hides the other.
  {
    using sg::connection;
    sg::dag v{sg::node{}, answers<get_pool_t>{1},              // 0
      connection.upper_to<>(), answers<get_pool_t>{10},       //   variant 0
      connection.upper_to<>(), answers<get_pool_t>{11},       //   variant 1
      sg::node{}};                                            // 1
    using V = decltype(v);
    assert(v.query<0>(get_pool_t{}) == 1);
    assert((v.query<0, 0>(get_pool_t{}) == 10));
    assert((v.query<0, 1>(get_pool_t{}) == 11));
    static_assert(!answered<V, 1, get_pool_t>);
  }

  // The graph answers query(address, tag) like its layers, so it is an env
  // too. A nested graph is asked through the env it runs in (see
  // tests/core/execute.cpp); its states stay invisible outside.
  assert(sg::ask(g, std::index_sequence<0>{}, get_pool_t{}) == 8);
  static_assert(!sg::answers<G, std::index_sequence<2>, get_pool_t>);
  sg::dag inner{sg::node{}, answers<get_pool_t>{3}, sg::node{}};
  sg::dag outer{std::move(inner), answers<get_device_t>{5}};
  static_assert(!answered<decltype(outer), 0, get_pool_t>);
  assert(outer.query<0>(get_device_t{}) == 5);
  // A series: nodes and states without connections; the same lookup. Its
  // layers are constructed from the top, so arguments come last first.
  {
    using C = sg::series<sg::node, answers<get_pool_t>, sg::node,
      answers<get_device_t>>;
    struct linear : C {
      linear()
          : C{answers<get_device_t>{2}, sg::node{}, answers<get_pool_t>{6},
              sg::node{}} {}
      int pool() const { return C::query(std::index_sequence<0>{}, get_pool_t{}); }
      int device() const {
        return C::query(std::index_sequence<1>{}, get_device_t{});
      }
    };
    linear c;
    assert(c.pool() == 6 && c.device() == 2);
  }
  std::printf("ok\n");
}
