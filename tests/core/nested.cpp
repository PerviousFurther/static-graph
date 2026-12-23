// Asking upstream (sg::via) and nested graphs: a nested dag runs in
// nested_env<K>(self, env), so its nodes see the levels its node sees
// (query(address, at_level<L>, q): the graph, else the env), what is upstream of its node (via), and the env at
// seq<<K>, inner address>.
// Build: g++ -std=c++20 -I inc tests/core/nested.cpp -o nested
#include <sg/core/dag.hpp>
#include <cassert>
#include <cstdio>
#include <string>

std::string out;
struct made_t {};
struct get_pool_t {};

// A state answering made_t with V at its node.
template <int V> struct made {
  template <typename T> struct apply : sg::state::apply<T, apply<T>> {
    using base = sg::state::apply<T, apply<T>>;
    template <typename... A>
    constexpr apply(made, A &&...r) : base{sg::state{}, std::forward<A>(r)...} {}
    using T::query;
    constexpr int query(typename base::address, made_t) const { return V; }
  };
};
// A state answering get_pool_t with V.
template <int V> struct pool {
  template <typename T> struct apply : sg::state::apply<T, apply<T>> {
    using base = sg::state::apply<T, apply<T>>;
    template <typename... A>
    constexpr apply(pool, A &&...r) : base{sg::state{}, std::forward<A>(r)...} {}
    using T::query;
    constexpr int query(typename base::address, get_pool_t) const { return V; }
  };
};
// A node that opens a level identified by itself.
struct scope_node {
  template <typename T>
  struct apply : sg::level<scope_node>::apply<sg::node::apply<T, apply<T>>> {
    using base = sg::level<scope_node>::apply<sg::node::apply<T, apply<T>>>;
    template <typename... A>
    constexpr apply(scope_node, A &&...r) : base{std::forward<A>(r)...} {}
  };
};
// Writes what upstream makes (inside its graph, else through the env).
template <char Name> struct taker {
  template <typename T> struct apply : sg::node::apply<T, apply<T>> {
    using base = sg::node::apply<T, apply<T>>;
    static constexpr std::size_t k = sg::level_index<base, sg::node>;
    template <typename... A>
    constexpr apply(taker, A &&...r) : base{std::forward<A>(r)...} {}
    using T::execute;
    template <typename S, typename Env>
    void execute(typename base::address a, S *self, Env env) {
      int v;
      if constexpr (sg::via<S, made_t>::template any<k>())
        v = sg::via<S, made_t>::template ask_up<k>(*self, env, made_t{});
      else
        v = sg::ask(env, a, made_t{});
      out += Name + std::to_string(v) + ' ';
    }
  };
};
// Writes the pool of the scope level it sees (by position, else the env).
template <char Name> struct scoped_user {
  template <typename T> struct apply : sg::node::apply<T, apply<T>> {
    using base = sg::node::apply<T, apply<T>>;
    static constexpr std::size_t k = sg::level_index<base, sg::node>;
    template <typename... A>
    constexpr apply(scoped_user, A &&...r) : base{std::forward<A>(r)...} {}
    using T::execute;
    template <typename S, typename Env>
    void execute(typename base::address, S *self, Env env) {
      using at = std::index_sequence<k>;
      constexpr auto level = sg::at_level<scope_node>;
      int v;
      if constexpr (sg::answers<S, at, decltype(level), get_pool_t>)
        v = sg::ask(*self, at{}, level, get_pool_t{});
      else
        v = sg::ask(env, at{}, level, get_pool_t{});
      out += Name + std::to_string(v) + ' ';
    }
  };
};

struct selection {
  std::array<std::size_t, 8> active{};
  template <std::size_t K>
  constexpr std::size_t query(std::index_sequence<K>, sg::active_t) const {
    return active[K];
  }
};

// A graph that is neither copied nor moved nests through its own
// descriptor, which builds it in place (nested_dag(std::in_place, make)).
template <typename... Ts> struct fixed;
template <typename... Ts> struct fixed_parts {
  std::tuple<Ts...> parts;
  constexpr fixed_parts(Ts... ts) : parts{std::move(ts)...} {}
  template <typename T> struct apply : sg::nested_dag<fixed<Ts...>, T> {
    using base = sg::nested_dag<fixed<Ts...>, T>;
    template <typename... A>
    constexpr apply(fixed_parts d, A &&...r)
        : base{std::in_place,
            [&] { return std::make_from_tuple<fixed<Ts...>>(std::move(d.parts)); },
            std::forward<A>(r)...} {}
  };
};
template <typename... Ts> struct fixed : sg::dag<Ts...> {
  template <typename... A>
  constexpr fixed(A &&...a) : sg::dag<Ts...>{std::forward<A>(a)...} {}
  fixed(const fixed &) = delete;
};

template <typename G> std::string trace(G &g, auto... es) {
  out.clear();
  g.execute(es...);
  return out;
}

int main() {
  using sg::connection;
  // Upstream along connections: the nearest that answers, through nodes
  // that do not; a diamond reaching one answer.
  {
    sg::dag g{sg::node{}, made<4>{},                           // 0
      sg::node{}, connection.upper_to<0>(),                    // 1
      sg::node{}, connection.upper_to<0>(),                    // 2
      taker<'a'>{}, connection.upper_to<1, 2>(),               // 3
      sg::node{}, made<5>{}, connection.upper_to<3>(),         // 4
      taker<'b'>{}, connection.upper_to<4>()};                 // 5
    using G = decltype(g);
    static_assert(sg::via<G, made_t>::any<3>());
    static_assert(!sg::via<G, made_t>::any<0>());
    static_assert(std::is_same_v<sg::via<G, made_t>::result<3>, int>);
    assert(trace(g) == "a4 b5 ");
  }
  // Variants: active selects the connection asked.
  {
    sg::dag g{sg::node{}, made<1>{}, sg::node{}, made<2>{},    // 0 1
      taker<'t'>{}, connection.upper_to<0>(), connection.upper_to<1>()};
    selection sel;
    assert(trace(g, sel) == "t1 ");
    sel.active[2] = 1;
    assert(trace(g, sel) == "t2 ");
  }
  // Nested: the inner taker has nothing upstream inside, so it asks upstream
  // of its graph's node (outer 2); the inner user sees the outer scope
  // level; the outer user sees it by position.
  {
    sg::dag sub{taker<'i'>{},                                  // 2: 0
      scoped_user<'u'>{}, connection.upper_to<0>()};           //    1
    sg::dag g{scope_node{}, pool<7>{},                         // 0
      sg::node{}, made<4>{},                                   // 1
      std::move(sub), connection.upper_to<1>(),                // 2
      scoped_user<'v'>{}, connection.upper_to<2>()};           // 3
    assert(trace(g) == "i4 u7 v7 ");
  }
  // Nested: what the env answers at seq<<K>, inner> comes before upstream.
  {
    sg::dag sub{taker<'i'>{}};
    sg::dag g{sg::node{}, made<4>{}, std::move(sub), connection.upper_to<0>()};
    using in0 = sg::seq<std::index_sequence<1>, std::index_sequence<0>>;
    assert(trace(g, sg::wrap(in0{}, made_t{}, 9, sg::empty_env{})) == "i9 ");
    assert(trace(g, sg::wrap(std::index_sequence<0>{}, made_t{}, 9,
                      sg::empty_env{})) == "i4 ");
  }
  // Nested graphs are open at the end too: downstream of the nested node
  // gets what its exits make; when none makes it, asking goes on upstream of
  // the nested node. Two exits reaching one answer are fine.
  {
    sg::dag sub{sg::node{}, made<6>{}};
    sg::dag g{sg::node{}, made<4>{}, std::move(sub), connection.upper_to<0>(),
      taker<'o'>{}, connection.upper_to<1>()};
    assert(trace(g) == "o6 ");
  }
  {
    sg::dag sub{sg::node{}, sg::node{}};
    sg::dag g{sg::node{}, made<4>{}, std::move(sub), connection.upper_to<0>(),
      taker<'o'>{}, connection.upper_to<1>()};
    assert(trace(g) == "o4 ");
  }
  {
    sg::dag sub{sg::node{}, made<6>{}, sg::node{}, connection.upper_to<0>(),
      sg::node{}, connection.upper_to<0>()};               // exits 1, 2
    using S = decltype(sub);
    static_assert(std::is_same_v<decltype(sg::detail::exits_of<S>()),
      std::index_sequence<1, 2>>);
    sg::dag g{std::move(sub), taker<'o'>{}, connection.upper_to<0>()};
    assert(trace(g) == "o6 ");
  }
  // An exit reached through a node with variants: the env of the asking
  // selects inside, at seq<<nested node>, inner node>.
  {
    sg::dag sub{sg::node{}, made<1>{}, sg::node{}, made<2>{},  // 0 1
      sg::node{}, connection.upper_to<0>(), connection.upper_to<1>()}; // 2
    sg::dag g{std::move(sub), taker<'o'>{}, connection.upper_to<0>()};
    using in2 = sg::seq<std::index_sequence<0>, std::index_sequence<2>>;
    assert(trace(g) == "o1 ");
    assert(trace(g, sg::wrap(in2{}, sg::active, std::size_t(1),
                      sg::empty_env{})) == "o2 ");
  }
  {
    sg::dag g{sg::node{}, made<4>{},
      fixed_parts{taker<'i'>{}}, connection.upper_to<0>()};
    assert(trace(g) == "i4 ");
  }
  std::printf("ok\n");
}
