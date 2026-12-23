#pragma once

// Executable DAG on top of graph.hpp: a compile-time topological order,
// execution as a fold over it, events, and nesting of dags as nodes.
//
//   env = g.execute(e0, e1, ...)
// composes the arguments into one env (e0 answers first) and runs the nodes
// in order: env = execute(layers, std::index_sequence<I>{}, &g, env) for
// each I. A layer's execute(address, self, env) returns the env for what
// runs after (returning nothing means unchanged); it goes down with
// sg::execute(static_cast<T &>(*this), address, self, env). After a node,
// the connection that active selects runs at <I, C>. The final env is
// returned: the caller finishes with it.

#include "env.hpp"
#include "graph.hpp"
#include "protocol.hpp"

#include <array>
#include <cassert>
#include <concepts>
#include <optional>
#include <tuple>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace sg {

// Optional owning-state example. Use an explicit std::reference_wrapper<V>
// as V when borrowing is intended; its referent must outlive graph execution.
template <typename V> struct value_state {
  V value;

  template <typename T> struct apply : state::apply<T, apply<T>> {
    using base = typename state::template apply<T, apply<T>>;
    V value;

    template <typename... Args>
    constexpr apply(value_state s, Args &&...args)
        : base{state{}, std::forward<Args>(args)...},
          value(std::move(s.value)) {}
  };
};
template <typename V> value_state(V &&) -> value_state<std::remove_cvref_t<V>>;

// The root of every dag, applied before its descriptors (not a node). It
// declares the names of the protocols dag sends, so layers can bring them
// down with `using T::execute;` and `using T::on_event;`.
struct dag_root {
  template <typename T, typename = void> struct apply : T {
    template <typename... A>
    constexpr apply(dag_root, A &&...rest) : T{std::forward<A>(rest)...} {}
    void execute(...) = delete;
    void on_event(...) = delete;
  };
};

// active(env, std::index_sequence<K>{}): the connection of node K selected
// for this execution, a run-time index. One value for one node
// (wrap(std::index_sequence<K>{}, active, c, env)), or one object that
// answers for every node.
struct active_t : query_tag<active_t> {};
inline constexpr active_t active{};

// ---- asking upstream ------------------------------------------------------------

// query(address, exits, env, q, args...): what is inside node address
// answers to q at its end (a nested graph's exits), given the env of the
// asking (for active inside). Only via asks it, so a nested graph stays
// invisible to direct queries.
struct exits_t {};
inline constexpr exits_t exits{};

// via<G, Q, Args...>: who answers query(address, Q, args...) upstream of
// node K of graph G, along connections (G answers like its layers). A node
// answers itself, or through its inside (query(address, exits, env, q,
// ...)),
// or passes the question on upstream of itself.
//   via<G, Q, Args...>::any<K>()                  something upstream answers
//   via<G, Q, Args...>::ask_up<K>(g, env, q, args...)  the answer
// Run time: the connection active(env, <K>) selects (else the first); in it,
// the first upstream node that answers or leads to an answer. Others in the
// same connection that lead to one must give the same (asserted when
// comparable).
template <typename G, typename Q, typename... Args> struct via {
private:
  static constexpr std::size_t no_node = std::size_t(-1);
  template <std::size_t K>
  static constexpr bool own = answers<G, std::index_sequence<K>, Q, Args...>;
  // K answers through what is inside it (a nested graph's exits).
  template <std::size_t K>
  static constexpr bool inner =
    answers<G, std::index_sequence<K>, exits_t, empty_env, Q, Args...>;
  template <std::size_t K, std::size_t C>
  using ups = decltype(G::query(std::index_sequence<K, C>{}, upstream_t{}));
  template <std::size_t K>
  static constexpr std::size_t conns = G::template get_connection_count<K>();

  // D answers, or something above it does.
  template <std::size_t D> static consteval bool leads() {
    if constexpr (own<D> || inner<D>)
      return true;
    else
      return any<D>();
  }
  // The first of Ds that leads to an answer.
  template <std::size_t... Ds>
  static consteval std::size_t first_of(std::index_sequence<Ds...>) {
    std::size_t r = no_node;
    ((r == no_node && leads<Ds>() ? (r = Ds, 0) : 0), ...);
    return r;
  }
  // The first upstream node of connection C of K that leads to an answer.
  template <std::size_t K, std::size_t C>
  static consteval std::size_t first_in() {
    return first_of(ups<K, C>{});
  }
  template <std::size_t K> static consteval std::size_t first_up() {
    return []<std::size_t... Cs>(std::index_sequence<Cs...>) {
      std::size_t r = no_node;
      ((r == no_node ? (r = first_in<K, Cs>(), 0) : 0), ...);
      return r;
    }(std::make_index_sequence<conns<K>>{});
  }
  // The answer's type, following the first path.
  template <std::size_t D> static auto type_at() {
    if constexpr (own<D>)
      return std::type_identity<std::remove_cvref_t<decltype(sg::ask(
        std::declval<const G &>(), std::index_sequence<D>{},
        std::declval<Q>(), std::declval<const Args &>()...))>>{};
    else if constexpr (inner<D>)
      return std::type_identity<std::remove_cvref_t<decltype(sg::ask(
        std::declval<const G &>(), std::index_sequence<D>{}, exits_t{},
        empty_env{}, std::declval<Q>(), std::declval<const Args &>()...))>>{};
    else
      return type_at<first_up<D>()>();
  }
  template <std::size_t D, typename Env>
  static auto at(const G &g, const Env &env, const Q &q, const Args &...args) {
    if constexpr (own<D>)
      return sg::ask(g, std::index_sequence<D>{}, q, args...);
    else if constexpr (inner<D>)
      return sg::ask(g, std::index_sequence<D>{}, exits_t{}, env, q, args...);
    else
      return ask_up<D>(g, env, q, args...);
  }
  template <std::size_t K, std::size_t C, typename R, typename Env>
  static void in(std::optional<R> &r, const G &g, const Env &env, const Q &q,
    const Args &...args) {
    if constexpr (first_in<K, C>() != no_node)
      r = ask_from(ups<K, C>{}, g, env, q, args...);
  }

public:
  // Among nodes Ds of G (one connection's upstream, or a nested graph's
  // exits): the first that answers or leads to an answer; the others that
  // lead to one must give the same (asserted when comparable).
  template <typename Ds> static consteval bool any_of(Ds = {}) {
    return first_of(Ds{}) != no_node;
  }
  template <typename Ds>
  using result_of = typename decltype(type_at<first_of(Ds{})>())::type;
  template <std::size_t... Ds, typename Env>
  static auto ask_from(std::index_sequence<Ds...> ds, const G &g,
    const Env &env, const Q &q, const Args &...args) {
    constexpr std::size_t d = first_of(ds);
    static_assert(d != no_node, "sg::via: none of these answers");
    using R = result_of<std::index_sequence<Ds...>>;
    R r = at<d>(g, env, q, args...);
#ifndef NDEBUG
    if constexpr (std::equality_comparable<R>) {
      auto same = [&]<std::size_t E>(std::index_sequence<E>) {
        if constexpr (E != d && leads<E>())
          assert(R(at<E>(g, env, q, args...)) == r &&
            "sg::via: two different answers reach one place");
      };
      (same(std::index_sequence<Ds>{}), ...);
    }
#endif
    return r;
  }

  template <std::size_t K> static consteval bool any() {
    return [&]<std::size_t... Cs>(std::index_sequence<Cs...>) {
      return (false || ... || (first_in<K, Cs>() != no_node));
    }(std::make_index_sequence<conns<K>>{});
  }
  template <std::size_t K>
  using result = typename decltype(type_at<first_up<K>()>())::type;

  template <std::size_t K, typename Env>
  static result<K> ask_up(
    const G &g, const Env &env, const Q &q, const Args &...args) {
    static_assert(any<K>(), "sg::via: nothing upstream answers this");
    std::size_t c = 0;
    if constexpr (conns<K> > 1 &&
                  answers<Env, std::index_sequence<K>, active_t>)
      c = active(env, std::index_sequence<K>{});
    std::optional<result<K>> r;
    [&]<std::size_t... Cs>(std::index_sequence<Cs...>) {
      ((c == Cs ? in<K, Cs>(r, g, env, q, args...) : void()), ...);
    }(std::make_index_sequence<conns<K>>{});
    assert(r && "sg::via: the selected connection has no answer upstream");
    return *r;
  }
};

// ---- nested graphs -------------------------------------------------------------

// The env a graph nested at node K of g runs in. Asked at an inner address
// A, it answers, in this order:
//   query(A, at_level<L>, q)  the level L that K's position sees in g;
//   query(A, q, args...)      what env answers at seq<<K>, A>, so pieces
//                             keyed by g's addresses do not answer inner
//                             nodes (pieces answering anywhere still do);
//                             else what is upstream of K in g (via).
template <typename G, std::size_t K, typename Env> struct outside {
  const G *g;
  Env env;

private:
  using at = std::index_sequence<K>;
  template <typename Q, typename... Args> struct level_query : std::false_type {};
  template <typename L, typename Q>
    requires requires(const G &x, Q q) { x.template query<K, L>(q); }
  struct level_query<std::type_identity<L>, Q> : std::true_type {};

public:
  template <typename A, typename Q, typename... Args>
    requires(level_query<Q, Args...>::value ||
      answers<Env, seq<at, A>, Q, Args...> ||
      via<G, Q, Args...>::template any<K>())
  constexpr decltype(auto) query(A, Q q, const Args &...args) const {
    if constexpr (level_query<Q, Args...>::value)
      return [&]<typename L>(std::type_identity<L>, const auto &lq)
        -> decltype(auto) { return g->template query<K, L>(lq); }(q, args...);
    else if constexpr (answers<Env, seq<at, A>, Q, Args...>)
      return sg::ask(env, seq<at, A>{}, q, args...);
    else
      return via<G, Q, Args...>::template ask_up<K>(*g, env, q, args...);
  }
};

// nested_env<K>(self, env): the env for a graph nested at node K of *self.
template <std::size_t K, typename G, typename Env>
constexpr outside<G, K, Env> nested_env(const G *self, Env env) {
  return {self, std::move(env)};
}

namespace detail {
// The env a nested graph returns, with its outside taken off again: what
// the nested nodes added stays.
template <typename Env> constexpr auto unnest(Env env) { return env; }
template <typename G, std::size_t K, typename Env>
constexpr Env unnest(outside<G, K, Env> e) {
  return std::move(e.env);
}
template <typename Head, typename Up>
constexpr auto unnest(composed<Head, Up> e) {
  auto up = detail::unnest(std::move(e.up));
  return composed<Head, decltype(up)>{std::move(e.head), std::move(up)};
}
} // namespace detail

namespace detail {
// env seen from inside a graph nested at At: an inner address A is asked as
// seq<At, A>.
template <typename At, typename Env> struct seen_from {
  const Env *env;
  template <typename A, typename Q, typename... Args>
    requires answers<Env, seq<At, A>, Q, Args...>
  constexpr decltype(auto) query(A, Q q, const Args &...args) const {
    return sg::ask(*env, seq<At, A>{}, q, args...);
  }
};
// The nodes of G nothing else in G depends on, in declaration order.
template <typename G> consteval auto exits_of() {
  return []<std::size_t... Is>(std::index_sequence<Is...>) {
    constexpr auto is_exit = [](std::size_t i) {
      for (std::size_t j = 0; j < G::node_count; ++j)
        if (j != i && G::reaches(i, j))
          return false;
      return true;
    };
    constexpr std::size_t n = (std::size_t(is_exit(Is)) + ... + 0);
    constexpr auto list = [&] {
      std::array<std::size_t, n> r{};
      std::size_t k = 0;
      ((is_exit(Is) ? (r[k++] = Is, 0) : 0), ...);
      return r;
    }();
    return [&]<std::size_t... Ks>(std::index_sequence<Ks...>) {
      return std::index_sequence<list[Ks]...>{};
    }(std::make_index_sequence<n>{});
  }(std::make_index_sequence<G::node_count>{});
}
} // namespace detail

// A dag nested as a node of another dag. A dag is open at both ends: its
// entries (nodes depending on nothing inside) continue upstream of this
// node, its exits (nodes nothing inside depends on) answer downstream of it.
// It runs its nodes in its own order, in nested_env<K>(self, env) (the
// levels its node sees, upstream of its node, the env at seq<<K>, inner
// address>), and returns the env its last node returns, as if its nodes
// were written in the enclosing graph.
// Indices stay local to the child. A graph derived from dag nests as itself
// only if it declares apply = nested_dag<Derived, T> (or its own node built
// on it); otherwise it would be sliced to its dag, which does not compile.
template <typename G, typename T>
struct nested_dag : node::apply<T, nested_dag<G, T>> {
  using base = typename node::apply<T, nested_dag<G, T>>;
  static constexpr std::size_t nested_at = level_index<base, node>;
  G value;

  template <typename... Args>
  constexpr nested_dag(G g, Args &&...args)
      : base{node{}, std::forward<Args>(args)...}, value(std::move(g)) {}
  // Built in place by make() (a graph that is neither copied nor moved,
  // from a derived graph's own descriptor).
  template <typename F, typename... Args>
    requires std::same_as<std::invoke_result_t<F &>, G>
  constexpr nested_dag(std::in_place_t, F make, Args &&...args)
      : base{node{}, std::forward<Args>(args)...}, value(make()) {}
  template <typename D, typename... Args>
    requires(std::derived_from<D, G> && !std::same_as<D, G>)
  nested_dag(D, Args &&...) = delete; // declare apply in the derived graph

  using T::execute;
  template <typename S, typename Env>
  constexpr auto execute(typename base::address, S *self, Env env) {
    return detail::unnest(G::run(&value,
      sg::nested_env<nested_at>(static_cast<const S *>(self), std::move(env))));
  }
  // Asking upstream (via) reaches this node as query(address, exits, env,
  // q, args...): the nested graph's exits (nodes nothing inside depends on)
  // answer, as one connection's upstream does, in env seen from inside
  // (seq<address, inner address>). What none of them leads to is not
  // answered, so asking goes on upstream of this node.
  using T::query;
  template <typename Env, typename Q, typename... Args>
    requires(via<G, Q, Args...>::any_of(detail::exits_of<G>()))
  constexpr auto query(typename base::address, exits_t, const Env &env, Q q,
    const Args &...args) const {
    return via<G, Q, Args...>::ask_from(detail::exits_of<G>(), value,
      detail::seen_from<typename base::address, Env>{&env}, q, args...);
  }

  using T::on_event;
  template <typename S, typename Tag, typename... Args>
  constexpr void on_event(
    typename base::address, S *, const Tag &tag, Args &...args) {
    value.emit(tag, args...);
  }

  template <std::size_t index> constexpr auto get_node() noexcept {
    return value.template get_node<index>();
  }
  template <std::size_t index> constexpr auto get_node() const noexcept {
    return value.template get_node<index>();
  }
  template <std::size_t node_index, std::size_t state_index>
  constexpr auto get_state() noexcept {
    return value.template get_state<node_index, state_index>();
  }
  template <std::size_t node_index, std::size_t state_index>
  constexpr auto get_state() const noexcept {
    return value.template get_state<node_index, state_index>();
  }

protected:
  // Keep the outer graph's indexed lookup overloads visible.
  using base::get_node;
  using base::get_state;
};

namespace detail {
struct edge {
  std::size_t from;
  std::size_t to;
};

template <std::size_t N> struct plan_result {
  std::array<std::size_t, N> order{};
  bool valid_indices = true;
  bool acyclic = true;
};

template <typename... Groups>
consteval auto make_edges(type_list<Groups...>) noexcept {
  constexpr auto edge_count = ((Groups::size() - 1) + ... + std::size_t(0));
  std::array<edge, edge_count> edges{};
  std::size_t offset = 0;
  [[maybe_unused]] auto add_group = [&]<std::size_t To, std::size_t... From>(
                                      std::index_sequence<To, From...>) {
    ((edges[offset++] = edge{From, To}), ...);
  };
  (add_group(Groups{}), ...);
  return edges;
}

// Compile-time Kahn traversal: always select the earliest declared READY node.
// Time O(N^2 + E), temporary storage O(N + E). Duplicate edges are harmless:
// each counted incoming edge is removed exactly once.
template <std::size_t N, std::size_t E>
consteval auto make_plan(const std::array<edge, E> &edges) noexcept {
  plan_result<N> result;
  for (const auto &e : edges) {
    if (e.from >= N || e.to >= N) {
      result.valid_indices = false;
      return result;
    }
  }

  std::array<std::size_t, N> indegree{};
  std::array<std::size_t, N> head{};
  std::array<std::size_t, E> next{};
  std::array<bool, N> done{};
  head.fill(E);
  for (std::size_t i = 0; i < E; ++i) {
    const auto &e = edges[i];
    ++indegree[e.to];
    next[i] = head[e.from];
    head[e.from] = i;
  }

  for (std::size_t k = 0; k < N; ++k) {
    std::size_t chosen = N;
    for (std::size_t i = 0; i < N; ++i) {
      if (!done[i] && indegree[i] == 0) {
        chosen = i;
        break;
      }
    }
    if (chosen == N) {
      result.acyclic = false;
      return result;
    }
    result.order[k] = chosen;
    done[chosen] = true;
    for (auto i = head[chosen]; i != E; i = next[i])
      --indegree[edges[i].to];
  }
  return result;
}

// reach[a][b]: b is a itself or depends on a, directly or transitively.
// Walks the order backwards so every successor is complete before use.
template <std::size_t N, std::size_t E>
consteval auto make_reach(
  const std::array<edge, E> &edges, const plan_result<N> &plan) noexcept {
  std::array<std::array<bool, N>, N> reach{};
  if (!plan.valid_indices || !plan.acyclic)
    return reach;
  for (std::size_t k = N; k-- > 0;) {
    const auto from = plan.order[k];
    reach[from][from] = true;
    for (const auto &e : edges)
      if (e.from == from)
        for (std::size_t i = 0; i < N; ++i)
          reach[from][i] = reach[from][i] || reach[e.to][i];
  }
  return reach;
}

} // namespace detail

// The executable graph. A plain graph is description and queries only.
template <class... Ts> struct dag : graph<dag_root, Ts...> {
  using base = graph<dag_root, Ts...>;

  template <typename... Args>
    requires(sizeof...(Args) == sizeof...(Ts) &&
      (std::is_same_v<std::remove_cvref_t<Args>, Ts> && ...))
  constexpr dag(Args &&...args)
      : base(dag_root{}, std::forward<Args>(args)...) {}

  template <class T> using apply = nested_dag<dag, T>;

private:
  using layers_type = typename base::base;

  static constexpr auto edges = detail::make_edges(base::get_connection());
  static constexpr auto plan = detail::make_plan<base::node_count>(edges);
  static constexpr auto reach = detail::make_reach(edges, plan);
  static_assert(plan.valid_indices, "dag: connection index out of range");
  static_assert(plan.acyclic, "dag: cyclic dependency");

  template <std::size_t... Is>
  static constexpr auto make_order(
    std::index_sequence<Is...>) -> std::index_sequence<plan.order[Is]...> {
    return {};
  }

public:
  using order_type =
    decltype(make_order(std::make_index_sequence<base::node_count>{}));
  static consteval order_type get_order() noexcept { return {}; }

  // True when To is From itself or depends on From, directly or transitively.
  static constexpr bool reaches(std::size_t from, std::size_t to) noexcept {
    return reach[from][to];
  }

  // Runs every node once, in order, in the env composed from es (e0 answers
  // first); returns the final env.
  template <typename... Es> constexpr auto execute(Es... es) {
    return run(this, sg::compose(std::move(es)...));
  }
  // The same for self, which may be a graph derived from this dag: its
  // layers and members are what the protocols see.
  template <typename Self, typename Env>
  static constexpr auto run(Self *self, Env env) {
    return fold(self, std::move(env), order_type{});
  }

  // Delivers tag to every node, in order, as
  // on_event(layers, std::index_sequence<I>{}, self, tag, args...).
  template <typename Tag, typename... Args>
  constexpr void emit(const Tag &tag, Args &...args) {
    deliver<all>(this, tag, order_type{}, args...);
  }
  // Like emit, restricted to From and the nodes that depend on it. A nested
  // dag that depends on From receives the event on all its nodes.
  template <std::size_t From, typename Tag, typename... Args>
  constexpr void emit_from(const Tag &tag, Args &...args) {
    static_assert(From < base::node_count, "dag: node index out of range");
    deliver<From>(this, tag, order_type{}, args...);
  }

protected:
  // One node, then its selected connection. A graph derived from dag that
  // runs its own fold (to act around every node) calls this per node.
  template <std::size_t I, typename Self, typename Env>
  static constexpr auto step(Self *self, Env env) {
    auto &layers = static_cast<layers_type &>(*self);
    auto after =
      sg::execute(layers, std::index_sequence<I>{}, self, std::move(env));
    return variants<I>(self, std::move(after),
      std::make_index_sequence<base::template get_connection_count<I>()>{});
  }

private:
  static constexpr std::size_t all = std::size_t(-1);

  template <typename Self, typename Env>
  static constexpr auto fold(Self *, Env env, std::index_sequence<>) {
    return env;
  }
  template <typename Self, typename Env, std::size_t I, std::size_t... Is>
  static constexpr auto fold(
    Self *self, Env env, std::index_sequence<I, Is...>) {
    return fold(self, step<I>(self, std::move(env)), std::index_sequence<Is...>{});
  }
  // The connection of node I that the env selects runs at <I, C>. The choice
  // is made at run time, so it may not change the env's type.
  template <std::size_t I, typename Self, typename Env, std::size_t... Cs>
  static constexpr Env variants(Self *self, Env env, std::index_sequence<Cs...>) {
    if constexpr (sizeof...(Cs) != 0 &&
                  answers<Env, std::index_sequence<I>, active_t>) {
      const std::size_t c = active(env, std::index_sequence<I>{});
      (variant<I, Cs>(self, c, env) || ...);
    }
    return env;
  }
  template <std::size_t I, std::size_t C, typename Self, typename Env>
  static constexpr bool variant(Self *self, std::size_t c, Env &env) {
    if (c != C)
      return false;
    auto &layers = static_cast<layers_type &>(*self);
    using R = decltype(sg::execute(
      layers, std::index_sequence<I, C>{}, self, std::move(env)));
    static_assert(std::is_same_v<R, Env>,
      "dag: a connection's execute may not change the env's type");
    env = sg::execute(layers, std::index_sequence<I, C>{}, self, std::move(env));
    return true;
  }

  template <std::size_t From, typename Self, typename Tag, std::size_t... Is,
    typename... Args>
  static constexpr void deliver(
    Self *self, const Tag &tag, std::index_sequence<Is...>, Args &...args) {
    auto &layers = static_cast<layers_type &>(*self);
    ((From == all || reach[From][Is]
         ? sg::on_event(layers, std::index_sequence<Is>{}, self, tag, args...)
         : void()),
      ...);
  }
};
template <class... Ts> dag(Ts &&...) -> dag<std::remove_cvref_t<Ts>...>;

} // namespace sg
