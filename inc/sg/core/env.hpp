#pragma once

// Asking, and envs.
//
// One protocol for asking: query(address, tag, args...). A graph's layers
// answer it (see graph.hpp), and so does an env. An env is not a type: any
// object that answers query(address, tag), as a member or as a free function
// found by ADL, is one. A tag fixes the arguments it takes (most take none).
// The pieces below are conveniences, not requirements.

#include <cstddef>
#include <type_traits>
#include <utility>

namespace sg {

namespace detail::ask_cpo {
void query() = delete; // stops ordinary lookup, so ADL finds the user's
template <typename X, typename A, typename Q, typename... Args>
concept member = requires(const X &x, A a, Q q, const Args &...args) {
  x.query(a, q, args...);
};
template <typename X, typename A, typename Q, typename... Args>
concept adl = requires(const X &x, A a, Q q, const Args &...args) {
  query(x, a, q, args...);
};

struct ask_t {
  template <typename X, typename A, typename Q, typename... Args>
    requires(member<X, A, Q, Args...> || adl<X, A, Q, Args...>)
  constexpr decltype(auto) operator()(
    const X &x, A a, Q q, const Args &...args) const {
    if constexpr (member<X, A, Q, Args...>)
      return x.query(a, q, args...);
    else
      return query(x, a, q, args...);
  }
};
} // namespace detail::ask_cpo

// ask(x, address, tag, args...): x.query(address, tag, args...), else
// query(x, address, tag, args...) found by ADL.
inline constexpr detail::ask_cpo::ask_t ask{};

// x answers tag (with args) at address.
template <typename X, typename A, typename Q, typename... Args>
concept answers = requires(const X &x, A a, Q q, const Args &...args) {
  sg::ask(x, a, q, args...);
};

// Base of a tag that is its own CPO: tag(x, address) is ask(x, address, tag).
//   struct upstream_t : sg::query_tag<upstream_t> {};
//   inline constexpr upstream_t upstream{};
template <typename Tag> struct query_tag {
  template <typename X, typename A, typename... Args>
    requires answers<X, A, Tag, Args...>
  constexpr decltype(auto) operator()(
    const X &x, A a, const Args &...args) const {
    return sg::ask(x, a, static_cast<const Tag &>(*this), args...);
  }
};

// ---- env pieces --------------------------------------------------------------

// Answers nothing.
struct empty_env {};

// An address every prop<anywhere, ...> matches.
struct anywhere {};

// One value for Tag, at one address (std::index_sequence<...>) or anywhere.
template <typename At, typename Tag, typename V> struct prop {
  V value;
  template <typename A>
    requires(std::is_same_v<At, anywhere> || std::is_same_v<At, A>)
  constexpr const V &query(A, Tag) const noexcept {
    return value;
  }
};

// Two envs as one: head answers first, then up. Held by value: an env is
// returned along an execution and outlives the call that made it.
template <typename Head, typename Up> struct composed {
  Head head;
  Up up;
  template <typename A, typename Q, typename... Args>
    requires(answers<Head, A, Q, Args...> || answers<Up, A, Q, Args...>)
  constexpr decltype(auto) query(A a, Q q, const Args &...args) const {
    if constexpr (answers<Head, A, Q, Args...>)
      return sg::ask(head, a, q, args...);
    else
      return sg::ask(up, a, q, args...);
  }
};

// push(e, env): e answers before env.
template <typename E, typename Env>
constexpr composed<E, Env> push(E e, Env env) {
  return {std::move(e), std::move(env)};
}
// The env below the head.
template <typename Head, typename Up>
constexpr const Up &tail(const composed<Head, Up> &e) noexcept {
  return e.up;
}
// The same head on another env.
template <typename Head, typename Up, typename Env>
constexpr composed<Head, Env> rebind(composed<Head, Up> e, Env env) {
  return {std::move(e.head), std::move(env)};
}
// wrap(tag, v, env): v answers tag at any address. wrap(address, tag, v,
// env): only at that address (std::index_sequence or seq).
template <typename Tag, typename V, typename Env>
constexpr auto wrap(Tag, V v, Env env) {
  return sg::push(prop<anywhere, Tag, V>{std::move(v)}, std::move(env));
}
template <std::size_t... K, typename Tag, typename V, typename Env>
constexpr auto wrap(std::index_sequence<K...>, Tag, V v, Env env) {
  return sg::push(
    prop<std::index_sequence<K...>, Tag, V>{std::move(v)}, std::move(env));
}
// ---- nested graphs -----------------------------------------------------------

// seq<Outer, Inner>: the address of node Inner of a graph nested at node
// Outer (both addresses; deeper nesting nests seq in Inner). An env piece
// keyed by std::index_sequence<K> does not match it, so what answers for the
// outer graph's node K does not answer for the nested graph's node K.
template <typename Outer, typename Inner> struct seq {};
template <typename Outer, typename Inner, typename Tag, typename V,
  typename Env>
constexpr auto wrap(seq<Outer, Inner>, Tag, V v, Env env) {
  return sg::push(prop<seq<Outer, Inner>, Tag, V>{std::move(v)}, std::move(env));
}

// compose(e0, e1, ...): e0 answers first.
constexpr empty_env compose() noexcept { return {}; }
template <typename E, typename... Es> constexpr auto compose(E e, Es... es) {
  return sg::push(std::move(e), sg::compose(std::move(es)...));
}

} // namespace sg
