#pragma once

// Protocols a graph sends to its layers.
//
// A protocol is a CPO called on a chain of layers with the address it is
// for (std::index_sequence<node>, or <node, connection>) first:
//   protocol(layers, address, args...)
// It calls the member, layers.protocol(address, args...): overloads keyed
// by address coexist along the chain (each layer writes using T::protocol),
// the nearest layer at the address wins, and a layer goes down by calling
// the protocol on T. Otherwise a free function found by ADL; otherwise the
// protocol's default. Extending: inside, a state that forwards; outside, the
// free function. The root of a graph kind declares each name deleted, so
// using-declarations have something to name.
//
// Every layer's member for one protocol must have the same parameter list,
// e.g. execute(address, S *self, Env env) with env by value: a nearer
// layer's member hides a farther one at the same address only when they
// match; otherwise both stay visible and the call is ambiguous.

#include "env.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>

namespace sg {
namespace detail::protocol_cpo {
void execute() = delete;
void on_event() = delete;

template <typename L, typename A, typename S, typename Env>
concept execute_member =
  requires(L &l, A a, S *s, Env e) { l.execute(a, s, e); };
template <typename L, typename A, typename S, typename Env>
concept execute_adl = requires(L &l, A a, S *s, Env e) { execute(l, a, s, e); };

struct execute_t {
  // execute(layers, address, self, env) -> env for what runs after. A
  // layer's execute that returns nothing leaves the env as it was; a node
  // without execute does too.
  template <typename L, typename A, typename S, typename Env>
  constexpr auto operator()(L &layers, A a, S *self, Env env) const {
    if constexpr (execute_member<L, A, S, Env>) {
      if constexpr (std::is_void_v<decltype(layers.execute(a, self, env))>) {
        layers.execute(a, self, env);
        return env;
      } else {
        return layers.execute(a, self, std::move(env));
      }
    } else if constexpr (execute_adl<L, A, S, Env>) {
      if constexpr (std::is_void_v<decltype(execute(layers, a, self, env))>) {
        execute(layers, a, self, env);
        return env;
      } else {
        return execute(layers, a, self, std::move(env));
      }
    } else {
      return env;
    }
  }
};

template <typename L, typename A, typename S, typename Tag, typename... Args>
concept on_event_member = requires(L &l, A a, S *s, const Tag &t, Args &...xs) {
  l.on_event(a, s, t, xs...);
};
template <typename L, typename A, typename S, typename Tag, typename... Args>
concept on_event_adl = requires(L &l, A a, S *s, const Tag &t, Args &...xs) {
  on_event(l, a, s, t, xs...);
};

struct on_event_t {
  // on_event(layers, address, self, tag, args...). Default: ignored.
  template <typename L, typename A, typename S, typename Tag, typename... Args>
  constexpr void operator()(
    L &layers, A a, S *self, const Tag &tag, Args &...args) const {
    if constexpr (on_event_member<L, A, S, Tag, Args...>)
      layers.on_event(a, self, tag, args...);
    else if constexpr (on_event_adl<L, A, S, Tag, Args...>)
      on_event(layers, a, self, tag, args...);
  }
};
} // namespace detail::protocol_cpo

// The CPO types are public, so other code can name them.
using execute_t = detail::protocol_cpo::execute_t;
using on_event_t = detail::protocol_cpo::on_event_t;

// execute(layers, address, self, env): runs what is at address and returns
// the env for what runs after.
inline constexpr execute_t execute{};

// on_event(layers, address, self, tag, args...): delivers tag.
inline constexpr on_event_t on_event{};

} // namespace sg
