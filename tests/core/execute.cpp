// Execution: a fold over the topological order that returns the env.
// A layer's execute(address, self, env) returns the env for what runs after;
// a connection selected by active runs after its node; envs are anything
// that answers query(address, tag).
#include <sg/core/dag.hpp>

#include <array>
#include <cassert>
#include <cstdio>
#include <string>
#include <type_traits>

std::string out;
struct x_t {};
struct log_t : sg::query_tag<log_t> {};
inline constexpr log_t log_to{};

// Writes its name and what it sees of x. Returns nothing: env unchanged.
template <char Name> struct show {
  template <typename T> struct apply : sg::node::apply<T, apply<T>> {
    using base = sg::node::apply<T, apply<T>>;
    template <typename... A>
    constexpr apply(show, A &&...r) : base{std::forward<A>(r)...} {}
    using T::execute;
    template <typename S, typename Env>
    void execute(typename base::address a, S *, Env env) {
      out += Name;
      if constexpr (sg::answers<Env, decltype(a), x_t>)
        out += std::to_string(sg::ask(env, a, x_t{}));
      out += ' ';
    }
  };
};
// Sets x for its node only: goes down with it, returns the env it got.
template <int V> struct scoped {
  template <typename T> struct apply : sg::state::apply<T, apply<T>> {
    using base = sg::state::apply<T, apply<T>>;
    template <typename... A>
    constexpr apply(scoped, A &&...r)
        : base{sg::state{}, std::forward<A>(r)...} {}
    using T::execute;
    template <typename S, typename Env>
    auto execute(typename base::address a, S *self, Env env) {
      sg::execute(static_cast<T &>(*this), a, self, sg::wrap(x_t{}, V, env));
      return env;
    }
  };
};
// Sets x for its node and everything after.
template <int V> struct flows {
  template <typename T> struct apply : sg::state::apply<T, apply<T>> {
    using base = sg::state::apply<T, apply<T>>;
    template <typename... A>
    constexpr apply(flows, A &&...r)
        : base{sg::state{}, std::forward<A>(r)...} {}
    using T::execute;
    template <typename S, typename Env>
    auto execute(typename base::address a, S *self, Env env) {
      return sg::execute(static_cast<T &>(*this), a, self,
        sg::wrap(x_t{}, V, std::move(env)));
    }
  };
};
// A connection state: runs only when its connection is selected.
template <char Name> struct note {
  template <typename T> struct apply : sg::state::apply<T, apply<T>> {
    using base = sg::state::apply<T, apply<T>>;
    template <typename... A>
    constexpr apply(note, A &&...r)
        : base{sg::state{}, std::forward<A>(r)...} {}
    using T::execute;
    template <typename S, typename Env>
    void execute(typename base::address, S *, Env) {
      out += std::string("v") + Name + ' ';
    }
  };
};
// One object that selects for every node, from a run-time table.
struct selection {
  std::array<std::size_t, 4> active{};
  template <std::size_t K>
  constexpr std::size_t query(std::index_sequence<K>, sg::active_t) const {
    return active[K];
  }
};
// Answers by a free function found by ADL.
namespace lib {
struct counter {
  int n;
};
template <std::size_t K>
constexpr int query(const counter &c, std::index_sequence<K>, x_t) {
  return c.n + int(K);
}
} // namespace lib

template <typename G> std::string trace(G &g, auto... es) {
  out.clear();
  g.execute(es...);
  return out;
}

int main() {
  using sg::connection;
  // Before and after a node.
  {
    sg::dag g{show<'a'>{}, scoped<1>{}, show<'b'>{}, connection.upper_to<0>()};
    assert(trace(g) == "a1 b ");
    static_assert(std::is_same_v<decltype(g.execute()), sg::empty_env>);
  }
  // Flowing to what runs after; added twice, the later one shadows.
  {
    sg::dag g{show<'a'>{}, flows<2>{}, show<'b'>{}, flows<3>{},
      connection.upper_to<0>(), show<'c'>{}, connection.upper_to<1>()};
    assert(trace(g) == "a2 b3 c3 ");
  }
  // Arguments are composed into the env, the first answering first; an env
  // may answer by ADL.
  {
    sg::dag g{show<'a'>{}, show<'b'>{}, connection.upper_to<0>()};
    assert(trace(g, sg::wrap(x_t{}, 7, sg::empty_env{})) == "a7 b7 ");
    assert(trace(g, lib::counter{10}) == "a10 b11 ");
    assert(trace(g, sg::wrap(std::index_sequence<1>{}, x_t{}, 5,
                      sg::empty_env{}),
             lib::counter{10}) == "a10 b5 ");
  }
  // Env pieces: tail and rebind.
  {
    auto e = sg::wrap(x_t{}, 1, sg::wrap(x_t{}, 2, sg::empty_env{}));
    assert(sg::ask(e, std::index_sequence<0>{}, x_t{}) == 1);
    assert(sg::ask(sg::tail(e), std::index_sequence<0>{}, x_t{}) == 2);
    auto r = sg::rebind(e, lib::counter{0});
    static_assert(!sg::answers<decltype(sg::tail(r)), std::index_sequence<0>,
                  log_t>);
    assert(sg::ask(r, std::index_sequence<0>{}, x_t{}) == 1);
  }
  // Variants: node 0 has two connections, each with a state.
  {
    sg::dag g{show<'a'>{}, connection.upper_to<>(), note<'0'>{},
      connection.upper_to<>(), note<'1'>{}};
    using a0 = std::index_sequence<0>;
    assert(trace(g, sg::wrap(a0{}, sg::active, std::size_t(1),
                      sg::empty_env{})) == "a v1 ");
    assert(trace(g) == "a ");  // nothing selected
    assert(trace(g, sg::wrap(a0{}, sg::active, std::size_t(2),
                      sg::empty_env{})) == "a ");  // out of range
    assert(trace(g, sg::wrap(std::index_sequence<3>{}, sg::active,
                      std::size_t(0), sg::empty_env{})) == "a ");  // another
    selection sel;
    assert(trace(g, sel) == "a v0 ");
    sel.active[0] = 1;
    assert(trace(g, sel) == "a v1 ");
  }
  // A nested dag runs in the env it is given and returns its last env, as
  // if its nodes were written in place.
  {
    sg::dag sub{show<'i'>{}, flows<5>{}, show<'j'>{}, connection.upper_to<0>()};
    sg::dag g{show<'a'>{}, flows<4>{}, std::move(sub), connection.upper_to<0>(),
      show<'b'>{}, connection.upper_to<1>()};
    assert(trace(g) == "a4 i5 j5 b5 ");
  }
  // A nested dag's addresses are its own: the outer selection (node 0 -> 1)
  // does not select for the inner node 0; a piece keyed by seq<outer,
  // inner> does. After it, the outer addresses answer again.
  {
    sg::dag sub{show<'i'>{}, connection.upper_to<>(), note<'0'>{},
      connection.upper_to<>(), note<'1'>{}};
    sg::dag g{show<'a'>{}, connection.upper_to<>(), note<'x'>{},
      connection.upper_to<>(), note<'y'>{}, std::move(sub),
      connection.upper_to<0>(), show<'b'>{}, connection.upper_to<1>()};
    selection sel;
    sel.active[0] = 1;
    assert(trace(g, sel) == "a vy i b ");
    using in0 = sg::seq<std::index_sequence<1>, std::index_sequence<0>>;
    assert(trace(g, sg::wrap(in0{}, sg::active, std::size_t(0),
                      sg::empty_env{}), sel) == "a vy i v0 b ");
    assert(trace(g, sg::wrap(std::index_sequence<2>{}, x_t{}, 9,
                      sg::empty_env{})) == "a i b9 ");
  }
  // The graph answers query(address, tag) like its layers, and upstream.
  {
    sg::dag g{sg::node{}, sg::node{}, connection.upper_to<0>(),
      connection.upper_to<>(), sg::node{}, connection.upper_to<0, 1>()};
    using G = decltype(g);
    static_assert(std::is_same_v<decltype(sg::upstream(g,
      std::index_sequence<2>{})), std::index_sequence<0, 1>>);
    static_assert(std::is_same_v<decltype(sg::upstream(g,
      std::index_sequence<1, 1>{})), std::index_sequence<>>);
    static_assert(sg::answers<G, std::index_sequence<1>, sg::upstream_t>);
  }
  std::printf("ok\n");
}
