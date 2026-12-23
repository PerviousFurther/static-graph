// Mixins stacked by apply_each: each mixin is applied once per apply_each,
// after the mixins it inherits.
// Build: g++ -std=c++20 -I inc tests/core/mixin.cpp -o mixin
#include <sg/core/dag.hpp>
#include <cassert>
#include <cstdio>
#include <string_view>

struct init_t {};
struct expire_t {};
int pass_base_layers = 0;

struct pass_base {
  template <typename T> struct apply : T {
    template <class... A>
    apply(A &&...a) : T{std::forward<A>(a)...} { ++pass_base_layers; }
    int inits = 0;
    using T::on_event;
    template <typename S>
    void on_event(std::index_sequence<T::node_index>, S *, const init_t &) {
      ++inits;
    }
  };
};
// `inherit` is an alias, not a base or member: sized_pass{} stays an
// aggregate.
struct sized_pass {
  using inherit = sg::type_list<pass_base>;
  template <typename T> struct apply : T {
    using T::T;
    using T::on_event;
    int expired = 0;
    template <typename S>
    void on_event(std::index_sequence<T::node_index>, S *, const expire_t &) {
      ++expired;
    }
  };
};
struct named_pass {
  using inherit = sg::type_list<pass_base>;
  template <typename T> struct apply : T {
    using T::T;
    std::string_view label() { return this->get_this_node()->name; }
  };
};
struct framed {
  using inherit = sg::type_list<sized_pass, named_pass>;
  template <typename T> struct apply : T {
    using T::T;
    int frames = 0;
  };
};
// Fails to compile when applied twice: shows a skipped apply is never
// instantiated.
struct once {
  struct mark {};
  template <typename T> struct apply : T, mark {
    static_assert(!std::is_base_of_v<mark, T>, "applied twice");
  };
};

struct tag_state {
  int value;
  template <typename T> struct apply : sg::state::apply<T, apply<T>> {
    using base = typename sg::state::template apply<T, apply<T>>;
    int value;
    template <class... A>
    apply(tag_state s, A &&...a)
        : base{sg::state{}, std::forward<A>(a)...}, value(s.value) {}
  };
};

template <int Id, typename... Ms> struct pass {
  template <typename T>
  struct apply : sg::apply_each<sg::node::apply<T, apply<T>>, Ms...> {
    using base = sg::apply_each<sg::node::apply<T, apply<T>>, Ms...>;
    static constexpr const char *name = Id == 0 ? "a" : Id == 1 ? "b" : "c";
    template <class... A>
    apply(pass, A &&...a) : base{std::forward<A>(a)...} {}
  };
};

using N = sg::node::apply<sg::dag_root::apply<sg::detail::root>>;
template <typename L> using deps = typename L::dependencies;
// Diamond: pass_base is applied once.
static_assert(std::is_same_v<deps<sg::apply_each<N, sized_pass, named_pass>>,
  sg::type_list<pass_base, sized_pass, named_pass>>);
// Deeper: framed's mixins merge with those already applied.
static_assert(std::is_same_v<deps<sg::apply_each<N, named_pass, framed>>,
  sg::type_list<pass_base, named_pass, sized_pass, framed>>);
// One layer per mixin, nothing in between.
static_assert(std::is_same_v<
  sg::detail::apply_each_of<N, named_pass, framed, pass_base>::type,
  framed::apply<sized_pass::apply<named_pass::apply<pass_base::apply<N>>>>>);
// A mixin already applied is skipped without instantiating its apply.
struct uses_once {
  using inherit = sg::type_list<once>;
  template <typename T> struct apply : T {};
};
static_assert(std::is_same_v<deps<sg::apply_each<N, once, uses_once, once>>,
  sg::type_list<once, uses_once>>);
static_assert(std::is_aggregate_v<sized_pass> && std::is_aggregate_v<framed>);

int main() {

  sg::dag g{
    pass<0, sized_pass, named_pass>{}, tag_state{1}, tag_state{2},
    pass<1, sized_pass, named_pass>{}, sg::connection.upper_to<0>(),
    pass<2, named_pass, framed>{},     sg::connection.upper_to<1>(),
    sg::node{}, sg::node{}};
  assert(pass_base_layers == 3);             // one per node
  assert((g.get_state<0, 1>()->value == 2)); // equal state types both kept
  static_assert(decltype(g)::node_count == 5);
  g.emit(init_t{});
  g.emit_from<1>(expire_t{});
  assert(g.get_node<0>()->inits == 1 && g.get_node<2>()->inits == 1);
  assert(g.get_node<0>()->expired == 0 && g.get_node<1>()->expired == 1);
  assert(g.get_node<2>()->expired == 1 && g.get_node<2>()->frames == 0);
  assert(g.get_node<2>()->label() == "c");
  std::printf("ok\n");
}
