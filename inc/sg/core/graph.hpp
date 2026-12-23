#pragma once

#include "env.hpp"

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace sg {
template <typename... Ts> struct type_list {};

template <::std::size_t index, typename T> struct type_list_at {};
template <::std::size_t index> struct type_list_at<index, type_list<>> {};
template <::std::size_t index, typename T, typename... Ts>
  requires(index != 0u)
struct type_list_at<index, type_list<T, Ts...>>
    : type_list_at<index - 1u, type_list<Ts...>> {};
template <typename T, typename... Ts>
struct type_list_at<0u, type_list<T, Ts...>> {
  using type = T;
};

template <typename List> struct type_list_size;
template <typename... Ts>
struct type_list_size<type_list<Ts...>>
    : std::integral_constant<std::size_t, sizeof...(Ts)> {};

template <typename... Lists> struct type_list_cat {
  using type = type_list<>;
};
template <typename... Ts> struct type_list_cat<type_list<Ts...>> {
  using type = type_list<Ts...>;
};
template <typename... As, typename... Bs, typename... Rest>
struct type_list_cat<type_list<As...>, type_list<Bs...>, Rest...>
    : type_list_cat<type_list<As..., Bs...>, Rest...> {};

// Keeps the first occurrence of each type.
template <typename List, typename Out = type_list<>> struct type_list_unique {
  using type = Out;
};
template <typename T, typename... Ts, typename... Os>
struct type_list_unique<type_list<T, Ts...>, type_list<Os...>>
    : type_list_unique<type_list<Ts...>,
        std::conditional_t<(std::is_same_v<T, Os> || ...), type_list<Os...>,
          type_list<Os..., T>>> {};

template <template <typename...> class F, typename List> struct type_list_apply;
template <template <typename...> class F, typename... Ts>
struct type_list_apply<F, type_list<Ts...>> {
  using type = F<Ts...>;
};

// A descriptor whose apply<As...> is F<As..., Bs...>.
template <template <typename...> class F, typename... Bs>
struct type_bind_back {
  template <typename... As> using apply = F<As..., Bs...>;
};

// How descriptor D is applied on T: D::apply<T>, or D::apply<T, Self> when
// Self is given. apply_each and stack apply every descriptor through it, so
// a specialization changes how a kind of descriptor is applied everywhere
// (e.g. mounting states on every node of a kind, see mount).
template <typename D, typename T, typename Self = void> struct apply_of {
  using type = typename D::template apply<T, Self>;
};
template <typename D, typename T> struct apply_of<D, T, void> {
  using type = typename D::template apply<T>;
};

namespace detail {
template <typename X, typename List> struct type_list_contains;
template <typename X, typename... Ts>
struct type_list_contains<X, type_list<Ts...>>
    : std::bool_constant<(std::is_same_v<X, Ts> || ...)> {};

// Mixins a descriptor stacks on, declared as `using inherit = type_list<...>`
// so that they are known before any apply is instantiated.
template <typename D> struct inherit_of {
  using type = type_list<>;
};
template <typename D>
  requires requires { typename D::inherit; }
struct inherit_of<D> {
  using type = typename D::inherit;
};

// D's inherited mixins, depth first, then D itself. Path holds the mixins
// being expanded; meeting one again is a cycle.
template <typename D, typename Path,
  bool Cyclic = type_list_contains<D, Path>::value>
struct expand {
  static_assert(!Cyclic, "apply_each: cyclic inherit");
  using type = type_list<>;
};
template <typename List, typename Path> struct expand_list;
template <typename... Ds, typename Path>
struct expand_list<type_list<Ds...>, Path> {
  using type = typename type_list_cat<typename expand<Ds, Path>::type...>::type;
};
template <typename D, typename Path> struct expand<D, Path, false> {
  using type = typename type_list_cat<
    typename expand_list<typename inherit_of<D>::type,
      typename type_list_cat<Path, type_list<D>>::type>::type,
    type_list<D>>::type;
};

// Folds D::apply over an expanded list. Done lists the mixins applied so
// far; a mixin in Done is skipped and its apply never instantiated.
template <typename Base, typename Done, typename List> struct apply_list {
  using type = Base;
  using done = Done;
};
template <typename Base, typename Done, typename D, typename... Ds>
struct apply_list<Base, Done, type_list<D, Ds...>>
    : apply_list<Base, Done, type_list<Ds...>> {};
template <typename Base, typename... Done, typename D, typename... Ds>
  requires(!(std::is_same_v<D, Done> || ...))
struct apply_list<Base, type_list<Done...>, type_list<D, Ds...>>
    : apply_list<typename apply_of<D, Base>::type, type_list<Done..., D>,
        type_list<Ds...>> {};
template <typename Base, typename... Ds>
using apply_each_of = apply_list<Base, type_list<>,
  typename type_list_cat<typename expand<Ds, type_list<>>::type...>::type>;

// Stacks Ds::apply on Base in order, without expanding or skipping: a graph
// may repeat a node or state descriptor.
template <typename Base, typename... Ds> struct stack_of {
  using type = Base;
};
template <typename Base, typename D, typename... Ds>
struct stack_of<Base, D, Ds...>
    : stack_of<typename apply_of<D, Base>::type, Ds...> {};

// D's own apply with S's apply on it; built from D's descriptor alone (S is
// default-constructed).
template <typename D, typename B, typename S>
struct mounted : apply_of<S, B>::type {
  using base = typename apply_of<S, B>::type;
  template <typename... A>
  constexpr mounted(D d, A &&...rest)
      : base{S{}, std::move(d), std::forward<A>(rest)...} {}
};
template <typename D, typename B, typename... Ss> struct mount_of {
  using type = B;
};
template <typename D, typename B, typename S, typename... Ss>
struct mount_of<D, B, S, Ss...> : mount_of<D, mounted<D, B, S>, Ss...> {};
} // namespace detail

// Ds::apply stacked on Base in order, without expanding or skipping: a node
// may define its apply as stack<T, head, states...> to own private states.
template <typename Base, typename... Ds>
using stack = typename detail::stack_of<Base, Ds...>::type;

// D applied on T with states Ss mounted on it, in order, default-constructed;
// still built from D's descriptor alone. For apply_of specializations:
//   template <typename T> struct sg::apply_of<my_pass, T>
//       : sg::mount<my_pass, T, my_state> {};
template <typename D, typename T, typename... Ss>
struct mount : detail::mount_of<D, typename D::template apply<T>, Ss...> {};

// A descriptor that carries nothing, for a layer written as a class template
// F<T> (a node deriving node::apply<T, F<T>>, or a state deriving
// state::apply<T, F<T>>, inheriting its base's constructors): no struct
// around an apply. Ss are mounted on it in order, default-constructed, as
// with mount. The layer is built from the arguments after the descriptor.
//   template <typename T> struct my_pass : sg::node::apply<T, my_pass<T>> {
//     using sg::node::apply<T, my_pass<T>>::apply; ...
//   };
//   sg::dag g{sg::empty_descriptor<my_pass, my_state>{}, ...};
template <template <typename> class F, typename... Ss>
struct empty_descriptor {
  template <typename T> struct layer : F<T> {
    template <typename... A>
    constexpr layer(empty_descriptor, A &&...rest)
        : F<T>(std::forward<A>(rest)...) {}
  };
  template <typename T, typename = void>
  using apply = typename detail::mount_of<empty_descriptor, layer<T>, Ss...>::type;
};

// The same from a descriptor struct D (D::apply, through apply_of): carries
// D's value and mounts Ss on it, default-constructed. For descriptors
// empty_descriptor cannot name (class templates with non-type parameters,
// descriptors carrying data); apply_of stays the customization point.
//   sg::dag g{sg::struct_descriptor<item<1>, labeled<'a'>>{{4}}, ...};
template <typename D, typename... Ss> struct struct_descriptor {
  D d;
  template <typename T, typename = void>
  struct apply
      : detail::mount_of<D, typename apply_of<D, T>::type, Ss...>::type {
    using base = typename detail::mount_of<D, typename apply_of<D, T>::type,
      Ss...>::type;
    template <typename... A>
    constexpr apply(struct_descriptor s, A &&...rest)
        : base(std::move(s.d), std::forward<A>(rest)...) {}
  };
};

// Inherits Ds::apply stacked on Base in order: apply_each<B, X, Y> derives
// from Y::apply<X::apply<B>>. A mixin lists the mixins it needs in
// `using inherit = type_list<...>`; they are applied before it. Each mixin is
// applied once per apply_each, and `dependencies` lists the applied mixins in
// order.
template <typename Base, typename... Ds>
struct apply_each : detail::apply_each_of<Base, Ds...>::type {
  using detail::apply_each_of<Base, Ds...>::type::type;
  using dependencies = typename detail::apply_each_of<Base, Ds...>::done;
};

// ---- levels -----------------------------------------------------------------
// A layer opens a level, identified by a type: a non-template descriptor is
// its own identity; a family of descriptor templates uses the class it is
// nested in (connection_t), and a role several descriptors fill uses their
// common base. A level is found from any layer above it by its identity; the
// nearest opening wins. It stays open while every parent it was opened under
// is still the nearest one of its kind: a new node closes the states and
// connections of the previous one.
namespace detail {
template <typename P, std::size_t I> struct parent_at {};
template <typename... Ps> struct parents {};

template <typename L, typename Tag> consteval bool is_level_open();
template <typename L, typename... Ps, std::size_t... Is>
consteval bool parents_current(parents<parent_at<Ps, Is>...>) {
  return ((is_level_open<L, Ps>() &&
            L::level_index_of(std::type_identity<Ps>{}) == Is) &&
    ...);
}
template <typename L, typename Tag> consteval bool is_level_open() {
  if constexpr (requires { L::level_index_of(std::type_identity<Tag>{}); })
    return parents_current<L>(L::level_parents_of(std::type_identity<Tag>{}));
  else
    return false;
}
} // namespace detail

// Whether level Tag is open as layer L sees it.
template <typename L, typename Tag>
inline constexpr bool level_open = detail::is_level_open<L, Tag>();
// Index of the open level Tag as layer L sees it.
template <typename L, typename Tag>
  requires level_open<L, Tag>
inline constexpr std::size_t level_index =
  L::level_index_of(std::type_identity<Tag>{});

// at_level<Level>: names a level in a call, as in query(at_level<L>, q),
// without `.template` in dependent code.
template <typename Level>
inline constexpr std::type_identity<Level> at_level{};

namespace detail {
// The next index of Tag under Parents: one past the open one if it was opened
// under the same parents (the same container), else 0.
template <typename T, typename Tag, typename... Parents>
consteval std::size_t next_level_index() {
  if constexpr (level_open<T, Tag>) {
    using here = parents<parent_at<Parents, level_index<T, Parents>>...>;
    if constexpr (std::is_same_v<decltype(T::level_parents_of(
                                   std::type_identity<Tag>{})),
                    here>)
      return level_index<T, Tag> + 1;
    else
      return 0;
  } else {
    return 0;
  }
}
} // namespace detail

// Opens level Tag at index I on top of T. Every parent must be open; their
// indices are recorded, so reopening a parent closes this level.
template <typename T, typename Tag, std::size_t I, typename... Parents>
struct open_level : T {
  static_assert((level_open<T, Parents> && ...),
    "level: a parent level is not open here");

  template <typename... Args>
  constexpr open_level(Args &&...args) : T{std::forward<Args>(args)...} {}

  using T::level_index_of;
  using T::level_parents_of;
  static constexpr std::size_t level_index_of(
    std::type_identity<Tag>) noexcept {
    return I;
  }
  static constexpr auto level_parents_of(std::type_identity<Tag>) noexcept {
    return detail::parents<
      detail::parent_at<Parents, level_index<T, Parents>>...>{};
  }
};

struct node;
struct connection_t;
// level<Tag, Parents...>: a mixin for a node's apply that opens Tag at the
// node's index; Parents must be open above it. Apply it after the node layer.
template <typename Tag, typename... Parents> struct level {
  template <typename T>
  using apply = open_level<T, Tag, level_index<T, node>, Parents...>;
};

// Derived is optional: node{} remains a no-op node.
// Members a graph calls per node take the node's address,
// std::index_sequence<node_index>, first (a connection state's address is
// (node, connection number)). Every node in the chain then has its own overload, and a node without
// one has none: an earlier node's never matches its index.
// A custom node should use base node::apply<T, apply<T>> so get_node returns
// the concrete node layer.
struct node {
  template <typename T, typename Derived = void>
  struct apply
      : open_level<T, node, detail::next_level_index<T, node>()> {
    using self_type =
      std::conditional_t<std::is_void_v<Derived>, apply, Derived>;
    using level_base =
      open_level<T, node, detail::next_level_index<T, node>()>;

    template <typename... Args>
    constexpr apply(node, Args &&...args)
        : level_base{std::forward<Args>(args)...} {}
    template <typename... Args>
    constexpr apply(Args &&...args) : level_base{std::forward<Args>(args)...} {}

  protected:
    using T::get_node;

    // The node that owns the current layer: layers stacked above this node,
    // including its states and connections, reach the concrete node here.
    using this_node_type = self_type;
    constexpr self_type *get_this_node() noexcept {
      return static_cast<self_type *>(this);
    }
    constexpr const self_type *get_this_node() const noexcept {
      return static_cast<const self_type *>(this);
    }

    // Shorthand for level_index<..., node>: this node's index, and in the
    // layers above it the index of the node they belong to.
    static constexpr std::size_t node_index = level_index<level_base, node>;

    // Where this node's layers answer: query(address, q).
    using address = std::index_sequence<node_index>;

    constexpr self_type *get_node(address) noexcept {
      return static_cast<self_type*>(this); // MSVC have bug here when in consteval.
    }
    constexpr const self_type *get_node(address) const noexcept {
      return static_cast<const self_type*>(this); // MSVC have bug here when in consteval.
    }
  };
};

namespace detail {
// A connection layer: node From depends on every To. Its number counts From's
// connections so far, wherever they are declared. It opens a connection
// level under the node above, so the states after it belong to it until the
// next connection or node. The level index is the connection's ordinal in the
// whole graph, unique, so states are numbered per connection.
template <typename T> consteval std::size_t next_connection_ordinal() {
  if constexpr (requires { T::connection_ordinal; })
    return T::connection_ordinal + 1;
  else
    return 0;
}
template <typename T, typename Desc, std::size_t From, std::size_t... To>
struct connection_layer
    : open_level<T, connection_t, next_connection_ordinal<T>(), node> {
  using level_base =
    open_level<T, connection_t, next_connection_ordinal<T>(), node>;

  template <typename... Args>
  constexpr connection_layer(Desc, Args &&...args)
      : level_base{std::forward<Args>(args)...} {}

  // Public: next_connection_ordinal reads it from outside the class.
  static constexpr std::size_t connection_ordinal =
    next_connection_ordinal<T>();

protected:
  using T::get_connection_count;
  using T::get_connection_indices;

  // The node this connection belongs to, and its number among that node's.
  static constexpr std::size_t connection_source = From;
  static constexpr std::size_t connection_number =
    T::get_connection_count(std::index_sequence<From>{});

  // One group per connection: index_sequence<From, To...>.
  static constexpr auto get_connection() noexcept {
    return prepend(T::get_connection());
  }
  static constexpr std::size_t get_connection_count(
    std::index_sequence<From>) noexcept {
    return connection_number + 1;
  }
  static constexpr auto get_connection_indices(
    std::index_sequence<From, connection_number>) noexcept {
    return std::index_sequence<To...>{};
  }

private:
  template <typename... Qs>
  static constexpr auto prepend(type_list<Qs...>) noexcept {
    return type_list<std::index_sequence<From, To...>, Qs...>{};
  }
};
} // namespace detail

// connection: the family of connection descriptors. Its class is the level
// identity of every connection.
//   connection.upper_to<Is...>()       the node above depends on every Is
//   connection.from_to<F, Is...>()     node F depends on every Is, written
//                                      anywhere after F
// Forward references are allowed; dag checks the complete graph. An empty Is
// adds no dependencies. index_sequence overloads avoid `.template` in
// dependent code.
struct connection_t {
  template <std::size_t... To> struct upper {
    template <typename T, typename Self = void>
    struct apply
        : detail::connection_layer<T, upper, level_index<T, node>, To...> {
      using detail::connection_layer<T, upper, level_index<T, node>,
        To...>::connection_layer;
    };
  };
  template <std::size_t From, std::size_t... To> struct specified {
    template <typename T, typename Self = void>
    struct apply : detail::connection_layer<T, specified, From, To...> {
      static_assert(level_open<T, node>, "connection must follow a node");
      using detail::connection_layer<T, specified, From, To...>::connection_layer;
    };
  };

  template <std::size_t... To>
  static constexpr upper<To...> upper_to() noexcept {
    return {};
  }
  template <std::size_t... To>
  static constexpr upper<To...> upper_to(std::index_sequence<To...>) noexcept {
    return {};
  }
  template <std::size_t... To>
  constexpr upper<To...> operator()(std::index_sequence<To...>) const noexcept {
    return {};
  }
  template <std::size_t From, std::size_t... To>
  static constexpr specified<From, To...> from_to() noexcept {
    return {};
  }
  template <std::size_t From, std::size_t... To>
  static constexpr specified<From, To...> from_to(
    std::index_sequence<From>, std::index_sequence<To...>) noexcept {
    return {};
  }
};
inline constexpr connection_t connection{};

namespace detail {
template <typename T, typename Derived> struct node_state;
template <typename T, typename Derived> struct connection_state;
} // namespace detail

// A state belongs to the open connection if there is one, else to the node;
// it is numbered within whichever it belongs to. Custom states derive from
// state::apply<T, apply<T>>.
struct state {
  template <typename T, typename Derived = void>
  using apply = std::conditional_t<level_open<T, connection_t>,
    detail::connection_state<T, Derived>, detail::node_state<T, Derived>>;
};

namespace detail {
// A state before the current node's first connection belongs to the node and
// is passed to its execute.
template <typename T, typename Derived>
struct node_state
    : open_level<T, state, next_level_index<T, state, node>(), node> {
  using self_type =
    std::conditional_t<std::is_void_v<Derived>, node_state, Derived>;
  using level_base =
    open_level<T, state, next_level_index<T, state, node>(), node>;

  template <typename... Args>
  constexpr node_state(state, Args &&...args)
      : level_base{std::forward<Args>(args)...} {}
  template <typename... Args>
  constexpr node_state(Args &&...args)
      : level_base{std::forward<Args>(args)...} {}

protected:
  static_assert(level_open<T, node>, "state must follow a node");

  using T::get_state;
  using T::get_state_count;

  static constexpr std::size_t state_index = level_index<level_base, state>;

  // Answers as its node: query(address, q).
  using address = std::index_sequence<T::node_index>;

  static constexpr std::size_t get_state_count(address) noexcept {
    return state_index + 1;
  }

  constexpr self_type *get_state(
    std::index_sequence<T::node_index, state_index>) noexcept {
    return static_cast<self_type *>(
      this); // MSVC have bug here when in consteval.
  }
  constexpr self_type const *get_state(
    std::index_sequence<T::node_index, state_index>) const noexcept {
    return static_cast<self_type const *>(
      this); // MSVC have bug here when in consteval.
  }
};

// A state after a connection belongs to that connection, found as
// (connection_source, connection_number). It supplies indexing and lookup
// only; behavior belongs to custom states.
template <typename T, typename Derived>
struct connection_state
    : open_level<T, state, next_level_index<T, state, connection_t>(),
        connection_t> {
  using self_type =
    std::conditional_t<std::is_void_v<Derived>, connection_state, Derived>;
  using level_base = open_level<T, state,
    next_level_index<T, state, connection_t>(), connection_t>;

  template <typename... Args>
  constexpr connection_state(state, Args &&...args)
      : level_base{std::forward<Args>(args)...} {}
  template <typename... Args>
  constexpr connection_state(Args &&...args)
      : level_base{std::forward<Args>(args)...} {}

protected:
  using T::get_connection_state;
  using T::get_connection_state_count;

  static constexpr std::size_t connection_state_index =
    level_index<level_base, state>;

  // Answers as its connection, not as the node: query(address, q) with
  // address = (node, connection number). A node query never reaches it, so
  // variants do not leak into the node or hide each other; they are asked
  // by connection (graph::query<N, C>).
  using address =
    std::index_sequence<T::connection_source, T::connection_number>;

  static constexpr std::size_t get_connection_state_count(address) noexcept {
    return connection_state_index + 1;
  }

  constexpr self_type *get_connection_state(std::index_sequence<
    T::connection_source, T::connection_number, connection_state_index>)
    noexcept {
    return static_cast<self_type *>(this);
  }
  constexpr const self_type *get_connection_state(std::index_sequence<
    T::connection_source, T::connection_number, connection_state_index>)
    const noexcept {
    return static_cast<const self_type *>(this);
  }
};
} // namespace detail

namespace detail {
// Bottom of every graph: lookups that reach it are out of range, and a query
// no state of the node answers is not answered.
struct root {
  constexpr root() = default;

  void get_node(...) const = delete;
  void get_state(...) const = delete;
  void get_connection_state(...) const = delete;
  void query(...) const = delete;
  static void level_index_of(...) = delete;
  static void level_parents_of(...) = delete;

  template <std::size_t N>
  static constexpr std::size_t get_state_count(
    std::index_sequence<N>) noexcept {
    return 0;
  }
  static constexpr auto get_connection() noexcept { return type_list<>(); }
  static void get_connection_indices(...) = delete;

  template <std::size_t N>
  static constexpr std::size_t get_connection_count(
    std::index_sequence<N>) noexcept {
    return 0;
  }

  template <std::size_t N, std::size_t C>
  static constexpr std::size_t get_connection_state_count(
    std::index_sequence<N, C>) noexcept {
    return 0;
  }
};
template <std::size_t N, std::size_t... Is>
constexpr std::index_sequence<(N - 1 - Is)...> reverse_indices(
  std::index_sequence<Is...>) {
  return {};
};
template <std::size_t N>
using make_reverse_index_sequence =
  decltype(reverse_indices<N>(std::make_index_sequence<N>{}));

} // namespace detail

// upstream(g, std::index_sequence<K>{}): the nodes node K depends on, over
// all its connections, as std::index_sequence. With <K, C>: those of
// connection C. Answered by any graph, at compile time.
struct upstream_t : query_tag<upstream_t> {};
inline constexpr upstream_t upstream{};

namespace detail {
template <typename G, std::size_t K, std::size_t C, std::size_t... Ds,
  std::size_t... Ns>
constexpr auto upstream_from(
  std::index_sequence<Ds...>, std::index_sequence<Ns...>);
template <typename G, std::size_t K, std::size_t C = 0, std::size_t... Ds>
constexpr auto upstream_of(std::index_sequence<Ds...> = {}) {
  if constexpr (C == G::template get_connection_count<K>())
    return std::index_sequence<Ds...>{};
  else
    return upstream_from<G, K, C>(std::index_sequence<Ds...>{},
      G::template get_connection_indices<K, C>());
}
template <typename G, std::size_t K, std::size_t C, std::size_t... Ds,
  std::size_t... Ns>
constexpr auto upstream_from(
  std::index_sequence<Ds...>, std::index_sequence<Ns...>) {
  return upstream_of<G, K, C + 1>(std::index_sequence<Ds..., Ns...>{});
}

// The layer at node N's position in graph G (see graph::position). Outside G,
// so it is only instantiated once G is complete.
template <typename G, std::size_t N> struct position_of {
  using type = std::remove_cvref_t<
    decltype(*std::declval<const G &>().template position<N>())>;
};
} // namespace detail

// The first descriptor is applied first, so it is the innermost base; the
// constructor receives the outermost descriptor's argument first.
// Nodes and states in series, without connections: what node and state
// need (positions, levels, lookup by address). A graph is a series whose
// connections give it order; a linear structure (e.g. objects made one
// after another) can be a series. Its layers are constructed from the top:
// series<A, B>{b, a} (graph reverses its arguments for you).
template <typename... Ts> using series = stack<detail::root, Ts...>;

template <typename... Ts> struct graph : stack<detail::root, Ts...> {
  using base = stack<detail::root, Ts...>;

private:
  template <std::size_t... Is, typename Tuple>
  constexpr graph(std::index_sequence<Is...>, Tuple &&tuple)
      : base{std::get<Is>(std::forward<Tuple>(tuple))...} {}

public:
  static constexpr std::size_t node_count = []() constexpr {
    if constexpr (requires { base::node_index; })
      return base::node_index + 1;
    else
      return std::size_t(0);
  }();

  template <typename... Args>
    requires(sizeof...(Args) == sizeof...(Ts) &&
      (std::is_same_v<std::remove_cvref_t<Args>, Ts> && ...))
  constexpr graph(Args &&...args)
      : graph(detail::make_reverse_index_sequence<sizeof...(Args)>{},
          std::forward_as_tuple(std::forward<Args>(args)...)) {}

  template <std::size_t I> constexpr auto get_node() noexcept {
    static_assert(
      requires { base::get_node(std::index_sequence<I>{}); },
      "graph: node index out of range");
    return base::get_node(std::index_sequence<I>{});
  }
  template <std::size_t I> constexpr auto get_node() const noexcept {
    static_assert(
      requires { base::get_node(std::index_sequence<I>{}); },
      "graph: node index out of range");
    return base::get_node(std::index_sequence<I>{});
  }

  template <std::size_t N, std::size_t S> constexpr auto get_state() noexcept {
    static_assert(
      requires {
        base::get_state(std::index_sequence<N, S>{});
      }, "graph: state index out of range");
    return base::get_state(std::index_sequence<N, S>{});
  }
  template <std::size_t N, std::size_t S>
  constexpr auto get_state() const noexcept {
    static_assert(
      requires {
        base::get_state(std::index_sequence<N, S>{});
      }, "graph: state index out of range");
    return base::get_state(std::index_sequence<N, S>{});
  }

  template <std::size_t N>
  static constexpr std::size_t get_state_count() noexcept {
    static_assert(N < node_count, "graph: node index out of range");
    return base::get_state_count(std::index_sequence<N>{});
  }

private:
  // Node N's last state layer, or the node itself when it has no states.
  template <std::size_t N> constexpr auto position() const noexcept {
    if constexpr (get_state_count<N>() == 0)
      return get_node<N>();
    else
      return get_state<N, get_state_count<N>() - 1>();
  }
  template <typename G, std::size_t N> friend struct detail::position_of;
  template <std::size_t N>
  using position_type = typename detail::position_of<graph, N>::type;

public:
  // Every query is asked at an address: layers answer query(address, q),
  // address being std::index_sequence<K> for node K and its states, and
  // std::index_sequence<K, C> for the states of K's connection C. The nearest
  // layer at that address wins.
  //   query<N>(q)                  asks node N
  //   query<N, C>(q)               asks connection C of node N (a variant)
  //   query<N, Level>(q)           asks the nearest open Level that node N's
  //   query<N>(at_level<Level>, q) position sees: its node's index
  template <std::size_t N, typename Q>
    requires requires(const base &b, Q q) { b.query(std::index_sequence<N>{}, q); }
  constexpr decltype(auto) query(Q q) const {
    return base::query(std::index_sequence<N>{}, q);
  }
  template <std::size_t N, std::size_t C, typename Q>
    requires requires(const base &b, Q q) {
      b.query(std::index_sequence<N, C>{}, q);
    }
  constexpr decltype(auto) query(Q q) const {
    return base::query(std::index_sequence<N, C>{}, q);
  }
  template <std::size_t N, typename Level, typename Q>
    requires(level_open<position_type<N>, Level> &&
      requires(const base &b, Q q) {
        b.query(std::index_sequence<level_index<position_type<N>, Level>>{}, q);
      })
  constexpr decltype(auto) query(Q q) const {
    return base::query(
      std::index_sequence<level_index<position_type<N>, Level>>{}, q);
  }
  template <std::size_t N, typename Level, typename Q>
    requires requires(const graph &g, Q q) {
      g.template query<N, Level>(q);
    }
  constexpr decltype(auto) query(std::type_identity<Level>, Q q) const {
    return query<N, Level>(q);
  }
  // query(<N>, at_level<Level>, q): the same as query<N>(at_level<Level>,
  // q) in the form every env answers, so a node can ask its graph and then
  // its env the same question (a nested graph's env answers it for the
  // levels its node sees).
  template <std::size_t N, typename Level, typename Q>
    requires requires(const graph &g, Q q) { g.template query<N, Level>(q); }
  constexpr decltype(auto) query(
    std::index_sequence<N>, std::type_identity<Level>, Q q) const {
    return query<N, Level>(q);
  }
  // query(address, q, args...): the graph answers like its layers, so it is
  // an env too (sg::ask(g, address, q, args...)).
  template <std::size_t... A, typename Q, typename... Args>
    requires requires(const base &b, Q q, const Args &...args) {
      b.query(std::index_sequence<A...>{}, q, args...);
    }
  constexpr decltype(auto) query(
    std::index_sequence<A...> a, Q q, const Args &...args) const {
    return base::query(a, q, args...);
  }
  // What the graph itself answers about a node, at compile time.
  template <std::size_t K>
  static constexpr auto query(std::index_sequence<K>, upstream_t) noexcept {
    return detail::upstream_of<graph, K>();
  }
  template <std::size_t K, std::size_t C>
  static constexpr auto query(
    std::index_sequence<K, C>, upstream_t) noexcept {
    return get_connection_indices<K, C>();
  }

  static constexpr auto get_connection() noexcept {
    return base::get_connection();
  }

  template <std::size_t N>
  static constexpr std::size_t get_connection_count() noexcept {
    static_assert(N < node_count, "graph: node index out of range");
    return base::get_connection_count(std::index_sequence<N>{});
  }

  template <std::size_t N, std::size_t C>
  static constexpr auto get_connection_indices() noexcept {
    static_assert(
      C < get_connection_count<N>(), "graph: connection index out of range");
    return base::get_connection_indices(
      std::index_sequence<N, C>{});
  }

  template <std::size_t N, std::size_t C>
  static constexpr std::size_t get_connection_state_count() noexcept {
    static_assert(
      C < get_connection_count<N>(), "graph: connection index out of range");
    return base::get_connection_state_count(
      std::index_sequence<N, C>{});
  }

  template <std::size_t N, std::size_t C, std::size_t S>
  constexpr auto get_connection_state() noexcept {
    static_assert(S < get_connection_state_count<N, C>(),
      "graph: connection state index out of range");
    return base::get_connection_state(
      std::index_sequence<N, C, S>{});
  }
  template <std::size_t N, std::size_t C, std::size_t S>
  constexpr auto get_connection_state() const noexcept {
    static_assert(S < get_connection_state_count<N, C>(),
      "graph: connection state index out of range");
    return base::get_connection_state(
      std::index_sequence<N, C, S>{});
  }

  // The connections of node N are alternatives; active selects one at run
  // time. Calls f(std::integral_constant<std::size_t, C>, states) with the
  // std::tuple of references to connection C's states, and returns true. An
  // active out of range calls nothing and returns false.
  template <std::size_t N, typename F>
  constexpr bool visit_connection(std::size_t active, F &&f) {
    return visit_connection_impl<N>(*this, active, f,
      std::make_index_sequence<get_connection_count<N>()>{});
  }
  template <std::size_t N, typename F>
  constexpr bool visit_connection(std::size_t active, F &&f) const {
    return visit_connection_impl<N>(*this, active, f,
      std::make_index_sequence<get_connection_count<N>()>{});
  }

private:
  template <std::size_t N, typename Self, typename F, std::size_t... Cs>
  static constexpr bool visit_connection_impl(
    Self &self, std::size_t active, F &f, std::index_sequence<Cs...>) {
    return ((active == Cs &&
              (f(std::integral_constant<std::size_t, Cs>{},
                 tie_connection_states<N, Cs>(self,
                   std::make_index_sequence<
                     get_connection_state_count<N, Cs>()>{})),
                true)) ||
      ...);
  }
  template <std::size_t N, std::size_t C, typename Self, std::size_t... Ss>
  static constexpr auto tie_connection_states(
    Self &self, std::index_sequence<Ss...>) noexcept {
    return std::tie(*self.template get_connection_state<N, C, Ss>()...);
  }
};
template <typename... Ts> graph(Ts &&...) -> graph<std::remove_cvref_t<Ts>...>;

} // namespace sg
