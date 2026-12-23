#pragma once

// sg::gfx: graphics on top of core, independent of any graphics API.
//
// device and queue are nodes that open levels (see sg::level): later nodes
// ask them with query(sg::at_level<device_t>, tag). They reference a user
// implementation, which supplies operations as member or free functions; the
// CPOs below find either.
//
//   sg::dag g{
//     gfx::device(dev), gfx::bind<buf_a>(a),           // device level
//     gfx::queue(q),    sg::connection.upper_to<0>(),  // queue level
//     fill_pass{},      sg::connection.upper_to<1>(),
//     copy_pass{},      sg::connection.upper_to<2>()};
//   gfx::execute(g);
//
// A pass declares accesses(address, self) and records with
// record(address, cmd, self), address being std::index_sequence<its node>
// and self the graph: the pass asks it, e.g.
// self.template query<node_index>(sg::at_level<device_t>, tag). Barriers are
// derived: within a queue scope, between passes in execution order. An
// access must be reachable along connections from the previous write of the
// same resource.

#include "../core/dag.hpp"

#include <cassert>
#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef SG_GFX_ASSERT
#define SG_GFX_ASSERT(cond, msg) assert((cond) && (msg))
#endif

namespace sg::gfx {

// Query tags, answered at device, queue and index source nodes.
struct get_device_t {};
struct get_queue_t {};
struct get_index_t {};       // current index of the nearest index source
struct get_index_count_t {}; // its number of slots

enum class access_mode { read, write };

template <typename Resource, typename Usage> struct access {
  Resource resource;
  Usage usage;
  access_mode mode;
};

template <typename Resource, typename Usage> struct transition {
  Resource resource;
  Usage src;
  Usage dst;
};

// Operations on user types. Each tries the member first, then a free
// function found by ADL.
namespace detail::cpo {
void create() = delete;
void destroy() = delete;
void merge() = delete;
void barrier() = delete;
void begin() = delete;
void submit() = delete;

// create(dev, desc) -> resource
struct create_t {
  template <typename D, typename Desc>
  constexpr decltype(auto) operator()(D &d, const Desc &desc) const {
    if constexpr (requires { d.create(desc); })
      return d.create(desc);
    else
      return create(d, desc);
  }
};
// destroy(dev, resource)
struct destroy_t {
  template <typename D, typename R>
  constexpr void operator()(D &d, const R &r) const {
    if constexpr (requires { d.destroy(r); })
      d.destroy(r);
    else
      destroy(d, r);
  }
};
// merge(a, b) -> optional<usage>: one usage covering two reads, or nullopt
// when one barrier cannot cover both (e.g. different image layouts).
struct merge_t {
  template <typename U>
  constexpr std::optional<U> operator()(const U &a, const U &b) const {
    if constexpr (requires { a.merge(b); })
      return a.merge(b);
    else
      return merge(a, b);
  }
};
// barrier(cmd, transitions)
struct barrier_t {
  template <typename C, typename R, typename U>
  constexpr void operator()(
    C &cmd, std::span<const transition<R, U>> ts) const {
    if constexpr (requires { cmd.barrier(ts); })
      cmd.barrier(ts);
    else
      barrier(cmd, ts);
  }
};
// begin(queue) -> command buffer ready for recording
struct begin_t {
  template <typename Q> constexpr decltype(auto) operator()(Q &q) const {
    if constexpr (requires { q.begin(); })
      return q.begin();
    else
      return begin(q);
  }
};
// submit(queue, cmd): ends and submits what begin returned.
struct submit_t {
  template <typename Q, typename C>
  constexpr void operator()(Q &q, C &cmd) const {
    if constexpr (requires { q.submit(cmd); })
      q.submit(cmd);
    else
      submit(q, cmd);
  }
};
} // namespace detail::cpo

inline namespace cpo {
inline constexpr detail::cpo::create_t create{};
inline constexpr detail::cpo::destroy_t destroy{};
inline constexpr detail::cpo::merge_t merge{};
inline constexpr detail::cpo::barrier_t barrier{};
inline constexpr detail::cpo::begin_t begin{};
inline constexpr detail::cpo::submit_t submit{};
} // namespace cpo

// Pass protocols, sent to node I: the node's member. The address keeps a
// node from answering for another (a later node inherits an earlier one's
// members).
struct accesses_t {
  template <typename Node, std::size_t I, typename G>
    requires requires(Node &n, std::index_sequence<I> a, const G &g) {
      n.accesses(a, g);
    }
  constexpr decltype(auto) operator()(
    Node &node, std::index_sequence<I> a, const G &self) const {
    return node.accesses(a, self);
  }
};
struct record_t {
  template <typename Node, std::size_t I, typename Cmd, typename G>
    requires requires(Node &n, std::index_sequence<I> a, Cmd &cmd,
      const G &g) { n.record(a, cmd, g); }
  constexpr void operator()(
    Node &node, std::index_sequence<I> a, Cmd &cmd, const G &self) const {
    node.record(a, cmd, self);
  }
};
// accesses(node, address, self): the pass's accesses, a range of
// access<R, U>.
inline constexpr accesses_t accesses{};
// record(node, address, cmd, self): records the pass into cmd.
inline constexpr record_t record{};

namespace detail {
// Last known use of each resource, across passes and queue scopes.
template <typename R, typename U> class tracker {
public:
  static constexpr std::size_t no_node = std::size_t(-1);

  // A new execution: usages carry over (they are the source of the next
  // barrier), writers do not, since submission order already orders the
  // previous execution's writes before this one.
  void begin_execution() {
    for (entry &e : entries_)
      e.writer = no_node;
  }

  // Returns the node of the previous write (no_node if none), and appends a
  // transition when the access needs a barrier.
  std::size_t use(const access<R, U> &a, std::size_t node,
    std::vector<transition<R, U>> &out) {
    auto it = find(a.resource);
    if (it == entries_.end()) {
      entries_.push_back({a.resource, U{}, false, no_node});
      it = entries_.end() - 1;
    }
    const std::size_t writer = it->writer;
    const bool write = a.mode == access_mode::write;
    if (!it->written && !write) {
      if (auto m = gfx::merge(it->usage, a.usage)) {
        it->usage = *m;
        return writer;
      }
    }
    out.push_back({a.resource, it->usage, a.usage});
    it->usage = a.usage;
    it->written = write;
    if (write)
      it->writer = node;
    return writer;
  }

private:
  struct entry {
    R resource;
    U usage;
    bool written; // last access was a write
    std::size_t writer;
  };
  auto find(const R &r) {
    auto it = entries_.begin();
    while (it != entries_.end() && !(it->resource == r))
      ++it;
    return it;
  }
  std::vector<entry> entries_;
};

struct get_tracker_t {};

// The device seen by G's last node.
template <typename G, typename Device>
using device_of = std::remove_cvref_t<decltype(std::declval<const G &>()
    .template query<G::node_count - 1, Device>(get_device_t{}))>;
} // namespace detail

// device(impl): a node that opens the device_t level. Nodes that see it ask
// it with query(sg::at_level<device_t>, tag): get_device_t gives impl, and
// states written after it (bind) answer there too. Impl declares
// resource_type, usage_type and command_type, and supports create/destroy.
struct device_t {
  template <typename Impl> struct of {
    Impl &impl;
    template <typename T>
    struct apply : sg::level<device_t>::apply<sg::node::apply<T, apply<T>>> {
      using base = sg::level<device_t>::apply<sg::node::apply<T, apply<T>>>;
      using tracker_type = detail::tracker<typename Impl::resource_type,
        typename Impl::usage_type>;
      Impl *impl;
      mutable tracker_type tracker;

      template <typename... A>
      constexpr apply(of d, A &&...rest)
          : base{std::forward<A>(rest)...}, impl(&d.impl) {}

      using T::query;
      constexpr Impl &query(
        typename base::address, get_device_t) const noexcept {
        return *impl;
      }
      constexpr tracker_type &query(typename base::address,
        detail::get_tracker_t) const noexcept {
        return tracker;
      }
    };
  };
  template <typename Impl> constexpr of<Impl> operator()(Impl &impl) const {
    return {impl};
  }
};
inline constexpr device_t device{};

// queue(impl): a node that opens the queue_t level under a device. Passes
// after it record into command buffers from impl (begin/submit); its commands
// are submitted at the next queue node or at the end of the graph.
struct queue_t {
  template <typename Impl> struct of {
    Impl &impl;
    template <typename T>
    struct apply
        : sg::level<queue_t, device_t>::apply<sg::node::apply<T, apply<T>>> {
      using base =
        sg::level<queue_t, device_t>::apply<sg::node::apply<T, apply<T>>>;
      Impl *impl;

      template <typename... A>
      constexpr apply(of q, A &&...rest)
          : base{std::forward<A>(rest)...}, impl(&q.impl) {}

      using T::query;
      constexpr Impl &query(
        typename base::address, get_queue_t) const noexcept {
        return *impl;
      }
      // Marks node_index as opening a queue scope for gfx::execute.
      constexpr Impl &queue_scope(
        typename base::address) const noexcept {
        return *impl;
      }
    };
  };
  template <typename Impl> constexpr of<Impl> operator()(Impl &impl) const {
    return {impl};
  }
};
inline constexpr queue_t queue{};

// Base of nodes that are index sources (a swapchain, a frame ring): it is
// their level, under a device. index_source::apply<T, Self> answers
// get_index_t and get_index_count_t there from Self's current_index() and
// index_count().
struct index_source {
  template <typename T, typename Self>
  struct apply
      : sg::level<index_source, device_t>::apply<sg::node::apply<T, Self>> {
    using base =
      sg::level<index_source, device_t>::apply<sg::node::apply<T, Self>>;
    using base::base;

    using T::query;
    constexpr std::size_t query(
      typename base::address, get_index_t) const {
      return static_cast<const Self &>(*this).current_index();
    }
    constexpr std::size_t query(
      typename base::address, get_index_count_t) const {
      return static_cast<const Self &>(*this).index_count();
    }
  };
};

// resource<Tag>{r}: a state; answers query(Tag{}) with r at the node it is
// written after, e.g. ctx.query(sg::at_level<device_t>, Tag{}) after a device.
template <typename Tag, typename R> struct resource {
  R value;
  template <typename T> struct apply : sg::state::apply<T, apply<T>> {
    using base = sg::state::apply<T, apply<T>>;
    R value;
    template <typename... A>
    constexpr apply(resource r, A &&...rest)
        : base{sg::state{}, std::forward<A>(rest)...}, value(r.value) {}

    using T::query;
    constexpr const R &query(
      typename base::address, Tag) const noexcept {
      return value;
    }
  };
};
template <typename Tag, typename R> constexpr resource<Tag, R> bind(R r) {
  return {r};
}

namespace detail {
template <typename G> struct run {
  using device_type = device_of<G, device_t>;
  using R = typename device_type::resource_type;
  using U = typename device_type::usage_type;
  using C = typename device_type::command_type;

  G &g;
  tracker<R, U> &track;
  std::optional<C> cmd;
  std::function<void()> flush;
  std::vector<transition<R, U>> ts;

  template <std::size_t... Is> void nodes(std::index_sequence<Is...>) {
    (node<Is>(), ...);
  }
  template <std::size_t I> void node() {
    constexpr std::index_sequence<I> a{};
    auto &n = *g.template get_node<I>();
    if constexpr (requires { n.queue_scope(a); }) {
      if (flush)
        flush();
      auto &q = n.queue_scope(a);
      cmd.emplace(gfx::begin(q));
      flush = [&q, this] {
        gfx::submit(q, *cmd);
        cmd.reset();
      };
    }
    if constexpr (requires { gfx::record(n, a, *cmd, g); }) {
      SG_GFX_ASSERT(cmd, "gfx: pass outside any queue scope");
      if constexpr (requires { gfx::accesses(n, a, g); }) {
        ts.clear();
        for (const access<R, U> &x : gfx::accesses(n, a, g)) {
          const std::size_t writer = track.use(x, I, ts);
          SG_GFX_ASSERT(writer == track.no_node || G::reaches(writer, I),
            "gfx: access not ordered after the previous write");
        }
        if (!ts.empty())
          gfx::barrier(*cmd, std::span<const transition<R, U>>(ts));
      }
      gfx::record(n, a, *cmd, g);
    }
  }
};
} // namespace detail

// Records and submits graph g once, in execution order. Uses the device seen
// by the last node.
template <typename G> void execute(G &g) {
  auto &track =
    g.template query<G::node_count - 1, device_t>(detail::get_tracker_t{});
  track.begin_execution();
  detail::run<G> r{g, track, {}, {}, {}};
  r.nodes(typename G::order_type{});
  if (r.flush)
    r.flush();
}

} // namespace sg::gfx
