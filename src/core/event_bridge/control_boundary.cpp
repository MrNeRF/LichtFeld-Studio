/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "control_boundary.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <iterator>

namespace lfs::training {

    namespace {
        // Moves the entries that match out of `entries`, each part keeping its order.
        template <typename Entries, typename Matches>
        Entries take_matching(Entries& entries, Matches matches) {
            const auto first = std::stable_partition(entries.begin(), entries.end(),
                                                     [&](const auto& entry) { return !matches(entry); });
            Entries taken(std::make_move_iterator(first), std::make_move_iterator(entries.end()));
            entries.erase(first, entries.end());
            return taken;
        }

        // Runs taken callbacks in order; one that throws is logged and the rest still run.
        void run_pending(const auto& callbacks) {
            for (const auto& pending : callbacks) {
                try {
                    pending.cb(pending.ctx);
                } catch (...) {
                    spdlog::error("Hook callback threw");
                }
            }
        }
    } // namespace

    ControlBoundary& ControlBoundary::instance() {
        static ControlBoundary boundary;
        return boundary;
    }

    std::size_t ControlBoundary::register_callback(ControlHook hook, Callback cb) {
        if (!cb) {
            return 0;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        const auto id = next_id_.fetch_add(1, std::memory_order_relaxed);
        callbacks_[hook].push_back(Registration{.id = id, .cb = std::move(cb)});
        return id;
    }

    void ControlBoundary::unregister_callback(ControlHook hook, std::size_t handle) {
        if (handle == 0) {
            return;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = callbacks_.find(hook);
        if (it == callbacks_.end()) {
            return;
        }

        auto& vec = it->second;
        vec.erase(std::remove_if(vec.begin(), vec.end(),
                                 [&](const Registration& r) { return r.id == handle; }),
                  vec.end());
        pending_callbacks_.erase(
            std::remove_if(pending_callbacks_.begin(), pending_callbacks_.end(),
                           [&](const PendingCallback& pending) {
                               return pending.registration_id == handle;
                           }),
            pending_callbacks_.end());

        if (vec.empty()) {
            callbacks_.erase(it);
        }
    }

    void ControlBoundary::notify(ControlHook hook, const HookContext& ctx) {
        if (lfs::event::DetachedScope::active())
            return;
        // One lock, and no copy of a callback outside the queue: an unregister cannot slip in
        // between, and no callback, which may own a Python object, is dropped on the thread
        // that raised the hook, such as a project writer.
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = callbacks_.find(hook);
        if (it == callbacks_.end()) {
            return;
        }
        for (const auto& reg : it->second) {
            if (reg.cb) {
                pending_callbacks_.push_back(PendingCallback{hook, reg.id, reg.cb, ctx});
            }
        }
    }

    void ControlBoundary::drain_callbacks() {
        if (lfs::event::DetachedScope::active())
            return;
        std::vector<PendingCallback> local;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (pending_callbacks_.empty()) {
                return;
            }
            local.swap(pending_callbacks_);
        }

        run_pending(local);
    }

    void ControlBoundary::drain_callbacks(const std::initializer_list<ControlHook> hooks) {
        if (lfs::event::DetachedScope::active())
            return;
        std::vector<PendingCallback> due;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            due = take_matching(pending_callbacks_, [hooks](const PendingCallback& pending) {
                return std::ranges::find(hooks, pending.hook) != hooks.end();
            });
        }

        run_pending(due);
    }

    void ControlBoundary::discard_callbacks(const Trainer* const trainer) {
        std::vector<PendingCallback> discarded;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            discarded = take_matching(pending_callbacks_, [trainer](const PendingCallback& pending) {
                return pending.ctx.trainer == trainer;
            });
        }
        // Dropped here, with the lock let go: dropping a Python callback takes the GIL.
    }

    void ControlBoundary::clear_all() {
        std::lock_guard<std::mutex> lock(mutex_);
        callbacks_.clear();
        pending_callbacks_.clear();
    }

} // namespace lfs::training
