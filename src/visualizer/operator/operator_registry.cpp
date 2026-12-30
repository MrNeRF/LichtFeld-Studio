/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "operator_registry.hpp"
#include "control/command_api.hpp"
#include "core/event_bridge/command_center_bridge.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/logger.hpp"
#include "python/python_runtime.hpp"
#include "scene/scene_manager.hpp"
#include "visualizer/operation/undo_history.hpp"
#include <cassert>

namespace lfs::vis::op {

    namespace {

        class ScopedUnlock {
        public:
            explicit ScopedUnlock(std::unique_lock<std::mutex>& lock) : lock_(lock) {
                lock_.unlock();
            }

            ~ScopedUnlock() {
                lock_.lock();
            }

        private:
            std::unique_lock<std::mutex>& lock_;
        };

        [[nodiscard]] bool requiresUndoTransaction(const OperatorDescriptor& descriptor) {
            return hasFlag(descriptor.flags, OperatorFlags::UNDO) ||
                   hasFlag(descriptor.flags, OperatorFlags::UNDO_GROUPED);
        }

        [[nodiscard]] std::string historyLabel(const OperatorDescriptor& descriptor, const std::string& fallback_id) {
            if (!descriptor.label.empty()) {
                auto& localization = event::LocalizationManager::getInstance();
                return localization.hasKey(descriptor.label) ? localization.get(descriptor.label)
                                                             : descriptor.label;
            }
            return fallback_id;
        }

        void finalizeUndoTransaction(TransactionGuard* transaction,
                                     const OperatorResult result,
                                     bool& modal_transaction_active) {
            if (!transaction) {
                return;
            }

            if (result == OperatorResult::RUNNING_MODAL) {
                modal_transaction_active = true;
                transaction->release();
                return;
            }

            modal_transaction_active = false;
            if (result == OperatorResult::FINISHED) {
                transaction->commit();
            } else {
                transaction->rollback();
            }
        }

        void finalizeUndoTransaction(const bool active, const OperatorResult result, bool& modal_transaction_active) {
            if (!active) {
                return;
            }

            if (result == OperatorResult::RUNNING_MODAL) {
                modal_transaction_active = true;
                return;
            }

            modal_transaction_active = false;
            if (result == OperatorResult::FINISHED) {
                undoHistory().commitTransaction();
            } else {
                undoHistory().rollbackTransaction();
            }
        }

    } // namespace

    OperatorRegistry& OperatorRegistry::instance() {
        static OperatorRegistry registry;
        return registry;
    }

    void OperatorRegistry::registerOperator(BuiltinOp op, OperatorDescriptor desc, OperatorFactory factory) {
        std::lock_guard lock(mutex_);
        const auto idx = static_cast<size_t>(op);
        assert(idx < builtins_.size());

        desc.builtin_id = op;
        desc.source = OperatorSource::CPP;

        RegisteredOperator reg;
        reg.descriptor = std::move(desc);
        reg.factory = std::move(factory);
        reg.is_registered = true;
        builtins_[idx] = std::move(reg);
    }

    void OperatorRegistry::registerCallbackOperator(OperatorDescriptor desc, CallbackOperator callbacks) {
        std::lock_guard lock(mutex_);

        const std::string class_id = desc.python_class_id;
        desc.source = OperatorSource::PYTHON;

        RegisteredOperator reg;
        reg.descriptor = std::move(desc);
        reg.poll_fn = std::move(callbacks.poll);
        reg.invoke_fn = std::move(callbacks.invoke);
        reg.modal_fn = std::move(callbacks.modal);
        reg.cancel_fn = std::move(callbacks.cancel);
        reg.is_registered = true;
        python_operators_[class_id] = std::move(reg);
    }

    void OperatorRegistry::unregisterOperator(BuiltinOp op) {
        std::shared_ptr<Operator> cancelled_modal;
        std::optional<OperatorContext> modal_ctx;
        {
            std::lock_guard lock(mutex_);
            const auto idx = static_cast<size_t>(op);
            assert(idx < builtins_.size());

            const std::string id = to_string(op);

            if (active_modal_builtin_.load() == op) {
                if (active_modal_) {
                    if (scene_manager_) {
                        modal_ctx.emplace(*scene_manager_);
                    }
                    cancelled_modal = std::move(active_modal_);
                }
                setActiveModalBuiltin(BuiltinOp::_Count);
            }

            builtins_[idx] = RegisteredOperator{};
            poll_cache_.erase(id);
        }
        if (cancelled_modal && modal_ctx) {
            cancelled_modal->cancel(*modal_ctx);
        }
    }

    void OperatorRegistry::unregisterOperator(const std::string& class_id) {
        std::function<void()> cancel_fn;
        RegisteredOperator removed_reg;
        {
            std::lock_guard lock(mutex_);

            if (active_modal_id_ == class_id) {
                auto it = python_operators_.find(class_id);
                if (it != python_operators_.end() && it->second.cancel_fn) {
                    cancel_fn = it->second.cancel_fn;
                }
                active_modal_id_.clear();
            }

            if (auto it = python_operators_.find(class_id); it != python_operators_.end()) {
                removed_reg = std::move(it->second);
                python_operators_.erase(it);
            }
            poll_cache_.erase(class_id);
        }
        if (cancel_fn) {
            cancel_fn();
        }
    }

    void OperatorRegistry::unregisterAllPython() {
        std::shared_ptr<Operator> cancelled_modal;
        std::optional<OperatorContext> modal_ctx;
        std::function<void()> cancel_fn;
        std::unordered_map<std::string, RegisteredOperator> removed_ops;
        {
            std::lock_guard lock(mutex_);

            if (active_modal_ && active_modal_builtin_.load() == BuiltinOp::_Count) {
                if (scene_manager_) {
                    modal_ctx.emplace(*scene_manager_);
                }
                cancelled_modal = std::move(active_modal_);
            }

            if (!active_modal_id_.empty()) {
                auto it = python_operators_.find(active_modal_id_);
                if (it != python_operators_.end() && it->second.cancel_fn) {
                    cancel_fn = it->second.cancel_fn;
                }
                active_modal_id_.clear();
            }

            removed_ops.swap(python_operators_);

            std::erase_if(poll_cache_, [this](const auto& pair) {
                auto builtin = builtin_op_from_string(pair.first);
                if (builtin.has_value()) {
                    return !builtins_[static_cast<size_t>(*builtin)].is_registered;
                }
                return true;
            });
        }
        if (cancelled_modal && modal_ctx) {
            cancelled_modal->cancel(*modal_ctx);
        }
        if (cancel_fn) {
            cancel_fn();
        }
    }

    std::vector<const OperatorDescriptor*> OperatorRegistry::getAllOperators() const {
        std::lock_guard lock(mutex_);
        std::vector<const OperatorDescriptor*> result;

        for (const auto& reg : builtins_) {
            if (reg.is_registered && hasFlag(reg.descriptor.flags, OperatorFlags::REGISTER)) {
                result.push_back(&reg.descriptor);
            }
        }

        for (const auto& [id, reg] : python_operators_) {
            if (reg.is_registered && hasFlag(reg.descriptor.flags, OperatorFlags::REGISTER)) {
                result.push_back(&reg.descriptor);
            }
        }

        return result;
    }

    const OperatorDescriptor* OperatorRegistry::getDescriptor(BuiltinOp op) const {
        std::lock_guard lock(mutex_);
        const auto idx = static_cast<size_t>(op);
        assert(idx < builtins_.size());
        return builtins_[idx].is_registered ? &builtins_[idx].descriptor : nullptr;
    }

    const OperatorDescriptor* OperatorRegistry::getDescriptor(const std::string& class_id) const {
        std::lock_guard lock(mutex_);

        auto builtin = builtin_op_from_string(class_id);
        if (builtin.has_value()) {
            const auto idx = static_cast<size_t>(*builtin);
            return builtins_[idx].is_registered ? &builtins_[idx].descriptor : nullptr;
        }

        const auto it = python_operators_.find(class_id);
        return it != python_operators_.end() ? &it->second.descriptor : nullptr;
    }

    bool OperatorRegistry::pollImpl(std::unique_lock<std::mutex>& lock,
                                    const RegisteredOperator& reg,
                                    const OperatorProperties* props) const {
        // A running instance can poll against session state rather than the idle cache.
        if (!props && active_modal_id_.empty() && active_modal_ &&
            reg.descriptor.builtin_id == active_modal_builtin_.load()) {
            const auto modal = active_modal_;
            auto ctx = makeContext();
            ScopedUnlock unlock(lock);
            return ctx && modal->poll(*ctx);
        }
        if (props != nullptr) {
            const auto poll_fn = reg.poll_fn;
            const auto factory = reg.factory;
            if (poll_fn) {
                ScopedUnlock unlock(lock);
                return poll_fn();
            }

            if (factory) {
                auto local_ctx = makeContext();
                ScopedUnlock unlock(lock);
                auto op = factory();
                return op && local_ctx && op->poll(*local_ctx, props);
            }

            return false;
        }

        const uint64_t gen = python::get_scene_generation();
        const bool has_sel = scene_manager_ && scene_manager_->hasSelectedNode();
        const auto* cc = lfs::event::command_center();
        const bool training = cc ? cc->snapshot().is_running : false;

        const PollDependency deps = reg.descriptor.poll_deps;
        const std::string id = reg.descriptor.id();

        auto cache_it = poll_cache_.find(id);
        if (cache_it != poll_cache_.end()) {
            const auto& e = cache_it->second;
            bool valid = true;
            if ((deps & PollDependency::SCENE) != PollDependency::NONE) {
                valid &= (e.scene_generation == gen);
            }
            if ((deps & PollDependency::SELECTION) != PollDependency::NONE) {
                valid &= (e.has_selection == has_sel);
            }
            if ((deps & PollDependency::TRAINING) != PollDependency::NONE) {
                valid &= (e.is_training == training);
            }
            if (valid) {
                return e.result;
            }
        }

        const auto poll_fn = reg.poll_fn;
        const auto factory = reg.factory;
        auto local_ctx = (!poll_fn && factory) ? makeContext() : std::nullopt;
        bool result = false;

        {
            ScopedUnlock unlock(lock);
            if (poll_fn) {
                result = poll_fn();
            } else if (factory) {
                auto op = factory();
                if (op) {
                    result = local_ctx && op->poll(*local_ctx, nullptr);
                }
            }
        }

        poll_cache_[id] = {result, gen, has_sel, training, deps};
        return result;
    }

    bool OperatorRegistry::poll(BuiltinOp op) const {
        std::unique_lock lock(mutex_);
        const auto idx = static_cast<size_t>(op);
        assert(idx < builtins_.size());

        if (!builtins_[idx].is_registered) {
            return false;
        }
        return pollImpl(lock, builtins_[idx]);
    }

    bool OperatorRegistry::poll(const std::string& class_id) const {
        std::unique_lock lock(mutex_);

        auto builtin = builtin_op_from_string(class_id);
        if (builtin.has_value()) {
            const auto idx = static_cast<size_t>(*builtin);
            if (!builtins_[idx].is_registered) {
                return false;
            }
            return pollImpl(lock, builtins_[idx]);
        }

        const auto it = python_operators_.find(class_id);
        if (it == python_operators_.end()) {
            return false;
        }
        return pollImpl(lock, it->second);
    }

    void OperatorRegistry::invalidatePollCache(PollDependency changed) {
        std::lock_guard lock(mutex_);
        if (changed == PollDependency::ALL) {
            poll_cache_.clear();
            return;
        }

        std::erase_if(poll_cache_, [&](const auto& pair) {
            auto builtin = builtin_op_from_string(pair.first);
            PollDependency deps;
            if (builtin.has_value()) {
                const auto idx = static_cast<size_t>(*builtin);
                if (!builtins_[idx].is_registered)
                    return true;
                deps = builtins_[idx].descriptor.poll_deps;
            } else {
                auto it = python_operators_.find(pair.first);
                if (it == python_operators_.end())
                    return true;
                deps = it->second.descriptor.poll_deps;
            }
            return (deps & changed) != PollDependency::NONE;
        });
    }

    OperatorReturnValue OperatorRegistry::invokeImpl(std::unique_lock<std::mutex>& lock,
                                                     RegisteredOperator& reg, const std::string& id,
                                                     OperatorProperties* props) {
        OperatorProperties local_props;
        OperatorProperties& props_ref = props ? *props : local_props;

        const auto poll_fn = reg.poll_fn;
        const auto invoke_fn = reg.invoke_fn;
        const auto modal_fn = reg.modal_fn;
        const auto factory = reg.factory;
        const bool history_txn = requiresUndoTransaction(reg.descriptor);
        const std::string txn_label = history_txn ? historyLabel(reg.descriptor, id) : std::string{};

        // Never call into UndoHistory (playback_mutex_) or Python poll/invoke callbacks
        // while holding OperatorRegistry::mutex_ (ABBA with UndoHistory -> invalidatePollCache
        // and recursive reentrancy / GIL inversion). Keep TransactionGuard scoped strictly
        // inside ScopedUnlock so even an exception unwinds TransactionGuard BEFORE mutex_
        // is re-acquired.
        if (invoke_fn) {
            bool allowed = true;
            OperatorResult result = OperatorResult::CANCELLED;
            bool modal_transaction_started = false;
            {
                ScopedUnlock unlock(lock);
                std::optional<TransactionGuard> transaction;
                if (history_txn) {
                    transaction.emplace(txn_label);
                }
                if (poll_fn && !poll_fn()) {
                    allowed = false;
                } else {
                    result = invoke_fn(props_ref);
                    if (transaction) {
                        if (result == OperatorResult::RUNNING_MODAL) {
                            transaction->release();
                            modal_transaction_started = true;
                        } else if (result == OperatorResult::FINISHED) {
                            transaction->commit();
                        } else {
                            transaction->rollback();
                        }
                    }
                }
            }
            if (!allowed) {
                return OperatorReturnValue::cancelled();
            }

            if (result == OperatorResult::RUNNING_MODAL && modal_fn) {
                if (!active_modal_id_.empty() && active_modal_id_ != id) {
                    LOG_WARN("Modal operator '{}' replacing active modal '{}'", id, active_modal_id_);
                } else if (active_modal_) {
                    LOG_WARN("Modal operator '{}' replacing active modal", id);
                }
                active_modal_id_ = id;
                modal_props_ = props_ref;
            }
            if (history_txn) {
                active_modal_has_undo_transaction_ = modal_transaction_started;
            }

            return {result, {}};
        }

        if (!factory) {
            LOG_ERROR("Operator has no factory or invoke callback: {}", id);
            return OperatorReturnValue::cancelled();
        }

        auto ctx = makeContext();
        if (!ctx) {
            LOG_ERROR("No scene manager for operator context");
            return OperatorReturnValue::cancelled();
        }

        std::shared_ptr<Operator> op;
        bool allowed = true;
        OperatorResult result = OperatorResult::CANCELLED;
        bool modal_transaction_started = false;
        {
            ScopedUnlock unlock(lock);
            std::optional<TransactionGuard> transaction;
            if (history_txn) {
                transaction.emplace(txn_label);
            }
            op = factory();
            if (!op) {
                LOG_ERROR("Failed to create operator: {}", id);
                allowed = false;
            } else if (!op->poll(*ctx, &props_ref)) {
                allowed = false;
            } else {
                result = op->invoke(*ctx, props_ref);
                if (transaction) {
                    if (result == OperatorResult::RUNNING_MODAL) {
                        transaction->release();
                        modal_transaction_started = true;
                    } else if (result == OperatorResult::FINISHED) {
                        transaction->commit();
                    } else {
                        transaction->rollback();
                    }
                }
            }
        }
        if (!allowed) {
            return OperatorReturnValue::cancelled();
        }

        if (result == OperatorResult::RUNNING_MODAL) {
            if (active_modal_) {
                LOG_WARN("Modal operator '{}' replacing active modal", id);
            } else if (!active_modal_id_.empty()) {
                LOG_WARN("Modal operator '{}' replacing active modal '{}'", id, active_modal_id_);
            }
            active_modal_ = std::move(op);
            modal_props_ = props_ref;
        }
        if (history_txn) {
            active_modal_has_undo_transaction_ = modal_transaction_started;
        }

        return {result, {}};
    }

    OperatorReturnValue OperatorRegistry::invoke(BuiltinOp op, OperatorProperties* props) {
        std::unique_lock lock(mutex_);
        assert(!(active_modal_ && !active_modal_id_.empty() && active_modal_builtin_.load() == BuiltinOp::_Count) &&
               "Both modal types active simultaneously");

        const auto idx = static_cast<size_t>(op);
        assert(idx < builtins_.size());

        if (!builtins_[idx].is_registered) {
            LOG_WARN("Builtin operator not registered: {}", to_string(op));
            return OperatorReturnValue::cancelled();
        }

        auto result = invokeImpl(lock, builtins_[idx], to_string(op), props);

        if (result.status == OperatorResult::RUNNING_MODAL && active_modal_) {
            setActiveModalBuiltin(op);
            active_modal_id_.clear();
        }

        return result;
    }

    OperatorReturnValue OperatorRegistry::invoke(const std::string& class_id, OperatorProperties* props) {
        std::unique_lock lock(mutex_);
        assert(!(active_modal_ && !active_modal_id_.empty() && active_modal_builtin_.load() == BuiltinOp::_Count) &&
               "Both modal types active simultaneously");

        auto builtin = builtin_op_from_string(class_id);
        if (builtin.has_value()) {
            lock.unlock();
            return invoke(*builtin, props);
        }

        const auto it = python_operators_.find(class_id);
        if (it == python_operators_.end()) {
            LOG_WARN("Operator not found: {}", class_id);
            return OperatorReturnValue::cancelled();
        }

        return invokeImpl(lock, it->second, class_id, props);
    }

    void OperatorRegistry::setActiveModalBuiltin(BuiltinOp op) {
        active_modal_builtin_.store(op, std::memory_order_release);
        poll_cache_.erase(to_string(BuiltinOp::Undo));
        poll_cache_.erase(to_string(BuiltinOp::Redo));
    }

    bool OperatorRegistry::hasModalOperator() const {
        std::lock_guard lock(mutex_);
        return active_modal_ != nullptr || !active_modal_id_.empty();
    }

    ModalState OperatorRegistry::modalState() const {
        std::lock_guard lock(mutex_);
        if (active_modal_)
            return ModalState::ACTIVE_CPP;
        if (!active_modal_id_.empty())
            return ModalState::ACTIVE_PYTHON;
        return ModalState::IDLE;
    }

    std::shared_ptr<const Operator> OperatorRegistry::activeCppModal(const BuiltinOp op) const {
        std::scoped_lock lock(mutex_);
        return active_modal_builtin_.load(std::memory_order_acquire) == op ? active_modal_ : nullptr;
    }

    std::string OperatorRegistry::activeModalId() const {
        std::lock_guard lock(mutex_);
        if (!active_modal_id_.empty()) {
            return active_modal_id_;
        }
        if (active_modal_builtin_.load() != BuiltinOp::_Count) {
            const auto idx = static_cast<size_t>(active_modal_builtin_.load());
            if (idx < builtins_.size() && builtins_[idx].is_registered) {
                return builtins_[idx].descriptor.id();
            }
        }
        return {};
    }

    bool OperatorRegistry::canLockMutexForTest() const {
        if (!mutex_.try_lock()) {
            return false;
        }
        mutex_.unlock();
        return true;
    }

    OperatorResult OperatorRegistry::dispatchModalEvent(const ModalEvent& event) {
        std::unique_lock lock(mutex_);

        if (!active_modal_id_.empty()) {
            const std::string modal_id = active_modal_id_;
            auto it = python_operators_.find(modal_id);
            if (it == python_operators_.end() || !it->second.modal_fn) {
                active_modal_id_.clear();
                return OperatorResult::CANCELLED;
            }

            const auto modal_fn = it->second.modal_fn;
            const auto cancel_fn = it->second.cancel_fn;
            auto props = modal_props_;
            lock.unlock();

            const OperatorResult result = modal_fn(event, props);

            lock.lock();

            if (result == OperatorResult::FINISHED || result == OperatorResult::CANCELLED) {
                const bool should_cancel =
                    (result == OperatorResult::CANCELLED && cancel_fn && active_modal_id_ == modal_id);
                if (active_modal_id_ == modal_id) {
                    active_modal_id_.clear();
                }
                if (should_cancel) {
                    ScopedUnlock unlock(lock);
                    cancel_fn();
                }
            } else if (active_modal_id_ == modal_id) {
                modal_props_ = props;
            }

            const bool finalize_history = (result == OperatorResult::FINISHED || result == OperatorResult::CANCELLED) &&
                                          active_modal_has_undo_transaction_;
            if (finalize_history) {
                active_modal_has_undo_transaction_ = false;
                ScopedUnlock unlock(lock);
                bool unused_flag = true;
                finalizeUndoTransaction(true, result, unused_flag);
            }

            return result;
        }

        if (!active_modal_) {
            return OperatorResult::PASS_THROUGH;
        }

        auto ctx = makeContext();
        if (!ctx) {
            return OperatorResult::CANCELLED;
        }

        ctx->setModalEvent(event);

        auto op = std::move(active_modal_);
        auto props = modal_props_;
        lock.unlock();

        const OperatorResult result = op->modal(*ctx, props);

        lock.lock();

        bool should_cancel_builtin = false;
        if (result == OperatorResult::RUNNING_MODAL || result == OperatorResult::PASS_THROUGH) {
            active_modal_ = std::move(op);
            modal_props_ = props;
        } else if (result == OperatorResult::CANCELLED) {
            should_cancel_builtin = true;
            setActiveModalBuiltin(BuiltinOp::_Count);
        } else {
            setActiveModalBuiltin(BuiltinOp::_Count);
        }

        if (should_cancel_builtin) {
            ScopedUnlock unlock(lock);
            op->cancel(*ctx);
        }

        const bool finalize_history = (result == OperatorResult::FINISHED || result == OperatorResult::CANCELLED) &&
                                      active_modal_has_undo_transaction_;
        if (finalize_history) {
            active_modal_has_undo_transaction_ = false;
            ScopedUnlock unlock(lock);
            bool unused_flag = true;
            finalizeUndoTransaction(true, result, unused_flag);
        }

        return result;
    }

    void OperatorRegistry::cancelModalOperator() {
        std::unique_lock lock(mutex_);

        if (!active_modal_id_.empty()) {
            std::function<void()> cancel_fn;
            auto it = python_operators_.find(active_modal_id_);
            if (it != python_operators_.end() && it->second.cancel_fn) {
                cancel_fn = it->second.cancel_fn;
            }
            active_modal_id_.clear();
            const bool finalize_history = active_modal_has_undo_transaction_;
            active_modal_has_undo_transaction_ = false;
            lock.unlock();
            if (cancel_fn) {
                cancel_fn();
            }
            if (finalize_history) {
                bool unused_flag = true;
                finalizeUndoTransaction(true, OperatorResult::CANCELLED, unused_flag);
            }
            return;
        }

        if (!active_modal_) {
            return;
        }

        auto modal = std::move(active_modal_);
        auto ctx = makeContext();
        setActiveModalBuiltin(BuiltinOp::_Count);
        const bool finalize_history = active_modal_has_undo_transaction_;
        active_modal_has_undo_transaction_ = false;
        lock.unlock();
        if (ctx) {
            modal->cancel(*ctx);
        }
        if (finalize_history) {
            bool unused_flag = true;
            finalizeUndoTransaction(true, OperatorResult::CANCELLED, unused_flag);
        }
    }

    void OperatorRegistry::clear() {
        std::function<void()> cancel_fn;
        std::shared_ptr<Operator> cancelled_modal;
        std::optional<OperatorContext> modal_ctx;
        std::unordered_map<std::string, RegisteredOperator> removed_python_ops;
        bool finalize_history = false;
        {
            std::unique_lock lock(mutex_);

            if (!active_modal_id_.empty()) {
                auto it = python_operators_.find(active_modal_id_);
                if (it != python_operators_.end() && it->second.cancel_fn) {
                    cancel_fn = it->second.cancel_fn;
                }
                active_modal_id_.clear();
            }

            if (active_modal_) {
                if (scene_manager_) {
                    modal_ctx.emplace(*scene_manager_);
                }
                cancelled_modal = std::move(active_modal_);
            }

            setActiveModalBuiltin(BuiltinOp::_Count);
            finalize_history = active_modal_has_undo_transaction_;
            active_modal_has_undo_transaction_ = false;

            for (auto& reg : builtins_) {
                reg = RegisteredOperator{};
            }
            removed_python_ops.swap(python_operators_);
            poll_cache_.clear();
            scene_manager_ = nullptr;
        }
        if (cancel_fn) {
            cancel_fn();
        }
        if (cancelled_modal && modal_ctx) {
            cancelled_modal->cancel(*modal_ctx);
        }
        if (finalize_history) {
            bool unused_flag = true;
            finalizeUndoTransaction(true, OperatorResult::CANCELLED, unused_flag);
        }
    }

    std::optional<OperatorContext> OperatorRegistry::makeContext() const {
        if (!scene_manager_) {
            return std::nullopt;
        }
        return OperatorContext(*scene_manager_);
    }

} // namespace lfs::vis::op
