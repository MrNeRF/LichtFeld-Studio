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
        std::lock_guard lock(mutex_);
        const auto idx = static_cast<size_t>(op);
        assert(idx < builtins_.size());

        const std::string id = to_string(op);

        if (active_modal_builtin_.load() == op) {
            if (active_modal_) {
                if (auto ctx = makeContext()) {
                    active_modal_->cancel(*ctx);
                }
                active_modal_.reset();
            }
            setActiveModalBuiltin(BuiltinOp::_Count);
        }

        builtins_[idx] = RegisteredOperator{};
        poll_cache_.erase(id);
    }

    void OperatorRegistry::unregisterOperator(const std::string& class_id) {
        std::lock_guard lock(mutex_);

        if (active_modal_id_ == class_id) {
            auto it = python_operators_.find(class_id);
            if (it != python_operators_.end() && it->second.cancel_fn) {
                it->second.cancel_fn();
            }
            active_modal_id_.clear();
        }

        python_operators_.erase(class_id);
        poll_cache_.erase(class_id);
    }

    void OperatorRegistry::unregisterAllPython() {
        std::lock_guard lock(mutex_);

        if (active_modal_ && active_modal_builtin_.load() == BuiltinOp::_Count) {
            if (auto ctx = makeContext()) {
                active_modal_->cancel(*ctx);
            }
            active_modal_.reset();
        }

        if (!active_modal_id_.empty()) {
            auto it = python_operators_.find(active_modal_id_);
            if (it != python_operators_.end() && it->second.cancel_fn) {
                it->second.cancel_fn();
            }
            active_modal_id_.clear();
        }

        python_operators_.clear();

        std::erase_if(poll_cache_, [this](const auto& pair) {
            auto builtin = builtin_op_from_string(pair.first);
            if (builtin.has_value()) {
                return !builtins_[static_cast<size_t>(*builtin)].is_registered;
            }
            return true;
        });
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

    bool OperatorRegistry::pollImpl(const RegisteredOperator& reg, const OperatorProperties* props) const {
        // A running instance can poll against session state rather than the idle cache.
        if (!props && active_modal_id_.empty() && active_modal_ &&
            reg.descriptor.builtin_id == active_modal_builtin_.load()) {
            auto ctx = makeContext();
            return ctx && active_modal_->poll(*ctx);
        }
        if (props != nullptr) {
            if (reg.poll_fn) {
                return reg.poll_fn();
            }

            if (reg.factory) {
                auto op = reg.factory();
                if (op) {
                    auto local_ctx = makeContext();
                    return local_ctx && op->poll(*local_ctx, props);
                }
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

        bool result = false;

        if (reg.poll_fn) {
            result = reg.poll_fn();
        } else if (reg.factory) {
            auto op = reg.factory();
            if (op) {
                auto local_ctx = makeContext();
                result = local_ctx && op->poll(*local_ctx, nullptr);
            }
        }

        poll_cache_[id] = {result, gen, has_sel, training, deps};
        return result;
    }

    bool OperatorRegistry::poll(BuiltinOp op) const {
        std::lock_guard lock(mutex_);
        const auto idx = static_cast<size_t>(op);
        assert(idx < builtins_.size());

        if (!builtins_[idx].is_registered) {
            return false;
        }
        return pollImpl(builtins_[idx]);
    }

    bool OperatorRegistry::poll(const std::string& class_id) const {
        std::lock_guard lock(mutex_);

        auto builtin = builtin_op_from_string(class_id);
        if (builtin.has_value()) {
            const auto idx = static_cast<size_t>(*builtin);
            if (!builtins_[idx].is_registered) {
                return false;
            }
            return pollImpl(builtins_[idx]);
        }

        const auto it = python_operators_.find(class_id);
        if (it == python_operators_.end()) {
            return false;
        }
        return pollImpl(it->second);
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
        const bool history_txn = requiresUndoTransaction(reg.descriptor);
        std::optional<TransactionGuard> transaction;
        if (history_txn) {
            transaction.emplace(historyLabel(reg.descriptor, id));
        }

        if (invoke_fn) {
            if (poll_fn && !poll_fn()) {
                return OperatorReturnValue::cancelled();
            }

            const OperatorResult result = [&]() {
                ScopedUnlock unlock(lock);
                return invoke_fn(props_ref);
            }();

            if (result == OperatorResult::RUNNING_MODAL && modal_fn) {
                if (!active_modal_id_.empty() && active_modal_id_ != id) {
                    LOG_WARN("Modal operator '{}' replacing active modal '{}'", id, active_modal_id_);
                } else if (active_modal_) {
                    LOG_WARN("Modal operator '{}' replacing active modal", id);
                }
                active_modal_id_ = id;
                modal_props_ = props_ref;
            }

            {
                ScopedUnlock unlock(lock);
                finalizeUndoTransaction(transaction ? &*transaction : nullptr,
                                        result,
                                        active_modal_has_undo_transaction_);
            }

            return {result, {}};
        }

        if (!reg.factory) {
            LOG_ERROR("Operator has no factory or invoke callback: {}", id);
            return OperatorReturnValue::cancelled();
        }

        auto op = reg.factory();
        if (!op) {
            LOG_ERROR("Failed to create operator: {}", id);
            return OperatorReturnValue::cancelled();
        }

        auto ctx = makeContext();
        if (!ctx) {
            LOG_ERROR("No scene manager for operator context");
            return OperatorReturnValue::cancelled();
        }

        if (!op->poll(*ctx, &props_ref)) {
            return OperatorReturnValue::cancelled();
        }

        const OperatorResult result = [&]() {
            ScopedUnlock unlock(lock);
            return op->invoke(*ctx, props_ref);
        }();

        if (result == OperatorResult::RUNNING_MODAL) {
            if (active_modal_) {
                LOG_WARN("Modal operator '{}' replacing active modal", id);
            } else if (!active_modal_id_.empty()) {
                LOG_WARN("Modal operator '{}' replacing active modal '{}'", id, active_modal_id_);
            }
            active_modal_ = std::move(op);
            modal_props_ = props_ref;
        }

        {
            ScopedUnlock unlock(lock);
            finalizeUndoTransaction(transaction ? &*transaction : nullptr,
                                    result,
                                    active_modal_has_undo_transaction_);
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
                if (result == OperatorResult::CANCELLED && cancel_fn && active_modal_id_ == modal_id) {
                    cancel_fn();
                }
                if (active_modal_id_ == modal_id) {
                    active_modal_id_.clear();
                }
            } else if (active_modal_id_ == modal_id) {
                modal_props_ = props;
            }

            const bool finalize_history = (result == OperatorResult::FINISHED || result == OperatorResult::CANCELLED) &&
                                          active_modal_has_undo_transaction_;
            if (finalize_history) {
                lock.unlock();
                finalizeUndoTransaction(true, result, active_modal_has_undo_transaction_);
                lock.lock();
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

        if (result == OperatorResult::RUNNING_MODAL || result == OperatorResult::PASS_THROUGH) {
            active_modal_ = std::move(op);
            modal_props_ = props;
        } else if (result == OperatorResult::CANCELLED) {
            op->cancel(*ctx);
            setActiveModalBuiltin(BuiltinOp::_Count);
        } else {
            setActiveModalBuiltin(BuiltinOp::_Count);
        }

        const bool finalize_history = (result == OperatorResult::FINISHED || result == OperatorResult::CANCELLED) &&
                                      active_modal_has_undo_transaction_;
        if (finalize_history) {
            lock.unlock();
            finalizeUndoTransaction(true, result, active_modal_has_undo_transaction_);
            lock.lock();
        }

        return result;
    }

    void OperatorRegistry::cancelModalOperator() {
        std::unique_lock lock(mutex_);

        if (!active_modal_id_.empty()) {
            auto it = python_operators_.find(active_modal_id_);
            if (it != python_operators_.end() && it->second.cancel_fn) {
                it->second.cancel_fn();
            }
            active_modal_id_.clear();
            const bool finalize_history = active_modal_has_undo_transaction_;
            lock.unlock();
            if (finalize_history) {
                finalizeUndoTransaction(true, OperatorResult::CANCELLED, active_modal_has_undo_transaction_);
            }
            return;
        }

        if (!active_modal_) {
            return;
        }

        if (auto ctx = makeContext()) {
            active_modal_->cancel(*ctx);
        }
        active_modal_.reset();
        setActiveModalBuiltin(BuiltinOp::_Count);
        const bool finalize_history = active_modal_has_undo_transaction_;
        lock.unlock();
        if (finalize_history) {
            finalizeUndoTransaction(true, OperatorResult::CANCELLED, active_modal_has_undo_transaction_);
        }
    }

    void OperatorRegistry::clear() {
        std::unique_lock lock(mutex_);

        if (!active_modal_id_.empty()) {
            auto it = python_operators_.find(active_modal_id_);
            if (it != python_operators_.end() && it->second.cancel_fn) {
                it->second.cancel_fn();
            }
            active_modal_id_.clear();
        }

        if (active_modal_) {
            if (auto ctx = makeContext()) {
                active_modal_->cancel(*ctx);
            }
            active_modal_.reset();
        }

        setActiveModalBuiltin(BuiltinOp::_Count);
        const bool finalize_history = active_modal_has_undo_transaction_;

        for (auto& reg : builtins_) {
            reg = RegisteredOperator{};
        }
        python_operators_.clear();
        poll_cache_.clear();
        scene_manager_ = nullptr;

        lock.unlock();
        if (finalize_history) {
            finalizeUndoTransaction(true, OperatorResult::CANCELLED, active_modal_has_undo_transaction_);
        }
    }

    std::optional<OperatorContext> OperatorRegistry::makeContext() const {
        if (!scene_manager_) {
            return std::nullopt;
        }
        return OperatorContext(*scene_manager_);
    }

} // namespace lfs::vis::op
