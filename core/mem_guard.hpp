// SPDX-License-Identifier: Apache-2.0
// MemGuard: watches the host's memory and stops inference before the box runs out (sw138).
//
// A thread polls the available memory and the memory pressure stall share
// (/proc/pressure/memory, "full avg10": the % of the last 10 s in which every task waited on
// memory). Available = MemAvailable (/proc/meminfo), or less when the process's cgroup (v2) or
// one above it has a memory.max: then memory.max - (memory.current - its file pages) where
// that is smaller (a systemd unit's MemoryMax, e.g. flashrt-server.service's 56G). The stall
// share is the largest of the system's and those cgroups' memory.pressure: systemd-oomd kills
// a whole cgroup (on cooper user@1000.service at full 50% over 20 s, which took the user
// manager down on 2026-09-27), so the hard stage must come first.
//
// Two stages. A memory condition counts when it holds on two polls in a row; a stall share
// condition when it has held for psi_hold_ms (soft) or psi_hard_hold_ms (hard), and never in the
// first psi_warmup_ms (avg10 still remembers the seconds before the process started, such as a
// previous engine giving back 38 GB: 12% at an fr_bench start, sw138).
//
//   soft (available < soft_gb, or full avg10 >= psi_soft): call the release callbacks, which
//       give back memory the engine can do without (the PLE table in RAM: reads go back to the
//       SSD). Once.
//   hard (available < hard_gb, or full avg10 >= psi_hard): the kill switch. stop_requested()
//       turns true, and the engine's next step throws (the engine exits with 75). If the
//       condition still holds grace_ms later (an idle engine never takes a step), the process
//       exits with code 75 so the memory comes back without anyone having to step in.
//
// Settings from the environment (from_env): FLASHRT_MEM_GUARD=0 turns it off;
// FLASHRT_MEM_SOFT_GB (4), FLASHRT_MEM_HARD_GB (1.5), FLASHRT_MEM_PSI_SOFT (20),
// FLASHRT_MEM_PSI_HARD (40), FLASHRT_MEM_PSI_HOLD_MS (5000), FLASHRT_MEM_PSI_HARD_HOLD_MS (3000),
// FLASHRT_MEM_PSI_WARMUP_MS (15000), FLASHRT_MEM_POLL_MS (250), FLASHRT_MEM_GRACE_MS (10000),
// FLASHRT_MEM_EXIT=0 (stop the steps but never exit). FLASHRT_MEM_MEMINFO and FLASHRT_MEM_PSI
// replace the /proc paths and FLASHRT_MEM_CGROUP the cgroup mount (empty: ignore cgroups);
// tests feed it made-up readings that way.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace flashrt {

struct MemGuardConfig {
    bool enabled = true;
    double soft_gb = 4.0, hard_gb = 1.5;
    double psi_soft = 20.0, psi_hard = 40.0;
    int psi_hold_ms = 5000, psi_hard_hold_ms = 3000, psi_warmup_ms = 15000;
    int poll_ms = 250;
    int grace_ms = 10000;
    bool exit_on_hard = true;
    std::string meminfo = "/proc/meminfo";
    std::string psi = "/proc/pressure/memory";
    std::string cgroup_root = "/sys/fs/cgroup";       // "" ignores cgroup limits
    std::string self_cgroup = "/proc/self/cgroup";

    static MemGuardConfig from_env();
};

// MemAvailable in bytes, or -1 if it cannot be read.
int64_t mem_available_bytes(const std::string& meminfo = "/proc/meminfo");
// The smallest headroom under a memory.max over the cgroup in `self_cgroup` ("0::/path") and its
// ancestors, or -1 when none has a limit (or cgroup v2 is not there).
int64_t cgroup_available_bytes(const std::string& cgroup_root, const std::string& self_cgroup);
// min(MemAvailable, cgroup headroom) per the config's paths; -1 if neither can be read.
int64_t available_bytes(const MemGuardConfig& cfg);
// "full avg10" from a PSI file, or -1 if it cannot be read (no PSI: the check is skipped).
double psi_full_avg10(const std::string& psi = "/proc/pressure/memory");
// The largest "full avg10" of memory.pressure over the cgroup and its ancestors, or -1.
double cgroup_psi_full_avg10(const std::string& cgroup_root, const std::string& self_cgroup);
// max(system PSI, cgroup PSI) per the config's paths; -1 if neither can be read.
double pressure_full_avg10(const MemGuardConfig& cfg);

class MemGuard {
public:
    explicit MemGuard(MemGuardConfig cfg);
    ~MemGuard();
    MemGuard(const MemGuard&) = delete;
    MemGuard& operator=(const MemGuard&) = delete;

    // Called on the guard thread at the soft stage; returns the bytes it gave back.
    void add_release(std::function<size_t()> release);
    bool stop_requested() const { return stop_.load(std::memory_order_acquire); }
    bool released() const { return released_.load(std::memory_order_acquire); }
    std::string reason() const;
    const MemGuardConfig& config() const { return cfg_; }

private:
    void run();

    MemGuardConfig cfg_;
    std::thread thread_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool quit_ = false;
    std::vector<std::function<size_t()>> release_;
    std::atomic<bool> stop_{false}, released_{false};
    std::string reason_;
};

}  // namespace flashrt
