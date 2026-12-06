// SPDX-License-Identifier: Apache-2.0
#include "core/mem_guard.hpp"

#include "core/platform.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

namespace flashrt {

namespace {
double env_num(const char* name, double def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    return end && end != v ? d : def;
}
std::string env_str(const char* name, const std::string& def) {
    const char* v = std::getenv(name);
    return v && *v ? std::string(v) : def;
}
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
}  // namespace

MemGuardConfig MemGuardConfig::from_env() {
    MemGuardConfig c;
    c.enabled = env_num("FLASHRT_MEM_GUARD", 1) != 0;
    c.soft_gb = env_num("FLASHRT_MEM_SOFT_GB", c.soft_gb);
    c.hard_gb = env_num("FLASHRT_MEM_HARD_GB", c.hard_gb);
    c.psi_soft = env_num("FLASHRT_MEM_PSI_SOFT", c.psi_soft);
    c.psi_hard = env_num("FLASHRT_MEM_PSI_HARD", c.psi_hard);
    c.psi_hold_ms = int(env_num("FLASHRT_MEM_PSI_HOLD_MS", c.psi_hold_ms));
    c.psi_hard_hold_ms = int(env_num("FLASHRT_MEM_PSI_HARD_HOLD_MS", c.psi_hard_hold_ms));
    c.psi_warmup_ms = int(env_num("FLASHRT_MEM_PSI_WARMUP_MS", c.psi_warmup_ms));
    c.poll_ms = int(env_num("FLASHRT_MEM_POLL_MS", c.poll_ms));
    c.grace_ms = int(env_num("FLASHRT_MEM_GRACE_MS", c.grace_ms));
    c.exit_on_hard = env_num("FLASHRT_MEM_EXIT", 1) != 0;
    c.meminfo = env_str("FLASHRT_MEM_MEMINFO", c.meminfo);
    c.psi = env_str("FLASHRT_MEM_PSI", c.psi);
    if (const char* v = std::getenv("FLASHRT_MEM_CGROUP")) c.cgroup_root = v;
    if (c.poll_ms < 10) c.poll_ms = 10;
    return c;
}

int64_t mem_available_bytes(const std::string& meminfo) {
    std::ifstream f(meminfo);
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream is(line.substr(13));
            int64_t kb = -1;
            if (is >> kb) return kb * 1024;
        }
    return -1;
}

namespace {
int64_t read_i64(const std::string& path) {   // a number, or -1 ("max", missing)
    std::ifstream f(path);
    std::string w;
    if (!(f >> w) || w == "max") return -1;
    char* end = nullptr;
    const long long v = std::strtoll(w.c_str(), &end, 10);
    return end && *end == 0 ? int64_t(v) : -1;
}
int64_t file_pages(const std::string& stat) {
    std::ifstream f(stat);
    std::string key;
    int64_t v = 0, sum = 0;
    while (f >> key >> v)
        if (key == "active_file" || key == "inactive_file") sum += v;
    return sum;
}
}  // namespace

// the process's cgroup v2 directory and its ancestors, leaf first (none without cgroup v2)
std::vector<std::string> cgroup_dirs(const std::string& cgroup_root, const std::string& self_cgroup) {
    std::vector<std::string> dirs;
    if (cgroup_root.empty()) return dirs;
    std::ifstream f(self_cgroup);
    std::string line, path;
    while (std::getline(f, line))
        if (line.rfind("0::", 0) == 0) path = line.substr(3);
    if (path.empty()) return dirs;
    for (;;) {
        dirs.push_back(cgroup_root + (path == "/" ? "" : path));
        if (path == "/") break;
        const size_t k = path.rfind('/');
        path = k == 0 || k == std::string::npos ? "/" : path.substr(0, k);
    }
    return dirs;
}

int64_t cgroup_available_bytes(const std::string& cgroup_root, const std::string& self_cgroup) {
    int64_t best = -1;
    for (const std::string& dir : cgroup_dirs(cgroup_root, self_cgroup)) {
        const int64_t max = read_i64(dir + "/memory.max");
        const int64_t cur = read_i64(dir + "/memory.current");
        if (max >= 0 && cur >= 0) {
            const int64_t used = std::max<int64_t>(0, cur - file_pages(dir + "/memory.stat"));
            const int64_t head = std::max<int64_t>(0, max - used);
            best = best < 0 ? head : std::min(best, head);
        }
    }
    return best;
}

double cgroup_psi_full_avg10(const std::string& cgroup_root, const std::string& self_cgroup) {
    double worst = -1;
    for (const std::string& dir : cgroup_dirs(cgroup_root, self_cgroup)) worst = std::max(worst, psi_full_avg10(dir + "/memory.pressure"));
    return worst;
}

double pressure_full_avg10(const MemGuardConfig& cfg) {
    return std::max(psi_full_avg10(cfg.psi), cgroup_psi_full_avg10(cfg.cgroup_root, cfg.self_cgroup));
}

int64_t available_bytes(const MemGuardConfig& cfg) {
    const int64_t sys = mem_available_bytes(cfg.meminfo);
    const int64_t cg = cgroup_available_bytes(cfg.cgroup_root, cfg.self_cgroup);
    if (sys < 0) return cg;
    return cg < 0 ? sys : std::min(sys, cg);
}

double psi_full_avg10(const std::string& psi) {
    std::ifstream f(psi);
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("full", 0) == 0) {
            const size_t k = line.find("avg10=");
            if (k != std::string::npos) return std::strtod(line.c_str() + k + 6, nullptr);
        }
    return -1;
}

MemGuard::MemGuard(MemGuardConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.enabled) thread_ = std::thread([this] { run(); });
}

MemGuard::~MemGuard() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void MemGuard::add_release(std::function<size_t()> release) {
    std::lock_guard<std::mutex> lk(mu_);
    release_.push_back(std::move(release));
}

std::string MemGuard::reason() const {
    std::lock_guard<std::mutex> lk(mu_);
    return reason_;
}

void MemGuard::run() {
    unpin_current_thread();
    using clock = std::chrono::steady_clock;
    const auto ms = [](int v) { return std::chrono::milliseconds(v); };
    const clock::time_point start = clock::now();
    int mem_soft_hits = 0, mem_hard_hits = 0;
    clock::time_point psi_soft_since{}, psi_hard_since{}, stop_at{};
    bool psi_soft_on = false, psi_hard_on = false;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (cv_.wait_for(lk, ms(cfg_.poll_ms), [&] { return quit_; })) return;
        }
        const clock::time_point now = clock::now();
        const int64_t avail = available_bytes(cfg_);
        const double psi = pressure_full_avg10(cfg_);
        const double gb = avail < 0 ? 1e30 : double(avail) / kGiB;
        const bool psi_live = psi >= 0 && now - start >= ms(cfg_.psi_warmup_ms);
        mem_soft_hits = gb < cfg_.soft_gb ? mem_soft_hits + 1 : 0;
        mem_hard_hits = gb < cfg_.hard_gb ? mem_hard_hits + 1 : 0;
        if (psi_live && psi >= cfg_.psi_soft) {
            if (!psi_soft_on) psi_soft_since = now;
            psi_soft_on = true;
        } else psi_soft_on = false;
        if (psi_live && psi >= cfg_.psi_hard) {
            if (!psi_hard_on) psi_hard_since = now;
            psi_hard_on = true;
        } else psi_hard_on = false;
        const bool soft = mem_soft_hits >= 2 || (psi_soft_on && now - psi_soft_since >= ms(cfg_.psi_hold_ms));
        const bool hard = mem_hard_hits >= 2 || (psi_hard_on && now - psi_hard_since >= ms(cfg_.psi_hard_hold_ms));
        char what[160];
        std::snprintf(what, sizeof what, "available %.2f GiB, memory pressure full avg10 %.1f%%", avail < 0 ? -1.0 : gb, psi);
        if (soft && !released_.load()) {
            std::vector<std::function<size_t()>> rel;
            {
                std::lock_guard<std::mutex> lk(mu_);
                rel = release_;
            }
            size_t freed = 0;
            for (auto& r : rel) freed += r();
            released_.store(true, std::memory_order_release);
            std::fprintf(stderr, "flashrt memguard: %s; released %.2f GiB of optional buffers\n", what, double(freed) / kGiB);
            mem_hard_hits = 0;   // judge the hard stage on readings after the release
            psi_hard_on = false;
            continue;
        }
        if (hard && !stop_.load()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                reason_ = std::string("memory pressure: ") + what;
            }
            stop_.store(true, std::memory_order_release);
            stop_at = now;
            std::fprintf(stderr, "flashrt memguard: KILL SWITCH, %s; inference stops\n", what);
        }
        const bool still = gb < cfg_.hard_gb || (psi_live && psi >= cfg_.psi_hard);
        if (stop_.load() && cfg_.exit_on_hard && still && now - stop_at >= ms(cfg_.grace_ms)) {
            std::fprintf(stderr, "flashrt memguard: %s %d ms after the kill switch; exiting\n", what, cfg_.grace_ms);
            std::fflush(stderr);
            _exit(75);
        }
    }
}

}  // namespace flashrt
