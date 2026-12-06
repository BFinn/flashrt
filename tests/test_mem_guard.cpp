// SPDX-License-Identifier: Apache-2.0
// core/mem_guard on made-up readings (sw138): the /proc paths point at files this test
// writes. Plenty of memory: nothing happens. MemAvailable under the soft line: the release
// callbacks run once. Under the hard line: the kill switch (stop_requested). A pressure stall
// share alone trips the stages too. One low reading is not enough (two in a row). No PSI file:
// MemAvailable alone decides. The process exit after the grace is turned off here.
#include "core/mem_guard.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

using namespace flashrt;

namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}
void write(const std::string& path, const std::string& text) {
    const std::string tmp = path + ".tmp";
    std::ofstream(tmp) << text;
    std::filesystem::rename(tmp, path);   // the guard never sees half a file
}
std::string meminfo(double gib) {
    return "MemTotal:       64455096 kB\nMemFree:         1000000 kB\nMemAvailable:   " +
           std::to_string(int64_t(gib * 1024 * 1024)) + " kB\nBuffers:          100 kB\n";
}
std::string psi(double full) {
    return "some avg10=" + std::to_string(full) + " avg60=0.00 avg300=0.00 total=1\nfull avg10=" + std::to_string(full) +
           " avg60=0.00 avg300=0.00 total=1\n";
}
void wait_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("flashrt-test-memguard-" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const std::string mi = (dir / "meminfo").string(), ps = (dir / "pressure").string();

    expect(mem_available_bytes(mi) == -1, "a missing meminfo reads as unknown");
    write(mi, meminfo(20));
    write(ps, psi(0));
    expect(mem_available_bytes(mi) == int64_t(20) * 1024 * 1024 * 1024, "MemAvailable parsed");
    expect(psi_full_avg10(ps) == 0.0, "PSI parsed");
    expect(mem_available_bytes("/proc/meminfo") > 0, "the real /proc/meminfo reads");

    {   // cgroup v2: a unit with memory.max under a parent without one; file pages are reclaimable
        const auto cg = dir / "cg";
        std::filesystem::create_directories(cg / "app.slice" / "fr.service");
        write((cg / "app.slice" / "memory.max").string(), "max\n");
        write((cg / "app.slice" / "memory.current").string(), "50000000000\n");
        write((cg / "app.slice" / "fr.service" / "memory.max").string(), "60129542144\n");   // 56 GiB
        write((cg / "app.slice" / "fr.service" / "memory.current").string(), "58000000000\n");
        write((cg / "app.slice" / "fr.service" / "memory.stat").string(), "anon 50000000000\nactive_file 3000000000\ninactive_file 2000000000\n");
        const std::string self = (dir / "self-cgroup").string();
        write(self, "1:net_cls:/\n0::/app.slice/fr.service\n");
        const int64_t want = 60129542144LL - (58000000000LL - 5000000000LL);
        expect(cgroup_available_bytes(cg.string(), self) == want, "cgroup headroom: " + std::to_string(cgroup_available_bytes(cg.string(), self)));
        expect(cgroup_available_bytes("", self) == -1, "cgroups ignored");
        write(self, "0::/\n");
        expect(cgroup_available_bytes(cg.string(), self) == -1, "the root cgroup has no limit");
        MemGuardConfig k;
        k.meminfo = mi;
        k.cgroup_root = cg.string();
        k.self_cgroup = (dir / "self-cgroup").string();
        write(k.self_cgroup, "0::/app.slice/fr.service\n");
        expect(available_bytes(k) == want, "available = the smaller (the cgroup's)");
        write(mi, meminfo(2));
        expect(available_bytes(k) == int64_t(2) << 30, "available = the smaller (MemAvailable)");
        write(mi, meminfo(20));
        expect(cgroup_available_bytes("/sys/fs/cgroup", "/proc/self/cgroup") >= -1, "the real cgroup reads");
        // pressure: the worst of the system's and the cgroups'
        write(ps, psi(1));
        k.psi = ps;
        expect(pressure_full_avg10(k) == 1.0, "PSI: the system's alone");
        write((cg / "app.slice" / "memory.pressure").string(), psi(22));
        write((cg / "app.slice" / "fr.service" / "memory.pressure").string(), psi(7));
        expect(pressure_full_avg10(k) == 22.0, "PSI: an ancestor's is the worst");
        k.cgroup_root = "";
        expect(pressure_full_avg10(k) == 1.0, "PSI: cgroups ignored");
        write(ps, psi(0));
    }

    MemGuardConfig c;
    c.soft_gb = 4;
    c.hard_gb = 1.5;
    c.psi_soft = 10;
    c.psi_hard = 40;
    c.poll_ms = 20;
    c.exit_on_hard = false;
    c.meminfo = mi;
    c.psi = ps;
    c.cgroup_root = "";   // the made-up readings alone
    c.psi_warmup_ms = 0;
    c.psi_hold_ms = 60;
    c.psi_hard_hold_ms = 60;
    {
        std::atomic<int> calls{0};
        MemGuard g(c);
        g.add_release([&] {
            ++calls;
            return size_t(1) << 30;
        });
        wait_ms(150);
        expect(calls == 0 && !g.stop_requested(), "plenty of memory: nothing happens");
        write(mi, meminfo(3));
        wait_ms(150);
        expect(calls == 1 && g.released() && !g.stop_requested(), "under the soft line: released once, no stop");
        wait_ms(100);
        expect(calls == 1, "the release runs once");
        write(mi, meminfo(1));
        wait_ms(150);
        expect(g.stop_requested(), "under the hard line: the kill switch");
        expect(g.reason().find("available 1.00 GiB") != std::string::npos, "the reason names the reading: " + g.reason());
    }
    {   // the stall share alone, and the hard stage before any release callback exists
        write(mi, meminfo(30));
        write(ps, psi(15));
        std::atomic<int> calls{0};
        MemGuard g(c);
        g.add_release([&] {
            ++calls;
            return size_t(0);
        });
        wait_ms(150);
        expect(calls == 1 && !g.stop_requested(), "PSI full 15%: the soft stage");
        write(ps, psi(55));
        wait_ms(150);
        expect(g.stop_requested(), "PSI full 55%: the kill switch");
    }
    {   // the stall share: a short spike is not enough, nor anything in the warm-up
        write(mi, meminfo(30));
        write(ps, psi(90));
        MemGuardConfig w = c;
        w.psi_warmup_ms = 300;
        w.psi_hold_ms = 200;
        w.psi_hard_hold_ms = 200;
        MemGuard g(w);
        wait_ms(280);
        expect(!g.released() && !g.stop_requested(), "PSI 90% in the warm-up: nothing");
        write(ps, psi(0));
        wait_ms(200);
        write(ps, psi(90));
        wait_ms(120);   // held for ~100 ms of the 200 needed
        write(ps, psi(0));
        wait_ms(200);
        expect(!g.released() && !g.stop_requested(), "a 100 ms spike: nothing");
        write(ps, psi(90));
        wait_ms(600);
        expect(g.released() && g.stop_requested(), "PSI 90% held: both stages");
        write(ps, psi(0));
    }
    {   // a single low reading is not enough
        c.poll_ms = 200;
        write(ps, psi(0));
        write(mi, meminfo(30));
        MemGuard g(c);
        wait_ms(250);   // the first poll saw 30 GiB
        write(mi, meminfo(1));
        wait_ms(200);   // one poll at 1 GiB
        write(mi, meminfo(30));
        wait_ms(450);
        expect(!g.stop_requested() && !g.released(), "one low reading: nothing");
    }
    {   // no PSI file: MemAvailable alone
        c.poll_ms = 20;
        c.psi = (dir / "none").string();
        write(mi, meminfo(1));
        MemGuard g(c);
        wait_ms(200);
        expect(g.released() && g.stop_requested(), "without PSI: MemAvailable decides");
    }
    {   // the exit after the grace, in a child: the readings stay low, nobody takes a step
        c.psi = ps;
        write(ps, psi(0));
        write(mi, meminfo(1));
        const pid_t pid = fork();
        if (pid == 0) {
            MemGuardConfig e = c;
            e.exit_on_hard = true;
            e.grace_ms = 100;
            MemGuard g(e);
            wait_ms(5000);
            _exit(0);   // not reached unless the guard failed to exit
        }
        int status = 0;
        waitpid(pid, &status, 0);
        expect(WIFEXITED(status) && WEXITSTATUS(status) == 75, "the process exits with 75 after the grace");
    }
    {   // turned off: no thread, nothing happens
        c.enabled = false;
        MemGuard g(c);
        wait_ms(100);
        expect(!g.stop_requested() && !g.released(), "disabled");
    }
    std::filesystem::remove_all(dir);
    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
