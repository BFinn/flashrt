// SPDX-License-Identifier: Apache-2.0
// RowReader: fetch fixed-size rows from a large file at high queue depth, bypassing the page
// cache. Used for the n-gram (PLE) table, which is too big for RAM beside the expert arena.
//
// A persistent pool of `depth` threads issues blocking O_DIRECT preads, so `depth` reads are
// in flight at once (P0: a 990 PRO gives ~16K IOPS at depth 1 and ~714K at depth 64). Rows
// that share a 4 KiB page are served by one read.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

namespace flashrt {

class RowReader {
public:
    // Rows of `row_bytes` start at byte `base` of `path`.
    RowReader(const std::string& path, uint64_t base, size_t row_bytes, int depth);
    ~RowReader();
    RowReader(const RowReader&) = delete;
    RowReader& operator=(const RowReader&) = delete;

    // Copies row rows[i] to out + i * row_bytes, for i < n. Blocks until all are read.
    // Returns the number of device reads issued (after merging rows that share a page).
    size_t fetch(const uint32_t* rows, size_t n, uint8_t* out);

    size_t row_bytes() const { return row_bytes_; }

    // Reads rows [0, n_rows) into an anonymous allocation with `threads` threads (O_DIRECT, so
    // the page cache does not hold a second copy; the range's cached pages are dropped first).
    // Blocking: run it on a thread of its own. Returns false if `cancel` became true, `abort`
    // (polled every 8 MiB piece; e.g. the memory pressure is high) said so, or a read failed:
    // nothing is kept. True once the rows are in RAM, after which fetch uses them.
    // Plain 4 KiB pages: with THP defrag at "madvise", a MADV_HUGEPAGE region faults through direct
    // compaction, and 8 threads filling 11 GB that way held memory pressure at full 50-60% (sw138).
    bool load_ram(uint64_t n_rows, int threads, const std::atomic<bool>* cancel, const std::function<bool()>& abort = {});
    // Benchmarks: fetch ignores the RAM copy while off (it stays loaded).
    void set_ram_enabled(bool on) { ram_enabled_.store(on, std::memory_order_release); }
    // Frees the RAM copy (waits for a fetch in progress). Returns the bytes freed.
    size_t drop_ram();
    bool in_ram() const { return ram_ready_.load(std::memory_order_acquire) && ram_enabled_.load(std::memory_order_acquire); }
    size_t ram_bytes() const;

private:
    struct Read {
        uint64_t page_off;   // aligned file offset
        uint32_t span;       // bytes to read (4 or 8 KiB when a row crosses a page)
        uint32_t first, count;   // range in order_
    };
    void worker();

    int fd_ = -1;
    uint64_t base_;
    size_t row_bytes_;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    uint64_t generation_ = 0;
    bool quit_ = false;
    int busy_ = 0;

    // the current job
    const uint32_t* rows_ = nullptr;
    uint8_t* out_ = nullptr;
    std::vector<uint32_t> order_;   // indices into rows_, sorted by file offset
    std::vector<Read> reads_;
    std::atomic<size_t> next_{0};
    std::atomic<int> error_{0};

    // the RAM copy: rows start at ram_ + ram_skip_ (the table need not start on a page)
    std::string path_;
    mutable std::shared_mutex ram_mu_;
    uint8_t* ram_ = nullptr;
    size_t ram_alloc_ = 0, ram_skip_ = 0;
    uint64_t ram_rows_ = 0;
    std::atomic<bool> ram_ready_{false}, ram_enabled_{true};
};

}  // namespace flashrt
