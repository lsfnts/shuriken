// Shuriken: Zero-dependency cascading branchless 16-way interleaved rANS
// compressor/decompressor (AVX-512BW -> AVX2 -> SSE4.2 -> Scalar)
// with L1-hot 2-gather SoA tables, interleaved dual-vector pipelines,
// zero-init resize_and_overwrite output, AVX2 decode table builder,
// and persistent work-stealing multi-chunk parallelism.

#include "shuriken_rans.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define SHURIKEN_RANS_X86 1
#include <immintrin.h>
#else
#define SHURIKEN_RANS_X86 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SHURIKEN_RANS_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl")))
#define SHURIKEN_RANS_AVX2 __attribute__((target("avx2")))
#define SHURIKEN_RANS_SSE42 __attribute__((target("sse4.2")))
#else
#define SHURIKEN_RANS_AVX512
#define SHURIKEN_RANS_AVX2
#define SHURIKEN_RANS_SSE42
#endif

namespace shuriken::rans {

namespace {

inline constexpr uint32_t kProbBits = 12;
inline constexpr uint32_t kProbScale = 1u << kProbBits;        // 4096
inline constexpr uint32_t kProbMask = kProbScale - 1u;         // 4095
// Keep states in [2^15, 2^31) so rounded-up 32-bit reciprocals are exact for
// all freq in [1, 4095] and signed 32-bit SIMD compares need no sign-bit XOR.
inline constexpr uint32_t kRansL = 1u << 15;                   // 32768
inline constexpr uint32_t kMaxStateShift = 19;                 // (L >> 12) << 16
inline constexpr size_t kNumLanes = 16;
inline constexpr size_t kMinChunkSize = 65536;                 // 64 KiB
inline constexpr size_t kMaxChunkSize = 262144;                // 256 KiB

inline constexpr uint8_t kModeRaw = 0;
inline constexpr uint8_t kModeConst = 1;
inline constexpr uint8_t kModeRans16 = 2;

// ============================================================================
// Lightweight Persistent Work-Stealing Pool (zero deps, lazy init)
// ============================================================================

class RansThreadPool {
 public:
  static RansThreadPool& Instance() {
    static RansThreadPool pool;
    return pool;
  }

  size_t TotalThreads() const noexcept { return workers_.size() + 1; }

  void ParallelFor(size_t count, const std::function<void(size_t)>& fn) {
    if (count <= 1 || workers_.empty()) {
      for (size_t i = 0; i < count; ++i) fn(i);
      return;
    }

    std::lock_guard<std::mutex> call_lk(call_mu_);
    task_fn_ = &fn;
    task_count_ = count;
    next_idx_.store(0, std::memory_order_relaxed);
    const size_t active_workers = std::min(workers_.size(), count - 1);
    remaining_workers_.store(active_workers, std::memory_order_relaxed);

    {
      std::lock_guard<std::mutex> lk(mu_);
      active_limit_ = active_workers;
      ++generation_;
    }
    cv_start_.notify_all();

    while (true) {
      size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
      if (idx >= count) break;
      fn(idx);
    }

    if (remaining_workers_.load(std::memory_order_acquire) > 0) {
      std::unique_lock<std::mutex> lk(done_mu_);
      cv_done_.wait(lk, [this] {
        return remaining_workers_.load(std::memory_order_acquire) == 0;
      });
    }
    task_fn_ = nullptr;
  }

 private:
  RansThreadPool() {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw < 2) hw = 1;
    size_t n = std::min<size_t>(hw > 1 ? hw - 1 : 0, 23);
    workers_.reserve(n);
    for (size_t id = 0; id < n; ++id) {
      workers_.emplace_back([this, id] { WorkerLoop(id); });
    }
  }

  ~RansThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++generation_;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  void WorkerLoop(size_t worker_id) {
    uint64_t seen_gen = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [this, &seen_gen] {
          return stop_ || generation_ != seen_gen;
        });
        if (stop_) return;
        seen_gen = generation_;
        if (worker_id >= active_limit_) continue;
      }

      const auto* fn = task_fn_;
      const size_t count = task_count_;
      while (true) {
        size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
        if (idx >= count) break;
        (*fn)(idx);
      }

      if (remaining_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(done_mu_);
        cv_done_.notify_one();
      }
    }
  }

  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::mutex done_mu_;
  std::condition_variable cv_done_;
  std::vector<std::thread> workers_;

  const std::function<void(size_t)>* task_fn_ = nullptr;
  size_t task_count_ = 0;
  size_t active_limit_ = 0;
  std::atomic<size_t> next_idx_{0};
  std::atomic<size_t> remaining_workers_{0};
  uint64_t generation_ = 0;
  bool stop_ = false;
};

struct EncSym {
  uint32_t freq;       // 1..4095
  uint32_t start;      // 0..4095
  uint32_t max_state;  // freq << 20
  uint32_t rcp_freq;   // exact reciprocal multiplier
  uint32_t rcp_shift;  // 31..43
};

// L1-hot SoA + AoS encode tables (2 KiB for SIMD 2-gather: meta + rcp).
// meta[s] = (shift32 << 24) | (start << 12) | freq, where shift32 = rcp_shift - 32 (0 for f<=1).
struct EncTables {
  alignas(64) uint32_t meta[256];
  alignas(64) uint32_t rcp[256];
  EncSym sym[256];
};

inline constexpr uint32_t PackDecodeEntry(uint8_t sym, uint32_t bias,
                                          uint32_t freq) noexcept {
  return (static_cast<uint32_t>(sym) << 24) | (bias << 12) | freq;
}

inline void WriteLE16(uint8_t* p, uint16_t v) noexcept {
  std::memcpy(p, &v, 2);
}

inline void WriteLE32(uint8_t* p, uint32_t v) noexcept {
  std::memcpy(p, &v, 4);
}

inline void WriteLE64(uint8_t* p, uint64_t v) noexcept {
  std::memcpy(p, &v, 8);
}

inline uint16_t ReadLE16(const uint8_t* p) noexcept {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}

inline uint32_t ReadLE32(const uint8_t* p) noexcept {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

inline uint64_t ReadLE64(const uint8_t* p) noexcept {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return v;
}

// Compile-time LUT generators for 100% branchless SIMD renormalization.
struct ShuffleLuts {
  alignas(16) uint8_t expand8[256][16];
  alignas(16) uint8_t compress_right8[256][16];
  alignas(16) uint8_t expand4[16][16];
  alignas(16) uint8_t compress_right4[16][16];
};

constexpr ShuffleLuts BuildShuffleLuts() {
  ShuffleLuts luts{};

  for (int mask = 0; mask < 256; ++mask) {
    int src_idx = 0;
    for (int lane = 0; lane < 8; ++lane) {
      if ((mask >> lane) & 1) {
        luts.expand8[mask][lane * 2 + 0] = static_cast<uint8_t>(src_idx * 2 + 0);
        luts.expand8[mask][lane * 2 + 1] = static_cast<uint8_t>(src_idx * 2 + 1);
        ++src_idx;
      } else {
        luts.expand8[mask][lane * 2 + 0] = 0x80;
        luts.expand8[mask][lane * 2 + 1] = 0x80;
      }
    }
    int cnt = src_idx;
    for (int i = 0; i < 16; ++i)
      luts.compress_right8[mask][i] = 0x80;
    int dst_slot = 8 - cnt;
    for (int lane = 0; lane < 8; ++lane) {
      if ((mask >> lane) & 1) {
        luts.compress_right8[mask][dst_slot * 2 + 0] = static_cast<uint8_t>(lane * 2 + 0);
        luts.compress_right8[mask][dst_slot * 2 + 1] = static_cast<uint8_t>(lane * 2 + 1);
        ++dst_slot;
      }
    }
  }

  for (int mask = 0; mask < 16; ++mask) {
    int src_idx = 0;
    for (int lane = 0; lane < 4; ++lane) {
      if ((mask >> lane) & 1) {
        luts.expand4[mask][lane * 4 + 0] = static_cast<uint8_t>(src_idx * 2 + 0);
        luts.expand4[mask][lane * 4 + 1] = static_cast<uint8_t>(src_idx * 2 + 1);
        luts.expand4[mask][lane * 4 + 2] = 0x80;
        luts.expand4[mask][lane * 4 + 3] = 0x80;
        ++src_idx;
      } else {
        luts.expand4[mask][lane * 4 + 0] = 0x80;
        luts.expand4[mask][lane * 4 + 1] = 0x80;
        luts.expand4[mask][lane * 4 + 2] = 0x80;
        luts.expand4[mask][lane * 4 + 3] = 0x80;
      }
    }
    int cnt = src_idx;
    for (int i = 0; i < 16; ++i)
      luts.compress_right4[mask][i] = 0x80;
    int dst_slot = 4 - cnt;
    for (int lane = 0; lane < 4; ++lane) {
      if ((mask >> lane) & 1) {
        luts.compress_right4[mask][dst_slot * 2 + 0] = static_cast<uint8_t>(lane * 4 + 0);
        luts.compress_right4[mask][dst_slot * 2 + 1] = static_cast<uint8_t>(lane * 4 + 1);
        ++dst_slot;
      }
    }
  }

  return luts;
}

inline constexpr ShuffleLuts kLuts = BuildShuffleLuts();

// Build normalized 12-bit frequency table (sum == 4096, every present symbol >= 1).
uint32_t NormalizeFrequencies(const uint8_t* data, size_t len,
                              uint16_t freqs[256], uint8_t* single_sym) {
  uint32_t h0[256] = {};
  uint32_t h1[256] = {};
  uint32_t h2[256] = {};
  uint32_t h3[256] = {};

  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    ++h0[data[i + 0]];
    ++h1[data[i + 1]];
    ++h2[data[i + 2]];
    ++h3[data[i + 3]];
    ++h0[data[i + 4]];
    ++h1[data[i + 5]];
    ++h2[data[i + 6]];
    ++h3[data[i + 7]];
  }
  for (; i < len; ++i)
    ++h0[data[i]];

  uint32_t counts[256];
  uint32_t unique = 0;
  uint8_t last_sym = 0;
  for (int s = 0; s < 256; ++s) {
    counts[s] = h0[s] + h1[s] + h2[s] + h3[s];
    if (counts[s] > 0) {
      ++unique;
      last_sym = static_cast<uint8_t>(s);
    }
  }
  if (single_sym)
    *single_sym = last_sym;
  if (unique <= 1) {
    std::memset(freqs, 0, sizeof(uint16_t) * 256);
    return unique;
  }

  uint32_t sum = 0;
  for (int s = 0; s < 256; ++s) {
    if (counts[s] == 0) {
      freqs[s] = 0;
    } else {
      uint64_t scaled = (static_cast<uint64_t>(counts[s]) * kProbScale + (len / 2)) / len;
      if (scaled == 0) scaled = 1;
      if (scaled >= kProbScale) scaled = kProbScale - 1;
      freqs[s] = static_cast<uint16_t>(scaled);
      sum += freqs[s];
    }
  }

  while (sum > kProbScale) {
    int best = -1;
    uint32_t best_freq = 0;
    for (int s = 0; s < 256; ++s) {
      if (freqs[s] > 1 && freqs[s] > best_freq) {
        best_freq = freqs[s];
        best = s;
      }
    }
    if (best < 0) break;
    uint32_t dec = std::min<uint32_t>(sum - kProbScale, freqs[best] - 1);
    freqs[best] = static_cast<uint16_t>(freqs[best] - dec);
    sum -= dec;
  }
  while (sum < kProbScale) {
    int best = -1;
    uint32_t best_count = 0;
    for (int s = 0; s < 256; ++s) {
      if (counts[s] > best_count && freqs[s] < kProbScale - 1) {
        best_count = counts[s];
        best = s;
      }
    }
    if (best < 0) break;
    uint32_t inc = std::min<uint32_t>(kProbScale - sum, (kProbScale - 1) - freqs[best]);
    freqs[best] = static_cast<uint16_t>(freqs[best] + inc);
    sum += inc;
  }
  return unique;
}

void BuildEncodeTable(const uint16_t freqs[256], EncTables* enc) noexcept {
  uint32_t cum = 0;
  for (int s = 0; s < 256; ++s) {
    uint32_t f = freqs[s];
    uint32_t rcp = 0;
    uint32_t sh = 31;
    uint32_t sh32 = 0;
    if (f == 1) {
      rcp = 0x80000000u;
      sh = 31;
      sh32 = 0;
    } else if (f > 1) {
      uint32_t k = static_cast<uint32_t>(std::bit_width(f - 1u));
      sh = 31u + k;
      sh32 = sh - 32u;
      rcp = static_cast<uint32_t>(((1ULL << sh) + f - 1u) / f);
    }
    enc->sym[s].freq = f;
    enc->sym[s].start = cum;
    enc->sym[s].max_state = f << kMaxStateShift;
    enc->sym[s].rcp_freq = rcp;
    enc->sym[s].rcp_shift = sh;
    enc->meta[s] = (sh32 << 24) | (cum << 12) | f;
    enc->rcp[s] = rcp;
    cum += f;
  }
}

#if SHURIKEN_RANS_X86
SHURIKEN_RANS_AVX2
bool BuildDecodeTableAVX2(const uint16_t freqs[256],
                          uint32_t decode_table[kProbScale]) noexcept {
  const __m256i v_ramp = _mm256_setr_epi32(
      0 << 12, 1 << 12, 2 << 12, 3 << 12,
      4 << 12, 5 << 12, 6 << 12, 7 << 12);
  const __m256i v_step = _mm256_set1_epi32(8 << 12);

  uint32_t cum = 0;
  for (int s = 0; s < 256; ++s) {
    uint32_t f = freqs[s];
    if (f == 0) continue;
    if (cum + f > kProbScale) return false;
    const uint32_t base = (static_cast<uint32_t>(s) << 24) | f;
    __m256i v_cur = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(base)), v_ramp);
    uint32_t b = 0;
    for (; b + 8 <= f; b += 8) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(decode_table + cum + b), v_cur);
      v_cur = _mm256_add_epi32(v_cur, v_step);
    }
    for (; b < f; ++b) {
      decode_table[cum + b] = base | (b << 12);
    }
    cum += f;
  }
  return cum == kProbScale;
}
#endif

bool BuildDecodeTableScalar(const uint16_t freqs[256],
                            uint32_t decode_table[kProbScale]) noexcept {
  uint32_t cum = 0;
  for (int s = 0; s < 256; ++s) {
    uint32_t f = freqs[s];
    if (f == 0) continue;
    if (cum + f > kProbScale) return false;
    uint8_t sym = static_cast<uint8_t>(s);
    for (uint32_t b = 0; b < f; ++b) {
      decode_table[cum + b] = PackDecodeEntry(sym, b, f);
    }
    cum += f;
  }
  return cum == kProbScale;
}

// ============================================================================
// Branchless Scalar Kernels (16-way interleaved, canonical wire order)
// ============================================================================

uint16_t* EncodeScalar16(const uint8_t* src, size_t n_vec,
                         const EncSym enc[256],
                         uint32_t states[kNumLanes],
                         uint16_t* enc_end) noexcept {
  uint16_t* ptr = enc_end;
  for (size_t step = n_vec; step-- > 0;) {
    const uint8_t* row = src + step * kNumLanes;
    for (int lane = static_cast<int>(kNumLanes) - 1; lane >= 0; --lane) {
      const EncSym& es = enc[row[lane]];
      uint32_t s = states[lane];
      const uint32_t renorm = static_cast<uint32_t>(s >= es.max_state);
      *(ptr - 1) = static_cast<uint16_t>(s & 0xFFFFu);
      ptr -= renorm;
      s = renorm ? (s >> 16) : s;
      const uint32_t q = static_cast<uint32_t>(
          (static_cast<uint64_t>(s) * es.rcp_freq) >> es.rcp_shift);
      states[lane] = s + q * (kProbScale - es.freq) + es.start;
    }
  }
  return ptr;
}

const uint16_t* DecodeScalar16(const uint16_t* dec_ptr, const uint16_t* dec_limit,
                               const uint32_t decode_table[kProbScale],
                               uint32_t states[kNumLanes],
                               uint8_t* dst, size_t n_vec) noexcept {
  size_t step = 0;
  while (step < n_vec) {
    const size_t avail_words = static_cast<size_t>(dec_limit - dec_ptr);
    const size_t safe_steps = std::min(n_vec - step, avail_words / kNumLanes);
    const size_t batch_end = step + (safe_steps > 0 ? safe_steps : 1);
    for (; step < batch_end; ++step) {
      uint8_t* row = dst + step * kNumLanes;
      for (size_t lane = 0; lane < kNumLanes; ++lane) {
        uint32_t s = states[lane];
        const uint32_t entry = decode_table[s & kProbMask];
        row[lane] = static_cast<uint8_t>(entry >> 24);
        const uint32_t bias = (entry >> 12) & kProbMask;
        const uint32_t freq = entry & kProbMask;
        s = freq * (s >> kProbBits) + bias;
        const uint32_t renorm = static_cast<uint32_t>(s < kRansL);
        const uint16_t w = *dec_ptr;
        s = renorm ? ((s << 16) | w) : s;
        dec_ptr += renorm;
        states[lane] = s;
      }
    }
    if (dec_ptr > dec_limit) return nullptr;
  }
  return dec_ptr;
}

#if SHURIKEN_RANS_X86

// ============================================================================
// Branchless SSE4.2 Kernels (4 x 4 lanes)
// ============================================================================

SHURIKEN_RANS_SSE42
inline __m128i EncodeStepSSE42(__m128i state, const uint8_t* syms4,
                               const EncSym enc[256], uint16_t*& ptr) noexcept {
  const EncSym& e0 = enc[syms4[0]];
  const EncSym& e1 = enc[syms4[1]];
  const EncSym& e2 = enc[syms4[2]];
  const EncSym& e3 = enc[syms4[3]];

  const __m128i v_max_m1 = _mm_set_epi32(
      static_cast<int>(e3.max_state - 1u), static_cast<int>(e2.max_state - 1u),
      static_cast<int>(e1.max_state - 1u), static_cast<int>(e0.max_state - 1u));

  const __m128i v_need = _mm_cmpgt_epi32(state, v_max_m1);
  const unsigned mask = static_cast<unsigned>(_mm_movemask_ps(_mm_castsi128_ps(v_need)));
  const __m128i shuf = _mm_load_si128(
      reinterpret_cast<const __m128i*>(kLuts.compress_right4[mask]));
  const __m128i packed = _mm_shuffle_epi8(state, shuf);
  _mm_storel_epi64(reinterpret_cast<__m128i*>(ptr - 4), packed);
  ptr -= std::popcount(mask);

  state = _mm_blendv_epi8(state, _mm_srli_epi32(state, 16), v_need);

  alignas(16) uint32_t s_arr[4];
  _mm_store_si128(reinterpret_cast<__m128i*>(s_arr), state);
  const uint32_t q0 = static_cast<uint32_t>((static_cast<uint64_t>(s_arr[0]) * e0.rcp_freq) >> e0.rcp_shift);
  const uint32_t q1 = static_cast<uint32_t>((static_cast<uint64_t>(s_arr[1]) * e1.rcp_freq) >> e1.rcp_shift);
  const uint32_t q2 = static_cast<uint32_t>((static_cast<uint64_t>(s_arr[2]) * e2.rcp_freq) >> e2.rcp_shift);
  const uint32_t q3 = static_cast<uint32_t>((static_cast<uint64_t>(s_arr[3]) * e3.rcp_freq) >> e3.rcp_shift);

  const __m128i v_q = _mm_set_epi32(static_cast<int>(q3), static_cast<int>(q2),
                                    static_cast<int>(q1), static_cast<int>(q0));
  const __m128i v_cmpl = _mm_set_epi32(
      static_cast<int>(kProbScale - e3.freq), static_cast<int>(kProbScale - e2.freq),
      static_cast<int>(kProbScale - e1.freq), static_cast<int>(kProbScale - e0.freq));
  const __m128i v_start = _mm_set_epi32(
      static_cast<int>(e3.start), static_cast<int>(e2.start),
      static_cast<int>(e1.start), static_cast<int>(e0.start));
  return _mm_add_epi32(state, _mm_add_epi32(_mm_mullo_epi32(v_q, v_cmpl), v_start));
}

SHURIKEN_RANS_SSE42
uint16_t* EncodeSSE42_16(const uint8_t* src, size_t n_vec,
                         const EncSym enc[256],
                         uint32_t states[kNumLanes],
                         uint16_t* enc_end) noexcept {
  __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(states + 0));
  __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(states + 4));
  __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(states + 8));
  __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(states + 12));

  uint16_t* ptr = enc_end;
  for (size_t step = n_vec; step-- > 0;) {
    const uint8_t* row = src + step * kNumLanes;
    s3 = EncodeStepSSE42(s3, row + 12, enc, ptr);
    s2 = EncodeStepSSE42(s2, row + 8, enc, ptr);
    s1 = EncodeStepSSE42(s1, row + 4, enc, ptr);
    s0 = EncodeStepSSE42(s0, row + 0, enc, ptr);
  }

  _mm_storeu_si128(reinterpret_cast<__m128i*>(states + 0), s0);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(states + 4), s1);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(states + 8), s2);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(states + 12), s3);
  return ptr;
}

SHURIKEN_RANS_SSE42
inline __m128i DecodeStepSSE42(__m128i state, const uint32_t decode_table[kProbScale],
                               const uint16_t*& ptr, uint8_t* dst4) noexcept {
  const __m128i v_mask = _mm_set1_epi32(static_cast<int>(kProbMask));
  const __m128i v_L = _mm_set1_epi32(static_cast<int>(kRansL));

  const __m128i v_slot = _mm_and_si128(state, v_mask);
  alignas(16) uint32_t sl[4];
  _mm_store_si128(reinterpret_cast<__m128i*>(sl), v_slot);
  const __m128i v_entry = _mm_set_epi32(
      static_cast<int>(decode_table[sl[3]]), static_cast<int>(decode_table[sl[2]]),
      static_cast<int>(decode_table[sl[1]]), static_cast<int>(decode_table[sl[0]]));

  const __m128i v_sym_pack = _mm_setr_epi8(
      3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
  const __m128i syms = _mm_shuffle_epi8(v_entry, v_sym_pack);
  uint32_t syms32 = static_cast<uint32_t>(_mm_cvtsi128_si32(syms));
  std::memcpy(dst4, &syms32, 4);

  const __m128i v_bias = _mm_and_si128(_mm_srli_epi32(v_entry, 12), v_mask);
  const __m128i v_freq = _mm_and_si128(v_entry, v_mask);
  state = _mm_add_epi32(_mm_mullo_epi32(v_freq, _mm_srli_epi32(state, kProbBits)), v_bias);

  const __m128i v_need = _mm_cmpgt_epi32(v_L, state);
  const unsigned mask = static_cast<unsigned>(_mm_movemask_ps(_mm_castsi128_ps(v_need)));
  const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
  const __m128i words32 = _mm_shuffle_epi8(
      raw8, _mm_load_si128(reinterpret_cast<const __m128i*>(kLuts.expand4[mask])));
  const __m128i shifted = _mm_or_si128(_mm_slli_epi32(state, 16), words32);
  state = _mm_blendv_epi8(state, shifted, v_need);
  ptr += std::popcount(mask);
  return state;
}

SHURIKEN_RANS_SSE42
const uint16_t* DecodeSSE42_16(const uint16_t* dec_ptr, const uint16_t* dec_limit,
                               const uint32_t decode_table[kProbScale],
                               uint32_t states[kNumLanes],
                               uint8_t* dst, size_t n_vec) noexcept {
  __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(states + 0));
  __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(states + 4));
  __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(states + 8));
  __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(states + 12));

  size_t step = 0;
  while (step < n_vec) {
    const size_t avail_words = static_cast<size_t>(dec_limit - dec_ptr);
    const size_t safe_steps = std::min(n_vec - step, avail_words / kNumLanes);
    const size_t batch_end = step + (safe_steps > 0 ? safe_steps : 1);
    for (; step < batch_end; ++step) {
      uint8_t* row = dst + step * kNumLanes;
      s0 = DecodeStepSSE42(s0, decode_table, dec_ptr, row + 0);
      s1 = DecodeStepSSE42(s1, decode_table, dec_ptr, row + 4);
      s2 = DecodeStepSSE42(s2, decode_table, dec_ptr, row + 8);
      s3 = DecodeStepSSE42(s3, decode_table, dec_ptr, row + 12);
    }
    if (dec_ptr > dec_limit) return nullptr;
  }

  _mm_storeu_si128(reinterpret_cast<__m128i*>(states + 0), s0);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(states + 4), s1);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(states + 8), s2);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(states + 12), s3);
  return dec_ptr;
}

// ============================================================================
// Branchless AVX2 Kernels (fully interleaved 2 x 8 lanes)
// ============================================================================

SHURIKEN_RANS_AVX2
uint16_t* EncodeAVX2_16(const uint8_t* src, size_t n_vec,
                        const EncTables& enc,
                        uint32_t states[kNumLanes],
                        uint16_t* enc_end) noexcept {
  __m256i s_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(states + 0));
  __m256i s_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(states + 8));

  const __m256i v_mask12 = _mm256_set1_epi32(static_cast<int>(kProbMask));
  const __m256i v_scale = _mm256_set1_epi32(static_cast<int>(kProbScale));
  const __m256i v_one = _mm256_set1_epi32(1);
  const __m256i v_pack16_256 = _mm256_setr_epi8(
      0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
      0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);

  const int* meta_ptr = reinterpret_cast<const int*>(enc.meta);
  const int* rcp_ptr = reinterpret_cast<const int*>(enc.rcp);
  uint16_t* ptr = enc_end;

  for (size_t step = n_vec; step-- > 0;) {
    const __m128i syms16 = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(src + step * kNumLanes));
    const __m256i v_sym_lo = _mm256_cvtepu8_epi32(syms16);
    const __m256i v_sym_hi = _mm256_cvtepu8_epi32(_mm_srli_si128(syms16, 8));

    // Interleave all 4 L1-hot gathers back-to-back.
    const __m256i meta_hi = _mm256_i32gather_epi32(meta_ptr, v_sym_hi, 4);
    const __m256i rcp_hi = _mm256_i32gather_epi32(rcp_ptr, v_sym_hi, 4);
    const __m256i meta_lo = _mm256_i32gather_epi32(meta_ptr, v_sym_lo, 4);
    const __m256i rcp_lo = _mm256_i32gather_epi32(rcp_ptr, v_sym_lo, 4);

    // Unpack freq + renorm checks for BOTH hi and lo in parallel.
    const __m256i freq_hi = _mm256_and_si256(meta_hi, v_mask12);
    const __m256i freq_lo = _mm256_and_si256(meta_lo, v_mask12);
    const __m256i max_hi = _mm256_sub_epi32(_mm256_slli_epi32(freq_hi, kMaxStateShift), v_one);
    const __m256i max_lo = _mm256_sub_epi32(_mm256_slli_epi32(freq_lo, kMaxStateShift), v_one);

    const __m256i need_hi = _mm256_cmpgt_epi32(s_hi, max_hi);
    const __m256i need_lo = _mm256_cmpgt_epi32(s_lo, max_lo);
    const unsigned mask_hi = static_cast<unsigned>(
        _mm256_movemask_ps(_mm256_castsi256_ps(need_hi)));
    const unsigned mask_lo = static_cast<unsigned>(
        _mm256_movemask_ps(_mm256_castsi256_ps(need_lo)));

    // 2-instruction AVX2 16-bit lane extraction for hi and lo.
    const __m128i lo16_hi = _mm256_castsi256_si128(
        _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s_hi, v_pack16_256), 0xD8));
    const __m128i lo16_lo = _mm256_castsi256_si128(
        _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s_lo, v_pack16_256), 0xD8));

    // Right-aligned backward stores: hi first, then lo -> ascending lane order 0..15.
    const __m128i packed_hi = _mm_shuffle_epi8(
        lo16_hi, _mm_load_si128(reinterpret_cast<const __m128i*>(kLuts.compress_right8[mask_hi])));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(ptr - 8), packed_hi);
    ptr -= std::popcount(mask_hi);

    const __m128i packed_lo = _mm_shuffle_epi8(
        lo16_lo, _mm_load_si128(reinterpret_cast<const __m128i*>(kLuts.compress_right8[mask_lo])));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(ptr - 8), packed_lo);
    ptr -= std::popcount(mask_lo);

    s_hi = _mm256_blendv_epi8(s_hi, _mm256_srli_epi32(s_hi, 16), need_hi);
    s_lo = _mm256_blendv_epi8(s_lo, _mm256_srli_epi32(s_lo, 16), need_lo);

    // Interleaved reciprocal multiplies + 32-bit variable shifts for hi & lo.
    const __m256i pe_hi = _mm256_mul_epu32(s_hi, rcp_hi);
    const __m256i pe_lo = _mm256_mul_epu32(s_lo, rcp_lo);
    const __m256i po_hi = _mm256_mul_epu32(
        _mm256_srli_epi64(s_hi, 32), _mm256_srli_epi64(rcp_hi, 32));
    const __m256i po_lo = _mm256_mul_epu32(
        _mm256_srli_epi64(s_lo, 32), _mm256_srli_epi64(rcp_lo, 32));

    const __m256i hi32_hi = _mm256_blend_epi32(_mm256_srli_epi64(pe_hi, 32), po_hi, 0xAA);
    const __m256i hi32_lo = _mm256_blend_epi32(_mm256_srli_epi64(pe_lo, 32), po_lo, 0xAA);

    __m256i q_hi = _mm256_srlv_epi32(hi32_hi, _mm256_srli_epi32(meta_hi, 24));
    __m256i q_lo = _mm256_srlv_epi32(hi32_lo, _mm256_srli_epi32(meta_lo, 24));
    q_hi = _mm256_blendv_epi8(q_hi, s_hi, _mm256_cmpeq_epi32(freq_hi, v_one));
    q_lo = _mm256_blendv_epi8(q_lo, s_lo, _mm256_cmpeq_epi32(freq_lo, v_one));

    const __m256i start_hi = _mm256_and_si256(_mm256_srli_epi32(meta_hi, 12), v_mask12);
    const __m256i start_lo = _mm256_and_si256(_mm256_srli_epi32(meta_lo, 12), v_mask12);
    s_hi = _mm256_add_epi32(
        s_hi, _mm256_add_epi32(_mm256_mullo_epi32(q_hi, _mm256_sub_epi32(v_scale, freq_hi)), start_hi));
    s_lo = _mm256_add_epi32(
        s_lo, _mm256_add_epi32(_mm256_mullo_epi32(q_lo, _mm256_sub_epi32(v_scale, freq_lo)), start_lo));
  }

  _mm256_storeu_si256(reinterpret_cast<__m256i*>(states + 0), s_lo);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(states + 8), s_hi);
  return ptr;
}

SHURIKEN_RANS_AVX2
const uint16_t* DecodeAVX2_16(const uint16_t* dec_ptr, const uint16_t* dec_limit,
                              const uint32_t decode_table[kProbScale],
                              uint32_t states[kNumLanes],
                              uint8_t* dst, size_t n_vec) noexcept {
  __m256i s_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(states + 0));
  __m256i s_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(states + 8));

  const __m256i v_mask = _mm256_set1_epi32(static_cast<int>(kProbMask));
  const __m256i v_L = _mm256_set1_epi32(static_cast<int>(kRansL));
  const __m256i v_pack8_256 = _mm256_setr_epi8(
      3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, 3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1);
  const int* tbl_ptr = reinterpret_cast<const int*>(decode_table);

  size_t step = 0;
  while (step < n_vec) {
    const size_t avail_words = static_cast<size_t>(dec_limit - dec_ptr);
    const size_t safe_steps = std::min(n_vec - step, avail_words / kNumLanes);
    const size_t batch_end = step + (safe_steps > 0 ? safe_steps : 1);

    for (; step < batch_end; ++step) {
      const __m256i e_lo = _mm256_i32gather_epi32(
          tbl_ptr, _mm256_and_si256(s_lo, v_mask), 4);
      const __m256i e_hi = _mm256_i32gather_epi32(
          tbl_ptr, _mm256_and_si256(s_hi, v_mask), 4);

      const __m256i sh_lo = _mm256_shuffle_epi8(e_lo, v_pack8_256);
      const __m256i sh_hi = _mm256_shuffle_epi8(e_hi, v_pack8_256);
      const __m128i b_lo = _mm_or_si128(_mm256_castsi256_si128(sh_lo),
                                        _mm256_extracti128_si256(sh_lo, 1));
      const __m128i b_hi = _mm_or_si128(_mm256_castsi256_si128(sh_hi),
                                        _mm256_extracti128_si256(sh_hi, 1));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + step * kNumLanes),
                       _mm_unpacklo_epi64(b_lo, b_hi));

      s_lo = _mm256_add_epi32(
          _mm256_mullo_epi32(_mm256_and_si256(e_lo, v_mask), _mm256_srli_epi32(s_lo, kProbBits)),
          _mm256_and_si256(_mm256_srli_epi32(e_lo, 12), v_mask));
      s_hi = _mm256_add_epi32(
          _mm256_mullo_epi32(_mm256_and_si256(e_hi, v_mask), _mm256_srli_epi32(s_hi, kProbBits)),
          _mm256_and_si256(_mm256_srli_epi32(e_hi, 12), v_mask));

      const __m256i need_lo = _mm256_cmpgt_epi32(v_L, s_lo);
      const __m256i need_hi = _mm256_cmpgt_epi32(v_L, s_hi);
      const unsigned mask_lo = static_cast<unsigned>(
          _mm256_movemask_ps(_mm256_castsi256_ps(need_lo)));
      const unsigned mask_hi = static_cast<unsigned>(
          _mm256_movemask_ps(_mm256_castsi256_ps(need_hi)));

      const __m128i raw_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dec_ptr));
      dec_ptr += std::popcount(mask_lo);
      const __m128i raw_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dec_ptr));
      dec_ptr += std::popcount(mask_hi);

      const __m256i w_lo = _mm256_cvtepu16_epi32(_mm_shuffle_epi8(
          raw_lo, _mm_load_si128(reinterpret_cast<const __m128i*>(kLuts.expand8[mask_lo]))));
      const __m256i w_hi = _mm256_cvtepu16_epi32(_mm_shuffle_epi8(
          raw_hi, _mm_load_si128(reinterpret_cast<const __m128i*>(kLuts.expand8[mask_hi]))));

      s_lo = _mm256_blendv_epi8(s_lo, _mm256_or_si256(_mm256_slli_epi32(s_lo, 16), w_lo), need_lo);
      s_hi = _mm256_blendv_epi8(s_hi, _mm256_or_si256(_mm256_slli_epi32(s_hi, 16), w_hi), need_hi);
    }

    if (dec_ptr > dec_limit) return nullptr;
  }

  _mm256_storeu_si256(reinterpret_cast<__m256i*>(states + 0), s_lo);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(states + 8), s_hi);
  return dec_ptr;
}

// ============================================================================
// Branchless AVX-512BW/VL Kernels (1 x 16 lanes in a single ZMM register)
// ============================================================================

SHURIKEN_RANS_AVX512
uint16_t* EncodeAVX512_16(const uint8_t* src, size_t n_vec,
                          const EncTables& enc,
                          uint32_t states[kNumLanes],
                          uint16_t* enc_end) noexcept {
  __m512i state = _mm512_loadu_si512(states);
  const __m512i v_mask12 = _mm512_set1_epi32(static_cast<int>(kProbMask));
  const __m512i v_scale = _mm512_set1_epi32(static_cast<int>(kProbScale));
  const __m512i v_one = _mm512_set1_epi32(1);
  uint16_t* ptr = enc_end;

  for (size_t step = n_vec; step-- > 0;) {
    const __m512i v_sym = _mm512_cvtepu8_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + step * kNumLanes)));
    const __m512i v_meta = _mm512_i32gather_epi32(v_sym, enc.meta, 4);
    const __m512i v_rcp = _mm512_i32gather_epi32(v_sym, enc.rcp, 4);

    const __m512i v_freq = _mm512_and_si512(v_meta, v_mask12);
    const __m512i v_start = _mm512_and_si512(_mm512_srli_epi32(v_meta, 12), v_mask12);
    const __m512i v_shift32 = _mm512_srli_epi32(v_meta, 24);
    const __m512i v_max = _mm512_slli_epi32(v_freq, kMaxStateShift);

    const __mmask16 m = _mm512_cmpge_epu32_mask(state, v_max);
    const unsigned cnt = static_cast<unsigned>(std::popcount(static_cast<unsigned>(m)));
    const __m512i comp32 = _mm512_maskz_compress_epi32(m, state);
    const __m256i comp16 = _mm512_cvtepi32_epi16(comp32);
    ptr -= cnt;
    const __mmask16 store_mask = static_cast<__mmask16>((1u << cnt) - 1u);
    _mm256_mask_storeu_epi16(ptr, store_mask, comp16);

    state = _mm512_mask_srli_epi32(state, m, state, 16);

    const __m512i p_even = _mm512_mul_epu32(state, v_rcp);
    const __m512i p_odd = _mm512_mul_epu32(
        _mm512_srli_epi64(state, 32), _mm512_srli_epi64(v_rcp, 32));
    const __m512i hi32 = _mm512_mask_mov_epi32(
        _mm512_srli_epi64(p_even, 32), static_cast<__mmask16>(0xAAAAu), p_odd);
    const __mmask16 is_one = _mm512_cmpeq_epi32_mask(v_freq, v_one);
    const __m512i v_q = _mm512_mask_mov_epi32(
        _mm512_srlv_epi32(hi32, v_shift32), is_one, state);

    const __m512i v_cmpl = _mm512_sub_epi32(v_scale, v_freq);
    state = _mm512_add_epi32(
        state, _mm512_add_epi32(_mm512_mullo_epi32(v_q, v_cmpl), v_start));
  }

  _mm512_storeu_si512(states, state);
  return ptr;
}

SHURIKEN_RANS_AVX512
const uint16_t* DecodeAVX512_16(const uint16_t* dec_ptr, const uint16_t* dec_limit,
                                const uint32_t decode_table[kProbScale],
                                uint32_t states[kNumLanes],
                                uint8_t* dst, size_t n_vec) noexcept {
  __m512i state = _mm512_loadu_si512(states);
  const __m512i v_mask = _mm512_set1_epi32(static_cast<int>(kProbMask));
  const __m512i v_L = _mm512_set1_epi32(static_cast<int>(kRansL));

  size_t step = 0;
  while (step < n_vec) {
    const size_t avail_words = static_cast<size_t>(dec_limit - dec_ptr);
    const size_t safe_steps = std::min(n_vec - step, avail_words / kNumLanes);
    const size_t batch_end = step + (safe_steps > 0 ? safe_steps : 1);

    for (; step < batch_end; ++step) {
      const __m512i v_slot = _mm512_and_si512(state, v_mask);
      const __m512i v_entry = _mm512_i32gather_epi32(v_slot, decode_table, 4);

      const __m128i syms16 = _mm512_cvtepi32_epi8(_mm512_srli_epi32(v_entry, 24));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + step * kNumLanes), syms16);

      const __m512i v_bias = _mm512_and_si512(_mm512_srli_epi32(v_entry, 12), v_mask);
      const __m512i v_freq = _mm512_and_si512(v_entry, v_mask);
      state = _mm512_add_epi32(
          _mm512_mullo_epi32(v_freq, _mm512_srli_epi32(state, kProbBits)), v_bias);

      const __mmask16 m = _mm512_cmplt_epu32_mask(state, v_L);
      const __m256i raw16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dec_ptr));
      const __m512i raw32 = _mm512_cvtepu16_epi32(raw16);
      const __m512i expanded = _mm512_maskz_expand_epi32(m, raw32);
      state = _mm512_mask_or_epi32(state, m, _mm512_slli_epi32(state, 16), expanded);
      dec_ptr += std::popcount(static_cast<unsigned>(m));
    }

    if (dec_ptr > dec_limit) return nullptr;
  }

  _mm512_storeu_si512(states, state);
  return dec_ptr;
}

#endif  // SHURIKEN_RANS_X86

// Append a single compressed chunk to `out` using zero-init resize_and_overwrite.
void AppendCompressedChunk(const uint8_t* chunk, size_t chunk_len,
                           simd::IsaTier tier, std::string* out) {
  const size_t old_size = out->size();
  uint16_t freqs[256];
  uint8_t single_sym = 0;
  const uint32_t unique = NormalizeFrequencies(chunk, chunk_len, freqs, &single_sym);

  if (unique == 1) {
    out->resize_and_overwrite(old_size + 10, [&](char* buf, size_t) -> size_t {
      auto* p = reinterpret_cast<uint8_t*>(buf + old_size);
      p[0] = kModeConst;
      WriteLE32(p + 1, static_cast<uint32_t>(chunk_len));
      WriteLE32(p + 5, 1u);
      p[9] = single_sym;
      return old_size + 10;
    });
    return;
  }

  if (chunk_len < 64) {
    out->resize_and_overwrite(old_size + 9 + chunk_len, [&](char* buf, size_t) -> size_t {
      auto* p = reinterpret_cast<uint8_t*>(buf + old_size);
      p[0] = kModeRaw;
      WriteLE32(p + 1, static_cast<uint32_t>(chunk_len));
      WriteLE32(p + 5, static_cast<uint32_t>(chunk_len));
      std::memcpy(p + 9, chunk, chunk_len);
      return old_size + 9 + chunk_len;
    });
    return;
  }

  EncTables enc;
  BuildEncodeTable(freqs, &enc);

  alignas(64) uint32_t states[kNumLanes];
  for (size_t i = 0; i < kNumLanes; ++i)
    states[i] = kRansL;

  thread_local std::vector<uint16_t> word_buf;
  if (word_buf.size() < chunk_len + 64)
    word_buf.resize(chunk_len + 64, 0);

  const size_t n_vec = chunk_len / kNumLanes;
  const size_t tail_len = chunk_len % kNumLanes;
  uint16_t* enc_end = word_buf.data() + word_buf.size() - 32;
  uint16_t* enc_start = nullptr;

#if SHURIKEN_RANS_X86
  switch (tier) {
    case simd::IsaTier::AVX512:
      enc_start = EncodeAVX512_16(chunk, n_vec, enc, states, enc_end);
      break;
    case simd::IsaTier::AVX2:
      enc_start = EncodeAVX2_16(chunk, n_vec, enc, states, enc_end);
      break;
    case simd::IsaTier::SSE42:
      enc_start = EncodeSSE42_16(chunk, n_vec, enc.sym, states, enc_end);
      break;
    default:
      enc_start = EncodeScalar16(chunk, n_vec, enc.sym, states, enc_end);
      break;
  }
#else
  (void)tier;
  enc_start = EncodeScalar16(chunk, n_vec, enc.sym, states, enc_end);
#endif

  const size_t num_words = static_cast<size_t>(enc_end - enc_start);
  const size_t payload_bytes = 2 + unique * 3 + kNumLanes * 4 + 4 +
                               tail_len + num_words * 2;

  if (payload_bytes < chunk_len) {
    const size_t total = old_size + 9 + payload_bytes;
    out->resize_and_overwrite(total, [&](char* buf, size_t) -> size_t {
      auto* p = reinterpret_cast<uint8_t*>(buf + old_size);
      *p++ = kModeRans16;
      WriteLE32(p, static_cast<uint32_t>(chunk_len)); p += 4;
      WriteLE32(p, static_cast<uint32_t>(payload_bytes)); p += 4;
      WriteLE16(p, static_cast<uint16_t>(unique)); p += 2;
      for (int s = 0; s < 256; ++s) {
        if (freqs[s] > 0) {
          *p++ = static_cast<uint8_t>(s);
          WriteLE16(p, freqs[s]); p += 2;
        }
      }
      std::memcpy(p, states, kNumLanes * sizeof(uint32_t));
      p += kNumLanes * sizeof(uint32_t);
      WriteLE32(p, static_cast<uint32_t>(num_words)); p += 4;
      if (tail_len > 0) {
        std::memcpy(p, chunk + n_vec * kNumLanes, tail_len);
        p += tail_len;
      }
      if (num_words > 0) {
        std::memcpy(p, enc_start, num_words * sizeof(uint16_t));
        p += num_words * sizeof(uint16_t);
      }
      return total;
    });
  } else {
    const size_t total = old_size + 9 + chunk_len;
    out->resize_and_overwrite(total, [&](char* buf, size_t) -> size_t {
      auto* p = reinterpret_cast<uint8_t*>(buf + old_size);
      p[0] = kModeRaw;
      WriteLE32(p + 1, static_cast<uint32_t>(chunk_len));
      WriteLE32(p + 5, static_cast<uint32_t>(chunk_len));
      std::memcpy(p + 9, chunk, chunk_len);
      return total;
    });
  }
}

void CompressSingleChunk(const uint8_t* chunk, size_t chunk_len,
                         simd::IsaTier tier, std::string* out) {
  out->clear();
  AppendCompressedChunk(chunk, chunk_len, tier, out);
}

struct ChunkDesc {
  uint8_t mode;
  uint32_t raw_len;
  uint32_t payload_len;
  const uint8_t* payload;
  size_t raw_offset;
};

bool DecompressSingleChunk(const ChunkDesc& desc, const uint8_t* stream_end,
                           uint8_t* dst, simd::IsaTier tier) {
  const uint8_t* ip = desc.payload;
  const uint8_t* iend = desc.payload + desc.payload_len;

  if (desc.mode == kModeRaw) {
    if (desc.payload_len != desc.raw_len) return false;
    std::memcpy(dst, ip, desc.raw_len);
    return true;
  }

  if (desc.mode == kModeConst) {
    if (desc.payload_len != 1) return false;
    std::memset(dst, *ip, desc.raw_len);
    return true;
  }

  if (desc.mode != kModeRans16 || desc.payload_len < 2) return false;

  const uint16_t unique = ReadLE16(ip);
  ip += 2;
  if (unique == 0 || unique > 256 ||
      static_cast<size_t>(iend - ip) < static_cast<size_t>(unique) * 3 + kNumLanes * 4 + 4) {
    return false;
  }

  uint16_t freqs[256] = {};
  for (uint16_t u = 0; u < unique; ++u) {
    uint8_t sym = *ip++;
    uint16_t f = ReadLE16(ip);
    ip += 2;
    if (f == 0 || freqs[sym] != 0) return false;
    freqs[sym] = f;
  }

  alignas(64) uint32_t decode_table[kProbScale];
#if SHURIKEN_RANS_X86
  const bool tbl_ok = (tier >= simd::IsaTier::AVX2)
                          ? BuildDecodeTableAVX2(freqs, decode_table)
                          : BuildDecodeTableScalar(freqs, decode_table);
#else
  const bool tbl_ok = BuildDecodeTableScalar(freqs, decode_table);
#endif
  if (!tbl_ok) return false;

  alignas(64) uint32_t states[kNumLanes];
  std::memcpy(states, ip, kNumLanes * sizeof(uint32_t));
  ip += kNumLanes * sizeof(uint32_t);
  for (size_t i = 0; i < kNumLanes; ++i) {
    if (states[i] < kRansL || states[i] >= (1u << 31)) return false;
  }
  const uint32_t num_words = ReadLE32(ip);
  ip += 4;

  const size_t n_vec = desc.raw_len / kNumLanes;
  const size_t tail_len = desc.raw_len % kNumLanes;
  const size_t word_bytes = static_cast<size_t>(num_words) * sizeof(uint16_t);
  if (static_cast<size_t>(iend - ip) != tail_len + word_bytes) return false;

  const uint8_t* tail_ptr = ip;
  ip += tail_len;

  thread_local std::vector<uint16_t> padded_words;
  const uint16_t* dec_ptr = nullptr;
  const uint16_t* dec_limit = nullptr;
  if (static_cast<size_t>(stream_end - ip) >= word_bytes + 32) {
    dec_ptr = reinterpret_cast<const uint16_t*>(ip);
    dec_limit = dec_ptr + num_words;
  } else {
    padded_words.assign(num_words + 16, 0);
    if (word_bytes > 0)
      std::memcpy(padded_words.data(), ip, word_bytes);
    dec_ptr = padded_words.data();
    dec_limit = dec_ptr + num_words;
  }

  const uint16_t* end_ptr = nullptr;
#if SHURIKEN_RANS_X86
  switch (tier) {
    case simd::IsaTier::AVX512:
      end_ptr = DecodeAVX512_16(dec_ptr, dec_limit, decode_table, states, dst, n_vec);
      break;
    case simd::IsaTier::AVX2:
      end_ptr = DecodeAVX2_16(dec_ptr, dec_limit, decode_table, states, dst, n_vec);
      break;
    case simd::IsaTier::SSE42:
      end_ptr = DecodeSSE42_16(dec_ptr, dec_limit, decode_table, states, dst, n_vec);
      break;
    default:
      end_ptr = DecodeScalar16(dec_ptr, dec_limit, decode_table, states, dst, n_vec);
      break;
  }
#else
  (void)tier;
  end_ptr = DecodeScalar16(dec_ptr, dec_limit, decode_table, states, dst, n_vec);
#endif
  if (end_ptr != dec_limit) return false;
  for (size_t i = 0; i < kNumLanes; ++i) {
    if (states[i] != kRansL) return false;
  }
  if (tail_len > 0) {
    std::memcpy(dst + n_vec * kNumLanes, tail_ptr, tail_len);
  }
  return true;
}

// Choose deterministic chunk size independent of ISA tier so all tiers
// produce byte-identical compressed streams.
size_t SelectChunkSize(size_t src_len, size_t threads) noexcept {
  if (src_len <= kMinChunkSize * 2) return kMinChunkSize;
  const size_t target_chunks = std::max<size_t>(threads * 2, 4);
  size_t cs = (src_len + target_chunks - 1) / target_chunks;
  cs = (cs + kNumLanes - 1) & ~(kNumLanes - 1);
  return std::clamp(cs, kMinChunkSize, kMaxChunkSize);
}

bool CompressCore(const void* src, size_t src_len, std::string* out,
                  size_t max_payload_size, bool with_header,
                  simd::IsaTier tier) {
  if (!out) return false;
  out->clear();
  if (src_len == 0) {
    if (with_header) return false;
    return true;
  }

  if (max_payload_size == 0)
    max_payload_size = src_len - (src_len / 12);

  const auto* in = static_cast<const uint8_t*>(src);
  auto& pool = RansThreadPool::Instance();
  const size_t chunk_size = SelectChunkSize(src_len, pool.TotalThreads());
  const size_t num_chunks = (src_len + chunk_size - 1) / chunk_size;
  const size_t hdr_len = with_header ? kHeaderSize : 0;

  if (num_chunks == 1) {
    std::string single;
    CompressSingleChunk(in, src_len, tier, &single);
    if (single.size() >= max_payload_size) return false;
    if (!with_header) {
      *out = std::move(single);
      return true;
    }
    const size_t total = hdr_len + single.size();
    out->resize_and_overwrite(total, [&](char* buf, size_t) -> size_t {
      auto* p = reinterpret_cast<uint8_t*>(buf);
      std::memcpy(p, kMagic, 4);
      WriteLE64(p + 4, static_cast<uint64_t>(src_len));
      std::memcpy(p + hdr_len, single.data(), single.size());
      return total;
    });
    return true;
  }

  std::vector<std::string> chunks(num_chunks);
  pool.ParallelFor(num_chunks, [&](size_t c) {
    const size_t offset = c * chunk_size;
    const size_t len = std::min(chunk_size, src_len - offset);
    CompressSingleChunk(in + offset, len, tier, &chunks[c]);
  });

  std::vector<size_t> offsets(num_chunks);
  size_t payload_total = 0;
  for (size_t c = 0; c < num_chunks; ++c) {
    offsets[c] = payload_total;
    payload_total += chunks[c].size();
  }
  if (payload_total >= max_payload_size) return false;

  const size_t total = hdr_len + payload_total;
  out->resize_and_overwrite(total, [&](char* buf, size_t) -> size_t {
    if (with_header) {
      auto* p = reinterpret_cast<uint8_t*>(buf);
      std::memcpy(p, kMagic, 4);
      WriteLE64(p + 4, static_cast<uint64_t>(src_len));
    }
    char* base = buf + hdr_len;
    if (payload_total >= (256u << 10)) {
      pool.ParallelFor(num_chunks, [&](size_t c) {
        std::memcpy(base + offsets[c], chunks[c].data(), chunks[c].size());
      });
    } else {
      for (size_t c = 0; c < num_chunks; ++c) {
        std::memcpy(base + offsets[c], chunks[c].data(), chunks[c].size());
      }
    }
    return total;
  });
  return true;
}

bool DecompressBlockImpl(const void* src, size_t src_len,
                         size_t expected_raw_len, std::string* out,
                         simd::IsaTier tier) {
  if (!out) return false;
  out->clear();
  if (expected_raw_len == 0) return src_len == 0;

  const auto* in = static_cast<const uint8_t*>(src);
  const uint8_t* ip = in;
  const uint8_t* iend = in + src_len;

  std::vector<ChunkDesc> descs;
  descs.reserve((expected_raw_len + kMinChunkSize - 1) / kMinChunkSize);
  size_t raw_offset = 0;

  while (raw_offset < expected_raw_len) {
    if (static_cast<size_t>(iend - ip) < 9) return false;
    ChunkDesc d;
    d.mode = *ip++;
    d.raw_len = ReadLE32(ip);
    ip += 4;
    d.payload_len = ReadLE32(ip);
    ip += 4;
    if (d.raw_len == 0 || raw_offset + d.raw_len > expected_raw_len ||
        static_cast<size_t>(iend - ip) < d.payload_len) {
      return false;
    }
    d.payload = ip;
    d.raw_offset = raw_offset;
    ip += d.payload_len;
    raw_offset += d.raw_len;
    descs.push_back(d);
  }
  if (ip != iend) return false;

  bool ok = true;
  out->resize_and_overwrite(expected_raw_len, [&](char* buf, size_t) -> size_t {
    auto* op = reinterpret_cast<uint8_t*>(buf);
    if (descs.size() == 1) {
      ok = DecompressSingleChunk(descs[0], iend, op, tier);
    } else {
      std::atomic<bool> par_ok{true};
      RansThreadPool::Instance().ParallelFor(descs.size(), [&](size_t c) {
        if (!par_ok.load(std::memory_order_relaxed)) return;
        if (!DecompressSingleChunk(descs[c], iend, op + descs[c].raw_offset, tier)) {
          par_ok.store(false, std::memory_order_relaxed);
        }
      });
      ok = par_ok.load(std::memory_order_acquire);
    }
    return ok ? expected_raw_len : 0;
  });

  if (!ok) {
    out->clear();
    return false;
  }
  return true;
}

}  // namespace

bool CompressBlock(const void* src, size_t src_len, std::string* out,
                   size_t max_output_size) {
  return CompressCore(src, src_len, out, max_output_size, /*with_header=*/false,
                      simd::ActiveIsaTier());
}

bool DecompressBlock(const void* src, size_t src_len, size_t expected_raw_len,
                     std::string* out) {
  return DecompressBlockImpl(src, src_len, expected_raw_len, out,
                             simd::ActiveIsaTier());
}

void EncodeStream(const uint8_t* src, size_t len, std::string* out) {
  const simd::IsaTier tier = simd::ActiveIsaTier();
  size_t offset = 0;
  while (offset < len) {
    const size_t chunk_len = std::min(kMaxChunkSize, len - offset);
    AppendCompressedChunk(src + offset, chunk_len, tier, out);
    offset += chunk_len;
  }
}

bool DecodeStream(const uint8_t** src, const uint8_t* src_end, uint8_t* dst,
                  size_t raw_len) {
  if (raw_len == 0) return true;
  const simd::IsaTier tier = simd::ActiveIsaTier();
  const uint8_t* ip = *src;
  size_t raw_offset = 0;
  while (raw_offset < raw_len) {
    if (static_cast<size_t>(src_end - ip) < 9) return false;
    ChunkDesc d;
    d.mode = *ip++;
    d.raw_len = ReadLE32(ip); ip += 4;
    d.payload_len = ReadLE32(ip); ip += 4;
    if (d.raw_len == 0 || raw_offset + d.raw_len > raw_len ||
        static_cast<size_t>(src_end - ip) < d.payload_len) {
      return false;
    }
    d.payload = ip;
    d.raw_offset = raw_offset;
    ip += d.payload_len;
    if (!DecompressSingleChunk(d, src_end, dst + raw_offset, tier))
      return false;
    raw_offset += d.raw_len;
  }
  *src = ip;
  return true;
}

void ParallelFor(size_t count, const std::function<void(size_t)>& fn) {
  RansThreadPool::Instance().ParallelFor(count, fn);
}

bool CompressWithHeaderTier(const void* src, size_t src_len, std::string* out,
                            simd::IsaTier tier) {
  if (!out || src_len < 64) {
    if (out) out->clear();
    return false;
  }
  const size_t max_payload = (src_len > kHeaderSize + 16)
                                 ? (src_len - (src_len / 12) - kHeaderSize)
                                 : 0;
  if (max_payload == 0) {
    out->clear();
    return false;
  }
  return CompressCore(src, src_len, out, max_payload, /*with_header=*/true, tier);
}

bool CompressWithHeader(const void* src, size_t src_len, std::string* out) {
  return CompressWithHeaderTier(src, src_len, out, simd::ActiveIsaTier());
}

bool IsCompressedBlob(const void* data, size_t len) noexcept {
  return data != nullptr && len >= kHeaderSize &&
         std::memcmp(data, kMagic, 4) == 0;
}

bool DecompressWithHeaderTier(const void* data, size_t len, std::string* out,
                              simd::IsaTier tier) {
  if (!IsCompressedBlob(data, len) || !out)
    return false;
  const auto* p = static_cast<const uint8_t*>(data);
  const uint64_t raw_size = ReadLE64(p + 4);
  if (raw_size > (512ULL << 20))  // 512 MiB sanity cap
    return false;
  return DecompressBlockImpl(p + kHeaderSize, len - kHeaderSize,
                             static_cast<size_t>(raw_size), out, tier);
}

bool DecompressWithHeader(const void* data, size_t len, std::string* out) {
  return DecompressWithHeaderTier(data, len, out, simd::ActiveIsaTier());
}

}  // namespace shuriken::rans
