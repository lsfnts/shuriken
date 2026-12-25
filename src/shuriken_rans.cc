// Shuriken: Zero-dependency cascading branchless 16-way interleaved rANS
// compressor/decompressor (AVX-512BW -> AVX2 -> SSE4.2 -> Scalar).

#include "shuriken_rans.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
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
inline constexpr uint32_t kRansL = 1u << 16;                   // 65536
inline constexpr size_t kNumLanes = 16;
inline constexpr size_t kChunkSize = 65536;                    // 64 KiB adaptive blocks

inline constexpr uint8_t kModeRaw = 0;
inline constexpr uint8_t kModeConst = 1;
inline constexpr uint8_t kModeRans16 = 2;

struct EncSym {
  uint32_t freq;       // 1..4095
  uint32_t start;      // 0..4095
  uint32_t max_state;  // freq << 20
  uint32_t rcp_freq;   // exact reciprocal multiplier
  uint32_t rcp_shift;  // 31..43
};

// L1-hot SoA + AoS encode tables (2 KiB for SIMD 2-gather: meta + rcp).
// meta[s] = (rcp_shift << 24) | (start << 12) | freq.
struct EncTables {
  alignas(64) uint32_t meta[256];
  alignas(64) uint32_t rcp[256];
  EncSym sym[256];
};

// Decode table entry packed into a single uint32_t (16 KiB total, L1-resident):
//   bits 31..24: symbol (0..255)
//   bits 23..12: bias = slot - start[sym] (0..4095)
//   bits 11..0:  freq (1..4095)
inline constexpr uint32_t PackDecodeEntry(uint8_t sym, uint32_t bias,
                                          uint32_t freq) noexcept {
  return (static_cast<uint32_t>(sym) << 24) | (bias << 12) | freq;
}

inline void AppendLE16(std::string& out, uint16_t v) {
  char buf[2];
  std::memcpy(buf, &v, 2);
  out.append(buf, 2);
}

inline void AppendLE32(std::string& out, uint32_t v) {
  char buf[4];
  std::memcpy(buf, &v, 4);
  out.append(buf, 4);
}

inline void AppendLE64(std::string& out, uint64_t v) {
  char buf[8];
  std::memcpy(buf, &v, 8);
  out.append(buf, 8);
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
// ExpandLut8[mask]: expands active uint16_t words from front of a 128-bit load
// into their matching 16-bit lane positions (0..7); inactive lanes become 0.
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
// Returns number of unique symbols (0 if len == 0).
uint32_t NormalizeFrequencies(const uint8_t* data, size_t len,
                              uint16_t freqs[256], uint8_t* single_sym) {
  uint32_t h0[256] = {};
  uint32_t h1[256] = {};
  uint32_t h2[256] = {};
  uint32_t h3[256] = {};

  size_t i = 0;
  for (; i + 4 <= len; i += 4) {
    ++h0[data[i + 0]];
    ++h1[data[i + 1]];
    ++h2[data[i + 2]];
    ++h3[data[i + 3]];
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

  // Adjust sum to exact kProbScale (4096) by modifying highest-count symbols.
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
    if (f == 1) {
      rcp = 0x80000000u;
      sh = 31;
    } else if (f > 1) {
      uint32_t k = static_cast<uint32_t>(std::bit_width(f - 1u));
      sh = 31u + k;
      rcp = static_cast<uint32_t>(((1ULL << sh) + f - 1u) / f);
    }
    enc->sym[s].freq = f;
    enc->sym[s].start = cum;
    enc->sym[s].max_state = f << 20;
    enc->sym[s].rcp_freq = rcp;
    enc->sym[s].rcp_shift = sh;
    enc->meta[s] = (sh << 24) | (cum << 12) | f;
    enc->rcp[s] = rcp;
    cum += f;
  }
}

bool BuildDecodeTable(const uint16_t freqs[256], uint32_t decode_table[kProbScale]) noexcept {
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
    // Write lanes 15 down to 0 so emitted words sit in ascending lane order 0..15.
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
  for (size_t step = 0; step < n_vec; ++step) {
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

  const __m128i v_sign = _mm_set1_epi32(static_cast<int>(0x80000000u));
  const __m128i v_max_m1 = _mm_set_epi32(
      static_cast<int>(e3.max_state - 1u), static_cast<int>(e2.max_state - 1u),
      static_cast<int>(e1.max_state - 1u), static_cast<int>(e0.max_state - 1u));

  const __m128i v_need = _mm_cmpgt_epi32(_mm_xor_si128(state, v_sign),
                                         _mm_xor_si128(v_max_m1, v_sign));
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
  const __m128i v_sign = _mm_set1_epi32(static_cast<int>(0x80000000u));
  const __m128i v_L_bias = _mm_set1_epi32(static_cast<int>(kRansL ^ 0x80000000u));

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

  const __m128i v_need = _mm_cmpgt_epi32(v_L_bias, _mm_xor_si128(state, v_sign));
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

  for (size_t step = 0; step < n_vec; ++step) {
    uint8_t* row = dst + step * kNumLanes;
    s0 = DecodeStepSSE42(s0, decode_table, dec_ptr, row + 0);
    s1 = DecodeStepSSE42(s1, decode_table, dec_ptr, row + 4);
    s2 = DecodeStepSSE42(s2, decode_table, dec_ptr, row + 8);
    s3 = DecodeStepSSE42(s3, decode_table, dec_ptr, row + 12);
    if (dec_ptr > dec_limit) return nullptr;
  }

  _mm_storeu_si128(reinterpret_cast<__m128i*>(states + 0), s0);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(states + 4), s1);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(states + 8), s2);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(states + 12), s3);
  return dec_ptr;
}

// ============================================================================
// Branchless AVX2 Kernels (2 x 8 lanes)
// ============================================================================

SHURIKEN_RANS_AVX2
inline __m256i EncodeStepAVX2(__m256i state, const uint8_t* syms8,
                              const EncTables& enc, uint16_t*& ptr) noexcept {
  const __m256i v_sym = _mm256_cvtepu8_epi32(
      _mm_loadl_epi64(reinterpret_cast<const __m128i*>(syms8)));
  const __m256i v_meta = _mm256_i32gather_epi32(
      reinterpret_cast<const int*>(enc.meta), v_sym, 4);
  const __m256i v_rcp = _mm256_i32gather_epi32(
      reinterpret_cast<const int*>(enc.rcp), v_sym, 4);

  const __m256i v_mask12 = _mm256_set1_epi32(static_cast<int>(kProbMask));
  const __m256i v_freq = _mm256_and_si256(v_meta, v_mask12);
  const __m256i v_start = _mm256_and_si256(_mm256_srli_epi32(v_meta, 12), v_mask12);
  const __m256i v_shift = _mm256_srli_epi32(v_meta, 24);

  const __m256i v_sign = _mm256_set1_epi32(static_cast<int>(0x80000000u));
  const __m256i v_max_m1 = _mm256_sub_epi32(
      _mm256_slli_epi32(v_freq, 20), _mm256_set1_epi32(1));

  const __m256i v_need = _mm256_cmpgt_epi32(_mm256_xor_si256(state, v_sign),
                                            _mm256_xor_si256(v_max_m1, v_sign));
  const unsigned mask = static_cast<unsigned>(
      _mm256_movemask_ps(_mm256_castsi256_ps(v_need)));

  const __m128i v_pack16 = _mm_setr_epi8(
      0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
  const __m128i lo16 = _mm_unpacklo_epi64(
      _mm_shuffle_epi8(_mm256_castsi256_si128(state), v_pack16),
      _mm_shuffle_epi8(_mm256_extracti128_si256(state, 1), v_pack16));
  const __m128i packed = _mm_shuffle_epi8(
      lo16, _mm_load_si128(reinterpret_cast<const __m128i*>(kLuts.compress_right8[mask])));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(ptr - 8), packed);
  ptr -= std::popcount(mask);

  state = _mm256_blendv_epi8(state, _mm256_srli_epi32(state, 16), v_need);

  const __m256i v_sh_even = _mm256_and_si256(v_shift, _mm256_set1_epi64x(0xFFFFFFFFLL));
  const __m256i v_sh_odd = _mm256_srli_epi64(v_shift, 32);
  const __m256i q_even = _mm256_srlv_epi64(_mm256_mul_epu32(state, v_rcp), v_sh_even);
  const __m256i q_odd = _mm256_srlv_epi64(
      _mm256_mul_epu32(_mm256_srli_epi64(state, 32), _mm256_srli_epi64(v_rcp, 32)),
      v_sh_odd);
  const __m256i v_q = _mm256_blend_epi32(q_even, _mm256_slli_epi64(q_odd, 32), 0xAA);

  const __m256i v_cmpl = _mm256_sub_epi32(_mm256_set1_epi32(static_cast<int>(kProbScale)), v_freq);
  return _mm256_add_epi32(state, _mm256_add_epi32(_mm256_mullo_epi32(v_q, v_cmpl), v_start));
}

SHURIKEN_RANS_AVX2
uint16_t* EncodeAVX2_16(const uint8_t* src, size_t n_vec,
                        const EncTables& enc,
                        uint32_t states[kNumLanes],
                        uint16_t* enc_end) noexcept {
  __m256i s_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(states + 0));
  __m256i s_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(states + 8));

  uint16_t* ptr = enc_end;
  for (size_t step = n_vec; step-- > 0;) {
    const uint8_t* row = src + step * kNumLanes;
    s_hi = EncodeStepAVX2(s_hi, row + 8, enc, ptr);
    s_lo = EncodeStepAVX2(s_lo, row + 0, enc, ptr);
  }

  _mm256_storeu_si256(reinterpret_cast<__m256i*>(states + 0), s_lo);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(states + 8), s_hi);
  return ptr;
}

SHURIKEN_RANS_AVX2
inline __m256i DecodeStepAVX2(__m256i state, const uint32_t decode_table[kProbScale],
                              const uint16_t*& ptr, uint8_t* dst8) noexcept {
  const __m256i v_mask = _mm256_set1_epi32(static_cast<int>(kProbMask));
  const __m256i v_sign = _mm256_set1_epi32(static_cast<int>(0x80000000u));
  const __m256i v_L_bias = _mm256_set1_epi32(static_cast<int>(kRansL ^ 0x80000000u));

  const __m256i v_slot = _mm256_and_si256(state, v_mask);
  const __m256i v_entry = _mm256_i32gather_epi32(
      reinterpret_cast<const int*>(decode_table), v_slot, 4);

  // Extract top byte (symbol) from each of the 8 uint32_t entries.
  const __m128i v_pack8 = _mm_setr_epi8(
      3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
  const __m128i syms8 = _mm_unpacklo_epi32(
      _mm_shuffle_epi8(_mm256_castsi256_si128(v_entry), v_pack8),
      _mm_shuffle_epi8(_mm256_extracti128_si256(v_entry, 1), v_pack8));
  _mm_storel_epi64(reinterpret_cast<__m128i*>(dst8), syms8);

  const __m256i v_bias = _mm256_and_si256(_mm256_srli_epi32(v_entry, 12), v_mask);
  const __m256i v_freq = _mm256_and_si256(v_entry, v_mask);
  state = _mm256_add_epi32(_mm256_mullo_epi32(v_freq, _mm256_srli_epi32(state, kProbBits)), v_bias);

  const __m256i v_need = _mm256_cmpgt_epi32(v_L_bias, _mm256_xor_si256(state, v_sign));
  const unsigned mask = static_cast<unsigned>(
      _mm256_movemask_ps(_mm256_castsi256_ps(v_need)));
  const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
  const __m128i words16 = _mm_shuffle_epi8(
      raw16, _mm_load_si128(reinterpret_cast<const __m128i*>(kLuts.expand8[mask])));
  const __m256i words32 = _mm256_cvtepu16_epi32(words16);
  const __m256i shifted = _mm256_or_si256(_mm256_slli_epi32(state, 16), words32);
  state = _mm256_blendv_epi8(state, shifted, v_need);
  ptr += std::popcount(mask);
  return state;
}

SHURIKEN_RANS_AVX2
const uint16_t* DecodeAVX2_16(const uint16_t* dec_ptr, const uint16_t* dec_limit,
                              const uint32_t decode_table[kProbScale],
                              uint32_t states[kNumLanes],
                              uint8_t* dst, size_t n_vec) noexcept {
  __m256i s_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(states + 0));
  __m256i s_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(states + 8));

  for (size_t step = 0; step < n_vec; ++step) {
    uint8_t* row = dst + step * kNumLanes;
    s_lo = DecodeStepAVX2(s_lo, decode_table, dec_ptr, row + 0);
    s_hi = DecodeStepAVX2(s_hi, decode_table, dec_ptr, row + 8);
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
  const __m512i v_lo32 = _mm512_set1_epi64(0xFFFFFFFFLL);
  uint16_t* ptr = enc_end;

  for (size_t step = n_vec; step-- > 0;) {
    const __m512i v_sym = _mm512_cvtepu8_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + step * kNumLanes)));
    const __m512i v_meta = _mm512_i32gather_epi32(v_sym, enc.meta, 4);
    const __m512i v_rcp = _mm512_i32gather_epi32(v_sym, enc.rcp, 4);

    const __m512i v_freq = _mm512_and_si512(v_meta, v_mask12);
    const __m512i v_start = _mm512_and_si512(_mm512_srli_epi32(v_meta, 12), v_mask12);
    const __m512i v_shift = _mm512_srli_epi32(v_meta, 24);
    const __m512i v_max = _mm512_slli_epi32(v_freq, 20);

    const __mmask16 m = _mm512_cmpge_epu32_mask(state, v_max);
    const unsigned cnt = static_cast<unsigned>(std::popcount(static_cast<unsigned>(m)));
    const __m512i comp32 = _mm512_maskz_compress_epi32(m, state);
    const __m256i comp16 = _mm512_cvtepi32_epi16(comp32);
    ptr -= cnt;
    const __mmask16 store_mask = static_cast<__mmask16>((1u << cnt) - 1u);
    _mm256_mask_storeu_epi16(ptr, store_mask, comp16);

    state = _mm512_mask_srli_epi32(state, m, state, 16);

    const __m512i q_even = _mm512_srlv_epi64(
        _mm512_mul_epu32(state, v_rcp), _mm512_and_si512(v_shift, v_lo32));
    const __m512i q_odd = _mm512_srlv_epi64(
        _mm512_mul_epu32(_mm512_srli_epi64(state, 32), _mm512_srli_epi64(v_rcp, 32)),
        _mm512_srli_epi64(v_shift, 32));
    const __m512i v_q = _mm512_mask_mov_epi32(
        q_even, static_cast<__mmask16>(0xAAAAu), _mm512_slli_epi64(q_odd, 32));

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

  for (size_t step = 0; step < n_vec; ++step) {
    const __m512i v_slot = _mm512_and_si512(state, v_mask);
    const __m512i v_entry = _mm512_i32gather_epi32(v_slot, decode_table, 4);

    // Truncate top byte of all 16 lanes to 16 bytes in one instruction.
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
    if (dec_ptr > dec_limit) return nullptr;
  }

  _mm512_storeu_si512(states, state);
  return dec_ptr;
}

#endif  // SHURIKEN_RANS_X86

bool CompressBlockImpl(const void* src, size_t src_len, std::string* out,
                       size_t max_output_size, simd::IsaTier tier) {
  if (!out) return false;
  out->clear();
  if (src_len == 0) return true;

  if (max_output_size == 0)
    max_output_size = src_len - (src_len / 12);  // ~92% threshold

  const auto* in = static_cast<const uint8_t*>(src);
  out->reserve(std::min(src_len, max_output_size) + 64);

  // Scratch buffer for one 64 KiB block's 16-bit renormalization words.
  // Worst case: 1 uint16_t per symbol + 32 guard words at front and back.
  std::vector<uint16_t> word_buf(kChunkSize + 64, 0);

  size_t pos = 0;
  while (pos < src_len) {
    const size_t chunk_len = std::min(kChunkSize, src_len - pos);
    const uint8_t* chunk = in + pos;

    uint16_t freqs[256];
    uint8_t single_sym = 0;
    const uint32_t unique = NormalizeFrequencies(chunk, chunk_len, freqs, &single_sym);

    if (unique == 1) {
      out->push_back(static_cast<char>(kModeConst));
      AppendLE32(*out, static_cast<uint32_t>(chunk_len));
      out->push_back(static_cast<char>(single_sym));
    } else if (chunk_len < 64) {
      out->push_back(static_cast<char>(kModeRaw));
      AppendLE32(*out, static_cast<uint32_t>(chunk_len));
      out->append(reinterpret_cast<const char*>(chunk), chunk_len);
    } else {
      EncTables enc;
      BuildEncodeTable(freqs, &enc);

      alignas(64) uint32_t states[kNumLanes];
      for (size_t i = 0; i < kNumLanes; ++i)
        states[i] = kRansL;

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
      // Encoded chunk size:
      // 1 (mode) + 4 (chunk_len) + 2 (unique) + 3*unique (sym+freq) +
      // 64 (16 states) + 4 (num_words) + tail_len + 2*num_words.
      const size_t rans_bytes = 1 + 4 + 2 + unique * 3 + kNumLanes * 4 + 4 +
                                tail_len + num_words * 2;
      const size_t raw_bytes = 1 + 4 + chunk_len;

      if (rans_bytes < raw_bytes) {
        out->push_back(static_cast<char>(kModeRans16));
        AppendLE32(*out, static_cast<uint32_t>(chunk_len));
        AppendLE16(*out, static_cast<uint16_t>(unique));
        for (int s = 0; s < 256; ++s) {
          if (freqs[s] > 0) {
            out->push_back(static_cast<char>(static_cast<uint8_t>(s)));
            AppendLE16(*out, freqs[s]);
          }
        }
        for (size_t i = 0; i < kNumLanes; ++i)
          AppendLE32(*out, states[i]);
        AppendLE32(*out, static_cast<uint32_t>(num_words));
        if (tail_len > 0) {
          out->append(reinterpret_cast<const char*>(chunk + n_vec * kNumLanes),
                      tail_len);
        }
        if (num_words > 0) {
          out->append(reinterpret_cast<const char*>(enc_start),
                      num_words * sizeof(uint16_t));
        }
      } else {
        out->push_back(static_cast<char>(kModeRaw));
        AppendLE32(*out, static_cast<uint32_t>(chunk_len));
        out->append(reinterpret_cast<const char*>(chunk), chunk_len);
      }
    }

    if (out->size() >= max_output_size) {
      out->clear();
      return false;
    }
    pos += chunk_len;
  }

  return out->size() < max_output_size;
}

bool DecompressBlockImpl(const void* src, size_t src_len,
                         size_t expected_raw_len, std::string* out,
                         simd::IsaTier tier) {
  if (!out) return false;
  out->clear();
  if (expected_raw_len == 0) return src_len == 0;

  out->resize(expected_raw_len);
  const auto* in = static_cast<const uint8_t*>(src);
  const uint8_t* ip = in;
  const uint8_t* iend = in + src_len;
  auto* op = reinterpret_cast<uint8_t*>(out->data());
  size_t produced = 0;

  alignas(64) uint32_t decode_table[kProbScale];
  std::vector<uint16_t> padded_words;

  while (produced < expected_raw_len) {
    if (static_cast<size_t>(iend - ip) < 5) {
      out->clear();
      return false;
    }
    const uint8_t mode = *ip++;
    const uint32_t chunk_len = ReadLE32(ip);
    ip += 4;

    if (chunk_len == 0 || produced + chunk_len > expected_raw_len) {
      out->clear();
      return false;
    }

    if (mode == kModeRaw) {
      if (static_cast<size_t>(iend - ip) < chunk_len) {
        out->clear();
        return false;
      }
      std::memcpy(op + produced, ip, chunk_len);
      ip += chunk_len;
      produced += chunk_len;
    } else if (mode == kModeConst) {
      if (ip >= iend) {
        out->clear();
        return false;
      }
      std::memset(op + produced, *ip++, chunk_len);
      produced += chunk_len;
    } else if (mode == kModeRans16) {
      if (static_cast<size_t>(iend - ip) < 2) {
        out->clear();
        return false;
      }
      const uint16_t unique = ReadLE16(ip);
      ip += 2;
      if (unique == 0 || unique > 256 ||
          static_cast<size_t>(iend - ip) < static_cast<size_t>(unique) * 3 + kNumLanes * 4 + 4) {
        out->clear();
        return false;
      }

      uint16_t freqs[256] = {};
      for (uint16_t u = 0; u < unique; ++u) {
        uint8_t sym = *ip++;
        uint16_t f = ReadLE16(ip);
        ip += 2;
        if (f == 0 || freqs[sym] != 0) {
          out->clear();
          return false;
        }
        freqs[sym] = f;
      }
      if (!BuildDecodeTable(freqs, decode_table)) {
        out->clear();
        return false;
      }

      alignas(64) uint32_t states[kNumLanes];
      for (size_t i = 0; i < kNumLanes; ++i) {
        states[i] = ReadLE32(ip);
        ip += 4;
      }
      const uint32_t num_words = ReadLE32(ip);
      ip += 4;

      const size_t n_vec = chunk_len / kNumLanes;
      const size_t tail_len = chunk_len % kNumLanes;
      const size_t word_bytes = static_cast<size_t>(num_words) * sizeof(uint16_t);
      if (static_cast<size_t>(iend - ip) < tail_len + word_bytes) {
        out->clear();
        return false;
      }

      const uint8_t* tail_ptr = ip;
      ip += tail_len;

      // Ensure at least 32 bytes of readable padding past the end of the word stream
      // so branchless 16/32-byte SIMD loads never read out of bounds.
      const uint16_t* dec_ptr = nullptr;
      const uint16_t* dec_limit = nullptr;
      if (static_cast<size_t>(iend - ip) >= word_bytes + 32) {
        dec_ptr = reinterpret_cast<const uint16_t*>(ip);
        dec_limit = dec_ptr + num_words;
      } else {
        padded_words.assign(num_words + 16, 0);
        if (word_bytes > 0)
          std::memcpy(padded_words.data(), ip, word_bytes);
        dec_ptr = padded_words.data();
        dec_limit = dec_ptr + num_words;
      }
      ip += word_bytes;

      const uint16_t* end_ptr = nullptr;
#if SHURIKEN_RANS_X86
      switch (tier) {
        case simd::IsaTier::AVX512:
          end_ptr = DecodeAVX512_16(dec_ptr, dec_limit, decode_table, states,
                                    op + produced, n_vec);
          break;
        case simd::IsaTier::AVX2:
          end_ptr = DecodeAVX2_16(dec_ptr, dec_limit, decode_table, states,
                                  op + produced, n_vec);
          break;
        case simd::IsaTier::SSE42:
          end_ptr = DecodeSSE42_16(dec_ptr, dec_limit, decode_table, states,
                                   op + produced, n_vec);
          break;
        default:
          end_ptr = DecodeScalar16(dec_ptr, dec_limit, decode_table, states,
                                   op + produced, n_vec);
          break;
      }
#else
      (void)tier;
      end_ptr = DecodeScalar16(dec_ptr, dec_limit, decode_table, states,
                               op + produced, n_vec);
#endif
      if (end_ptr != dec_limit) {
        out->clear();
        return false;
      }
      // Verify all 16 lane states returned cleanly to kRansL.
      for (size_t i = 0; i < kNumLanes; ++i) {
        if (states[i] != kRansL) {
          out->clear();
          return false;
        }
      }
      if (tail_len > 0) {
        std::memcpy(op + produced + n_vec * kNumLanes, tail_ptr, tail_len);
      }
      produced += chunk_len;
    } else {
      out->clear();
      return false;
    }
  }

  if (ip != iend) {
    out->clear();
    return false;
  }
  return true;
}

}  // namespace

bool CompressBlock(const void* src, size_t src_len, std::string* out,
                   size_t max_output_size) {
  return CompressBlockImpl(src, src_len, out, max_output_size,
                           simd::ActiveIsaTier());
}

bool DecompressBlock(const void* src, size_t src_len, size_t expected_raw_len,
                     std::string* out) {
  return DecompressBlockImpl(src, src_len, expected_raw_len, out,
                             simd::ActiveIsaTier());
}

bool CompressWithHeaderTier(const void* src, size_t src_len, std::string* out,
                            simd::IsaTier tier) {
  if (!out) return false;
  out->clear();
  if (src_len < 64) return false;

  std::string payload;
  const size_t max_payload = (src_len > kHeaderSize + 16)
                                 ? (src_len - (src_len / 12) - kHeaderSize)
                                 : 0;
  if (max_payload == 0 ||
      !CompressBlockImpl(src, src_len, &payload, max_payload, tier)) {
    return false;
  }

  out->reserve(kHeaderSize + payload.size());
  out->append(kMagic, 4);
  AppendLE64(*out, static_cast<uint64_t>(src_len));
  out->append(payload);
  return true;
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
