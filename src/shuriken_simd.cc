// Shuriken: Beyond-SOTA Ninja-compatible build executor.
// Cascading multi-ISA SIMD engine implementation.

#include "shuriken_simd.h"

#include <atomic>
#include <bit>
#include <cstring>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define SHURIKEN_ARCH_X86 1
#include <immintrin.h>
#if !defined(_MSC_VER)
#include <cpuid.h>
#endif
#else
#define SHURIKEN_ARCH_X86 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define SHURIKEN_ARCH_ARM64 1
#include <arm_neon.h>
#else
#define SHURIKEN_ARCH_ARM64 0
#endif

namespace shuriken::simd {

namespace {

#if SHURIKEN_ARCH_X86

inline void CpuId(int leaf, int subleaf, int regs[4]) noexcept {
#if defined(_MSC_VER)
  __cpuidex(regs, leaf, subleaf);
#else
  __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

inline uint64_t ReadXcr0() noexcept {
#if defined(_MSC_VER)
  return _xgetbv(0);
#else
  uint32_t eax = 0, edx = 0;
  __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
  return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}

IsaTier DetectIsaTier() noexcept {
  int regs[4] = {0, 0, 0, 0};
  CpuId(0, 0, regs);
  int max_leaf = regs[0];
  if (max_leaf < 1)
    return IsaTier::Scalar;

  CpuId(1, 0, regs);
  const bool has_sse42 = (regs[2] & (1 << 20)) != 0;
  const bool has_osxsave = (regs[2] & (1 << 27)) != 0;
  const bool has_avx = (regs[2] & (1 << 28)) != 0;

  if (!has_sse42)
    return IsaTier::Scalar;

  if (has_osxsave && has_avx && max_leaf >= 7) {
    const uint64_t xcr0 = ReadXcr0();
    const bool os_avx = (xcr0 & 0x6) == 0x6;
    const bool os_avx512 = (xcr0 & 0xE6) == 0xE6;

    CpuId(7, 0, regs);
    const bool has_avx2 = (regs[1] & (1 << 5)) != 0;
    const bool has_avx512f = (regs[1] & (1 << 16)) != 0;
    const bool has_avx512bw = (regs[1] & (1 << 30)) != 0;
    const bool has_avx512vl = (regs[1] & (1U << 31)) != 0;

    if (os_avx512 && has_avx512f && has_avx512bw && has_avx512vl)
      return IsaTier::AVX512;
    if (os_avx && has_avx2)
      return IsaTier::AVX2;
  }

  return IsaTier::SSE42;
}

#elif SHURIKEN_ARCH_ARM64

IsaTier DetectIsaTier() noexcept {
  return IsaTier::NEON;
}

#else

IsaTier DetectIsaTier() noexcept {
  return IsaTier::Scalar;
}

#endif

// Portable 64x64 -> 128-bit multiply-xor mix (wyhash/rapidhash core primitive).
inline uint64_t MumMix(uint64_t a, uint64_t b) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
  uint64_t hi = 0;
  uint64_t lo = _umul128(a, b, &hi);
  return lo ^ hi;
#elif defined(__SIZEOF_INT128__)
  __uint128_t r = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
  return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
#else
  uint64_t al = a & 0xFFFFFFFFULL, ah = a >> 32;
  uint64_t bl = b & 0xFFFFFFFFULL, bh = b >> 32;
  uint64_t p0 = al * bl;
  uint64_t p1 = al * bh;
  uint64_t p2 = ah * bl;
  uint64_t p3 = ah * bh;
  uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
  uint64_t lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
  uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
  return lo ^ hi;
#endif
}

inline uint64_t ReadLE64(const uint8_t* p) noexcept {
  uint64_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint32_t ReadLE32(const uint8_t* p) noexcept {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

static constexpr uint64_t kS0 = 0x2d358dccaa6c78a5ULL;
static constexpr uint64_t kS1 = 0x8bb84b93962eacc9ULL;
static constexpr uint64_t kS2 = 0x4b33a62ed433d4a3ULL;
static constexpr uint64_t kS3 = 0x4d5a2da51de1aa47ULL;

#if SHURIKEN_ARCH_X86

#if defined(__GNUC__) || defined(__clang__)
#define SHURIKEN_TARGET_SSE42 __attribute__((target("sse4.2")))
#define SHURIKEN_TARGET_AVX2 __attribute__((target("avx2")))
#define SHURIKEN_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl")))
#else
#define SHURIKEN_TARGET_SSE42
#define SHURIKEN_TARGET_AVX2
#define SHURIKEN_TARGET_AVX512
#endif

SHURIKEN_TARGET_SSE42
void ToLowerAsciiSSE42(char* dst, const char* src, size_t len) noexcept {
  const __m128i v_a = _mm_set1_epi8('A' - 1);
  const __m128i v_z = _mm_set1_epi8('Z' + 1);
  const __m128i v_diff = _mm_set1_epi8(32);

  size_t i = 0;
  for (; i + 16 <= len; i += 16) {
    __m128i chunk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    __m128i ge_a = _mm_cmpgt_epi8(chunk, v_a);
    __m128i le_z = _mm_cmpgt_epi8(v_z, chunk);
    __m128i is_upper = _mm_and_si128(ge_a, le_z);
    __m128i lowered = _mm_add_epi8(chunk, _mm_and_si128(is_upper, v_diff));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), lowered);
  }
  ToLowerAsciiScalar(dst + i, src + i, len - i);
}

SHURIKEN_TARGET_AVX2
void ToLowerAsciiAVX2(char* dst, const char* src, size_t len) noexcept {
  const __m256i v_a = _mm256_set1_epi8('A' - 1);
  const __m256i v_z = _mm256_set1_epi8('Z' + 1);
  const __m256i v_diff = _mm256_set1_epi8(32);

  size_t i = 0;
  for (; i + 32 <= len; i += 32) {
    __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    __m256i ge_a = _mm256_cmpgt_epi8(chunk, v_a);
    __m256i le_z = _mm256_cmpgt_epi8(v_z, chunk);
    __m256i is_upper = _mm256_and_si256(ge_a, le_z);
    __m256i lowered = _mm256_add_epi8(chunk, _mm256_and_si256(is_upper, v_diff));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), lowered);
  }
  if (i + 16 <= len) {
    ToLowerAsciiSSE42(dst + i, src + i, len - i);
  } else {
    ToLowerAsciiScalar(dst + i, src + i, len - i);
  }
}

#if defined(__AVX512BW__) || defined(_MSC_VER)
SHURIKEN_TARGET_AVX512
void ToLowerAsciiAVX512(char* dst, const char* src, size_t len) noexcept {
  const __m512i v_a = _mm512_set1_epi8('A');
  const __m512i v_z = _mm512_set1_epi8('Z');
  const __m512i v_diff = _mm512_set1_epi8(32);

  size_t i = 0;
  for (; i + 64 <= len; i += 64) {
    __m512i chunk = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + i));
    __mmask64 ge_a = _mm512_cmpge_epi8_mask(chunk, v_a);
    __mmask64 le_z = _mm512_cmple_epi8_mask(chunk, v_z);
    __mmask64 is_upper = ge_a & le_z;
    __m512i lowered = _mm512_mask_add_epi8(chunk, is_upper, chunk, v_diff);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), lowered);
  }
  if (i < len) {
    ToLowerAsciiAVX2(dst + i, src + i, len - i);
  }
}
#endif

SHURIKEN_TARGET_SSE42
bool IsFastCanonicalRelativePathSSE42(const char* path, size_t len) noexcept {
  if (len == 0 || path[0] == '/' || path[len - 1] == '/')
    return false;

  const __m128i v_bslash = _mm_set1_epi8('\\');
  const __m128i v_dot = _mm_set1_epi8('.');
  const __m128i v_slash = _mm_set1_epi8('/');

  size_t i = 0;
  uint32_t prev_ended_with_slash = 0;
  for (; i + 16 <= len; i += 16) {
    __m128i chunk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(path + i));
    __m128i bad = _mm_or_si128(_mm_cmpeq_epi8(chunk, v_bslash),
                               _mm_cmpeq_epi8(chunk, v_dot));
    if (_mm_movemask_epi8(bad) != 0)
      return false;
    uint32_t smask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(chunk, v_slash)));
    if ((smask & ((smask << 1) | prev_ended_with_slash)) != 0)
      return false;
    prev_ended_with_slash = (smask >> 15) & 1U;
  }
  bool prev_slash = prev_ended_with_slash != 0;
  for (; i < len; ++i) {
    char c = path[i];
    if (c == '\\' || c == '.')
      return false;
    bool is_slash = (c == '/');
    if (is_slash && prev_slash)
      return false;
    prev_slash = is_slash;
  }
  return true;
}

SHURIKEN_TARGET_AVX2
bool IsFastCanonicalRelativePathAVX2(const char* path, size_t len) noexcept {
  if (len == 0 || path[0] == '/' || path[len - 1] == '/')
    return false;

  const __m256i v_bslash = _mm256_set1_epi8('\\');
  const __m256i v_dot = _mm256_set1_epi8('.');
  const __m256i v_slash = _mm256_set1_epi8('/');

  size_t i = 0;
  uint32_t prev_ended_with_slash = 0;
  for (; i + 32 <= len; i += 32) {
    __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(path + i));
    __m256i bad = _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v_bslash),
                                  _mm256_cmpeq_epi8(chunk, v_dot));
    if (_mm256_movemask_epi8(bad) != 0)
      return false;
    uint32_t smask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, v_slash)));
    if ((smask & ((smask << 1) | prev_ended_with_slash)) != 0)
      return false;
    prev_ended_with_slash = (smask >> 31) & 1U;
  }
  bool prev_slash = prev_ended_with_slash != 0;
  for (; i < len; ++i) {
    char c = path[i];
    if (c == '\\' || c == '.')
      return false;
    bool is_slash = (c == '/');
    if (is_slash && prev_slash)
      return false;
    prev_slash = is_slash;
  }
  return true;
}

#if defined(__AVX512BW__) || defined(_MSC_VER)
SHURIKEN_TARGET_AVX512
bool IsFastCanonicalRelativePathAVX512(const char* path, size_t len) noexcept {
  if (len == 0 || path[0] == '/' || path[len - 1] == '/')
    return false;

  const __m512i v_bslash = _mm512_set1_epi8('\\');
  const __m512i v_dot = _mm512_set1_epi8('.');
  const __m512i v_slash = _mm512_set1_epi8('/');

  size_t i = 0;
  uint64_t prev_ended_with_slash = 0;
  for (; i + 64 <= len; i += 64) {
    __m512i chunk = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(path + i));
    __mmask64 bad = _mm512_cmpeq_epi8_mask(chunk, v_bslash) |
                    _mm512_cmpeq_epi8_mask(chunk, v_dot);
    if (bad != 0)
      return false;
    uint64_t smask = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(chunk, v_slash));
    if ((smask & ((smask << 1) | prev_ended_with_slash)) != 0)
      return false;
    prev_ended_with_slash = (smask >> 63) & 1ULL;
  }
  if (i == 0)
    return IsFastCanonicalRelativePathAVX2(path, len);

  bool prev_slash = prev_ended_with_slash != 0;
  for (; i < len; ++i) {
    char c = path[i];
    if (c == '\\' || c == '.')
      return false;
    bool is_slash = (c == '/');
    if (is_slash && prev_slash)
      return false;
    prev_slash = is_slash;
  }
  return true;
}
#endif

inline unsigned CountTrailingZeros32(uint32_t mask) noexcept {
#if defined(_MSC_VER)
  unsigned long idx = 0;
  _BitScanForward(&idx, mask);
  return static_cast<unsigned>(idx);
#else
  return static_cast<unsigned>(__builtin_ctz(mask));
#endif
}

inline unsigned CountTrailingZeros64(uint64_t mask) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
  unsigned long idx = 0;
  _BitScanForward64(&idx, mask);
  return static_cast<unsigned>(idx);
#elif defined(_MSC_VER)
  if (static_cast<uint32_t>(mask) != 0)
    return CountTrailingZeros32(static_cast<uint32_t>(mask));
  return 32 + CountTrailingZeros32(static_cast<uint32_t>(mask >> 32));
#else
  return static_cast<unsigned>(__builtin_ctzll(mask));
#endif
}

SHURIKEN_TARGET_SSE42
const char* FindByteSSE42(const char* data, size_t len, char needle) noexcept {
  const __m128i v_needle = _mm_set1_epi8(needle);
  size_t i = 0;
  for (; i + 16 <= len; i += 16) {
    __m128i chunk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i));
    uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(chunk, v_needle)));
    if (mask != 0)
      return data + i + CountTrailingZeros32(mask);
  }
  return FindByteScalar(data + i, len - i, needle);
}

SHURIKEN_TARGET_AVX2
const char* FindByteAVX2(const char* data, size_t len, char needle) noexcept {
  const __m256i v_needle = _mm256_set1_epi8(needle);
  size_t i = 0;
  for (; i + 32 <= len; i += 32) {
    __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
    uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, v_needle)));
    if (mask != 0)
      return data + i + CountTrailingZeros32(mask);
  }
  return FindByteSSE42(data + i, len - i, needle);
}

#if defined(__AVX512BW__) || defined(_MSC_VER)
SHURIKEN_TARGET_AVX512
const char* FindByteAVX512(const char* data, size_t len, char needle) noexcept {
  const __m512i v_needle = _mm512_set1_epi8(needle);
  size_t i = 0;
  for (; i + 64 <= len; i += 64) {
    __m512i chunk = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(data + i));
    uint64_t mask = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(chunk, v_needle));
    if (mask != 0)
      return data + i + CountTrailingZeros64(mask);
  }
  return FindByteAVX2(data + i, len - i, needle);
}
#endif

// Vectorized 4-lane 64-bit stripe accumulator for ContentHash128.
// Produces bit-identical results to the scalar 4-lane loop!
SHURIKEN_TARGET_AVX2
void AccumulateStripesAVX2(const uint8_t* p, size_t blocks,
                           uint64_t acc[4]) noexcept {
  __m256i v_acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc));
  const __m256i v_mul = _mm256_set_epi64x(
      static_cast<int64_t>(kS3), static_cast<int64_t>(kS2),
      static_cast<int64_t>(kS1), static_cast<int64_t>(kS0));

  for (size_t b = 0; b < blocks; ++b) {
    __m256i data = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + b * 32));
    // Portable 32x32->64 bit lane multiply + XOR rotation (exact parity with scalar).
    __m256i xored = _mm256_xor_si256(v_acc, data);
    __m256i lo_prod = _mm256_mul_epu32(xored, v_mul);
    __m256i hi_part = _mm256_srli_epi64(xored, 32);
    __m256i hi_prod = _mm256_mul_epu32(hi_part, _mm256_srli_epi64(v_mul, 32));
    v_acc = _mm256_xor_si256(
        _mm256_add_epi64(v_acc, lo_prod),
        _mm256_xor_si256(_mm256_slli_epi64(hi_prod, 1),
                         _mm256_srli_epi64(data, 17)));
  }
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc), v_acc);
}

#endif  // SHURIKEN_ARCH_X86

void AccumulateStripesScalar(const uint8_t* p, size_t blocks,
                             uint64_t acc[4]) noexcept {
  const uint64_t mul[4] = {kS0, kS1, kS2, kS3};
  for (size_t b = 0; b < blocks; ++b) {
    for (int lane = 0; lane < 4; ++lane) {
      uint64_t d = ReadLE64(p + b * 32 + lane * 8);
      uint64_t x = acc[lane] ^ d;
      uint64_t lo_prod = (x & 0xFFFFFFFFULL) * (mul[lane] & 0xFFFFFFFFULL);
      uint64_t hi_prod = (x >> 32) * (mul[lane] >> 32);
      acc[lane] = (acc[lane] + lo_prod) ^ ((hi_prod << 1) ^ (d >> 17));
    }
  }
}

Digest128 FinalizeContentHash(const uint8_t* p, size_t len, uint64_t seed,
                              bool use_avx2) noexcept {
  uint64_t acc[4] = {
      seed ^ kS0 ^ static_cast<uint64_t>(len),
      seed ^ kS1,
      seed ^ kS2,
      seed ^ kS3 ^ (static_cast<uint64_t>(len) * kS0),
  };

  const size_t blocks = len / 32;
  if (blocks > 0) {
#if SHURIKEN_ARCH_X86
    if (use_avx2) {
      AccumulateStripesAVX2(p, blocks, acc);
    } else {
      AccumulateStripesScalar(p, blocks, acc);
    }
#else
    (void)use_avx2;
    AccumulateStripesScalar(p, blocks, acc);
#endif
  }

  const uint8_t* tail = p + blocks * 32;
  const size_t rem = len & 31;

  uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
  if (rem >= 24) {
    t0 = ReadLE64(tail);
    t1 = ReadLE64(tail + 8);
    t2 = ReadLE64(tail + 16);
    t3 = ReadLE64(p + len - 8);
  } else if (rem >= 16) {
    t0 = ReadLE64(tail);
    t1 = ReadLE64(tail + 8);
    t2 = ReadLE64(p + len - 8);
  } else if (rem >= 8) {
    t0 = ReadLE64(tail);
    t1 = ReadLE64(p + len - 8);
  } else if (rem >= 4) {
    t0 = ReadLE32(tail);
    t1 = ReadLE32(p + len - 4);
  } else if (rem > 0) {
    t0 = (static_cast<uint64_t>(tail[0]) << 16) |
         (static_cast<uint64_t>(tail[rem >> 1]) << 8) |
         static_cast<uint64_t>(tail[rem - 1]);
  }

  // Use other constants than the initial acc[] values: if they cancel out, a
  // zero tail word multiplies the data in the other operand away.
  uint64_t h0 = MumMix(acc[0] ^ t0 ^ kS1, acc[1] ^ t1 ^ kS2);
  uint64_t h1 = MumMix(acc[2] ^ t2 ^ kS3, acc[3] ^ t3 ^ kS0);

  Digest128 out;
  out.lo = MumMix(h0 ^ static_cast<uint64_t>(len), h1 ^ kS0);
  out.hi = MumMix(h1 ^ static_cast<uint64_t>(len), h0 ^ kS2);
  return out;
}

}  // namespace

std::string Digest128::ToHex() const {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(32, '0');
  uint64_t v = hi;
  for (int i = 15; i >= 0; --i) {
    out[i] = kHex[v & 0xF];
    v >>= 4;
  }
  v = lo;
  for (int i = 31; i >= 16; --i) {
    out[i] = kHex[v & 0xF];
    v >>= 4;
  }
  return out;
}

bool Digest128::FromHex(const char* hex, size_t len, Digest128* out) {
  if (len != 32 || !hex || !out)
    return false;
  uint64_t hi = 0, lo = 0;
  auto parse_nibble = [](char c, uint64_t* nib) -> bool {
    if (c >= '0' && c <= '9') { *nib = static_cast<uint64_t>(c - '0'); return true; }
    if (c >= 'a' && c <= 'f') { *nib = static_cast<uint64_t>(c - 'a' + 10); return true; }
    if (c >= 'A' && c <= 'F') { *nib = static_cast<uint64_t>(c - 'A' + 10); return true; }
    return false;
  };
  for (int i = 0; i < 16; ++i) {
    uint64_t nib = 0;
    if (!parse_nibble(hex[i], &nib))
      return false;
    hi = (hi << 4) | nib;
  }
  for (int i = 16; i < 32; ++i) {
    uint64_t nib = 0;
    if (!parse_nibble(hex[i], &nib))
      return false;
    lo = (lo << 4) | nib;
  }
  out->hi = hi;
  out->lo = lo;
  return true;
}

IsaTier ActiveIsaTier() noexcept {
  static const IsaTier kTier = DetectIsaTier();
  return kTier;
}

const char* ActiveIsaName() noexcept {
  switch (ActiveIsaTier()) {
    case IsaTier::AVX512: return "AVX-512BW";
    case IsaTier::AVX2:   return "AVX2";
    case IsaTier::SSE42:  return "SSE4.2";
    case IsaTier::NEON:   return "NEON";
    case IsaTier::Scalar: return "Scalar";
  }
  return "Scalar";
}

void ToLowerAsciiScalar(char* dst, const char* src, size_t len) noexcept {
  for (size_t i = 0; i < len; ++i) {
    unsigned char c = static_cast<unsigned char>(src[i]);
    dst[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c + 32) : c);
  }
}

void ToLowerAscii(char* dst, const char* src, size_t len) noexcept {
  if (len < 16) {
    ToLowerAsciiScalar(dst, src, len);
    return;
  }
#if SHURIKEN_ARCH_X86
  switch (ActiveIsaTier()) {
#if defined(__AVX512BW__) || defined(_MSC_VER)
    case IsaTier::AVX512:
      if (len >= 64) {
        ToLowerAsciiAVX512(dst, src, len);
        return;
      }
      [[fallthrough]];
#endif
    case IsaTier::AVX2:
      if (len >= 32) {
        ToLowerAsciiAVX2(dst, src, len);
        return;
      }
      [[fallthrough]];
    case IsaTier::SSE42:
      ToLowerAsciiSSE42(dst, src, len);
      return;
    default:
      break;
  }
#elif SHURIKEN_ARCH_ARM64
  const uint8x16_t v_a = vdupq_n_u8('A');
  const uint8x16_t v_z = vdupq_n_u8('Z');
  const uint8x16_t v_diff = vdupq_n_u8(32);
  size_t i = 0;
  for (; i + 16 <= len; i += 16) {
    uint8x16_t chunk = vld1q_u8(reinterpret_cast<const uint8_t*>(src + i));
    uint8x16_t is_upper = vandq_u8(vcgeq_u8(chunk, v_a), vcleq_u8(chunk, v_z));
    vst1q_u8(reinterpret_cast<uint8_t*>(dst + i),
             vaddq_u8(chunk, vandq_u8(is_upper, v_diff)));
  }
  ToLowerAsciiScalar(dst + i, src + i, len - i);
  return;
#endif
  ToLowerAsciiScalar(dst, src, len);
}

bool IsFastCanonicalRelativePathScalar(const char* path, size_t len) noexcept {
  if (len == 0 || path[0] == '/' || path[len - 1] == '/')
    return false;
  bool prev_slash = false;
  for (size_t i = 0; i < len; ++i) {
    char c = path[i];
    if (c == '\\' || c == '.')
      return false;
    bool is_slash = (c == '/');
    if (is_slash && prev_slash)
      return false;
    prev_slash = is_slash;
  }
  return true;
}

bool IsFastCanonicalRelativePath(const char* path, size_t len) noexcept {
  if (len < 16)
    return IsFastCanonicalRelativePathScalar(path, len);
#if SHURIKEN_ARCH_X86
  switch (ActiveIsaTier()) {
#if defined(__AVX512BW__) || defined(_MSC_VER)
    case IsaTier::AVX512:
      if (len >= 64)
        return IsFastCanonicalRelativePathAVX512(path, len);
      [[fallthrough]];
#endif
    case IsaTier::AVX2:
      if (len >= 32)
        return IsFastCanonicalRelativePathAVX2(path, len);
      [[fallthrough]];
    case IsaTier::SSE42:
      return IsFastCanonicalRelativePathSSE42(path, len);
    default:
      break;
  }
#endif
  return IsFastCanonicalRelativePathScalar(path, len);
}

const char* FindByteScalar(const char* data, size_t len, char needle) noexcept {
  if (len == 0)
    return nullptr;
  return static_cast<const char*>(std::memchr(data, static_cast<unsigned char>(needle), len));
}

const char* FindByte(const char* data, size_t len, char needle) noexcept {
  if (len < 16)
    return FindByteScalar(data, len, needle);
#if SHURIKEN_ARCH_X86
  switch (ActiveIsaTier()) {
#if defined(__AVX512BW__) || defined(_MSC_VER)
    case IsaTier::AVX512:
      if (len >= 64)
        return FindByteAVX512(data, len, needle);
      [[fallthrough]];
#endif
    case IsaTier::AVX2:
      if (len >= 32)
        return FindByteAVX2(data, len, needle);
      [[fallthrough]];
    case IsaTier::SSE42:
      return FindByteSSE42(data, len, needle);
    default:
      break;
  }
#endif
  return FindByteScalar(data, len, needle);
}

size_t CountByteScalar(const char* data, size_t len, char needle) noexcept {
  size_t count = 0;
  for (size_t i = 0; i < len; ++i)
    count += (data[i] == needle) ? 1u : 0u;
  return count;
}

#if SHURIKEN_ARCH_X86

SHURIKEN_TARGET_SSE42
size_t CountByteSSE42(const char* data, size_t len, char needle) noexcept {
  size_t i = 0, count = 0;
  const __m128i v_needle = _mm_set1_epi8(needle);
  for (; i + 16 <= len; i += 16) {
    __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i));
    uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, v_needle)));
    count += static_cast<size_t>(std::popcount(mask));
  }
  return count + CountByteScalar(data + i, len - i, needle);
}

SHURIKEN_TARGET_AVX2
size_t CountByteAVX2(const char* data, size_t len, char needle) noexcept {
  size_t i = 0, count = 0;
  const __m256i v_needle = _mm256_set1_epi8(needle);
  for (; i + 64 <= len; i += 64) {
    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 32));
    uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_needle)));
    uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_needle)));
    count += static_cast<size_t>(std::popcount(m0)) + static_cast<size_t>(std::popcount(m1));
  }
  for (; i + 32 <= len; i += 32) {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
    uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_needle)));
    count += static_cast<size_t>(std::popcount(m));
  }
  return count + CountByteScalar(data + i, len - i, needle);
}

#if defined(__AVX512BW__) || defined(_MSC_VER)
SHURIKEN_TARGET_AVX512
size_t CountByteAVX512(const char* data, size_t len, char needle) noexcept {
  size_t i = 0, count = 0;
  const __m512i v_needle = _mm512_set1_epi8(needle);
  for (; i + 64 <= len; i += 64) {
    __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
    uint64_t m = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(v, v_needle));
    count += static_cast<size_t>(std::popcount(m));
  }
  return count + CountByteAVX2(data + i, len - i, needle);
}
#endif

SHURIKEN_TARGET_SSE42
const char* FindAnyByte4SSE42(const char* data, size_t len,
                              char c0, char c1, char c2, char c3) noexcept {
  size_t i = 0;
  const __m128i v0 = _mm_set1_epi8(c0);
  const __m128i v1 = _mm_set1_epi8(c1);
  const __m128i v2 = _mm_set1_epi8(c2);
  const __m128i v3 = _mm_set1_epi8(c3);
  for (; i + 16 <= len; i += 16) {
    __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i));
    __m128i eq = _mm_or_si128(
        _mm_or_si128(_mm_cmpeq_epi8(v, v0), _mm_cmpeq_epi8(v, v1)),
        _mm_or_si128(_mm_cmpeq_epi8(v, v2), _mm_cmpeq_epi8(v, v3)));
    uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(eq));
    if (mask != 0)
      return data + i + static_cast<size_t>(std::countr_zero(mask));
  }
  return FindAnyByte4Scalar(data + i, len - i, c0, c1, c2, c3);
}

SHURIKEN_TARGET_AVX2
const char* FindAnyByte4AVX2(const char* data, size_t len,
                             char c0, char c1, char c2, char c3) noexcept {
  size_t i = 0;
  const __m256i v0 = _mm256_set1_epi8(c0);
  const __m256i v1 = _mm256_set1_epi8(c1);
  const __m256i v2 = _mm256_set1_epi8(c2);
  const __m256i v3 = _mm256_set1_epi8(c3);
  for (; i + 32 <= len; i += 32) {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
    __m256i eq = _mm256_or_si256(
        _mm256_or_si256(_mm256_cmpeq_epi8(v, v0), _mm256_cmpeq_epi8(v, v1)),
        _mm256_or_si256(_mm256_cmpeq_epi8(v, v2), _mm256_cmpeq_epi8(v, v3)));
    uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(eq));
    if (mask != 0)
      return data + i + static_cast<size_t>(std::countr_zero(mask));
  }
  return FindAnyByte4Scalar(data + i, len - i, c0, c1, c2, c3);
}

#if defined(__AVX512BW__) || defined(_MSC_VER)
SHURIKEN_TARGET_AVX512
const char* FindAnyByte4AVX512(const char* data, size_t len,
                               char c0, char c1, char c2, char c3) noexcept {
  size_t i = 0;
  const __m512i v0 = _mm512_set1_epi8(c0);
  const __m512i v1 = _mm512_set1_epi8(c1);
  const __m512i v2 = _mm512_set1_epi8(c2);
  const __m512i v3 = _mm512_set1_epi8(c3);
  for (; i + 64 <= len; i += 64) {
    __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
    uint64_t mask = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(v, v0)) |
                    static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(v, v1)) |
                    static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(v, v2)) |
                    static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(v, v3));
    if (mask != 0)
      return data + i + static_cast<size_t>(std::countr_zero(mask));
  }
  return FindAnyByte4AVX2(data + i, len - i, c0, c1, c2, c3);
}
#endif

#endif  // SHURIKEN_ARCH_X86

size_t CountByte(const char* data, size_t len, char needle) noexcept {
  if (len < 16)
    return CountByteScalar(data, len, needle);
#if SHURIKEN_ARCH_X86
  switch (ActiveIsaTier()) {
#if defined(__AVX512BW__) || defined(_MSC_VER)
    case IsaTier::AVX512:
      if (len >= 64)
        return CountByteAVX512(data, len, needle);
      [[fallthrough]];
#endif
    case IsaTier::AVX2:
      if (len >= 32)
        return CountByteAVX2(data, len, needle);
      [[fallthrough]];
    case IsaTier::SSE42:
      return CountByteSSE42(data, len, needle);
    default:
      break;
  }
#endif
  return CountByteScalar(data, len, needle);
}

const char* FindAnyByte4Scalar(const char* data, size_t len,
                               char c0, char c1, char c2, char c3) noexcept {
  for (size_t i = 0; i < len; ++i) {
    char c = data[i];
    if (c == c0 || c == c1 || c == c2 || c == c3)
      return data + i;
  }
  return nullptr;
}

const char* FindAnyByte4(const char* data, size_t len,
                         char c0, char c1, char c2, char c3) noexcept {
  if (len < 16)
    return FindAnyByte4Scalar(data, len, c0, c1, c2, c3);
#if SHURIKEN_ARCH_X86
  switch (ActiveIsaTier()) {
#if defined(__AVX512BW__) || defined(_MSC_VER)
    case IsaTier::AVX512:
      if (len >= 64)
        return FindAnyByte4AVX512(data, len, c0, c1, c2, c3);
      [[fallthrough]];
#endif
    case IsaTier::AVX2:
      if (len >= 32)
        return FindAnyByte4AVX2(data, len, c0, c1, c2, c3);
      [[fallthrough]];
    case IsaTier::SSE42:
      return FindAnyByte4SSE42(data, len, c0, c1, c2, c3);
    default:
      break;
  }
#endif
  return FindAnyByte4Scalar(data, len, c0, c1, c2, c3);
}

Digest128 ContentHash128Scalar(const void* data, size_t len, uint64_t seed) noexcept {
  return FinalizeContentHash(static_cast<const uint8_t*>(data), len, seed, false);
}

Digest128 ContentHash128(const void* data, size_t len, uint64_t seed) noexcept {
  const bool use_avx2 = (ActiveIsaTier() == IsaTier::AVX2 ||
                         ActiveIsaTier() == IsaTier::AVX512) && len >= 64;
  return FinalizeContentHash(static_cast<const uint8_t*>(data), len, seed, use_avx2);
}

const char* ParseUint64Fast(const char* p, const char* end, uint64_t* out) noexcept {
  uint64_t val = 0;
  while (p < end) {
    unsigned d = static_cast<unsigned>(static_cast<unsigned char>(*p)) - '0';
    if (d > 9U)
      break;
    val = val * 10ULL + d;
    ++p;
  }
  *out = val;
  return p;
}

const char* ParseHex64Fast(const char* p, const char* end, uint64_t* out) noexcept {
  static constexpr uint8_t kHexLut[256] = {
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
      0,  1,  2,  3,  4,  5,  6,  7,  8,  9,255,255,255,255,255,255,
    255, 10, 11, 12, 13, 14, 15,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255, 10, 11, 12, 13, 14, 15,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
  };
  uint64_t val = 0;
  while (p < end) {
    uint8_t nib = kHexLut[static_cast<unsigned char>(*p)];
    if (nib == 255)
      break;
    val = (val << 4) | nib;
    ++p;
  }
  *out = val;
  return p;
}

size_t MatchLenScalar(const uint8_t* a, const uint8_t* b, size_t max_len) noexcept {
  size_t i = 0;
  while (i + 8 <= max_len) {
    uint64_t va = ReadLE64(a + i);
    uint64_t vb = ReadLE64(b + i);
    uint64_t diff = va ^ vb;
    if (diff != 0)
      return i + static_cast<size_t>(std::countr_zero(diff) >> 3);
    i += 8;
  }
  while (i < max_len && a[i] == b[i])
    ++i;
  return i;
}

#if SHURIKEN_ARCH_X86
SHURIKEN_TARGET_SSE42
static size_t MatchLenSSE42(const uint8_t* a, const uint8_t* b, size_t max_len) noexcept {
  size_t i = 0;
  while (i + 16 <= max_len) {
    __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
    __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
    uint32_t diff = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb))) ^ 0xFFFFU;
    if (diff != 0)
      return i + static_cast<size_t>(std::countr_zero(diff));
    i += 16;
  }
  return i + MatchLenScalar(a + i, b + i, max_len - i);
}

SHURIKEN_TARGET_AVX2
static size_t MatchLenAVX2(const uint8_t* a, const uint8_t* b, size_t max_len) noexcept {
  size_t i = 0;
  while (i + 32 <= max_len) {
    __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
    uint32_t diff = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)));
    if (diff != 0)
      return i + static_cast<size_t>(std::countr_zero(diff));
    i += 32;
  }
  return i + MatchLenSSE42(a + i, b + i, max_len - i);
}

#if defined(__AVX512BW__) || defined(_MSC_VER)
SHURIKEN_TARGET_AVX512
static size_t MatchLenAVX512(const uint8_t* a, const uint8_t* b, size_t max_len) noexcept {
  size_t i = 0;
  while (i + 64 <= max_len) {
    __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
    __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + i));
    uint64_t diff = static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(va, vb));
    if (diff != 0)
      return i + static_cast<size_t>(std::countr_zero(diff));
    i += 64;
  }
  return i + MatchLenAVX2(a + i, b + i, max_len - i);
}
#endif
#endif

size_t MatchLen(const uint8_t* a, const uint8_t* b, size_t max_len) noexcept {
  if (max_len < 16)
    return MatchLenScalar(a, b, max_len);
#if SHURIKEN_ARCH_X86
  switch (ActiveIsaTier()) {
#if defined(__AVX512BW__) || defined(_MSC_VER)
    case IsaTier::AVX512:
      if (max_len >= 64)
        return MatchLenAVX512(a, b, max_len);
      [[fallthrough]];
#endif
    case IsaTier::AVX2:
      if (max_len >= 32)
        return MatchLenAVX2(a, b, max_len);
      [[fallthrough]];
    case IsaTier::SSE42:
      return MatchLenSSE42(a, b, max_len);
    default:
      break;
  }
#endif
  return MatchLenScalar(a, b, max_len);
}

}  // namespace shuriken::simd
