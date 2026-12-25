// Copyright 2026 Google Inc. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "simd_bytes.h"

#include <string.h>

#include <bit>

#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
#define SHURIKEN_SIMD_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define SHURIKEN_SIMD_NEON 1
#include <arm_neon.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

// GCC and Clang only allow instructions that the function is compiled for.
#if defined(__GNUC__) || defined(__clang__)
#define SHURIKEN_TARGET(isa) __attribute__((target(isa)))
#else
#define SHURIKEN_TARGET(isa)
#endif

namespace {

namespace scalar {

size_t FindNewline(const char* p, size_t n, bool* special) {
  size_t i = 0;
  for (; i < n && p[i] != '\n'; ++i) {
    if (p[i] == '$' || p[i] == '\r' || p[i] == '\0')
      *special = true;
  }
  return i;
}

bool Equal(const char* a, const char* b, size_t n) {
  return n == 0 || memcmp(a, b, n) == 0;
}

bool IsPlainPath(const char* p, size_t n, bool after_slash) {
  for (size_t i = 0; i < n; ++i) {
    if (p[i] == '\\' || (after_slash && (p[i] == '/' || p[i] == '.')))
      return false;
    after_slash = p[i] == '/';
  }
  return true;
}

void ToLowerAscii(char* p, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (p[i] >= 'A' && p[i] <= 'Z')
      p[i] += 'a' - 'A';
  }
}

uint32_t Max(const uint32_t* p, size_t n, uint32_t so_far) {
  for (size_t i = 0; i < n; ++i) {
    if (p[i] > so_far)
      so_far = p[i];
  }
  return so_far;
}

bool IsPlainPathStart(const char* p, size_t n) {
  return IsPlainPath(p, n, true);
}

uint32_t MaxStart(const uint32_t* p, size_t n) {
  return Max(p, n, 0);
}

}  // namespace scalar

#if SHURIKEN_SIMD_X86

namespace sse42 {
namespace Next = scalar;
#define TIER_TARGET SHURIKEN_TARGET("sse4.2")
#define TIER_WIDTH 16
typedef __m128i Vec;
typedef __m128i Mask;
const uint64_t kAllBits = 0xffff;
TIER_TARGET inline Vec Load(const void* p) {
  return _mm_loadu_si128(static_cast<const __m128i*>(p));
}
TIER_TARGET inline Vec LoadU32(const uint32_t* p) { return Load(p); }
TIER_TARGET inline void Store(void* p, Vec v) {
  _mm_storeu_si128(static_cast<__m128i*>(p), v);
}
TIER_TARGET inline Vec Splat(char c) { return _mm_set1_epi8(c); }
TIER_TARGET inline Mask Eq(Vec a, Vec b) { return _mm_cmpeq_epi8(a, b); }
TIER_TARGET inline Mask Or(Mask a, Mask b) { return _mm_or_si128(a, b); }
TIER_TARGET inline uint64_t Bits(Mask m) {
  return static_cast<uint32_t>(_mm_movemask_epi8(m));
}
TIER_TARGET inline Vec LowerCase(Vec v) {
  // Bytes from 0x80 are negative, so they are below 'A'.
  const Mask upper = _mm_and_si128(_mm_cmpgt_epi8(v, Splat('A' - 1)),
                                   _mm_cmpgt_epi8(Splat('Z' + 1), v));
  return _mm_or_si128(v, _mm_and_si128(upper, Splat(0x20)));
}
TIER_TARGET inline Vec MaxU32(Vec a, Vec b) { return _mm_max_epu32(a, b); }
TIER_TARGET inline uint32_t HorizontalMax(Vec v) {
  v = _mm_max_epu32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
  v = _mm_max_epu32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
  return static_cast<uint32_t>(_mm_cvtsi128_si32(v));
}
#include "simd_bytes_tier.inc"
#undef TIER_TARGET
#undef TIER_WIDTH
}  // namespace sse42

namespace avx2 {
namespace Next = sse42;
#define TIER_TARGET SHURIKEN_TARGET("avx2")
#define TIER_WIDTH 32
typedef __m256i Vec;
typedef __m256i Mask;
const uint64_t kAllBits = 0xffffffff;
TIER_TARGET inline Vec Load(const void* p) {
  return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}
TIER_TARGET inline Vec LoadU32(const uint32_t* p) { return Load(p); }
TIER_TARGET inline void Store(void* p, Vec v) {
  _mm256_storeu_si256(static_cast<__m256i*>(p), v);
}
TIER_TARGET inline Vec Splat(char c) { return _mm256_set1_epi8(c); }
TIER_TARGET inline Mask Eq(Vec a, Vec b) { return _mm256_cmpeq_epi8(a, b); }
TIER_TARGET inline Mask Or(Mask a, Mask b) { return _mm256_or_si256(a, b); }
TIER_TARGET inline uint64_t Bits(Mask m) {
  return static_cast<uint32_t>(_mm256_movemask_epi8(m));
}
TIER_TARGET inline Vec LowerCase(Vec v) {
  const Mask upper = _mm256_and_si256(_mm256_cmpgt_epi8(v, Splat('A' - 1)),
                                      _mm256_cmpgt_epi8(Splat('Z' + 1), v));
  return _mm256_or_si256(v, _mm256_and_si256(upper, Splat(0x20)));
}
TIER_TARGET inline Vec MaxU32(Vec a, Vec b) { return _mm256_max_epu32(a, b); }
TIER_TARGET inline uint32_t HorizontalMax(Vec v) {
  __m128i half = _mm_max_epu32(_mm256_castsi256_si128(v),
                               _mm256_extracti128_si256(v, 1));
  half = _mm_max_epu32(half, _mm_shuffle_epi32(half, _MM_SHUFFLE(1, 0, 3, 2)));
  half = _mm_max_epu32(half, _mm_shuffle_epi32(half, _MM_SHUFFLE(2, 3, 0, 1)));
  return static_cast<uint32_t>(_mm_cvtsi128_si32(half));
}
#include "simd_bytes_tier.inc"
#undef TIER_TARGET
#undef TIER_WIDTH
}  // namespace avx2

namespace avx512 {
namespace Next = avx2;
#define TIER_TARGET SHURIKEN_TARGET("avx512f,avx512bw")
#define TIER_WIDTH 64
typedef __m512i Vec;
typedef __mmask64 Mask;
const uint64_t kAllBits = ~0ull;
TIER_TARGET inline Vec Load(const void* p) { return _mm512_loadu_si512(p); }
TIER_TARGET inline Vec LoadU32(const uint32_t* p) { return Load(p); }
TIER_TARGET inline void Store(void* p, Vec v) { _mm512_storeu_si512(p, v); }
TIER_TARGET inline Vec Splat(char c) { return _mm512_set1_epi8(c); }
TIER_TARGET inline Mask Eq(Vec a, Vec b) {
  return _mm512_cmpeq_epi8_mask(a, b);
}
TIER_TARGET inline Mask Or(Mask a, Mask b) { return a | b; }
TIER_TARGET inline uint64_t Bits(Mask m) { return m; }
TIER_TARGET inline Vec LowerCase(Vec v) {
  const Mask upper = _mm512_cmpgt_epi8_mask(v, Splat('A' - 1)) &
                     _mm512_cmpgt_epi8_mask(Splat('Z' + 1), v);
  return _mm512_mask_add_epi8(v, upper, v, Splat(0x20));
}
TIER_TARGET inline Vec MaxU32(Vec a, Vec b) { return _mm512_max_epu32(a, b); }
TIER_TARGET inline uint32_t HorizontalMax(Vec v) {
  return _mm512_reduce_max_epu32(v);
}
#include "simd_bytes_tier.inc"
#undef TIER_TARGET
#undef TIER_WIDTH
}  // namespace avx512

#elif SHURIKEN_SIMD_NEON

namespace neon {
namespace Next = scalar;
#define TIER_TARGET
#define TIER_WIDTH 16
typedef uint8x16_t Vec;
typedef uint8x16_t Mask;
const uint64_t kAllBits = 0xffff;
inline Vec Load(const void* p) {
  return vld1q_u8(static_cast<const uint8_t*>(p));
}
inline Vec LoadU32(const uint32_t* p) {
  return vreinterpretq_u8_u32(vld1q_u32(p));
}
inline void Store(void* p, Vec v) { vst1q_u8(static_cast<uint8_t*>(p), v); }
inline Vec Splat(char c) { return vdupq_n_u8(static_cast<uint8_t>(c)); }
inline Mask Eq(Vec a, Vec b) { return vceqq_u8(a, b); }
inline Mask Or(Mask a, Mask b) { return vorrq_u8(a, b); }
inline uint64_t Bits(Mask m) {
  static const uint8_t kBitOfByte[16] = { 1, 2, 4, 8, 16, 32, 64, 128,
                                          1, 2, 4, 8, 16, 32, 64, 128 };
  const uint8x16_t bits = vandq_u8(m, vld1q_u8(kBitOfByte));
  return vaddv_u8(vget_low_u8(bits)) |
         (static_cast<uint64_t>(vaddv_u8(vget_high_u8(bits))) << 8);
}
inline Vec LowerCase(Vec v) {
  const Mask upper = vandq_u8(vcgeq_u8(v, Splat('A')), vcleq_u8(v, Splat('Z')));
  return vorrq_u8(v, vandq_u8(upper, Splat(0x20)));
}
inline Vec MaxU32(Vec a, Vec b) {
  return vreinterpretq_u8_u32(
      vmaxq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
}
inline uint32_t HorizontalMax(Vec v) {
  return vmaxvq_u32(vreinterpretq_u32_u8(v));
}
#include "simd_bytes_tier.inc"
#undef TIER_TARGET
#undef TIER_WIDTH
}  // namespace neon

#endif

#define SHURIKEN_TIER(tier)                                             \
  {                                                                  \
    #tier, tier::FindNewline, tier::Equal, tier::IsPlainPathStart,   \
        tier::ToLowerAscii, tier::MaxStart                           \
  }

const SimdBytes kTiers[] = {
  SHURIKEN_TIER(scalar),
#if SHURIKEN_SIMD_X86
  SHURIKEN_TIER(sse42),
  SHURIKEN_TIER(avx2),
  SHURIKEN_TIER(avx512),
#elif SHURIKEN_SIMD_NEON
  SHURIKEN_TIER(neon),
#endif
};

/// Return how many of kTiers this CPU and OS support.
int CountSupportedTiers() {
#if SHURIKEN_SIMD_X86 && defined(_MSC_VER) && !defined(__clang__)
  int regs[4];
  __cpuid(regs, 0);
  const int max_leaf = regs[0];
  __cpuid(regs, 1);
  if (!(regs[2] & (1 << 20)))  // SSE4.2
    return 1;
  // The OS has to save the wider registers: OSXSAVE, then YMM and ZMM state.
  if (!(regs[2] & (1 << 27)) || max_leaf < 7)
    return 2;
  const unsigned long long saved = _xgetbv(0);
  __cpuidex(regs, 7, 0);
  if ((saved & 0x6) != 0x6 || !(regs[1] & (1 << 5)))  // AVX2
    return 2;
  const int kAvx512FAndBw = (1 << 16) | (1 << 30);
  if ((saved & 0xe6) != 0xe6 || (regs[1] & kAvx512FAndBw) != kAvx512FAndBw)
    return 3;
  return 4;
#elif SHURIKEN_SIMD_X86
  __builtin_cpu_init();
  if (!__builtin_cpu_supports("sse4.2"))
    return 1;
  if (!__builtin_cpu_supports("avx2"))
    return 2;
  if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw"))
    return 3;
  return 4;
#elif SHURIKEN_SIMD_NEON
  return 2;
#else
  return 1;
#endif
}

}  // namespace

const SimdBytes* const SimdBytes::active_ = &kTiers[CountSupportedTiers() - 1];

int SimdBytes::GetSupported(const SimdBytes* tiers[4]) {
  const int count = CountSupportedTiers();
  for (int i = 0; i < count; ++i)
    tiers[i] = &kTiers[i];
  return count;
}
