// Shuriken: Beyond-SOTA Ninja-compatible build executor.
// Cascading multi-ISA SIMD engine (AVX-512BW -> AVX2 -> SSE4.2 -> NEON -> Scalar).

#ifndef SHURIKEN_SIMD_H_
#define SHURIKEN_SIMD_H_

#include <cstddef>
#include <cstdint>
#include <string>

namespace shuriken::simd {

enum class IsaTier : uint8_t {
  Scalar = 0,
  SSE42  = 1,
  AVX2   = 2,
  AVX512 = 3,
  NEON   = 4,
};

struct Digest128 {
  uint64_t lo = 0;
  uint64_t hi = 0;

  bool operator==(const Digest128& o) const noexcept {
    return lo == o.lo && hi == o.hi;
  }
  bool operator!=(const Digest128& o) const noexcept {
    return !(*this == o);
  }
  bool IsZero() const noexcept { return lo == 0 && hi == 0; }
  std::string ToHex() const;
  static bool FromHex(const char* hex, size_t len, Digest128* out);
};

/// Detect and cache the highest supported ISA tier at runtime via CPUID/XGETBV.
IsaTier ActiveIsaTier() noexcept;

/// Human-readable name of the active SIMD tier (e.g. "AVX-512BW", "AVX2", "SSE4.2", "Scalar").
const char* ActiveIsaName() noexcept;

/// Vectorized ASCII lowercasing: dst[i] = (src[i] in 'A'..'Z') ? src[i] + 32 : src[i].
/// Safe when dst == src (in-place).
void ToLowerAscii(char* dst, const char* src, size_t len) noexcept;

/// Explicit tier variants for cross-ISA unit testing & verification.
void ToLowerAsciiScalar(char* dst, const char* src, size_t len) noexcept;

/// Ultra-fast SIMD pre-check for CanonicalizePath().
/// Returns true ONLY when the path is guaranteed to already be canonical:
///   - Non-empty
///   - No backslashes ('\\')
///   - No dots ('.') anywhere (rules out '.', '..', './', '/.')
///   - No adjacent forward slashes ("//")
///   - Does not start or end with '/'
/// If true, CanonicalizePath() can return immediately with *slash_bits = 0!
bool IsFastCanonicalRelativePath(const char* path, size_t len) noexcept;
bool IsFastCanonicalRelativePathScalar(const char* path, size_t len) noexcept;

/// SIMD byte search (memchr equivalent with runtime AVX-512BW/AVX2/SSE4.2 dispatch).
const char* FindByte(const char* data, size_t len, char needle) noexcept;
const char* FindByteScalar(const char* data, size_t len, char needle) noexcept;

/// SIMD byte counting (popcount over 32/64-byte lanes for instant line-count pre-reservation).
size_t CountByte(const char* data, size_t len, char needle) noexcept;
size_t CountByteScalar(const char* data, size_t len, char needle) noexcept;

/// SIMD simultaneous 4-delimiter search (finds earliest occurrence of c0, c1, c2, or c3).
const char* FindAnyByte4(const char* data, size_t len,
                         char c0, char c1, char c2, char c3) noexcept;
const char* FindAnyByte4Scalar(const char* data, size_t len,
                               char c0, char c1, char c2, char c3) noexcept;

/// High-throughput 128-bit content hash for early-cutoff & CAS action caching.
/// Uses SIMD-accelerated 4-way stripe folding for large buffers (>256B) and
/// rapidhash-style avalanche mixing for small buffers, producing deterministic
/// identical output across ALL ISA tiers.
Digest128 ContentHash128(const void* data, size_t len, uint64_t seed = 0) noexcept;
Digest128 ContentHash128Scalar(const void* data, size_t len, uint64_t seed = 0) noexcept;

/// Fast zero-locale ASCII decimal uint64 parser (replaces strtol/strtoll in hot loops).
/// Returns pointer to first unparsed character (or end).
const char* ParseUint64Fast(const char* p, const char* end, uint64_t* out) noexcept;

/// Fast zero-locale ASCII hex uint64 parser (replaces strtoull(..., 16) in BuildLog::Load).
const char* ParseHex64Fast(const char* p, const char* end, uint64_t* out) noexcept;

/// Cascading hardware SIMD common-prefix length (AVX-512BW 64B -> AVX2 32B -> SSE4.2 16B -> SWAR 8B).
size_t MatchLen(const uint8_t* a, const uint8_t* b, size_t max_len) noexcept;
size_t MatchLenScalar(const uint8_t* a, const uint8_t* b, size_t max_len) noexcept;

}  // namespace shuriken::simd

#endif  // SHURIKEN_SIMD_H_
