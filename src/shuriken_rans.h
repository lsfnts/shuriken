// Shuriken: order-0 rANS coder for streams of bytes, the entropy stage of
// shuriken_lz.cc. Based on lithify's rans.rs, but not compatible with it.

#ifndef SHURIKEN_RANS_H_
#define SHURIKEN_RANS_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "shuriken_simd.h"

namespace shuriken::rans {

/// Writable bytes that TakeStream() leaves after the end of a stream.
inline constexpr size_t kSlack = 32;

/// LEB128 numbers. TakeVarint() advances `*in`, and returns false at `end`.
void PutVarint(uint64_t value, std::string* out);
bool TakeVarint(const uint8_t** in, const uint8_t* end, uint64_t* value);

/// Append `data` in the smallest form: as it is, one repeated byte, or rANS.
/// All tiers write the same bytes, and read those of the others.
void PutStream(const uint8_t* data, size_t len, simd::IsaTier tier,
               std::string* out);

/// Read what PutStream() wrote into the start of `out`, which grows if needed
/// and never shrinks. Returns false if it is damaged or longer than `most`.
bool TakeStream(const uint8_t** in, const uint8_t* end, size_t most,
                simd::IsaTier tier, std::vector<uint8_t>* out, size_t* len);

}  // namespace shuriken::rans

#endif  // SHURIKEN_RANS_H_
