// Shuriken: Zero-dependency cascading branchless 16-way interleaved rANS
// compressor/decompressor (AVX-512BW -> AVX2 -> SSE4.2 -> Scalar)
// for Local Content-Addressable Action Cache blobs (--cache-compress).

#ifndef SHURIKEN_RANS_H_
#define SHURIKEN_RANS_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "shuriken_simd.h"

namespace shuriken::rans {

/// Magic header for rANS-compressed CAS blobs: "SHKR" + 8-byte little-endian raw_size.
inline constexpr char kMagic[4] = {'S', 'H', 'K', 'R'};
inline constexpr size_t kHeaderSize = 12;

/// Compress a raw byte buffer using cascading branchless 16-way interleaved rANS.
/// Appends compressed payload to `out` (clears `out` first).
/// Returns true if compressed output is smaller than `max_output_size`
/// (defaults to ~92% of input size); returns false if incompressible.
bool CompressBlock(const void* src, size_t src_len, std::string* out,
                   size_t max_output_size = 0);

/// Decompress a payload produced by CompressBlock into `out` (clears `out` first).
/// `expected_raw_len` is the exact uncompressed length stored in the blob header.
/// Returns false on corrupted or truncated input.
bool DecompressBlock(const void* src, size_t src_len, size_t expected_raw_len,
                     std::string* out);

/// Building blocks for codecs that use rANS as their entropy stage. Both stay on
/// the calling thread, so they may be used from within ParallelFor().
/// EncodeStream() appends to `out`, falling back to raw storage where needed.
/// DecodeStream() writes exactly `raw_len` bytes to `dst` and advances `*src`.
void EncodeStream(const uint8_t* src, size_t len, std::string* out);
bool DecodeStream(const uint8_t** src, const uint8_t* src_end, uint8_t* dst,
                  size_t raw_len);

/// Run fn(0) .. fn(count - 1) on the codec's thread pool. Must not be nested.
void ParallelFor(size_t count, const std::function<void(size_t)>& fn);

/// Convenience wrappers that include the 12-byte SHKR header.
bool CompressWithHeader(const void* src, size_t src_len, std::string* out);
bool IsCompressedBlob(const void* data, size_t len) noexcept;
bool DecompressWithHeader(const void* data, size_t len, std::string* out);

/// Explicit ISA-tier entry points for cross-ISA bit-exact testing & benchmarking.
bool CompressWithHeaderTier(const void* src, size_t src_len, std::string* out,
                            simd::IsaTier tier);
bool DecompressWithHeaderTier(const void* data, size_t len, std::string* out,
                              simd::IsaTier tier);

}  // namespace shuriken::rans

#endif  // SHURIKEN_RANS_H_
