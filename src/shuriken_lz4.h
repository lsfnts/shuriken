// Shuriken: Zero-dependency LZ4-class fast block compressor/decompressor
// for Local Content-Addressable Action Cache blobs (--cache-compress).

#ifndef SHURIKEN_LZ4_H_
#define SHURIKEN_LZ4_H_

#include <cstddef>
#include <cstdint>
#include <string>

namespace shuriken::lz4 {

/// Magic header for compressed CAS blobs: "SHKZ" + 8-byte little-endian raw_size.
inline constexpr char kMagic[4] = {'S', 'H', 'K', 'Z'};
inline constexpr size_t kHeaderSize = 12;

/// Compress a raw byte buffer using an LZ4-class fast hash-table codec.
/// Appends compressed payload to `out` (clears `out` first).
/// Returns true if compressed output is smaller than `max_output_size`
/// (typically ~92% of input size); returns false if incompressible.
bool CompressBlock(const void* src, size_t src_len, std::string* out,
                   size_t max_output_size = 0);

/// Decompress a payload produced by CompressBlock into `out` (clears `out` first).
/// `expected_raw_len` is the exact uncompressed length stored in the blob header.
/// Returns false on corrupted or truncated input.
bool DecompressBlock(const void* src, size_t src_len, size_t expected_raw_len,
                     std::string* out);

/// Convenience wrappers that include the 12-byte SHKZ header.
bool CompressWithHeader(const void* src, size_t src_len, std::string* out);
bool IsCompressedBlob(const void* data, size_t len) noexcept;
bool DecompressWithHeader(const void* data, size_t len, std::string* out);

}  // namespace shuriken::lz4

#endif  // SHURIKEN_LZ4_H_
