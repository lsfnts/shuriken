// Shuriken: LZ77 + rANS compression for action cache blobs (--cache-compress).

#ifndef SHURIKEN_LZ_H_
#define SHURIKEN_LZ_H_

#include <cstddef>
#include <string>

namespace shuriken::lz {

/// Compress `src` into a self-describing blob. Returns false, leaving `out`
/// empty, if that would not save a worthwhile amount of space.
bool Compress(const void* src, size_t src_len, std::string* out);

/// Whether `data` starts like a blob made by Compress(). Four bytes suffice.
bool IsCompressed(const void* data, size_t len) noexcept;

/// Returns false if the blob is damaged. Safe to use on untrusted data.
bool Decompress(const void* data, size_t len, std::string* out);

}  // namespace shuriken::lz

#endif  // SHURIKEN_LZ_H_
