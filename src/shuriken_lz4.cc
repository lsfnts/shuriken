// Shuriken: Zero-dependency LZ4-class fast block compressor/decompressor.

#include "shuriken_lz4.h"

#include <bit>
#include <cstring>

namespace shuriken::lz4 {

namespace {

constexpr size_t kMinMatch = 4;
constexpr size_t kLastLiterals = 5;
constexpr size_t kMfLimit = 12;
constexpr size_t kHashLog = 12;
constexpr size_t kHashSize = 1u << kHashLog;
constexpr uint32_t kMaxDistance = 65535;

inline uint32_t ReadLE32(const uint8_t* p) noexcept {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint64_t ReadLE64(const uint8_t* p) noexcept {
  uint64_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint32_t Hash4(uint32_t v) noexcept {
  return (v * 2654435761U) >> (32 - kHashLog);
}

inline void AppendLength(std::string& out, size_t extra) {
  while (extra >= 255) {
    out.push_back(static_cast<char>(255));
    extra -= 255;
  }
  out.push_back(static_cast<char>(extra));
}

}  // namespace

bool CompressBlock(const void* src_ptr, size_t src_len, std::string* out,
                   size_t max_output_size) {
  if (!out)
    return false;
  out->clear();
  if (src_len == 0)
    return true;
  if (!src_ptr)
    return false;

  const size_t limit_out =
      (max_output_size > 0) ? max_output_size : (src_len - (src_len >> 4));
  out->reserve(src_len < 65536 ? src_len : (src_len / 2));

  const uint8_t* src = static_cast<const uint8_t*>(src_ptr);
  const uint8_t* const base = src;
  const uint8_t* const src_end = src + src_len;
  const uint8_t* const match_limit =
      (src_len > kLastLiterals) ? (src_end - kLastLiterals) : base;
  const uint8_t* const mf_limit =
      (src_len > kMfLimit) ? (src_end - kMfLimit) : base;

  uint32_t hash_table[kHashSize];
  std::memset(hash_table, 0, sizeof(hash_table));

  const uint8_t* ip = base;
  const uint8_t* anchor = base;

  if (src_len >= kMfLimit) {
    hash_table[Hash4(ReadLE32(ip))] = 0;
    ++ip;

    while (ip < mf_limit) {
      // Adaptive step acceleration on incompressible runs (LZ4-style skip).
      const uint8_t* match = nullptr;
      uint32_t step = 1;
      uint32_t search_match_nb = 1u << 6;
      const uint8_t* forward_ip = ip;
      uint32_t forward_h = Hash4(ReadLE32(forward_ip));

      for (;;) {
        ip = forward_ip;
        forward_ip += step;
        step = (search_match_nb++) >> 6;

        if (forward_ip > mf_limit)
          goto emit_last_literals;

        uint32_t h = forward_h;
        forward_h = Hash4(ReadLE32(forward_ip));

        uint32_t ref_idx = hash_table[h];
        uint32_t cur_idx = static_cast<uint32_t>(ip - base);
        hash_table[h] = cur_idx;

        if (cur_idx > ref_idx && (cur_idx - ref_idx) <= kMaxDistance) {
          const uint8_t* cand = base + ref_idx;
          if (ReadLE32(cand) == ReadLE32(ip)) {
            match = cand;
            break;
          }
        }
      }

      // Catch up backward if possible.
      while (ip > anchor && match > base && ip[-1] == match[-1]) {
        --ip;
        --match;
      }

      // Emit literal length + literals.
      const size_t lit_len = static_cast<size_t>(ip - anchor);
      const size_t token_pos = out->size();
      out->push_back(0);  // token placeholder

      uint8_t token = 0;
      if (lit_len >= 15) {
        token = 0xF0;
        AppendLength(*out, lit_len - 15);
      } else {
        token = static_cast<uint8_t>(lit_len << 4);
      }
      if (lit_len > 0) {
        out->append(reinterpret_cast<const char*>(anchor), lit_len);
      }

      // Emit 16-bit little-endian match offset.
      const uint16_t offset = static_cast<uint16_t>(ip - match);
      out->push_back(static_cast<char>(offset & 0xFF));
      out->push_back(static_cast<char>((offset >> 8) & 0xFF));

      // Extend match length using 64-bit XOR + countr_zero.
      ip += kMinMatch;
      match += kMinMatch;
      const uint8_t* match_start = ip;
      while (ip + 8 <= match_limit) {
        uint64_t diff = ReadLE64(ip) ^ ReadLE64(match);
        if (diff != 0) {
          ip += static_cast<size_t>(std::countr_zero(diff) >> 3);
          break;
        }
        ip += 8;
        match += 8;
      }
      if (ip + 8 > match_limit) {
        while (ip < match_limit && *ip == *match) {
          ++ip;
          ++match;
        }
      }

      const size_t match_extra = static_cast<size_t>(ip - match_start);
      if (match_extra >= 15) {
        token |= 0x0F;
        AppendLength(*out, match_extra - 15);
      } else {
        token |= static_cast<uint8_t>(match_extra);
      }
      (*out)[token_pos] = static_cast<char>(token);

      if (out->size() >= limit_out)
        return false;  // Incompressible fast abort.

      anchor = ip;
      if (ip < mf_limit) {
        hash_table[Hash4(ReadLE32(ip - 2))] = static_cast<uint32_t>((ip - 2) - base);
      }
    }
  }

emit_last_literals:
  {
    const size_t last_lit = static_cast<size_t>(src_end - anchor);
    if (last_lit >= 15) {
      out->push_back(static_cast<char>(0xF0));
      AppendLength(*out, last_lit - 15);
    } else {
      out->push_back(static_cast<char>(last_lit << 4));
    }
    if (last_lit > 0) {
      out->append(reinterpret_cast<const char*>(anchor), last_lit);
    }
  }

  return out->size() < limit_out;
}

bool DecompressBlock(const void* src_ptr, size_t src_len,
                     size_t expected_raw_len, std::string* out) {
  if (!out)
    return false;
  out->clear();
  if (expected_raw_len == 0)
    return src_len == 0;
  if (!src_ptr || src_len == 0)
    return false;

  out->resize(expected_raw_len);
  const uint8_t* ip = static_cast<const uint8_t*>(src_ptr);
  const uint8_t* const ip_end = ip + src_len;
  uint8_t* op = reinterpret_cast<uint8_t*>(out->data());
  uint8_t* const op_base = op;
  uint8_t* const op_end = op + expected_raw_len;

  while (ip < ip_end) {
    const uint8_t token = *ip++;
    size_t lit_len = token >> 4;
    if (lit_len == 15) {
      uint8_t s = 0;
      do {
        if (ip >= ip_end) return false;
        s = *ip++;
        lit_len += s;
      } while (s == 255);
    }

    if (static_cast<size_t>(ip_end - ip) < lit_len ||
        static_cast<size_t>(op_end - op) < lit_len) {
      return false;
    }
    if (lit_len > 0) {
      std::memcpy(op, ip, lit_len);
      ip += lit_len;
      op += lit_len;
    }

    if (ip >= ip_end)
      break;  // End of block after final literals.

    if (static_cast<size_t>(ip_end - ip) < 2)
      return false;
    const uint16_t offset =
        static_cast<uint16_t>(ip[0]) | (static_cast<uint16_t>(ip[1]) << 8);
    ip += 2;
    if (offset == 0 || offset > static_cast<size_t>(op - op_base))
      return false;

    size_t match_len = (token & 0x0F) + kMinMatch;
    if ((token & 0x0F) == 15) {
      uint8_t s = 0;
      do {
        if (ip >= ip_end) return false;
        s = *ip++;
        match_len += s;
      } while (s == 255);
    }

    if (static_cast<size_t>(op_end - op) < match_len)
      return false;

    const uint8_t* match = op - offset;
    if (offset >= match_len) {
      std::memcpy(op, match, match_len);
      op += match_len;
    } else if (offset >= 8) {
      size_t rem = match_len;
      while (rem >= 8) {
        std::memcpy(op, match, 8);
        op += 8;
        match += 8;
        rem -= 8;
      }
      while (rem-- > 0) {
        *op++ = *match++;
      }
    } else {
      for (size_t i = 0; i < match_len; ++i) {
        op[i] = match[i];
      }
      op += match_len;
    }
  }

  return op == op_end;
}

bool CompressWithHeader(const void* src, size_t src_len, std::string* out) {
  if (!out)
    return false;
  if (src_len < 64)
    return false;  // Too small to benefit from header + compression.

  std::string body;
  const size_t max_body = (src_len * 92) / 100;
  if (max_body <= kHeaderSize)
    return false;
  if (!CompressBlock(src, src_len, &body, max_body - kHeaderSize))
    return false;

  out->clear();
  out->reserve(kHeaderSize + body.size());
  out->append(kMagic, 4);
  uint64_t raw_sz = static_cast<uint64_t>(src_len);
  out->append(reinterpret_cast<const char*>(&raw_sz), sizeof(raw_sz));
  out->append(body);
  return true;
}

bool IsCompressedBlob(const void* data, size_t len) noexcept {
  if (!data || len < kHeaderSize)
    return false;
  return std::memcmp(data, kMagic, 4) == 0;
}

bool DecompressWithHeader(const void* data, size_t len, std::string* out) {
  if (!IsCompressedBlob(data, len) || !out)
    return false;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t raw_sz = 0;
  std::memcpy(&raw_sz, p + 4, sizeof(raw_sz));
  if (raw_sz > (2ULL << 30))  // Sanity cap 2 GiB
    return false;
  return DecompressBlock(p + kHeaderSize, len - kHeaderSize,
                         static_cast<size_t>(raw_sz), out);
}

}  // namespace shuriken::lz4
