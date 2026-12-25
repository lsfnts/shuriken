// Shuriken: LZ77 + rANS compression for action cache blobs.
//
// The input is cut into independent blocks, which are processed in parallel.
// Within a block, a 4-way set-associative hash match finder turns the data into
// sequences: some literal bytes, followed by a copy of earlier data. The parts
// of the sequences have very different statistics, so they are separated into
// streams that are entropy coded on their own by the SIMD rANS codec.
//
// Blob:   "SHKZ", u64 raw size, blocks
// Block:  u32 payload size, u8 mode, payload
// Payload of a compressed block:
//   u32 sequence count, u32 literal count, u32 extra bits size in bytes,
//   rANS streams: literals, literal length codes, match length codes,
//                 offset codes; then the extra bits.
// Literals left over after the last sequence end the block.

#include "shuriken_lz.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

#include "shuriken_rans.h"

namespace shuriken::lz {

namespace {

constexpr char kMagic[4] = {'S', 'H', 'K', 'Z'};
constexpr size_t kHeaderSize = 12;
constexpr size_t kBlockHeaderSize = 5;
constexpr size_t kPayloadHeaderSize = 12;
constexpr uint64_t kMaxRawSize = 512ULL << 20;

// Also the maximum match distance. Larger blocks hardly compress better, but
// leave less to do in parallel.
constexpr size_t kBlockSize = 256 * 1024;
constexpr int kMaxHashBits = 14;  // 16K x 4-way = 64K slots (256 KiB, L2-hot)
constexpr size_t kMinMatch = 4;
// The match finder and fast literal copier read up to 16 bytes ahead.
constexpr size_t kReadAhead = 16;
// Copies may write this far past their end if there is room.
constexpr size_t kCopySlack = 32;

constexpr uint8_t kModeRaw = 0;
constexpr uint8_t kModeLz = 1;

// Lengths below the limit are their own code. Larger ones are coded as their
// highest set bit, with the lower bits stored as extra bits.
constexpr uint32_t kLiteralDirect = 16;
constexpr uint32_t kMatchDirect = 32;
// Every valid length or offset in a 256 KiB block has high <= 17, so 18 allows
// all three extra-bit reads (at most 54 bits) from a single 56-bit Refill().
constexpr uint32_t kMaxLengthBits = 18;
// Offset codes 0 and 1 repeat one of the last two offsets.
constexpr uint32_t kFirstOffsetCode = 2;
constexpr uint32_t kInitialRepeat[2] = {1, 8};

inline uint32_t Read32(const uint8_t* p) noexcept {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint64_t Read64(const uint8_t* p) noexcept {
  uint64_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline void Write32(uint8_t* p, uint32_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

inline void Write64(uint8_t* p, uint64_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

inline int HighBit(uint32_t v) noexcept {
  return std::bit_width(v) - 1;
}

// ---------------------------------------------------------------------------
// Compression
// ---------------------------------------------------------------------------

/// Collects the streams of one block into pre-allocated flat buffers.
class SequenceWriter {
 public:
  void Reset(size_t block_size) {
    const size_t max_seqs = block_size / kMinMatch + 16;
    if (literals_buf_.size() < block_size + kCopySlack)
      literals_buf_.resize(block_size + kCopySlack);
    if (literal_codes_buf_.size() < max_seqs) {
      literal_codes_buf_.resize(max_seqs);
      match_codes_buf_.resize(max_seqs);
      offset_codes_buf_.resize(max_seqs);
      extra_buf_.resize(max_seqs * 8 + 32);
    }
    lit_ptr_ = literals_buf_.data();
    lc_ptr_ = literal_codes_buf_.data();
    mc_ptr_ = match_codes_buf_.data();
    oc_ptr_ = offset_codes_buf_.data();
    ex_ptr_ = extra_buf_.data();
    bits_ = 0;
    bit_count_ = 0;
    repeat[0] = kInitialRepeat[0];
    repeat[1] = kInitialRepeat[1];
  }

  inline void Add(const uint8_t* literal, size_t literal_length,
                  size_t match_length, uint32_t offset) noexcept {
    if (literal_length <= 16) {
      std::memcpy(lit_ptr_, literal, 16);
    } else {
      std::memcpy(lit_ptr_, literal, literal_length);
    }
    lit_ptr_ += literal_length;

    *lc_ptr_++ = LengthCode(static_cast<uint32_t>(literal_length), kLiteralDirect);
    *mc_ptr_++ = LengthCode(static_cast<uint32_t>(match_length - kMinMatch), kMatchDirect);
    if (offset == repeat[0]) {
      *oc_ptr_++ = 0;
    } else if (offset == repeat[1]) {
      *oc_ptr_++ = 1;
      std::swap(repeat[0], repeat[1]);
    } else {
      const int high = HighBit(offset);
      *oc_ptr_++ = static_cast<uint8_t>(kFirstOffsetCode + high);
      PutBits(offset - (1u << high), high);
      repeat[1] = repeat[0];
      repeat[0] = offset;
    }
  }

  inline void AppendTailLiterals(const uint8_t* src, size_t len) noexcept {
    if (len > 0) {
      std::memcpy(lit_ptr_, src, len);
      lit_ptr_ += len;
    }
  }

  void FlushBits() noexcept {
    for (; bit_count_ > 0; bit_count_ -= 8, bits_ >>= 8)
      *ex_ptr_++ = static_cast<uint8_t>(bits_);
    bit_count_ = 0;
  }

  const uint8_t* literals_data() const noexcept { return literals_buf_.data(); }
  size_t literal_count() const noexcept {
    return static_cast<size_t>(lit_ptr_ - literals_buf_.data());
  }
  const uint8_t* literal_codes_data() const noexcept { return literal_codes_buf_.data(); }
  const uint8_t* match_codes_data() const noexcept { return match_codes_buf_.data(); }
  const uint8_t* offset_codes_data() const noexcept { return offset_codes_buf_.data(); }
  size_t sequence_count() const noexcept {
    return static_cast<size_t>(oc_ptr_ - offset_codes_buf_.data());
  }
  const uint8_t* extra_data() const noexcept { return extra_buf_.data(); }
  size_t extra_size() const noexcept {
    return static_cast<size_t>(ex_ptr_ - extra_buf_.data());
  }

  uint32_t repeat[2];

 private:
  inline uint8_t LengthCode(uint32_t length, uint32_t direct) noexcept {
    if (length < direct)
      return static_cast<uint8_t>(length);
    const int high = HighBit(length);
    PutBits(length - (1u << high), high);
    return static_cast<uint8_t>(direct + high - HighBit(direct));
  }

  inline void PutBits(uint32_t value, int count) noexcept {
    bits_ |= static_cast<uint64_t>(value) << bit_count_;
    bit_count_ += count;
    if (bit_count_ >= 32) {
      Write32(ex_ptr_, static_cast<uint32_t>(bits_));
      ex_ptr_ += 4;
      bits_ >>= 32;
      bit_count_ -= 32;
    }
  }

  std::vector<uint8_t> literals_buf_;
  std::vector<uint8_t> literal_codes_buf_;
  std::vector<uint8_t> match_codes_buf_;
  std::vector<uint8_t> offset_codes_buf_;
  std::vector<uint8_t> extra_buf_;
  uint8_t* lit_ptr_ = nullptr;
  uint8_t* lc_ptr_ = nullptr;
  uint8_t* mc_ptr_ = nullptr;
  uint8_t* oc_ptr_ = nullptr;
  uint8_t* ex_ptr_ = nullptr;
  uint64_t bits_ = 0;
  int bit_count_ = 0;
};

/// @return how many bytes at `a` and `b` are equal, where a < b.
inline size_t CommonLength(const uint8_t* a, const uint8_t* b,
                           const uint8_t* end) noexcept {
  const uint8_t* start = b;
  while (end - b >= 8) {
    const uint64_t diff = Read64(a) ^ Read64(b);
    if (diff != 0)
      return static_cast<size_t>(b - start) + (std::countr_zero(diff) >> 3);
    a += 8;
    b += 8;
  }
  while (b < end && *a == *b) {
    ++a;
    ++b;
  }
  return static_cast<size_t>(b - start);
}

struct Match {
  size_t length = 0;
  uint32_t offset = 0;
  int value = 0;  // Estimated savings, in quarters of a byte.
};

/// 4-way set-associative hash table with 14-bit inline prefix tags:
/// fetches all 4 match candidates in a single 16-byte cache line and filters
/// >99.99% of hash collisions in registers before touching `base_`.
class MatchFinder {
 public:
  struct alignas(16) Bucket {
    uint32_t p[4];
  };

  static constexpr uint32_t kPosBits = 18;
  static constexpr uint32_t kPosMask = (1u << kPosBits) - 1u;
  static constexpr uint32_t kTagMask = ~kPosMask;
  static_assert(kBlockSize <= (1u << kPosBits),
                "pos must fit in kPosBits with sentinel room");

  void Reset(const uint8_t* base, size_t size) {
    base_ = base;
    end_ = base + size;
    const int bits = std::clamp(static_cast<int>(std::bit_width(size)) - 2, 7,
                                kMaxHashBits);
    shift_ = 32 - bits;
    const size_t num_buckets = size_t(1) << bits;
    if (buckets_.size() != num_buckets) {
      buckets_.resize(num_buckets);
    }
    std::memset(buckets_.data(), 0xFF, num_buckets * sizeof(Bucket));
    if (size >= kMinMatch) {
      InsertOne(0);
    }
  }

  inline void InsertOne(size_t pos) noexcept {
    const uint32_t mixed = Read32(base_ + pos) * 2654435761u;
    const uint32_t h = mixed >> shift_;
    const uint32_t entry = (mixed << kPosBits) | static_cast<uint32_t>(pos);
    Bucket& b = buckets_[h];
    b.p[3] = b.p[2];
    b.p[2] = b.p[1];
    b.p[1] = b.p[0];
    b.p[0] = entry;
  }

  /// Insert a bounded set of positions across a matched range [start, end).
  inline void InsertMatch(size_t start, size_t end) noexcept {
    if (end <= start + 1) return;
    const size_t span = end - start;
    if (span <= 4) {
      for (size_t p = start + 1; p < end; ++p)
        InsertOne(p);
    } else {
      InsertOne(start + 1);
      InsertOne(end - 2);
      InsertOne(end - 1);
    }
  }

  /// `pos` must not decrease, and must be at least 4 bytes before the end.
  inline Match Find(size_t pos, const uint32_t repeat[2]) noexcept {
    const uint8_t* const here = base_ + pos;
    const uint32_t start = Read32(here);
    const uint32_t mixed = start * 2654435761u;
    const uint32_t h = mixed >> shift_;
    const uint32_t tag = mixed << kPosBits;
    Bucket& b = buckets_[h];
    const uint32_t c0 = b.p[0];
    const uint32_t c1 = b.p[1];
    const uint32_t c2 = b.p[2];
    const uint32_t c3 = b.p[3];
    b.p[3] = c2;
    b.p[2] = c1;
    b.p[1] = c0;
    b.p[0] = tag | static_cast<uint32_t>(pos);

    Match best;
    for (int i = 0; i < 2; ++i) {
      const uint32_t offset = repeat[i];
      if (offset <= pos && Read32(here - offset) == start) {
        const size_t length = 4 + CommonLength(here + 4 - offset, here + 4, end_);
        Consider(length, offset, static_cast<int>(length * 4) - kRepeatCost, &best);
        if (length >= kGoodLength)
          return best;
      }
    }

    const uint32_t cands[4] = {c0, c1, c2, c3};
    const int limit = (best.length >= 12) ? 2 : 4;
    for (int i = 0; i < limit; ++i) {
      const uint32_t entry = cands[i];
      if (entry == kNone) break;
      if ((entry & kTagMask) != tag) continue;
      const uint32_t candidate = entry & kPosMask;
      const uint8_t* const from = base_ + candidate;
      if (here + best.length < end_ && from[best.length] == here[best.length] &&
          Read32(from) == start) {
        const size_t length = 4 + CommonLength(from + 4, here + 4, end_);
        const uint32_t offset = static_cast<uint32_t>(pos - candidate);
        Consider(length, offset,
                 static_cast<int>(length * 4) - kOffsetCost - HighBit(offset),
                 &best);
        if (length >= kGoodLength)
          break;
      }
    }
    return best;
  }

  /// Do not look for anything better than a match of this length.
  static constexpr size_t kGoodLength = 48;
  static constexpr size_t kLazyThreshold = 32;

 private:
  static constexpr uint32_t kNone = UINT32_MAX;
  static constexpr int kRepeatCost = 8;
  static constexpr int kOffsetCost = 4;

  static inline void Consider(size_t length, uint32_t offset, int value,
                              Match* best) noexcept {
    if (value > best->value)
      *best = {length, offset, value};
  }

  const uint8_t* base_ = nullptr;
  const uint8_t* end_ = nullptr;
  int shift_ = 0;
  std::vector<Bucket> buckets_;
};

void FindSequences(const uint8_t* base, size_t size, SequenceWriter* out) {
  thread_local MatchFinder finder;
  finder.Reset(base, size);
  constexpr int kLazyMargin = 4;
  const size_t limit = size > kReadAhead ? size - kReadAhead : 0;
  size_t anchor = 0;  // Start of the literals not yet written.
  size_t pos = 1;
  while (pos < limit) {
    Match match = finder.Find(pos, out->repeat);
    if (match.length == 0) {
      pos += 1 + ((pos - anchor) >> 7);
      continue;
    }
    if (pos + 1 < limit && match.length < MatchFinder::kLazyThreshold) {
      const Match later = finder.Find(pos + 1, out->repeat);
      if (later.value > match.value + kLazyMargin) {
        match = later;
        ++pos;
      }
    }
    while (pos > anchor && match.offset < pos &&
           base[pos - 1] == base[pos - 1 - match.offset]) {
      --pos;
      ++match.length;
    }
    out->Add(base + anchor, pos - anchor, match.length, match.offset);
    const size_t match_start = pos;
    pos = anchor = pos + match.length;
    finder.InsertMatch(match_start, std::min(pos, limit));
  }
  out->AppendTailLiterals(base + anchor, size - anchor);
}

void CompressBlock(const uint8_t* src, size_t size, std::string* out) {
  thread_local SequenceWriter seq;
  seq.Reset(size);
  FindSequences(src, size, &seq);
  seq.FlushBits();

  out->clear();
  out->reserve(kBlockHeaderSize + kPayloadHeaderSize + size / 2 + 1024);
  out->resize_and_overwrite(kBlockHeaderSize + kPayloadHeaderSize,
                            [&](char* buf, size_t) -> size_t {
    auto* p = reinterpret_cast<uint8_t*>(buf);
    Write32(p + 5, static_cast<uint32_t>(seq.sequence_count()));
    Write32(p + 9, static_cast<uint32_t>(seq.literal_count()));
    Write32(p + 13, static_cast<uint32_t>(seq.extra_size()));
    return kBlockHeaderSize + kPayloadHeaderSize;
  });

  rans::EncodeStream(seq.literals_data(), seq.literal_count(), out);
  rans::EncodeStream(seq.literal_codes_data(), seq.sequence_count(), out);
  rans::EncodeStream(seq.match_codes_data(), seq.sequence_count(), out);
  rans::EncodeStream(seq.offset_codes_data(), seq.sequence_count(), out);
  if (seq.extra_size() > 0) {
    out->append(reinterpret_cast<const char*>(seq.extra_data()), seq.extra_size());
  }

  uint8_t mode = kModeLz;
  if (out->size() >= kBlockHeaderSize + size) {
    mode = kModeRaw;
    out->resize_and_overwrite(kBlockHeaderSize + size,
                              [&](char* buf, size_t) -> size_t {
      std::memcpy(buf + kBlockHeaderSize, src, size);
      return kBlockHeaderSize + size;
    });
  }
  const uint32_t payload_size =
      static_cast<uint32_t>(out->size() - kBlockHeaderSize);
  Write32(reinterpret_cast<uint8_t*>(out->data()), payload_size);
  (*out)[4] = static_cast<char>(mode);
}

// ---------------------------------------------------------------------------
// Decompression
// ---------------------------------------------------------------------------

/// Reads the extra bits. Reading past the end yields zeros or slack, caught by Overrun().
class BitReader {
 public:
  /// `data` must be followed by at least 8 readable bytes.
  BitReader(const uint8_t* data, size_t size) noexcept
      : data_(data), size_(size) {}

  inline void Refill() noexcept {
    const size_t byte = std::min(position_ >> 3, size_);
    bits_ = Read64(data_ + byte) >> (position_ & 7);
  }
  /// At most 56 bits may be read after a Refill().
  inline uint32_t Read(uint32_t count) noexcept {
    const uint32_t v = static_cast<uint32_t>(bits_ & ((1ULL << count) - 1));
    bits_ >>= count;
    position_ += count;
    return v;
  }
  bool Overrun() const noexcept { return position_ > size_ * 8; }

 private:
  const uint8_t* data_;
  size_t size_;
  size_t position_ = 0;
  uint64_t bits_ = 0;
};

/// Copy a match that may overlap its own output. `room` is the space from `dst`
/// to the end of the block, at least `length`.
inline void CopyMatch(uint8_t* dst, size_t offset, size_t length,
                      size_t room) noexcept {
  const uint8_t* src = dst - offset;
  if (offset == 1) {
    std::memset(dst, *src, length);
    return;
  }
  if (length + kCopySlack > room) {
    for (size_t i = 0; i < length; ++i)
      dst[i] = src[i];
    return;
  }
  uint8_t* const end = dst + length;
  if (offset >= 16) {
    do {
      std::memcpy(dst, src, 16);
      dst += 16;
      src += 16;
    } while (dst < end);
    return;
  }
  if (offset < 8) {
    for (size_t i = 0; i < 8; ++i)
      dst[i] = src[i];
    dst += 8;
    src = dst - offset * ((7 + offset) / offset);
  }
  while (dst < end) {
    std::memcpy(dst, src, 8);
    dst += 8;
    src += 8;
  }
}

bool DecompressLz(const uint8_t* src, const uint8_t* src_end,
                  const uint8_t* stream_end, uint8_t* dst, size_t raw_size) {
  if (static_cast<size_t>(src_end - src) < kPayloadHeaderSize)
    return false;
  const size_t sequence_count = Read32(src);
  const size_t literal_count = Read32(src + 4);
  const size_t extra_size = Read32(src + 8);
  src += kPayloadHeaderSize;
  if (literal_count > raw_size || sequence_count > raw_size / kMinMatch)
    return false;

  // Literals first, followed by slack for copies that read too much, then codes.
  thread_local std::vector<uint8_t> buffer;
  const size_t needed = literal_count + kCopySlack + 3 * sequence_count;
  if (buffer.size() < needed)
    buffer.resize(needed);
  uint8_t* const literals = buffer.data();
  uint8_t* const literal_codes = literals + literal_count + kCopySlack;
  uint8_t* const match_codes = literal_codes + sequence_count;
  uint8_t* const offset_codes = match_codes + sequence_count;
  if (!rans::DecodeStream(&src, src_end, literals, literal_count) ||
      !rans::DecodeStream(&src, src_end, literal_codes, sequence_count) ||
      !rans::DecodeStream(&src, src_end, match_codes, sequence_count) ||
      !rans::DecodeStream(&src, src_end, offset_codes, sequence_count) ||
      static_cast<size_t>(src_end - src) != extra_size) {
    return false;
  }

  thread_local std::vector<uint8_t> extra_pad;
  const uint8_t* extra_ptr = src;
  if (static_cast<size_t>(stream_end - src) < extra_size + 8) {
    extra_pad.resize(extra_size + 8);
    if (extra_size > 0)
      std::memcpy(extra_pad.data(), src, extra_size);
    std::memset(extra_pad.data() + extra_size, 0, 8);
    extra_ptr = extra_pad.data();
  }
  BitReader bits(extra_ptr, extra_size);

  const uint8_t* literal = literals;
  const uint8_t* const literal_end = literals + literal_count;
  uint8_t* out = dst;
  uint8_t* const out_end = dst + raw_size;
  size_t repeat[2] = {kInitialRepeat[0], kInitialRepeat[1]};

  constexpr uint32_t kLitDirectHi = 4;   // HighBit(16)
  constexpr uint32_t kMatchDirectHi = 5; // HighBit(32)

  for (size_t i = 0; i < sequence_count; ++i) {
    // At most 3 * 18 = 54 bits are read per sequence, so one Refill() suffices.
    bits.Refill();

    size_t literal_length = literal_codes[i];
    if (literal_length >= kLiteralDirect) {
      const uint32_t high = static_cast<uint32_t>(literal_length) - kLiteralDirect + kLitDirectHi;
      if (high > kMaxLengthBits) return false;
      literal_length = (size_t(1) << high) + bits.Read(high);
    }

    size_t match_length = match_codes[i];
    if (match_length >= kMatchDirect) {
      const uint32_t high = static_cast<uint32_t>(match_length) - kMatchDirect + kMatchDirectHi;
      if (high > kMaxLengthBits) return false;
      match_length = (size_t(1) << high) + bits.Read(high);
    }
    match_length += kMinMatch;

    size_t offset;
    const uint32_t offset_code = offset_codes[i];
    if (offset_code == 0) {
      offset = repeat[0];
    } else if (offset_code == 1) {
      offset = repeat[1];
      std::swap(repeat[0], repeat[1]);
    } else {
      const uint32_t high = offset_code - kFirstOffsetCode;
      if (high > kMaxLengthBits) return false;
      offset = (size_t(1) << high) + bits.Read(high);
      repeat[1] = repeat[0];
      repeat[0] = offset;
    }

    const size_t room = static_cast<size_t>(out_end - out);
    if (literal_length > static_cast<size_t>(literal_end - literal) ||
        literal_length + match_length > room ||
        offset > static_cast<size_t>(out - dst) + literal_length) {
      return false;
    }
    if (literal_length <= 16 && room >= 16) {
      std::memcpy(out, literal, 16);
    } else {
      std::memcpy(out, literal, literal_length);
    }
    out += literal_length;
    literal += literal_length;

    const size_t match_room = room - literal_length;
    if (offset >= 16 && match_length <= 32 && match_room >= 32) {
      const uint8_t* msrc = out - offset;
      std::memcpy(out, msrc, 16);
      if (match_length > 16) {
        std::memcpy(out + 16, msrc + 16, 16);
      }
    } else {
      CopyMatch(out, offset, match_length, match_room);
    }
    out += match_length;
  }

  const size_t rest = static_cast<size_t>(literal_end - literal);
  if (bits.Overrun() || rest != static_cast<size_t>(out_end - out))
    return false;
  if (rest > 0)
    std::memcpy(out, literal, rest);
  return true;
}

}  // namespace

bool Compress(const void* src, size_t src_len, std::string* out) {
  out->clear();
  if (src_len == 0 || src_len > kMaxRawSize)
    return false;
  const auto* in = static_cast<const uint8_t*>(src);
  const size_t block_count = (src_len + kBlockSize - 1) / kBlockSize;
  std::vector<std::string> blocks(block_count);
  rans::ParallelFor(block_count, [&](size_t i) {
    const size_t pos = i * kBlockSize;
    CompressBlock(in + pos, std::min(kBlockSize, src_len - pos), &blocks[i]);
  });

  std::vector<size_t> offsets(block_count);
  size_t total = kHeaderSize;
  for (size_t i = 0; i < block_count; ++i) {
    offsets[i] = total;
    total += blocks[i].size();
  }
  if (total >= src_len - src_len / 12)
    return false;

  out->resize_and_overwrite(total, [&](char* buf, size_t) -> size_t {
    auto* p = reinterpret_cast<uint8_t*>(buf);
    std::memcpy(p, kMagic, sizeof(kMagic));
    Write64(p + 4, static_cast<uint64_t>(src_len));
    if (total >= (256u << 10) && block_count > 1) {
      rans::ParallelFor(block_count, [&](size_t i) {
        std::memcpy(buf + offsets[i], blocks[i].data(), blocks[i].size());
      });
    } else {
      for (size_t i = 0; i < block_count; ++i) {
        std::memcpy(buf + offsets[i], blocks[i].data(), blocks[i].size());
      }
    }
    return total;
  });
  return true;
}

bool IsCompressed(const void* data, size_t len) noexcept {
  return len >= sizeof(kMagic) && std::memcmp(data, kMagic, sizeof(kMagic)) == 0;
}

bool Decompress(const void* data, size_t len, std::string* out) {
  out->clear();
  if (len < kHeaderSize || !IsCompressed(data, len))
    return false;
  const auto* in = static_cast<const uint8_t*>(data);
  const uint8_t* const end = in + len;
  const uint64_t raw_size = Read64(in + 4);
  if (raw_size == 0 || raw_size > kMaxRawSize)
    return false;
  in += kHeaderSize;

  struct Block {
    const uint8_t* payload;
    size_t size;
    uint8_t mode;
  };
  const size_t block_count =
      (static_cast<size_t>(raw_size) + kBlockSize - 1) / kBlockSize;
  std::vector<Block> blocks;
  blocks.reserve(block_count);
  for (size_t i = 0; i < block_count; ++i) {
    if (static_cast<size_t>(end - in) < kBlockHeaderSize)
      return false;
    const Block block = {in + kBlockHeaderSize, Read32(in), in[4]};
    in += kBlockHeaderSize;
    if (static_cast<size_t>(end - in) < block.size)
      return false;
    in += block.size;
    blocks.push_back(block);
  }
  if (in != end)
    return false;

  bool ok = true;
  out->resize_and_overwrite(static_cast<size_t>(raw_size),
                            [&](char* buf, size_t) -> size_t {
    auto* const dst = reinterpret_cast<uint8_t*>(buf);
    if (block_count == 1) {
      const Block& block = blocks[0];
      const size_t size = static_cast<size_t>(raw_size);
      if (block.mode == kModeLz) {
        ok = DecompressLz(block.payload, block.payload + block.size, end, dst, size);
      } else if (block.mode == kModeRaw && block.size == size) {
        std::memcpy(dst, block.payload, size);
        ok = true;
      } else {
        ok = false;
      }
    } else {
      std::atomic<bool> par_ok{true};
      rans::ParallelFor(block_count, [&](size_t i) {
        if (!par_ok.load(std::memory_order_relaxed)) return;
        const Block& block = blocks[i];
        const size_t pos = i * kBlockSize;
        const size_t size = std::min(kBlockSize, static_cast<size_t>(raw_size) - pos);
        bool block_ok = false;
        if (block.mode == kModeLz) {
          block_ok = DecompressLz(block.payload, block.payload + block.size, end,
                                  dst + pos, size);
        } else if (block.mode == kModeRaw && block.size == size) {
          std::memcpy(dst + pos, block.payload, size);
          block_ok = true;
        }
        if (!block_ok)
          par_ok.store(false, std::memory_order_relaxed);
      });
      ok = par_ok.load(std::memory_order_acquire);
    }
    return ok ? static_cast<size_t>(raw_size) : 0;
  });
  if (!ok)
    out->clear();
  return ok;
}

}  // namespace shuriken::lz
