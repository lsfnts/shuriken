// Shuriken: compression for action cache blobs, based on lithify's lz.rs (level
// 3, its default), but not compatible with it. Repeats are found first (LZ77),
// and what is left goes through the entropy coder in shuriken_rans.cc.
//
// Blob:  "LZR1", varint length, blocks
// Block: 0, varint length, bytes
//     or 1, varint length, rANS streams: literals, literal length codes,
//           match length codes, offset codes; then varint size, extra bits
//
// A sequence copies some literals, then a match from earlier in the output. Its
// numbers are a code each, which the entropy coder shrinks, and the low bits
// that say little are kept apart as they are.

#include "shuriken_lz.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <utility>
#include <atomic>
#include <vector>

#include "shuriken_rans.h"
#include "shuriken_scheduler.h"
#include "shuriken_simd.h"

namespace shuriken::lz {

namespace {

constexpr char kMagic[4] = {'L', 'Z', 'R', '1'};
constexpr char kMagicParallel[4] = {'L', 'Z', 'R', '2'};
constexpr uint64_t kMaxRawSize = 512ULL << 20;
constexpr size_t kBlock = 256 * 1024;
constexpr size_t kMinMatch = 3;
// What most copies are done with.
constexpr size_t kChunk = 16;

constexpr uint8_t kStored = 0;
constexpr uint8_t kSequences = 1;

struct Code {
  uint8_t code;
  uint8_t bits;  // How many of the number's low bits the code leaves out.
};

constexpr Code CodeOf(uint32_t value) {
  if (value < 16)
    return {static_cast<uint8_t>(value), 0};
  const uint32_t log = static_cast<uint32_t>(std::bit_width(value)) - 1;
  const uint32_t half = value >> (log - 1) & 1;
  return {static_cast<uint8_t>(16 + (log - 4) * 2 + half),
          static_cast<uint8_t>(log - 1)};
}

/// CodeOf() for the numbers that nearly all are.
constexpr std::array<Code, 256> kCodes = [] {
  std::array<Code, 256> codes{};
  for (uint32_t value = 0; value < 256; ++value)
    codes[value] = CodeOf(value);
  return codes;
}();

struct Number {
  uint32_t base;
  uint32_t bits;
};

/// The lowest number of each code, and how many bits to add to it. Codes that
/// no length in a block has get a number that is too large for one.
constexpr std::array<Number, 256> kNumbers = [] {
  std::array<Number, 256> numbers{};
  constexpr uint32_t kCodesUsed = 16 + 2 * (std::bit_width(kBlock) - 1 - 4);
  for (uint32_t code = 0; code < 256; ++code) {
    const uint32_t log = 4 + (code - 16) / 2;
    if (code < 16)
      numbers[code] = {code, 0};
    else if (code < kCodesUsed)
      numbers[code] = {(2 + (code & 1)) << (log - 1), log - 1};
    else
      numbers[code] = {1u << 30, 0};
  }
  return numbers;
}();

/// Codes below this repeat one of the last offsets.
constexpr size_t kRecent = 3;

/// The offsets used last, the latest first. They are often used again but not
/// predictably, so there should be no branches here.
struct Recent {
  size_t offsets[kRecent] = {1, 4, 8};

  /// Where `offset` is, or kRecent if it is new.
  size_t Find(size_t offset) const {
    size_t index = offset == offsets[2] ? 2 : kRecent;
    index = offset == offsets[1] ? 1 : index;
    return offset == offsets[0] ? 0 : index;
  }

  /// Put `offset`, which was at `index`, in front.
  void Push(size_t offset, size_t index) {
    const size_t first = offsets[0], second = offsets[1], third = offsets[2];
    offsets[0] = offset;
    offsets[1] = index == 0 ? second : first;
    offsets[2] = index <= 1 ? third : second;
  }
};

inline uint32_t Load32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint64_t Load64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint32_t LowBits(uint64_t word, uint32_t count) {
  return static_cast<uint32_t>(word & ((uint64_t{1} << count) - 1));
}

// ---------------------------------------------------------------------------
// Compression
// ---------------------------------------------------------------------------

/// How many bytes are the same at both places, before `end` (cascading AVX-512/AVX2/SSE4.2/SWAR).
inline size_t Common(const uint8_t* earlier, const uint8_t* at,
                     const uint8_t* end) {
  return simd::MatchLen(earlier, at, static_cast<size_t>(end - at));
}

/// The streams of one block.
class Sequences {
 public:
  Sequences()
      : literals_(kBlock + kChunk),
        literal_lengths_(kMaxCount),
        match_lengths_(kMaxCount),
        offsets_(kMaxCount),
        extra_(kMaxCount * 8 + 8) {}

  void Clear() {
    literal_count_ = count_ = extra_size_ = 0;
    bits_ = 0;
    bit_count_ = 0;
  }

  /// Add the `run` literals at `literals`, then a match. `end` is that of all
  /// data.
  inline void Push(const uint8_t* literals, const uint8_t* end, size_t run,
                   size_t len, size_t offset, Recent* recent) {
    // Most runs are short, and a copy of a fixed size is much faster.
    uint8_t* const to = literals_.data() + literal_count_;
    if (run <= kChunk && static_cast<size_t>(end - literals) >= kChunk)
      std::memcpy(to, literals, kChunk);
    else
      std::memcpy(to, literals, run);
    literal_count_ += run;

    len -= kMinMatch;
    const Code run_code = run < 256 ? kCodes[run] : CodeOf(static_cast<uint32_t>(run));
    const Code len_code = len < 256 ? kCodes[len] : CodeOf(static_cast<uint32_t>(len));
    literal_lengths_[count_] = run_code.code;
    match_lengths_[count_] = len_code.code;
    // At most 16 bits each.
    PutBits(LowBits(run, run_code.bits) | LowBits(len, len_code.bits) << run_code.bits,
            run_code.bits + len_code.bits);
    const size_t index = recent->Find(offset);
    recent->Push(offset, index);
    const uint32_t log =
        index == kRecent ? static_cast<uint32_t>(std::bit_width(offset)) - 1 : 0;
    offsets_[count_] = static_cast<uint8_t>(index + log);
    PutBits(static_cast<uint32_t>(offset), log);
    ++count_;
  }

  void PushLast(const uint8_t* literals, size_t run) {
    std::memcpy(literals_.data() + literal_count_, literals, run);
    literal_count_ += run;
  }

  void Write(simd::IsaTier tier, std::string* out) {
    rans::PutStream(literals_.data(), literal_count_, tier, out);
    rans::PutStream(literal_lengths_.data(), count_, tier, out);
    rans::PutStream(match_lengths_.data(), count_, tier, out);
    rans::PutStream(offsets_.data(), count_, tier, out);
    std::memcpy(extra_.data() + extra_size_, &bits_, sizeof(bits_));
    extra_size_ += (bit_count_ + 7) / 8;
    rans::PutVarint(extra_size_, out);
    out->append(reinterpret_cast<const char*>(extra_.data()), extra_size_);
  }

 private:
  // The search only takes matches of 4 bytes or more.
  static constexpr size_t kMaxCount = kBlock / 4 + 1;

  /// Add the lowest `count` bits, at most 32.
  inline void PutBits(uint32_t value, uint32_t count) {
    // Always writes, since a branch on being full would often be wrong.
    const uint64_t bits = bits_ | uint64_t{LowBits(value, count)} << bit_count_;
    const uint32_t total = bit_count_ + count;
    std::memcpy(extra_.data() + extra_size_, &bits, sizeof(bits));
    extra_size_ += total / 8;
    bits_ = bits >> (total & ~7u);
    bit_count_ = total % 8;
  }

  std::vector<uint8_t> literals_;
  std::vector<uint8_t> literal_lengths_;
  std::vector<uint8_t> match_lengths_;
  std::vector<uint8_t> offsets_;
  std::vector<uint8_t> extra_;
  size_t literal_count_ = 0;
  size_t count_ = 0;
  size_t extra_size_ = 0;
  uint64_t bits_ = 0;
  uint32_t bit_count_ = 0;  // Less than 8 between calls.
};

/// Takes the first good match it sees. Two tables have the last place of 8 and
/// of 5 bytes, so that a long match counts over a near one.
class Search {
 public:
  /// Get ready for new data.
  void Start(const uint8_t* data, size_t len) {
    // A small table stays in the processor's cache.
    const int most = std::bit_width(len);
    const int long_bits = std::clamp(most, 6, 15);
    const int short_bits = std::clamp(most - 1, 6, 14);
    long_shift_ = 64 - long_bits;
    short_shift_ = 64 - short_bits;
    // Above all places of the data before, so the tables need no clearing.
    base_ += len_ + 1;
    len_ = static_cast<uint32_t>(len);
    if (base_ > UINT32_MAX - 2 * static_cast<uint32_t>(kMaxRawSize)) {
      std::fill(long_.begin(), long_.end(), 0);
      std::fill(short_.begin(), short_.end(), 0);
      base_ = 1;
    }
    if (long_.size() < size_t{1} << long_bits)
      long_.resize(size_t{1} << long_bits);
    if (short_.size() < size_t{1} << short_bits)
      short_.resize(size_t{1} << short_bits);
    data_ = data;
  }

  /// Find the sequences of the block from `from` to `to`.
  void Run(size_t from, size_t to, Recent* last_offsets, Sequences* found) {
    // Copies, since each write of a byte could change what a pointer leads to.
    Recent recent_copy = *last_offsets;
    Recent* const recent = &recent_copy;
    uint32_t* const long_table = long_.data();
    uint32_t* const short_table = short_.data();
    const int long_shift = long_shift_;
    const int short_shift = short_shift_;
    const uint32_t base = base_;
    // These put a place in a slot. They return the last place that had the same
    // bytes, or others with their hash. It is far above any other when there
    // was none.
    const auto SwapLong = [=](uint64_t word, size_t place) -> size_t {
      return std::exchange(long_table[word * kPrime >> long_shift],
                           base + static_cast<uint32_t>(place)) - base;
    };
    // Only 5 bytes count.
    const auto SwapShort = [=](uint64_t word, size_t place) -> size_t {
      return std::exchange(short_table[(word << 24) * kPrime >> short_shift],
                           base + static_cast<uint32_t>(place)) - base;
    };
    const uint8_t* const data = data_;
    const uint8_t* const data_end = data + len_;
    const uint8_t* const end = data + to;
    size_t at = from;
    size_t literals = from;
    // The next place has 8 bytes too.
    const size_t last = to > 9 ? to - 9 : 0;
    while (at < last) {
      // Most places have none of the three, which is one branch then.
      const uint64_t here = Load64(data + at);
      const size_t far = SwapLong(here, at);
      const size_t near = SwapShort(here, at);
      const size_t again = recent->offsets[0];
      const size_t before = again <= at ? at - again : at;
      const bool is_again =
          (Load32(data + before + 1) == static_cast<uint32_t>(here >> 8)) &
          (before < at);
      const bool is_far =
          (Load64(data + std::min(far, at)) == here) & (far < at);
      const bool is_near = (Load32(data + std::min(near, at)) ==
                            static_cast<uint32_t>(here)) &
                           (near < at);
      if (!(is_again | is_far | is_near)) {
        // Data without repeats, such as an archive, goes by faster.
        at += 1 + ((at - literals) >> 7);
        continue;
      }

      size_t start = at + is_again;
      size_t earlier = is_again ? before + 1 : near;
      if (!is_again) {
        const uint64_t next = Load64(data + at + 1);
        const size_t after = SwapLong(next, at + 1);
        // Which of them it is can not be predicted, so no branches.
        const bool is_after = !is_far & (after <= at) &
                              (Load64(data + std::min(after, at)) == next);
        start += is_after;
        earlier = is_after ? after : earlier;
        earlier = is_far ? far : earlier;
      }
      size_t len = 4 + Common(data + earlier + 4, data + start + 4, end);
      const size_t match_end = start + len;
      // The same backwards, for up to 8 bytes.
      if (earlier >= 8) {
        const uint64_t differ =
            Load64(data + start - 8) ^ Load64(data + earlier - 8);
        len += std::min(static_cast<size_t>(std::countl_zero(differ) / 8),
                        start - literals);
      }
      found->Push(data + literals, data_end, match_end - len - literals, len,
                  start - earlier, recent);
      const size_t inside = at + 2;
      at = literals = match_end;
      if (at >= last)
        break;
      for (const size_t place : {inside, at - 2}) {
        const uint64_t word = Load64(data + place);
        SwapLong(word, place);
        SwapShort(word, place);
      }
      // Two offsets often take turns.
      while (at < last && recent->offsets[1] <= at &&
             Load32(data + at) == Load32(data + at - recent->offsets[1])) {
        const size_t offset = recent->offsets[1];
        len = 4 + Common(data + at + 4 - offset, data + at + 4, end);
        const uint64_t word = Load64(data + at);
        SwapLong(word, at);
        SwapShort(word, at);
        found->Push(data + at, data_end, 0, len, offset, recent);
        at = literals = at + len;
      }
    }
    found->PushLast(data + literals, to - literals);
    *last_offsets = recent_copy;
  }

 private:
  static constexpr uint64_t kPrime = 0x9E3779B185EBCA87ULL;

  const uint8_t* data_ = nullptr;
  std::vector<uint32_t> long_;
  std::vector<uint32_t> short_;
  int long_shift_ = 0;
  int short_shift_ = 0;
  uint32_t base_ = 0;  // Added to the places in the tables.
  uint32_t len_ = 0;
};

// ---------------------------------------------------------------------------
// Decompression
// ---------------------------------------------------------------------------

class BitReader {
 public:
  BitReader(const uint8_t* bytes, size_t size) : bytes_(bytes), size_(size) {}

  /// At least the next 57 bits. There are zeros after the end.
  inline uint64_t Peek() const {
    const size_t from = at_ / 8;
    uint64_t word = 0;
    if (from + 8 <= size_)
      word = Load64(bytes_ + from);
    else if (from < size_)
      std::memcpy(&word, bytes_ + from, size_ - from);
    return word >> (at_ % 8);
  }
  void Skip(size_t bits) { at_ += bits; }
  bool IsDone() const { return (at_ + 7) / 8 == size_; }

 private:
  const uint8_t* bytes_;
  size_t size_;
  size_t at_ = 0;
};

/// Repeat `len` bytes from `offset` before `to`. Writes up to kSlack more.
inline void Repeat(uint8_t* to, size_t offset, size_t len) {
  const uint8_t* const from = to - offset;
  if (offset >= kChunk) [[likely]] {
    // Nearly all end here, so there is one branch that is seldom wrong.
    std::memcpy(to, from, kChunk);
    std::memcpy(to + kChunk, from + kChunk, kChunk);
    for (size_t done = 2 * kChunk; done < len; done += kChunk)
      std::memcpy(to + done, from + done, kChunk);
    return;
  }
  // It runs into what it writes. After 8 bytes, there is a repeat of them at a
  // distance of 8 or more.
  static constexpr uint8_t kDistance[kChunk] = {0, 8,  8,  9,  8,  10, 12, 14,
                                                8, 9,  10, 11, 12, 13, 14, 15};
  if (offset >= 8) {
    std::memcpy(to, from, 8);
  } else {
    for (size_t i = 0; i < 8; ++i)
      to[i] = from[i];
  }
  const size_t distance = kDistance[offset];
  for (size_t done = 8; done < len; done += 8)
    std::memcpy(to + done, to + done - distance, 8);
}

/// Memory for the streams, kept between blobs.
struct Streams {
  std::vector<uint8_t> literals, literal_lengths, match_lengths, offsets;
};

/// Decode a block to `out`, which is after `at` other bytes of output and is
/// followed by kSlack more than its `size`.
bool ReadSequences(const uint8_t** in, const uint8_t* in_end,
                   simd::IsaTier tier, Streams* streams, Recent* recent,
                   uint8_t* out, size_t at, size_t size) {
  size_t literal_count, count, match_count, offset_count;
  uint64_t extra_size;
  if (!rans::TakeStream(in, in_end, size, tier, &streams->literals,
                        &literal_count) ||
      !rans::TakeStream(in, in_end, size, tier, &streams->literal_lengths,
                        &count) ||
      !rans::TakeStream(in, in_end, size, tier, &streams->match_lengths,
                        &match_count) ||
      !rans::TakeStream(in, in_end, size, tier, &streams->offsets,
                        &offset_count) ||
      count != match_count || count != offset_count ||
      !rans::TakeVarint(in, in_end, &extra_size) ||
      extra_size > static_cast<size_t>(in_end - *in)) {
    return false;
  }
  BitReader extra(*in, static_cast<size_t>(extra_size));
  *in += extra_size;

  const uint8_t* literal = streams->literals.data();
  const uint8_t* const literal_end = literal + literal_count;
  const uint8_t* const literal_lengths = streams->literal_lengths.data();
  const uint8_t* const match_lengths = streams->match_lengths.data();
  const uint8_t* const offsets = streams->offsets.data();
  size_t left = size;
  // A copy, since each write to `out` could change what a pointer leads to.
  Recent last = *recent;
  for (size_t i = 0; i < count; ++i) {
    // The lengths have 16 bits each at most, and the offset 30.
    uint64_t word = extra.Peek();
    const Number run_number = kNumbers[literal_lengths[i]];
    const size_t run = run_number.base + LowBits(word, run_number.bits);
    word >>= run_number.bits;
    const Number len_number = kNumbers[match_lengths[i]];
    const size_t len =
        size_t{len_number.base} + LowBits(word, len_number.bits) + kMinMatch;
    word >>= len_number.bits;
    const uint32_t length_bits = run_number.bits + len_number.bits;
    extra.Skip(length_bits);

    const size_t index = std::min<size_t>(offsets[i], kRecent);
    const uint32_t log = offsets[i] - static_cast<uint32_t>(index);
    if (log > 30)
      return false;
    if (length_bits + log > 57)
      word = extra.Peek();
    extra.Skip(log);
    const size_t choices[kRecent + 1] = {
        last.offsets[0], last.offsets[1], last.offsets[2],
        (size_t{1} << log) + LowBits(word, log)};
    const size_t offset = choices[index];
    last.Push(offset, index);

    if (run > static_cast<size_t>(literal_end - literal) || run + len > left ||
        offset > at + run) {
      return false;
    }
    std::memcpy(out, literal, kChunk);
    if (run > kChunk) [[unlikely]]
      std::memcpy(out + kChunk, literal + kChunk, run - kChunk);
    literal += run;
    out += run;
    Repeat(out, offset, len);
    out += len;
    at += run + len;
    left -= run + len;
  }
  *recent = last;
  if (static_cast<size_t>(literal_end - literal) != left)
    return false;
  std::memcpy(out, literal, left);
  return extra.IsDone();
}

bool ReadBlocks(const uint8_t* in, const uint8_t* in_end, uint8_t* out,
                size_t len) {
  thread_local Streams streams;
  const simd::IsaTier tier = simd::ActiveIsaTier();
  Recent recent;
  size_t at = 0;
  while (at < len) {
    if (in == in_end)
      return false;
    const uint8_t kind = *in++;
    uint64_t size;
    if (!rans::TakeVarint(&in, in_end, &size) || size == 0 || size > kBlock ||
        size > len - at) {
      return false;
    }
    if (kind == kStored) {
      if (size > static_cast<size_t>(in_end - in))
        return false;
      std::memcpy(out + at, in, static_cast<size_t>(size));
      in += size;
    } else if (kind != kSequences ||
               !ReadSequences(&in, in_end, tier, &streams, &recent, out + at,
                              at, static_cast<size_t>(size))) {
      return false;
    }
    at += static_cast<size_t>(size);
  }
  return in == in_end;
}

}  // namespace

bool Compress(const void* src, size_t src_len, std::string* out) {
  out->clear();
  if (src_len == 0 || src_len > kMaxRawSize)
    return false;
  const auto* const data = static_cast<const uint8_t*>(src);
  const simd::IsaTier tier = simd::ActiveIsaTier();

  // Multi-block blobs (> 256 KiB): compress independent blocks in parallel via persistent pool (LZR2).
  if (src_len > kBlock) {
    const size_t num_blocks = (src_len + kBlock - 1) / kBlock;
    std::vector<std::string> blocks(num_blocks);
    ParallelFor(num_blocks, [&](size_t bi) {
      thread_local Search search;
      thread_local Sequences found;
      const size_t from = bi * kBlock;
      const size_t bsz = std::min(kBlock, src_len - from);
      std::string& dst = blocks[bi];
      dst.reserve(bsz / 2 + 64);
      dst.push_back(static_cast<char>(kSequences));
      rans::PutVarint(bsz, &dst);
      const size_t body = dst.size();
      search.Start(data + from, bsz);
      Recent recent;
      found.Clear();
      search.Run(0, bsz, &recent, &found);
      found.Write(tier, &dst);
      if (dst.size() - body >= bsz) {
        dst.resize(body);
        dst[0] = static_cast<char>(kStored);
        dst.append(reinterpret_cast<const char*>(data + from), bsz);
      }
    });
    size_t total_comp = 16 + num_blocks * 4;
    for (const auto& b : blocks) total_comp += b.size();
    if (total_comp >= src_len - src_len / 12) {
      out->clear();
      return false;
    }
    out->reserve(total_comp);
    out->append(kMagicParallel, sizeof(kMagicParallel));
    rans::PutVarint(src_len, out);
    rans::PutVarint(num_blocks, out);
    for (const auto& b : blocks) rans::PutVarint(b.size(), out);
    for (const auto& b : blocks) out->append(b);
    if (out->size() >= src_len - src_len / 12) {
      out->clear();
      return false;
    }
    return true;
  }

  // Single-block fast path (LZR1).
  thread_local Search search;
  thread_local Sequences found;
  out->reserve(src_len / 3 + 64);
  out->append(kMagic, sizeof(kMagic));
  rans::PutVarint(src_len, out);
  search.Start(data, src_len);
  Recent recent;
  const size_t start = out->size();
  out->push_back(static_cast<char>(kSequences));
  rans::PutVarint(src_len, out);
  const size_t body = out->size();
  found.Clear();
  search.Run(0, src_len, &recent, &found);
  found.Write(tier, out);
  if (out->size() - body >= src_len) {
    out->resize(body);
    (*out)[start] = static_cast<char>(kStored);
    out->append(reinterpret_cast<const char*>(data), src_len);
  }
  if (out->size() >= src_len - src_len / 12) {
    out->clear();
    return false;
  }
  return true;
}

bool IsCompressed(const void* data, size_t len) noexcept {
  return len >= sizeof(kMagic) &&
         (std::memcmp(data, kMagic, sizeof(kMagic)) == 0 ||
          std::memcmp(data, kMagicParallel, sizeof(kMagicParallel)) == 0);
}

bool Decompress(const void* data, size_t len, std::string* out) {
  out->clear();
  if (!IsCompressed(data, len))
    return false;
  const auto* in = static_cast<const uint8_t*>(data);
  const uint8_t* const in_end = in + len;
  const bool is_parallel = std::memcmp(data, kMagicParallel, sizeof(kMagicParallel)) == 0;
  in += sizeof(kMagic);
  uint64_t raw_size;
  if (!rans::TakeVarint(&in, in_end, &raw_size) || raw_size == 0 ||
      raw_size > kMaxRawSize) {
    return false;
  }
  const size_t size = static_cast<size_t>(raw_size);
  if (!is_parallel) {
    bool ok = false;
    out->resize_and_overwrite(size + rans::kSlack, [&](char* buf, size_t) {
      ok = ReadBlocks(in, in_end, reinterpret_cast<uint8_t*>(buf), size);
      return ok ? size : size_t{0};
    });
    return ok;
  }

  // Parallel independent-block decode (LZR2).
  uint64_t num_blocks_u64 = 0;
  const size_t expected_blocks = (size + kBlock - 1) / kBlock;
  if (!rans::TakeVarint(&in, in_end, &num_blocks_u64) ||
      num_blocks_u64 != expected_blocks) {
    return false;
  }
  const size_t num_blocks = static_cast<size_t>(num_blocks_u64);
  std::vector<const uint8_t*> block_ptrs(num_blocks);
  std::vector<size_t> block_lens(num_blocks);
  uint64_t sum_comp = 0;
  for (size_t i = 0; i < num_blocks; ++i) {
    uint64_t blen = 0;
    if (!rans::TakeVarint(&in, in_end, &blen) ||
        blen > static_cast<uint64_t>(in_end - in) - sum_comp) {
      return false;
    }
    block_lens[i] = static_cast<size_t>(blen);
    sum_comp += blen;
  }
  if (sum_comp != static_cast<uint64_t>(in_end - in))
    return false;
  const uint8_t* cur = in;
  for (size_t i = 0; i < num_blocks; ++i) {
    block_ptrs[i] = cur;
    cur += block_lens[i];
  }

  const simd::IsaTier tier = simd::ActiveIsaTier();
  std::atomic<bool> all_ok{true};
  out->resize_and_overwrite(size, [&](char* buf, size_t) {
    auto* dst_base = reinterpret_cast<uint8_t*>(buf);
    ParallelFor(num_blocks, [&](size_t bi) {
      if (!all_ok.load(std::memory_order_relaxed))
        return;
      thread_local Streams streams;
      thread_local std::vector<uint8_t> scratch;
      const size_t raw_off = bi * kBlock;
      const size_t raw_bsz = std::min(kBlock, size - raw_off);
      if (scratch.size() < raw_bsz + rans::kSlack)
        scratch.resize(raw_bsz + rans::kSlack);
      const uint8_t* bp = block_ptrs[bi];
      const uint8_t* bend = bp + block_lens[bi];
      if (bp == bend) {
        all_ok.store(false, std::memory_order_relaxed);
        return;
      }
      const uint8_t kind = *bp++;
      uint64_t bsize = 0;
      if (!rans::TakeVarint(&bp, bend, &bsize) || bsize != raw_bsz) {
        all_ok.store(false, std::memory_order_relaxed);
        return;
      }
      if (kind == kStored) {
        if (static_cast<size_t>(bend - bp) != raw_bsz) {
          all_ok.store(false, std::memory_order_relaxed);
          return;
        }
        std::memcpy(dst_base + raw_off, bp, raw_bsz);
      } else if (kind == kSequences) {
        Recent recent;
        if (!ReadSequences(&bp, bend, tier, &streams, &recent,
                           scratch.data(), 0, raw_bsz) || bp != bend) {
          all_ok.store(false, std::memory_order_relaxed);
          return;
        }
        std::memcpy(dst_base + raw_off, scratch.data(), raw_bsz);
      } else {
        all_ok.store(false, std::memory_order_relaxed);
      }
    });
    return all_ok.load(std::memory_order_acquire) ? size : size_t{0};
  });
  return all_ok.load(std::memory_order_acquire);
}

}  // namespace shuriken::lz
