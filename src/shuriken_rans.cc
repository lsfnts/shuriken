// Shuriken: order-0 rANS coder for bytes with interleaved lanes, based on
// lithify's rans.rs, but with smaller tables for short streams. Every tier
// (AVX2 -> SSE4.2 -> scalar) writes and reads the same bytes.
//
// Stream: varint length, then unless that is 0: u8 mode, payload
// Payload of rANS: frequencies, u32 state of each lane, the bytes that do not
//                  fill a row of lanes, varint word count, u16 words
//
// Long streams have 32 lanes. Short ones have 4, whose states take less room.

#include "shuriken_rans.h"

#include <algorithm>
#include <bit>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#define SHURIKEN_RANS_X86 1
#include <immintrin.h>
#else
#define SHURIKEN_RANS_X86 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SHURIKEN_RANS_AVX2 __attribute__((target("avx2,popcnt")))
#define SHURIKEN_RANS_SSE42 __attribute__((target("sse4.2,popcnt")))
#else
#define SHURIKEN_RANS_AVX2
#define SHURIKEN_RANS_SSE42
#endif

namespace shuriken::rans {

namespace {

constexpr int kMaxBits = 12;
constexpr uint32_t kMaxScale = 1u << kMaxBits;
// Of a frequency or the start of a symbol in the tables, whatever the scale.
constexpr uint32_t kMask = kMaxScale - 1;

/// The frequencies of a stream add up to 1 << this. A short one does not make
/// up for the time to build a large table, nor for the room of exact ones.
constexpr int ScaleBits(size_t len) {
  return len >= 4096 ? kMaxBits : len >= 1024 ? 11 : 10;
}
// States are in [kLow, 2^32) between symbols, and 16 bits move at a time.
constexpr uint32_t kLow = 1u << 16;
// Enough for the vectors not to wait for their last results.
constexpr size_t kWide = 32;
constexpr size_t kNarrow = 4;
constexpr size_t kWideFrom = 512;
// Words that a kernel may touch beyond those it uses.
constexpr size_t kPad = kWide;
// Streams this short have more table and states than they save.
constexpr size_t kNeverSmaller = 24;

constexpr uint8_t kModeRaw = 0;
constexpr uint8_t kModeConst = 1;
constexpr uint8_t kModeNarrow = 2;
constexpr uint8_t kModeWide = 3;

/// How often each byte occurs out of `scale`, at least once if it does. Returns
/// false when there are fewer than two different ones.
bool CountFrequencies(const uint8_t* data, size_t len, uint32_t scale,
                      uint32_t freqs[256]) {
  // Four tables, since repeated bytes would wait for one counter.
  uint32_t tables[4][256] = {};
  size_t i = 0;
  for (; i + 4 <= len; i += 4) {
    ++tables[0][data[i]];
    ++tables[1][data[i + 1]];
    ++tables[2][data[i + 2]];
    ++tables[3][data[i + 3]];
  }
  for (; i < len; ++i)
    ++tables[0][data[i]];

  uint32_t counts[256];
  int unique = 0;
  for (int s = 0; s < 256; ++s) {
    counts[s] = tables[0][s] + tables[1][s] + tables[2][s] + tables[3][s];
    unique += counts[s] > 0;
  }
  if (unique < 2)
    return false;

  uint32_t sum = 0;
  for (int s = 0; s < 256; ++s) {
    freqs[s] = 0;
    if (counts[s] > 0) {
      const uint64_t scaled = (uint64_t{counts[s]} * scale + len / 2) / len;
      freqs[s] =
          static_cast<uint32_t>(std::clamp<uint64_t>(scaled, 1, scale - 1));
    }
    sum += freqs[s];
  }
  // Of equal symbols, the last one is changed.
  while (sum > scale) {
    int most = 0;
    for (int s = 1; s < 256; ++s) {
      if (freqs[s] >= freqs[most])
        most = s;
    }
    // Small steps, so that not a single symbol pays for all the rare ones.
    const uint32_t step =
        std::min(sum - scale, std::max(freqs[most] / 8, 1u));
    freqs[most] -= step;
    sum -= step;
  }
  while (sum < scale) {
    int best = -1;
    for (int s = 0; s < 256; ++s) {
      if (freqs[s] > 0 && freqs[s] < scale - 1 &&
          (best < 0 || counts[s] >= counts[best])) {
        best = s;
      }
    }
    const uint32_t step = std::min(scale - sum, scale - 1 - freqs[best]);
    freqs[best] += step;
    sum += step;
  }
  return true;
}

/// One byte for a frequency below 128, two for others and for runs of zeros.
void PutFrequencies(const uint32_t freqs[256], std::string* out) {
  int last = 255;
  while (freqs[last] == 0)
    --last;
  out->push_back(static_cast<char>(last));
  for (int s = 0; s <= last; ++s) {
    if (freqs[s] == 0) {
      const int first = s;
      while (freqs[s + 1] == 0)
        ++s;
      out->push_back(0);
      out->push_back(static_cast<char>(s - first));
    } else if (freqs[s] < 128) {
      out->push_back(static_cast<char>(freqs[s]));
    } else {
      out->push_back(static_cast<char>(0x80 | (freqs[s] >> 8)));
      out->push_back(static_cast<char>(freqs[s]));
    }
  }
}

bool TakeFrequencies(const uint8_t** in, const uint8_t* end, uint32_t scale,
                     uint32_t freqs[256]) {
  const uint8_t* p = *in;
  if (p == end)
    return false;
  const uint32_t last = *p++;
  std::memset(freqs, 0, 256 * sizeof(freqs[0]));
  uint32_t sum = 0;
  for (uint32_t s = 0; s <= last; ++s) {
    if (p == end)
      return false;
    uint32_t freq = *p++;
    if (freq == 0 || freq >= 128) {
      if (p == end)
        return false;
      const uint32_t second = *p++;
      if (freq == 0) {
        s += second;
        continue;
      }
      freq = (freq & 0x7f) << 8 | second;
    }
    // A single symbol with all of the scale has no room in the tables.
    if (freq >= scale)
      return false;
    freqs[s] = freq;
    sum += freq;
  }
  *in = p;
  return sum == scale;
}

/// For each symbol: reciprocal << 32 | shift << 24 | start << 12 | freq, where
/// the reciprocal is 2^(32 + shift) / freq, rounded up.
void BuildEncoder(const uint32_t freqs[256], uint64_t table[256]) {
  uint32_t start = 0;
  for (int s = 0; s < 256; ++s) {
    const uint32_t freq = freqs[s];
    table[s] = 0;
    if (freq == 0)
      continue;
    uint32_t shift = 0;
    uint64_t reciprocal = 0;
    if (freq > 1) {
      shift = static_cast<uint32_t>(std::bit_width(freq - 1)) - 1;
      reciprocal = ((uint64_t{1} << (32 + shift)) + freq - 1) / freq;
    }
    table[s] = reciprocal << 32 | (shift << 24 | start << 12 | freq);
    start += freq;
  }
}

/// The state after a symbol, from one below freq << (32 - bits).
inline uint32_t PushSymbol(uint32_t state, uint64_t entry, int bits) {
  const uint32_t meta = static_cast<uint32_t>(entry);
  const uint32_t reciprocal = static_cast<uint32_t>(entry >> 32);
  const uint32_t freq = meta & kMask;
  const uint32_t start = (meta >> 12) & kMask;
  const uint32_t high =
      static_cast<uint32_t>((uint64_t{state} * reciprocal) >> 32);
  // Only a frequency of 1 has no reciprocal.
  const uint32_t quotient =
      (high >> (meta >> 24)) | (reciprocal == 0 ? state : 0);
  const uint32_t rest = state - quotient * freq;
  // The reciprocal is one too high for some states. All ones if this is one.
  const uint32_t fix = static_cast<uint32_t>(static_cast<int32_t>(rest) >> 31);
  return ((quotient + fix) << bits) + rest + (fix & freq) + start;
}

/// For each slot: symbol << 24 | (slot - start) << 12 | freq. The frequencies
/// must add up to the scale. Writes up to kTableSlack slots more.
constexpr size_t kTableSlack = 8;
void BuildDecoder(const uint32_t freqs[256], uint32_t* table) {
  uint32_t* slot = table;
  for (uint32_t s = 0; s < 256; ++s) {
    const uint32_t freq = freqs[s];
    // Always 8 at once, which compilers turn into vectors. The next symbol
    // overwrites those that are too many.
    uint32_t entry = s << 24 | freq;
    for (uint32_t done = 0; done < freq; done += 8) {
      for (uint32_t i = 0; i < 8; ++i)
        slot[done + i] = entry + (i << 12);
      entry += 8u << 12;
    }
    slot += freq;
  }
}

/// Codes the rows of `src` from the last to the first. The words go in front of
/// `end`, and where they start is returned.
template <size_t N>
uint16_t* EncodeScalar(const uint8_t* src, size_t rows,
                       const uint64_t table[256], int bits, uint32_t states[N],
                       uint16_t* end) {
  while (rows-- > 0) {
    const uint8_t* const row = src + rows * N;
    for (size_t lane = N; lane-- > 0;) {
      const uint64_t entry = table[row[lane]];
      const uint32_t state = states[lane];
      // A branch here would be wrong every third time.
      const uint32_t full =
          state >= (static_cast<uint32_t>(entry) & kMask) << (32 - bits);
      end[-1] = static_cast<uint16_t>(state);
      end -= full;
      states[lane] = PushSymbol(state >> (full * 16), entry, bits);
    }
  }
  return end;
}

/// `words` has kPad more than `count`. Returns whether all were used exactly.
template <size_t N>
bool DecodeScalar(const uint16_t* words, size_t count, const uint32_t* table,
                  int bits, uint32_t states[N], uint8_t* dst, size_t rows) {
  const uint32_t slots = (1u << bits) - 1;
  size_t at = 0;
  for (; rows > 0; --rows, dst += N) {
    for (size_t lane = 0; lane < N; ++lane) {
      const uint32_t state = states[lane];
      const uint32_t entry = table[state & slots];
      dst[lane] = static_cast<uint8_t>(entry >> 24);
      const uint32_t next =
          (entry & kMask) * (state >> bits) + ((entry >> 12) & kMask);
      const uint32_t low = next < kLow;
      // Again without a branch.
      states[lane] = next << (low * 16) | (words[at] & (0u - low));
      at += low;
    }
    if (at > count)
      return false;
  }
  return at == count;
}

#if SHURIKEN_RANS_X86

struct Shuffles {
  // For each mask of lanes, moves the next words to those lanes.
  alignas(16) uint8_t expand8[256][16];
  alignas(16) uint8_t expand4[16][16];
  // For each mask of 8 words, moves those to the end.
  alignas(16) uint8_t gather8[256][16];
};

constexpr Shuffles BuildShuffles() {
  Shuffles t{};
  for (int mask = 0; mask < 256; ++mask) {
    int word = 0;
    int slot = 8 - std::popcount(static_cast<unsigned>(mask));
    for (int i = 0; i < 16; ++i)
      t.expand8[mask][i] = t.gather8[mask][i] = 0x80;
    for (int lane = 0; lane < 8; ++lane) {
      if (((mask >> lane) & 1) == 0)
        continue;
      for (int byte = 0; byte < 2; ++byte) {
        t.expand8[mask][lane * 2 + byte] = static_cast<uint8_t>(word * 2 + byte);
        t.gather8[mask][slot * 2 + byte] = static_cast<uint8_t>(lane * 2 + byte);
      }
      ++word;
      ++slot;
    }
  }
  for (int mask = 0; mask < 16; ++mask) {
    int word = 0;
    for (int i = 0; i < 16; ++i)
      t.expand4[mask][i] = 0x80;
    for (int lane = 0; lane < 4; ++lane) {
      if (((mask >> lane) & 1) == 0)
        continue;
      for (int byte = 0; byte < 2; ++byte)
        t.expand4[mask][lane * 4 + byte] = static_cast<uint8_t>(word * 2 + byte);
      ++word;
    }
  }
  return t;
}

constexpr Shuffles kShuffles = BuildShuffles();

SHURIKEN_RANS_SSE42
bool DecodeSse42(const uint16_t* words, size_t count, const uint32_t* table,
                 int bits, uint32_t states[kWide], uint8_t* dst, size_t rows) {
  const __m128i shift = _mm_cvtsi32_si128(bits);
  const __m128i slot_mask = _mm_set1_epi32((1 << bits) - 1);
  const __m128i low12 = _mm_set1_epi32(static_cast<int>(kMask));
  const __m128i pick = _mm_setr_epi8(3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1,
                                     -1, -1, -1, -1, -1);
  __m128i vectors[kWide / 4];
  for (size_t part = 0; part < kWide / 4; ++part)
    vectors[part] = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(states + part * 4));

  size_t at = 0;
  for (; rows > 0; --rows, dst += kWide) {
    for (size_t part = 0; part < kWide / 4; ++part) {
      const __m128i state = vectors[part];
      const __m128i slots = _mm_and_si128(state, slot_mask);
      const __m128i entry = _mm_setr_epi32(
          static_cast<int>(table[_mm_cvtsi128_si32(slots)]),
          static_cast<int>(table[_mm_extract_epi32(slots, 1)]),
          static_cast<int>(table[_mm_extract_epi32(slots, 2)]),
          static_cast<int>(table[_mm_extract_epi32(slots, 3)]));
      const int symbols = _mm_cvtsi128_si32(_mm_shuffle_epi8(entry, pick));
      std::memcpy(dst + part * 4, &symbols, 4);

      const __m128i bias = _mm_and_si128(_mm_srli_epi32(entry, 12), low12);
      const __m128i next = _mm_add_epi32(
          _mm_mullo_epi32(_mm_and_si128(entry, low12),
                          _mm_srl_epi32(state, shift)),
          bias);
      // Those below kLow have nothing in the high half.
      const __m128i low =
          _mm_cmpeq_epi32(_mm_srli_epi32(next, 16), _mm_setzero_si128());
      const unsigned mask =
          static_cast<unsigned>(_mm_movemask_ps(_mm_castsi128_ps(low)));
      // `at` was at most `count` before this row, so this stays in the padding.
      const __m128i more = _mm_shuffle_epi8(
          _mm_loadl_epi64(reinterpret_cast<const __m128i*>(words + at)),
          _mm_load_si128(
              reinterpret_cast<const __m128i*>(kShuffles.expand4[mask])));
      vectors[part] = _mm_blendv_epi8(
          next, _mm_or_si128(_mm_slli_epi32(next, 16), more), low);
      at += static_cast<size_t>(std::popcount(mask));
    }
    if (at > count)
      return false;
  }
  for (size_t part = 0; part < kWide / 4; ++part)
    _mm_storeu_si128(reinterpret_cast<__m128i*>(states + part * 4),
                     vectors[part]);
  return at == count;
}

/// Two entries of the encoder's table.
SHURIKEN_RANS_AVX2
inline __m128i EntryPair(const uint64_t table[256], const uint8_t* symbols) {
  return _mm_set_epi64x(static_cast<long long>(table[symbols[1]]),
                        static_cast<long long>(table[symbols[0]]));
}

/// See EncodeScalar(). `end` needs a word in front of it for each symbol, and 8
/// more.
SHURIKEN_RANS_AVX2
uint16_t* EncodeAvx2(const uint8_t* src, size_t rows, const uint64_t table[256],
                     int bits, uint32_t states[kWide], uint16_t* end) {
  const __m128i shift = _mm_cvtsi32_si128(bits);
  const __m128i rest_shift = _mm_cvtsi32_si128(32 - bits);
  const __m256i low12 = _mm256_set1_epi32(static_cast<int>(kMask));
  const __m256i one = _mm256_set1_epi32(1);
  const __m256i sign = _mm256_set1_epi32(INT32_MIN);
  const __m256i halves_of = _mm256_broadcastsi128_si256(_mm_setr_epi8(
      0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1));
  __m256i vectors[kWide / 8];
  for (size_t part = 0; part < kWide / 8; ++part)
    vectors[part] = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(states + part * 8));

  while (rows-- > 0) {
    for (size_t part = kWide / 8; part-- > 0;) {
      // Gathers are slower than this on many processors.
      const uint8_t* const symbols = src + rows * kWide + part * 8;
      const __m256 a = _mm256_castsi256_ps(_mm256_set_m128i(
          EntryPair(table, symbols + 4), EntryPair(table, symbols)));
      const __m256 b = _mm256_castsi256_ps(_mm256_set_m128i(
          EntryPair(table, symbols + 6), EntryPair(table, symbols + 2)));
      const __m256i meta = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88));
      const __m256i reciprocal =
          _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD));

      __m256i state = vectors[part];
      const __m256i freq = _mm256_and_si256(meta, low12);
      const __m256i start =
          _mm256_and_si256(_mm256_srli_epi32(meta, 12), low12);

      // Unsigned state >= freq << (32 - bits).
      const __m256i most =
          _mm256_sub_epi32(_mm256_sll_epi32(freq, rest_shift), one);
      const __m256i full = _mm256_cmpgt_epi32(_mm256_xor_si256(state, sign),
                                              _mm256_xor_si256(most, sign));
      const unsigned mask =
          static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(full)));
      const __m256i halves = _mm256_shuffle_epi8(state, halves_of);
      const __m128i words =
          _mm_unpacklo_epi64(_mm256_castsi256_si128(halves),
                             _mm256_extracti128_si256(halves, 1));
      _mm_storeu_si128(
          reinterpret_cast<__m128i*>(end - 8),
          _mm_shuffle_epi8(words, _mm_load_si128(reinterpret_cast<const __m128i*>(
                                      kShuffles.gather8[mask]))));
      end -= std::popcount(mask);
      state = _mm256_blendv_epi8(state, _mm256_srli_epi32(state, 16), full);

      // The same as PushSymbol().
      const __m256i even = _mm256_mul_epu32(state, reciprocal);
      const __m256i odd = _mm256_mul_epu32(_mm256_srli_epi64(state, 32),
                                           _mm256_srli_epi64(reciprocal, 32));
      const __m256i high =
          _mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xAA);
      __m256i quotient = _mm256_srlv_epi32(high, _mm256_srli_epi32(meta, 24));
      quotient =
          _mm256_blendv_epi8(quotient, state, _mm256_cmpeq_epi32(freq, one));
      __m256i rest =
          _mm256_sub_epi32(state, _mm256_mullo_epi32(quotient, freq));
      const __m256i fix = _mm256_srai_epi32(rest, 31);
      quotient = _mm256_add_epi32(quotient, fix);
      rest = _mm256_add_epi32(rest, _mm256_and_si256(fix, freq));
      vectors[part] = _mm256_add_epi32(_mm256_sll_epi32(quotient, shift),
                                       _mm256_add_epi32(rest, start));
    }
  }
  for (size_t part = 0; part < kWide / 8; ++part)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(states + part * 8),
                        vectors[part]);
  return end;
}

SHURIKEN_RANS_AVX2
bool DecodeAvx2(const uint16_t* words, size_t count, const uint32_t* table,
                int bits, uint32_t states[kWide], uint8_t* dst, size_t rows) {
  const uint64_t slots = (1u << bits) - 1;
  const __m128i shift = _mm_cvtsi32_si128(bits);
  const __m256i low12 = _mm256_set1_epi32(static_cast<int>(kMask));
  const __m256i pick = _mm256_broadcastsi128_si256(_mm_setr_epi8(
      3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
  __m256i vectors[kWide / 8];
  for (size_t part = 0; part < kWide / 8; ++part)
    vectors[part] = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(states + part * 8));

  size_t at = 0;
  for (; rows > 0; --rows, dst += kWide) {
    for (size_t part = 0; part < kWide / 8; ++part) {
      const __m256i state = vectors[part];
      const __m128i low_half = _mm256_castsi256_si128(state);
      const __m128i high_half = _mm256_extracti128_si256(state, 1);
      const uint64_t a = static_cast<uint64_t>(_mm_cvtsi128_si64(low_half));
      const uint64_t b = static_cast<uint64_t>(_mm_extract_epi64(low_half, 1));
      const uint64_t c = static_cast<uint64_t>(_mm_cvtsi128_si64(high_half));
      const uint64_t d = static_cast<uint64_t>(_mm_extract_epi64(high_half, 1));
      const __m256i entry =
          _mm256_setr_epi32(static_cast<int>(table[a & slots]),
                            static_cast<int>(table[(a >> 32) & slots]),
                            static_cast<int>(table[b & slots]),
                            static_cast<int>(table[(b >> 32) & slots]),
                            static_cast<int>(table[c & slots]),
                            static_cast<int>(table[(c >> 32) & slots]),
                            static_cast<int>(table[d & slots]),
                            static_cast<int>(table[(d >> 32) & slots]));
      const __m256i bytes = _mm256_shuffle_epi8(entry, pick);
      _mm_storel_epi64(
          reinterpret_cast<__m128i*>(dst + part * 8),
          _mm_unpacklo_epi32(_mm256_castsi256_si128(bytes),
                             _mm256_extracti128_si256(bytes, 1)));

      const __m256i bias =
          _mm256_and_si256(_mm256_srli_epi32(entry, 12), low12);
      const __m256i next = _mm256_add_epi32(
          _mm256_mullo_epi32(_mm256_and_si256(entry, low12),
                             _mm256_srl_epi32(state, shift)),
          bias);
      // Those below kLow have nothing in the high half.
      const __m256i low =
          _mm256_cmpeq_epi32(_mm256_srli_epi32(next, 16), _mm256_setzero_si256());
      const unsigned mask =
          static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(low)));
      // `at` was at most `count` before this row, so this stays in the padding.
      const __m256i more = _mm256_cvtepu16_epi32(_mm_shuffle_epi8(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(words + at)),
          _mm_load_si128(
              reinterpret_cast<const __m128i*>(kShuffles.expand8[mask]))));
      at += static_cast<size_t>(std::popcount(mask));
      vectors[part] = _mm256_blendv_epi8(
          next, _mm256_or_si256(_mm256_slli_epi32(next, 16), more), low);
    }
    if (at > count)
      return false;
  }
  for (size_t part = 0; part < kWide / 8; ++part)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(states + part * 8),
                        vectors[part]);
  return at == count;
}

bool HasAvx2(simd::IsaTier tier) {
  return tier == simd::IsaTier::AVX2 || tier == simd::IsaTier::AVX512;
}

#endif  // SHURIKEN_RANS_X86

uint16_t* EncodeWide(const uint8_t* src, size_t rows, const uint64_t table[256],
                     int bits, uint32_t states[kWide], uint16_t* end,
                     simd::IsaTier tier) {
#if SHURIKEN_RANS_X86
  if (HasAvx2(tier))
    return EncodeAvx2(src, rows, table, bits, states, end);
#endif
  // Without shifts by lane, SSE4.2 is slower than this.
  (void)tier;
  return EncodeScalar<kWide>(src, rows, table, bits, states, end);
}

bool DecodeWide(const uint16_t* words, size_t count, const uint32_t* table,
                int bits, uint32_t states[kWide], uint8_t* dst, size_t rows,
                simd::IsaTier tier) {
#if SHURIKEN_RANS_X86
  if (HasAvx2(tier))
    return DecodeAvx2(words, count, table, bits, states, dst, rows);
  if (tier == simd::IsaTier::SSE42)
    return DecodeSse42(words, count, table, bits, states, dst, rows);
#endif
  (void)tier;
  return DecodeScalar<kWide>(words, count, table, bits, states, dst, rows);
}

/// Room for the words of a stream. New memory costs more than coding them.
uint16_t* WordBuffer(size_t size) {
  thread_local std::vector<uint16_t> words;
  if (words.size() < size)
    words.resize(size);
  return words.data();
}

void Append(const void* data, size_t len, std::string* out) {
  out->append(static_cast<const char*>(data), len);
}

}  // namespace

void PutVarint(uint64_t value, std::string* out) {
  for (; value >= 0x80; value >>= 7)
    out->push_back(static_cast<char>(value | 0x80));
  out->push_back(static_cast<char>(value));
}

bool TakeVarint(const uint8_t** in, const uint8_t* end, uint64_t* value) {
  *value = 0;
  for (int shift = 0; shift < 63 && *in != end; shift += 7) {
    const uint8_t byte = *(*in)++;
    *value |= uint64_t{byte & 0x7fu} << shift;
    if (byte < 0x80)
      return true;
  }
  return false;
}

void PutStream(const uint8_t* data, size_t len, simd::IsaTier tier,
               std::string* out) {
  PutVarint(len, out);
  if (len == 0)
    return;
  const size_t mode_at = out->size();
  const auto put_raw = [&] {
    out->push_back(static_cast<char>(kModeRaw));
    Append(data, len, out);
  };
  if (len <= kNeverSmaller &&
      std::any_of(data, data + len, [&](uint8_t b) { return b != data[0]; })) {
    put_raw();
    return;
  }
  const int bits = ScaleBits(len);
  uint32_t freqs[256];
  if (!CountFrequencies(data, len, 1u << bits, freqs)) {
    out->push_back(static_cast<char>(kModeConst));
    out->push_back(static_cast<char>(data[0]));
    return;
  }

  const bool wide = len >= kWideFrom;
  const size_t lanes = wide ? kWide : kNarrow;
  out->push_back(static_cast<char>(wide ? kModeWide : kModeNarrow));
  PutFrequencies(freqs, out);
  uint64_t table[256];
  BuildEncoder(freqs, table);
  uint32_t states[kWide];
  std::fill_n(states, kWide, kLow);
  uint16_t* const end = WordBuffer(len + 2 * kPad) + len + kPad;
  const size_t rows = len / lanes;
  const uint16_t* const start =
      wide ? EncodeWide(data, rows, table, bits, states, end, tier)
           : EncodeScalar<kNarrow>(data, rows, table, bits, states, end);
  Append(states, lanes * sizeof(states[0]), out);
  Append(data + rows * lanes, len % lanes, out);
  const size_t count = static_cast<size_t>(end - start);
  PutVarint(count, out);
  if (out->size() - mode_at + 2 * count > len) {
    out->resize(mode_at);
    put_raw();
    return;
  }
  Append(start, 2 * count, out);
}

bool TakeStream(const uint8_t** in, const uint8_t* end, size_t most,
                simd::IsaTier tier, std::vector<uint8_t>* out, size_t* len) {
  uint64_t size;
  if (!TakeVarint(in, end, &size) || size > most)
    return false;
  *len = static_cast<size_t>(size);
  if (out->size() < *len + kSlack)
    out->resize(*len + kSlack);
  if (*len == 0)
    return true;
  const auto left = [&] { return static_cast<size_t>(end - *in); };
  if (left() == 0)
    return false;
  const uint8_t mode = *(*in)++;
  if (mode == kModeRaw) {
    if (left() < *len)
      return false;
    std::memcpy(out->data(), *in, *len);
    *in += *len;
    return true;
  }
  if (mode == kModeConst) {
    if (left() == 0)
      return false;
    std::memset(out->data(), *(*in)++, *len);
    return true;
  }
  if (mode != kModeNarrow && mode != kModeWide)
    return false;

  const int bits = ScaleBits(*len);
  uint32_t freqs[256];
  if (!TakeFrequencies(in, end, 1u << bits, freqs))
    return false;
  const size_t lanes = mode == kModeWide ? kWide : kNarrow;
  const size_t rows = *len / lanes;
  const size_t tail = *len % lanes;
  uint32_t states[kWide];
  if (left() < lanes * sizeof(states[0]) + tail)
    return false;
  std::memcpy(states, *in, lanes * sizeof(states[0]));
  *in += lanes * sizeof(states[0]);
  std::memcpy(out->data() + rows * lanes, *in, tail);
  *in += tail;
  // A lower state is damage.
  if (std::any_of(states, states + lanes, [](uint32_t s) { return s < kLow; }))
    return false;
  uint64_t count;
  if (!TakeVarint(in, end, &count) || count > *len || left() < 2 * count)
    return false;
  uint16_t* const words = WordBuffer(static_cast<size_t>(count) + kPad);
  std::memcpy(words, *in, 2 * static_cast<size_t>(count));
  *in += 2 * count;

  alignas(64) uint32_t table[kMaxScale + kTableSlack];
  BuildDecoder(freqs, table);
  const bool ok =
      mode == kModeWide
          ? DecodeWide(words, static_cast<size_t>(count), table, bits, states,
                       out->data(), rows, tier)
          : DecodeScalar<kNarrow>(words, static_cast<size_t>(count), table,
                                  bits, states, out->data(), rows);
  // The encoder started with these.
  return ok && std::all_of(states, states + lanes,
                           [](uint32_t s) { return s == kLow; });
}

}  // namespace shuriken::rans
