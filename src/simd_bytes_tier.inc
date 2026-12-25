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

// The kernels of one tier. simd_bytes.cc includes this once per tier, inside
// of a namespace for the tier, with these defined:
//   TIER_TARGET  function attribute that enables the instruction set
//   TIER_WIDTH   bytes in a vector
//   Vec, Mask    types of a vector, and of the result of a comparison
//   Load, Store, Splat, Eq, Or, Bits, LowerCase, LoadU32, MaxU32, HorizontalMax
//                operations; Bits() has bit i set if byte i compared equal
//   Next         namespace of the next narrower tier

TIER_TARGET size_t FindNewline(const char* p, size_t n, bool* special) {
  const Vec newline = Splat('\n'), dollar = Splat('$'), cr = Splat('\r'),
            nul = Splat('\0');
  size_t i = 0;
  for (; i + TIER_WIDTH <= n; i += TIER_WIDTH) {
    const Vec v = Load(p + i);
    const Mask end = Eq(v, newline);
    const Mask other = Or(Eq(v, dollar), Or(Eq(v, cr), Eq(v, nul)));
    if (Bits(Or(end, other)) == 0)
      continue;
    const uint64_t end_bits = Bits(end), other_bits = Bits(other);
    // All bits below the first newline, or all of them if there is none.
    const uint64_t before = end_bits ? (end_bits & (0 - end_bits)) - 1 : ~0ull;
    if (other_bits & before)
      *special = true;
    if (end_bits)
      return i + std::countr_zero(end_bits);
  }
  return i + Next::FindNewline(p + i, n - i, special);
}

TIER_TARGET bool Equal(const char* a, const char* b, size_t n) {
  size_t i = 0;
  for (; i + TIER_WIDTH <= n; i += TIER_WIDTH) {
    if (Bits(Eq(Load(a + i), Load(b + i))) != kAllBits)
      return false;
  }
  return Next::Equal(a + i, b + i, n - i);
}

TIER_TARGET bool IsPlainPath(const char* p, size_t n, bool after_slash) {
  const Vec slash = Splat('/'), backslash = Splat('\\'), dot = Splat('.');
  size_t i = 0;
  uint64_t carry = after_slash;
  for (; i + TIER_WIDTH <= n; i += TIER_WIDTH) {
    const Vec v = Load(p + i);
    const Mask slashes = Eq(v, slash);
    const uint64_t slash_bits = Bits(slashes);
    const uint64_t starts = (slash_bits << 1) | carry;
    if ((starts & Bits(Or(slashes, Eq(v, dot)))) | Bits(Eq(v, backslash)))
      return false;
    carry = slash_bits >> (TIER_WIDTH - 1);
  }
  return Next::IsPlainPath(p + i, n - i, carry != 0);
}

TIER_TARGET void ToLowerAscii(char* p, size_t n) {
  size_t i = 0;
  for (; i + TIER_WIDTH <= n; i += TIER_WIDTH)
    Store(p + i, LowerCase(Load(p + i)));
  Next::ToLowerAscii(p + i, n - i);
}

TIER_TARGET uint32_t Max(const uint32_t* p, size_t n, uint32_t so_far) {
  const size_t kLanes = TIER_WIDTH / 4;
  size_t i = 0;
  if (n >= kLanes) {
    Vec max = LoadU32(p);
    for (i = kLanes; i + kLanes <= n; i += kLanes)
      max = MaxU32(max, LoadU32(p + i));
    const uint32_t result = HorizontalMax(max);
    if (result > so_far)
      so_far = result;
  }
  return Next::Max(p + i, n - i, so_far);
}

TIER_TARGET bool IsPlainPathStart(const char* p, size_t n) {
  return IsPlainPath(p, n, true);
}

TIER_TARGET uint32_t MaxStart(const uint32_t* p, size_t n) {
  return Max(p, n, 0);
}
