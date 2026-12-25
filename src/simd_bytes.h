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

#ifndef SHURIKEN_SIMD_BYTES_H_
#define SHURIKEN_SIMD_BYTES_H_

#include <stddef.h>
#include <stdint.h>

/// Byte scanning kernels, in the widest version that the CPU supports. That is
/// looked up at runtime, so that one binary works everywhere.
///
/// Every kernel cascades: it handles what it can in full vectors, and leaves
/// the rest to the next narrower one.
///   x86-64: AVX-512BW (64 bytes) -> AVX2 (32) -> SSE4.2 (16) -> scalar
///   ARM64:  NEON (16) -> scalar
///   Others: scalar
struct SimdBytes {
  const char* name;

  /// Return the index of the first '\n', or \a n if there is none. Set
  /// \a special to whether there is any of '$', '\r' or '\0' before it.
  size_t (*find_newline)(const char* p, size_t n, bool* special);

  /// Whether all \a n bytes are the same.
  bool (*equal)(const char* a, const char* b, size_t n);

  /// Whether a path has no backslashes, no empty components, and none that
  /// start with a dot. CanonicalizePath() has nothing to do for such a path.
  /// This says no to some canonical paths as well, like "/a" or "a/.b".
  bool (*is_plain_path)(const char* p, size_t n);

  /// Convert ASCII letters to lower case, in place.
  void (*to_lower_ascii)(char* p, size_t n);

  /// Return the largest value, or 0 if \a n is 0.
  uint32_t (*max_u32)(const uint32_t* p, size_t n);

  /// The kernels for this CPU.
  static const SimdBytes& Get() { return *active_; }

  /// All kernels that this CPU supports, from scalar to the widest. For tests.
  /// @return how many there are in \a tiers.
  static int GetSupported(const SimdBytes* tiers[4]);

 private:
  static const SimdBytes* const active_;
};

#endif  // SHURIKEN_SIMD_BYTES_H_
