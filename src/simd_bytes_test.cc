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

#include "simd_bytes.h"

#include <random>
#include <string>
#include <vector>

#include "test.h"
#include "util.h"

using namespace std;

namespace {

/// Random strings of all lengths around the vector widths, from few enough
/// different characters that the interesting ones meet.
struct SimdBytesTest : public testing::Test {
  SimdBytesTest() { count_ = SimdBytes::GetSupported(tiers_); }

  string RandomString(const string& alphabet, size_t max_size) {
    string result(random_() % (max_size + 1), '\0');
    for (char& c : result)
      c = alphabet[random_() % alphabet.size()];
    return result;
  }

  mt19937 random_{ 1234 };
  const SimdBytes* tiers_[4];
  int count_;
};

TEST_F(SimdBytesTest, ActiveIsWidest) {
  ASSERT_GE(count_, 1);
  EXPECT_EQ(tiers_[count_ - 1], &SimdBytes::Get());
}

TEST_F(SimdBytesTest, FindNewline) {
  const string alphabet = string("abcdefghijklmnopqrstuvwxyz/. $\r\n") + '\0';
  for (int round = 0; round < 20000; ++round) {
    // Most rounds have few special characters, to get past the first vector.
    string s = RandomString(round % 4 ? "abc" : alphabet, 200);
    if (!s.empty() && round % 4 > 1)
      s[random_() % s.size()] = alphabet[random_() % alphabet.size()];
    if (!s.empty() && round % 4 > 2)
      s[random_() % s.size()] = '\n';

    const size_t expected = min(s.find('\n'), s.size());
    const bool expected_special =
        s.substr(0, expected).find_first_of(string("$\r\0", 3)) != string::npos;
    for (int i = 0; i < count_; ++i) {
      bool special = false;
      EXPECT_EQ(expected,
                tiers_[i]->find_newline(s.data(), s.size(), &special));
      EXPECT_EQ(expected_special, special) << tiers_[i]->name;
    }
  }
}

TEST_F(SimdBytesTest, Equal) {
  for (size_t size = 0; size < 200; ++size) {
    const string a(size, 'x');
    for (int i = 0; i < count_; ++i) {
      string b = a;
      EXPECT_TRUE(tiers_[i]->equal(a.data(), b.data(), size));
      for (size_t pos = 0; pos < size; ++pos) {
        b[pos] = 'y';
        EXPECT_FALSE(tiers_[i]->equal(a.data(), b.data(), size));
        b[pos] = 'x';
      }
    }
  }
}

TEST_F(SimdBytesTest, IsPlainPath) {
  int plain_count = 0;
  for (int round = 0; round < 50000; ++round) {
    string s = RandomString(round % 2 ? "abcdefghijklmnop/" : "abcdefgh./\\",
                            round % 3 ? 20 : 150);
    bool plain = s.find('\\') == string::npos &&
                 s.find("//") == string::npos && s.find("/.") == string::npos &&
                 (s.empty() || (s[0] != '/' && s[0] != '.'));
    plain_count += plain;
    for (int i = 0; i < count_; ++i) {
      EXPECT_EQ(plain, tiers_[i]->is_plain_path(s.data(), s.size()))
          << tiers_[i]->name << " " << s;
    }
  }
  EXPECT_GT(plain_count, 1000);
}

TEST_F(SimdBytesTest, ToLowerAscii) {
  string all;
  for (int c = 0; c < 256; ++c)
    all += static_cast<char>(c);
  for (int round = 0; round < 2000; ++round) {
    const string s = RandomString(all, 200);
    string expected = s;
    for (char& c : expected) {
      if (c >= 'A' && c <= 'Z')
        c = static_cast<char>(c - 'A' + 'a');
    }
    for (int i = 0; i < count_; ++i) {
      string actual = s;
      tiers_[i]->to_lower_ascii(&actual[0], actual.size());
      EXPECT_EQ(expected, actual) << tiers_[i]->name;
    }
  }
}

TEST_F(SimdBytesTest, MaxU32) {
  for (size_t size = 0; size < 70; ++size) {
    vector<uint32_t> values(size);
    for (uint32_t& value : values)
      value = random_() % 1000;
    for (size_t pos = 0; pos <= size; ++pos) {
      vector<uint32_t> v = values;
      if (pos < size)
        v[pos] = 0xfffffff0;  // Would be negative if compared as signed.
      uint32_t expected = 0;
      for (uint32_t value : v)
        expected = max(expected, value);
      for (int i = 0; i < count_; ++i)
        EXPECT_EQ(expected, tiers_[i]->max_u32(v.data(), v.size()));
    }
  }
}

/// CanonicalizePath() returns early for plain paths. A leading "./" goes away,
/// but makes it take the long way.
TEST_F(SimdBytesTest, CanonicalizePathShortcut) {
  for (int round = 0; round < 50000; ++round) {
    string path = RandomString(round % 2 ? "abcdefghijklmnop/" : "abcd./\\", 90);
    if (round % 3 == 0)
      path = "../../" + path;
    if (path.empty() || path[0] == '/' || path[0] == '\\')
      continue;
    string long_way = "./" + path;
    uint64_t bits = 0, long_way_bits = 0;
    const string original = path;
    CanonicalizePath(&path, &bits);
    CanonicalizePath(&long_way, &long_way_bits);
    EXPECT_EQ(long_way, path) << original;
    EXPECT_EQ(long_way_bits, bits) << original;
  }
}

}  // anonymous namespace
