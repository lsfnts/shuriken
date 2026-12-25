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

#include "env_dep.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "build_log.h"

namespace {

const char kPrefix[] = "env:";
const size_t kPrefixLen = sizeof(kPrefix) - 1;

}  // namespace

bool IsEnvDep(StringPiece path) {
  return path.len_ > kPrefixLen &&
         memcmp(path.str_, kPrefix, kPrefixLen) == 0 &&
         path.str_[kPrefixLen] != '=';
}

std::string EnvDepName(StringPiece path) {
  const std::string name(path.str_ + kPrefixLen, path.len_ - kPrefixLen);
  return name.substr(0, name.find('='));
}

std::string RecordEnvDep(StringPiece path) {
  const std::string name = EnvDepName(path);
  // An empty variable isn't the same as one that isn't set.
  char hash[17] = "unset";
  if (const char* value = getenv(name.c_str()))
    snprintf(hash, sizeof(hash), "%016" PRIx64,
             BuildLog::LogEntry::HashCommand(value));
  return kPrefix + name + "=" + hash;
}

bool IsEnvDepUnchanged(StringPiece path) {
  return RecordEnvDep(path) == path.AsString();
}
