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

#ifndef SHURIKEN_ENV_DEP_H_
#define SHURIKEN_ENV_DEP_H_

#include <string>

#include "string_piece.h"

/// Dependencies on environment variables.
///
/// A command says that it used the variable NAME by listing `env:NAME` in its
/// depfile. The deps log then stores the path `env:NAME=HASH`, with a hash of
/// the value, so the format of the log is still Ninja's. Ninja itself takes
/// this for a missing file, and so reruns the command on every build.

/// Whether \a path stands for an environment variable.
bool IsEnvDep(StringPiece path);

/// The path to store for \a path (an env dep), with the variable's value now.
std::string RecordEnvDep(StringPiece path);

/// Whether the variable still has the value that \a path was stored with.
/// False if \a path has no value.
bool IsEnvDepUnchanged(StringPiece path);

/// The name of the variable that \a path (an env dep) stands for.
std::string EnvDepName(StringPiece path);

#endif  // SHURIKEN_ENV_DEP_H_
