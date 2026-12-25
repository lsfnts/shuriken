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

#include <stdlib.h>

#include "build.h"
#include "deps_log.h"
#include "status.h"
#include "test.h"

using namespace std;

namespace {

const char kVar[] = "SHURIKEN_ENV_DEP_TEST";

void SetVar(const char* value) {
#ifdef _WIN32
  _putenv_s(kVar, value);
#else
  setenv(kVar, value, 1);
#endif
}

void UnsetVar() {
#ifdef _WIN32
  _putenv_s(kVar, "");
#else
  unsetenv(kVar);
#endif
}

/// Writes the output and a depfile, as a command would.
struct DepfileCommandRunner : public CommandRunner {
  DepfileCommandRunner(VirtualFileSystem* fs, const string& depfile)
      : fs_(fs), depfile_(depfile) {}

  size_t CanRunMore() const override { return edge_ ? 0 : 1; }
  bool StartCommand(Edge* edge) override {
    ++commands_run_;
    edge_ = edge;
    fs_->Create("out", "");
    fs_->Create("out.d", depfile_);
    return true;
  }
  BuildResult WaitForCommand() override {
    if (!edge_)
      return BuildResult::Finished{};
    ExitStatus status = ExitSuccess;
    Edge* edge = edge_;
    edge_ = nullptr;
    return BuildResult::CommandCompleted{edge, status};
  }

  VirtualFileSystem* fs_;
  string depfile_;
  Edge* edge_ = nullptr;
  int commands_run_ = 0;
};

struct EnvDepBuildTest : public testing::Test {
  void SetUp() override {
    temp_dir_.CreateAndEnter("Shuriken-EnvDepBuildTest");
    UnsetVar();
  }
  void TearDown() override {
    UnsetVar();
    temp_dir_.Cleanup();
  }

  /// Builds "out" as a new process would. Returns how many commands ran.
  int Build(const string& depfile = string("out: env:") + kVar,
            const char* deps = "deps = gcc") {
    State state;
    AssertParse(&state, (string("rule gen\n"
                                "  command = gen\n"
                                "  depfile = $out.d\n"
                                "  ") + deps + "\n"
                         "build out: gen\n").c_str());
    string err;
    DepsLog deps_log;
    EXPECT_NE(LOAD_ERROR, deps_log.Load("deps", &state, &err));
    EXPECT_TRUE(deps_log.OpenForWrite("deps", &err));

    BuildConfig config;
    config.verbosity = BuildConfig::QUIET;
    unique_ptr<Status> status(Status::factory(config));
    Builder builder(&state, config, nullptr, &deps_log, &fs_, status.get(), 0);
    DepfileCommandRunner* runner = new DepfileCommandRunner(&fs_, depfile);
    builder.command_runner_.reset(runner);
    EXPECT_TRUE(builder.AddTarget("out", &err));
    EXPECT_EQ("", err);
    if (!builder.AlreadyUpToDate())
      EXPECT_EQ(ExitSuccess, builder.Build(&err));
    EXPECT_EQ("", err);
    const int commands_run = runner->commands_run_;
    deps_log.Close();
    fs_.Tick();
    return commands_run;
  }

  ScopedTempDir temp_dir_;
  VirtualFileSystem fs_;
};

}  // namespace

TEST(EnvDepTest, IsEnvDep) {
  EXPECT_TRUE(IsEnvDep("env:A"));
  EXPECT_TRUE(IsEnvDep("env:A=0123"));
  EXPECT_FALSE(IsEnvDep(""));
  EXPECT_FALSE(IsEnvDep("env"));
  EXPECT_FALSE(IsEnvDep("env:"));
  EXPECT_FALSE(IsEnvDep("env:=0123"));
  EXPECT_FALSE(IsEnvDep("env.h"));
  EXPECT_FALSE(IsEnvDep("src/env:A"));
}

TEST(EnvDepTest, Record) {
  const string bare = string("env:") + kVar;
  UnsetVar();
  const string unset = RecordEnvDep(bare);
  EXPECT_EQ(bare + "=unset", unset);
  EXPECT_TRUE(IsEnvDepUnchanged(unset));
  // Without a value there's nothing to compare with.
  EXPECT_FALSE(IsEnvDepUnchanged(bare));

  SetVar("one");
  const string one = RecordEnvDep(bare);
  EXPECT_NE(unset, one);
  EXPECT_FALSE(IsEnvDepUnchanged(unset));
  EXPECT_TRUE(IsEnvDepUnchanged(one));
  EXPECT_EQ(kVar, EnvDepName(one));
  // The value itself could be a secret.
  EXPECT_EQ(string::npos, one.find("one"));

  SetVar("two");
  EXPECT_FALSE(IsEnvDepUnchanged(one));
  EXPECT_EQ(RecordEnvDep(bare), RecordEnvDep(one));
  UnsetVar();
}

// The variables in `env_deps` count as part of the command line.
TEST(EnvDepTest, Binding) {
  State state;
  AssertParse(&state,
              "rule gen\n"
              "  command = gen\n"
              "build a: gen\n"
              "  env_deps = SHURIKEN_ENV_DEP_TEST  OTHER\n"
              "build b: gen\n");
  const Edge* a = state.GetNode("a", 0)->in_edge();
  const Edge* b = state.GetNode("b", 0)->in_edge();
  UnsetVar();
  const string unset = a->EvaluateCommand(true);
  EXPECT_EQ("gen;env:SHURIKEN_ENV_DEP_TEST=unset;env:OTHER=unset", unset);
  SetVar("one");
  const string one = a->EvaluateCommand(true);
  EXPECT_NE(unset, one);
  SetVar("two");
  EXPECT_NE(one, a->EvaluateCommand(true));
  UnsetVar();
  EXPECT_EQ(unset, a->EvaluateCommand(true));

  // Only for the comparison: what runs is still the same.
  EXPECT_EQ("gen", a->EvaluateCommand());
  EXPECT_EQ("gen", b->EvaluateCommand(true));
}

TEST_F(EnvDepBuildTest, RebuildsWhenChanged) {
  EXPECT_EQ(1, Build());
  EXPECT_EQ(0, Build());
  SetVar("one");
  EXPECT_EQ(1, Build());
  EXPECT_EQ(0, Build());
  SetVar("two");
  EXPECT_EQ(1, Build());
  EXPECT_EQ(0, Build());
  UnsetVar();
  EXPECT_EQ(1, Build());
  EXPECT_EQ(0, Build());
}

TEST_F(EnvDepBuildTest, WithFiles) {
  const string depfile = string("out: in1 env:") + kVar + " in2";
  fs_.Create("in1", "");
  fs_.Create("in2", "");
  EXPECT_EQ(1, Build(depfile));
  EXPECT_EQ(0, Build(depfile));
  fs_.Create("in2", "");
  EXPECT_EQ(1, Build(depfile));
  SetVar("one");
  EXPECT_EQ(1, Build(depfile));
  EXPECT_EQ(0, Build(depfile));
}

// As rustc writes them.
TEST_F(EnvDepBuildTest, Comments) {
  for (const char* value : { "", "=a b" }) {
    const string depfile = string("out.d: in.rs\n\nout: in.rs\n\nin.rs:\n\n"
                                  "# env-dep:OTHER\n# env-dep:") +
                           kVar + value + "\n";
    fs_.Create("in.rs", "");
    UnsetVar();
    EXPECT_EQ(1, Build(depfile));
    EXPECT_EQ(0, Build(depfile));
    SetVar("one");
    EXPECT_EQ(1, Build(depfile));
    EXPECT_EQ(0, Build(depfile));
  }
}

TEST_F(EnvDepBuildTest, ZeroSeparated) {
  const string depfile = string("env:") + kVar + '\0';
  EXPECT_EQ(1, Build(depfile, "deps = zero"));
  EXPECT_EQ(0, Build(depfile, "deps = zero"));
  SetVar("one");
  EXPECT_EQ(1, Build(depfile, "deps = zero"));
  EXPECT_EQ(0, Build(depfile, "deps = zero"));
}

// Without the deps log there's nowhere to keep the value.
TEST_F(EnvDepBuildTest, AlwaysRebuildsWithoutDepsLog) {
  const string depfile = string("out: env:") + kVar;
  EXPECT_EQ(1, Build(depfile, "description = no deps"));
  EXPECT_EQ(1, Build(depfile, "description = no deps"));
}
