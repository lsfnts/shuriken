// Copyright 2011 Google Inc. All Rights Reserved.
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

#ifndef SHURIKEN_EVAL_ENV_H_
#define SHURIKEN_EVAL_ENV_H_

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "string_piece.h"
#include "string_piece_util.h"

struct Rule;
namespace shuriken { struct GraphCacheSerializer; }

/// An interface for a scope for variable (e.g. "$foo") lookups.
struct Env {
  virtual ~Env() {}
  virtual std::string LookupVariable(StringPiece var) = 0;
  /// Append the value to |result|. Expanding a command goes through several
  /// levels of variables, so this saves a copy of it for each of them.
  virtual void AppendVariable(StringPiece var, std::string* result) {
    result->append(LookupVariable(var));
  }
};

/// A tokenized string that contains variable references.
/// Can be evaluated relative to an Env.
struct EvalString {
  /// @return The evaluated string with variable expanded using value found in
  ///         environment @a env.
  std::string Evaluate(Env* env) const;
  /// Same, but into |result|, which is cleared first.
  void Evaluate(Env* env, std::string* result) const;
  /// Same, but appends to |result|.
  void AppendEvaluated(Env* env, std::string* result) const;

  /// @return The string with variables not expanded.
  std::string Unparse() const;

  void Clear() { parsed_.clear(); single_token_.clear(); }
  bool empty() const { return parsed_.empty() && single_token_.empty(); }

  void AddText(StringPiece text);
  void AddSpecial(StringPiece text);

  /// Construct a human-readable representation of the parsed state,
  /// for use in tests.
  std::string Serialize() const;

private:
  friend struct shuriken::GraphCacheSerializer;
  enum TokenType { RAW, SPECIAL };
  typedef std::vector<std::pair<std::string, TokenType> > TokenList;
  TokenList parsed_;

  // If we hold only a single RAW token, then we keep it here instead of
  // pushing it on TokenList. This saves a bunch of allocations for
  // what is a common case. If parsed_ is nonempty, then this value
  // must be ignored.
  std::string single_token_;
};

/// An invocable build command and associated metadata (description, etc.).
struct Rule {
  explicit Rule(const std::string& name) : name_(name) {}

  static std::unique_ptr<Rule> Phony();

  bool IsPhony() const;

  const std::string& name() const { return name_; }

  void AddBinding(const std::string& key, const EvalString& val);

  static bool IsReservedBinding(StringPiece var);

  const EvalString* GetBinding(StringPiece key) const;

 private:
  // Allow the parsers to reach into this object and fill out its fields.
  friend struct ManifestParser;
  friend struct shuriken::GraphCacheSerializer;

  std::string name_;
  typedef std::map<std::string, EvalString, StringPieceLess> Bindings;
  Bindings bindings_;
  bool phony_ = false;
};

/// An Env which contains a mapping of variables to values
/// as well as a pointer to a parent scope.
struct BindingEnv : public Env {
  BindingEnv() : parent_(NULL) {}
  explicit BindingEnv(BindingEnv* parent) : parent_(parent) {}

  virtual ~BindingEnv() {}
  virtual std::string LookupVariable(StringPiece var);
  virtual void AppendVariable(StringPiece var, std::string* result);

  void AddRule(std::unique_ptr<const Rule> rule);
  const Rule* LookupRule(StringPiece rule_name);
  const Rule* LookupRuleCurrentScope(StringPiece rule_name);
  const std::map<std::string, std::unique_ptr<const Rule>, StringPieceLess>&
  GetRules() const;

  void AddBinding(const std::string& key, StringPiece val);

  /// This is tricky.  Edges want lookup scope to go in this order:
  /// 1) value set on edge itself (edge_->env_)
  /// 2) value set on rule, with expansion in the edge's scope
  /// 3) value set on enclosing scope of edge (edge_->env_->parent_)
  /// This function takes as parameters the necessary info to do (2), and
  /// appends the value to |result|.
  void AppendWithFallback(StringPiece var, const EvalString* eval, Env* env,
                          std::string* result);

private:
  friend struct shuriken::GraphCacheSerializer;
  std::map<std::string, std::string, StringPieceLess> bindings_;
  std::map<std::string, std::unique_ptr<const Rule>, StringPieceLess> rules_;
  BindingEnv* parent_;
};

#endif  // SHURIKEN_EVAL_ENV_H_
