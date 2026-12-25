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

#ifndef SHURIKEN_LEXER_H_
#define SHURIKEN_LEXER_H_

#include "simd_bytes.h"
#include "string_piece.h"

// Windows may #define ERROR.
#ifdef ERROR
#undef ERROR
#endif

struct EvalString;

struct Lexer {
  Lexer() {}
  /// Helper ctor useful for tests.
  explicit Lexer(const char* input);

  enum Token {
    ERROR,
    BUILD,
    COLON,
    DEFAULT,
    EQUALS,
    IDENT,
    INCLUDE,
    INDENT,
    NEWLINE,
    PIPE,
    PIPE2,
    PIPEAT,
    POOL,
    RULE,
    SUBNINJA,
    TEOF,
  };

  /// Return a human-readable form of a token, used in error messages.
  static const char* TokenName(Token t);

  /// Return a human-readable token hint, used in error messages.
  static const char* TokenErrorHint(Token expected);

  /// If the last token read was an ERROR token, provide more info
  /// or the empty string.
  std::string DescribeLastError();

  /// Start parsing some input.
  void Start(StringPiece filename, StringPiece input);

  /// Read a Token from the Token enum.
  Token ReadToken();

  /// Rewind to the last read Token.
  void UnreadToken();

  /// If the next token is \a token, read it and return true.
  bool PeekToken(Token token);

  /// Read a simple identifier (a rule or variable name).
  /// Returns false if a name can't be read.
  bool ReadIdent(std::string* out);

  /// Read a path (complete with $escapes).
  /// Returns false only on error, returned path may be empty if a delimiter
  /// (space, newline) is hit.
  bool ReadPath(EvalString* path, std::string* err) {
    return ReadEvalString(path, true, err);
  }

  /// Read the value side of a var = value line (complete with $escapes).
  /// Returns false only on error.
  bool ReadVarValue(EvalString* value, std::string* err) {
    return ReadEvalString(value, false, err);
  }

  /// The unread input up to, but excluding, the next '\n'. Empty if there is
  /// no newline left.
  StringPiece RestOfLine() const {
    const char* end = static_cast<const char*>(
        memchr(ofs_, '\n', input_.str_ + input_.len_ - ofs_));
    return end ? StringPiece(ofs_, end - ofs_) : StringPiece(ofs_, 0);
  }

  /// Continue reading at \a pos, which must be inside the current input.
  void SkipTo(const char* pos) { ofs_ = pos; }

  /// If the rest of the line is exactly \a text, skip it, up to the newline.
  bool SkipRestOfLine(StringPiece text) {
    const size_t left = input_.str_ + input_.len_ - ofs_;
    if (left <= text.len_ || ofs_[text.len_] != '\n' ||
        !SimdBytes::Get().equal(ofs_, text.str_, text.len_))
      return false;
    ofs_ += text.len_;
    return true;
  }

  /// If the rest of the line has nothing that ReadVarValue() would need to
  /// unescape or reject, read all of it including the newline.
  bool ReadPlainVarValue(StringPiece* value) {
    const size_t left = input_.str_ + input_.len_ - ofs_;
    bool special = false;
    const size_t len = SimdBytes::Get().find_newline(ofs_, left, &special);
    if (special || len == 0 || len == left)
      return false;
    *value = StringPiece(ofs_, len);
    last_token_ = ofs_ + len;
    ofs_ = last_token_ + 1;
    return true;
  }

  /// Construct an error message with context.
  bool Error(const std::string& message, std::string* err);

  /// Parsed 'shuriken_required_version' from the manifest.
  int manifest_version_major = 0;
  int manifest_version_minor = 0;

private:
  /// Skip past whitespace (called after each read token/ident/etc.).
  void EatWhitespace();

  /// Read a $-escaped string.
  bool ReadEvalString(EvalString* eval, bool path, std::string* err);

  StringPiece filename_;
  StringPiece input_;
  const char* ofs_;
  const char* last_token_;

  /// Holds true if shuriken_required_version checked for $^ (newline) escape.
  bool newline_version_checked_ = false;
};

#endif // SHURIKEN_LEXER_H_
