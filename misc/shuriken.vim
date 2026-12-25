" shuriken build file syntax.
" Language: shuriken build file, which are ninja build files as described at
"           http://ninja-build.org/manual.html
" Version: 1.5
" Last Change: 2018/04/05
" Maintainer: Nicolas Weber <nicolasweber@gmx.de>
" Version 1.4 of this script is in the upstream vim repository and will be
" included in the next vim release. If you change this, please send your change
" upstream.

" shuriken lexer and parser are at
" https://github.com/ninja-build/ninja/blob/master/src/lexer.in.cc
" https://github.com/ninja-build/ninja/blob/master/src/manifest_parser.cc

if exists("b:current_syntax")
  finish
endif

let s:cpo_save = &cpo
set cpo&vim

syn case match

" Comments are only matched when the # is at the beginning of the line (with
" optional whitespace), as long as the prior line didn't end with a $
" continuation.
syn match shurikenComment /\(\$\n\)\@<!\_^\s*#.*$/  contains=@Spell

" Toplevel statements are the ones listed here and
" toplevel variable assignments (ident '=' value).
" lexer.in.cc, ReadToken() and manifest_parser.cc, Parse()
syn match shurikenKeyword "^build\>"
syn match shurikenKeyword "^rule\>"
syn match shurikenKeyword "^pool\>"
syn match shurikenKeyword "^default\>"
syn match shurikenKeyword "^include\>"
syn match shurikenKeyword "^sub\(shuriken\|ninja\)\>"

" Both 'build' and 'rule' begin a variable scope that ends
" on the first line without indent. 'rule' allows only a
" limited set of magic variables, 'build' allows general
" let assignments.
" manifest_parser.cc, ParseRule()
syn region shurikenRule start="^rule" end="^\ze\S" contains=TOP transparent
syn keyword shurikenRuleCommand contained containedin=shurikenRule command
                                     \ deps depfile description generator
                                     \ pool restat rspfile rspfile_content

syn region shurikenPool start="^pool" end="^\ze\S" contains=TOP transparent
syn keyword shurikenPoolCommand contained containedin=shurikenPool  depth

" Strings are parsed as follows:
" lexer.in.cc, ReadEvalString()
" simple_varname = [a-zA-Z0-9_-]+;
" varname = [a-zA-Z0-9_.-]+;
" $$ -> $
" $\n -> line continuation
" '$ ' -> escaped space
" $simple_varname -> variable
" ${varname} -> variable

syn match   shurikenDollar "\$\$"
syn match   shurikenWrapLineOperator "\$$"
syn match   shurikenSimpleVar "\$[a-zA-Z0-9_-]\+"
syn match   shurikenVar       "\${[a-zA-Z0-9_.-]\+}"

" operators are:
" variable assignment =
" rule definition :
" implicit dependency |
" order-only dependency ||
syn match shurikenOperator "\(=\|:\||\|||\)\ze\s"

hi def link shurikenComment Comment
hi def link shurikenKeyword Keyword
hi def link shurikenRuleCommand Statement
hi def link shurikenPoolCommand Statement
hi def link shurikenDollar shurikenOperator
hi def link shurikenWrapLineOperator shurikenOperator
hi def link shurikenOperator Operator
hi def link shurikenSimpleVar shurikenVar
hi def link shurikenVar Identifier

let b:current_syntax = "shuriken"

let &cpo = s:cpo_save
unlet s:cpo_save
