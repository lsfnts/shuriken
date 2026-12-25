project('shuriken', 'c', 'cpp',
  version: '1.14.0',
  meson_version: '>=1.3.0',
  default_options: [
    # MSVC only knows C++23 as "c++latest".
    'cpp_std=c++23,c++latest',
    'warning_level=2',
    'buildtype=release',
    'b_ndebug=if-release',
    'b_vscrt=mt',
  ]
)

cpp = meson.get_compiler('cpp')
host_sys = host_machine.system()
msvc_syntax = cpp.get_argument_syntax() == 'msvc'

common_args = []
link_args = []
core_deps = [dependency('threads')]

if msvc_syntax
  common_args += ['/wd4100', '/wd4706', '/wd4702', '/GR-', '/Zc:__cplusplus']
else
  common_args += cpp.get_supported_arguments(
    '-Wno-deprecated',
    '-Wno-missing-field-initializers',
    '-Wno-unused-parameter',
  )
endif

if host_sys == 'windows'
  common_args += ['-DNOMINMAX', '-D_CRT_SECURE_NO_WARNINGS']
  if not msvc_syntax
    common_args += ['-D_WIN32_WINNT=0x0601', '-D__USE_MINGW_ANSI_STDIO=1']
    # Do not depend on the toolchain's runtime DLLs.
    link_args += ['-static']
  endif
else
  if cpp.has_header_symbol('poll.h', 'ppoll', prefix: '#define _GNU_SOURCE')
    common_args += ['-DUSE_PPOLL=1']
  endif
  if host_sys == 'linux'
    link_args += cpp.get_supported_link_arguments('-static-libstdc++', '-static-libgcc')
  elif host_sys in ['aix', 'os400']
    common_args += ['-D__STDC_FORMAT_MACROS']
    if host_sys == 'aix'
      core_deps += cpp.find_library('perfstat')
    endif
  endif
endif

# The lexers are generated using re2c. The generated files are checked in, so
# re2c is only needed to change them.
re2c = find_program('re2c', version: '>=2', required: false)
lexer_sources = []
foreach name : ['depfile_parser', 'lexer']
  if re2c.found()
    lexer_sources += custom_target(name + '.cc',
      input: 'src' / name + '.in.cc',
      output: name + '.cc',
      command: [re2c, '-b', '-i', '--no-generation-date', '--no-version',
                '-o', '@OUTPUT@', '@INPUT@'],
    )
  else
    lexer_sources += files('src' / name + '.cc')
  endif
endforeach

shuriken_core_sources = files(
  'src/build.cc',
  'src/build_log.cc',
  'src/clean.cc',
  'src/clparser.cc',
  'src/debug_flags.cc',
  'src/deps_log.cc',
  'src/disk_interface.cc',
  'src/dyndep.cc',
  'src/dyndep_parser.cc',
  'src/edit_distance.cc',
  'src/elide_middle.cc',
  'src/env_dep.cc',
  'src/eval_env.cc',
  'src/explanations.cc',
  'src/graph.cc',
  'src/graphviz.cc',
  'src/jobserver.cc',
  'src/jobserver_pool.cc',
  'src/json.cc',
  'src/line_printer.cc',
  'src/manifest_parser.cc',
  'src/metrics.cc',
  'src/missing_deps.cc',
  'src/parser.cc',
  'src/real_command_runner.cc',
  'src/shuriken_cas.cc',
  'src/shuriken_graph_cache.cc',
  'src/shuriken_lz.cc',
  'src/shuriken_rans.cc',
  'src/shuriken_scheduler.cc',
  'src/shuriken_simd.cc',
  'src/shuriken_trace.cc',
  'src/shuriken_watch.cc',
  'src/simd_bytes.cc',
  'src/state.cc',
  'src/status_printer.cc',
  'src/string_piece_util.cc',
  'src/util.cc',
  'src/version.cc',
)

if host_sys == 'windows'
  shuriken_core_sources += files(
    'src/getopt.c',
    'src/includes_normalize-win32.cc',
    'src/jobserver-win32.cc',
    'src/minidump-win32.cc',
    'src/msvc_helper-win32.cc',
    'src/msvc_helper_main-win32.cc',
    'src/subprocess-win32.cc',
  )
else
  shuriken_core_sources += files(
    'src/jobserver-posix.cc',
    'src/subprocess-posix.cc',
  )
  if host_sys in ['aix', 'os400']
    shuriken_core_sources += files('src/getopt.c')
  endif
endif

# Only the generated lexers live outside of src/ and need it as an include
# directory. Elsewhere, src/getopt.h would hide the system's <getopt.h>.
liblexers = static_library('shuriken_lexers', lexer_sources,
  include_directories: include_directories('src'),
  cpp_args: common_args,
)

libshuriken = static_library('shuriken_core',
  shuriken_core_sources,
  objects: liblexers.extract_all_objects(recursive: false),
  c_args: common_args,
  cpp_args: common_args,
  dependencies: core_deps,
)

# Everything an executable needs, including the Windows application manifest.
exe_sources = []
if host_sys == 'windows'
  exe_sources += import('windows').compile_resources('windows/shuriken.rc',
    depend_files: 'windows/shuriken.manifest',
    include_directories: include_directories('windows'),
  )
endif
shuriken_dep = declare_dependency(
  sources: exe_sources,
  link_with: libshuriken,
  link_args: link_args,
  compile_args: common_args,
  dependencies: core_deps,
)

# '-t browse' needs fork() and embeds a Python script.
main_sources = files('src/shuriken.cc')
main_args = []
if host_sys != 'windows' and cpp.has_function('fork', prefix: '#include <unistd.h>')
  main_sources += files('src/browse.cc')
  main_sources += custom_target('browse_py.h',
    input: ['src/inline.sh', 'src/browse.py'],
    output: 'browse_py.h',
    command: ['sh', '-c', 'sh "$0" kBrowsePy < "$1"', '@INPUT0@', '@INPUT1@'],
    capture: true,
  )
  main_args += ['-DSHURIKEN_HAVE_BROWSE', '-DSHURIKEN_PYTHON="python3"']
endif

main_deps = [shuriken_dep]
if get_option('mimalloc')
  # Only new and delete are replaced, by this file.
  main_sources += files('src/mimalloc_new_delete.cc')
  main_deps += dependency('mimalloc', static: true, default_options: {
    'default_library': 'static',
    'override': false,
    'c_args': [
      # The system frees everything at once when shuriken exits.
      '-DMI_SKIP_COLLECT_ON_EXIT=1',
      # shuriken sets no handler for new, and the function that mimalloc has to
      # get it clashes with that of a static libc++.
      '-DMI_NO_CXX_NEW_HANDLER=1',
    ],
  })
endif

shuriken_exe = executable('shuriken', main_sources,
  cpp_args: main_args,
  dependencies: main_deps,
  install: true,
)

if get_option('tests')
  test('shuriken_unit_tests',
    executable('shuriken_test', 'src/shuriken_test.cc', dependencies: shuriken_dep))

  ninja_test_sources = files(
    'src/build_log_test.cc',
    'src/build_test.cc',
    'src/clean_test.cc',
    'src/clparser_test.cc',
    'src/depfile_parser_test.cc',
    'src/deps_log_test.cc',
    'src/disk_interface_test.cc',
    'src/dyndep_parser_test.cc',
    'src/edit_distance_test.cc',
    'src/elide_middle_test.cc',
    'src/env_dep_test.cc',
    'src/explanations_test.cc',
    'src/graph_test.cc',
    'src/jobserver_pool_test.cc',
    'src/jobserver_test.cc',
    'src/json_test.cc',
    'src/lexer_test.cc',
    'src/manifest_parser_test.cc',
    'src/missing_deps_test.cc',
    'src/ninja_test.cc',
    'src/simd_bytes_test.cc',
    'src/state_test.cc',
    'src/string_piece_test.cc',
    'src/string_piece_util_test.cc',
    'src/subprocess_test.cc',
    'src/test.cc',
    'src/util_test.cc',
  )
  if host_sys == 'windows'
    ninja_test_sources += files(
      'src/includes_normalize_test.cc',
      'src/msvc_helper_test.cc',
    )
  endif
  test('ninja_test',
    executable('ninja_test', ninja_test_sources,
      cpp_args: msvc_syntax ? ['-D_CRT_NONSTDC_NO_DEPRECATE'] : [],
      dependencies: [
        shuriken_dep,
        dependency('gtest', main: false, default_options: ['default_library=static']),
      ]),
    timeout: 120,
  )

  python = import('python').find_installation()
  test('shuriken_e2e', python,
    args: [files('misc/shuriken_e2e_test.py'), shuriken_exe],
    timeout: 180,
  )

  executable('shuriken_bench', 'src/shuriken_bench.cc', dependencies: shuriken_dep)
  foreach perftest : [
    'build_log_perftest',
    'canon_perftest',
    'clparser_perftest',
    'depfile_parser_perftest',
    'elide_middle_perftest',
    'hash_collision_bench',
    'manifest_parser_perftest',
  ]
    executable(perftest, 'src' / perftest + '.cc', dependencies: shuriken_dep)
  endforeach
endif
