project('shuriken', 'cpp',
  version: '1.14.0',
  default_options: [
    'cpp_std=c++23',
    'warning_level=3',
    'buildtype=release',
    'b_vscrt=mt',
  ]
)

cpp = meson.get_compiler('cpp')
host_sys = host_machine.system()

cpp_args = []
link_args = []

if host_sys == 'windows'
  cpp_args += ['-DNOMINMAX', '-D_CRT_SECURE_NO_WARNINGS']
  if cpp.get_id() == 'msvc'
    cpp_args += ['/wd4100', '/wd4706', '/wd4702', '/GR-', '/Zc:__cplusplus']
  endif
else
  cpp_args += ['-Wno-deprecated']
  if cpp.has_header_symbol('poll.h', 'ppoll', prefix: '#define _GNU_SOURCE')
    cpp_args += ['-DUSE_PPOLL=1']
  endif
  if host_sys == 'linux'
    link_args += ['-static-libstdc++', '-static-libgcc']
  endif
endif

threads_dep = dependency('threads')

shuriken_core_sources = files(
  'src/build_log.cc',
  'src/build.cc',
  'src/clean.cc',
  'src/clparser.cc',
  'src/debug_flags.cc',
  'src/depfile_parser.cc',
  'src/deps_log.cc',
  'src/disk_interface.cc',
  'src/dyndep.cc',
  'src/dyndep_parser.cc',
  'src/edit_distance.cc',
  'src/elide_middle.cc',
  'src/eval_env.cc',
  'src/explanations.cc',
  'src/graph.cc',
  'src/graphviz.cc',
  'src/jobserver.cc',
  'src/jobserver_pool.cc',
  'src/json.cc',
  'src/lexer.cc',
  'src/line_printer.cc',
  'src/manifest_parser.cc',
  'src/metrics.cc',
  'src/missing_deps.cc',
  'src/parser.cc',
  'src/real_command_runner.cc',
  'src/shuriken_cas.cc',
  'src/shuriken_graph_cache.cc',
  'src/shuriken_rans.cc',
  'src/shuriken_scheduler.cc',
  'src/shuriken_simd.cc',
  'src/shuriken_trace.cc',
  'src/shuriken_watch.cc',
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
endif

libshuriken = static_library('shuriken_core',
  shuriken_core_sources,
  include_directories: include_directories('src'),
  cpp_args: cpp_args,
  dependencies: [threads_dep],
)

shuriken_exe = executable('shuriken',
  files('src/ninja.cc'),
  include_directories: include_directories('src'),
  link_with: libshuriken,
  cpp_args: cpp_args,
  link_args: link_args,
  dependencies: [threads_dep],
  install: true,
)

shuriken_test_exe = executable('shuriken_test',
  files('src/shuriken_test.cc'),
  include_directories: include_directories('src'),
  link_with: libshuriken,
  cpp_args: cpp_args,
  link_args: link_args,
  dependencies: [threads_dep],
)

shuriken_bench_exe = executable('shuriken_bench',
  files('src/shuriken_bench.cc'),
  include_directories: include_directories('src'),
  link_with: libshuriken,
  cpp_args: cpp_args,
  link_args: link_args,
  dependencies: [threads_dep],
)

test('shuriken_unit_tests', shuriken_test_exe)
