# Shuriken

Shuriken is a fork of [Ninja](https://github.com/ninja-build/ninja) with a focus on speed, above all of builds with
nothing to do. It builds `build.shuriken`, which [Kaon](https://github.com/lsfnts/kaon) writes. The language is Ninja's,
and old names still work. If there is only a `build.ninja`, Shuriken builds that, and keeps its logs in Ninja's files, so
you can switch between the two there. Tools that look for `ninja` have an option for another program (Meson: the `NINJA`
environment variable; CMake: `CMAKE_MAKE_PROGRAM`).

It adds opt-in features such as a local action cache, content-hash early cutoff, a build graph cache and a watch mode.
Run `shuriken -h` for all options.

It can also rerun a command when an environment variable changes: list `env:NAME` in the command's depfile (Ninja reruns
such a command on every build instead), or set `env_deps = NAME` on the build statement (Ninja ignores this).

See `doc/manual.asciidoc`, or [Ninja's manual](https://ninja-build.org/manual.html), for background and more details.

Installation is not necessary because the only required file is the
resulting `shuriken` binary. However, to enable features like Bash
completion and Emacs and Vim editing modes, some files in misc/ must be
copied to appropriate locations.

[CONTRIBUTING.md](CONTRIBUTING.md) and [RELEASING.md](RELEASING.md) are those of the original Ninja.

## Building Shuriken itself

Shuriken is built with [Meson](https://mesonbuild.com/) 1.3 or later and a
compiler with C++23 support:

```sh
meson setup build -Db_lto=true
meson compile -C build
```

The `shuriken` binary will now be inside the `build` directory (you can choose
any other name you like). Set `CC=clang CXX=clang++` during `meson setup` to
build with LLVM.

To run the unit and end-to-end tests:

```sh
meson test -C build
```

GoogleTest is downloaded if it is not installed. Pass `-Dtests=false` to
`meson setup` to build only the `shuriken` binary.

Memory is allocated with [mimalloc](https://github.com/microsoft/mimalloc), which
is downloaded too if it is not installed. Pass `-Dmimalloc=false` to do without it.

## Generating documentation

### Shuriken Manual

You must have `asciidoc` and `xsltproc` in your PATH, then do:

```
./configure.py
shuriken manual doc/manual.html
```

Which will generate `doc/manual.html`.

To generate the PDF version of the manual, you must have `dblatext` in your PATH
then do:

```sh
./configure.py    # only if you didn't do it previously.
shuriken doc/manual.pdf
```

Which will generate `doc/manual.pdf`.

### Doxygen documentation

If you have `doxygen` installed, you can build documentation extracted from C++
declarations and comments to help you navigate the code. Note that Shuriken is a
standalone executable, not a library, so there is no public API, all details
exposed here are internal.

```sh
./configure.py   # if needed
shuriken doxygen
```

Then open `doc/doxygen/html/index.html` in a browser to look at it.
