# Shuriken

Shuriken is a fork of [Ninja](https://github.com/ninja-build/ninja) that makes builds with nothing to do faster. It
builds `build.shuriken`, which [Kaon](https://github.com/lsfnts/kaon) writes. The language is Ninja's, and old names
still work. If there is only a `build.ninja`, Shuriken builds that, and keeps its logs in Ninja's files, so you can
switch between the two there. Tools that look for `ninja` have an option for another program (Meson: the `NINJA`
environment variable; CMake: `CMAKE_MAKE_PROGRAM`).

It can also rerun a command when an environment variable changes: list `env:NAME` in the command's depfile (Ninja reruns
such a command on every build instead), or set `env_deps = NAME` on the build statement (Ninja ignores this).

See `doc/manual.asciidoc`, or [Ninja's manual](https://ninja-build.org/manual.html), for background and more details.

Binaries of the original Ninja for Linux, Mac and Windows are available on
  [GitHub](https://github.com/ninja-build/ninja/releases).
Run `./shuriken -h` for help.

Installation is not necessary because the only required file is the
resulting shuriken binary. However, to enable features like Bash
completion and Emacs and Vim editing modes, some files in misc/ must be
copied to appropriate locations.

[CONTRIBUTING.md](CONTRIBUTING.md) and [RELEASING.md](RELEASING.md) are those of the original Ninja.

## Building Shuriken itself

You can either build Shuriken via the custom generator script written in Python or
via CMake. For more details see
[Ninja's wiki](https://github.com/ninja-build/ninja/wiki).

### Python

```
./configure.py --bootstrap
```

This will generate the `shuriken` binary and a `build.shuriken` file you can now use
to build Shuriken with itself.

If you have a GoogleTest source directory, you can build the tests
by passing its path with `--gtest-source-dir=PATH` option, or the
`GTEST_SOURCE_DIR` environment variable, e.g.:

```sh
./configure.py --bootstrap --gtest-source-dir=/path/to/googletest
./shuriken all  # build shuriken_test and other auxiliary binaries
./shuriken_test    # run the unit-test suite.
```

Use the CMake build below if you want to use a preinstalled binary
version of the library.

### CMake

To build the shuriken binary without building the unit tests, disable test building
by setting `BUILD_TESTING` to `OFF`:

```
cmake -Bbuild-cmake -DBUILD_TESTING=OFF
cmake --build build-cmake
```

The `shuriken` binary will now be inside the `build-cmake` directory (you can
choose any other name you like).

To run the unit tests, omit the `-DBUILD_TESTING=OFF` option, and after
building, run:

```
build-cmake/shuriken_test
```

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
