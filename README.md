# Shuriken

Shuriken is a fork of [Ninja](https://ninja-build.org/), a small build system
with a focus on speed. It reads the same `build.ninja` files and adds opt-in
features such as a local action cache, content-hash early cutoff, a build graph
cache and a watch mode. Run `shuriken -h` for all options.

See [the Ninja manual](https://ninja-build.org/manual.html) or
`doc/manual.asciidoc` included in the distribution for background
and more details.

Installation is not necessary because the only required file is the
resulting `shuriken` binary. However, to enable features like Bash
completion and Emacs and Vim editing modes, some files in misc/ must be
copied to appropriate locations.

If you're interested in making changes to Ninja, read
[CONTRIBUTING.md](CONTRIBUTING.md) first.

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

## Generating documentation

### Ninja Manual

You must have `asciidoc` and `xsltproc` in your PATH, then do:

```
./configure.py
ninja manual doc/manual.html
```

Which will generate `doc/manual.html`.

To generate the PDF version of the manual, you must have `dblatext` in your PATH
then do:

```sh
./configure.py    # only if you didn't do it previously.
ninja doc/manual.pdf
```

Which will generate `doc/manual.pdf`.

### Doxygen documentation

If you have `doxygen` installed, you can build documentation extracted from C++
declarations and comments to help you navigate the code. Note that Ninja is a
standalone executable, not a library, so there is no public API, all details
exposed here are internal.

```sh
./configure.py   # if needed
ninja doxygen
```

Then open `doc/doxygen/html/index.html` in a browser to look at it.
