#!/usr/bin/env python3
"""End-to-end correctness tests for Shuriken's opt-in features.

Usage: shuriken_e2e_test.py PATH_TO_SHURIKEN [unittest args...]

Every test drives the real binary on a tiny project and checks the *contents*
of what was built, so an incorrectly skipped or restored edge is caught.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

SHURIKEN = ""

# Concatenates its inputs, expanding "#include FILE" lines, and logs each run.
TOOL = r'''
import sys
args = sys.argv[1:]
dep = None
if args[0] == "--dep":
    dep, args = args[1], args[2:]
out, ins = args[0], args[1:]
headers, text = [], ""
for name in ins:
    for line in open(name):
        if line.startswith("#include "):
            header = line.split()[1]
            headers.append(header)
            line = open(header).read()
        text += line
with open("runs.log", "a") as f:
    f.write(out + "\n")
if "WARN" in text:
    print("tool warning")
with open(out, "w") as f:  # Deliberately truncates in place.
    f.write("garbage" if "FAIL" in text else text)
if dep:
    with open(dep, "w") as f:
        f.write(out + ": " + " ".join(ins + headers) + "\n")
sys.exit(1 if "FAIL" in text else 0)
'''

RULES = f'''
py = "{sys.executable}"
rule cat
  command = $py tool.py $out $in
rule cc
  command = $py tool.py --dep $out.d $out $in
  depfile = $out.d
  deps = gcc
'''


class ShurikenTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="shuriken_e2e_")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("SHURIKEN_", "NINJA_", "MAKEFLAGS"))}
        self.write("tool.py", TOOL)

    def path(self, name):
        return os.path.join(self.dir, name)

    def write(self, name, text):
        time.sleep(0.02)  # Stay clear of coarse filesystem timestamps.
        os.makedirs(os.path.dirname(self.path(name)), exist_ok=True)
        with open(self.path(name), "w", newline="\n") as f:
            f.write(text)

    def read(self, name):
        with open(self.path(name)) as f:
            return f.read()

    def touch(self, name):
        time.sleep(0.02)
        os.utime(self.path(name))

    def manifest(self, text, name="build.ninja"):
        self.write(name, RULES + text)

    def runs(self):
        return self.read("runs.log").split()

    def run_shuriken(self, *args, ok=True):
        proc = subprocess.run([SHURIKEN, *args], cwd=self.dir, env=self.env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=60)
        self.assertEqual(proc.returncode == 0, ok, proc.stdout)
        return proc.stdout

    def forget_build(self, *outputs):
        for name in (".ninja_log", ".ninja_deps", ".shuriken_log",
                     ".shuriken_deps", ".shuriken_digest", *outputs):
            if os.path.exists(self.path(name)):
                os.remove(self.path(name))

    # --- --content-hash -----------------------------------------------------

    def test_content_hash_rebuilds_every_consumer(self):
        self.manifest("build a: cat in\nbuild b: cat in\n")
        self.write("in", "one")
        self.run_shuriken("--content-hash")
        for text in ("two", "three"):
            self.write("in", text)
            self.run_shuriken("--content-hash")
            self.assertEqual((self.read("a"), self.read("b")), (text, text))

    def test_content_hash_retries_after_failure(self):
        self.manifest("build a: cat in\n")
        self.write("in", "good")
        self.run_shuriken("--content-hash")
        self.write("in", "FAIL")
        self.run_shuriken("--content-hash", ok=False)
        self.run_shuriken("--content-hash", ok=False)
        # The failed command clobbered the output, so reverting must rebuild.
        self.write("in", "good")
        self.run_shuriken("--content-hash")
        self.assertEqual(self.read("a"), "good")

    def test_content_hash_ignores_touch(self):
        self.manifest("build a: cc in\n")
        self.write("in", "#include h\n")
        self.write("h", "header")
        self.run_shuriken("--content-hash")
        for name in ("in", "h"):
            self.touch(name)
            self.assertIn("no work to do", self.run_shuriken("--content-hash"))
        self.write("h", "edited")
        self.run_shuriken("--content-hash")
        self.assertEqual(self.read("a"), "edited")
        # A later touch of another input must not hide the header change.
        self.write("h", "edited again")
        self.touch("in")
        self.run_shuriken("--content-hash")
        self.assertEqual(self.read("a"), "edited again")

    def test_content_hash_cuts_off_downstream(self):
        self.manifest("rule gen\n  command = $py gen.py\n"
                      "build mid: gen in\nbuild out: cat mid\n")
        self.write("gen.py", "open('mid', 'w').write(open('in').read()[:3])")
        self.write("in", "abc1")
        self.run_shuriken("--content-hash")
        self.write("in", "abc2")
        self.run_shuriken("--content-hash")
        self.assertEqual(self.runs(), ["out"])
        self.assertIn("no work to do", self.run_shuriken("--content-hash"))
        self.write("in", "xyz")
        self.run_shuriken("--content-hash")
        self.assertEqual(self.read("out"), "xyz")

    # --- --cache-dir --------------------------------------------------------

    def test_cache_hit_restores_output_and_stays_clean(self):
        for flags in ([], ["--cache-compress"], ["--cache-hardlink"]):
            with self.subTest(flags=flags):
                cache = ["--cache-dir", "cache" + "".join(flags), *flags]
                self.manifest("build a: cc in\n")
                body = "WARN " + "some compressible text " * 200
                self.write("in", "#include h\n")
                self.write("h", body)
                self.run_shuriken(*cache)
                before = self.runs()
                self.forget_build("a")
                self.assertIn("tool warning", self.run_shuriken(*cache))
                self.assertEqual(self.runs(), before)
                self.assertEqual(self.read("a"), body)
                self.assertIn("no work to do", self.run_shuriken(*cache))
                self.forget_build("a")

    def test_cache_checks_header_contents(self):
        cache = ["--cache-dir", "cache"]
        self.manifest("build a: cc in\n")
        self.write("in", "#include h\n")
        for text in ("one", "two", "one"):
            self.write("h", text)
            self.forget_build("a")
            self.run_shuriken(*cache)
            self.assertEqual(self.read("a"), text)

    def test_cache_ignores_edges_with_unknown_headers(self):
        self.manifest("rule cc2\n  command = $py tool.py --dep $out.d $out $in\n"
                      "  depfile = $out.d\nbuild a: cc2 in\n")
        self.write("in", "#include h\n")
        for text in ("one", "two"):
            self.write("h", text)
            self.forget_build("a", "a.d")
            self.run_shuriken("--cache-dir", "cache")
            self.assertEqual(self.read("a"), text)

    def test_cache_sees_inputs_regenerated_in_same_build(self):
        flags = ["--cache-dir", "cache", "--content-hash"]
        self.manifest("build mid: cat in\nbuild out: cat mid\n")
        for text in ("aaa", "bbb", "ccc", "aaa"):
            self.write("in", text)
            self.run_shuriken(*flags)
            self.assertEqual(self.read("out"), text)

    def test_cache_hardlinked_blob_is_not_corrupted(self):
        flags = ["--cache-dir", "cache", "--cache-hardlink"]
        self.manifest("build a: cat in\n")
        self.write("in", "one")
        self.run_shuriken(*flags)
        self.forget_build("a")
        self.run_shuriken(*flags)  # 'a' may now share storage with the blob.
        self.write("in", "two")
        self.run_shuriken(*flags)
        self.write("in", "one")
        self.run_shuriken(*flags)
        self.assertEqual(self.read("a"), "one")

    def test_cache_clear_and_gc_only_touch_cache_files(self):
        self.manifest("build a: cat in\n")
        self.write("in", "one")
        self.write("mine/precious.txt", "keep")
        self.run_shuriken("--cache-dir", "mine")
        self.run_shuriken("-t", "cache", "gc", "0", "mine")
        self.assertEqual(self.read("mine/precious.txt"), "keep")
        self.run_shuriken("--cache-dir", "mine")
        self.run_shuriken("-t", "cache", "clear", "mine")
        self.assertEqual(self.read("mine/precious.txt"), "keep")

    # --- --graph-cache ------------------------------------------------------

    def test_graph_cache_respects_manifest_choice(self):
        self.manifest("build a: cat in\n")
        self.manifest("build b: cat in\n", name="other.ninja")
        self.write("in", "x")
        self.run_shuriken("--graph-cache")
        self.run_shuriken("--graph-cache", "-f", "other.ninja")
        self.assertEqual(self.read("b"), "x")
        self.assertIn("no work to do", self.run_shuriken("--graph-cache"))

    # --- --watch ------------------------------------------------------------

    def test_watch_rebuilds(self):
        self.manifest("pool p\n  depth = 1\n"
                      "build a: cat src/in\n  pool = p\n"
                      "build b: cat src/in\n  pool = p\n")
        self.write("src/in", "one")
        with open(self.path("watch.txt"), "w") as log:
            proc = subprocess.Popen([SHURIKEN, "--watch"], cwd=self.dir,
                                    env=self.env, stdout=log,
                                    stderr=subprocess.STDOUT)
        try:
            self.wait_for(proc, lambda: self.read("b") == "one")
            self.write("src/in", "FAIL")
            self.wait_for(proc, lambda: "garbage" in self.read("a") + self.read("b"))
            self.write("src/in", "two")
            self.wait_for(proc, lambda: self.read("a") == self.read("b") == "two")
            self.manifest("build c: cat src/in\n")
            self.wait_for(proc, lambda: self.read("c") == "two")
        finally:
            proc.kill()
            proc.wait()

    def test_watch_ignores_environment(self):
        self.env_manifest()
        with open(self.path("watch.txt"), "w") as log:
            proc = subprocess.Popen([SHURIKEN, "--watch"], cwd=self.dir,
                                    env=self.env, stdout=log,
                                    stderr=subprocess.STDOUT)
        try:
            self.wait_for(proc, lambda: self.read("dep") == "unset")
            time.sleep(1)
            self.assertNotIn("change detected (env:", self.read("watch.txt"))
        finally:
            proc.kill()
            proc.wait()

    # --- build.shuriken -----------------------------------------------------

    def test_build_file_names(self):
        self.write("in", "one")
        self.manifest("build a: cat in\n")
        self.run_shuriken()
        self.assertTrue(self.read(".ninja_log").startswith("# ninja log"))
        self.assertFalse(os.path.exists(self.path(".shuriken_log")))
        # Preferred when both are there, with logs of its own.
        self.manifest("shuriken_required_version = 1.14\nbuild b: cat in\n",
                      name="build.shuriken")
        self.run_shuriken()
        self.assertEqual(self.read("b"), "one")
        self.assertTrue(self.read(".shuriken_log").startswith("# shuriken log"))
        self.assertIn("no work to do", self.run_shuriken())
        self.assertIn("no work to do", self.run_shuriken("-f", "build.ninja"))

    # --- Environment variables ----------------------------------------------

    def env_manifest(self):
        self.write("env.py", """
import os, sys
out = sys.argv[1]
with open("runs.log", "a") as f:
    f.write(out + "\\n")
with open(out, "w") as f:
    f.write(os.environ.get("E2E_VALUE", "unset"))
if len(sys.argv) > 2:
    with open(sys.argv[2], "w") as f:
        f.write(out + ": env:E2E_VALUE\\n")
""")
        self.manifest("rule env\n  command = $py env.py $out\n"
                      "rule envdep\n  command = $py env.py $out $out.d\n"
                      "  depfile = $out.d\n  deps = gcc\n"
                      "build dep: envdep\n"
                      "build bind: env\n  env_deps = E2E_VALUE\n",
                      name="build.shuriken")

    def test_environment_change_rebuilds(self):
        for flags in ((), ("--no-parallel-stat",), ("--content-hash",),
                      ("--graph-cache",), ("--cache-dir", "cache"),
                      ("--content-hash", "--graph-cache", "--cache-dir", "c2")):
            with self.subTest(flags=flags):
                self.env.pop("E2E_VALUE", None)
                self.forget_build("dep", "bind", ".shuriken_graph")
                self.env_manifest()
                self.run_shuriken(*flags)
                for value in ("one", "", "one"):
                    self.env["E2E_VALUE"] = value
                    self.run_shuriken(*flags)
                    self.assertEqual((self.read("dep"), self.read("bind")),
                                     (value, value))
                    self.assertIn("no work to do", self.run_shuriken(*flags))

    def wait_for(self, proc, condition):
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                if condition():
                    time.sleep(0.3)  # Let the build finish and the wait begin.
                    return
            except OSError:
                pass
            self.assertIsNone(proc.poll(), self.read("watch.txt"))
            time.sleep(0.05)
        self.fail("timed out; output:\n" + self.read("watch.txt"))


if __name__ == "__main__":
    SHURIKEN = os.path.abspath(sys.argv.pop(1))
    unittest.main()
