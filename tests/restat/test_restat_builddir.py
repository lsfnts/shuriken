#!/usr/bin/env python3

"""Integration test for 'shuriken -t restat' with builddir."""

import os
import subprocess
import tempfile
import time
import unittest

SHURIKEN_PATH = os.path.abspath("./shuriken")


class RestatBuildDirTest(unittest.TestCase):
    """Test that 'shuriken -t restat' respects builddir."""

    def setUp(self):
        """Create a temporary directory for the test."""
        self.test_dir = tempfile.mkdtemp(prefix="shuriken_restat_test_")
        self.original_dir = os.getcwd()
        os.chdir(self.test_dir)

    def tearDown(self):
        """Clean up the temporary directory."""
        os.chdir(self.original_dir)
        import shutil

        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_restat_with_builddir(self):
        """Test that shuriken -t restat updates mtime in builddir/.shuriken_log."""

        # Create a simple build.shuriken file with builddir
        build_shuriken = """
builddir = build

rule touch
  command = touch $out
  description = Creating $out

build output.txt: touch
"""
        with open("build.shuriken", "w") as f:
            f.write(build_shuriken)

        # Run shuriken to build the output
        result = subprocess.run([SHURIKEN_PATH], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f"Initial build failed: {result.stderr}")
        self.assertTrue(os.path.exists("output.txt"), "output.txt was not created")
        self.assertTrue(
            os.path.exists("build/.shuriken_log"), "build/.shuriken_log was not created"
        )

        # Read the original .shuriken_log to get the initial mtime
        with open("build/.shuriken_log", "r") as f:
            log_lines = f.readlines()

        # Find the entry for output.txt
        output_entry = ""
        for line in log_lines:
            if "output.txt" in line:
                output_entry = line.strip()
                break

        self.assertNotEqual(
            output_entry, "", "output.txt not found in build/.shuriken_log"
        )

        # Parse the log entry: start_time\tend_time\tmtime\toutput\tcommand_hash
        parts = output_entry.split("\t")
        self.assertEqual(len(parts), 5, f"Unexpected log format: {output_entry}")
        original_mtime = int(parts[2])

        # Wait a bit to ensure different mtime
        time.sleep(0.01)

        # Touch the output file to update its mtime using explicit time
        current_time = time.time() + 2  # Add 2 seconds to ensure different mtime
        os.utime("output.txt", (current_time, current_time))

        # Get the new actual file mtime
        new_file_mtime = int(
            os.path.getmtime("output.txt") * 1000000000
        )  # Convert to nanoseconds
        self.assertGreater(
            new_file_mtime,
            original_mtime,
            f"File mtime should have increased: {new_file_mtime} vs {original_mtime}",
        )

        # Run shuriken -t restat
        result = subprocess.run(
            [SHURIKEN_PATH, "-t", "restat", "--builddir=build"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            result.returncode, 0, f"shuriken -t restat failed: {result.stderr}"
        )

        # Read the updated .shuriken_log
        with open("build/.shuriken_log", "r") as f:
            updated_log_lines = f.readlines()

        # Find the updated entry for output.txt
        updated_entry = ""
        for line in updated_log_lines:
            if "output.txt" in line:
                updated_entry = line.strip()
                break

        self.assertNotEqual(
            updated_entry, "", "output.txt not found in updated build/.shuriken_log"
        )

        # Parse the updated log entry
        updated_parts = updated_entry.split("\t")
        self.assertEqual(
            len(updated_parts), 5, f"Unexpected updated log format: {updated_entry}"
        )
        updated_mtime = int(updated_parts[2])

        # Verify that the mtime was updated in the log
        self.assertGreater(
            updated_mtime,
            original_mtime,
            f"mtime in build/.shuriken_log should have been updated. "
            f"Original: {original_mtime}, Updated: {updated_mtime}",
        )
