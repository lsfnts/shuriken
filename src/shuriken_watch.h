// Shuriken: Continuous daemon-free resident Watch Mode (--watch).
// Blocks efficiently on OS-native directory change notifications
// (ReadDirectoryChangesW on Windows, inotify on Linux, stat fallback elsewhere),
// debounces rapid bursts of edits, and filters out internal build logs.

#ifndef SHURIKEN_WATCH_H_
#define SHURIKEN_WATCH_H_

#include <string>

namespace shuriken {

/// Wait until at least one non-build-artifact file changes under `root_dir`,
/// then wait `debounce_ms` to coalesce rapid multi-file saves.
/// Returns true if a change was detected, false if interrupted or failed.
bool WaitForFilesystemChange(const std::string& root_dir,
                             int debounce_ms,
                             std::string* changed_hint,
                             std::string* err);

/// Returns true if `filename` is a Shuriken/Ninja internal log or temp file
/// that should not re-trigger watch mode.
bool IsIgnoredWatchPath(const std::string& path) noexcept;

}  // namespace shuriken

#endif  // SHURIKEN_WATCH_H_
