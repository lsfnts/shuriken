// Shuriken: Continuous daemon-free resident Watch Mode (--watch).

#include "shuriken_watch.h"

#include <chrono>
#include <cstring>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <errno.h>
#include <stdint.h>
#include <sys/inotify.h>
#include <unistd.h>

#include <filesystem>
#endif

namespace shuriken {

bool IsIgnoredWatchPath(const std::string& path) noexcept {
  auto ends_with = [&](const char* suffix) {
    size_t slen = std::strlen(suffix);
    return path.size() >= slen &&
           path.compare(path.size() - slen, slen, suffix) == 0;
  };
  if (ends_with(".ninja_log") || ends_with(".ninja_deps") ||
      ends_with(".shuriken_log") || ends_with(".shuriken_deps") ||
      ends_with(".shuriken_digest") || ends_with(".shuriken_graph") ||
      ends_with(".tmp")) {
    return true;
  }
  // Ignore anything inside a ".git" directory, but not e.g. ".github".
  for (size_t start = 0; start <= path.size();) {
    size_t end = path.find_first_of("/\\", start);
    if (end == std::string::npos)
      end = path.size();
    if (path.compare(start, end - start, ".git") == 0)
      return true;
    start = end + 1;
  }
  return false;
}

bool WaitForFilesystemChange(const std::string& root_dir,
                             int debounce_ms,
                             std::string* changed_hint,
                             std::string* err) {
  if (debounce_ms < 10)
    debounce_ms = 10;

#ifdef _WIN32
  std::string dir = root_dir.empty() ? "." : root_dir;
  HANDLE hDir = CreateFileA(
      dir.c_str(),
      FILE_LIST_DIRECTORY,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      nullptr,
      OPEN_EXISTING,
      FILE_FLAG_BACKUP_SEMANTICS,
      nullptr);
  if (hDir == INVALID_HANDLE_VALUE) {
    if (err)
      *err = "CreateFileA failed for watch directory: " + dir;
    return false;
  }

  alignas(4) char buffer[16384];
  DWORD bytes_returned = 0;
  for (;;) {
    BOOL ok = ReadDirectoryChangesW(
        hDir,
        buffer,
        sizeof(buffer),
        TRUE,  // recursive
        FILE_NOTIFY_CHANGE_LAST_WRITE | FILE_NOTIFY_CHANGE_FILE_NAME |
            FILE_NOTIFY_CHANGE_SIZE,
        &bytes_returned,
        nullptr,
        nullptr);
    if (!ok) {
      CloseHandle(hDir);
      if (err)
        *err = "ReadDirectoryChangesW failed";
      return false;
    }

    // Nothing is returned if there were too many changes for the buffer.
    bool relevant = bytes_returned == 0;
    const char* ptr = buffer;
    while (!relevant) {
      const auto* info =
          reinterpret_cast<const FILE_NOTIFY_INFORMATION*>(ptr);
      int wlen = static_cast<int>(info->FileNameLength / sizeof(WCHAR));
      std::string utf8;
      if (wlen > 0) {
        int needed = WideCharToMultiByte(CP_UTF8, 0, info->FileName, wlen,
                                         nullptr, 0, nullptr, nullptr);
        if (needed > 0) {
          utf8.resize(static_cast<size_t>(needed));
          WideCharToMultiByte(CP_UTF8, 0, info->FileName, wlen,
                              utf8.data(), needed, nullptr, nullptr);
        }
      }
      if (!utf8.empty() && !IsIgnoredWatchPath(utf8)) {
        relevant = true;
        if (changed_hint)
          *changed_hint = utf8;
        break;
      }
      if (info->NextEntryOffset == 0)
        break;
      ptr += info->NextEntryOffset;
    }

    if (relevant) {
      CloseHandle(hDir);
      std::this_thread::sleep_for(std::chrono::milliseconds(debounce_ms));
      return true;
    }
  }
#elif defined(__linux__)
  int fd = inotify_init();
  if (fd < 0) {
    if (err) *err = "inotify_init failed";
    return false;
  }
  std::string dir = root_dir.empty() ? "." : root_dir;
  const uint32_t mask = IN_CLOSE_WRITE | IN_MOVED_TO | IN_CREATE | IN_DELETE;
  if (inotify_add_watch(fd, dir.c_str(), mask) < 0) {
    close(fd);
    if (err) *err = "inotify_add_watch failed";
    return false;
  }
  // inotify is not recursive, so add every subdirectory.
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::recursive_directory_iterator it(
      dir, fs::directory_options::skip_permission_denied, ec);
  for (; !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
    std::error_code type_ec;
    if (!it->is_directory(type_ec) || it->is_symlink(type_ec))
      continue;
    if (it->path().filename() == ".git") {
      it.disable_recursion_pending();
      continue;
    }
    if (inotify_add_watch(fd, it->path().c_str(), mask) < 0 &&
        errno == ENOSPC) {
      close(fd);
      if (err) *err = "too many directories; raise fs.inotify.max_user_watches";
      return false;
    }
  }
  alignas(struct inotify_event) char buf[4096];
  for (;;) {
    ssize_t n = read(fd, buf, sizeof(buf));
    if (n <= 0) {
      close(fd);
      return false;
    }
    ssize_t off = 0;
    while (off < n) {
      const auto* ev = reinterpret_cast<const struct inotify_event*>(buf + off);
      std::string name = (ev->len > 0) ? std::string(ev->name) : std::string();
      if (!name.empty() && !IsIgnoredWatchPath(name)) {
        if (changed_hint) *changed_hint = name;
        close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(debounce_ms));
        return true;
      }
      off += static_cast<ssize_t>(sizeof(struct inotify_event) + ev->len);
    }
  }
#else
  (void)root_dir;
  (void)changed_hint;
  (void)err;
  std::this_thread::sleep_for(std::chrono::milliseconds(debounce_ms));
  return true;
#endif
}

}  // namespace shuriken
