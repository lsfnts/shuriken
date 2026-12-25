// Copyright 2011 Google Inc. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "disk_interface.h"

#include <algorithm>

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#ifdef _WIN32
#include <direct.h>  // _mkdir
#include <windows.h>

#include <atomic>
#include <sstream>
#include <thread>
#else
#include <unistd.h>
#endif

#include <atomic>
#include <mutex>
#include <thread>

#include "metrics.h"
#include "shuriken_scheduler.h"
#include "simd_bytes.h"
#include "util.h"

using namespace std;

namespace {

string DirName(const string& path) {
#ifdef _WIN32
  static const char kPathSeparators[] = "\\/";
#else
  static const char kPathSeparators[] = "/";
#endif
  static const char* const kEnd = kPathSeparators + sizeof(kPathSeparators) - 1;

  string::size_type slash_pos = path.find_last_of(kPathSeparators);
  if (slash_pos == string::npos)
    return string();  // Nothing to do.
  while (slash_pos > 0 &&
         std::find(kPathSeparators, kEnd, path[slash_pos - 1]) != kEnd)
    --slash_pos;
  return path.substr(0, slash_pos);
}

int MakeDir(const string& path) {
#ifdef _WIN32
  return _mkdir(path.c_str());
#else
  return mkdir(path.c_str(), 0777);
#endif
}

#ifdef _WIN32
TimeStamp TimeStampFromFileTime(const FILETIME& filetime) {
  // FILETIME is in 100-nanosecond increments since the Windows epoch.
  // We don't much care about epoch correctness but we do want the
  // resulting value to fit in a 64-bit integer.
  uint64_t mtime = ((uint64_t)filetime.dwHighDateTime << 32) |
    ((uint64_t)filetime.dwLowDateTime);
  // 1600 epoch -> 2000 epoch (subtract 400 years).
  return (TimeStamp)mtime - 12622770400LL * (1000000000LL / 100);
}

TimeStamp StatSingleFile(const string& path, string* err) {
  WIN32_FILE_ATTRIBUTE_DATA attrs;
  if (!GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &attrs)) {
    DWORD win_err = GetLastError();
    if (win_err == ERROR_FILE_NOT_FOUND || win_err == ERROR_PATH_NOT_FOUND)
      return 0;
    *err = "GetFileAttributesEx(" + path + "): " + GetLastErrorString();
    return -1;
  }

  if (attrs.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
    HANDLE hFile = CreateFileA(path.c_str(), 0, 0, 0, OPEN_EXISTING,
                               FILE_FLAG_BACKUP_SEMANTICS, 0);
    if (hFile == INVALID_HANDLE_VALUE) {
      DWORD win_err = GetLastError();
      if (win_err == ERROR_FILE_NOT_FOUND || win_err == ERROR_PATH_NOT_FOUND)
        return 0;
      *err = "CreateFileA(" + path + "): " + GetLastErrorString();
      CloseHandle(hFile);
      return -1;
    }

    CHAR pathBuf[MAX_PATH];
    if (GetFinalPathNameByHandleA(hFile, pathBuf, MAX_PATH,
                                  FILE_NAME_NORMALIZED) == 0) {
      DWORD win_err = GetLastError();
      if (win_err == ERROR_FILE_NOT_FOUND || win_err == ERROR_PATH_NOT_FOUND)
        return 0;
      *err = "GetFinalPathNameByHandleA(" + path + "): " + GetLastErrorString();
      CloseHandle(hFile);
      return -1;
    }
    CloseHandle(hFile);
    return StatSingleFile(pathBuf, err);
  }

  return TimeStampFromFileTime(attrs.ftLastWriteTime);
}

bool IsWindows7OrLater() {
  OSVERSIONINFOEX version_info =
      { sizeof(OSVERSIONINFOEX), 6, 1, 0, 0, {0}, 0, 0, 0, 0, 0};
  DWORDLONG comparison = 0;
  VER_SET_CONDITION(comparison, VER_MAJORVERSION, VER_GREATER_EQUAL);
  VER_SET_CONDITION(comparison, VER_MINORVERSION, VER_GREATER_EQUAL);
  return VerifyVersionInfo(
      &version_info, VER_MAJORVERSION | VER_MINORVERSION, comparison);
}

/// Convert to lower case, the way both keys of the stat cache are stored.
/// Unlike ::tolower() this doesn't look at the locale, which shuriken never sets.
void ToLowerAscii(string* s) {
  SimdBytes::Get().to_lower_ascii(&(*s)[0], s->size());
}

/// Split \a path into the directory to list and the lower case name in it.
void SplitForStatCache(const string& path, string* dir, string* base) {
  *dir = DirName(path);
  base->assign(path, dir->empty() ? 0 : dir->size() + 1, string::npos);
  if (*base == "..") {
    // StatAllFilesInDir does not report any information for base = "..".
    *base = ".";
    *dir = path;
  }
  ToLowerAscii(base);
}

bool StatAllFilesInDir(const string& dir,
                       StatCacheMap<TimeStamp>* stamps, string* err) {
  // FindExInfoBasic + FIND_FIRST_EX_LARGE_FETCH: cuts Win32 kernel roundtrips
  // by 4-8x on large source/object directories.
  static bool can_use_basic_info = IsWindows7OrLater();
  const FINDEX_INFO_LEVELS kFindExInfoBasic =
      static_cast<FINDEX_INFO_LEVELS>(1);
  const DWORD kLargeFetch = 2;  // FIND_FIRST_EX_LARGE_FETCH
  FINDEX_INFO_LEVELS level =
      can_use_basic_info ? kFindExInfoBasic : FindExInfoStandard;
  DWORD flags = can_use_basic_info ? kLargeFetch : 0;
  WIN32_FIND_DATAA ffd;
  HANDLE find_handle = FindFirstFileExA((dir + "\\*").c_str(), level, &ffd,
                                        FindExSearchNameMatch, NULL, flags);

  if (find_handle == INVALID_HANDLE_VALUE) {
    DWORD win_err = GetLastError();
    if (win_err == ERROR_FILE_NOT_FOUND || win_err == ERROR_PATH_NOT_FOUND ||
        win_err == ERROR_DIRECTORY)
      return true;
    *err = "FindFirstFileExA(" + dir + "): " + GetLastErrorString();
    return false;
  }
  stamps->reserve(64);
  do {
    size_t namelen = strlen(ffd.cFileName);
    if (namelen == 2 && ffd.cFileName[0] == '.' && ffd.cFileName[1] == '.') {
      // Seems to just copy the timestamp for ".." from ".", which is wrong.
      // This is the case at least on NTFS under Windows 7.
      continue;
    }

    string lowername(ffd.cFileName, namelen);
    ToLowerAscii(&lowername);

    if (ffd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
      // File is a symlink, stat the linked file.
      stamps->emplace(std::move(lowername),
                      StatSingleFile(dir + "\\" + ffd.cFileName, err));
    } else {
      stamps->emplace(std::move(lowername),
                      TimeStampFromFileTime(ffd.ftLastWriteTime));
    }

  } while (FindNextFileA(find_handle, &ffd));
  FindClose(find_handle);
  return true;
}
#endif  // _WIN32

}  // namespace

// DiskInterface ---------------------------------------------------------------

bool DiskInterface::MakeDirs(const string& path) {
  string dir = DirName(path);
  if (dir.empty())
    return true;  // Reached root; assume it's there.
  string err;
  TimeStamp mtime = Stat(dir, &err);
  if (mtime < 0) {
    Error("%s", err.c_str());
    return false;
  }
  if (mtime > 0)
    return true;  // Exists already; we're done.

  // Directory doesn't exist.  Try creating its parent first.
  bool success = MakeDirs(dir);
  if (!success)
    return false;
  return MakeDir(dir);
}

// RealDiskInterface -----------------------------------------------------------
RealDiskInterface::RealDiskInterface()
#ifdef _WIN32
: use_cache_(false), long_paths_enabled_(false) {
  // Probe ntdll.dll for RtlAreLongPathsEnabled, and call it if it exists.
  HINSTANCE ntdll_lib = ::GetModuleHandleW(L"ntdll");
  if (ntdll_lib) {
    typedef BOOLEAN(WINAPI FunctionType)();
    auto* func_ptr = FunctionCast<FunctionType*>(
        ::GetProcAddress(ntdll_lib, "RtlAreLongPathsEnabled"));
    if (func_ptr) {
      long_paths_enabled_ = (*func_ptr)();
    }
  }
}
#else
{}
#endif

TimeStamp RealDiskInterface::Stat(const string& path, string* err) const {
  METRIC_RECORD("node stat");
#ifdef _WIN32
  // MSDN: "Naming Files, Paths, and Namespaces"
  // http://msdn.microsoft.com/en-us/library/windows/desktop/aa365247(v=vs.85).aspx
  if (!path.empty() && !AreLongPathsEnabled() && path[0] != '\\' &&
      path.size() > MAX_PATH) {
    ostringstream err_stream;
    err_stream << "Stat(" << path << "): Filename longer than " << MAX_PATH
               << " characters";
    *err = err_stream.str();
    return -1;
  }
  if (!use_cache_)
    return StatSingleFile(path, err);

  // Nearly all calls are for a directory that PrefetchStatCache() has listed.
  // Look those up in one lower case copy of the path.
  char lower[MAX_PATH + 1];
  if (path.size() <= MAX_PATH) {
    memcpy(lower, path.data(), path.size());
    SimdBytes::Get().to_lower_ascii(lower, path.size());
    const string_view name(lower, path.size());
    const size_t slash = name.find_last_of("\\/");
    if (slash != string_view::npos && slash > 0 && name[slash - 1] != '/' &&
        name[slash - 1] != '\\' && name.substr(slash + 1) != "..") {
      std::shared_lock<std::shared_mutex> rlock(cache_mu_);
      auto listed = cache_.find(name.substr(0, slash));
      if (listed != cache_.end()) {
        auto file = listed->second.find(name.substr(slash + 1));
        return file != listed->second.end() ? file->second : 0;
      }
    }
  }

  string dir, base;
  SplitForStatCache(path, &dir, &base);
  string dir_lowercase = dir;
  ToLowerAscii(&dir_lowercase);

  {
    std::shared_lock<std::shared_mutex> rlock(cache_mu_);
    auto ci = cache_.find(dir_lowercase);
    if (ci != cache_.end()) {
      auto di = ci->second.find(base);
      return di != ci->second.end() ? di->second : 0;
    }
  }

  DirCache local_dir;
  if (!StatAllFilesInDir(dir.empty() ? "." : dir, &local_dir, err)) {
    return -1;
  }
  TimeStamp result = 0;
  auto di = local_dir.find(base);
  if (di != local_dir.end())
    result = di->second;

  {
    std::unique_lock<std::shared_mutex> wlock(cache_mu_);
    cache_.emplace(std::move(dir_lowercase), std::move(local_dir));
  }
  return result;
#else
#ifdef __USE_LARGEFILE64
  struct stat64 st;
  if (stat64(path.c_str(), &st) < 0) {
#else
  struct stat st;
  if (stat(path.c_str(), &st) < 0) {
#endif
    if (errno == ENOENT || errno == ENOTDIR)
      return 0;
    *err = "stat(" + path + "): " + strerror(errno);
    return -1;
  }
  // Some users (Flatpak) set mtime to 0, this should be harmless
  // and avoids conflicting with our return value of 0 meaning
  // that it doesn't exist.
  if (st.st_mtime == 0)
    return 1;
#if defined(_AIX)
  return (int64_t)st.st_mtime * 1000000000LL + st.st_mtime_n;
#elif defined(__APPLE__)
  return ((int64_t)st.st_mtimespec.tv_sec * 1000000000LL +
          st.st_mtimespec.tv_nsec);
#elif defined(st_mtime) // A macro, so we're likely on modern POSIX.
  return (int64_t)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
#else
  return (int64_t)st.st_mtime * 1000000000LL + st.st_mtimensec;
#endif
#endif
}

bool RealDiskInterface::WriteFile(const string& path, const string& contents,
                                  bool crlf_on_windows) {
  FILE* fp = fopen(path.c_str(),
#ifdef _WIN32
                   crlf_on_windows ? "w" : "wb");
#else
                   "wb");
  (void)crlf_on_windows;
#endif
  if (fp == NULL) {
    Error("WriteFile(%s): Unable to create file. %s",
          path.c_str(), strerror(errno));
    return false;
  }

  if (fwrite(contents.data(), 1, contents.length(), fp) < contents.length())  {
    Error("WriteFile(%s): Unable to write to the file. %s",
          path.c_str(), strerror(errno));
    fclose(fp);
    return false;
  }

  if (fclose(fp) == EOF) {
    Error("WriteFile(%s): Unable to close the file. %s",
          path.c_str(), strerror(errno));
    return false;
  }

  return true;
}

bool RealDiskInterface::MakeDir(const string& path) {
  if (::MakeDir(path) < 0) {
    if (errno == EEXIST) {
      return true;
    }
    Error("mkdir(%s): %s", path.c_str(), strerror(errno));
    return false;
  }
  return true;
}

FileReader::Status RealDiskInterface::ReadFile(const string& path,
                                               string* contents,
                                               string* err) {
  switch (::ReadFile(path, contents, err)) {
  case 0:       return Okay;
  case -ENOENT: return NotFound;
  default:      return OtherError;
  }
}

int RealDiskInterface::RemoveFile(const string& path) {
#ifdef _WIN32
  DWORD attributes = GetFileAttributesA(path.c_str());
  if (attributes == INVALID_FILE_ATTRIBUTES) {
    DWORD win_err = GetLastError();
    if (win_err == ERROR_FILE_NOT_FOUND || win_err == ERROR_PATH_NOT_FOUND) {
      return 1;
    }
  } else if (attributes & FILE_ATTRIBUTE_READONLY) {
    // On non-Windows systems, remove() will happily delete read-only files.
    // On Windows Shuriken should behave the same:
    //   https://github.com/ninja-build/ninja/issues/1886
    // Skip error checking.  If this fails, accept whatever happens below.
    SetFileAttributesA(path.c_str(), attributes & ~FILE_ATTRIBUTE_READONLY);
  }
  if (attributes & FILE_ATTRIBUTE_DIRECTORY) {
    // remove() deletes both files and directories. On Windows we have to
    // select the correct function (DeleteFile will yield Permission Denied when
    // used on a directory)
    // This fixes the behavior of shuriken -t clean in some cases
    // https://github.com/ninja-build/ninja/issues/828
    if (!RemoveDirectoryA(path.c_str())) {
      DWORD win_err = GetLastError();
      if (win_err == ERROR_FILE_NOT_FOUND || win_err == ERROR_PATH_NOT_FOUND) {
        return 1;
      }
      // Report remove(), not RemoveDirectory(), for cross-platform consistency.
      Error("remove(%s): %s", path.c_str(), GetLastErrorString().c_str());
      return -1;
    }
  } else {
    if (!DeleteFileA(path.c_str())) {
      DWORD win_err = GetLastError();
      if (win_err == ERROR_FILE_NOT_FOUND || win_err == ERROR_PATH_NOT_FOUND) {
        return 1;
      }
      // Report as remove(), not DeleteFile(), for cross-platform consistency.
      Error("remove(%s): %s", path.c_str(), GetLastErrorString().c_str());
      return -1;
    }
  }
#else
  if (remove(path.c_str()) < 0) {
    switch (errno) {
      case ENOENT:
        return 1;
      default:
        Error("remove(%s): %s", path.c_str(), strerror(errno));
        return -1;
    }
  }
#endif
  return 0;
}

bool RealDiskInterface::StatBatch(const std::vector<std::string>& paths,
                                  std::vector<TimeStamp>* mtimes,
                                  std::string* err) const {
  METRIC_RECORD("node stat batch");
  const size_t n = paths.size();
  mtimes->assign(n, 0);
  if (n == 0)
    return true;

  const size_t threads = shuriken::AdaptiveThreadCount(n, 64, 64);
  if (threads <= 1) {
    return DiskInterface::StatBatch(paths, mtimes, err);
  }

#ifdef _WIN32
  if (use_cache_) {
    // Phase 1: Collect unique uncached directories to enumerate in parallel.
    emhash8::HashMap<std::string, std::string> unique_dirs;
    unique_dirs.reserve(static_cast<uint32_t>(n / 4 + 16));
    std::vector<std::pair<std::string, std::string>> to_scan;
    {
      std::shared_lock<std::shared_mutex> rlock(cache_mu_);
      for (const auto& p : paths) {
        string dir = DirName(p);
        string base(p.substr(dir.size() ? dir.size() + 1 : 0));
        if (base == "..") {
          dir = p;
        }
        string dir_low = dir;
        ToLowerAscii(&dir_low);
        if (cache_.find(dir_low) == cache_.end() &&
            unique_dirs.find(dir_low) == unique_dirs.end()) {
          unique_dirs.emplace(dir_low, dir);
          to_scan.emplace_back(std::move(dir_low), std::move(dir));
        }
      }
    }

    // Phase 2: Parallel FindFirstFileExA across all uncached directories.
    const size_t dir_count = to_scan.size();
    if (dir_count > 0) {
      const size_t dir_threads = shuriken::AdaptiveThreadCount(dir_count, 4, 2);
      std::vector<DirCache> scanned(dir_count);
      std::atomic<size_t> next_idx{0};
      std::atomic<bool> failed{false};
      std::mutex err_mu;
      std::string first_err;

      auto worker = [&]() {
        for (;;) {
          size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
          if (idx >= dir_count || failed.load(std::memory_order_relaxed))
            break;
          std::string local_err;
          const std::string& d = to_scan[idx].second;
          if (!StatAllFilesInDir(d.empty() ? "." : d, &scanned[idx], &local_err)) {
            if (!failed.exchange(true)) {
              std::lock_guard<std::mutex> lk(err_mu);
              first_err = std::move(local_err);
            }
            break;
          }
        }
      };

      if (dir_threads <= 1) {
        worker();
      } else {
        std::vector<std::thread> pool;
        pool.reserve(dir_threads);
        for (size_t t = 0; t < dir_threads; ++t)
          pool.emplace_back(worker);
        for (auto& th : pool)
          th.join();
      }

      if (failed.load()) {
        if (err)
          *err = first_err;
        return false;
      }

      std::unique_lock<std::shared_mutex> wlock(cache_mu_);
      for (size_t i = 0; i < dir_count; ++i) {
        cache_.emplace(std::move(to_scan[i].first), std::move(scanned[i]));
      }
    }

    // Phase 3: Lock-free read resolution from populated flat cache.
    std::shared_lock<std::shared_mutex> rlock(cache_mu_);
    for (size_t i = 0; i < n; ++i) {
      const std::string& p = paths[i];
      if (!p.empty() && !AreLongPathsEnabled() && p[0] != '\\' &&
          p.size() > MAX_PATH) {
        if (err)
          *err = "Stat(" + p + "): Filename longer than MAX_PATH";
        return false;
      }
      string dir_low, base;
      SplitForStatCache(p, &dir_low, &base);
      ToLowerAscii(&dir_low);
      auto ci = cache_.find(dir_low);
      if (ci != cache_.end()) {
        auto di = ci->second.find(base);
        (*mtimes)[i] = (di != ci->second.end()) ? di->second : 0;
      } else {
        (*mtimes)[i] = 0;
      }
    }
    return true;
  }
#endif

  // Parallel direct Stat() (POSIX or Windows with statcache disabled).
  std::atomic<size_t> next_idx{0};
  std::atomic<bool> failed{false};
  std::mutex err_mu;
  std::string first_err;

  auto worker = [&]() {
    for (;;) {
      size_t start = next_idx.fetch_add(32, std::memory_order_relaxed);
      if (start >= n || failed.load(std::memory_order_relaxed))
        break;
      size_t end = std::min(start + 32, n);
      for (size_t i = start; i < end; ++i) {
        std::string local_err;
        TimeStamp mt = Stat(paths[i], &local_err);
        if (mt == -1) {
          if (!failed.exchange(true)) {
            std::lock_guard<std::mutex> lk(err_mu);
            first_err = std::move(local_err);
          }
          return;
        }
        (*mtimes)[i] = mt;
      }
    }
  };

  std::vector<std::thread> pool;
  pool.reserve(threads);
  for (size_t t = 0; t < threads; ++t)
    pool.emplace_back(worker);
  for (auto& th : pool)
    th.join();

  if (failed.load()) {
    if (err)
      *err = first_err;
    return false;
  }
  return true;
}

void RealDiskInterface::AllowStatCache(bool allow) {
#ifdef _WIN32
  std::unique_lock<std::shared_mutex> wlock(cache_mu_);
  use_cache_ = allow;
  if (!use_cache_)
    cache_.clear();
#endif
}

void RealDiskInterface::PrefetchStatCache(const vector<const string*>& paths) {
#ifdef _WIN32
  if (!use_cache_)
    return;
  std::unique_lock<std::shared_mutex> wlock(cache_mu_);

  struct Job {
    string dir;
    DirCache* result;
    bool ok;
  };
  vector<Job> jobs;
  string dir, base;
  for (const string* path : paths) {
    if (!AreLongPathsEnabled() && path->size() > MAX_PATH)
      continue;  // Stat() reports this one.
    SplitForStatCache(*path, &dir, &base);
    string key = dir;
    ToLowerAscii(&key);
    auto added = cache_.emplace(std::move(key), DirCache());
    if (added.second)
      jobs.push_back(Job{ dir, &added.first->second, false });
  }

  // Listing directories is mostly time spent in the kernel, and scales well
  // to a few threads.
  std::atomic<size_t> next(0);
  auto work = [&]() {
    for (size_t i; (i = next++) < jobs.size();) {
      string err;
      jobs[i].ok = StatAllFilesInDir(jobs[i].dir.empty() ? "." : jobs[i].dir,
                                     jobs[i].result, &err);
    }
  };
  size_t thread_count = std::min<size_t>(
      { 8, std::thread::hardware_concurrency(), jobs.size() / 16 });
  vector<std::thread> threads;
  for (size_t i = 1; i < thread_count; ++i)
    threads.emplace_back(work);
  work();
  for (std::thread& thread : threads)
    thread.join();

  // Forget about failures, so that Stat() tries again and reports them.
  for (Job& job : jobs) {
    if (!job.ok) {
      ToLowerAscii(&job.dir);
      cache_.erase(job.dir);
    }
  }
#else
  (void)paths;
#endif
}

#ifdef _WIN32
bool RealDiskInterface::AreLongPathsEnabled(void) const {
  return long_paths_enabled_;
}
#endif
