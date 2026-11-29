// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "publication/AtomicPublication.h"

#include <cerrno>
#include <stdexcept>
#include <string>
#include <system_error>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#elif defined(__unix__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace cugeo_proj_usd::detail
{
namespace
{

#if defined(_WIN32)
void flushWindowsPath(const std::filesystem::path& path, bool directory)
{
    const DWORD flags = directory ? FILE_FLAG_BACKUP_SEMANTICS : FILE_ATTRIBUTE_NORMAL;
    HANDLE handle = ::CreateFileW(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        flags,
        nullptr
    );
    if (handle == INVALID_HANDLE_VALUE)
    {
        throw std::system_error(
            static_cast<int>(::GetLastError()),
            std::system_category(),
            "could not open publication path for durability"
        );
    }
    if (!::FlushFileBuffers(handle))
    {
        const DWORD error = ::GetLastError();
        ::CloseHandle(handle);
        throw std::system_error(
            static_cast<int>(error),
            std::system_category(),
            "could not flush publication path for durability"
        );
    }
    if (!::CloseHandle(handle))
    {
        throw std::system_error(
            static_cast<int>(::GetLastError()),
            std::system_category(),
            "could not close durable publication path"
        );
    }
}
#elif defined(__unix__)
void flushPosixPath(const std::filesystem::path& path, bool directory)
{
    int flags = O_RDONLY;
#if defined(O_CLOEXEC)
    flags |= O_CLOEXEC;
#endif
#if defined(O_DIRECTORY)
    if (directory)
    {
        flags |= O_DIRECTORY;
    }
#else
    if (directory)
    {
        throw std::runtime_error(
            "directory durability is unsupported by this POSIX platform"
        );
    }
#endif
    const int descriptor = ::open(path.c_str(), flags);
    if (descriptor < 0)
    {
        throw std::system_error(
            errno,
            std::generic_category(),
            "could not open publication path for durability: " + path.string()
        );
    }
    while (::fsync(descriptor) != 0)
    {
        if (errno == EINTR)
        {
            continue;
        }
        const int error = errno;
        ::close(descriptor);
        throw std::system_error(
            error,
            std::generic_category(),
            "could not flush publication path for durability: " + path.string()
        );
    }
    if (::close(descriptor) != 0)
    {
        throw std::system_error(
            errno,
            std::generic_category(),
            "could not close durable publication path: " + path.string()
        );
    }
}
#endif

void flushPath(const std::filesystem::path& path, bool directory)
{
#if defined(_WIN32)
    flushWindowsPath(path, directory);
#elif defined(__unix__)
    flushPosixPath(path, directory);
#else
    (void)path;
    (void)directory;
    throw std::runtime_error(
        "data-and-directory publication durability is unsupported on this platform"
    );
#endif
}

} // namespace

void validatePublicationDurability(PublicationDurability policy)
{
    switch (policy)
    {
        case PublicationDurability::none:
        case PublicationDurability::dataAndDirectory:
            return;
    }
    throw std::invalid_argument("unknown publication durability policy");
}

void makeFileDataDurable(const std::filesystem::path& path)
{
    if (!std::filesystem::is_regular_file(path))
    {
        throw std::invalid_argument(
            "durable publication requires an existing regular file: " + path.string()
        );
    }
    flushPath(path, false);
}

void makeDirectoryDurable(const std::filesystem::path& path)
{
    if (!std::filesystem::is_directory(path))
    {
        throw std::invalid_argument(
            "durable publication requires an existing directory: " + path.string()
        );
    }
    flushPath(path, true);
}

void makePublishedFileDurable(const std::filesystem::path& path)
{
    makeFileDataDurable(path);
    makeDirectoryDurable(path.parent_path());
}

} // namespace cugeo_proj_usd::detail
