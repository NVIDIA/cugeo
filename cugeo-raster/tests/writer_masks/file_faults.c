// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#define fsync writer_file_fault_fsync
#include "../../src/tiff/writer_session/file_faults.c"
#undef fsync
#include <sys/wait.h>

int fsync(int fd) {
  const int result = writer_file_fault_fsync(fd);
  if (result || !applies(fd, "mask-verify")) return result;
  char source[96];
  const int length = snprintf(source, sizeof(source), "/proc/%ld/fd/%d", (long)getpid(), fd);
  const char *python = getenv("CUGEO_GDAL_REFERENCE_PYTHON");
  const char *script = getenv("CUGEO_MASK_CORRUPT_SCRIPT");
  const char *trigger = getenv("CUGEO_WRITER_TRIGGER");
  if (length < 0 || (size_t)length >= sizeof(source) || !python || !script || !trigger) {
    errno = EINVAL; return -1;
  }
  const pid_t child = fork();
  if (child == 0) {
    unsetenv("LD_PRELOAD");
    unsetenv("CUGEO_WRITER_FAULT");
    execlp("uv", "uv", "run", "--offline", "--no-project", "--python", python,
           "python", script, source, trigger, (char *)NULL);
    _exit(127);
  }
  int status = 0;
  if (child < 0 || waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status)) {
    errno = EIO; return -1;
  }
  return 0;
}

int renameat(int source_directory, const char *source, int target_directory, const char *target) {
  static int (*real)(int, const char *, int, const char *);
  if (!real) real = dlsym(RTLD_NEXT, "renameat");
  const char *fault = getenv("CUGEO_WRITER_FAULT");
  const char *trigger = getenv("CUGEO_WRITER_TRIGGER");
  if (fault && !strcmp(fault, "publish") && trigger && !access(trigger, F_OK) &&
      strstr(source, ".cugeo-raster-")) {
    int witness = open(trigger, O_WRONLY | O_TRUNC);
    if (witness < 0) return -1;
    const ssize_t written = write(witness, "rename-refused", 14);
    close(witness);
    if (written != 14) { errno = EIO; return -1; }
    errno = EIO;
    return -1;
  }
  return real(source_directory, source, target_directory, target);
}
