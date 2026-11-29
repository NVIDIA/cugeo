#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# run_compute_sanitizer.sh [WAIVER... --] SANITIZER [ARGUMENT]...
#
# Runs `SANITIZER ARGUMENT...` (compute-sanitizer and its arguments), passes
# its output through, and decides the result from its exit status and its
# diagnostic lines, the lines that start "=========". The summary is the one
# diagnostic line `========= ERROR SUMMARY: N error(s)` or
# `========= RACECHECK SUMMARY: H hazard(s) displayed (N error(s),
# W warning(s))`.
#
# - Clean: status 0, and every diagnostic line is a benign line listed below
#   or one summary that counts no hazard, error or warning. Exit 0.
# - Attach failure: status equal to the --error-exitcode argument (0 without
#   one), N >= 1 lines `========= Error: Device not supported. ...`, and
#   every other diagnostic line is a benign line, an error separator or one
#   summary that counts N errors (and N hazards) and no warning. Such a run
#   checked nothing. The first is repeated once, after a line that starts
#   "SANITIZER ATTACH RETRY:" and a wait of CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY
#   seconds (default 10) for the processes that held the memory to finish; a
#   second prints a line that starts "SANITIZER ATTACH FAILURE:" and exits 75.
# - Anything else keeps the run's nonzero status, or exits 76 after a line
#   that starts "SANITIZER RESULT UNRECOGNIZED:" when the status is 0: a
#   finding, a warning, any other diagnostic, a signal or crash, and missing,
#   repeated or unrecognized summaries. A nonzero run whose summary counts
#   no error and that prints "========= Target application returned an
#   error" failed in the target alone; a line that starts
#   "SANITIZER TARGET FAILED:" names the target's exit status or, after
#   "========= Error: process didn't terminate successfully", the signal that
#   ended it, whose number the sanitizer exits with.
#
# A run that a signal ended, the target's or the sanitizer's own, leaves the
# host backtrace of every thread in its output, between the sanitizer's output
# and the verdict line. The run starts with the core size limit raised and
# dumps only what a backtrace needs, so the kernel writes a core file as
# /proc/sys/kernel/core_pattern (or the file named by
# CUGEO_GEOMETRY_CUDA_SANITIZER_CORE_PATTERN_FILE) names it: a plain file name, with
# no directory, in the working directory, which other processes may share. A
# core there that is newer than the run start is this run's only when its
# AT_EXECFN is the sanitizer, an executable in its install's
# ../compute-sanitizer/ directory, or one of its arguments (the target): cuda-gdb
# prints "thread apply all bt" of each such core, after a line that starts
# "SANITIZER BACKTRACE:" (which ends "(truncated: cuda-gdb timed out)" when
# cuda-gdb ran out of its 300 s), and the core is deleted. Any other core is
# left in place. Concurrent runs of the same executable in one directory can
# still take each other's core. When no backtrace could be taken, a line that
# starts "SANITIZER BACKTRACE UNAVAILABLE:" names why: a signal that dumps no
# core, a core size limit of 0, a core_pattern that is empty or unreadable,
# pipes the core to a program or names a directory (where other processes'
# cores may lie; the runner then reads and deletes nothing), a core of another
# executable, a core cuda-gdb cannot read (left in place), no core of the run
# found, no cuda-gdb (the core is left in place), or a cuda-gdb that printed no
# frame.
#
# WAIVER declares an external defect reproduced by a minimal program outside
# the repository: --external-defect DEFECT --exit-status STATUS
# [--exit-status STATUS]... --signature ERE [--signature ERE]... --
# A status among the declared ones, every output signature, no diagnostic
# outside the signatures, benign lines and summary, and one summary, of the
# --tool's kind (default memcheck), that counts exactly the reports the run
# printed, print a line beginning "SANITIZER EXTERNAL DEFECT WAIVED: DEFECT:"
# and exit 77. A report starts at a diagnostic line with text right after
# "========= " other than the banner, the leak-free summary, the summary and
# the two target-failure lines; a racecheck summary counts it as an error or
# a warning, and its hazards are their sum. A clean run exits
# 0. An attach failure is retried as above and never waived. Any
# other status 77 prints "SANITIZER EXIT 77 REMAPPED:" and exits 1.
#
# Exit 2, before anything runs, when CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY is set
# to anything but a non-negative integer, or WAIVER is malformed.
#
# Exit 70, after a line that starts "SANITIZER RUN UNRECORDED:" on stderr that
# names the sanitizer's status, when the output could not be both passed
# through and recorded. The recording lives in unlinked files, so no signal
# leaves it behind.
set -u

# usage MESSAGE: the exit for a malformed waiver.
usage() {
  echo "SANITIZER WAIVER INVALID: $1" >&2
  exit 2
}

defect=''
exit_statuses=''
signatures=''
if [ "${1-}" = --external-defect ]; then
  while [ "$#" -gt 0 ] && [ "$1" != -- ]; do
    [ "$#" -ge 2 ] && [ -n "$2" ] || usage "$1 needs a non-empty value"
    case $1 in
      --external-defect) [ -z "$defect" ] || usage "--external-defect given twice"; defect=$2 ;;
      --exit-status)
        case $2 in
          *[!0-9]* | 0*) usage "--exit-status $2 is not a status from 1 to 255" ;;
        esac
        [ "$2" -le 255 ] || usage "--exit-status $2 is not a status from 1 to 255"
        case " $exit_statuses " in
          *" $2 "*) usage "--exit-status $2 given twice" ;;
        esac
        exit_statuses="$exit_statuses $2"
        ;;
      --signature)
        signatures="$signatures$2
"
        ;;
      *) usage "unknown waiver option $1" ;;
    esac
    shift 2
  done
  [ "$#" -gt 0 ] || usage "no -- after the waiver"
  shift
  [ -n "$exit_statuses" ] && [ -n "$signatures" ] ||
    usage "--external-defect $defect needs --exit-status and --signature"
fi
if [ "$#" -lt 1 ]; then
  echo "SANITIZER RUN UNRECORDED: no sanitizer named" >&2
  exit 70
fi
sanitizer=$1
shift
attach_delay=${CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY-10}
case $attach_delay in
  '' | *[!0-9]*)
    echo "SANITIZER ATTACH DELAY INVALID: CUGEO_GEOMETRY_CUDA_SANITIZER_ATTACH_DELAY=$attach_delay is not a" \
      "non-negative integer number of seconds" >&2
    exit 2
    ;;
esac

# A core holds what a backtrace needs: anonymous private memory (the stacks) and the ELF headers.
ulimit -c unlimited 2>/dev/null || ulimit -c "$(ulimit -H -c)" 2>/dev/null
echo 0x11 >/proc/self/coredump_filter 2>/dev/null

attach_status=0
expect_status=false
tool=memcheck
expect_tool=false
for argument in "$@"; do
  if $expect_status; then
    attach_status=$argument
    expect_status=false
  fi
  if $expect_tool; then
    tool=$argument
    expect_tool=false
  fi
  case $argument in
    --error-exitcode) expect_status=true ;;
    --error-exitcode=*) attach_status=${argument#--error-exitcode=} ;;
    --tool) expect_tool=true ;;
    --tool=*) tool=${argument#--tool=} ;;
  esac
done

# Linux /dev/fd/N reopens the file from its start, unlinked or not.
log=$(mktemp "${TMPDIR:-/tmp}/run_compute_sanitizer.XXXXXX") || exit 70
# Descriptor 6 passes the output through to stdout; descriptor 7's file is older than every core of the run.
exec 3>"$log" 4>"$log.status" 5>"$log.tee" 6>&1 7>"$log.start" ||
  { rm -f "$log" "$log.status" "$log.tee" "$log.start"; exit 70; }
rm -f "$log" "$log.status" "$log.tee" "$log.start"
trap 'exit 130' INT
trap 'exit 143' TERM

run() {
  : >/dev/fd/4
  : >/dev/fd/5
  { "$sanitizer" "$@" 2>&1 3>&- 4>&- 5>&- 6>&- 7>&-; echo "$?" >/dev/fd/4; } |
    { tee /dev/fd/3 >&6 4>&- 5>&- 6>&- 7>&-; echo "$?" >/dev/fd/5; }
  status=$(cat /dev/fd/4)
  recorded=$(cat /dev/fd/5)
  if [ "$recorded" != 0 ] || [ -z "$status" ]; then
    echo "SANITIZER RUN UNRECORDED: tee exited ${recorded:-without a status};" \
      "$sanitizer exited ${status:-without a status}" >&2
    exit 70
  fi
}

# Diagnostic lines other than the summary that a clean or an attach-failure
# run may print, each as compute-sanitizer 2026.3.0 prints it:
BANNER='========= COMPUTE-SANITIZER'  # the first line of every run
# memcheck --leak-check full that found no leak:
NO_LEAK='========= LEAK SUMMARY: 0 bytes leaked in 0 allocations'
# Only in an attach failure: its error, and the line that ends a reported error.
ATTACH='========= Error: Device not supported. Please refer to the'
ATTACH="$ATTACH \"Supported Devices\" section of the sanitizer documentation"
SEPARATOR='========= '
CLEAN_ERROR='========= ERROR SUMMARY: 0 errors'
CLEAN_RACE='========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)'
# A target that exited nonzero, and one that a signal ended:
TARGET_FAILED='========= Target application returned an error'
TARGET_SIGNALED="========= Error: process didn't terminate successfully"

# unrecognized LINE...: prints how many diagnostic lines of the last run are
# none of LINE.
unrecognized() {
  for line; do
    set -- "$@" -e "$line"
    shift
  done
  grep '^=========' /dev/fd/3 | grep -c -v -x -F "$@"
}

# counted N NOUN: "N NOUN", plural unless N is 1.
counted() {
  if [ "$1" = 1 ]; then echo "1 $2"; else echo "$1 $2s"; fi
}

# Sets `result` to clean, attach or other for the last run.
classify() {
  result=other
  summaries=$(grep -c -E '^========= (ERROR|RACECHECK) SUMMARY: ' /dev/fd/3)
  [ "$summaries" -eq 1 ] || return 0
  if [ "$status" = 0 ] &&
    [ "$(unrecognized "$BANNER" "$NO_LEAK" "$CLEAN_ERROR" "$CLEAN_RACE")" -eq 0 ]; then
    result=clean
    return 0
  fi
  attach_errors=$(grep -c -x -F "$ATTACH" /dev/fd/3)
  [ "$status" = "$attach_status" ] && [ "$attach_errors" -ge 1 ] || return 0
  errors=$(counted "$attach_errors" error)
  hazards=$(counted "$attach_errors" hazard)
  attach_error="========= ERROR SUMMARY: $errors"
  attach_race="========= RACECHECK SUMMARY: $hazards displayed ($errors, 0 warnings)"
  unknown=$(unrecognized "$BANNER" "$NO_LEAK" "$ATTACH" "$SEPARATOR" "$attach_error" "$attach_race")
  if [ "$unknown" -eq 0 ]; then
    result=attach
  fi
}

# attempt ARGUMENT...: runs `SANITIZER ARGUMENT...` and classifies it,
# repeating an attach failure once; a second attach failure exits 75.
attempt() {
  run "$@"
  classify
  [ "$result" = attach ] || return 0
  echo "SANITIZER ATTACH RETRY: $sanitizer $*: could not attach to the device" \
    "(\"Device not supported\") and checked nothing; running it once more in $attach_delay s"
  sleep "$attach_delay"
  run "$@"
  classify
  if [ "$result" = attach ]; then
    echo "SANITIZER ATTACH FAILURE: $sanitizer $*: could not attach to the device" \
      "(\"Device not supported\") on two runs and checked nothing. On a supported GPU it follows" \
      "other processes exhausting pinned host memory (cudaHostAlloc fails) or device memory" \
      "as the sanitizer starts."
    exit 75
  fi
}

# The file name glob, in the working directory, of the cores that /proc/sys/kernel/core_pattern names, as
# `core_glob`, or in `core_refused` why this run cannot claim a core: a pattern that is empty or unreadable, pipes
# cores to a program, or names a directory, where other processes' cores may lie.
core_names() {
  pattern_file=${CUGEO_GEOMETRY_CUDA_SANITIZER_CORE_PATTERN_FILE-/proc/sys/kernel/core_pattern}
  pattern=$(cat "$pattern_file" 2>/dev/null)
  core_refused=''
  case $pattern in
    '') core_refused="cannot read a core_pattern from $pattern_file" ;;
    '|'*) core_refused="core_pattern pipes cores to ${pattern#|}, outside this process's files" ;;
    */*) core_refused="core_pattern writes cores to the shared directory ${pattern%/*}" ;;
  esac
  core_glob=$(printf '%s' "$pattern" | sed 's/%[%a-zA-Z]/*/g')
}

# run_cuda_gdb ARGUMENT...: batch cuda-gdb, bounded in time.
run_cuda_gdb() {
  timeout 300 cuda-gdb -batch -nx -iex 'set debuginfod enabled off' -iex 'set print thread-events off' "$@"
}

# Whether $1 is an ELF core file: ELF magic, and file type 4 at byte 16.
is_core() {
  [ -f "$1" ] && [ ! -L "$1" ] || return 1
  magic=$(head -c 18 "$1" 2>/dev/null | od -An -tx1 | tr -d ' \n')
  case $magic in
    7f454c46????????????????????????0400) return 0 ;;
  esac
  return 1
}

# Whether the core executable $1 (AT_EXECFN) is one of the run's executables: the sanitizer $2, any executable
# of its install (an installed bin/compute-sanitizer is a script that execs ../compute-sanitizer/compute-sanitizer,
# which runs TreeLauncherSubreaper beside it), or one of its arguments $3 and on, compared as resolved paths.
ours() {
  executable=$(readlink -f -- "$1" 2>/dev/null) || return 1
  shift
  case $executable in "$(readlink -f -- "$(dirname -- "$(readlink -f -- "$1")")/../compute-sanitizer")"/*) return 0 ;; esac
  for candidate; do
    [ "$(readlink -f -- "$candidate" 2>/dev/null)" != "$executable" ] || return 0
  done
  return 1
}

# backtrace SANITIZER ARGUMENT...: after a run that a signal ended, prints the backtrace of every thread of each
# core the run left and deletes those cores, or says why there is none (this runner's header).
backtrace() {
  signal=$status
  [ "$status" -le 128 ] || signal=$((status - 128))
  name=$(kill -l "$signal" 2>/dev/null)
  if [ -n "$name" ]; then
    cause="signal $signal (SIG$name)"
  else
    cause="a signal (the sanitizer exited $status)"
  fi
  case $name in
    QUIT | ILL | TRAP | ABRT | BUS | FPE | SEGV | SYS | XCPU | XFSZ | '') ;;
    *)
      echo "SANITIZER BACKTRACE UNAVAILABLE: $cause dumps no core"
      return 0
      ;;
  esac
  core_names
  if [ -n "$core_refused" ]; then
    echo "SANITIZER BACKTRACE UNAVAILABLE: $cause: $core_refused"
    return 0
  fi
  found=0
  for core in "$PWD"/$core_glob*; do
    is_core "$core" && [ "$core" -nt /dev/fd/7 ] || continue
    if ! command -v cuda-gdb >/dev/null; then
      found=$((found + 1))
      echo "SANITIZER BACKTRACE UNAVAILABLE: no cuda-gdb on PATH to read core $core"
      continue
    fi
    auxv=$(run_cuda_gdb -c "$core" -ex 'info auxv' 2>&1)
    exe=$(printf '%s\n' "$auxv" | sed -n 's/^.*AT_EXECFN .*"\(.*\)"$/\1/p')
    if [ -z "$exe" ]; then
      found=$((found + 1))
      echo "SANITIZER BACKTRACE UNAVAILABLE: cuda-gdb could not read core $core:" \
        "$(printf '%s\n' "$auxv" | grep -m 1 . || echo 'it printed nothing')"
      continue
    fi
    if ! ours "$exe" "$@"; then
      echo "SANITIZER BACKTRACE UNAVAILABLE: core $core is of $exe, not this run's"
      continue
    fi
    found=$((found + 1))
    [ -x "$exe" ] || exe=''
    trace=$(run_cuda_gdb -c "$core" -ex 'thread apply all bt' ${exe:+"$exe"} 2>&1)
    cuda_gdb_status=$?
    truncated=''
    [ "$cuda_gdb_status" -ne 124 ] || truncated=' (truncated: cuda-gdb timed out)'
    rm -f "$core"
    if printf '%s\n' "$trace" | grep -q '^#[0-9]'; then
      echo "SANITIZER BACKTRACE: $cause, core $core of ${exe:-an unknown executable}, cuda-gdb thread apply all bt$truncated"
      printf '%s\n' "$trace"
    else
      echo "SANITIZER BACKTRACE UNAVAILABLE: cuda-gdb could not read core $core:" \
        "$(printf '%s\n' "$trace" | grep -m 1 . || echo 'it printed nothing')"
    fi
  done
  [ "$found" -eq 0 ] || return 0
  if [ "$(ulimit -c)" = 0 ]; then
    why="the core size limit is 0"
  else
    why="no core of this run appeared as $PWD/$core_glob*"
  fi
  echo "SANITIZER BACKTRACE UNAVAILABLE: $cause: $why"
}

# Whether every --signature ERE matches a line of the last run.
signed() {
  printf '%s' "$signatures" | while IFS= read -r signature; do
    grep -q -E -e "$signature" /dev/fd/3 || exit 1
  done
}

# Every diagnostic must match a declared signature, a benign line or a summary.
recognized() {
  set -- -e "^${BANNER}$" -e "^${NO_LEAK}$" -e "^${SEPARATOR}$" \
    -e '^========= ERROR SUMMARY: [0-9]+ errors?$' \
    -e '^========= RACECHECK SUMMARY: [0-9]+ hazards? displayed \([0-9]+ errors?, [0-9]+ warnings?\)$'
  while IFS= read -r signature; do
    [ -n "$signature" ] || continue
    set -- "$@" -e "$signature"
  done <<EOF
$signatures
EOF
  grep '^=========' /dev/fd/3 | grep -v -E "$@" >/dev/null
  [ "$?" -eq 1 ]
}

# Whether the last run printed one summary of the tool's kind and it counts
# exactly the reports the run printed.
accounted() {
  [ "$summaries" -eq 1 ] || return 1
  if [ "$tool" = racecheck ]; then
    summary=$(grep -E '^========= RACECHECK SUMMARY: ' /dev/fd/3)
    counts=$(printf '%s\n' "$summary" | sed -n -E \
      's/^========= RACECHECK SUMMARY: ([0-9]+) hazards? displayed \(([0-9]+) errors?, ([0-9]+) warnings?\)$/\1 \2 \3/p')
    [ -n "$counts" ] || return 1
    set -- $counts
    reported=$(($2 + $3))
    [ "$1" -eq "$reported" ] || return 1
  else
    summary=$(grep -E '^========= ERROR SUMMARY: ' /dev/fd/3)
    reported=$(printf '%s\n' "$summary" | sed -n -E 's/^========= ERROR SUMMARY: ([0-9]+) errors?$/\1/p')
    [ -n "$reported" ] || return 1
  fi
  starts=$(grep -E '^========= [^ ]' /dev/fd/3 |
    grep -c -v -x -F -e "$BANNER" -e "$NO_LEAK" -e "$summary" -e "$TARGET_FAILED" -e "$TARGET_SIGNALED")
  [ "$starts" -eq "$reported" ]
}

attempt "$@"
if grep -q -x -F -e "$TARGET_SIGNALED" /dev/fd/3 || { [ "$status" -gt 128 ] && [ "$status" -le 192 ]; }; then
  backtrace "$sanitizer" "$@"
fi
if [ -n "$defect" ]; then
  case " $exit_statuses " in
    *" $status "*) declared=true ;;
    *) declared=false ;;
  esac
  if $declared && signed && recognized && accounted; then
    echo "SANITIZER EXTERNAL DEFECT WAIVED: $defect: $sanitizer exited $status with every signature"
    exit 77
  fi
fi
if [ "$result" = clean ]; then
  exit 0
fi
if [ "$status" = 0 ]; then
  echo "SANITIZER RESULT UNRECOGNIZED: $sanitizer $*: exited 0 with a diagnostic other" \
    "than one clean summary and the benign lines"
  exit 76
fi
if [ -n "$defect" ] && [ "$status" = 77 ]; then
  echo "SANITIZER EXIT 77 REMAPPED: $sanitizer $*: exited 77, which only the waiver of $defect may exit"
  exit 1
fi
if [ "$summaries" -eq 1 ] && grep -q -x -F -e "$TARGET_FAILED" /dev/fd/3 &&
  grep -q -x -F -e "$CLEAN_ERROR" -e "$CLEAN_RACE" /dev/fd/3; then
  if grep -q -x -F -e "$TARGET_SIGNALED" /dev/fd/3; then
    echo "SANITIZER TARGET FAILED: $sanitizer $*: found no error; signal $status" \
      "(SIG$(kill -l "$status" 2>/dev/null)) ended the target"
  else
    echo "SANITIZER TARGET FAILED: $sanitizer $*: found no error; the target exited $status"
  fi
fi
exit "$status"
