// TEST ONLY: intercept this TU's sleep argument, without replacing std symbols.
#pragma once
#include "syscalls.h"
#include <thread>
extern "C" void qa_tcp_intercept_sleep(long long milliseconds);
// Evaluate and record the actual requested delay; libc++ receives zero so range
// tests never sleep for days. Existing real-short-backoff tests use another mode.
#define sleep_for(duration) \
  sleep_for((qa_tcp_intercept_sleep((duration).count()), std::chrono::milliseconds(0)))
