// Strict boundary oracle for the actual utils.cpp, with no kernel networking.
#include <cerrno>
#include <climits>
#include <iomanip>
#include <iostream>
#include <mach-o/dyld.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "mlx/distributed/utils.h"

namespace {
struct Case {
  const char* name;
  int retries, wait, success_on, throw_on;
  bool callback;
  const char* exception;
  std::vector<int> waits;
};
// Literal expected sequences are independent of the production arithmetic.
const std::vector<Case> cases = {
    {"negative-one", 1, -1, 0, -1, true, "wait", {}},
    {"negative-min", 3, INT_MIN, 0, -1, true, "wait", {}},
    {"negative-immediate", 3, -1, 1, -1, true, "wait", {}},
    {"invalid-zero-negative", 0, -1, 0, -1, true, "count", {}},
    {"invalid-negative-min", -1, INT_MIN, 0, -1, true, "count", {}},
    {"invalid-zero-max", 0, INT_MAX, 0, -1, true, "count", {}},
    {"zero-one", 1, 0, 0, -1, true, "connect", {0}},
    {"zero-five", 5, 0, 0, -1, true, "connect", {0, 0, 0, 0, 0}},
    {"zero-immediate", 5, 0, 1, -1, true, "none", {}},
    {"zero-later", 5, 0, 3, -1, true, "none", {0, 0}},
    {"ordinary-one", 1, 7, 0, -1, true, "connect", {7}},
    {"ordinary-five", 5, 7, 0, -1, true, "connect", {7, 14, 28, 56, 112}},
    {"ring-five", 5, 1000, 0, -1, true, "connect", {1000, 2000, 4000, 8000, 16000}},
    {"half-minus", 4, INT_MAX / 2 - 1, 0, -1, true, "connect",
      {1073741822, 2147483644, INT_MAX, INT_MAX}},
    {"half", 4, INT_MAX / 2, 0, -1, true, "connect",
      {1073741823, 2147483646, INT_MAX, INT_MAX}},
    {"half-plus", 4, INT_MAX / 2 + 1, 0, -1, true, "connect",
      {1073741824, INT_MAX, INT_MAX, INT_MAX}},
    {"max-one", 1, INT_MAX, 0, -1, true, "connect", {INT_MAX}},
    {"max-two", 2, INT_MAX, 0, -1, true, "connect", {INT_MAX, INT_MAX}},
    {"max-four", 4, INT_MAX, 0, -1, true, "connect", {INT_MAX, INT_MAX, INT_MAX, INT_MAX}},
    {"max-immediate", 5, INT_MAX, 1, -1, true, "none", {}},
    {"max-later", 5, INT_MAX, 3, -1, true, "none", {INT_MAX, INT_MAX}},
    {"half-final-success", 4, INT_MAX / 2, 4, -1, true, "none",
      {1073741823, 2147483646, INT_MAX}},
    {"max-no-callback", 4, INT_MAX, 0, -1, false, "connect", {INT_MAX, INT_MAX, INT_MAX, INT_MAX}},
    {"max-throw-first", 4, INT_MAX, 0, 0, true, "callback", {INT_MAX}},
    {"max-throw-later", 4, INT_MAX, 0, 2, true, "callback", {INT_MAX, INT_MAX, INT_MAX}},
};
static_assert(INT_MAX == 2147483647, "This boundary fixture targets the current 32-bit int ABI");
const Case* test = nullptr;
int sockets = 0, connects = 0, closes = 0, shutdowns = 0;
bool bad_call = false;
std::vector<bool> live;
std::vector<std::string> events;
std::vector<std::pair<int, int>> callbacks;
std::vector<int> callback_errors;
std::vector<long long> sleeps;
mlx::core::distributed::detail::address_t address{};
constexpr int base = 100000;
bool owned(int fd) {
  return fd > base && fd <= base + sockets && live.at(static_cast<size_t>(fd - base - 1));
}
int connection_error(int generation) { return generation % 2 ? ECONNREFUSED : ETIMEDOUT; }
void event(const std::string& value) {
  events.push_back(value);
  // Nonrecovering UBSan can stop before the final JSON. Preserve executed order.
  std::cerr << "executed " << value << '\n';
}
void print_strings(const std::vector<std::string>& values) {
  std::cout << '[';
  for (size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << std::quoted(values[i]);
  }
  std::cout << ']';
}
}

extern "C" int qa_tcp_socket(int domain, int type, int protocol) {
  bad_call |= domain != AF_INET || type != SOCK_STREAM || protocol != 0;
  for (bool value : live) bad_call |= value; // Every failed socket closed first.
  ++sockets;
  live.push_back(true);
  event("socket:" + std::to_string(sockets));
  errno = EACCES;
  return base + sockets;
}
extern "C" int qa_tcp_connect(int fd, const sockaddr* addr, socklen_t length) {
  bad_call |= !owned(fd) || addr != address.get() || length != address.len;
  ++connects;
  event("connect:" + std::to_string(connects));
  errno = connection_error(connects);
  return connects == test->success_on ? 0 : -1;
}
extern "C" int qa_tcp_close(int fd) {
  bad_call |= !owned(fd);
  if (owned(fd)) live.at(static_cast<size_t>(fd - base - 1)) = false;
  ++closes;
  event("close:" + std::to_string(fd - base));
  errno = EIO; // The original connect error must survive close.
  return 0;
}
extern "C" int qa_tcp_shutdown(int fd, int how) {
  bad_call |= !owned(fd) || how != SHUT_RDWR;
  ++shutdowns;
  event("shutdown:" + std::to_string(fd - base));
  errno = ENOTCONN;
  return -1;
}
extern "C" void qa_tcp_intercept_sleep(long long milliseconds) {
  for (bool value : live) bad_call |= value; // Close precedes actual sleep site.
  sleeps.push_back(milliseconds);
  event("sleep:" + std::to_string(milliseconds));
  errno = ERANGE; // Backoff instrumentation must not corrupt final connect errno.
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  for (const auto& candidate : cases) if (candidate.name == std::string(argv[1])) test = &candidate;
  if (!test) return 2;
  address.len = sizeof(address.addr);
  std::function<void(int, int)> callback;
  if (test->callback) callback = [](int attempt, int wait) {
    const int error = errno;
    for (bool value : live) bad_call |= value;
    callbacks.emplace_back(attempt, wait);
    callback_errors.push_back(error);
    event("callback:" + std::to_string(attempt) + ':' + std::to_string(wait) + ':' + std::to_string(error));
    errno = EDOM;
    if (attempt == test->throw_on) throw std::logic_error("callback sentinel");
  };
  bool returned = false, returned_owned = false;
  std::string exception = "none", message;
  try {
    auto socket = mlx::core::distributed::detail::TCPSocket::connect(
        "[tcp-backoff]", address, test->retries, test->wait, callback);
    returned = true;
    returned_owned = owned(socket);
  } catch (const std::invalid_argument& e) {
    exception = "invalid_argument"; message = e.what();
  } catch (const std::logic_error& e) {
    exception = "logic_error"; message = e.what();
  } catch (const std::runtime_error& e) {
    exception = "runtime_error"; message = e.what();
  } catch (...) { exception = "unexpected"; }

  const std::string kind = test->exception;
  const bool invalid = kind == "count" || kind == "wait";
  const int expected_attempts = invalid ? 0 : test->success_on ? test->success_on :
      test->throw_on >= 0 ? test->throw_on + 1 : test->retries;
  const std::string expected_exception = invalid ? "invalid_argument" :
      kind == "connect" ? "runtime_error" : kind == "callback" ? "logic_error" : "none";
  const std::string expected_message = kind == "count" ? "[TCPSocket::connect] num_retries must be positive" :
      kind == "wait" ? "[TCPSocket::connect] wait must be nonnegative" :
      kind == "callback" ? "callback sentinel" : kind == "connect" ?
      "[tcp-backoff] Couldn't connect (error: " + std::to_string(connection_error(expected_attempts)) + ')' : "";
  std::vector<std::string> expected_events;
  std::vector<long long> expected_sleeps;
  std::vector<std::pair<int, int>> expected_callbacks;
  std::vector<int> expected_errors;
  for (int i = 0; i < expected_attempts; ++i) {
    expected_events.push_back("socket:" + std::to_string(i + 1));
    expected_events.push_back("connect:" + std::to_string(i + 1));
    if (i + 1 == test->success_on) {
      expected_events.push_back("shutdown:" + std::to_string(i + 1));
      expected_events.push_back("close:" + std::to_string(i + 1));
      continue;
    }
    expected_events.push_back("close:" + std::to_string(i + 1));
    const int delay = test->waits.at(static_cast<size_t>(i));
    if (test->callback) {
      expected_callbacks.emplace_back(i, delay);
      expected_errors.push_back(connection_error(i + 1));
      expected_events.push_back("callback:" + std::to_string(i) + ':' + std::to_string(delay) + ':' + std::to_string(connection_error(i + 1)));
    }
    if (i == test->throw_on) continue; // Throw prevents sleep and next attempt.
    if (delay > 0) {
      expected_sleeps.push_back(delay);
      expected_events.push_back("sleep:" + std::to_string(delay));
    }
  }
  bool no_live = true;
  for (bool value : live) no_live &= !value;
  const bool passed = !bad_call && no_live && events == expected_events &&
      callbacks == expected_callbacks && callback_errors == expected_errors && sleeps == expected_sleeps &&
      sockets == expected_attempts && connects == expected_attempts && closes == expected_attempts &&
      shutdowns == (test->success_on && !invalid ? 1 : 0) &&
      exception == expected_exception && message == expected_message &&
      returned == (kind == "none") && (!returned || returned_owned);
  std::cout << "{\"scenario\":" << std::quoted(test->name) << ",\"passed\":" << (passed ? "true" : "false")
      << ",\"inputWait\":" << test->wait << ",\"retries\":" << test->retries
      << ",\"exception\":" << std::quoted(exception) << ",\"expectedException\":" << std::quoted(expected_exception)
      << ",\"message\":" << std::quoted(message) << ",\"expectedMessage\":" << std::quoted(expected_message)
      << ",\"returned\":" << (returned ? "true" : "false") << ",\"returnedOwned\":" << (returned_owned ? "true" : "false")
      << ",\"socketCalls\":" << sockets << ",\"connectCalls\":" << connects << ",\"closeCalls\":" << closes
      << ",\"shutdownCalls\":" << shutdowns << ",\"expectedAttempts\":" << expected_attempts
      << ",\"noLiveDescriptors\":" << (no_live ? "true" : "false") << ",\"badCall\":" << (bad_call ? "true" : "false")
      << ",\"events\":";
  print_strings(events);
  std::cout << ",\"expectedEvents\":";
  print_strings(expected_events);
  std::cout << ",\"loadedImages\":[";
  for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
    if (i) std::cout << ',';
    std::cout << std::quoted(_dyld_get_image_name(i));
  }
  std::cout << "]}\n";
  return passed ? 0 : 42;
}
