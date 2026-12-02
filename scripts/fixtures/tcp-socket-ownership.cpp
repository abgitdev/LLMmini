// Actual utils.cpp owns isolated kernel sockets. No kernel connect/listen/send.
#include <cerrno>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <mach-o/dyld.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>
#include "mlx/distributed/utils.h"

namespace {
using Socket = mlx::core::distributed::detail::TCPSocket;
struct Generation {
  int fd;
  int shutdowns = 0, closes = 0, shutdown_result = -2, shutdown_errno = 0;
  bool live = true, immediate_ebadf = false, fixture_closed = false;
  bool open_at_observation = false, detached = false;
};
struct Check { std::string name; bool passed; };
std::vector<Generation> generations;
std::vector<std::string> events, expected_events;
std::vector<Check> checks;
bool bad_call = false, force_shutdown_failure = false;
int connect_calls = 0;
Socket* assignment_destination = nullptr;
Socket* assignment_source = nullptr;
int assignment_incoming = -1;

bool open(int fd) { return fcntl(fd, F_GETFD) != -1; }
bool closed(int fd) {
  errno = 0;
  return fcntl(fd, F_GETFD) == -1 && errno == EBADF;
}
void check(const char* name, bool value) { checks.push_back({name, value}); }
Generation* owned(int fd) {
  // No identity inference from socket device/inode (both can be zero).
  // Allocations register controlled generations; immediate EBADF precedes reuse.
  for (auto& g : generations) if (g.fd == fd && g.live) return &g;
  return nullptr;
}
void event(const char* name, size_t generation) {
  events.push_back(std::string(name) + ':' + std::to_string(generation));
}
void expect_release(size_t generation) {
  expected_events.push_back("shutdown:" + std::to_string(generation));
  expected_events.push_back("close:" + std::to_string(generation));
}
bool released(size_t generation) {
  const auto& g = generations.at(generation - 1);
  return !g.live && g.closes == 1 && g.shutdowns == 1 && g.immediate_ebadf;
}
bool retained(size_t generation) {
  const auto& g = generations.at(generation - 1);
  return g.live && g.closes == 0 && g.shutdowns == 0 && open(g.fd);
}
Socket& assign(Socket& destination, Socket& source) {
  assignment_destination = &destination;
  assignment_source = &source;
  assignment_incoming = source;
  auto& result = (destination = std::move(source));
  assignment_destination = assignment_source = nullptr;
  return result;
}
void observe_release_before_transfer(int fd) {
  if (assignment_destination) {
    check("release observes original destination ownership", static_cast<int>(*assignment_destination) == fd);
    check("release precedes source transfer", static_cast<int>(*assignment_source) == assignment_incoming);
    check("source remains open during destination release", assignment_incoming < 0 || open(assignment_incoming));
  }
}
void detach(Socket& socket, size_t generation) {
  const int fd = static_cast<int>(socket);
  check("detach returns original descriptor", socket.detach() == fd);
  check("detach empties wrapper", static_cast<int>(socket) == -1);
  check("detach leaves descriptor open", retained(generation));
  generations.at(generation - 1).detached = true;
}
void ordinary_move() {
  Socket destination("[ownership destination]");
  const int old = destination;
  {
    Socket source("[ownership source]");
    const int incoming = source;
    auto& result = assign(destination, source);
    check("move returns destination reference", &result == &destination);
    check("move transfers original source fd", static_cast<int>(destination) == incoming);
    check("move empties source", static_cast<int>(source) == -1);
    check("old destination differs from source", old != incoming);
    check("old destination released at assignment", released(1));
    check("source still open at assignment", retained(2));
  }
  check("moved-from destruction has no effects", released(1) && retained(2));
}
}

extern "C" int qa_tcp_socket(int domain, int type, int protocol) {
  if (domain != AF_INET || type != SOCK_STREAM || protocol != 0) {
    bad_call = true; errno = EINVAL; return -1;
  }
  // Allocation only: these sockets never connect, bind, listen, send or receive.
  const int fd = ::socket(domain, type, protocol);
  if (fd < 0 || owned(fd)) { bad_call = true; return -1; }
  generations.push_back({fd});
  event("socket", generations.size());
  return fd;
}
extern "C" int qa_tcp_connect(int fd, const sockaddr*, socklen_t) {
  ++connect_calls;
  if (!owned(fd) || !open(fd)) { bad_call = true; errno = EBADF; return -1; }
  event("connect", static_cast<size_t>(owned(fd) - generations.data()) + 1);
  return 0; // Successful ownership without entering kernel connect.
}
extern "C" void qa_tcp_before_sleep(long long) { bad_call = true; }
extern "C" int qa_tcp_shutdown(int fd, int how) {
  auto* g = owned(fd);
  if (!g || !open(fd) || how != SHUT_RDWR || ++g->shutdowns != 1) {
    bad_call = true; errno = EBADF; return -1;
  }
  observe_release_before_transfer(fd);
  event("shutdown", static_cast<size_t>(g - generations.data()) + 1);
  if (force_shutdown_failure) { errno = EIO; g->shutdown_result = -1; }
  else g->shutdown_result = ::shutdown(fd, how);
  g->shutdown_errno = errno;
  return g->shutdown_result;
}
extern "C" int qa_tcp_close(int fd) {
  auto* g = owned(fd);
  if (!g || !open(fd) || ++g->closes != 1) {
    bad_call = true; errno = EBADF; return -1;
  }
  observe_release_before_transfer(fd);
  event("close", static_cast<size_t>(g - generations.data()) + 1);
  const int result = ::close(fd);
  g->immediate_ebadf = closed(fd); // Before any later allocation or reuse.
  g->live = result != 0;
  if (result != 0 || !g->immediate_ebadf) bad_call = true;
  return result;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string scenario = argv[1];
  const bool fd_zero = scenario.find("zero") != std::string::npos;
  if (fd_zero) {
    // The runner starts each dedicated child with DEVNULL stdin. Only this
    // child's fd0 is replaced/closed; no controller/owner descriptor is touched.
    const int private_stdin = ::open("/dev/null", O_RDONLY);
    if (private_stdin < 0 || dup2(private_stdin, STDIN_FILENO) != STDIN_FILENO) return 2;
    if (private_stdin != STDIN_FILENO) ::close(private_stdin);
    if (::close(STDIN_FILENO) != 0) return 2;
  }
  force_shutdown_failure = scenario.find("shutdown-failure") == 0;
  if (scenario == "move-occupied" || scenario == "move-destination-zero" ||
      scenario == "shutdown-failure-move") {
    expected_events = {"socket:1", "socket:2"};
    expect_release(1); expect_release(2);
    ordinary_move();
    check("transferred source released at destination destruction", released(2));
  } else if (scenario == "move-source-zero") {
    expected_events = {"socket:1", "socket:2"};
    expect_release(2); expect_release(1);
    {
      Socket source("[source fd0]");
      {
        Socket destination("[destination]");
        const int incoming = source;
        auto& result = assign(destination, source);
        check("source was fd0", incoming == 0);
        check("move returns destination reference", &result == &destination);
        check("source fd0 transferred and source emptied", static_cast<int>(destination) == 0 && static_cast<int>(source) == -1);
        check("ordinary destination released before source destruction", released(2));
        check("transferred fd0 remains open", retained(1));
      }
      check("transferred fd0 destroyed once", released(1));
    }
    check("later moved-from destructor has no effects", released(1) && released(2));
  } else if (scenario == "destroy-zero" || scenario == "destroy-ordinary" ||
             scenario == "shutdown-failure-destroy" || scenario == "connect-zero-destroy") {
    expected_events = {"socket:1"};
    if (scenario == "connect-zero-destroy") {
      expected_events.push_back("connect:1");
      {
        mlx::core::distributed::detail::address_t address{};
        auto socket = Socket::connect("[successful fd0]", address);
        check("connect returns open fd0", static_cast<int>(socket) == 0 && retained(1));
      }
    } else {
      Socket socket("[destruction]");
      check("constructor owns open descriptor", retained(1));
    }
    expect_release(1);
    check("destructor releases owned descriptor immediately", released(1));
  } else if (scenario == "self-move" || scenario == "self-move-zero") {
    expected_events = {"socket:1"}; expect_release(1);
    {
      Socket socket("[self move]");
      const int original = socket;
      auto& alias = socket;
      auto& result = (socket = std::move(alias));
      check("self move returns same reference", &result == &socket);
      check("self move retains same open ownership", static_cast<int>(socket) == original && retained(1));
    }
    check("self move closes exactly once at final destruction", released(1));
  } else if (scenario == "move-construction" || scenario == "move-construction-zero") {
    expected_events = {"socket:1"}; expect_release(1);
    {
      std::optional<Socket> destination;
      {
        Socket source("[move construction]");
        const int original = source;
        destination.emplace(std::move(source));
        check("move construction transfers original ownership", static_cast<int>(*destination) == original && retained(1));
        check("move construction empties source", static_cast<int>(source) == -1);
      }
      check("moved-from destruction leaves constructed destination open", retained(1));
    }
    check("move construction closes exactly once", released(1));
  } else if (scenario == "assign-empty" || scenario == "assign-from-empty") {
    expected_events = {"socket:1", "socket:2"};
    expect_release(scenario == "assign-empty" ? 2 : 1);
    {
      Socket destination("[empty assignment destination]");
      {
        Socket source("[empty assignment source]");
        const bool empty_destination = scenario == "assign-empty";
        detach(empty_destination ? destination : source, empty_destination ? 1 : 2);
        const int incoming = source;
        auto& result = assign(destination, source);
        check("empty assignment returns destination reference", &result == &destination);
        check("empty assignment transfers including -1", static_cast<int>(destination) == incoming && static_cast<int>(source) == -1);
        check("empty assignment preserves detached ownership", retained(empty_destination ? 1 : 2));
        check("empty assignment release boundary", empty_destination ? retained(2) : released(1));
      }
      check("empty source destruction has no effects", scenario == "assign-empty" ? retained(1) && retained(2) : released(1) && retained(2));
    }
    check("empty assignment final ownership", scenario == "assign-empty" ? retained(1) && released(2) : released(1) && retained(2));
  } else if (scenario == "assign-moved-from") {
    expected_events = {"socket:1", "socket:2"}; expect_release(1); expect_release(2);
    {
      Socket destination("[eventually moved-from]");
      {
        Socket retained_owner(std::move(destination));
        {
          Socket source("[replacement source]");
          const int incoming = source;
          auto& result = assign(destination, source);
          check("moved-from assignment returns destination reference", &result == &destination);
          check("moved-from assignment transfers and empties source", static_cast<int>(destination) == incoming && static_cast<int>(source) == -1);
          check("assignment preserves both owners", retained(1) && retained(2));
        }
        check("moved-from source destruction has no effects", retained(1) && retained(2));
      }
      check("original moved owner releases only its generation", released(1) && retained(2));
    }
    check("replacement owner releases its generation", released(2));
  } else if (scenario == "detach" || scenario == "detach-zero") {
    expected_events = {"socket:1"};
    { Socket socket("[detach]"); detach(socket, 1); }
    check("detached descriptor survives wrapper destruction", retained(1));
  } else return 2;

  check("exact source event order", events == expected_events);
  check("only successful connect control calls fake connect", connect_calls == (scenario == "connect-zero-destroy" ? 1 : 0));
  if (fd_zero) check("first generation is private fd0", generations.at(0).fd == 0);
  int leaks = 0, detached_open = 0;
  for (auto& g : generations) {
    g.open_at_observation = g.live && open(g.fd);
    if (g.open_at_observation) { if (g.detached) ++detached_open; else ++leaks; }
    if (g.detached) check("detached generation has no source release", g.open_at_observation && g.closes == 0 && g.shutdowns == 0);
    else check("owned generation released exactly once", !g.live && g.closes == 1 && g.shutdowns == 1 && g.immediate_ebadf);
    if (force_shutdown_failure && g.shutdowns) check("injected shutdown failure is observed", g.shutdown_result == -1 && g.shutdown_errno == EIO);
  }
  check("no owned leak before fixture cleanup", leaks == 0);
  check("no duplicate or unowned syscall", !bad_call);
  bool passed = true;
  for (const auto& c : checks) passed &= c.passed;
  // Record red leaks above BEFORE cleanup. The only live descriptors here are
  // generations allocated by this fixture; closed generations are never retried.
  for (auto& g : generations) if (g.live) {
    g.fixture_closed = ::close(g.fd) == 0 && closed(g.fd);
    g.live = !g.fixture_closed;
    passed &= g.fixture_closed;
  }
  std::cout << "{\"scenario\":" << std::quoted(scenario) << ",\"passed\":" << (passed ? "true" : "false")
      << ",\"leaksBeforeFixtureCleanup\":" << leaks << ",\"detachedOpenBeforeFixtureCleanup\":" << detached_open
      << ",\"connectCalls\":" << connect_calls << ",\"badCall\":" << (bad_call ? "true" : "false") << ",\"checks\":[";
  for (size_t i = 0; i < checks.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << "{\"name\":" << std::quoted(checks[i].name) << ",\"passed\":" << (checks[i].passed ? "true" : "false") << '}';
  }
  std::cout << "],\"generations\":[";
  for (size_t i = 0; i < generations.size(); ++i) {
    if (i) std::cout << ',';
    const auto& g = generations[i];
    std::cout << "{\"generation\":" << i + 1 << ",\"fd\":" << g.fd << ",\"shutdownCalls\":" << g.shutdowns
        << ",\"closeCalls\":" << g.closes << ",\"shutdownResult\":" << g.shutdown_result << ",\"shutdownErrno\":" << g.shutdown_errno
        << ",\"immediateEBADF\":" << (g.immediate_ebadf ? "true" : "false")
        << ",\"openAtObservation\":" << (g.open_at_observation ? "true" : "false")
        << ",\"detached\":" << (g.detached ? "true" : "false")
        << ",\"fixtureClosed\":" << (g.fixture_closed ? "true" : "false") << '}';
  }
  for (const auto& pair : {std::make_pair("events", &events), std::make_pair("expectedEvents", &expected_events)}) {
    std::cout << "],\"" << pair.first << "\":[";
    for (size_t i = 0; i < pair.second->size(); ++i) { if (i) std::cout << ','; std::cout << std::quoted(pair.second->at(i)); }
  }
  std::cout << "],\"loadedImages\":[";
  for (uint32_t i = 0; i < _dyld_image_count(); ++i) { if (i) std::cout << ','; std::cout << std::quoted(_dyld_get_image_name(i)); }
  std::cout << "]}\n";
  return passed ? 0 : 42;
}
