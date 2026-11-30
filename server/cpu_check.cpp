// Refuses to start on a CPU that lacks the instruction set the server was
// compiled for, with a readable message instead of a SIGILL crash.
//
// This file is compiled for baseline x86-64 (see CMakeLists.txt), and the
// check runs as a priority-101 constructor, before main() and before the
// default-priority static initializers of the rest of the binary, which may
// already use AVX2 / AVX-512 instructions.

#include <cstdio>
#include <cstdlib>

#if defined(__x86_64__) && (defined(BRINICLE_REQUIRE_X86_64_V2) || defined(BRINICLE_REQUIRE_X86_64_V3) || defined(BRINICLE_REQUIRE_X86_64_V4))

namespace {

__attribute__((constructor(101))) void brinicle_cpu_check() {
	__builtin_cpu_init();
#if defined(BRINICLE_REQUIRE_X86_64_V4)
	const char* level = "x86-64-v4 (AVX-512)";
	const bool ok = __builtin_cpu_supports("x86-64-v4");
#elif defined(BRINICLE_REQUIRE_X86_64_V3)
	const char* level = "x86-64-v3 (AVX2, FMA)";
	const bool ok = __builtin_cpu_supports("x86-64-v3");
#else
	const char* level = "x86-64-v2 (SSE4.2)";
	const bool ok = __builtin_cpu_supports("x86-64-v2");
#endif
	if (!ok) {
		std::fprintf(stderr,
			"brinicle-server: this binary was built for %s, which this CPU does not support.\n"
			"Build for an older instruction set, e.g.:\n"
			"  docker build --build-arg BRINICLE_MARCH=x86-64-v2 -t brinicle .\n",
			level);
		std::_Exit(1);
	}
}

}  // namespace

#endif
