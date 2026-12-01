// Single-thread benchmark of ghnsw::Index::query() on raw float32 data.
//
//   build:  query_bench build  <train.f32> <dim> <out.idx> [M=16] [efc=200] [threads=16]
//   search: query_bench search <out.idx> <test.f32> <gt.i32> [k=10] [ef=64,128,256] [reps=3] [nq=all]
//
// train/test are row-major float32, gt is int32 [nq x 100] (ann-benchmarks
// neighbors). search prints recall@k, mean/p50/p99 latency and a checksum of
// the sorted top-k ids, so an optimisation can be checked to return exactly
// the same results as before. The checksum hashes external ids sorted by
// (distance, external id), so relabelled indexes compare equal.

#include "../brinicle/src/hnsw.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;

template <class T>
static std::vector<T> read_all(const std::string& path) {
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) throw std::runtime_error("cannot open " + path);
	const size_t bytes = (size_t)f.tellg();
	std::vector<T> v(bytes / sizeof(T));
	f.seekg(0);
	f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)bytes);
	return v;
}

static std::vector<int> parse_list(const std::string& s) {
	std::vector<int> out;
	size_t i = 0;
	while (i < s.size()) {
		size_t j = s.find(',', i);
		if (j == std::string::npos) j = s.size();
		out.push_back(std::stoi(s.substr(i, j - i)));
		i = j + 1;
	}
	return out;
}

static int cmd_build(int argc, char** argv) {
	const std::string train = argv[2];
	const size_t dim = std::stoul(argv[3]);
	const std::string out = argv[4];
	ghnsw::Params P;
	P.M = argc > 5 ? std::stoi(argv[5]) : 16;
	P.ef_construction = argc > 6 ? std::stoi(argv[6]) : 200;
	P.build_n_threads = argc > 7 ? (uint32_t)std::stoi(argv[7]) : 16;
	P.save_path = out;

	std::ifstream f(train, std::ios::binary | std::ios::ate);
	const size_t n = (size_t)f.tellg() / (dim * sizeof(float));
	std::vector<std::string> ids(n);
	for (size_t i = 0; i < n; ++i) ids[i] = std::to_string(i);

	auto t0 = clk::now();
	{
		ghnsw::Index idx(train, ids, dim, P, out + ".buildtmp", "l2");
		idx.fit();
	}
	const double s = std::chrono::duration<double>(clk::now() - t0).count();
	std::printf("built n=%zu dim=%zu M=%d efc=%d threads=%u in %.1fs -> %s\n",
		n, dim, P.M, P.ef_construction, P.build_n_threads, s, out.c_str());
	return 0;
}

static int cmd_search(int argc, char** argv) {
	const std::string idx_path = argv[2];
	const auto Q = read_all<float>(argv[3]);
	const auto GT = read_all<int32_t>(argv[4]);
	const int k = argc > 5 ? std::stoi(argv[5]) : 10;
	const auto efs = parse_list(argc > 6 ? argv[6] : "64,128,256");
	const int reps = argc > 7 ? std::stoi(argv[7]) : 3;

	ghnsw::Index idx(idx_path, 64, "l2");
	// BENCH_SQ8=<rerank> switches to the opt-in SQ8 traversal (0 = rerank all ef)
	const char* sq8 = std::getenv("BENCH_SQ8");
	const int sq8_rerank = sq8 ? std::atoi(sq8) : -1;
	if (sq8) {
		auto ts = clk::now();
		if (!idx.enable_sq8_traversal()) { std::fprintf(stderr, "sq8 unavailable\n"); return 1; }
		std::printf("sq8 traversal enabled in %.2fs, rerank=%d\n",
			std::chrono::duration<double>(clk::now() - ts).count(), sq8_rerank);
	}
	auto run_query = [&](const float* q, int kk, int ef) {
		return sq8 ? idx.query_sq8(q, kk, ef, sq8_rerank) : idx.query(q, kk, ef);
	};
	const size_t dim = (size_t)idx.dim();
	size_t nq = Q.size() / dim;
	if (argc > 8) nq = std::min(nq, (size_t)std::stoul(argv[8]));
	const size_t gt_w = GT.size() / (Q.size() / dim);

	std::printf("index n=%zu dim=%zu max_level=%d  queries=%zu k=%d reps=%d\n",
		idx.size(), dim, idx.max_level(), nq, k, reps);

	// warm the page cache / TLB once
	for (size_t i = 0; i < nq; ++i) run_query(&Q[i * dim], k, efs.back());

	{	// huge-page coverage of the mapping after warm-up (THP experiments)
		std::ifstream sm("/proc/self/smaps_rollup");
		std::string line;
		while (std::getline(sm, line)) {
			if (line.rfind("Rss:", 0) == 0 || line.rfind("AnonHugePages:", 0) == 0 ||
				line.rfind("FilePmdMapped:", 0) == 0 || line.rfind("Private_Clean:", 0) == 0 ||
				line.rfind("Anonymous:", 0) == 0)
				std::printf("  smaps %s\n", line.c_str());
		}
	}

	std::vector<double> lat(nq);
	std::vector<ghnsw::Pair> ext;
	for (int ef : efs) {
		double best_mean = 1e30, p50 = 0, p99 = 0;
		size_t hits = 0;
		uint64_t checksum = 1469598103934665603ull;
		for (int r = 0; r < reps; ++r) {
			hits = 0;
			checksum = 1469598103934665603ull;
			double total = 0;
			for (size_t i = 0; i < nq; ++i) {
				const float* q = &Q[i * dim];
				auto t0 = clk::now();
				auto res = run_query(q, k, ef);
				auto t1 = clk::now();
				const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
				lat[i] = us;
				total += us;

				// Hash and score EXTERNAL ids (the bench builds with id i -> "i"),
				// so a relabelled index (node reordering) compares to the baseline.
				ext.clear();
				for (const auto& p : res) ext.push_back({p.first, (uint32_t)std::stoul(idx.external_id(p.second))});
				std::sort(ext.begin(), ext.end());
				if ((int)ext.size() > k) ext.resize(k);
				for (const auto& p : ext) {
					checksum = (checksum ^ p.second) * 1099511628211ull;
					for (int g = 0; g < k; ++g) {
						if ((int32_t)p.second == GT[i * gt_w + g]) { ++hits; break; }
					}
				}
			}
			const double mean = total / nq;
			if (mean < best_mean) {
				best_mean = mean;
				std::vector<double> s = lat;
				std::sort(s.begin(), s.end());
				p50 = s[nq / 2];
				p99 = s[std::min(nq - 1, (size_t)(nq * 0.99))];
			}
		}
		std::printf("ef=%-4d recall@%d=%.4f  mean=%7.2fus  p50=%7.2fus  p99=%7.2fus  qps=%8.0f  checksum=%016llx\n",
			ef, k, (double)hits / (nq * k), best_mean, p50, p99, 1e6 / best_mean,
			(unsigned long long)checksum);
	}
	return 0;
}

int main(int argc, char** argv) {
	if (argc >= 5 && std::string(argv[1]) == "build") return cmd_build(argc, argv);
	if (argc >= 5 && std::string(argv[1]) == "search") return cmd_search(argc, argv);
	std::fprintf(stderr, "usage: see the header of bench/query_bench.cpp\n");
	return 2;
}
