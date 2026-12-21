#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <utility>
#include <vector>

#include "operations.h"

#ifdef _OPENMP
  #include <omp.h>
#endif

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#  define BRINICLE_KNN_AVX2 1
#endif

namespace ops {

// out[i] = l2_sqr(q[i], x) for four queries at once, so that x is loaded once.
using L2x4Fn = void (*)(const float* const* q, const float* x, std::size_t dim, float* out);
using L2x1Fn = float (*)(const float* q, const float* x, std::size_t dim);

inline float l2_sqr_x1(const float* q, const float* x, std::size_t dim) { return l2_sqr(q, x, dim); }
inline void l2_sqr_x4(const float* const* q, const float* x, std::size_t dim, float* out) {
	for (int i = 0; i < 4; ++i) out[i] = l2_sqr(q[i], x, dim);
}

#ifdef BRINICLE_KNN_AVX2
// These are compiled for AVX2 whatever the build flags are, and used when the
// CPU has it. They add up in the order of the AVX2 branch of l2_sqr, so the
// distances are the same to the last bit.
__attribute__((target("avx2,fma"))) inline float l2_finish_avx2(
	__m256 a0, __m256 a1, const float* q, const float* x, std::size_t i, std::size_t dim) {
	__m256 acc = _mm256_add_ps(a0, a1);
	if (i + 8 <= dim) {
		const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(q + i), _mm256_loadu_ps(x + i));
		acc = _mm256_fmadd_ps(d, d, acc);
		i += 8;
	}
	__m128 v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
	v = _mm_add_ps(v, _mm_movehdup_ps(v));
	v = _mm_add_ss(v, _mm_movehl_ps(v, v));
	float sum = _mm_cvtss_f32(v);
	for (; i < dim; ++i) {
		const float d = q[i] - x[i];
		sum += d * d;
	}
	return sum;
}

__attribute__((target("avx2,fma"))) inline float l2_sqr_x1_avx2(const float* q, const float* x, std::size_t dim) {
	__m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
	std::size_t i = 0;
	for (; i + 16 <= dim; i += 16) {
		const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(q + i), _mm256_loadu_ps(x + i));
		const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(q + i + 8), _mm256_loadu_ps(x + i + 8));
		a0 = _mm256_fmadd_ps(d0, d0, a0);
		a1 = _mm256_fmadd_ps(d1, d1, a1);
	}
	return l2_finish_avx2(a0, a1, q, x, i, dim);
}

__attribute__((target("avx2,fma"))) inline void l2_sqr_x4_avx2(
	const float* const* q, const float* x, std::size_t dim, float* out) {
	const float *q0 = q[0], *q1 = q[1], *q2 = q[2], *q3 = q[3];
	__m256 a0 = _mm256_setzero_ps(), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
	std::size_t i = 0;
	for (; i + 16 <= dim; i += 16) {
		const __m256 x0 = _mm256_loadu_ps(x + i), x1 = _mm256_loadu_ps(x + i + 8);
		__m256 t = _mm256_sub_ps(_mm256_loadu_ps(q0 + i), x0); a0 = _mm256_fmadd_ps(t, t, a0);
		t = _mm256_sub_ps(_mm256_loadu_ps(q0 + i + 8), x1); a1 = _mm256_fmadd_ps(t, t, a1);
		t = _mm256_sub_ps(_mm256_loadu_ps(q1 + i), x0); b0 = _mm256_fmadd_ps(t, t, b0);
		t = _mm256_sub_ps(_mm256_loadu_ps(q1 + i + 8), x1); b1 = _mm256_fmadd_ps(t, t, b1);
		t = _mm256_sub_ps(_mm256_loadu_ps(q2 + i), x0); c0 = _mm256_fmadd_ps(t, t, c0);
		t = _mm256_sub_ps(_mm256_loadu_ps(q2 + i + 8), x1); c1 = _mm256_fmadd_ps(t, t, c1);
		t = _mm256_sub_ps(_mm256_loadu_ps(q3 + i), x0); d0 = _mm256_fmadd_ps(t, t, d0);
		t = _mm256_sub_ps(_mm256_loadu_ps(q3 + i + 8), x1); d1 = _mm256_fmadd_ps(t, t, d1);
	}
	out[0] = l2_finish_avx2(a0, a1, q0, x, i, dim);
	out[1] = l2_finish_avx2(b0, b1, q1, x, i, dim);
	out[2] = l2_finish_avx2(c0, c1, q2, x, i, dim);
	out[3] = l2_finish_avx2(d0, d1, q3, x, i, dim);
}
#endif

inline std::pair<L2x4Fn, L2x1Fn> l2_kernels() {
#if defined(BRINICLE_KNN_AVX2) && !defined(__AVX512F__)
	__builtin_cpu_init();
	if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return {l2_sqr_x4_avx2, l2_sqr_x1_avx2};
#endif
	return {l2_sqr_x4, l2_sqr_x1};
}

// The k nearest rows of X for every query, nearest first; of equal distances
// the lower row first. ``k`` must not exceed ``n``.
//
// X is read in blocks that fit the L2 cache, and every query of a batch is
// scored on a block before the next one is read, so X comes from memory once
// per batch instead of once per query. The threads share out the blocks, not
// the queries, so one query is spread over them too.
inline void brute_knn(const float* X, std::size_t n, std::size_t dim, const float* Q, std::size_t nq,
                      std::size_t k, int32_t* out_idx, float* out_dist, int n_jobs) {
	using Pair = std::pair<float, int32_t>;
	if (n == 0 || nq == 0 || k == 0) return;
	constexpr std::size_t kBatch = 256, kBlockBytes = 256 * 1024, kMinWork = 1 << 18;
	const std::size_t rows = std::max<std::size_t>(1, kBlockBytes / std::max<std::size_t>(1, dim * sizeof(float)));
	const std::ptrdiff_t blocks = static_cast<std::ptrdiff_t>((n + rows - 1) / rows);
	const auto [x4, x1] = l2_kernels();
	int threads = 1;
#ifdef _OPENMP
	threads = n_jobs > 0 ? n_jobs : omp_get_max_threads();
	// Below this, starting threads costs more than they save.
	if (n * dim * std::min(nq, kBatch) < kMinWork) threads = 1;
	threads = static_cast<int>(std::min<std::ptrdiff_t>(threads, blocks));
#endif
	std::vector<std::vector<Pair>> found(static_cast<std::size_t>(threads));

	for (std::size_t q0 = 0; q0 < nq; q0 += kBatch) {
		const std::size_t m = std::min(kBatch, nq - q0);
		const float* const Qb = Q + q0 * dim;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) if(threads > 1)
#endif
		{
			int me = 0;
#ifdef _OPENMP
			me = omp_get_thread_num();
#endif
			// Per query a max-heap of its k best so far, in one array.
			std::vector<Pair>& heaps = found[static_cast<std::size_t>(me)];
			heaps.assign(m * k, Pair{std::numeric_limits<float>::infinity(), std::numeric_limits<int32_t>::max()});
			auto offer = [&](std::size_t q, float d, std::size_t row) {
				Pair* const h = heaps.data() + q * k;
				if (d != d) d = std::numeric_limits<float>::infinity();  // NaN: as far as can be
				const Pair p{d, static_cast<int32_t>(row)};
				if (!(p < h[0])) return;
				std::size_t i = 0;  // replace the worst, and let the new one sink
				for (std::size_t c; (c = 2 * i + 1) < k; i = c) {
					if (c + 1 < k && h[c] < h[c + 1]) ++c;
					if (!(p < h[c])) break;
					h[i] = h[c];
				}
				h[i] = p;
			};
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
			for (std::ptrdiff_t b = 0; b < blocks; ++b) {
				const std::size_t lo = static_cast<std::size_t>(b) * rows, hi = std::min(n, lo + rows);
				std::size_t q = 0;
				for (; q + 4 <= m; q += 4) {
					const float* const qs[4] = {Qb + q * dim, Qb + (q + 1) * dim, Qb + (q + 2) * dim, Qb + (q + 3) * dim};
					float d[4];
					for (std::size_t r = lo; r < hi; ++r) {
						x4(qs, X + r * dim, dim, d);
						for (std::size_t i = 0; i < 4; ++i) offer(q + i, d[i], r);
					}
				}
				for (; q < m; ++q)
					for (std::size_t r = lo; r < hi; ++r) offer(q, x1(Qb + q * dim, X + r * dim, dim), r);
			}
		}
		std::vector<Pair> all;
		for (std::size_t q = 0; q < m; ++q) {
			all.clear();
			for (const auto& h : found)
				if (h.size() >= (q + 1) * k) all.insert(all.end(), h.begin() + q * k, h.begin() + (q + 1) * k);
			std::partial_sort(all.begin(), all.begin() + k, all.end());
			for (std::size_t i = 0; i < k; ++i) {
				out_dist[(q0 + q) * k + i] = all[i].first;
				out_idx[(q0 + q) * k + i] = all[i].second;
			}
		}
		for (auto& h : found) h.clear();
	}
}

class BruteForceKNN {
public:
	BruteForceKNN(const float* data, std::size_t n, std::size_t dim) noexcept
		: data_(data), n_(n), dim_(dim) {}

	// exact k‑NN of external query vector q.
	void query(const float* q,
			   std::size_t k,
			   std::vector<int>&   out_idx,
			   std::vector<float>& out_dist) const
	{
		if (n_ == 0 || k == 0) {
			out_idx.clear();
			out_dist.clear();
			return;
		}
		k = std::min(k, n_);

		using Pair = std::pair<float, int>;
		std::priority_queue<Pair, std::vector<Pair>, std::less<>> heap;
		heap = std::priority_queue<Pair, std::vector<Pair>, std::less<>>();

		for (std::size_t j = 0; j < n_; ++j) {
			const float d = l2_sqr(q, data_ + j * dim_, dim_);
			if (heap.size() < k) {
				heap.emplace(d, static_cast<int>(j));
			} else if (d < heap.top().first) {
				heap.pop();
				heap.emplace(d, static_cast<int>(j));
			}
		}

		out_idx.resize(k);
		out_dist.resize(k);
		for (std::size_t t = k; t-- > 0; ) {
			const auto& p = heap.top();
			out_idx[t]  = p.second;
			out_dist[t] = p.first;
			heap.pop();
		}
	}

	void all_knn(std::size_t k, std::vector<std::vector<int>>& indices) const {
		if (n_ == 0 || k == 0) {
			indices.clear();
			return;
		}
		k = std::min(k, n_ - 1); // exclude self
		indices.assign(n_, std::vector<int>(k));

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
		for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_); ++i) {
			std::priority_queue<std::pair<float,int>, std::vector<std::pair<float,int>>, std::less<>> heap;
			const float* xi = data_ + i * dim_;
			for (std::size_t j = 0; j < n_; ++j) {
				if (j == static_cast<std::size_t>(i)) continue; // skip self
				const float d = l2_sqr(xi, data_ + j * dim_, dim_);
				if (heap.size() < k) {
					heap.emplace(d, static_cast<int>(j));
				} else if (d < heap.top().first) {
					heap.pop();
					heap.emplace(d, static_cast<int>(j));
				}
			}
			for (std::size_t t = k; t-- > 0; ) {
				indices[i][t] = heap.top().second;
				heap.pop();
			}
		}
	}

private:
	const float* data_;      // pointer to row‑major (N×dim) float array (external lifecycle)
	std::size_t  n_;         // number of vectors
	std::size_t  dim_;       // dimensionality
};

}