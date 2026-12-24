#pragma once

#include <vector>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <queue>
#include <random>
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <string>
#include <malloc.h>
#include <stdint.h>

#include <fstream>
#include <sstream>
#include <filesystem>
#include <unordered_set>
#include <unordered_map>
#include <iostream>

#include "operations.h"
#include <sys/file.h>

#include <thread>
#include <atomic>
#include <mutex>
#include <shared_mutex>
#include <memory>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#if defined(__GNUC__) || defined(__clang__)
  #define PREFETCH_R(addr, lvl) __builtin_prefetch((addr), 0, (lvl))
#elif defined(_MSC_VER)
  #include <immintrin.h>
  #define PREFETCH_R(addr, lvl) _mm_prefetch(reinterpret_cast<const char*>(addr), _MM_HINT_T0)
#else
  #define PREFETCH_R(addr, lvl) ((void)0)
#endif

#define GHNSW_PREFETCH(addr) PREFETCH_R((addr), 1)


static inline size_t align_up(size_t x, size_t a) { return (x + (a - 1)) & ~(a - 1); }

static inline uint8_t* aligned_malloc64(size_t nbytes) {
#if defined(_MSC_VER)
	return reinterpret_cast<uint8_t*>(_aligned_malloc(nbytes, 64));
#else
	size_t padded = align_up(nbytes, 64);
	return reinterpret_cast<uint8_t*>(std::aligned_alloc(64, padded));
#endif
}
static inline void aligned_free64(void* p) {
#if defined(_MSC_VER)
	_aligned_free(p);
#else
	std::free(p);
#endif
}






namespace ghnsw {

// Distance between a and b. ctx carries the index's scorer config for the
// lexical and autocomplete scorers and is unused by the plain metrics.
using l2func_t = float(*)(const float* __restrict, const float* __restrict, std::size_t, const void*) noexcept;

template <float (*F)(const float*, const float*, std::size_t) noexcept>
inline float plain_scorer(const float* __restrict a, const float* __restrict b, std::size_t d, const void*) noexcept {
	return F(a, b, d);
}

// Scorer configs an index uses. Each Index keeps its own copy, so indexes with
// different lexical/autocomplete configs can share a process. The defaults are
// whatever the process-wide configs hold (ops::set_*_config), which keeps the
// old behaviour for callers that pass none.
struct ScorerConfigs {
	ops::LexicalScorerConfig lexical_build = ops::g_build_cfg;
	ops::LexicalScorerConfig lexical_search = ops::g_search_cfg;
	ops::AutocompleteScorerConfig autocomplete_build = ops::g_ac_build_cfg;
	ops::AutocompleteScorerConfig autocomplete_search = ops::g_ac_search_cfg;
};

using Pair = std::pair<float,uint32_t>;

struct Params {
	int M = 16;
	int ef_construction = 200;
	int ef_search = 64;
	uint64_t rng_seed = 124;
	int k_base = 2;
	uint32_t build_n_threads = 1;
	std::string save_path = "index.ghnsw";
	// Compressed copy of the vectors stored in the index file, used by
	// compressed search: "" (none) or "sq8" (8-bit scalar, l2 only).
	std::string quantization;
};

struct LexicalConfig {
	float build_title_weight    = 0.45f;
	float build_attr_weight     = 0.10f;
	float build_category_weight = 0.10f;
	float build_subcategory_weight = 0.15f;
	float build_vector_weight      = 0.20f;

	float build_category_penalty = 1.0f;

	float search_title_weight    = 0.45f;
	float search_attr_weight     = 0.10f;
	float search_category_weight = 0.10f;
	float search_subcategory_weight = 0.15f;
	float search_vector_weight      = 0.20f;

	float search_category_penalty = 1.0f;

	// build scorer title Tversky. (1,1) == Jaccard
	float build_title_alpha = 1.0f;
	float build_title_beta  = 1.0f;

	// search scorer title Tversky
	float search_title_alpha = 1.0f;
	float search_title_beta  = 0.06f;

	bool vector_normalized = false;
};

struct AutocompleteConfig {
	float search_length_penalty = 0.2f;
	float search_position_decay = 0.5f;

	float build_length_penalty = 0.2f;
	float build_position_decay = 0.5f;
};

struct MMapRegion {
	uint8_t* data = nullptr;
	std::size_t size = 0;
	int fd = -1;
	std::size_t last_flushed_offset = 0;

	MMapRegion() = default;
	~MMapRegion() { close(); }

	void close() noexcept {
		if (data && size) {
			::msync(data, size, MS_ASYNC);
			::munmap(data, size);
		}
		data = nullptr; 
		size = 0;
		last_flushed_offset = 0;
		if (fd >= 0) ::close(fd);
		fd = -1;
	}

	void flush_all() {
		if (!data || size == 0) return;

		::madvise(data, size, MADV_DONTNEED);
		// ::posix_fadvise(fd, 0, size, POSIX_FADV_DONTNEED);

		last_flushed_offset = size;
	}

	void open_readonly(const std::string& path) {
		close();
		fd = ::open(path.c_str(), O_RDONLY);
		if (fd < 0) {
			throw std::runtime_error("mmap: failed to open index file");
		}
		struct stat st{};
		if (::fstat(fd, &st) != 0) {
			::close(fd);
			throw std::runtime_error("mmap: fstat failed on index file");
		}
		if (st.st_size <= 0) {
			::close(fd);
			throw std::runtime_error("mmap: index file is empty");
		}
		size = static_cast<std::size_t>(st.st_size);
		void* p = map_readonly_hugepage_aligned(fd, size);
		if (p == MAP_FAILED) {
			int err = errno;  // Capture errno
			::close(fd);
			fd = -1;
			throw std::runtime_error("mmap failed: " + std::string(std::strerror(err)));
		}
		data = static_cast<uint8_t*>(p);
	}

	// Maps the whole file read-only at a 2 MB-aligned address and marks it
	// MADV_HUGEPAGE. Search touches the L0 block at random, so with 4 KB pages
	// nearly every neighbour is a dTLB miss and a page walk (~2200 walks per
	// SIFT-1M query at ef=64). With the hint, page-cache readahead on fault
	// allocates PMD-sized folios on filesystems with large-folio support
	// (ext4/xfs on recent kernels) and the kernel maps them with 2 MB entries,
	// which only happens if the virtual address is congruent to the file
	// offset modulo 2 MB, hence the aligned placement. It costs no memory and
	// does not change what is read. Pages the page cache already holds as
	// small folios (e.g. a file just written with write()) stay 4 KB mapped.
	static void* map_readonly_hugepage_aligned(int fd, std::size_t len) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
		constexpr std::size_t kHuge = std::size_t(2) << 20;
		if (len >= kHuge) {
			const std::size_t resv_len = len + kHuge;
			void* resv = ::mmap(nullptr, resv_len, PROT_NONE,
				MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
			if (resv != MAP_FAILED) {
				uint8_t* r = static_cast<uint8_t*>(resv);
				uint8_t* h = reinterpret_cast<uint8_t*>(align_up(reinterpret_cast<std::size_t>(r), kHuge));
				void* p = ::mmap(h, len, PROT_READ, MAP_SHARED | MAP_FIXED, fd, 0);
				if (p == MAP_FAILED) {
					::munmap(resv, resv_len);
				} else {
					if (h > r) ::munmap(r, (std::size_t)(h - r));
					const std::size_t mapped = align_up(len, (std::size_t)::sysconf(_SC_PAGESIZE));
					const std::size_t tail = (std::size_t)((r + resv_len) - (h + mapped));
					if (tail) ::munmap(h + mapped, tail);
					(void)::madvise(p, len, MADV_HUGEPAGE);  // best effort
					return p;
				}
			}
		}
#endif
		return ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
	}

};


struct MMapRW {
	uint8_t* data = nullptr;
	std::size_t size = 0;
	int fd = -1;

	~MMapRW() { close(); }

	void close() noexcept {
		if (data && size) {
			::msync(data, size, MS_SYNC);
			::madvise(data, size, MADV_DONTNEED);
			::munmap(data, size);
			// malloc_trim(0);
		}
		data = nullptr;
		size = 0;
		if (fd >= 0) {
			::fsync(fd);
			// Drop the written pages from the page cache. Only after munmap:
			// the kernel keeps pages that are still mapped. Besides freeing
			// memory, this lets the reader fault the file back in as large
			// folios, which MMapRegion maps with 2 MB pages (the written
			// copy stays in 4 KB pages until evicted).
			::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
			::close(fd);
		}
		fd = -1;
	}

	void flush_async() {
		if (!data || size == 0) return;
		::msync(data, size, MS_ASYNC);
		// ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
		// ::madvise(data, size, MADV_DONTNEED);
	}

	void create_rw(const std::string& path, std::size_t bytes) {
		close();

		fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
		if (fd < 0) throw std::runtime_error("mmaprw: open failed");

		if (::ftruncate(fd, (off_t)bytes) != 0) {
			close();
			throw std::runtime_error("mmaprw: ftruncate failed");
		}
		if (bytes == 0) {
			close();
			throw std::runtime_error("mmaprw: cannot map zero bytes");
		}

		void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
		if (p == MAP_FAILED) {
			int err = errno;
			std::cerr << "mmap failed with errno: " << err << std::endl;
			close();
			throw std::runtime_error("mmaprw failed: " + std::string(std::strerror(err)));
		}

		data = static_cast<uint8_t*>(p);
		size = bytes;
	}
};


#pragma pack(push, 1)
struct DiskHeader {
	static constexpr uint64_t kMagic   = 0x58444957534E4847ull;
	static constexpr uint32_t kVersion = 1;

	uint64_t magic;
	uint32_t version;
	uint32_t dim;
	uint64_t n;
	uint32_t M;
	uint32_t M0;
	uint32_t max_level;
	int32_t  entry_point;
	uint32_t k_base;
	uint32_t ef_search;

	uint64_t l0_offset;
	uint64_t l0_bytes;
	uint64_t l0_stride;
	uint64_t l0_off_links;
	uint64_t l0_off_vec;

	uint64_t levels_offset;
	uint64_t upper_base_offset;
	uint64_t up_deg_offset;
	uint64_t up_nbr_offset;
	uint64_t total_upper_blocks;

	uint64_t deleted_offset;
	uint64_t deleted_bytes;

	uint64_t extid_offsets_offset;
	uint64_t extid_data_offset;
	uint64_t extid_data_bytes;

	uint64_t num_inserts_since_build;
	uint64_t num_deletes_since_build;

	uint64_t reserved[4];
};
#pragma pack(pop)


class Index {
public:
	Index() = default;

	Index(const std::string& vectors_path,
		  const std::vector<std::string>& external_ids,
		  std::size_t dim,
		  const Params& param,
		  const std::string& tmp_prefix = "buildtmp",
		  const std::string& dist_func = "l2",
		  const ScorerConfigs* scorer_cfgs = nullptr)
	{
		P_ = param;
		n_ = external_ids.size();
		d_ = dim;
		M0_ = (size_t)(P_.M * 2);
		mult_ = 1 / std::log(1.0 * P_.M);

		if (param.build_n_threads < 1) throw std::runtime_error("fit: n threads must be >= 1");

		build_n_threads = param.build_n_threads;

		if (n_ == 0 || d_ == 0) throw std::runtime_error("fit: empty dataset");

		set_scorers_(dist_func, /*search_only=*/false, scorer_cfgs);
		if (quant_method_id(P_.quantization) == kQuantSQ8 && dist_func != "l2")
			throw std::runtime_error("quantization 'sq8' supports dist_func 'l2' only");

		external_ids_ = external_ids;
		if (external_ids_.size() != n_) {
			throw std::runtime_error("external_ids size mismatch with n");
		}

		external_to_internal_.reserve(n_);
		for (uint32_t i = 0; i < (uint32_t)n_; ++i) {
			const auto& eid = external_ids_[i];
			auto [it, inserted] = external_to_internal_.emplace(eid, i);
			if (!inserted) {
				throw std::runtime_error("duplicate external id: " + eid);
			}
		}

		deleted_.assign(n_, 0);
		num_inserts_since_build_ = 0;
		num_deletes_since_build_ = 0;

		vec_mmap_.open_readonly(vectors_path);
		const size_t need = (size_t)n_ * d_ * sizeof(float);
		if (vec_mmap_.size < need) throw std::runtime_error("vectors mmap: file too small");
		Xptr_ = reinterpret_cast<const float*>(vec_mmap_.data);
		build_disk_mode_ = true;

		level_.assign(n_, 0);
		upper_base_block_.assign(n_, 0);
		visited_tag_.assign(n_, 0);
		cur_tag_ = 1;

		level_generator_.seed(P_.rng_seed);
		precompute_levels_and_alloc_pools(tmp_prefix);
	}

	~Index() {
		if (l0_.base && l0_.owns) {
			aligned_free64(l0_.base);
			l0_.base = nullptr;
		}
	}

	// search-only constructor
	explicit Index(
		const std::string& index_path,
		int ef_search = 64,
		const std::string& dist_func = "l2",
		const ScorerConfigs* scorer_cfgs = nullptr
	) {

		set_scorers_(dist_func, /*search_only=*/true, scorer_cfgs);

		mmap_region_.open_readonly(index_path);
		if (mmap_region_.size < sizeof(DiskHeader))
		throw std::runtime_error("mmap index: file too small");

		const auto* hdr = reinterpret_cast<const DiskHeader*>(mmap_region_.data);
		if (hdr->magic != DiskHeader::kMagic)
		throw std::runtime_error("mmap index: bad magic");

		if (hdr->version != DiskHeader::kVersion)
		throw std::runtime_error("mmap index: version mismatch");

		n_          = (size_t)hdr->n;
		d_          = (size_t)hdr->dim;
		M0_         = (size_t)hdr->M0;
		max_level_  = (int)hdr->max_level;
		entry_point_= (int)hdr->entry_point;

		P_.M      = (int)hdr->M;
		P_.k_base = (int)hdr->k_base;

		visited_tag_.assign(n_, 0);
		cur_tag_ = 1;

		if (!hdr->l0_offset || !hdr->l0_bytes)
		throw std::runtime_error("mmap index: missing L0 block");
		if ((uint64_t)hdr->l0_offset + (uint64_t)hdr->l0_bytes > (uint64_t)mmap_region_.size)
		throw std::runtime_error("mmap index: L0 block out of range");

		l0_.base      = mmap_region_.data + hdr->l0_offset;
		l0_.bytes     = (size_t)hdr->l0_bytes;
		l0_.stride    = (size_t)hdr->l0_stride;
		l0_.off_links = (size_t)hdr->l0_off_links;
		l0_.off_vec   = (size_t)hdr->l0_off_vec;
		l0_.d         = hdr->dim;

		const int64_t maxm = (int64_t)hdr->M0;
		l0_.maxM = (maxm > 0) ? (uint32_t)maxm : (uint32_t)hdr->M0;



		l0_.owns  = false;
		l0_.ready = true;
		{
			// Bytes of the [deg][links...] region: up to the vector, or to the
			// end of the node block if the vector came first.
			const size_t link_end = (l0_.off_vec > l0_.off_links) ? l0_.off_vec : l0_.stride;
			const size_t link_bytes = link_end > l0_.off_links ? link_end - l0_.off_links : sizeof(uint32_t);
			l0_link_cap_ = link_bytes / sizeof(uint32_t);
			link_pf_lines_ = (link_bytes + 63) / 64;
			vec_pf_lines_ = (l0_.d * sizeof(float) + 63) / 64;
		}

		if (!hdr->levels_offset || !hdr->upper_base_offset || !hdr->up_deg_offset || !hdr->up_nbr_offset)
		throw std::runtime_error("mmap index: missing pooled upper-level offsets");

		total_upper_blocks_mmap_ = hdr->total_upper_blocks;

		auto in_range = [&](uint64_t off, uint64_t bytes) {
		return off <= (uint64_t)mmap_region_.size && bytes <= (uint64_t)mmap_region_.size - off;
		};

		const uint64_t levels_bytes = (uint64_t)n_ * sizeof(uint16_t);
		const uint64_t base_bytes   = (uint64_t)n_ * sizeof(uint32_t);
		const uint64_t deg_bytes    = (uint64_t)total_upper_blocks_mmap_ * sizeof(uint16_t);

		const uint64_t M = (uint64_t)P_.M;
		if (total_upper_blocks_mmap_ && M > (UINT64_MAX / total_upper_blocks_mmap_))
		throw std::runtime_error("mmap index: up_nbr size overflow");
		const uint64_t nbr_bytes = (uint64_t)total_upper_blocks_mmap_ * M * sizeof(uint32_t);

		if (!in_range(hdr->levels_offset, levels_bytes))       throw std::runtime_error("mmap index: levels out of range");
		if (!in_range(hdr->upper_base_offset, base_bytes))     throw std::runtime_error("mmap index: upper_base out of range");
		if (!in_range(hdr->up_deg_offset, deg_bytes))          throw std::runtime_error("mmap index: up_deg out of range");
		if (!in_range(hdr->up_nbr_offset, nbr_bytes))          throw std::runtime_error("mmap index: up_nbr out of range");

		levels_mmap_      = reinterpret_cast<const uint16_t*>(mmap_region_.data + hdr->levels_offset);
		upper_base_mmap_  = reinterpret_cast<const uint32_t*>(mmap_region_.data + hdr->upper_base_offset);
		up_deg_mmap_      = reinterpret_cast<const uint16_t*>(mmap_region_.data + hdr->up_deg_offset);
		up_nbr_mmap_      = reinterpret_cast<const uint32_t*>(mmap_region_.data + hdr->up_nbr_offset);

		P_.ef_search = (ef_search > 0) ? (uint32_t)ef_search : (uint32_t)hdr->ef_search;

		external_ids_.clear();
		external_to_internal_.clear();

		if (hdr->extid_offsets_offset && hdr->extid_data_offset) {
			const uint64_t offsets_bytes = (uint64_t)(n_ + 1) * sizeof(uint64_t);
			if (!in_range(hdr->extid_offsets_offset, offsets_bytes)) {
				throw std::runtime_error("mmap index: extid_offsets out of range");
			}
			const uint64_t* off = reinterpret_cast<const uint64_t*>(
				mmap_region_.data + hdr->extid_offsets_offset);

			const uint64_t data_bytes = hdr->extid_data_bytes;
			if (!in_range(hdr->extid_data_offset, data_bytes)) {
				throw std::runtime_error("mmap index: extid_data out of range");
			}
			const char* data = reinterpret_cast<const char*>(
				mmap_region_.data + hdr->extid_data_offset);

			if (off[n_] != data_bytes) {
				throw std::runtime_error("mmap index: extid_offsets[n] != extid_data_bytes");
			}

			external_ids_.resize(n_);
			external_to_internal_.reserve(n_);
			for (uint32_t i = 0; i < (uint32_t)n_; ++i) {
				uint64_t begin = off[i];
				uint64_t end   = off[i + 1];
				if (end < begin || end > data_bytes) {
					throw std::runtime_error("mmap index: bad extid offset range");
				}
				const size_t len = (size_t)(end - begin);
				external_ids_[i].assign(data + begin, len);

				auto [it, inserted] =
					external_to_internal_.emplace(external_ids_[i], i);
				if (!inserted) {
					throw std::runtime_error("duplicate external id in index file");
				}
			}
		} else {
			external_ids_.clear();
			external_to_internal_.clear();
		}

		num_inserts_since_build_ = hdr->num_inserts_since_build;
		num_deletes_since_build_ = hdr->num_deletes_since_build;

		deleted_.clear();

		if (hdr->deleted_offset && hdr->deleted_bytes) {
			const uint64_t bytes = hdr->deleted_bytes;
			if (bytes != (uint64_t)n_) throw std::runtime_error("mmap index: deleted_bytes != n");
			if (!in_range(hdr->deleted_offset, bytes)) throw std::runtime_error("mmap index: deleted flags out of range");

			deleted_mmap_ = mmap_region_.data + hdr->deleted_offset;
			any_deleted_ = std::any_of(deleted_mmap_, deleted_mmap_ + n_, [](uint8_t b) { return b != 0; });
		} else {
			deleted_mmap_ = nullptr;
		}

		map_quant_block_(hdr);

	}

	void fit() {
		if (build_n_threads > 1) {
		    fit_parallel(build_n_threads);
		    return;
		}

		for (size_t i = 0; i < n_; ++i) {
			insert(i);
			if (i%20000 == 0) {
				printf("ingested %ld points\n", i);
			}
		}

		save_mmap_from_pools(P_.save_path, /*copy_vectors=*/true);
		vec_mmap_.flush_all();
		pools_.l0_deg_map.close();
		pools_.l0_nbr_map.close();
		pools_.up_deg_map.close();
		pools_.up_nbr_map.close();
		vec_mmap_.close();
	}

	void fit_parallel(std::size_t num_threads = 0) {
	    if (n_ == 0) {
	        throw std::runtime_error("fit_parallel: empty dataset");
	    }

	    init_parallel_locks();

	    if (num_threads == 0) {
	        num_threads = std::thread::hardware_concurrency();
	    }

	    if (num_threads == 0) {
	        num_threads = 4;
	    }

	    num_threads = std::min<std::size_t>(num_threads, n_);

	    insert(0);

	    std::atomic<std::size_t> next_id{1};
	    std::atomic<std::size_t> done{1};

	    auto worker = [&]() {
	        while (true) {
	            std::size_t i = next_id.fetch_add(1, std::memory_order_relaxed);

	            if (i >= n_) {
	                break;
	            }

	            insert_parallel_safe(i);

	            std::size_t current_done = done.fetch_add(1, std::memory_order_relaxed) + 1;

	            if (current_done % 20000 == 0) {
	                std::cout << current_done << "\n";
	            }
	        }
	    };
	    std::vector<std::thread> threads;
	    threads.reserve(num_threads);

	    for (std::size_t t = 0; t < num_threads; ++t) {
	        threads.emplace_back(worker);
	    }

	    for (auto& th : threads) {
	        th.join();
	    }

	    save_mmap_from_pools(P_.save_path, /*copy_vectors=*/true);

	    vec_mmap_.flush_all();
	    pools_.l0_deg_map.close();
	    pools_.l0_nbr_map.close();
	    pools_.up_deg_map.close();
	    pools_.up_nbr_map.close();
	    
	    vec_mmap_.close();

	}

	// Search entry point for the managers: compressed (sq8 codes + exact
	// rerank) or the float search.
	std::vector<Pair> search(const float* q_in, int topk, int efs, bool compressed) {
		return compressed ? query_compressed(q_in, topk, efs) : query(q_in, topk, efs);
	}

	std::vector<Pair> query(const float* q_in, int topk, int efs) {
		const uint32_t k = (topk > 0 ? (uint32_t)topk : 0);
		const uint32_t ef = std::max<uint32_t>(efs, k);
		const bool del = any_deleted_;
		if (scorer_search_ == &plain_scorer<ops::l2_sqr>) {
			const L2Dist dist{};
			const FloatL0<L2Dist> l0s{this, q_in, dist};
			return del ? query_impl<true>(q_in, k, ef, dist, l0s) : query_impl<false>(q_in, k, ef, dist, l0s);
		}
		const GenericDist dist{scorer_search_, scorer_search_ctx_};
		const FloatL0<GenericDist> l0s{this, q_in, dist};
		return del ? query_impl<true>(q_in, k, ef, dist, l0s) : query_impl<false>(q_in, k, ef, dist, l0s);
	}

	// Distance functors for query_impl. L2Dist calls ops::l2_sqr directly so
	// it inlines (same arithmetic as plain_scorer<ops::l2_sqr>, so identical
	// results); every other scorer goes through the function pointer + ctx.
	struct L2Dist {
		inline float operator()(const float* a, const float* b, std::size_t d) const noexcept {
			return ops::l2_sqr(a, b, d);
		}
	};
	struct GenericDist {
		l2func_t f;
		const void* ctx;
		inline float operator()(const float* a, const float* b, std::size_t d) const noexcept {
			return f(a, b, d, ctx);
		}
	};

	// Prefetch schedule of the search loop. Every vector to be scored gets its
	// first cache line prefetched as soon as its id is known; its remaining
	// lines are prefetched kPfDist vectors ahead of the one being scored.
	// Measured on SIFT-1M / Fashion-MNIST: prefetching every line of every
	// neighbour up front issues more misses than the core keeps in flight
	// (slower, most of all at dim 784), one vector ahead is too short to
	// hide DRAM latency, and distances 4..8 are equal within noise. These
	// use prefetcht0 (locality 3): the lines are read within a few hundred
	// cycles, and prefetching into L2 only (t1/t2) was ~25% slower on SIFT.
	static constexpr uint32_t kPfDist = 4;

	inline void prefetch_links0(uint32_t id) const noexcept {
		const char* l = reinterpret_cast<const char*>(l0_.base + (size_t)id * l0_.stride + l0_.off_links);
		for (size_t j = 0; j < link_pf_lines_; ++j) PREFETCH_R(l + j * 64, 3);
	}
	inline void prefetch_vec0_head(uint32_t id) const noexcept {
		PREFETCH_R(vec0(id), 3);
	}
	inline void prefetch_vec0_tail(uint32_t id) const noexcept {
		const char* v = reinterpret_cast<const char*>(vec0(id));
		for (size_t j = 1; j < vec_pf_lines_; ++j) PREFETCH_R(v + j * 64, 3);
	}

	// kDel = the index may hold deleted nodes. Without deletions is_deleted()
	// is false for every valid id, so the tombstone lookups (a random read of
	// deleted_mmap_ per accepted neighbour) are skipped.
	// How layer 0 of query_impl scores and prefetches a node: the float
	// vectors (FloatL0) or the sq8 codes (SQ8L0, compressed search).
	template <class Dist>
	struct FloatL0 {
		static constexpr bool kRescoreEntry = false;
		const Index* ix; const float* q; Dist dist;
		inline float operator()(uint32_t id) const noexcept { return dist(q, ix->vec0(id), ix->l0_.d); }
		inline void head(uint32_t id) const noexcept { ix->prefetch_vec0_head(id); }
		inline void tail(uint32_t id) const noexcept { ix->prefetch_vec0_tail(id); }
	};

	template <bool kDel, class Dist, class L0>
	std::vector<Pair> query_impl(const float* q_in, const uint32_t topk, const uint32_t ef, const Dist dist, const L0& l0s) {
		QueryWorkspace& ws = query_workspace();
		ws.ensure_size(n_);
		ws.next_tag();
		ws.prepare_heaps(ef);
		ws.ensure_ids(l0_link_cap_);
		auto dead = [this](uint32_t id) noexcept { return kDel ? is_deleted(id) : (id >= n_); };
		uint32_t* const ids = ws.ids.data();

		uint32_t ep = entry_point_;
		float cur_dist = dist(q_in, vec0(ep), d_); // the order of feeding is really important for lexical case

		for (int l = max_level_; l > 0; --l) {
			bool changed = true;
			while (changed) {
				changed = false;
				auto [beg, end] = fetch_neighbors(l, ep);
				const uint32_t cnt = (uint32_t)(end - beg);
				for (uint32_t i = 0; i < cnt; ++i) prefetch_vec0_head(beg[i]);
				for (uint32_t i = 0; i < std::min(cnt, kPfDist); ++i) prefetch_vec0_tail(beg[i]);
				for (uint32_t i = 0; i < cnt; ++i) {
					if (i + kPfDist < cnt) prefetch_vec0_tail(beg[i + kPfDist]);
					const uint32_t nb = beg[i];
					float d_nb = dist(q_in, vec0(nb), d_);
					if (d_nb < cur_dist) {
						cur_dist = d_nb;
						ep = nb;
						changed = true;
					}
				}
			}
		}
		// Layer 0 may score on a different representation (compressed codes).
		if (L0::kRescoreEntry) cur_dist = l0s(ep);
		uint32_t alive_in_best = 0;

		ws.cand_heap.push_back({cur_dist, ep});
		std::push_heap(ws.cand_heap.begin(), ws.cand_heap.end(), MinByFirst{});

		ws.best_heap.push_back({cur_dist, ep});
		std::push_heap(ws.best_heap.begin(), ws.best_heap.end(), MaxByFirst{});

		if (!dead(ep)) {
			++alive_in_best;
		}

		ws.mark_visited(ep);
		float worst_best = cur_dist;
		uint8_t* const vis = ws.visited.data();
		const uint8_t tag = ws.tag;

		while (!ws.cand_heap.empty()) {
			if (alive_in_best >= topk && ws.best_heap.size() >= ef && ws.cand_heap.front().first > worst_best) break;

			std::pop_heap(ws.cand_heap.begin(), ws.cand_heap.end(), MinByFirst{});
			const uint32_t cand = ws.cand_heap.back().second;
			ws.cand_heap.pop_back();
			// Likely the next node to expand: start loading its links now.
			if (!ws.cand_heap.empty()) prefetch_links0(ws.cand_heap.front().second);

			auto [beg, end] = neighbors0(cand);
			if ((size_t)(end - beg) > l0_link_cap_) end = beg + l0_link_cap_;  // corrupt degree: don't overrun ids

			// Gather the unvisited neighbours (marking them, exactly as the
			// one-pass loop did) and start their loads, then score them in the
			// original order.
			uint32_t cnt = 0;
			for (const uint32_t* p = beg; p != end; ++p) {
				const uint32_t nb = *p;
				if (vis[nb] == tag) continue;
				vis[nb] = tag;
				ids[cnt++] = nb;
				l0s.head(nb);
			}
			for (uint32_t i = 0; i < std::min(cnt, kPfDist); ++i) l0s.tail(ids[i]);

			for (uint32_t i = 0; i < cnt; ++i) {
				if (i + kPfDist < cnt) l0s.tail(ids[i + kPfDist]);
				const uint32_t nb = ids[i];
				const float d_nb = l0s(nb);

				if (ws.best_heap.size() < ef || d_nb < worst_best) {
					ws.cand_heap.push_back({d_nb, nb});
					std::push_heap(ws.cand_heap.begin(), ws.cand_heap.end(), MinByFirst{});
					// Close candidates get expanded soon; fetch their links.
					prefetch_links0(nb);

					const bool nb_dead = dead(nb);

					if (!nb_dead || (alive_in_best >= topk)) {
						ws.best_heap.push_back({d_nb, nb});
						std::push_heap(ws.best_heap.begin(), ws.best_heap.end(), MaxByFirst{});
						if (!nb_dead) {
							++alive_in_best;
						}
						if (ws.best_heap.size() > ef) {
							std::pop_heap(ws.best_heap.begin(), ws.best_heap.end(), MaxByFirst{});
							Pair removed = ws.best_heap.back();
							ws.best_heap.pop_back();
							if (!dead(removed.second)) {
								if (alive_in_best > 0) {
									--alive_in_best;
								}
							}
						}
						worst_best = ws.best_heap.empty() ? std::numeric_limits<float>::infinity() : ws.best_heap.front().first;
					}

				}
			}
		}
		return ws.best_heap;
	}

	// ---- Compressed search (quantization = "sq8") ---------------------------
	//
	// An index built with quantization "sq8" stores, next to the float
	// vectors, a per-dimension 8-bit scalar-quantised code for every vector (d
	// bytes per node instead of 4d) plus the per-dimension min/scale. The block
	// is memory-mapped with the rest of the file. query_compressed() walks the
	// L0 graph scoring neighbours on the codes (2 cache lines per SIFT node
	// instead of 8) and rescores the final ef candidates with the exact float
	// vectors, so returned distances are exact; only which candidates are found
	// can differ from query(). l2 only.
	//
	// File: DiskHeader.reserved[0] = method (1 = sq8), reserved[1] = offset of
	// the block, reserved[2] = its size. Older readers ignore reserved, so the
	// format version is unchanged and files without the block load as before.
	static constexpr uint64_t kQuantSQ8 = 1;
	struct SQ8BlockHeader {
		uint32_t dim;
		uint32_t norm_inline;   // 1: per-node term stored in the code padding
		uint64_t stride;        // bytes per node code
		uint64_t params_off;    // float min[dim], scale[dim]   (from block start)
		uint64_t codes_off;     // n * stride                   (from block start)
		uint64_t norms_off;     // n floats if !norm_inline     (from block start)
	};

	static uint64_t quant_method_id(const std::string& name) {
		if (name.empty() || name == "none") return 0;
		if (name == "sq8") return kQuantSQ8;
		throw std::runtime_error("unknown quantization method: '" + name + "' (supported: sq8)");
	}

	bool has_compressed() const noexcept { return sq_codes_ != nullptr; }

	struct SQ8L0 {
		static constexpr bool kRescoreEntry = true;
		const uint8_t* codes; size_t stride; size_t d; size_t lines;
		const int16_t* qt; float qc; float two_alpha;
		const float* norms;  // null: stored inline after the code
		inline const uint8_t* code(uint32_t id) const noexcept { return codes + (size_t)id * stride; }
		inline float operator()(uint32_t id) const noexcept {
			const uint8_t* c = code(id);
			float nrm;
			if (!norms) std::memcpy(&nrm, c + d, sizeof(float));
			else nrm = norms[id];
			return qc + nrm - two_alpha * (float)sq8_dot(qt, c, d);
		}
		inline void head(uint32_t id) const noexcept { PREFETCH_R(code(id), 3); }
		inline void tail(uint32_t id) const noexcept {
			const char* c = reinterpret_cast<const char*>(code(id));
			for (size_t j = 1; j < lines; ++j) PREFETCH_R(c + j * 64, 3);
		}
	};

	// Compressed search: same search as query() (upper layers on the float
	// vectors), layer 0 on the sq8 codes, then the best `rerank` candidates
	// (0 = all ef) get their exact float distance.
	std::vector<Pair> query_compressed(const float* q_in, int topk, int efs, int rerank = 0) {
		if (!sq_codes_) throw std::runtime_error("compressed search: this index was built without quantization");
		const uint32_t k = (topk > 0 ? (uint32_t)topk : 0);
		const uint32_t ef = std::max<uint32_t>(efs, k);
		const size_t d = d_;
		// ||q - x||^2 ~= sum_j w_j (qs_j - c_j)^2 with w_j = s_j^2, qs_j = (q_j - min_j)/s_j
		//            = sum_j w_j qs_j^2 - 2 sum_j (w_j qs_j) c_j + sum_j w_j c_j^2.
		// The middle term is an integer dot product with w_j qs_j quantised
		// to int16; the last is stored per node.
		thread_local std::vector<int16_t> qt;
		qt.assign(align_up(d, 16), 0);
		double qconst = 0, vmax = 0;
		for (size_t j = 0; j < d; ++j) {
			const double qsj = (q_in[j] - sq_min_[j]) / sq_scale_[j];
			const double wj = (double)sq_scale_[j] * sq_scale_[j];
			qconst += wj * qsj * qsj;
			vmax = std::max(vmax, std::fabs(wj * qsj));
		}
		const double alpha = vmax > 0 ? vmax / sq_qmax_ : 1.0;
		for (size_t j = 0; j < d; ++j) {
			const double v = (double)sq_scale_[j] * (q_in[j] - sq_min_[j]);  // w_j * qs_j
			qt[j] = (int16_t)std::nearbyint(v / alpha);
		}
		const SQ8L0 l0s{sq_codes_, sq_stride_, d, (std::min(sq_stride_, d + 4) + 63) / 64,
						qt.data(), (float)qconst, (float)(2.0 * alpha),
						sq_norm_inline_ ? nullptr : sq_norm_};
		const L2Dist dist{};
		std::vector<Pair> out = any_deleted_ ? query_impl<true>(q_in, k, ef, dist, l0s)
											 : query_impl<false>(q_in, k, ef, dist, l0s);
		// exact rerank
		if (rerank > 0 && (size_t)rerank < out.size()) {
			std::nth_element(out.begin(), out.begin() + rerank, out.end());
			out.resize(rerank);
		}
		for (size_t i = 0; i < out.size(); ++i) {
			if (i + 1 < out.size()) PREFETCH_R(vec0(out[i + 1].second), 3);
			out[i].first = ops::l2_sqr(q_in, vec0(out[i].second), d);
		}
		return out;
	}

	// sum_j t_j * c_j, t int16 (zero padded to a multiple of 16), c uint8.
	static inline int32_t sq8_dot(const int16_t* t, const uint8_t* c, size_t d) noexcept {
		size_t j = 0;
		int32_t s = 0;
#if defined(__AVX2__)
		__m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
		for (; j + 32 <= d; j += 32) {
			__m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + j)));
			__m256i c1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + j + 16)));
			acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(c0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + j))));
			acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(c1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + j + 16))));
		}
		if (j + 16 <= d) {
			__m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + j)));
			acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(c0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + j))));
			j += 16;
		}
		__m256i acc = _mm256_add_epi32(acc0, acc1);
		__m128i x = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
		x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4E));
		x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0xB1));
		s = _mm_cvtsi128_si32(x);
#endif
		for (; j < d; ++j) s += (int32_t)t[j] * (int32_t)c[j];
		return s;
	}

	// Compressed-search state, pointing into the mapped file (null if none).
	const uint8_t* sq_codes_ = nullptr;
	const float* sq_min_ = nullptr;
	const float* sq_scale_ = nullptr;
	const float* sq_norm_ = nullptr;
	size_t sq_stride_ = 0;
	bool sq_norm_inline_ = false;
	int sq_qmax_ = 32767;

	struct QueryWorkspace {
		// One byte per node (1 MB for 1M nodes rather than 4 MB of uint32
		// tags). Wrapping every 255 queries costs one memset of n bytes.
		std::vector<uint8_t> visited;    // [n]
		uint8_t tag = 1;

		std::vector<Pair> cand_heap;     // min-heap by distance
		std::vector<Pair> best_heap;     // max-heap by distance
		std::vector<uint32_t> ids;       // unvisited neighbours of one node

		// The workspace is thread_local, so one thread shares it across every
		// Index it queries (main/delta segments, shards). Grow only: resizing on
		// every size change rewrote the whole array on each segment query.
		void ensure_size(std::size_t n) {
			if (visited.size() < n) {
				visited.assign(n, 0);
				tag = 1;
			}
		}

		inline void next_tag() {
			if (++tag == 0) {
				std::fill(visited.begin(), visited.end(), 0);
				tag = 1;
			}
		}

		inline bool is_visited(uint32_t u) const noexcept { return visited[u] == tag; }
		inline void mark_visited(uint32_t u) noexcept { visited[u] = tag; }

		inline void prepare_heaps(uint32_t ef) {
			cand_heap.clear();
			best_heap.clear();
			if (cand_heap.capacity() < ef) cand_heap.reserve(ef);
			if (best_heap.capacity() < ef + 1) best_heap.reserve(ef + 1);
		}

		inline void ensure_ids(std::size_t m) {
			if (ids.size() < m) ids.resize(m);
		}
	};

	// One workspace per thread, shared by every Index and every query_impl
	// instantiation the thread runs.
	static QueryWorkspace& query_workspace() {
		thread_local QueryWorkspace ws;
		return ws;
	}


	const Params& params() const { return P_; }
	int dim() const { return static_cast<int>(d_); }
	std::size_t size() const noexcept { return n_; }
	std::size_t active_size() const noexcept {
		size_t alive = 0;
		for (uint32_t i = 0; i < (uint32_t)n_; ++i) {
			if (!is_deleted(i)) ++alive;
		}
		return alive;
	}
	int max_level() const noexcept { return max_level_; }


	// The node of an external id; false when it is not here or is deleted.
	bool find_active(const std::string& external_id, uint32_t& internal) const {
		const auto it = external_to_internal_.find(external_id);
		if (it == external_to_internal_.end() || is_deleted(it->second)) return false;
		internal = it->second;
		return true;
	}

	// A node's stored vector, d floats (the float copy, also in a quantized index).
	const float* vector_of(uint32_t node) const { return vec0(node); }

	// The exact search distance from q to each of the nodes, without the graph.
	void distances(const float* q, const uint32_t* ids, std::size_t count, float* out) const {
		for (std::size_t i = 0; i < count; ++i) {
			if (i + 1 < count) { prefetch_vec0_head(ids[i + 1]); prefetch_vec0_tail(ids[i + 1]); }
			out[i] = scorer_search_(q, vec0(ids[i]), d_, scorer_search_ctx_);
		}
	}

	std::size_t mark_deleted_by_external_ids_and_persist(
		const std::string& index_path,
		const std::vector<std::string>& external_ids,
		std::vector<std::string>* not_found = nullptr)
	{
		std::vector<uint32_t> internal_ids;
		internal_ids.reserve(external_ids.size());

		for (const auto& eid : external_ids) {
			auto it = external_to_internal_.find(eid);
			if (it == external_to_internal_.end()) {
				if (not_found) not_found->push_back(eid);
				continue;
			}
			internal_ids.push_back(it->second);
		}

		if (internal_ids.empty()) return 0;

		std::sort(internal_ids.begin(), internal_ids.end());
		internal_ids.erase(std::unique(internal_ids.begin(), internal_ids.end()), internal_ids.end());


		std::size_t newly_deleted = persist_deleted_and_counters_inplace(index_path, internal_ids);

		if (!deleted_mmap_) {
			for (uint32_t id : internal_ids) {
				if (id < deleted_.size()) deleted_[id] = 1;
			}
		}
		any_deleted_ = true;

		num_deletes_since_build_ += newly_deleted;
		return newly_deleted;
	}


	std::size_t persist_deleted_and_counters_inplace(
		const std::string& index_path,
		const std::vector<uint32_t>& internal_ids) const
	{
		int fd = ::open(index_path.c_str(), O_RDWR | O_CLOEXEC);
		if (fd < 0) throw std::runtime_error("persist: open failed");

		if (::flock(fd, LOCK_EX) != 0) { ::close(fd); throw std::runtime_error("persist: flock failed"); }

		DiskHeader hdr{};
		if (::pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
			::flock(fd, LOCK_UN); ::close(fd);
			throw std::runtime_error("persist: pread header failed");
		}

		if (hdr.magic != DiskHeader::kMagic || hdr.version != DiskHeader::kVersion) {
			::flock(fd, LOCK_UN); ::close(fd);
			throw std::runtime_error("persist: bad header");
		}

		if (hdr.deleted_offset == 0 || hdr.deleted_bytes != (uint64_t)n_) {
			::flock(fd, LOCK_UN); ::close(fd);
			throw std::runtime_error("persist: deleted region mismatch");
		}

		std::size_t newly_deleted = 0;

		for (uint32_t id : internal_ids) {
			if (id >= n_) continue;
			const uint64_t off = hdr.deleted_offset + (uint64_t)id;

			uint8_t cur = 0;
			if (::pread(fd, &cur, 1, (off_t)off) != 1) {
				::flock(fd, LOCK_UN); ::close(fd);
				throw std::runtime_error("persist: pread deleted byte failed");
			}

			if (cur == 0) {
				uint8_t one = 1;
				if (::pwrite(fd, &one, 1, (off_t)off) != 1) {
					::flock(fd, LOCK_UN); ::close(fd);
					throw std::runtime_error("persist: pwrite deleted byte failed");
				}
				++newly_deleted;
			}
		}

		if (::fdatasync(fd) != 0) {
			::flock(fd, LOCK_UN); ::close(fd);
			throw std::runtime_error("persist: fdatasync failed");
		}

		hdr.num_deletes_since_build += newly_deleted;

		if (::pwrite(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
			::flock(fd, LOCK_UN); ::close(fd);
			throw std::runtime_error("persist: pwrite header failed");
		}

		if (::fsync(fd) != 0) {
			::flock(fd, LOCK_UN); ::close(fd);
			throw std::runtime_error("persist: fsync failed");
		}

		::flock(fd, LOCK_UN);
		::close(fd);
		return newly_deleted;
	}


	uint64_t num_inserts_since_build() const noexcept {
		return num_inserts_since_build_;
	}

	uint64_t num_deletes_since_build() const noexcept {
		return num_deletes_since_build_;
	}

	void set_num_inserts_since_build(int n) noexcept {
		// this should be permanent
		num_inserts_since_build_ += n;
	}

	void set_num_deletes_since_build(int n) noexcept {
		// this should be permanent
		num_deletes_since_build_ += n;
	}


	inline bool is_deleted(uint32_t id) const noexcept {
		if (id >= n_) return true;
		if (deleted_mmap_) return deleted_mmap_[id] != 0;
		if (deleted_.size() == n_) return deleted_[id] != 0;
		return false;
	}

	static inline void fsync_dir_of(const std::string& path) {
		auto slash = path.find_last_of('/');
		std::string dir = (slash == std::string::npos) ? "." : path.substr(0, slash);
		int dfd = ::open(dir.c_str(), O_DIRECTORY | O_RDONLY);
		if (dfd >= 0) { ::fsync(dfd); ::close(dfd); }
	}

	static inline void atomic_replace_file(const std::string& tmp, const std::string& dst) {
		if (::rename(tmp.c_str(), dst.c_str()) != 0)
			throw std::runtime_error("rename failed: " + std::string(std::strerror(errno)));
		fsync_dir_of(dst);
	}

	const uint8_t* deleted_mmap_ = nullptr;
	// True once any node may be deleted. query() takes a path without the
	// tombstone checks while it is false. Computed when the file is mapped
	// and set by mark_deleted_by_external_ids_and_persist; deletions made by
	// another process show up after a reload (the managers reload on a file
	// stamp change).
	bool any_deleted_ = false;
	size_t l0_link_cap_ = 0;   // uint32 slots in an L0 links region
	size_t vec_pf_lines_ = 0;  // cache lines per L0 vector
	size_t link_pf_lines_ = 0; // cache lines per L0 links region

	const std::vector<std::string>& external_ids() const noexcept { return external_ids_; }
	const std::string& external_id(uint32_t internal) const {
		if (internal >= n_) throw std::runtime_error("external_id: OOB");
		return external_ids_.at(internal);
	}

	void export_alive_vectors_to_file(
		const std::string& out_vectors_path,
		std::vector<std::string>& out_external_ids) const
	{
		if (!l0_.ready) throw std::runtime_error("export_alive_vectors_to_file: L0 not ready");
		if (d_ == 0) throw std::runtime_error("export_alive_vectors_to_file: dim=0");

		size_t alive = 0;
		for (uint32_t i = 0; i < (uint32_t)n_; ++i) if (!is_deleted(i)) ++alive;

		int fd = ::open(out_vectors_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
		if (fd < 0) throw std::runtime_error("export: open failed");

		const size_t out_bytes = alive * d_ * sizeof(float);
		if (::ftruncate(fd, (off_t)out_bytes) != 0) { ::close(fd); throw std::runtime_error("export: ftruncate failed"); }

		if (out_bytes == 0) {
			::close(fd);
			return;
			// throw std::runtime_error("export: cannot map zero bytes");
		}
		void* p = ::mmap(nullptr, out_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
		if (p == MAP_FAILED) {
			::close(fd);
			int err = errno;
			std::cerr << "mmap failed with errno: " << err << std::endl;
			throw std::runtime_error("export: mmap failed: " + std::string(std::strerror(err)));
		}

		float* dst = reinterpret_cast<float*>(p);

		out_external_ids.clear();
		out_external_ids.reserve(alive);

		size_t w = 0;
		for (uint32_t i = 0; i < (uint32_t)n_; ++i) {
			if (is_deleted(i)) continue;
			std::memcpy(dst + w * d_, vec0(i), d_ * sizeof(float));
			out_external_ids.push_back(external_ids_.at(i));
			++w;
		}

		::msync(p, out_bytes, MS_SYNC);
		::munmap(p, out_bytes);
		::close(fd);
		fsync_dir_of(out_vectors_path);
	}

private:

	std::mutex entry_mutex_;

	static constexpr size_t kGraphLockStripes = 65536;
	std::unique_ptr<std::shared_mutex[]> graph_locks_;

	void init_parallel_locks() {
	    if (!graph_locks_) {
	        graph_locks_ = std::make_unique<std::shared_mutex[]>(kGraphLockStripes);
	    }
	}

	inline std::shared_mutex& graph_lock(uint32_t id) noexcept {
	    return graph_locks_[id % kGraphLockStripes];
	}

	std::vector<std::string> external_ids_;

	std::unordered_map<std::string, uint32_t> external_to_internal_;

	std::vector<uint8_t> deleted_;

	uint64_t num_inserts_since_build_ = 0;
	uint64_t num_deletes_since_build_ = 0;

	MMapRegion vec_mmap_;
	const float* Xptr_ = nullptr;
	bool build_disk_mode_ = false;

	struct BuildPools {
		MMapRW l0_deg_map, l0_nbr_map;
		MMapRW up_deg_map, up_nbr_map;

		uint16_t* l0_deg = nullptr;   // [n]
		uint32_t* l0_nbr = nullptr;   // [n * M0]

		uint16_t* up_deg = nullptr;   // [total_upper_blocks]
		uint32_t* up_nbr = nullptr;   // [total_upper_blocks * M]

		uint64_t total_upper_blocks = 0;
	} pools_;

	inline const float* vecX(uint32_t id) const noexcept {
		return Xptr_ + (size_t)id * d_;
	}

	std::vector<uint32_t> upper_base_block_;

	void precompute_levels_and_alloc_pools(const std::string& tmp_prefix) {

		uint64_t total_blocks = 0;
		int maxL = 0;

		for (size_t i = 0; i < n_; ++i) {
			int lv;
			if (preset_levels_.size() == n_) {
				lv = std::max(0, preset_levels_[i]);
			} else {
				lv = get_random_level(mult_);
			}
			level_[i] = lv;
			maxL = std::max(maxL, lv);

			upper_base_block_[i] = (uint32_t)total_blocks;
			total_blocks += (lv >= 1) ? (uint64_t)lv : 0;
		}

		pools_.total_upper_blocks = total_blocks;

		pools_.l0_deg_map.create_rw(tmp_prefix + ".l0deg", n_ * sizeof(uint16_t));
		pools_.l0_nbr_map.create_rw(tmp_prefix + ".l0nbr", (size_t)n_ * M0_ * sizeof(uint32_t));

		pools_.l0_deg = reinterpret_cast<uint16_t*>(pools_.l0_deg_map.data);
		pools_.l0_nbr = reinterpret_cast<uint32_t*>(pools_.l0_nbr_map.data);

		std::memset(pools_.l0_deg, 0, n_ * sizeof(uint16_t));

		if (total_blocks > 0) {
			pools_.up_deg_map.create_rw(tmp_prefix + ".updeg", (size_t)total_blocks * sizeof(uint16_t));
			pools_.up_nbr_map.create_rw(tmp_prefix + ".upnbr", (size_t)total_blocks * (size_t)P_.M * sizeof(uint32_t));
			pools_.up_deg = reinterpret_cast<uint16_t*>(pools_.up_deg_map.data);
			pools_.up_nbr = reinterpret_cast<uint32_t*>(pools_.up_nbr_map.data);
			std::memset(pools_.up_deg, 0, (size_t)total_blocks * sizeof(uint16_t));
		} else {
			pools_.up_deg = nullptr;
			pools_.up_nbr = nullptr;
		}

		max_level_ = -1;
		entry_point_ = -1;
	}

	void insert(std::size_t i){
		int clevel = level_[i];

		if (entry_point_ == -1) {
			entry_point_ = static_cast<int>(i);
			max_level_ = clevel;
			return;
		}
		const float* qi = vecX((uint32_t)i);

		uint32_t ep = static_cast<uint32_t>(entry_point_);
		float cur_dist = score_build_(qi, vecX(ep), d_);
		for (int l = max_level_; l > clevel; --l)
		{
			bool changed = true;
			while (changed) {
				changed = false;
				auto [beg, end] = neighbors_build(ep, l);
				for (const uint32_t* p = beg; p != end; ++p) {
					uint32_t nb = *p;
					if (is_deleted(nb)) continue;
					float d = score_build_(qi, vecX(nb), d_);
					if (d < cur_dist) {
						cur_dist = d; ep = nb; changed = true;
					}
				}
			}
		}
		for (int l = std::min(clevel, max_level_); l >= 0; --l)
		{
			++cur_tag_;
			if (cur_tag_ == 0) {
				std::fill(visited_tag_.begin(), visited_tag_.end(), 0);
				cur_tag_ = 1;
			}
			auto mark_visited = [&](uint32_t u) {
				visited_tag_[u] = cur_tag_;
			};
			auto is_visited = [&](uint32_t u) -> bool {
				return visited_tag_[u] == cur_tag_;
			};

			std::priority_queue<Pair> cand_heap;
			std::priority_queue<Pair> best_heap;
			mark_visited(ep);
			cur_dist = score_build_(qi, vecX(ep), d_);
			cand_heap.emplace(-cur_dist, ep);
			best_heap.emplace(cur_dist, ep);
			float worst_best = cur_dist;
			while (!cand_heap.empty()) {
				float bestCandDist = -cand_heap.top().first; // convert back to +dist
				if (best_heap.size() == (size_t)P_.ef_construction && bestCandDist > worst_best)
					break;
				auto [d_cand, cand] = cand_heap.top(); cand_heap.pop(); d_cand = -d_cand;

				auto [beg, end] = neighbors_build(cand, l);
				for (const uint32_t* p = beg; p != end; ++p) {
					uint32_t nb = *p;
					if (is_visited(nb) or is_deleted(nb)) continue;
					mark_visited(nb);
					float d_nb = score_build_(qi, vecX(nb), d_);
					if (best_heap.size() < P_.ef_construction || worst_best > d_nb) {
						cand_heap.emplace(-d_nb, nb);
						best_heap.emplace(d_nb, nb);
						if (best_heap.size() > P_.ef_construction) {
							best_heap.pop();
						}
						worst_best = best_heap.top().first;
					}
				}
			}
			std::vector<Pair> candlist;
			candlist.reserve(best_heap.size());
			while (!best_heap.empty()) {
				candlist.push_back(best_heap.top());
				best_heap.pop();
			}
			std::sort(candlist.begin(), candlist.end(), [](const Pair& a, const Pair& b){
				return a.first < b.first;
			});
			ep = candlist.front().second;
			const std::size_t cap = (l == 0) ? M0_ : static_cast<std::size_t>(P_.M);
			std::vector<unsigned int> cids;
			cids.reserve(candlist.size());
			for (auto& p : candlist) cids.push_back(p.second);

			auto neighbors = heuristic2(static_cast<uint32_t>(i), cids, cap);
			link_bidirectional(static_cast<unsigned int>(i), neighbors, l);
		}
		if (clevel > max_level_) {
			entry_point_ = static_cast<int>(i);
			max_level_ = clevel;
		}
	}

	struct InsertWorkspace {
	    std::vector<uint32_t> visited;
	    uint32_t tag = 1;

	    std::vector<uint32_t> neighbors_buf;

	    std::vector<Pair> cand_heap;
	    std::vector<Pair> best_heap;
	    std::vector<Pair> candlist;
	    std::vector<uint32_t> cids;

	    void ensure_size(std::size_t n, std::size_t ef_construction) {
	        if (visited.size() != n) {
	            visited.assign(n, 0);
	            tag = 1;
	        }

	        if (cand_heap.capacity() < ef_construction) {
	            cand_heap.reserve(ef_construction);
	        }

	        if (best_heap.capacity() < ef_construction + 1) {
	            best_heap.reserve(ef_construction + 1);
	        }

	        neighbors_buf.clear();
	        cand_heap.clear();
	        best_heap.clear();
	        candlist.clear();
	        cids.clear();
	    }

	    void next_tag() {
	        ++tag;
	        if (tag == 0) {
	            std::fill(visited.begin(), visited.end(), 0);
	            tag = 1;
	        }
	    }

	    inline bool is_visited(uint32_t u) const noexcept {
	        return visited[u] == tag;
	    }

	    inline void mark_visited(uint32_t u) noexcept {
	        visited[u] = tag;
	    }
	};

	inline void copy_neighbors_build_locked(
	    uint32_t u,
	    int l,
	    std::vector<uint32_t>& out
	) {
	    std::shared_lock<std::shared_mutex> lock(graph_lock(u));

	    auto [beg, end] = neighbors_build(u, l);
	    out.assign(beg, end);
	}

	inline void push_unique_prune_locked(uint32_t u, int l, uint32_t x) {
	    std::unique_lock<std::shared_mutex> lock(graph_lock(u));
	    push_unique_prune(u, l, x);
	}

	void link_bidirectional_locked(
	    uint32_t src,
	    const std::vector<uint32_t>& dests,
	    int level
	) {
	    for (uint32_t d : dests) {
	        if (d == src) continue;
	        if (is_deleted(d)) continue;

	        push_unique_prune_locked(src, level, d);
	        push_unique_prune_locked(d, level, src);
	    }
	}

	void insert_parallel_safe(std::size_t i) {
	    thread_local InsertWorkspace ws;
	    ws.ensure_size(n_, (std::size_t)P_.ef_construction);

	    const int clevel = level_[i];
	    const float* qi = vecX((uint32_t)i);

	    int local_entry;
	    int local_max_level;

	    // A node that raises the max level keeps the lock for its whole insert,
	    // so two such nodes are never in flight together. Otherwise the one that
	    // loses the publish keeps no links on its levels above the max level it
	    // read, and stays unreachable there.
	    std::unique_lock<std::mutex> entry_lock(entry_mutex_);
	    local_entry = entry_point_;
	    local_max_level = max_level_;
	    if (clevel <= local_max_level) {
	        entry_lock.unlock();
	    }

	    if (local_entry < 0) {
	        throw std::runtime_error("insert_parallel_safe: entry point not initialized");
	    }

	    uint32_t ep = static_cast<uint32_t>(local_entry);
	    float cur_dist = score_build_(qi, vecX(ep), d_);

	    for (int l = local_max_level; l > clevel; --l) {
	        bool changed = true;

	        while (changed) {
	            changed = false;

	            copy_neighbors_build_locked(ep, l, ws.neighbors_buf);

	            for (uint32_t nb : ws.neighbors_buf) {
	                if (is_deleted(nb)) continue;

	                float d = score_build_(qi, vecX(nb), d_);

	                if (d < cur_dist) {
	                    cur_dist = d;
	                    ep = nb;
	                    changed = true;
	                }
	            }
	        }
	    }

	    for (int l = std::min(clevel, local_max_level); l >= 0; --l) {
	        ws.next_tag();

	        ws.cand_heap.clear();
	        ws.best_heap.clear();
	        ws.candlist.clear();
	        ws.cids.clear();

	        cur_dist = score_build_(qi, vecX(ep), d_);

	        ws.mark_visited(ep);

	        ws.cand_heap.push_back({cur_dist, ep});
	        std::push_heap(ws.cand_heap.begin(), ws.cand_heap.end(), MinByFirst{});

	        ws.best_heap.push_back({cur_dist, ep});
	        std::push_heap(ws.best_heap.begin(), ws.best_heap.end(), MaxByFirst{});

	        float worst_best = cur_dist;

	        while (!ws.cand_heap.empty()) {
	            const float best_cand_dist = ws.cand_heap.front().first;

	            if (
	                ws.best_heap.size() == (size_t)P_.ef_construction &&
	                best_cand_dist > worst_best
	            ) {
	                break;
	            }

	            std::pop_heap(ws.cand_heap.begin(), ws.cand_heap.end(), MinByFirst{});
	            const uint32_t cand = ws.cand_heap.back().second;
	            ws.cand_heap.pop_back();

	            copy_neighbors_build_locked(cand, l, ws.neighbors_buf);

	            for (uint32_t nb : ws.neighbors_buf) {
	                if (ws.is_visited(nb)) continue;
	                if (is_deleted(nb)) continue;

	                ws.mark_visited(nb);

	                float d_nb = score_build_(qi, vecX(nb), d_);

	                if (
	                    ws.best_heap.size() < (size_t)P_.ef_construction ||
	                    d_nb < worst_best
	                ) {
	                    ws.cand_heap.push_back({d_nb, nb});
	                    std::push_heap(ws.cand_heap.begin(), ws.cand_heap.end(), MinByFirst{});

	                    ws.best_heap.push_back({d_nb, nb});
	                    std::push_heap(ws.best_heap.begin(), ws.best_heap.end(), MaxByFirst{});

	                    if (ws.best_heap.size() > (size_t)P_.ef_construction) {
	                        std::pop_heap(ws.best_heap.begin(), ws.best_heap.end(), MaxByFirst{});
	                        ws.best_heap.pop_back();
	                    }

	                    worst_best = ws.best_heap.front().first;
	                }
	            }
	        }

	        ws.candlist.clear();
	        ws.candlist.reserve(ws.best_heap.size());

	        while (!ws.best_heap.empty()) {
	            std::pop_heap(ws.best_heap.begin(), ws.best_heap.end(), MaxByFirst{});
	            ws.candlist.push_back(ws.best_heap.back());
	            ws.best_heap.pop_back();
	        }

	        std::sort(
	            ws.candlist.begin(),
	            ws.candlist.end(),
	            [](const Pair& a, const Pair& b) {
	                return a.first < b.first;
	            }
	        );

	        if (!ws.candlist.empty()) {
	            ep = ws.candlist.front().second;
	        }

	        const std::size_t cap = (l == 0)
	            ? M0_
	            : static_cast<std::size_t>(P_.M);

	        ws.cids.clear();
	        ws.cids.reserve(ws.candlist.size());

	        for (const auto& p : ws.candlist) {
	            ws.cids.push_back(p.second);
	        }

	        auto neighbors = heuristic2(
	            static_cast<uint32_t>(i),
	            ws.cids,
	            cap
	        );

	        link_bidirectional_locked(
	            static_cast<uint32_t>(i),
	            neighbors,
	            l
	        );
	    }

	    // Publish as new entry point only after links exist.
	    if (clevel > local_max_level) {
	        // entry_lock is still held here.
	        entry_point_ = static_cast<int>(i);
	        max_level_ = clevel;
	    }
	}

	void save_mmap_from_pools(const std::string& path, bool copy_vectors) const {
		if (entry_point_ < 0) throw std::runtime_error("save: empty index");

		DiskHeader hdr{};
		hdr.magic       = DiskHeader::kMagic;
		hdr.version     = DiskHeader::kVersion;
		hdr.dim         = (uint32_t)d_;
		hdr.n           = (uint64_t)n_;
		hdr.M           = (uint32_t)P_.M;
		hdr.M0          = (uint32_t)M0_;
		hdr.max_level   = (uint32_t)max_level_;
		hdr.entry_point = (int32_t)entry_point_;
		hdr.k_base      = (uint32_t)P_.k_base;
		hdr.ef_search   = (uint32_t)P_.ef_search;
		hdr.total_upper_blocks = pools_.total_upper_blocks;

		hdr.num_inserts_since_build = num_inserts_since_build_;
		hdr.num_deletes_since_build = num_deletes_since_build_;

		std::vector<uint64_t> extid_offsets;
		uint64_t extid_data_bytes = 0;
		if (!external_ids_.empty()) {
			if (external_ids_.size() != n_) {
				throw std::runtime_error("save: external_ids_ size mismatch with n");
			}
			extid_offsets.resize(n_ + 1);
			uint64_t cur = 0;
			for (size_t i = 0; i < n_; ++i) {
				extid_offsets[i] = cur;
				cur += (uint64_t)external_ids_[i].size();
			}
			extid_offsets[n_] = cur;
			extid_data_bytes = cur;
		}
		hdr.extid_data_bytes = extid_data_bytes;

		const uint32_t maxM0 = (uint32_t)(M0_);
		size_t links_bytes = sizeof(uint32_t) + (size_t)maxM0 * sizeof(uint32_t);
		size_t links_aln   = align_up(links_bytes, 64);
		size_t vec_bytes   = copy_vectors ? align_up((size_t)d_ * sizeof(float), 64) : 0;

		hdr.l0_off_links = 0;
		hdr.l0_off_vec   = links_aln;
		hdr.l0_stride    = links_aln + vec_bytes;
		hdr.l0_bytes     = (uint64_t)((size_t)n_ * (size_t)hdr.l0_stride);

		size_t offset = align_up(sizeof(DiskHeader), 4096);
		hdr.l0_offset = offset;
		offset = align_up(offset + (size_t)hdr.l0_bytes, 4096);

		// levels[n]
		hdr.levels_offset = offset;
		offset += n_ * sizeof(uint16_t);            // or uint8_t
		offset = align_up(offset, 4096);

		// upper_base_block[n]
		hdr.upper_base_offset = offset;
		offset += n_ * sizeof(uint32_t);
		offset = align_up(offset, 4096);

		// up_deg[total_blocks]
		hdr.up_deg_offset = offset;
		offset += (size_t)hdr.total_upper_blocks * sizeof(uint16_t);
		offset = align_up(offset, 4096);

		// up_nbr[total_blocks * M]
		hdr.up_nbr_offset = offset;
		offset += (size_t)hdr.total_upper_blocks * (size_t)P_.M * sizeof(uint32_t);
		offset = align_up(offset, 4096);

		// deleted[n] byte flags
		hdr.deleted_offset = offset;
		hdr.deleted_bytes  = (uint64_t)n_;
		offset += n_;
		offset = align_up(offset, 4096);

		// extid_offsets[n+1] (if any)
		if (!external_ids_.empty()) {
			hdr.extid_offsets_offset = offset;
			offset += (size_t)(n_ + 1) * sizeof(uint64_t);
			offset = align_up(offset, 4096);

			// extid_data
			hdr.extid_data_offset = offset;
			offset += (size_t)hdr.extid_data_bytes;
			offset = align_up(offset, 4096);
		} else {
			hdr.extid_offsets_offset = 0;
			hdr.extid_data_offset   = 0;
		}

		// compressed-search block
		const uint64_t quant = quant_method_id(P_.quantization);
		SQ8BlockHeader qh{};
		if (quant == kQuantSQ8) {
			if (!copy_vectors) throw std::runtime_error("save: sq8 needs the vectors");
			qh.dim = (uint32_t)d_;
			qh.stride = align_up(d_ + sizeof(float), 64);
			qh.norm_inline = (qh.stride - d_ >= sizeof(float)) ? 1u : 0u;
			qh.params_off = align_up(sizeof(SQ8BlockHeader), 64);
			qh.codes_off = align_up(qh.params_off + 2 * d_ * sizeof(float), 4096);
			uint64_t end = qh.codes_off + (uint64_t)n_ * qh.stride;
			if (!qh.norm_inline) {
				qh.norms_off = align_up(end, 64);
				end = qh.norms_off + (uint64_t)n_ * sizeof(float);
			}
			hdr.reserved[0] = quant;
			hdr.reserved[1] = offset;
			hdr.reserved[2] = end;
			offset = align_up(offset + (size_t)end, 4096);
		}

		const size_t total_size = offset;

		MMapRW out;
		out.create_rw(path, total_size);
		uint8_t* base = out.data;

		std::memcpy(base, &hdr, sizeof(DiskHeader));

		for (uint32_t id = 0; id < (uint32_t)n_; ++id) {
			uint8_t* node = base + (size_t)hdr.l0_offset + (size_t)id * (size_t)hdr.l0_stride;

			uint32_t deg = (uint32_t)std::min<size_t>(pools_.l0_deg[id], maxM0);
			*reinterpret_cast<uint32_t*>(node + hdr.l0_off_links) = deg;

			uint32_t* ids = reinterpret_cast<uint32_t*>(node + hdr.l0_off_links + sizeof(uint32_t));
			if (deg) {
				const uint32_t* src = pools_.l0_nbr + (size_t)id * M0_;
				std::memcpy(ids, src, (size_t)deg * sizeof(uint32_t));
			}

			if (copy_vectors) {
				float* dstv = reinterpret_cast<float*>(node + hdr.l0_off_vec);
				const float* srcv = vecX(id);
				std::memcpy(dstv, srcv, (size_t)d_ * sizeof(float));
			}
		}

		auto* lvl = reinterpret_cast<uint16_t*>(base + hdr.levels_offset);
		for (size_t i = 0; i < n_; ++i) {
			int v = level_[i];
			if (v < 0) v = 0;
			if (v > 65535) throw std::runtime_error("level too large");
			lvl[i] = (uint16_t)v;
		}

		// upper_base_block
		std::memcpy(base + hdr.upper_base_offset,
				  upper_base_block_.data(),
				  n_ * sizeof(uint32_t));

		std::memcpy(base + hdr.up_deg_offset,
				  pools_.up_deg,
				  (size_t)hdr.total_upper_blocks * sizeof(uint16_t));

		std::memcpy(base + hdr.up_nbr_offset,
				  pools_.up_nbr,
				  (size_t)hdr.total_upper_blocks * (size_t)P_.M * sizeof(uint32_t));

		if (!deleted_.empty()) {
			if (deleted_.size() != n_) {
				throw std::runtime_error("save: deleted_ size mismatch with n");
			}
			std::memcpy(base + hdr.deleted_offset,
						deleted_.data(),
						n_);
		}

		if (!external_ids_.empty()) {
			std::memcpy(base + hdr.extid_offsets_offset,
						extid_offsets.data(),
						(size_t)(n_ + 1) * sizeof(uint64_t));

			char* id_data = reinterpret_cast<char*>(base + hdr.extid_data_offset);
			for (size_t i = 0; i < n_; ++i) {
				const auto& s = external_ids_[i];
				if (!s.empty()) {
					std::memcpy(id_data + extid_offsets[i],
								s.data(),
								s.size());
				}
			}
		}

		if (quant == kQuantSQ8) {
			uint8_t* blk = base + hdr.reserved[1];
			std::memcpy(blk, &qh, sizeof(qh));
			float* qmin = reinterpret_cast<float*>(blk + qh.params_off);
			float* qscale = qmin + d_;
			float* norms = qh.norm_inline ? nullptr : reinterpret_cast<float*>(blk + qh.norms_off);
			encode_sq8_(qmin, qscale, blk + qh.codes_off, qh.stride, qh.norm_inline != 0, norms);
		}
		::msync(base, total_size, MS_SYNC);
		out.close();
	}

	// Per-dimension min/max over every node (deleted ones too: they are still
	// traversed), then one byte per value. The per-node term
	// sum_j scale_j^2 c_j^2 of the distance goes in the code's padding when
	// there is room, else in norms[n].
	void encode_sq8_(float* qmin, float* qscale, uint8_t* codes, size_t stride,
					 bool norm_inline, float* norms) const {
		const size_t d = d_;
		std::vector<float> lo(d, std::numeric_limits<float>::infinity());
		std::vector<float> hi(d, -std::numeric_limits<float>::infinity());
		for (uint32_t i = 0; i < (uint32_t)n_; ++i) {
			const float* v = vecX(i);
			for (size_t j = 0; j < d; ++j) { lo[j] = std::min(lo[j], v[j]); hi[j] = std::max(hi[j], v[j]); }
		}
		for (size_t j = 0; j < d; ++j) {
			qmin[j] = lo[j];
			qscale[j] = hi[j] > lo[j] ? (hi[j] - lo[j]) / 255.f : 1.f;
		}
		for (uint32_t i = 0; i < (uint32_t)n_; ++i) {
			const float* v = vecX(i);
			uint8_t* out = codes + (size_t)i * stride;
			double nrm = 0;
			for (size_t j = 0; j < d; ++j) {
				const float t = std::nearbyint((v[j] - qmin[j]) / qscale[j]);
				out[j] = (uint8_t)std::min(255.f, std::max(0.f, t));
				nrm += (double)qscale[j] * qscale[j] * out[j] * out[j];
			}
			const float nf = (float)nrm;
			if (norm_inline) std::memcpy(out + d, &nf, sizeof(float));
			else norms[i] = nf;
		}
	}

	// Points the compressed-search state at the block of a mapped index file.
	void map_quant_block_(const DiskHeader* hdr) {
		sq_codes_ = nullptr;
		if (hdr->reserved[0] == 0) return;
		if (hdr->reserved[0] != kQuantSQ8)
			throw std::runtime_error("mmap index: unknown quantization method " + std::to_string(hdr->reserved[0]));
		const uint64_t off = hdr->reserved[1], bytes = hdr->reserved[2];
		if (off > mmap_region_.size || bytes > mmap_region_.size - off || bytes < sizeof(SQ8BlockHeader))
			throw std::runtime_error("mmap index: quantization block out of range");
		const uint8_t* blk = mmap_region_.data + off;
		SQ8BlockHeader qh;
		std::memcpy(&qh, blk, sizeof(qh));
		const uint64_t codes_end = qh.codes_off + (uint64_t)n_ * qh.stride;
		if (qh.dim != d_ || qh.stride < d_ || codes_end > bytes ||
			qh.params_off + 2 * d_ * sizeof(float) > bytes ||
			(!qh.norm_inline && qh.norms_off + (uint64_t)n_ * sizeof(float) > bytes))
			throw std::runtime_error("mmap index: bad quantization block");
		sq_min_ = reinterpret_cast<const float*>(blk + qh.params_off);
		sq_scale_ = sq_min_ + d_;
		sq_norm_inline_ = qh.norm_inline != 0;
		sq_norm_ = sq_norm_inline_ ? nullptr : reinterpret_cast<const float*>(blk + qh.norms_off);
		sq_stride_ = (size_t)qh.stride;
		// int16 query weights |t| <= T: the whole dot product (at most
		// d * 255 * T) must fit in int32. T = 32767 up to d = 257, 8772 at d = 960.
		sq_qmax_ = (int)std::max(1.0, std::min(32767.0, std::floor(2147483647.0 / (255.0 * (double)d_))));
		sq_codes_ = blk + qh.codes_off;
	}

	inline int node_level(uint32_t u) const noexcept {
		if (levels_mmap_) return (int)levels_mmap_[u];
		return level_[u];
	}

	inline std::pair<const uint32_t*, const uint32_t*>
	fetch_neighbors(int level, uint32_t u) const {
		if (level == 0 && l0_.ready) return neighbors0(u);

		const int lv = node_level(u);
		if (level > lv) return {nullptr, nullptr};  // empty

		const uint32_t base = levels_mmap_ ? upper_base_mmap_[u] : upper_base_block_[u];
		const uint64_t block = (uint64_t)base + (uint64_t)(level - 1);


		const uint16_t deg = levels_mmap_ ? up_deg_mmap_[block] : pools_.up_deg[block];
		const uint32_t* nbr = (levels_mmap_)
		  ? (up_nbr_mmap_ + block * (uint64_t)P_.M)
		  : (pools_.up_nbr + block * (uint64_t)P_.M);

		const uint16_t d = (deg > (uint16_t)P_.M) ? (uint16_t)P_.M : deg;
		return { nbr, nbr + d };
	}


	inline const float* vec0(uint32_t id) const {
		return reinterpret_cast<const float*>(l0_.base + (size_t)id * l0_.stride + l0_.off_vec);
	}

	inline std::pair<const uint32_t*, const uint32_t*> neighbors0(uint32_t id) const {
		const uint32_t* beg = reinterpret_cast<const uint32_t*>(l0_.base + (size_t)id * l0_.stride + l0_.off_links + sizeof(uint32_t));
		return { beg, beg + *reinterpret_cast<const uint32_t*>(l0_.base + (size_t)id * l0_.stride + l0_.off_links) };
	}

	int get_random_level(double reverse_size) {
		std::uniform_real_distribution<double> distribution(0.0, 1.0);
		double r = -log(distribution(level_generator_)) * reverse_size;
		return (int)r;
	}

	inline void set_neighbors_block(uint32_t u, int l, const std::vector<uint32_t>& ns) {
		const size_t cap = cap_for_level(l);
		const uint16_t m = (uint16_t)std::min(ns.size(), cap);

		uint32_t* p = nbr_ptr(u, l);
		if (m) std::memcpy(p, ns.data(), (size_t)m * sizeof(uint32_t));
		deg_ref(u, l) = m;
	}

	inline void push_unique_prune(uint32_t u, int l, uint32_t x) {
		if (x == u) return;
		uint16_t& deg = deg_ref(u, l);
		uint32_t* p = nbr_ptr(u, l);
		const size_t cap = cap_for_level(l);

		for (uint16_t t = 0; t < deg; ++t) if (p[t] == x) return;

		if (deg < cap) {
			p[deg++] = x;
			return;
		}


		std::vector<uint32_t> tmp;
		tmp.reserve((size_t)deg + 1);
		tmp.insert(tmp.end(), p, p + deg);
		tmp.push_back(x);
		auto pruned = heuristic2(u, tmp, cap);
		set_neighbors_block(u, l, pruned);
	}

	void link_bidirectional(uint32_t src, const std::vector<uint32_t>& dests, int level) {
		for (uint32_t d : dests) {
			if (d == src) continue;
			if (is_deleted(d)) continue;
			push_unique_prune(src, level, d);
			push_unique_prune(d, level, src);
		}
	}

	std::vector<uint32_t> heuristic2(uint32_t query_id,
									 const std::vector<uint32_t>& candidates,
									 std::size_t m) const
	{
		std::vector<uint32_t> selected;
		if (m == 0 || candidates.empty()) return selected;

		std::vector<Pair> scored;
		scored.reserve(candidates.size());

		const float* qv = vecX(query_id);

		for (uint32_t cid : candidates) {
			if (cid == query_id) continue;
			if (is_deleted(cid)) continue;
			const float dq = score_build_(vecX(cid), qv, d_);
			scored.push_back({dq, cid});
		}

		std::sort(scored.begin(), scored.end(),
				  [](const Pair& a, const Pair& b) { return a.first < b.first; });

		selected.reserve(std::min(m, scored.size()));

		for (const auto& [dq_c, cid] : scored) {
			const float* cv = vecX(cid);

			bool good = true;
			for (uint32_t sid : selected) {
				const float dc_s = score_build_(cv, vecX(sid), d_);
				if (dc_s < dq_c) { good = false; break; }
			}

			if (good) {
				selected.push_back(cid);
				if (selected.size() == m) break;
			}
		}
		return selected;
	}


	Params P_;
	std::size_t n_ = 0;
	std::size_t d_ = 0;
	std::size_t M0_ = 0;
	double mult_{0.0};

	l2func_t scorer_ = nullptr;
	l2func_t scorer_search_ = nullptr;
	ScorerConfigs scorer_cfgs_;
	const void* scorer_ctx_ = nullptr;
	const void* scorer_search_ctx_ = nullptr;

	inline float score_build_(const float* a, const float* b, std::size_t d) const noexcept {
		return scorer_(a, b, d, scorer_ctx_);
	}
	inline float score_search_(const float* a, const float* b, std::size_t d) const noexcept {
		return scorer_search_(a, b, d, scorer_search_ctx_);
	}

	// Picks the build and search scorers. A search-only index (opened from a
	// saved file) scores with the search config for both.
	void set_scorers_(const std::string& dist_func, bool search_only, const ScorerConfigs* cfgs) {
		if (cfgs) scorer_cfgs_ = *cfgs;
		ops::prepare_lexical_config(scorer_cfgs_.lexical_build);
		ops::prepare_lexical_config(scorer_cfgs_.lexical_search);
		scorer_ctx_ = nullptr;
		scorer_search_ctx_ = nullptr;

		if (dist_func == "l2") {
			scorer_ = scorer_search_ = &plain_scorer<ops::l2_sqr>;
		} else if (dist_func == "cosine_distance") {
			scorer_ = scorer_search_ = &plain_scorer<ops::cosine_distance>;
		} else if (dist_func == "dot_product_distance") {
			scorer_ = scorer_search_ = &plain_scorer<ops::dot_product_distance>;
		} else if (dist_func == "lexical") {
			scorer_search_ = &ops::lexical_distance_search_ctx;
			scorer_search_ctx_ = &scorer_cfgs_.lexical_search;
			scorer_ = search_only ? scorer_search_ : &ops::lexical_distance_build_ctx;
			scorer_ctx_ = search_only ? scorer_search_ctx_ : &scorer_cfgs_.lexical_build;
		} else if (dist_func == "autocomplete") {
			scorer_search_ = &ops::autocomplete_distance_search_ctx;
			scorer_search_ctx_ = &scorer_cfgs_.autocomplete_search;
			scorer_ = search_only ? scorer_search_ : &ops::autocomplete_distance_build_ctx;
			scorer_ctx_ = search_only ? scorer_search_ctx_ : &scorer_cfgs_.autocomplete_build;
		} else {
			throw std::runtime_error("invalid distance function name.");
		}
	}


	mutable std::vector<uint32_t> visited_tag_;
	mutable uint32_t cur_tag_ = 0;


	std::vector<int> level_;
	int max_level_ = -1;
	int entry_point_ = -1;


	std::mt19937_64 level_generator_;

	std::vector<int> preset_levels_;

	struct MinByFirst { bool operator()(const Pair& a, const Pair& b) const { return a.first > b.first; } }; // min-heap
	struct MaxByFirst { bool operator()(const Pair& a, const Pair& b) const { return a.first < b.first; } }; // max-heap

	struct L0Fused {
		uint8_t* base = nullptr;
		size_t   bytes = 0;
		size_t   stride = 0;
		size_t   off_links = 0;
		size_t   off_vec   = 0;
		uint32_t maxM = 0;
		uint32_t d = 0;
		bool     ready = false;
		bool     owns  = false;
	} l0_;

	MMapRegion mmap_region_;

	inline size_t cap_for_level(int l) const noexcept {
		return (l == 0) ? M0_ : (size_t)P_.M;
	}

	inline uint16_t& deg_ref(uint32_t u, int l) noexcept {
		if (l == 0) return pools_.l0_deg[u];
		const uint32_t base = upper_base_block_[u];
		return pools_.up_deg[ base + (uint32_t)(l - 1) ];
	}

	inline const uint16_t& deg_ref(uint32_t u, int l) const noexcept {
		if (l == 0) return pools_.l0_deg[u];
		const uint32_t base = upper_base_block_[u];
		return pools_.up_deg[ base + (uint32_t)(l - 1) ];
	}

	inline uint32_t* nbr_ptr(uint32_t u, int l) noexcept {
		if (l == 0) return pools_.l0_nbr + (size_t)u * M0_;
		const uint32_t base = upper_base_block_[u];
		return pools_.up_nbr + (size_t)(base + (uint32_t)(l - 1)) * (size_t)P_.M;
	}

	inline const uint32_t* nbr_ptr(uint32_t u, int l) const noexcept {
		if (l == 0) return pools_.l0_nbr + (size_t)u * M0_;
		const uint32_t base = upper_base_block_[u];
		return pools_.up_nbr + (size_t)(base + (uint32_t)(l - 1)) * (size_t)P_.M;
	}


	inline std::pair<const uint32_t*, const uint32_t*> neighbors_build(uint32_t u, int l) const noexcept {
		uint16_t deg = (l == 0) ? pools_.l0_deg[u]
								: pools_.up_deg[ upper_base_block_[u] + (uint32_t)(l - 1) ];
		const uint32_t* p = (l == 0) ? (pools_.l0_nbr + (size_t)u * M0_)
									 : (pools_.up_nbr + (size_t)(upper_base_block_[u] + (uint32_t)(l - 1)) * (size_t)P_.M);
		return {p, p + deg};
	}

	const uint16_t* levels_mmap_ = nullptr;       // [n]
	const uint32_t* upper_base_mmap_ = nullptr;   // [n]
	const uint16_t* up_deg_mmap_ = nullptr;       // [total_blocks]
	const uint32_t* up_nbr_mmap_ = nullptr;       // [total_blocks * M]
	uint64_t total_upper_blocks_mmap_ = 0;
	uint32_t build_n_threads = 1;
};

}
