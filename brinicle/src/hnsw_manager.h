#pragma once
#include <string>
#include <vector>
#include <stdexcept>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <errno.h>
#include <limits>
#include "hnsw.h"
#include <omp.h>

namespace ghnsw_mgr {

// small fs helpers
static inline bool file_exists(const std::string& p) {
	struct stat st{};
	return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static inline void unlink_noexcept(const std::string& p) noexcept {
	::unlink(p.c_str());
}

static inline time_t file_mtime(const std::string& p) {
	struct stat st{};
	if (::stat(p.c_str(), &st) == 0) {
		return st.st_mtime;
	}
	return 0;
}

// One version of a segment file. Whole-second mtimes miss a second write in the
// same second, and a rename swaps the inode, so all of these are compared.
struct FileStamp {
	dev_t dev = 0;
	ino_t ino = 0;
	off_t size = 0;
	long long mtime_ns = 0;

	bool operator==(const FileStamp&) const = default;
};

static inline FileStamp file_stamp(const std::string& p) {
	struct stat st{};
	if (::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
		return {};
	}
#ifdef __APPLE__
	const auto& mt = st.st_mtimespec;
#else
	const auto& mt = st.st_mtim;
#endif
	return {st.st_dev, st.st_ino, st.st_size,
		static_cast<long long>(mt.tv_sec) * 1000000000LL + mt.tv_nsec};
}

static inline std::string unique_temp_file(const std::string& base_path, 
										  const std::string& suffix = ".tmp") {
	const auto now = std::chrono::high_resolution_clock::now()
							.time_since_epoch().count();
	return base_path + suffix + "." + 
		   std::to_string((long long)getpid()) + "." + 
		   std::to_string((long long)now);
}

static inline void cleanup_build_pools(const std::string& tmp_prefix) {
	unlink_noexcept(tmp_prefix + ".l0deg");
	unlink_noexcept(tmp_prefix + ".l0nbr");
	unlink_noexcept(tmp_prefix + ".updeg");
	unlink_noexcept(tmp_prefix + ".upnbr");
}

static inline void atomic_rename(const std::string& oldpath, const std::string& newpath) {
	if (::rename(oldpath.c_str(), newpath.c_str()) != 0) {
		int err = errno;
		throw std::runtime_error(
			"atomic_rename failed: " + oldpath + " -> " + newpath + 
			" (errno " + std::to_string(err) + ": " + std::strerror(err) + ")"
		);
	}
	// durability
	ghnsw::Index::fsync_dir_of(newpath);
}

class FileLock {
public:
	FileLock(const std::string& lock_path) 
	: path_(lock_path), fd_(-1) {
		fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT, 0644);
		if (fd_ < 0) {
			throw std::runtime_error("FileLock: failed to open lock file: " + path_);
		}

		int attempts = 0;
		const int max_attempts = 6000; // 600 seconds

		while (attempts < max_attempts) {
			if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) {
				locked_ = true;
				return;
			}

			if (errno != EWOULDBLOCK && errno != EAGAIN) {
				::close(fd_);
				fd_ = -1;
				throw std::runtime_error("FileLock: flock failed: " + path_);
			}

			usleep(100000);
			++attempts;
		}

		// timeout
		::close(fd_);
		fd_ = -1;
		throw std::runtime_error("FileLock: timeout waiting for lock (another process writing): " + path_);
	}

	~FileLock() {
		unlock();
	}

	void unlock() noexcept {
		if (fd_ >= 0 && locked_) {
			::flock(fd_, LOCK_UN);
			::close(fd_);
			fd_ = -1;
			locked_ = false;
		}
	}

	FileLock(const FileLock&) = delete;
	FileLock& operator=(const FileLock&) = delete;

private:
	std::string path_;
	int fd_;
	bool locked_ = false;
};

class CombinedLock {
public:
	explicit CombinedLock(const std::string& lock_path)
		: mtx_(get_mutex(lock_path)), guard_(*mtx_), flock_(lock_path) {}

private:
	static std::shared_ptr<std::mutex> get_mutex(const std::string& p) {
		static std::mutex map_mu;
		static std::unordered_map<std::string, std::weak_ptr<std::mutex>> m;
		std::lock_guard<std::mutex> lk(map_mu);
		auto it = m.find(p);
		if (it != m.end()) {
			if (auto sp = it->second.lock()) return sp;
		}
		auto sp = std::make_shared<std::mutex>();
		m[p] = sp;
		return sp;
	}

	std::shared_ptr<std::mutex> mtx_;
	std::unique_lock<std::mutex> guard_;
	FileLock flock_;
};



class VectorIngestWriter {
public:
	void init(
		const std::string& vectors_path,
		std::size_t dim,
		bool truncate = true
	) {
		close();

		path_ = vectors_path;
		dim_ = dim;
		n_ = 0;
		ids_.clear();

		int flags = O_RDWR | O_CREAT;
		if (truncate) flags |= O_TRUNC;

		// Held while the file is open: cleanup_orphaned_temps() deletes a
		// pending ingest file only when it can take this lock, i.e. when the
		// writer that owned it is gone (in this or any other process). Take it
		// blocking (a cleanup holds it only for a moment), then check the path
		// still names the file we locked: a cleanup may have unlinked it
		// between our open() and flock(). If so, create it again.
		for (int attempt = 0;; ++attempt) {
			fd_ = ::open(path_.c_str(), flags, 0644);
			if (fd_ < 0) break;
			if (::flock(fd_, LOCK_EX) != 0) {
				const int err = errno;
				::close(fd_);
				fd_ = -1;
				throw std::runtime_error("VectorIngestWriter: flock failed on '" + path_ + "': " + std::strerror(err));
			}
			struct stat held{}, named{};
			if (::fstat(fd_, &held) == 0 && ::stat(path_.c_str(), &named) == 0 &&
				held.st_dev == named.st_dev && held.st_ino == named.st_ino) {
				break;
			}
			::close(fd_);
			fd_ = -1;
			if (attempt >= 100) throw std::runtime_error("VectorIngestWriter: '" + path_ + "' keeps disappearing");
		}
		if (fd_ < 0) {
			int error_code = errno;
			std::string error_message = "VectorIngestWriter: Failed to open file '" + path_ + "'. ";
			error_message += "Error code: " + std::to_string(error_code) + " (" + std::strerror(error_code) + "). ";
			switch (error_code) {
				case EACCES:
					error_message += "Permission denied. Check file/directory permissions.";
					break;
				case ENOENT:
					error_message += "File or directory does not exist. Verify the path is correct.";
					break;
				case ENOTDIR:
					error_message += "A component of the path is not a directory.";
					break;
				case EISDIR:
					error_message += "The path refers to a directory, not a file.";
					break;
				case EROFS:
					error_message += "The filesystem is read-only.";
					break;
				case EMFILE:
					error_message += "Too many files open in this process.";
					break;
				case ENFILE:
					error_message += "Too many files open system-wide.";
					break;
				case ENOSPC:
					error_message += "No space left on device.";
					break;
				default:
					error_message += "See errno documentation for details.";
					break;
			}
			throw std::runtime_error(error_message);
		}
	}

	void ingest(const std::string& external_id, const float* vec) {
		if (fd_ < 0) throw std::runtime_error("ingest: writer not initialized");
		if (!vec) throw std::runtime_error("ingest: vec is null");
		if (dim_ == 0) throw std::runtime_error("ingest: dim=0");

		const size_t bytes = dim_ * sizeof(float);
		ssize_t w = ::write(fd_, vec, bytes);
		if (w != (ssize_t)bytes) throw std::runtime_error("ingest: write failed");

		ids_.push_back(external_id);
		++n_;
	}

	void finalize() {
		if (fd_ < 0) throw std::runtime_error("finalize: writer not initialized");
		::fsync(fd_);
		::close(fd_);
		fd_ = -1;
		ghnsw::Index::fsync_dir_of(path_);
	}

	void close() noexcept {
		if (fd_ >= 0) {
			::close(fd_);
			fd_ = -1;
		}
	}
	void reset_metadata() noexcept {
		path_.clear();
		n_ = 0;
		ids_.clear();
	}

	~VectorIngestWriter() { close(); }

	const std::string& path() const noexcept { return path_; }
	std::size_t dim() const noexcept { return dim_; }
	std::size_t n() const noexcept { return n_; }
	const std::vector<std::string>& ids() const noexcept { return ids_; }

private:
	std::string path_;
	std::size_t dim_ = 0;
	std::size_t n_ = 0;
	int fd_ = -1;
	std::vector<std::string> ids_;
};

struct SearchResult {
	float distance;
	std::string external_id;

	bool operator<(const SearchResult& other) const {
		return distance < other.distance;
	}
};



class VectorEngine {
public:
	enum class PendingMode { None, Build, Insert, Upsert };
	friend class ShardedVectorEngine;
	VectorEngine(
		std::string index_path,
		std::size_t dim = 0,
		float delta_ratio = 0.10,
		ghnsw::Params p = {},
		std::string dist_func = "l2",
		ghnsw::LexicalConfig lexical_cfg = {},
		ghnsw::AutocompleteConfig autocomplete_cfg = {})
	: base_index_path_(std::move(index_path)),
	  params_(p),
	  lexical_cfg_(std::move(lexical_cfg)),
	  autocomplete_cfg_(std::move(autocomplete_cfg))
	{
		if (delta_ratio <= 0.0f || delta_ratio > 0.5f) {
			throw std::invalid_argument("delta_ratio must be in range (0, 0.5]");
		}

		dim_ = dim;
		delta_ratio_ = delta_ratio;
		dist_func_ = dist_func;
		main_path_ = base_index_path_ + ".main";
		delta_path_ = base_index_path_ + ".delta";
		lock_path_ = base_index_path_ + ".lock";
		p.save_path = main_path_;

		configure_scorers_once_();

		bool iexists = false;
		if (file_exists(main_path_)) {
			main_idx_.reset(new ghnsw::Index(main_path_, params_.ef_search, dist_func_, &scorer_cfgs_));
			main_size_ = main_idx_->active_size();
			main_stamp_ = file_stamp(main_path_);
			dim_ = main_idx_->dim();
			iexists = true;
		}
		if (dim <= 0 && !iexists) {
			throw std::invalid_argument("dim must be greater than 0");
		}
		if (file_exists(delta_path_)) {
			delta_idx_.reset(new ghnsw::Index(delta_path_, params_.ef_search, dist_func_, &scorer_cfgs_));
			delta_size_ = delta_idx_->active_size();
			delta_stamp_ = file_stamp(delta_path_);
		}
	}

	~VectorEngine() {
		close();
	}

	std::vector<std::string> search(
		const float* q,
		const int k,
		const int efs,
		float threshold = std::numeric_limits<float>::infinity(),
		bool compress_search = false
	) {
		if (!main_idx_ && !delta_idx_) {
			return {};
		}

		check_and_reload_if_needed();

		return search_no_reload(q, k, efs, threshold, compress_search);
	}

	std::vector<std::string> search_no_reload(const float* q, const int k, const int efs,
		float threshold = std::numeric_limits<float>::infinity(),
		bool compress_search = false
	) {
		std::vector<SearchResult> all_results;

		if (main_idx_) {
			auto pairs = main_idx_->search(q, k, efs, compress_search);
			for (const auto& p : pairs) {
				if (!main_idx_->is_deleted(p.second) && p.first < threshold) {
					all_results.push_back({p.first, main_idx_->external_id(p.second)});
				}
			}
		}

		if (delta_idx_) {
			auto pairs = delta_idx_->search(q, k, efs, compress_search);
			for (const auto& p : pairs) {
				if (!delta_idx_->is_deleted(p.second) && p.first < threshold) {
					all_results.push_back({p.first, delta_idx_->external_id(p.second)});
				}
			}
		}

		if (all_results.empty()) {
			return {};
		}

		std::sort(all_results.begin(), all_results.end());
		std::vector<std::string> out;
		out.reserve(k);
		for (const auto& res : all_results) {
			out.push_back(res.external_id);
			if ((int)out.size() >= k) break;
		}

		return out;
	}

	std::vector<std::vector<std::string>> search_batch(
		const float* Q,
		std::size_t nq,
		const int k,
		const int efs,
		float threshold = std::numeric_limits<float>::infinity(),
		int n_jobs = 1,
		bool compress_search = false
	) {
		std::vector<std::vector<std::string>> out(nq);

		if (nq == 0) {
			return out;
		}

		if (!main_idx_ && !delta_idx_) {
			return out;
		}

		// Important: do this once, outside the loop.
		check_and_reload_if_needed();

#ifdef _OPENMP
		const int prev = omp_get_max_threads();

		if (n_jobs > 0) {
			omp_set_num_threads(n_jobs);
		}
#endif

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(n_jobs != 1)
#endif
		for (std::ptrdiff_t qi = 0; qi < static_cast<std::ptrdiff_t>(nq); ++qi) {
			const float* q = Q + static_cast<std::size_t>(qi) * dim_;
			out[static_cast<std::size_t>(qi)] = search_no_reload(
				q,
				k,
				efs,
				threshold,
				compress_search
			);
		}

#ifdef _OPENMP
		if (n_jobs > 0) {
			omp_set_num_threads(prev);
		}
#endif

		return out;
}

	std::vector<std::pair<std::string, float>>
	search_with_distance(const float* q, const int k, const int efs,
		float threshold = std::numeric_limits<float>::infinity(),
		bool compress_search = false
	) {
		if (!main_idx_ && !delta_idx_) {
			return {};
		}

		check_and_reload_if_needed();

		std::vector<SearchResult> all_results;

		if (main_idx_) {
			auto pairs = main_idx_->search(q, k, efs, compress_search);
			for (const auto& p : pairs) {
				if (!main_idx_->is_deleted(p.second) && p.first < threshold) {
					all_results.push_back({
						p.first,                       // distance
						main_idx_->external_id(p.second)
					});
				}
			}
		}

		if (delta_idx_) {
			auto pairs = delta_idx_->search(q, k, efs, compress_search);
			for (const auto& p : pairs) {
				if (!delta_idx_->is_deleted(p.second) && p.first < threshold) {
					all_results.push_back({
						p.first,                       // distance
						delta_idx_->external_id(p.second)
					});
				}
			}
		}

		if (all_results.empty()) {
			return {};
		}

		std::sort(all_results.begin(), all_results.end());

		std::vector<std::pair<std::string, float>> out;
		out.reserve(k);

		for (const auto& res : all_results) {
			out.emplace_back(res.external_id, res.distance);
			if ((int)out.size() >= k) break;
		}

		return out;
	}

	std::vector<std::string> map_internal_to_external(const std::vector<uint32_t>& internal) {
		check_and_reload_if_needed();
		ensure_has_any_index();

		std::vector<std::string> out;
		out.reserve(internal.size());

		if (main_idx_ && main_size_ > 0) {
			for (uint32_t id : internal) out.push_back(main_idx_->external_id(id));
		} else if (delta_idx_) {
			for (uint32_t id : internal) out.push_back(delta_idx_->external_id(id));
		}

		return out;
	}

	// in-place delete
	std::size_t delete_external_ids(const std::vector<std::string>& ids,
								 std::vector<std::string>* not_found = nullptr)
	{
		CombinedLock lock(lock_path_);
		force_reload_indices();

		// A shard nothing was routed to yet has no segment, and holds none of
		// these ids.
		if (!has_index()) {
			if (not_found) *not_found = ids;
			return 0;
		}

		std::size_t deleted = 0;
		std::vector<std::string> local_not_found;

		if (main_idx_) {
			deleted += main_idx_->mark_deleted_by_external_ids_and_persist(main_path_, ids, &local_not_found);
		}

		if (delta_idx_) {
			std::vector<std::string> delta_not_found;
			deleted += delta_idx_->mark_deleted_by_external_ids_and_persist(delta_path_, ids, &delta_not_found);

			// merge not_found lists (intersection of both)
			if (main_idx_) {
				std::unordered_set<std::string> main_nf(local_not_found.begin(), local_not_found.end());
				std::vector<std::string> truly_not_found;
				for (const auto& id : delta_not_found) {
					if (main_nf.find(id) != main_nf.end()) {
						truly_not_found.push_back(id);
					}
				}
				local_not_found = truly_not_found;
			} else {
				local_not_found = delta_not_found;
			}
		}

		if (not_found) {
			*not_found = local_not_found;
		}
		promote_delta_to_main_if_main_empty_locked();
		// update mtimes after modification
		update_mtimes();
		return deleted;
	}

	// init/ingest/finalize
	void init(const std::string& mode) {
		pending_mode_ = parse_mode(mode);
		pending_vec_path_ = base_index_path_ + ".ingest.tmp." + 
							std::to_string((long long)getpid()) + "." + 
							std::to_string(std::chrono::high_resolution_clock::now()
										   .time_since_epoch().count());
		writer_.init(pending_vec_path_, dim_, /*truncate=*/true);
	}

	void ingest(const std::string& external_id, const float* vec) {
		if (pending_mode_ == PendingMode::None) {
			throw std::runtime_error("ingest: call init() first");
		}
		if (!vec) {
			throw std::runtime_error("ingest: vec is null");
		}

		for (size_t i = 0; i < dim_; ++i) {
			float val = vec[i];
			if (!std::isfinite(val) || val > 1e16f || val < -1e16f) {
				throw std::runtime_error("ingest: vector contains NaN/Inf at index " + std::to_string(i));
			}
		}

		writer_.ingest(external_id, vec);
	}

	void finalize(ghnsw::Params build_params = {}, const bool optimize = false) {
		if (pending_mode_ == PendingMode::None) {
			throw std::runtime_error("finalize: no pending ingest");
		}

		const std::string tmp_prefix_base = default_tmp_prefix_base_();

		if (build_params.M <= 0) build_params = params_;

		const size_t new_vectors = writer_.n();

		// acquire exclusive lock. The pending file is closed (dropping its
		// flock) only after this, so another process's cleanup never sees it
		// unlocked.
		CombinedLock lock(lock_path_);
		writer_.finalize();
		force_reload_indices();
		cleanup_orphaned_temps();

		try {
			if (pending_mode_ == PendingMode::Build) {
				build_from_scratch(build_params, tmp_prefix_base);
			} else if (!has_index()) {
				// Insert or upsert into a shard of a built index that received
				// nothing so far. There is nothing to delete or merge with;
				// build its first segment. (ShardedVectorEngine refuses these
				// modes on an index that was never built.)
				build_from_scratch(build_params, tmp_prefix_base);
			} else if (pending_mode_ == PendingMode::Insert) {
				if (!optimize) {
					absorb_into_delta(build_params, tmp_prefix_base);
				} else {
					size_t projected_delta_size = delta_size_ + new_vectors;
					size_t threshold = (size_t)(main_size_ * delta_ratio_);

					if (projected_delta_size > threshold && main_size_ > 0) {
						merge_delta_and_rebuild(build_params, tmp_prefix_base);
					} else {
						absorb_into_delta(build_params, tmp_prefix_base);
					}
				}
			} else if (pending_mode_ == PendingMode::Upsert) {
				std::vector<std::string> ids_to_delete = writer_.ids();
				auto counts = delete_external_ids_internal(ids_to_delete);
				// you know, cases like deleting all main elements.
				force_reload_indices();
				if ((main_size_ - counts.first) <= 0 or main_size_ == 0) {
					merge_delta_and_rebuild(build_params, tmp_prefix_base);
				} else {
					if (!optimize) {
						absorb_into_delta(build_params, tmp_prefix_base);
					} else {
						size_t projected_delta_size = delta_size_ + new_vectors;
						size_t threshold = (size_t)(main_size_ * delta_ratio_);

						if (projected_delta_size > threshold && main_size_ > 0) {
							merge_delta_and_rebuild(build_params, tmp_prefix_base);
						} else {
							absorb_into_delta(build_params, tmp_prefix_base);
						}
					}
				}
			}
			unlink_noexcept(pending_vec_path_);
		} catch (...) {
			unlink_noexcept(pending_vec_path_);
			writer_.reset_metadata();
			pending_mode_ = PendingMode::None;
			pending_vec_path_.clear();
			throw;
		}
		writer_.reset_metadata();
		pending_mode_ = PendingMode::None;
		pending_vec_path_.clear();
	}

	// non-ingest build from existing file
	void build_from_file(const std::string& vectors_path,
		const std::vector<std::string>& external_ids,
		ghnsw::Params build_params = {},
		const std::string& tmp_prefix = "",
		bool delete_vectors_after = true)
	{

		CombinedLock lock(lock_path_);
		const std::string tmp_base =
			tmp_prefix.empty() ? default_tmp_prefix_base_() : tmp_prefix;

		if (build_params.M == 0) build_params = params_;

		// build to temp file
		const std::string tmp_main = unique_temp_file(delta_path_, ".new");
		build_params.save_path = tmp_main;
		build_params.quantization = params_.quantization;  // fixed when the index was created

		const std::string tmp = unique_temp_file(tmp_base);

		{
			ghnsw::Index builder(vectors_path, external_ids, dim_, build_params, tmp, dist_func_, &scorer_cfgs_);
			builder.fit();
		}

		cleanup_build_pools(tmp);

		atomic_rename(tmp_main, main_path_);

		force_reload_indices();

		// clear delta segment since we rebuilt everything
		delta_idx_.reset();
		delta_size_ = 0;
		unlink_noexcept(delta_path_);

		if (delete_vectors_after) {
			unlink_noexcept(vectors_path);
		}
	}

	// remove deleted, keep only alive, then rebuild entirely
	void rebuild_compact(
		ghnsw::Params build_params = {},
		const std::string& tmp_prefix_base = ""
	) {
		CombinedLock lock(lock_path_);
		const std::string tmp_base =
			tmp_prefix_base.empty() ? default_tmp_prefix_base_() : tmp_prefix_base;

		force_reload_indices();
		ensure_has_any_index();

		if (build_params.M == 0) build_params = params_;


		const std::string tmp_main = unique_temp_file(main_path_, ".new");
		build_params.save_path = tmp_main;
		build_params.quantization = params_.quantization;  // fixed when the index was created

		const std::string tmp_prefix = unique_temp_file(tmp_base);
		const std::string alive_vec_path = unique_temp_file(base_index_path_, ".compact.vec.tmp");

		std::vector<std::string> alive_ids;
		// export alive vectors
		if (main_idx_) {
			main_idx_->export_alive_vectors_to_file(alive_vec_path, alive_ids);
		}

		// append alive vectors from delta
		if (delta_idx_) {
			std::vector<std::string> delta_alive_ids;
			std::string delta_vec_tmp = unique_temp_file(base_index_path_, ".alive.tmp");
			delta_idx_->export_alive_vectors_to_file(delta_vec_tmp, delta_alive_ids);
			append_vectors_to_file(alive_vec_path, delta_vec_tmp);
			alive_ids.insert(alive_ids.end(), delta_alive_ids.begin(), delta_alive_ids.end());
			unlink_noexcept(delta_vec_tmp);
		}

		{
			ghnsw::Index builder(alive_vec_path, alive_ids, dim_, build_params, tmp_prefix, dist_func_, &scorer_cfgs_);
			builder.fit();
		}

		cleanup_build_pools(tmp_prefix);
		unlink_noexcept(alive_vec_path);

		atomic_rename(tmp_main, main_path_);

		force_reload_indices();

		delta_idx_.reset();
		delta_size_ = 0;
		unlink_noexcept(delta_path_);
	}

	// Removes temp files a crashed build or ingest left behind. Also runs on
	// every finalize and destroy.
	void cleanup_temps() {
		CombinedLock lock(lock_path_);
		cleanup_orphaned_temps();
	}

	bool has_index() const noexcept { return main_idx_ || delta_idx_; }
	std::size_t dim() const noexcept { return dim_; }

	uint64_t n_deletes_since_build() const {
		const_cast<VectorEngine*>(this)->check_and_reload_if_needed();
		ensure_has_any_index();
		uint64_t total = 0;
		if (main_idx_) total += main_idx_->num_deletes_since_build();
		if (delta_idx_) total += delta_idx_->num_deletes_since_build();
		return total;
	}

	uint64_t n_inserts_since_build() const {
		const_cast<VectorEngine*>(this)->check_and_reload_if_needed();
		ensure_has_any_index();
		uint64_t total = 0;
		if (main_idx_) total += main_idx_->num_inserts_since_build();
		if (delta_idx_) total += delta_idx_->num_inserts_since_build();
		return total;
	}

	std::size_t main_size() const noexcept { return main_size_; }
	std::size_t delta_size() const noexcept { return delta_size_; }
	float delta_ratio() const noexcept { return delta_ratio_; }
	std::size_t delta_threshold() const noexcept {
		return (std::size_t)(main_size_ * delta_ratio_); 
	}

	bool needs_rebuild() noexcept {
		double n = (double)(main_size_ + delta_size_);
		if (n == 0) return false;
		double del_frac = (double)n_deletes_since_build() / n;
		double ins_frac = (double)delta_size() / n;
		if (del_frac >= delta_ratio_) return true;
		if (ins_frac >= delta_ratio_) return true;
		// magic number is not a good practice
		// if ((double)n_deletes_since_build() + (double)delta_size() >= 2e4) return true;
		return false;
	}

	void optimize_graph() {
		CombinedLock lock(lock_path_);
		force_reload_indices();
		if (!has_index()) return;

		if (pending_mode_ != PendingMode::None) {
			throw std::runtime_error("optimize_graph: cannot optimize while ingest is pending");
		}

		if (needs_rebuild()) {
			merge_delta_and_rebuild(params_, default_tmp_prefix_base_(), /*include_writer=*/false);
		}
	}


	void close() {
		main_idx_.reset();
		delta_idx_.reset();
		main_size_ = 0;
		delta_size_ = 0;
		main_stamp_ = {};
		delta_stamp_ = {};
		writer_.close();
		if (!pending_vec_path_.empty()) {
			unlink_noexcept(pending_vec_path_);
			pending_vec_path_.clear();
		}
		pending_mode_ = PendingMode::None;
	}

	void destroy() {
		close();
		CombinedLock lock(lock_path_);
		unlink_noexcept(main_path_);
		unlink_noexcept(delta_path_);
		unlink_noexcept(lock_path_);
		cleanup_orphaned_temps();
	}

private:

	void promote_delta_to_main_if_main_empty_locked() {
		if (main_idx_ && main_size_ == 0 && delta_idx_ && delta_size_ > 0) {
			atomic_rename(delta_path_, main_path_);
			delta_idx_.reset();
			delta_size_ = 0;
			delta_stamp_ = {};
			force_reload_indices();
		}
	}

	static PendingMode parse_mode(const std::string& m) {
		if (m == "build")  return PendingMode::Build;
		if (m == "insert") return PendingMode::Insert;
		if (m == "upsert") return PendingMode::Upsert;
		throw std::runtime_error("init(mode): mode must be 'build'|'insert'|'upsert'");
	}

	void ensure_has_any_index() const {
		if (!main_idx_ && !delta_idx_) {
			throw std::runtime_error("No index loaded. Build first.");
		}
	}


	// Whether another engine instance or process changed a segment file since
	// this one loaded it.
	bool stale() const {
		return file_stamp(main_path_) != main_stamp_
			|| file_stamp(delta_path_) != delta_stamp_;
	}

	void check_and_reload_if_needed() {
		const FileStamp current_main = file_stamp(main_path_);
		const FileStamp current_delta = file_stamp(delta_path_);

		if (current_main != main_stamp_) {
			if (current_main.ino != 0) {
				main_idx_.reset(new ghnsw::Index(main_path_, params_.ef_search, dist_func_, &scorer_cfgs_));
				main_size_ = main_idx_->active_size();
			} else {
				main_idx_.reset();
				main_size_ = 0;
			}
			main_stamp_ = current_main;
		}

		if (current_delta != delta_stamp_) {
			if (current_delta.ino != 0) {
				delta_idx_.reset(new ghnsw::Index(delta_path_, params_.ef_search, dist_func_, &scorer_cfgs_));
				delta_size_ = delta_idx_->active_size();
			} else {
				delta_idx_.reset();
				delta_size_ = 0;
			}
			delta_stamp_ = current_delta;
		}
	}

	void force_reload_indices() {
		// used by write operations after acquiring lock
		if (file_exists(main_path_)) {
			main_idx_.reset(new ghnsw::Index(main_path_, params_.ef_search, dist_func_, &scorer_cfgs_));
			main_size_ = main_idx_->active_size();
			main_stamp_ = file_stamp(main_path_);
		} else {
			main_idx_.reset();
			main_size_ = 0;
			main_stamp_ = {};
		}
		if (file_exists(delta_path_)) {
			delta_idx_.reset(new ghnsw::Index(delta_path_, params_.ef_search, dist_func_, &scorer_cfgs_));
			delta_size_ = delta_idx_->active_size();
			delta_stamp_ = file_stamp(delta_path_);
		} else {
			delta_idx_.reset();
			delta_size_ = 0;
			delta_stamp_ = {};
		}
	}

	void update_mtimes() {
		main_stamp_ = file_stamp(main_path_);
		delta_stamp_ = file_stamp(delta_path_);
	}

	std::string default_tmp_prefix_base_() const {
		return base_index_path_ + ".tmp";
	}

	// Caller holds the index lock (CombinedLock on lock_path_). Every build,
	// merge, rebuild and export temp file exists only while some writer holds
	// that lock, so any found now is from a writer that died. Pending ingest
	// files exist outside the lock; their writer holds an flock on them, so
	// one is removed only if that lock can be taken.
	void cleanup_orphaned_temps() {
		namespace fs = std::filesystem;
		const fs::path base(base_index_path_);
		const fs::path dir = base.has_parent_path() ? base.parent_path() : fs::path(".");
		const std::string prefix = base.filename().string() + ".";

		static const char* const kBuildTemps[] = {
			"tmp.", "main.new", "delta.new.", "delta.combined.tmp.", "merged.tmp.",
			"export.tmp.", "compact.vec.tmp.", "alive.tmp.",
		};

		std::error_code ec;
		for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
			const std::string name = it->path().filename().string();
			if (name.compare(0, prefix.size(), prefix) != 0) continue;
			const std::string rest = name.substr(prefix.size());
			const std::string path = it->path().string();

			if (rest.compare(0, 11, "ingest.tmp.") == 0) {
				if (path == pending_vec_path_) continue;
				const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
				if (fd < 0) continue;
				if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
					unlink_noexcept(path);
				}
				::close(fd);
				continue;
			}
			for (const char* t : kBuildTemps) {
				if (rest.compare(0, std::strlen(t), t) == 0) {
					unlink_noexcept(path);
					break;
				}
			}
		}
	}

	// internal delete without acquiring lock (already locked by caller)
	std::pair<std::size_t, std::size_t> delete_external_ids_internal(const std::vector<std::string>& ids) {
		std::size_t deleted_main = 0;
		std::size_t deleted_delta = 0;

		if (main_idx_) {
			deleted_main = main_idx_->mark_deleted_by_external_ids_and_persist(main_path_, ids, nullptr);
		}
		if (delta_idx_) {
			deleted_delta = delta_idx_->mark_deleted_by_external_ids_and_persist(delta_path_, ids, nullptr);
		}
		return std::pair<std::size_t, std::size_t>(deleted_main, deleted_delta);
	}

	void build_from_scratch(ghnsw::Params build_params, const std::string& tmp_prefix_base) {
		const std::string tmp_main = main_path_ + ".new";
		build_params.save_path = tmp_main;
		build_params.quantization = params_.quantization;  // fixed when the index was created
		const std::string tmp = unique_temp_file(tmp_prefix_base);

		{
			ghnsw::Index builder(writer_.path(), writer_.ids(), dim_, build_params, tmp, dist_func_, &scorer_cfgs_);
			builder.fit();
		}

		cleanup_build_pools(tmp);

		atomic_rename(tmp_main, main_path_);

		force_reload_indices();

		delta_idx_.reset();
		delta_size_ = 0;
		unlink_noexcept(delta_path_);
	}

	void absorb_into_delta(ghnsw::Params build_params, const std::string& tmp_prefix_base) {
		std::string combined_vec_path;
		std::vector<std::string> combined_ids;

		if (delta_idx_ && delta_size_ > 0) {
			combined_vec_path = unique_temp_file(delta_path_, ".combined.tmp");
			delta_idx_->export_alive_vectors_to_file(combined_vec_path, combined_ids);

			append_vectors_to_file(combined_vec_path, writer_.path());
			combined_ids.insert(combined_ids.end(), writer_.ids().begin(), writer_.ids().end());
		} else {
			combined_vec_path = writer_.path();
			combined_ids = writer_.ids();
		}

		const std::string tmp = unique_temp_file(tmp_prefix_base);
		const std::string tmp_delta = unique_temp_file(delta_path_, ".new");
		build_params.save_path = tmp_delta;
		build_params.quantization = params_.quantization;  // fixed when the index was created

		{
			ghnsw::Index builder(combined_vec_path, combined_ids, dim_, build_params, tmp, dist_func_, &scorer_cfgs_);
			builder.fit();
		}

		cleanup_build_pools(tmp);

		if (delta_idx_) {
			unlink_noexcept(combined_vec_path);
		}

		atomic_rename(tmp_delta, delta_path_);

		force_reload_indices();
	}

	void merge_delta_and_rebuild(ghnsw::Params build_params, const std::string& tmp_prefix_base, bool include_writer = true) {
		std::string merged_vec_path = unique_temp_file(base_index_path_, ".merged.tmp");
		std::vector<std::string> merged_ids;

		if (main_idx_) {
			main_idx_->export_alive_vectors_to_file(merged_vec_path, merged_ids);
		}

		if (delta_idx_) {
			std::vector<std::string> delta_ids;
			std::string delta_vec_tmp = unique_temp_file(base_index_path_, ".export.tmp");
			delta_idx_->export_alive_vectors_to_file(delta_vec_tmp, delta_ids);
			if (main_idx_) {
				append_vectors_to_file(merged_vec_path, delta_vec_tmp);
			} else {
				merged_vec_path = delta_vec_tmp;
			}

			merged_ids.insert(merged_ids.end(), delta_ids.begin(), delta_ids.end());

			if (main_idx_) {
				unlink_noexcept(delta_vec_tmp);
			}
		}

		if (include_writer) {
			if (!writer_.path().empty() && file_exists(writer_.path()) && !writer_.ids().empty()) {
				append_vectors_to_file(merged_vec_path, writer_.path());
				merged_ids.insert(merged_ids.end(), writer_.ids().begin(), writer_.ids().end());
			}
		}

		const std::string tmp = unique_temp_file(tmp_prefix_base);
		const std::string tmp_main = unique_temp_file(main_path_, ".new");
		build_params.save_path = tmp_main;
		build_params.quantization = params_.quantization;  // fixed when the index was created

		{
			ghnsw::Index builder(merged_vec_path, merged_ids, dim_, build_params, tmp, dist_func_, &scorer_cfgs_);
			builder.fit();
		}

		cleanup_build_pools(tmp);
		unlink_noexcept(merged_vec_path);

		atomic_rename(tmp_main, main_path_);

		force_reload_indices();

		delta_idx_.reset();
		delta_size_ = 0;
		unlink_noexcept(delta_path_);
	}

	void append_vectors_to_file(const std::string& dest_path, 
							   const std::string& src_path) {
		int fd_dest = ::open(dest_path.c_str(), O_WRONLY | O_APPEND | O_CREAT, 0644);
		if (fd_dest < 0) {
			throw std::runtime_error("append_vectors_to_file: failed to open dest: " + dest_path);
		}

		int fd_src = ::open(src_path.c_str(), O_RDONLY);
		if (fd_src < 0) {
			::close(fd_dest);
			throw std::runtime_error("append_vectors_to_file: failed to open src: " + src_path);
		}

		// char buf[65536];
		char buf[1024];
		ssize_t bytes_read;
		while ((bytes_read = ::read(fd_src, buf, sizeof(buf))) > 0) {
			ssize_t written = ::write(fd_dest, buf, bytes_read);
			if (written != bytes_read) {
				::close(fd_src);
				::close(fd_dest);
				throw std::runtime_error("append_vectors_to_file: write failed");
			}
		}

		::close(fd_src);
		::fsync(fd_dest);
		::close(fd_dest);
		ghnsw::Index::fsync_dir_of(dest_path);
	}


	// Builds this engine's scorer configs. They are passed to every Index it
	// opens or builds, so engines with different configs can share a process.
	void configure_scorers_once_() {
		const auto& l = lexical_cfg_;
		auto& lb = scorer_cfgs_.lexical_build;
		lb.w_title = l.build_title_weight;
		lb.w_attr = l.build_attr_weight;
		lb.w_category = l.build_category_weight;
		lb.w_subcategory = l.build_subcategory_weight;
		lb.w_vector = l.build_vector_weight;
		lb.title_alpha = l.build_title_alpha;
		lb.title_beta = l.build_title_beta;
		lb.category_penalty = l.build_category_penalty;
		lb.vector_normalized = l.vector_normalized;
		ops::prepare_lexical_config(lb);

		auto& ls = scorer_cfgs_.lexical_search;
		ls.w_title = l.search_title_weight;
		ls.w_attr = l.search_attr_weight;
		ls.w_category = l.search_category_weight;
		ls.w_subcategory = l.search_subcategory_weight;
		ls.w_vector = l.search_vector_weight;
		ls.title_alpha = l.search_title_alpha;
		ls.title_beta = l.search_title_beta;
		ls.category_penalty = l.search_category_penalty;
		ls.vector_normalized = l.vector_normalized;
		ops::prepare_lexical_config(ls);

		scorer_cfgs_.autocomplete_build.length_penalty = autocomplete_cfg_.build_length_penalty;
		scorer_cfgs_.autocomplete_build.position_decay = autocomplete_cfg_.build_position_decay;
		scorer_cfgs_.autocomplete_search.length_penalty = autocomplete_cfg_.search_length_penalty;
		scorer_cfgs_.autocomplete_search.position_decay = autocomplete_cfg_.search_position_decay;
	}

	std::string base_index_path_;
	std::string main_path_;
	std::string delta_path_;
	std::string lock_path_;
	std::string dist_func_;

	std::size_t dim_ = 0;
	ghnsw::Params params_;

	float delta_ratio_ = 0.10;

	std::unique_ptr<ghnsw::Index> main_idx_;
	std::unique_ptr<ghnsw::Index> delta_idx_;

	std::size_t main_size_ = 0;
	std::size_t delta_size_ = 0;

	// segment file versions loaded, for lazy reload
	FileStamp main_stamp_;
	FileStamp delta_stamp_;

	// pending ingest
	PendingMode pending_mode_ = PendingMode::None;
	std::string pending_vec_path_;
	VectorIngestWriter writer_;

	ghnsw::LexicalConfig lexical_cfg_;
	ghnsw::AutocompleteConfig autocomplete_cfg_;
	ghnsw::ScorerConfigs scorer_cfgs_;

};
}