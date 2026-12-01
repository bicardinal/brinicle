// brinicle-server: a thin HTTP layer over ShardedVectorEngine.
//
// The data directory holds all index state. Every index is a set of files
// "<data_dir>/<name>.*" described by "<name>.manifest"; on startup every
// manifest found there is opened. Indexes built in-process with the Python
// library (brinicle.VectorEngine("<data_dir>/<name>", ...)) are served as-is,
// and indexes written by the server open in-process the same way.
//
// An ingest streams its rows in one request body. Once the body is in, the
// build (finalize), like rebuild and optimize, runs as a background job: the
// request returns 202 with a job id and GET /jobs/{id} reports the outcome, so
// a long build never depends on a client or proxy keeping a connection open.
// Job records live in memory only; after a restart an unfinished job is
// unknown (404) and its temp files are removed by the startup cleanup.
//
// Every index has a long-lived engine instance that serves searches. Builds
// run on a separate, short-lived instance over the same files: an instance
// holds its state lock exclusively for a whole build, so building on the
// search instance would stall every search on the index until the build
// ends. The search instance picks up the new segments when the build is done
// (instances over one path coordinate through file locks and reload segments
// that changed on disk).
//
// Binary bodies are little-endian.

#include "sharded_hnsw_manager.h"

#include "httplib.h"
#include "json.hpp"

#include <condition_variable>
#include <csignal>
#include <deque>
#include <filesystem>
#include <map>
#include <optional>
#include <pthread.h>
#include <random>

namespace fs = std::filesystem;
using json = nlohmann::json;
using Engine = ghnsw_mgr::ShardedVectorEngine;

namespace {

constexpr const char* kVersion = "0.1.4";

// ---------------------------------------------------------------- errors

struct HttpError : std::runtime_error {
	int status;
	HttpError(int s, const std::string& msg) : std::runtime_error(msg), status(s) {}
};

[[noreturn]] void fail(int status, const std::string& msg) { throw HttpError(status, msg); }

long long now_ms() {
	return std::chrono::duration_cast<std::chrono::milliseconds>(
		std::chrono::system_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- json out

void append_json_string(std::string& out, const std::string& s) {
	out.push_back('"');
	for (unsigned char c : s) {
		switch (c) {
			case '"': out += "\\\""; break;
			case '\\': out += "\\\\"; break;
			case '\n': out += "\\n"; break;
			case '\r': out += "\\r"; break;
			case '\t': out += "\\t"; break;
			default:
				if (c < 0x20) {
					char buf[8];
					std::snprintf(buf, sizeof(buf), "\\u%04x", c);
					out += buf;
				} else {
					out.push_back(static_cast<char>(c));
				}
		}
	}
	out.push_back('"');
}

void append_id_array(std::string& out, const std::vector<std::string>& ids) {
	out.push_back('[');
	for (std::size_t i = 0; i < ids.size(); ++i) {
		if (i) out.push_back(',');
		append_json_string(out, ids[i]);
	}
	out.push_back(']');
}

void reply_json(httplib::Response& res, std::string body, int status = 200) {
	res.status = status;
	res.set_content(std::move(body), "application/json");
}

void reply_json(httplib::Response& res, const json& j, int status = 200) {
	reply_json(res, j.dump(), status);
}

// ---------------------------------------------------------------- input

bool valid_utf8(const char* s, std::size_t n) {
	std::size_t i = 0;
	while (i < n) {
		unsigned char c = static_cast<unsigned char>(s[i]);
		std::size_t len = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
		if (len == 0 || i + len > n) return false;
		for (std::size_t k = 1; k < len; ++k) {
			if ((static_cast<unsigned char>(s[i + k]) >> 6) != 0x2) return false;
		}
		i += len;
	}
	return true;
}

bool valid_name(const std::string& name) {
	if (name.empty() || name.size() > 64) return false;
	for (char c : name) {
		if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-')) return false;
	}
	return true;
}

long long param_int(const httplib::Request& req, const char* key, long long fallback) {
	if (!req.has_param(key)) return fallback;
	const std::string v = req.get_param_value(key);
	try {
		std::size_t used = 0;
		long long x = std::stoll(v, &used);
		if (used != v.size()) throw std::invalid_argument(v);
		return x;
	} catch (...) {
		fail(400, std::string("query parameter '") + key + "' must be an integer");
	}
}

float param_float(const httplib::Request& req, const char* key, float fallback) {
	if (!req.has_param(key)) return fallback;
	const std::string v = req.get_param_value(key);
	try {
		std::size_t used = 0;
		float x = std::stof(v, &used);
		if (used != v.size()) throw std::invalid_argument(v);
		return x;
	} catch (...) {
		fail(400, std::string("query parameter '") + key + "' must be a number");
	}
}

bool param_bool(const httplib::Request& req, const char* key, bool fallback) {
	if (!req.has_param(key)) return fallback;
	const std::string v = req.get_param_value(key);
	if (v == "1" || v == "true") return true;
	if (v == "0" || v == "false") return false;
	fail(400, std::string("query parameter '") + key + "' must be true|false|1|0");
}

int param_n_jobs(const httplib::Request& req) {
	const long long n = param_int(req, "n_jobs", 1);
	const long long cpus = std::max(1u, std::thread::hardware_concurrency());
	if (n == -1 || n > cpus) return static_cast<int>(cpus);
	if (n < 1) fail(400, "'n_jobs' must be >= 1, or -1 for all CPUs");
	return static_cast<int>(n);
}

json parse_json_body(const httplib::Request& req) {
	if (req.body.empty()) return json::object();
	try {
		json j = json::parse(req.body);
		if (!j.is_object()) fail(400, "request body must be a JSON object");
		return j;
	} catch (const json::exception& e) {
		fail(400, std::string("invalid JSON body: ") + e.what());
	}
}

template <class T>
T json_get(const json& j, const char* key, T fallback) {
	auto it = j.find(key);
	if (it == j.end() || it->is_null()) return fallback;
	try {
		return it->get<T>();
	} catch (const json::exception&) {
		fail(400, std::string("field '") + key + "' has the wrong type");
	}
}

std::map<std::string, std::string> read_manifest(const std::string& path) {
	std::map<std::string, std::string> kv;
	std::ifstream in(path);
	std::string line;
	while (std::getline(in, line)) {
		const auto eq = line.find('=');
		if (eq != std::string::npos) kv[line.substr(0, eq)] = line.substr(eq + 1);
	}
	return kv;
}

// ---------------------------------------------------------------- jobs

struct Job {
	std::string id;
	std::string index;
	std::string kind;  // ingest | rebuild | optimize | cleanup
	std::string state = "running";  // running | done | failed
	std::string error;
	std::string mode;  // ingest only
	std::size_t ingested = 0;
	bool rebuilt = false;  // the main segment was rebuilt (build, merge or compaction)
	std::size_t main_size = 0;
	std::size_t delta_size = 0;
	long long started_ms = 0;
	long long finished_ms = 0;

	json to_json() const {
		json j;
		j["id"] = id;
		j["index"] = index;
		j["kind"] = kind;
		j["state"] = state;
		j["error"] = error.empty() ? json(nullptr) : json(error);
		if (kind == "ingest") {
			j["mode"] = mode;
			j["ingested"] = ingested;
		}
		j["rebuilt"] = rebuilt;
		if (state == "done") {
			j["main_size"] = main_size;
			j["delta_size"] = delta_size;
		}
		j["started_ms"] = started_ms;
		j["finished_ms"] = finished_ms ? json(finished_ms) : json(nullptr);
		return j;
	}
};

// Job records, in memory. Finished ones are kept up to a bound so clients
// can still read the outcome after they finish.
class JobTable {
public:
	JobTable() {
		std::random_device rd;
		char buf[16];
		std::snprintf(buf, sizeof(buf), "%08x", rd());
		instance_ = buf;
	}

	std::string new_id() { return instance_ + "-" + std::to_string(++counter_); }

	void put(const Job& j) {
		std::lock_guard lk(mu_);
		jobs_[j.id] = j;
	}

	void finish(const Job& j) {
		std::lock_guard lk(mu_);
		jobs_[j.id] = j;
		finished_.push_back(j.id);
		while (finished_.size() > kKeepFinished) {
			jobs_.erase(finished_.front());
			finished_.pop_front();
		}
	}

	std::optional<Job> get(const std::string& id) {
		std::lock_guard lk(mu_);
		auto it = jobs_.find(id);
		if (it == jobs_.end()) return std::nullopt;
		return it->second;
	}

	// Background job threads: started detached, counted so shutdown can
	// wait for them before the engines are destroyed.
	void started() {
		std::lock_guard lk(mu_);
		++active_;
	}
	void ended() {
		{
			std::lock_guard lk(mu_);
			--active_;
		}
		cv_.notify_all();
	}
	void wait_all() {
		std::unique_lock lk(mu_);
		if (active_ > 0) {
			std::fprintf(stderr, "[brinicle] waiting for %d running job(s) to finish\n", active_);
		}
		cv_.wait(lk, [&] { return active_ == 0; });
	}

private:
	static constexpr std::size_t kKeepFinished = 1000;
	std::string instance_;
	std::atomic<uint64_t> counter_{0};
	std::mutex mu_;
	std::condition_variable cv_;
	int active_ = 0;
	std::map<std::string, Job> jobs_;
	std::deque<std::string> finished_;
};

JobTable g_jobs;

// ---------------------------------------------------------------- registry

struct IndexEntry {
	std::string name;
	std::string path;  // base path, "<data_dir>/<name>"
	std::shared_ptr<Engine> engine;  // serves searches, info and deletes
	int default_ef = 64;

	// One write at a time per index (ingest, build jobs, delete, drop).
	// A conflicting write gets 423 instead of queueing behind a long build.
	// Searches never take this; the engine's own locks keep them safe
	// alongside a write.
	std::mutex mu;
	std::string busy;         // what holds the index, "" when idle
	std::string running_job;  // its job id, if it is a job
};

void claim(IndexEntry& e, const std::string& what, const std::string& job_id = "") {
	std::lock_guard lk(e.mu);
	if (!e.busy.empty()) {
		fail(423, "index '" + e.name + "' is busy (" + e.busy + "); retry when it finishes");
	}
	e.busy = what;
	e.running_job = job_id;
}

void unclaim(IndexEntry& e) {
	std::lock_guard lk(e.mu);
	e.busy.clear();
	e.running_job.clear();
}

// Releases a claim on scope exit unless the claim was handed to a job.
struct ClaimGuard {
	IndexEntry& e;
	bool handed_off = false;
	~ClaimGuard() {
		if (!handed_off) unclaim(e);
	}
};

// A separate instance for a build, so the build's exclusive state lock never
// blocks searches on the entry's instance.
std::shared_ptr<Engine> open_writer(const IndexEntry& e) {
	return std::make_shared<Engine>(e.path, 0, 0);  // shards and dim from the manifest
}

// Runs work on a detached thread as job `job` on index `entry`, which the
// caller has claimed. The claim is released when the job ends. work runs on
// `writer` (a fresh one if null); the search instance reloads afterwards.
void start_job(std::shared_ptr<IndexEntry> entry, Job job, std::function<void(Engine&, Job&)> work,
               std::shared_ptr<Engine> writer = nullptr) {
	g_jobs.put(job);
	g_jobs.started();
	std::thread([entry, job, work, writer]() mutable {
		try {
			if (!writer) writer = open_writer(*entry);
			work(*writer, job);
			writer.reset();
			entry->engine->refresh();
			job.state = "done";
		} catch (const std::exception& ex) {
			job.state = "failed";
			job.error = ex.what();
		} catch (...) {
			job.state = "failed";
			job.error = "unknown error";
		}
		job.finished_ms = now_ms();
		if (job.state == "failed") {
			std::fprintf(stderr, "[brinicle] %s job %s on '%s' failed: %s\n",
			             job.kind.c_str(), job.id.c_str(), job.index.c_str(), job.error.c_str());
		}
		g_jobs.finish(job);
		unclaim(*entry);
		g_jobs.ended();
	}).detach();
}

Job new_job(const IndexEntry& e, const std::string& kind) {
	Job j;
	j.id = g_jobs.new_id();
	j.index = e.name;
	j.kind = kind;
	j.started_ms = now_ms();
	return j;
}

void fill_sizes(Engine& eng, Job& j) {
	j.main_size = eng.main_size();
	j.delta_size = eng.delta_size();
}

class Registry {
public:
	explicit Registry(std::string data_dir) : dir_(std::move(data_dir)) {}

	void load_existing() {
		for (const auto& e : fs::directory_iterator(dir_)) {
			if (!e.is_regular_file() || e.path().extension() != ".manifest") continue;
			const std::string name = e.path().stem().string();
			if (!valid_name(name)) {
				std::fprintf(stderr, "[brinicle] skipping %s: invalid index name\n", e.path().c_str());
				continue;
			}
			try {
				// n_shards = 0 and dim = 0: take both from the manifest.
				auto entry = open_entry(name, std::make_shared<Engine>(dir_ + "/" + name, 0, 0));
				std::unique_lock lk(mu_);
				map_[name] = entry;
				std::fprintf(stderr, "[brinicle] loaded index '%s' (dim=%zu, shards=%zu)\n",
				             name.c_str(), entry->engine->dim(), entry->engine->n_shards());
			} catch (const std::exception& ex) {
				std::fprintf(stderr, "[brinicle] failed to load index '%s': %s\n", name.c_str(), ex.what());
			}
		}
	}

	std::shared_ptr<IndexEntry> get(const std::string& name) const {
		std::shared_lock lk(mu_);
		auto it = map_.find(name);
		if (it == map_.end()) fail(404, "index '" + name + "' not found");
		return it->second;
	}

	std::vector<std::shared_ptr<IndexEntry>> all() const {
		std::shared_lock lk(mu_);
		std::vector<std::shared_ptr<IndexEntry>> out;
		for (auto& [_, e] : map_) out.push_back(e);
		return out;
	}

	std::shared_ptr<IndexEntry> create(const std::string& name, const std::function<std::shared_ptr<Engine>(const std::string&)>& make) {
		std::unique_lock lk(mu_);
		const std::string path = dir_ + "/" + name;
		if (map_.count(name) || fs::exists(path + ".manifest")) {
			fail(409, "index '" + name + "' already exists");
		}
		auto entry = open_entry(name, make(path));
		map_[name] = entry;
		return entry;
	}

	void remove(const std::string& name) {
		std::unique_lock lk(mu_);
		map_.erase(name);
	}

private:
	std::shared_ptr<IndexEntry> open_entry(const std::string& name, std::shared_ptr<Engine> engine) {
		auto entry = std::make_shared<IndexEntry>();
		entry->name = name;
		entry->path = dir_ + "/" + name;
		entry->engine = std::move(engine);
		auto kv = read_manifest(entry->path + ".manifest");
		if (auto it = kv.find("ef_search"); it != kv.end()) entry->default_ef = std::stoi(it->second);
		return entry;
	}

	std::string dir_;
	mutable std::shared_mutex mu_;
	std::map<std::string, std::shared_ptr<IndexEntry>> map_;
};

json index_info(IndexEntry& e) {
	auto kv = read_manifest(e.path + ".manifest");
	json j;
	j["name"] = e.name;
	j["dim"] = e.engine->dim();
	j["n_shards"] = e.engine->n_shards();
	j["dist_func"] = kv["dist_func"];
	j["delta_ratio"] = kv.count("delta_ratio") ? std::stod(kv["delta_ratio"]) : 0.0;
	j["M"] = kv.count("M") ? std::stoi(kv["M"]) : 0;
	j["ef_construction"] = kv.count("ef_construction") ? std::stoi(kv["ef_construction"]) : 0;
	j["ef_search"] = e.default_ef;
	j["quantization"] = e.engine->quantization().empty() ? json(nullptr) : json(e.engine->quantization());
	e.engine->refresh();  // show segments a build or another process just wrote
	j["has_index"] = e.engine->has_index();
	j["main_size"] = e.engine->main_size();
	j["delta_size"] = e.engine->delta_size();
	j["generation"] = e.engine->generation();
	{
		std::lock_guard lk(e.mu);
		j["busy"] = !e.busy.empty();
		j["running_job"] = e.running_job.empty() ? json(nullptr) : json(e.running_job);
	}
	return j;
}

// ---------------------------------------------------------------- handlers

void apply_lexical(const json& j, ghnsw::LexicalConfig& c) {
	if (!j.is_object()) fail(400, "lexical_config must be an object");
#define LEX(f) c.f = json_get<decltype(c.f)>(j, #f, c.f)
	LEX(build_title_weight); LEX(build_attr_weight); LEX(build_category_weight);
	LEX(build_subcategory_weight); LEX(build_vector_weight); LEX(build_category_penalty);
	LEX(search_title_weight); LEX(search_attr_weight); LEX(search_category_weight);
	LEX(search_subcategory_weight); LEX(search_vector_weight); LEX(search_category_penalty);
	LEX(build_title_alpha); LEX(build_title_beta); LEX(search_title_alpha); LEX(search_title_beta);
	LEX(vector_normalized);
#undef LEX
}

void apply_autocomplete(const json& j, ghnsw::AutocompleteConfig& c) {
	if (!j.is_object()) fail(400, "autocomplete_config must be an object");
#define AC(f) c.f = json_get<decltype(c.f)>(j, #f, c.f)
	AC(search_length_penalty); AC(search_position_decay); AC(build_length_penalty); AC(build_position_decay);
#undef AC
}

void handle_create(Registry& reg, const httplib::Request& req, httplib::Response& res) {
	const json body = parse_json_body(req);
	const std::string name = json_get<std::string>(body, "name", "");
	if (!valid_name(name)) fail(400, "'name' must be 1-64 characters of A-Z a-z 0-9 _ -");

	const long long dim = json_get<long long>(body, "dim", 0);
	if (dim <= 0) fail(400, "'dim' must be a positive integer");

	const std::string dist = json_get<std::string>(body, "dist_func", "l2");
	static const std::set<std::string> kDists = {"l2", "cosine_distance", "dot_product_distance", "lexical", "autocomplete"};
	if (!kDists.count(dist)) fail(400, "'dist_func' must be one of l2, cosine_distance, dot_product_distance, lexical, autocomplete");

	const long long n_shards = json_get<long long>(body, "n_shards", 1);
	if (n_shards < 1 || n_shards > 4096) fail(400, "'n_shards' must be in [1, 4096]");

	const float delta_ratio = json_get<float>(body, "delta_ratio", 0.10f);
	if (!(delta_ratio > 0.0f && delta_ratio <= 0.5f)) fail(400, "'delta_ratio' must be in (0, 0.5]");

	ghnsw::Params p;
	p.M = static_cast<int>(json_get<long long>(body, "M", 16));
	p.ef_construction = static_cast<int>(json_get<long long>(body, "ef_construction", 200));
	p.ef_search = static_cast<int>(json_get<long long>(body, "ef_search", 64));
	p.build_n_threads = static_cast<uint32_t>(json_get<long long>(body, "build_n_threads", 1));
	p.rng_seed = static_cast<uint64_t>(json_get<long long>(body, "seed", 0));
	if (p.M < 2 || p.M > 2048) fail(400, "'M' must be in [2, 2048]");
	if (p.ef_construction < 1 || p.ef_search < 1) fail(400, "'ef_construction' and 'ef_search' must be >= 1");
	if (p.build_n_threads < 1) fail(400, "'build_n_threads' must be >= 1");
	if (body.contains("quantization") && !body["quantization"].is_null()) {
		p.quantization = json_get<std::string>(body, "quantization", "");
		if (p.quantization == "none") p.quantization.clear();
		if (!p.quantization.empty() && p.quantization != "sq8") fail(400, "'quantization' must be null or \"sq8\"");
		if (!p.quantization.empty() && dist != "l2") fail(400, "'quantization' \"sq8\" needs dist_func \"l2\"");
	}

	ghnsw::LexicalConfig lex;
	ghnsw::AutocompleteConfig ac;
	if (body.contains("lexical_config")) apply_lexical(body["lexical_config"], lex);
	if (body.contains("autocomplete_config")) apply_autocomplete(body["autocomplete_config"], ac);

	auto entry = reg.create(name, [&](const std::string& path) {
		return std::make_shared<Engine>(path, static_cast<std::size_t>(n_shards), static_cast<std::size_t>(dim),
		                                delta_ratio, p, dist, lex, ac);
	});
	reply_json(res, index_info(*entry), 201);
}

// Row format: [u16 id_len][id_len bytes of UTF-8 id][dim x f32], repeated.
// The rows are read here; the build runs as a job (202 + job).
void handle_ingest(Registry& reg, const httplib::Request& req, httplib::Response& res,
                   const httplib::ContentReader& reader) {
	std::shared_ptr<IndexEntry> entry;
	std::string mode;
	bool optimize = true;
	Job job;
	try {
		entry = reg.get(req.matches[1]);
		mode = req.has_param("mode") ? req.get_param_value("mode") : "upsert";
		if (mode != "build" && mode != "insert" && mode != "upsert") fail(400, "'mode' must be build|insert|upsert");
		// optimize=true keeps the delta segment at most delta_ratio of the
		// main one (merging into a full rebuild when it would grow past that)
		// and compacts deletes once they pass delta_ratio. Without it every
		// insert rebuilds an ever-growing delta.
		optimize = param_bool(req, "optimize", true);
		job = new_job(*entry, "ingest");
		job.mode = mode;
		claim(*entry, "ingest job " + job.id, job.id);
	} catch (...) {
		// Rejected before reading the body: drain it, so the client gets this
		// error instead of a broken connection halfway through its upload.
		reader([](const char*, std::size_t) { return true; });
		throw;
	}
	ClaimGuard guard{*entry};

	auto writer = open_writer(*entry);
	Engine& eng = *writer;
	const std::size_t dim = eng.dim();
	const std::size_t vec_bytes = dim * sizeof(float);

	std::string buf;
	std::size_t rows = 0;
	std::string error;
	int error_status = 400;
	std::vector<float> vec(dim);
	std::string id;

	eng.init(mode);

	const bool read_ok = reader([&](const char* data, std::size_t len) {
		buf.append(data, len);
		std::size_t pos = 0;
		try {
			while (buf.size() - pos >= 2) {
				uint16_t id_len;
				std::memcpy(&id_len, buf.data() + pos, 2);
				if (buf.size() - pos < 2 + id_len + vec_bytes) break;
				if (id_len == 0) throw HttpError(400, "row " + std::to_string(rows) + ": empty id");
				const char* id_ptr = buf.data() + pos + 2;
				if (!valid_utf8(id_ptr, id_len)) throw HttpError(400, "row " + std::to_string(rows) + ": id is not valid UTF-8");
				id.assign(id_ptr, id_len);
				std::memcpy(vec.data(), id_ptr + id_len, vec_bytes);
				eng.ingest(id, vec.data());
				++rows;
				pos += 2 + id_len + vec_bytes;
			}
		} catch (const HttpError& ex) {
			error = ex.what();
			error_status = ex.status;
			return false;
		} catch (const std::exception& ex) {
			error = "row " + std::to_string(rows) + ": " + ex.what();
			return false;
		}
		buf.erase(0, pos);
		return true;
	});

	if (error.empty() && !read_ok) error = "request body ended before it was fully read";
	if (error.empty() && !buf.empty()) {
		error = "body has " + std::to_string(buf.size()) + " trailing bytes that do not form a full row";
	}
	if (error.empty() && rows == 0) error = "body contains no rows";

	if (!error.empty()) {
		eng.close();  // drops the pending ingest and its temp files
		fail(error_status, error);
	}

	job.ingested = rows;
	start_job(entry, job, [optimize](Engine& eng, Job& j) {
		ghnsw::Params build;
		build.M = 0;  // 0 = use the parameters stored in the manifest
		try {
			eng.finalize(build, optimize);
		} catch (...) {
			eng.close();
			throw;
		}
		// New rows land in the delta unless the main segment was rebuilt
		// (a build, a first build of an empty shard, or a merge).
		j.rebuilt = eng.delta_size() == 0;
		if (optimize && eng.needs_rebuild()) {
			eng.optimize_graph();
			j.rebuilt = true;
		}
		fill_sizes(eng, j);
	}, writer);
	guard.handed_off = true;
	reply_json(res, job.to_json(), 202);
}

const float* query_vectors(const httplib::Request& req, std::size_t dim, std::size_t& nq, std::vector<float>& scratch) {
	const std::size_t vec_bytes = dim * sizeof(float);
	if (req.body.empty() || req.body.size() % vec_bytes != 0) {
		fail(400, "body must be float32 vectors of dim=" + std::to_string(dim) + " (" +
		          std::to_string(vec_bytes) + " bytes each), got " + std::to_string(req.body.size()) + " bytes");
	}
	nq = req.body.size() / vec_bytes;
	scratch.resize(nq * dim);  // copy: the body is not guaranteed to be 4-byte aligned
	std::memcpy(scratch.data(), req.body.data(), req.body.size());
	return scratch.data();
}

void handle_search(Registry& reg, const httplib::Request& req, httplib::Response& res) {
	auto entry = reg.get(req.matches[1]);
	Engine& eng = *entry->engine;
	const int k = static_cast<int>(param_int(req, "k", 10));
	const int efs = static_cast<int>(param_int(req, "efs", entry->default_ef));
	const int n_jobs = param_n_jobs(req);
	const float threshold = param_float(req, "threshold", std::numeric_limits<float>::infinity());
	const bool compress = param_bool(req, "compress_search", false);
	if (compress && eng.quantization().empty())
		fail(400, "'compress_search' needs an index created with \"quantization\": \"sq8\"");
	const bool distances = param_bool(req, "distances", false);
	if (k < 1 || k > 100000) fail(400, "'k' must be in [1, 100000]");
	if (efs < 1) fail(400, "'efs' must be >= 1");

	std::size_t nq = 0;
	std::vector<float> scratch;
	const float* q = query_vectors(req, eng.dim(), nq, scratch);
	if (nq != 1) fail(400, "/search takes exactly one vector; use /search/batch for several");

	std::string out;
	if (distances) {
		auto r = eng.search_with_distance(q, k, efs, threshold, n_jobs, compress);
		out = "{\"results\":[";
		for (std::size_t i = 0; i < r.size(); ++i) {
			if (i) out.push_back(',');
			out += "{\"id\":";
			append_json_string(out, r[i].first);
			char buf[32];
			std::snprintf(buf, sizeof(buf), ",\"distance\":%.9g}", r[i].second);
			out += buf;
		}
		out += "]}";
	} else {
		auto ids = eng.search(q, k, efs, threshold, n_jobs, compress);
		out = "{\"ids\":";
		append_id_array(out, ids);
		out.push_back('}');
	}
	reply_json(res, std::move(out));
}

void handle_search_batch(Registry& reg, const httplib::Request& req, httplib::Response& res) {
	auto entry = reg.get(req.matches[1]);
	Engine& eng = *entry->engine;
	const int k = static_cast<int>(param_int(req, "k", 10));
	const int efs = static_cast<int>(param_int(req, "efs", entry->default_ef));
	const int n_jobs = param_n_jobs(req);
	const float threshold = param_float(req, "threshold", std::numeric_limits<float>::infinity());
	const bool compress = param_bool(req, "compress_search", false);
	if (compress && eng.quantization().empty())
		fail(400, "'compress_search' needs an index created with \"quantization\": \"sq8\"");
	if (k < 1 || k > 100000) fail(400, "'k' must be in [1, 100000]");
	if (efs < 1) fail(400, "'efs' must be >= 1");

	std::size_t nq = 0;
	std::vector<float> scratch;
	const float* q = query_vectors(req, eng.dim(), nq, scratch);
	auto results = eng.search_batch(q, nq, k, efs, threshold, n_jobs, compress);

	std::string out = "{\"ids\":[";
	for (std::size_t i = 0; i < results.size(); ++i) {
		if (i) out.push_back(',');
		append_id_array(out, results[i]);
	}
	out += "]}";
	reply_json(res, std::move(out));
}

void handle_delete_items(Registry& reg, const httplib::Request& req, httplib::Response& res) {
	auto entry = reg.get(req.matches[1]);
	const json body = parse_json_body(req);
	if (!body.contains("ids") || !body["ids"].is_array()) fail(400, "body must be {\"ids\": [...]}");
	std::vector<std::string> ids;
	try {
		ids = body["ids"].get<std::vector<std::string>>();
	} catch (const json::exception&) {
		fail(400, "'ids' must be an array of strings");
	}

	claim(*entry, "delete");
	ClaimGuard guard{*entry};
	std::vector<std::string> not_found;
	const std::size_t deleted = entry->engine->delete_external_ids(ids, &not_found);
	json j;
	j["deleted"] = deleted;
	j["not_found"] = not_found;
	reply_json(res, j);
}

// ---------------------------------------------------------------- main

struct Options {
	std::string host = "0.0.0.0";
	int port = 1984;
	std::string data_dir = "/data";
	int threads = 0;
	long long max_body_mb = 64;
	bool healthcheck = false;
};

const char* env_or(const char* key, const char* fallback) {
	const char* v = std::getenv(key);
	return (v && *v) ? v : fallback;
}

Options parse_options(int argc, char** argv) {
	Options o;
	o.host = env_or("BRINICLE_HOST", o.host.c_str());
	o.port = std::atoi(env_or("BRINICLE_PORT", "1984"));
	o.data_dir = env_or("BRINICLE_DATA_DIR", o.data_dir.c_str());
	o.threads = std::atoi(env_or("BRINICLE_THREADS", "0"));
	o.max_body_mb = std::atoll(env_or("BRINICLE_MAX_BODY_MB", "64"));

	for (int i = 1; i < argc; ++i) {
		std::string a = argv[i];
		auto next = [&]() -> std::string {
			if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
			return argv[++i];
		};
		if (a == "--host") o.host = next();
		else if (a == "--port") o.port = std::stoi(next());
		else if (a == "--data-dir") o.data_dir = next();
		else if (a == "--threads") o.threads = std::stoi(next());
		else if (a == "--max-body-mb") o.max_body_mb = std::stoll(next());
		else if (a == "healthcheck" || a == "--healthcheck") o.healthcheck = true;
		else if (a == "--version") { std::printf("brinicle-server %s\n", kVersion); std::exit(0); }
		else if (a == "-h" || a == "--help") {
			std::printf(
				"usage: brinicle-server [--host H] [--port P] [--data-dir DIR] [--threads N] [--max-body-mb MB]\n"
				"       brinicle-server healthcheck [--port P]\n\n"
				"env: BRINICLE_HOST, BRINICLE_PORT, BRINICLE_DATA_DIR, BRINICLE_THREADS, BRINICLE_MAX_BODY_MB\n");
			std::exit(0);
		} else {
			std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
			std::exit(2);
		}
	}
	if (o.threads <= 0) o.threads = std::max(4u, std::thread::hardware_concurrency());
	if (o.max_body_mb <= 0) {
		std::fprintf(stderr, "--max-body-mb must be > 0\n");
		std::exit(2);
	}
	return o;
}

bool ends_with(const std::string& s, const std::string& suffix) {
	return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

int main(int argc, char** argv) {
	const Options opt = parse_options(argc, argv);

	if (opt.healthcheck) {
		httplib::Client cli("127.0.0.1", opt.port);
		cli.set_connection_timeout(2);
		cli.set_read_timeout(2);
		auto r = cli.Get("/health");
		return (r && r->status == 200) ? 0 : 1;
	}

	// Block SIGINT/SIGTERM in every thread; a dedicated thread waits for them
	// and stops the server, so shutdown never runs inside a signal handler.
	sigset_t sigs;
	sigemptyset(&sigs);
	sigaddset(&sigs, SIGINT);
	sigaddset(&sigs, SIGTERM);
	pthread_sigmask(SIG_BLOCK, &sigs, nullptr);

	std::error_code ec;
	fs::create_directories(opt.data_dir, ec);
	if (!fs::is_directory(opt.data_dir)) {
		std::fprintf(stderr, "[brinicle] data dir %s is not a directory\n", opt.data_dir.c_str());
		return 1;
	}

	Registry reg(fs::absolute(opt.data_dir).lexically_normal().string());
	reg.load_existing();

	// Remove temp files a crashed build left behind. One job per index, so
	// the server starts serving searches at once even if another process
	// holds an index's lock for a while.
	for (auto& entry : reg.all()) {
		Job job = new_job(*entry, "cleanup");
		claim(*entry, "cleanup job " + job.id, job.id);
		start_job(entry, job, [](Engine& eng, Job& j) {
			eng.cleanup_temps();
			fill_sizes(eng, j);
		});
	}

	httplib::Server svr;
	svr.new_task_queue = [n = opt.threads] { return new httplib::ThreadPool(static_cast<std::size_t>(n)); };
	svr.set_keep_alive_max_count(100000);
	svr.set_keep_alive_timeout(30);
	svr.set_read_timeout(300);
	svr.set_write_timeout(300);
	svr.set_tcp_nodelay(true);

	// Every body except an ingest stream is read into memory, so cap those
	// before they are read. Ingest bodies are streamed row by row and are not
	// capped. (httplib's own limit would apply to the ingest stream too.)
	const unsigned long long max_body = static_cast<unsigned long long>(opt.max_body_mb) << 20;
	svr.set_pre_routing_handler([max_body](const httplib::Request& req, httplib::Response& res) {
		if (ends_with(req.path, "/ingest")) return httplib::Server::HandlerResponse::Unhandled;
		auto reject = [&](int status, const std::string& msg) {
			json j;
			j["error"] = msg;
			reply_json(res, j, status);
			res.set_header("Connection", "close");  // the body was not read
			return httplib::Server::HandlerResponse::Handled;
		};
		if (req.has_header("Transfer-Encoding") &&
		    req.get_header_value("Transfer-Encoding").find("chunked") != std::string::npos) {
			return reject(411, "chunked request bodies are only accepted by /ingest; send Content-Length");
		}
		if (req.has_header("Content-Length")) {
			unsigned long long len = 0;
			try {
				len = std::stoull(req.get_header_value("Content-Length"));
			} catch (...) {
				return reject(400, "invalid Content-Length");
			}
			if (len > max_body) {
				return reject(413, "request body of " + std::to_string(len) + " bytes exceeds the limit of " +
				                   std::to_string(max_body) + " bytes (BRINICLE_MAX_BODY_MB)");
			}
		}
		return httplib::Server::HandlerResponse::Unhandled;
	});

	svr.set_exception_handler([](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
		int status = 500;
		std::string msg = "internal error";
		try {
			std::rethrow_exception(ep);
		} catch (const HttpError& e) {
			status = e.status;
			msg = e.what();
		} catch (const std::invalid_argument& e) {
			status = 400;
			msg = e.what();
		} catch (const std::exception& e) {
			msg = e.what();
		}
		json j;
		j["error"] = msg;
		reply_json(res, j, status);
	});

	auto health = [&](const httplib::Request&, httplib::Response& res) {
		json j;
		j["status"] = "ok";
		j["version"] = kVersion;
		j["indexes"] = reg.all().size();
		reply_json(res, j);
	};
	svr.Get("/", health);
	svr.Get("/health", health);

	svr.Get("/indexes", [&](const httplib::Request&, httplib::Response& res) {
		json arr = json::array();
		for (auto& e : reg.all()) arr.push_back(index_info(*e));
		json j;
		j["indexes"] = arr;
		reply_json(res, j);
	});

	svr.Post("/indexes", [&](const httplib::Request& req, httplib::Response& res) { handle_create(reg, req, res); });

	svr.Get(R"(/jobs/([A-Za-z0-9-]{1,64}))", [&](const httplib::Request& req, httplib::Response& res) {
		auto job = g_jobs.get(req.matches[1]);
		if (!job) fail(404, "job '" + std::string(req.matches[1]) + "' not found (unknown, or the server restarted)");
		reply_json(res, job->to_json());
	});

	const std::string N = "([A-Za-z0-9_-]{1,64})";

	svr.Get("/indexes/" + N, [&](const httplib::Request& req, httplib::Response& res) {
		reply_json(res, index_info(*reg.get(req.matches[1])));
	});

	svr.Delete("/indexes/" + N, [&](const httplib::Request& req, httplib::Response& res) {
		auto entry = reg.get(req.matches[1]);
		claim(*entry, "drop");  // never released: the entry is removed
		entry->engine->destroy();
		reg.remove(entry->name);
		json j;
		j["deleted"] = entry->name;
		reply_json(res, j);
	});

	svr.Post("/indexes/" + N + "/ingest",
	         [&](const httplib::Request& req, httplib::Response& res, const httplib::ContentReader& reader) {
		         handle_ingest(reg, req, res, reader);
	         });

	svr.Post("/indexes/" + N + "/search", [&](const httplib::Request& req, httplib::Response& res) {
		handle_search(reg, req, res);
	});

	svr.Post("/indexes/" + N + "/search/batch", [&](const httplib::Request& req, httplib::Response& res) {
		handle_search_batch(reg, req, res);
	});

	svr.Post("/indexes/" + N + "/delete", [&](const httplib::Request& req, httplib::Response& res) {
		handle_delete_items(reg, req, res);
	});

	svr.Post("/indexes/" + N + "/rebuild", [&](const httplib::Request& req, httplib::Response& res) {
		auto entry = reg.get(req.matches[1]);
		Job job = new_job(*entry, "rebuild");
		claim(*entry, "rebuild job " + job.id, job.id);
		start_job(entry, job, [](Engine& eng, Job& j) {
			ghnsw::Params p;
			p.M = 0;  // use the parameters stored in the manifest
			eng.rebuild_compact(p);
			j.rebuilt = true;
			fill_sizes(eng, j);
		});
		reply_json(res, job.to_json(), 202);
	});

	svr.Post("/indexes/" + N + "/optimize", [&](const httplib::Request& req, httplib::Response& res) {
		auto entry = reg.get(req.matches[1]);
		Job job = new_job(*entry, "optimize");
		claim(*entry, "optimize job " + job.id, job.id);
		start_job(entry, job, [](Engine& eng, Job& j) {
			if (eng.needs_rebuild()) {
				eng.optimize_graph();
				j.rebuilt = true;
			}
			fill_sizes(eng, j);
		});
		reply_json(res, job.to_json(), 202);
	});

	std::thread signal_thread([&] {
		int sig = 0;
		sigwait(&sigs, &sig);
		std::fprintf(stderr, "[brinicle] signal %d, shutting down\n", sig);
		svr.stop();
	});

	std::fprintf(stderr, "[brinicle] brinicle-server %s listening on %s:%d, data dir %s, %d threads\n",
	             kVersion, opt.host.c_str(), opt.port, opt.data_dir.c_str(), opt.threads);

	const bool ok = svr.listen(opt.host, opt.port);
	if (!ok) {
		std::fprintf(stderr, "[brinicle] failed to listen on %s:%d\n", opt.host.c_str(), opt.port);
		pthread_kill(signal_thread.native_handle(), SIGTERM);
	}
	signal_thread.join();
	// A build in progress finishes before the engines are destroyed. (A
	// SIGKILL meanwhile leaves temp files, removed at the next startup.)
	g_jobs.wait_all();
	return ok ? 0 : 1;
}
