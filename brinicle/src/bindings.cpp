#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cmath>
#include <cstring>
#include <limits>
#include "sharded_hnsw_manager.h"
#include "knn.h"



#ifdef _OPENMP
  #include <omp.h>
#endif

namespace py = pybind11;
using ops::BruteForceKNN;


static inline void check_f32_2d(const py::array &a, const char* name) {
	if (!py::isinstance<py::array>(a)) throw std::runtime_error(std::string(name) + " must be ndarray");
	if (a.ndim() != 2) throw std::runtime_error(std::string(name) + " must be 2-D float32");
}

static inline void check_f32_1d(const py::array &a, const char* name) {
	if (!py::isinstance<py::array>(a)) throw std::runtime_error(std::string(name) + " must be ndarray");
	if (a.ndim() != 1) throw std::runtime_error(std::string(name) + " must be 1-D float32");
}

// What every search is asked: at least one result, and a query of finite
// numbers. Ingest refuses NaN and Inf already; in a query they gave every
// distance as NaN, and a ranking of nothing.
// nq queries of dim numbers each, one after another.
static inline void check_query(const float* q, std::size_t nq, std::size_t dim, int k, const char* name) {
	if (k < 1) throw py::value_error(std::string(name) + ": k must be at least 1");
	for (std::size_t i = 0; i < nq * dim; ++i) {
		if (!std::isfinite(q[i])) {
			const std::string which = nq > 1 ? "query " + std::to_string(i / dim) : "query";
			throw py::value_error(std::string(name) + ": " + which + " contains NaN/Inf at index " + std::to_string(i % dim));
		}
	}
}

PYBIND11_MODULE(_brinicle, m) {
	m.doc() = "HNSW ANN bindings";


	m.def("l2_sqr", 
	[](const py::array_t<float, py::array::c_style | py::array::forcecast>& a,
		const py::array_t<float, py::array::c_style | py::array::forcecast>& b) -> float {
		if (a.ndim() != 1 || b.ndim() != 1) {
			throw std::runtime_error("a and b must be 1-D float32 arrays");
		}
		if (a.shape(0) != b.shape(0)) {
			throw std::runtime_error("a and b must have the same length");
		}
		const float* a_ptr = static_cast<const float*>(a.request().ptr);
		const float* b_ptr = static_cast<const float*>(b.request().ptr);
		std::size_t dim = static_cast<std::size_t>(a.shape(0));
		return ops::l2_sqr(a_ptr, b_ptr, dim);
	},
	py::arg("a"), py::arg("b"),
	"Compute squared L2 distance between two vectors"
	);


	m.def("dot_product",
	[](const py::array_t<float, py::array::c_style | py::array::forcecast>& a,
	   const py::array_t<float, py::array::c_style | py::array::forcecast>& b) -> float {
		if (a.ndim() != 1 || b.ndim() != 1) {
			throw std::runtime_error("a and b must be 1-D float32 arrays");
		}
		if (a.shape(0) != b.shape(0)) {
			throw std::runtime_error("a and b must have the same length");
		}

		const float* a_ptr = static_cast<const float*>(a.request().ptr);
		const float* b_ptr = static_cast<const float*>(b.request().ptr);
		std::size_t dim = static_cast<std::size_t>(a.shape(0));
		return ops::dot_product(a_ptr, b_ptr, dim);
	},
	py::arg("a"), py::arg("b"),
	"Compute dot product between two vectors"
	);


	m.def("brute_knn_batch",
	[](const py::array_t<float, py::array::c_style | py::array::forcecast>& X,
	   const py::array_t<float, py::array::c_style | py::array::forcecast>& Q,
	   std::size_t k,
	   int n_jobs)
	{
		if (X.ndim() != 2 || Q.ndim() != 2) throw std::runtime_error("X and Q must be 2-D float32");
		if (X.shape(1) != Q.shape(1)) throw std::runtime_error("Dim mismatch between X and Q");
		if (k == 0) throw std::runtime_error("k must be ≥ 1");

		const std::size_t N   = X.shape(0);
		const std::size_t dim = X.shape(1);
		const std::size_t Qn  = Q.shape(0);

		k = std::min<std::size_t>(k, N);

		auto out_idx  = py::array_t<int32_t>  ({Qn, k});
		auto out_dist = py::array_t<float>    ({Qn, k});

		const float* Xptr = static_cast<const float*>(X.request().ptr);
		const float* Qptr = static_cast<const float*>(Q.request().ptr);
		int32_t* idx_ptr  = static_cast<int32_t*>(out_idx.request().ptr);
		float*   dst_ptr  = static_cast<float*>(out_dist.request().ptr);

		{
			py::gil_scoped_release rel;
			ops::brute_knn(Xptr, N, dim, Qptr, Qn, k, idx_ptr, dst_ptr, n_jobs);
		}
	  return py::make_tuple(out_idx, out_dist);
	},
	py::arg("X"), py::arg("Q"), py::arg("k"), py::arg("n_jobs") = -1
	);

	py::class_<ghnsw::Params>(m, "HNSWParams")
		.def(py::init<>())
		.def_readwrite("M", &ghnsw::Params::M)
		.def_readwrite("ef_construction", &ghnsw::Params::ef_construction)
		.def_readwrite("ef_search", &ghnsw::Params::ef_search)
		.def_readwrite("build_n_threads", &ghnsw::Params::build_n_threads)
		.def_readwrite("rng_seed", &ghnsw::Params::rng_seed)
		.def_readwrite("quantization", &ghnsw::Params::quantization);


	py::class_<ghnsw::LexicalConfig>(m, "LexicalConfig")
		.def(py::init<>())
		.def_readwrite("build_title_weight", &ghnsw::LexicalConfig::build_title_weight)
		.def_readwrite("build_attr_weight", &ghnsw::LexicalConfig::build_attr_weight)
		.def_readwrite("build_category_weight", &ghnsw::LexicalConfig::build_category_weight)
		.def_readwrite("build_subcategory_weight", &ghnsw::LexicalConfig::build_subcategory_weight)
		.def_readwrite("build_vector_weight", &ghnsw::LexicalConfig::build_vector_weight)
		.def_readwrite("build_category_penalty", &ghnsw::LexicalConfig::build_category_penalty)
		.def_readwrite("build_title_alpha", &ghnsw::LexicalConfig::build_title_alpha)
		.def_readwrite("build_title_beta", &ghnsw::LexicalConfig::build_title_beta)

		.def_readwrite("search_title_weight", &ghnsw::LexicalConfig::search_title_weight)
		.def_readwrite("search_attr_weight", &ghnsw::LexicalConfig::search_attr_weight)
		.def_readwrite("search_category_weight", &ghnsw::LexicalConfig::search_category_weight)
		.def_readwrite("search_category_penalty", &ghnsw::LexicalConfig::search_category_penalty)
		.def_readwrite("search_subcategory_weight", &ghnsw::LexicalConfig::search_subcategory_weight)
		.def_readwrite("search_vector_weight", &ghnsw::LexicalConfig::search_vector_weight)
		.def_readwrite("search_title_alpha", &ghnsw::LexicalConfig::search_title_alpha)
		.def_readwrite("search_title_beta", &ghnsw::LexicalConfig::search_title_beta)
		.def_readwrite("vector_normalized", &ghnsw::LexicalConfig::vector_normalized);


	py::class_<ghnsw::AutocompleteConfig>(m, "AutocompleteConfig")
		.def(py::init<>())
		.def_readwrite("build_position_decay", &ghnsw::AutocompleteConfig::build_position_decay)
		.def_readwrite("build_length_penalty", &ghnsw::AutocompleteConfig::build_length_penalty)
		.def_readwrite("search_position_decay", &ghnsw::AutocompleteConfig::search_position_decay)
		.def_readwrite("search_length_penalty", &ghnsw::AutocompleteConfig::search_length_penalty);


	py::class_<ghnsw_mgr::ShardedVectorEngine>(m, "VectorEngine")
		.def(py::init([](const std::string& index_path,
						 std::size_t dim,
						 const float delta_ratio,
						 std::size_t M,
						 std::size_t ef_construction,
						 std::size_t ef_search,
						 std::size_t build_n_threads,
						 std::size_t seed,
						 const std::string& dist_func,
						 const ghnsw::LexicalConfig& lexical_config,
						 const ghnsw::AutocompleteConfig& autocomplete_config,
						 std::size_t n_shards,
						 const std::string& quantization) {
			ghnsw::Params params;
			params.quantization = quantization;
			params.M = M;
			params.ef_construction = ef_construction;
			params.ef_search = ef_search;
			params.build_n_threads = build_n_threads;
			params.rng_seed = seed;
			py::gil_scoped_release rel;
			return std::make_unique<ghnsw_mgr::ShardedVectorEngine>(
				index_path, n_shards, dim, delta_ratio, params, dist_func, lexical_config, autocomplete_config
			);
		}),
		py::arg("index_path"),
		py::arg("dim") = 0,
		py::arg("delta_ratio") = 0.10,
		py::arg("M") = 16,
		py::arg("ef_construction") = 200,
		py::arg("ef_search") = 64,
		py::arg("build_n_threads") = 1,
		py::arg("seed") = 0,
		py::arg("dist_func") = "l2",
		py::arg("lexical_config") = ghnsw::LexicalConfig(),
		py::arg("autocomplete_config") = ghnsw::AutocompleteConfig(),
		py::arg("n_shards") = 0,  // 0: from the manifest of an existing index, else 1
		py::arg("quantization") = ""  // "sq8": store codes for compress_search; fixed at creation
		)


		.def("init", [](ghnsw_mgr::ShardedVectorEngine& self,
						const std::string& mode) {
			py::gil_scoped_release rel;
			self.init(mode);
		},
		py::arg("mode"),
		"Start incremental ingest. mode in ['build', 'insert', 'upsert']")


		.def("ingest", [](ghnsw_mgr::ShardedVectorEngine& self,
						  const std::string& external_id,
						  const py::array& vec) {
			check_f32_1d(vec, "vec");
			auto a = py::array_t<float, py::array::c_style | py::array::forcecast>(vec);
			if ((std::size_t)a.shape(0) != self.dim())
			throw std::runtime_error("ingest: dimension mismatch");
			py::gil_scoped_release rel;
			self.ingest(external_id, a.data());
		},
		py::arg("external_id"),
		py::arg("vec"),
		"Append one vector to the current ingest file")


		.def("finalize", [](ghnsw_mgr::ShardedVectorEngine& self,
						const bool optimize,
						std::size_t M,
						std::size_t ef_construction,
						std::size_t ef_search,
						std::size_t build_n_threads,
						std::size_t seed) {
			ghnsw::Params params;
			params.M = M;
			params.ef_construction = ef_construction;
			params.ef_search = ef_search;
			params.build_n_threads = build_n_threads;
			params.rng_seed = seed;
			py::gil_scoped_release rel;
			self.finalize(params, optimize);
		},
		py::arg("optimize") = false,
		py::arg("M") = 0, // it means use the initialized params as default
		py::arg("ef_construction") = 0,
		py::arg("ef_search") = 0,
		py::arg("build_n_threads") = 0,
		py::arg("seed") = 0,
		"Finalize ingest and build/insert/upsert depending on init(mode).")


		.def("delete_items",
			[](ghnsw_mgr::ShardedVectorEngine& self,
			   const std::vector<std::string>& external_ids,
			   bool return_not_found) -> py::tuple {

				std::vector<std::string> not_found;
				std::size_t n = 0;

				{
					py::gil_scoped_release rel;
					n = self.delete_external_ids(
						external_ids,
						return_not_found ? &not_found : nullptr
					);
				}

				if (return_not_found) {
					return py::make_tuple(n, py::cast(not_found));
				}

				return py::make_tuple(n, py::none());
			},
			py::arg("external_ids"),
			py::arg("return_not_found") = false,
			"Delete items by id."
		)


		.def("rebuild_compact", [](ghnsw_mgr::ShardedVectorEngine& self,
						std::size_t M = 16,
						std::size_t ef_construction = 200,
						std::size_t ef_search = 64,
						std::size_t build_n_threads = 1,
						std::size_t seed = 0) {
			ghnsw::Params params;
			params.M = M;
			params.ef_construction = ef_construction;
			params.ef_search = ef_search;
			params.build_n_threads = build_n_threads;
			params.rng_seed = seed;
			py::gil_scoped_release rel;
			self.rebuild_compact(params);
		},
		py::arg("M") = 16,
		py::arg("ef_construction") = 200,
		py::arg("ef_search") = 64,
		py::arg("build_n_threads") = 1,
		py::arg("seed") = 0,
		"Rebuild the index and clean up segments.")


		.def("search", [](ghnsw_mgr::ShardedVectorEngine& self,
						  const py::array& q,
						  int k,
						  int efs,
						  float threshold,
						  int n_jobs,
						  bool compress_search) {
			check_f32_1d(q, "q");
			auto a = py::array_t<float, py::array::c_style | py::array::forcecast>(q);
			if ((std::size_t)a.shape(0) != self.dim()) {
				throw std::runtime_error("search: dimension mismatch");
			}
			check_query(a.data(), 1, self.dim(), k, "search");
			std::vector<std::string> out;
			{
				py::gil_scoped_release rel;
				out = self.search(a.data(), k, efs, threshold, n_jobs, compress_search);
			}
			return out;
		},
		py::arg("q"),
		py::arg("k") = 10,
		py::arg("efs") = 64,
		py::arg("threshold") = std::numeric_limits<float>::infinity(),
		py::arg("n_jobs") = 1,
		py::arg("compress_search") = false,
		"Search, and return external IDs")

		.def("search_batch", [](ghnsw_mgr::ShardedVectorEngine& self,
								const py::array& Q,
								int k,
								int efs,
								float threshold,
								int n_jobs,
								bool compress_search) {
			check_f32_2d(Q, "Q");
			auto a = py::array_t<float, py::array::c_style | py::array::forcecast>(Q);
			if ((std::size_t)a.shape(1) != self.dim()) {
				throw std::runtime_error("search_batch: dimension mismatch");
			}
			std::size_t nq = static_cast<std::size_t>(a.shape(0));
			check_query(a.data(), nq, self.dim(), k, "search_batch");
			std::vector<std::vector<std::string>> out;
			{
				py::gil_scoped_release rel;
				out = self.search_batch(
					a.data(),
					nq,
					k,
					efs,
					threshold,
					n_jobs,
					compress_search
				);
			}
			return out;
		},
		py::arg("Q"),
		py::arg("k") = 10,
		py::arg("efs") = 64,
		py::arg("threshold") = std::numeric_limits<float>::infinity(),
		py::arg("n_jobs") = 1,
		py::arg("compress_search") = false,
		"Batch search, and return external IDs for each query")

		.def("search_with_distance", [](ghnsw_mgr::ShardedVectorEngine& self,
										const py::array& q,
										int k,
										int efs,
										float threshold,
										int n_jobs,
										bool compress_search) {
			check_f32_1d(q, "q");
			auto a = py::array_t<float, py::array::c_style | py::array::forcecast>(q);
			if ((std::size_t)a.shape(0) != self.dim()) {
				throw std::runtime_error("search_with_distance: dimension mismatch");
			}
			check_query(a.data(), 1, self.dim(), k, "search_with_distance");
			std::vector<std::pair<std::string, float>> out;
			{
				py::gil_scoped_release rel;
				out = self.search_with_distance(a.data(), k, efs, threshold, n_jobs, compress_search);
			}
			return out;
		},
		py::arg("q"),
		py::arg("k") = 10,
		py::arg("efs") = 64,
		py::arg("threshold") = std::numeric_limits<float>::infinity(),
		py::arg("n_jobs") = 1,
		py::arg("compress_search") = false,
		"Search, and return external IDs with distances")

		.def("search_among", [](ghnsw_mgr::ShardedVectorEngine& self,
								const py::array& q,
								const std::vector<std::string>& ids,
								int k,
								float threshold) {
			check_f32_1d(q, "q");
			auto a = py::array_t<float, py::array::c_style | py::array::forcecast>(q);
			if (static_cast<std::size_t>(a.shape(0)) != self.dim()) throw std::runtime_error("search_among: dim mismatch");
			check_query(a.data(), 1, self.dim(), k, "search_among");
			std::vector<std::pair<std::string, float>> out;
			{
				py::gil_scoped_release rel;
				out = self.search_among(a.data(), ids, k, threshold);
			}
			return out;
		},
		py::arg("q"),
		py::arg("ids"),
		py::arg("k") = 10,
		py::arg("threshold") = std::numeric_limits<float>::infinity(),
		"The k nearest of the given external IDs, with distances. Compares q with each of them, so nothing is missed")

		.def("get_vectors", [](ghnsw_mgr::ShardedVectorEngine& self, const std::vector<std::string>& ids) {
			std::vector<float> flat;
			std::vector<std::string> found;
			{
				py::gil_scoped_release rel;
				found = self.get_vectors(ids, flat);
			}
			py::array_t<float> vectors({static_cast<py::ssize_t>(found.size()), static_cast<py::ssize_t>(self.dim())});
			if (!flat.empty()) std::memcpy(vectors.mutable_data(), flat.data(), flat.size() * sizeof(float));
			return py::make_tuple(found, vectors);
		},
		py::arg("ids"),
		"The stored vectors of the given external IDs: (IDs found, array of shape (found, dim)), in the order given. Unknown and deleted IDs are passed over; an ID given twice counts once")

		.def("needs_rebuild", &ghnsw_mgr::ShardedVectorEngine::needs_rebuild)
		.def("optimize_graph", &ghnsw_mgr::ShardedVectorEngine::optimize_graph)
		.def("close", &ghnsw_mgr::ShardedVectorEngine::close)
		.def("destroy", &ghnsw_mgr::ShardedVectorEngine::destroy)
		.def_property_readonly("dim", &ghnsw_mgr::ShardedVectorEngine::dim)
		.def_property_readonly("has_index", &ghnsw_mgr::ShardedVectorEngine::has_index)
		.def_property_readonly("n_shards", &ghnsw_mgr::ShardedVectorEngine::n_shards)
		.def_property_readonly("quantization", &ghnsw_mgr::ShardedVectorEngine::quantization)
		.def_property_readonly("generation", &ghnsw_mgr::ShardedVectorEngine::generation);
}
