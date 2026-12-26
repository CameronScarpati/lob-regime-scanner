// pybind11 bindings for the C++ LOB engine.
// Exposes LOBEngine to Python and a fast batch_reconstruct that returns
// a pandas-ready dict of numpy arrays.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "lob_engine.hpp"

namespace py = pybind11;

// An event column as one contiguous block. A strided input, such as a column of
// a two-dimensional array, is copied.
template <typename T>
using EventArray = py::array_t<T, py::array::c_style | py::array::forcecast>;

// Wrapper that accepts numpy arrays and returns a dict of numpy arrays
// ready for pd.DataFrame construction.
static py::dict py_batch_reconstruct(EventArray<int64_t> timestamps,
                                     EventArray<int32_t> types,
                                     EventArray<int32_t> sides,
                                     EventArray<double> prices,
                                     EventArray<double> qtys,
                                     EventArray<int64_t> update_ids,
                                     int n_levels) {
    int64_t n = timestamps.size();
    if (types.size() != n || sides.size() != n || prices.size() != n ||
        qtys.size() != n || update_ids.size() != n)
        throw py::value_error("The event arrays differ in length.");

    auto [col_names, data] = LOBEngine::batch_reconstruct(
        timestamps.data(), types.data(), sides.data(), prices.data(),
        qtys.data(), update_ids.data(), n, n_levels);

    int n_cols = static_cast<int>(col_names.size());
    int64_t n_rows = (n_cols > 0) ? static_cast<int64_t>(data.size()) / n_cols : 0;

    py::dict result;
    for (int c = 0; c < n_cols; ++c) {
        // Each column is a contiguous slice of the flat data array
        py::array_t<double> arr(n_rows);
        auto arr_buf = arr.mutable_unchecked<1>();
        for (int64_t r = 0; r < n_rows; ++r) {
            arr_buf(r) = data[static_cast<size_t>(r) +
                              static_cast<size_t>(c) * n_rows];
        }

        // timestamp column should be int64
        if (col_names[c] == "timestamp") {
            py::array_t<int64_t> int_arr(n_rows);
            auto int_buf = int_arr.mutable_unchecked<1>();
            for (int64_t r = 0; r < n_rows; ++r) {
                int_buf(r) = static_cast<int64_t>(arr_buf(r));
            }
            result[py::cast(col_names[c])] = int_arr;
        } else {
            result[py::cast(col_names[c])] = arr;
        }
    }

    return result;
}

PYBIND11_MODULE(_lob_cpp, m) {
    m.doc() = "C++ LOB reconstruction engine for high-throughput order book "
              "processing (throughput is a design aim, not a benchmarked figure)";

    py::class_<LOBEngine>(m, "LOBEngine")
        .def(py::init<>())
        .def("update", &LOBEngine::update, py::arg("side"), py::arg("price"),
             py::arg("qty"),
             "Apply a single price-level update. qty <= 0 removes the level.")
        .def("apply_snapshot", &LOBEngine::apply_snapshot, py::arg("side"),
             py::arg("levels"),
             "Replace one side of the book with a full snapshot.")
        .def("best_bid", &LOBEngine::best_bid,
             "Best bid as (price, qty). Returns (NaN, NaN) if empty.")
        .def("best_ask", &LOBEngine::best_ask,
             "Best ask as (price, qty). Returns (NaN, NaN) if empty.")
        .def("mid_price", &LOBEngine::mid_price,
             "Mid-price = (best_bid + best_ask) / 2. NaN if empty.")
        .def("spread", &LOBEngine::spread,
             "Spread = best_ask - best_bid. NaN if empty.")
        .def("top_n", &LOBEngine::top_n, py::arg("side"), py::arg("n") = 10,
             "Top N levels for a side, padded with (NaN, NaN).")
        .def_property("last_update_ts", &LOBEngine::last_update_ts,
                       &LOBEngine::set_last_update_ts);

    m.def("batch_reconstruct", &py_batch_reconstruct, py::arg("timestamps"),
          py::arg("types"), py::arg("sides"), py::arg("prices"),
          py::arg("qtys"), py::arg("update_ids"), py::arg("n_levels") = 10,
          "Process event arrays in C++ and return a dict of numpy arrays "
          "ready for pd.DataFrame().");
}
