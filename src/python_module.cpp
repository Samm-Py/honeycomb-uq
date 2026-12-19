#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include "honeycomb_uq/sparrow_adapter.hpp"
#include "honeycomb_uq/prepared.hpp"

using honeycomb::uq::FullAtlas;
using honeycomb::uq::Atlas;
namespace {
constexpr const char* capsule_name = "honeycomb_uq.Atlas.v2";

class Buffer {
public:
    Py_buffer view{};
    bool acquired = false;
    explicit Buffer(PyObject* obj, bool writable = false, bool indices = false) {
        int flags = PyBUF_FORMAT | PyBUF_C_CONTIGUOUS;
        if (writable) flags |= PyBUF_WRITABLE;
        if (PyObject_GetBuffer(obj, &view, flags) != 0)
            throw std::invalid_argument("expected a contiguous native array buffer");
        acquired = true;
        const std::string format = view.format ? view.format : "";
        bool valid = indices ? ((format == "L" || format == "Q") && view.itemsize == sizeof(std::size_t))
                             : (format == "d" && view.itemsize == sizeof(double));
        if (!valid || reinterpret_cast<std::uintptr_t>(view.buf) % view.itemsize != 0) {
            PyBuffer_Release(&view); acquired = false;
            throw std::invalid_argument(indices ? "expected aligned native uintp array" : "expected aligned native float64 array");
        }
    }
    ~Buffer() { if (acquired) PyBuffer_Release(&view); }
    Buffer(const Buffer&) = delete;
    double* data() { return static_cast<double*>(view.buf); }
    void shape1(Py_ssize_t n) const {
        if (view.ndim != 1 || view.shape[0] != n) throw std::invalid_argument("vector shape mismatch");
    }
    void shape2() const {
        if (view.ndim != 2) throw std::invalid_argument("expected a two-dimensional array");
    }
};

class ReleaseGIL {
    PyThreadState* state_;
public:
    ReleaseGIL() : state_(PyEval_SaveThread()) {}
    ~ReleaseGIL() { PyEval_RestoreThread(state_); }
};

// Each worker owns scratch and a disjoint output range. Exceptions are rethrown
// on the calling thread after every worker has joined, with the GIL restored by
// the enclosing RAII guard. Small batches avoid thread-launch overhead.
template<class Function>
void batches(std::size_t n, int threads, std::size_t scratch_size, double* scratch, Function fn) {
    if (threads < 0 || threads > 1024) throw std::invalid_argument("threads must be in [0, 1024]");
    auto workers = threads ? static_cast<unsigned>(threads) :
        std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
    workers = static_cast<unsigned>(std::min<std::size_t>(workers, std::max<std::size_t>(1, n/256)));
    if (workers == 1) { fn(0,n,scratch); return; }
    std::vector<std::vector<double>> work(workers-1, std::vector<double>(scratch_size));
    std::vector<std::exception_ptr> errors(workers);
    std::vector<std::thread> pool;
    pool.reserve(workers-1);
    auto run = [&](unsigned k) {
        try { fn(n*k/workers,n*(k+1)/workers,k ? work[k-1].data() : scratch); }
        catch (...) { errors[k] = std::current_exception(); }
    };
    try {
        for (unsigned k = 1; k < workers; ++k) pool.emplace_back(run,k);
    } catch (...) { for (auto& t : pool) t.join(); throw; }
    run(0);
    for (auto& t : pool) t.join();
    for (auto& e : errors) if (e) std::rethrow_exception(e);
}

void disjoint(const Buffer& a, const Buffer& b) {
    const auto begin_a = reinterpret_cast<std::uintptr_t>(a.view.buf);
    const auto begin_b = reinterpret_cast<std::uintptr_t>(b.view.buf);
    if (begin_a < begin_b + b.view.len && begin_b < begin_a + a.view.len)
        throw std::invalid_argument("prediction buffers must not overlap");
}

PyObject* translate_exception() {
    if (PyErr_Occurred()) return nullptr;
    try { throw; }
    catch (const std::bad_alloc& e) { PyErr_SetString(PyExc_MemoryError, e.what()); }
    catch (const std::invalid_argument& e) { PyErr_SetString(PyExc_ValueError, e.what()); }
    catch (const std::length_error& e) { PyErr_SetString(PyExc_ValueError, e.what()); }
    catch (const std::overflow_error& e) { PyErr_SetString(PyExc_FloatingPointError, e.what()); }
    catch (const std::exception& e) { PyErr_SetString(PyExc_RuntimeError, e.what()); }
    return nullptr;
}

void destroy_atlas(PyObject* obj) {
    auto* atlas = static_cast<Atlas*>(PyCapsule_GetPointer(obj, capsule_name));
    if (atlas) delete atlas;
    else PyErr_Clear();
}

PyObject* make_atlas(PyObject*, PyObject* args) {
    PyObject *anchors, *coefficients;
    int order;
    Py_ssize_t limit;
    if (!PyArg_ParseTuple(args, "OOin", &anchors, &coefficients, &order, &limit)) return nullptr;
    try {
        if (limit < 1) throw std::invalid_argument("coefficient limit must be positive");
        Buffer a(anchors), c(coefficients);
        a.shape2(); c.shape2();
        if (a.view.shape[1] < 1 || a.view.shape[1] > std::numeric_limits<int>::max())
            throw std::invalid_argument("invalid dimension");
        const auto d = static_cast<int>(a.view.shape[1]);
        const auto m = honeycomb::uq::coefficient_count(d, order, limit);
        if (c.view.shape[0] != a.view.shape[0] || static_cast<std::size_t>(c.view.shape[1]) != m)
            throw std::invalid_argument("coefficient shape mismatch");
        std::unique_ptr<FullAtlas> ptr;
        {
            ReleaseGIL unlocked;
            ptr = std::make_unique<FullAtlas>(a.view.shape[0], d, order,
                std::vector<double>(a.data(), a.data() + a.view.len / sizeof(double)),
                std::vector<double>(c.data(), c.data() + c.view.len / sizeof(double)), limit);
        }
        auto* result = PyCapsule_New(ptr.get(), capsule_name, destroy_atlas);
        if (result) ptr.release();
        return result;
    } catch (...) { return translate_exception(); }
}

PyObject* make_cell_atlas(PyObject*, PyObject* args) {
    PyObject *anchors, *ranks, *orders, *coefficients, *maps;
    Py_ssize_t limit;
    if (!PyArg_ParseTuple(args, "OOOOOn", &anchors, &ranks, &orders, &coefficients, &maps, &limit)) return nullptr;
    try {
        if (limit < 1) throw std::invalid_argument("coefficient limit must be positive");
        Buffer a(anchors), r(ranks,false,true), p(orders,false,true), c(coefficients), b(maps);
        a.shape2(); r.shape1(a.view.shape[0]); p.shape1(a.view.shape[0]);
        if (c.view.ndim != 1 || b.view.ndim != 1 || a.view.shape[1] < 1 ||
            a.view.shape[1] > std::numeric_limits<int>::max())
            throw std::invalid_argument("invalid packed atlas shapes");
        std::vector<int> rv, pv;
        for (Py_ssize_t k = 0; k < a.view.shape[0]; ++k) {
            const auto rank = static_cast<std::size_t*>(r.view.buf)[k];
            const auto order = static_cast<std::size_t*>(p.view.buf)[k];
            if (rank > static_cast<std::size_t>(a.view.shape[1]) || order > std::numeric_limits<int>::max())
                throw std::invalid_argument("rank/order outside core range");
            rv.push_back(static_cast<int>(rank)); pv.push_back(static_cast<int>(order));
        }
        std::unique_ptr<Atlas> ptr;
        {
            ReleaseGIL unlocked;
            ptr = std::make_unique<honeycomb::uq::CellAtlas>(static_cast<int>(a.view.shape[1]),
                std::vector<double>(a.data(),a.data()+a.view.len/sizeof(double)), std::move(rv), std::move(pv),
                std::vector<double>(c.data(),c.data()+c.view.len/sizeof(double)),
                std::vector<double>(b.data(),b.data()+b.view.len/sizeof(double)),limit);
        }
        auto* result = PyCapsule_New(ptr.get(),capsule_name,destroy_atlas);
        if (result) ptr.release();
        return result;
    } catch (...) { return translate_exception(); }
}


struct Decref { void operator()(PyObject* p) const { Py_XDECREF(p); } };
using OwnedObject = std::unique_ptr<PyObject,Decref>;

honeycomb::uq::CellAtlas* cell_atlas(PyObject* capsule) {
    auto* base = static_cast<Atlas*>(PyCapsule_GetPointer(capsule,capsule_name));
    if (!base) throw std::invalid_argument("invalid atlas capsule");
    auto* atlas = dynamic_cast<honeycomb::uq::CellAtlas*>(base);
    if (!atlas) throw std::invalid_argument("atlas does not support shared cell storage");
    return atlas;
}

PyObject* make_cell_atlas_rows(PyObject*, PyObject* args) {
    PyObject *anchors, *ranks, *orders, *coefficients, *maps, *weights = Py_None;
    Py_ssize_t limit;
    if (!PyArg_ParseTuple(args,"OOOOOn|O",&anchors,&ranks,&orders,&coefficients,&maps,&limit,&weights)) return nullptr;
    try {
        if (limit < 1) throw std::invalid_argument("coefficient limit must be positive");
        Buffer a(anchors), r(ranks,false,true), p(orders,false,true), b(maps);
        a.shape2(); r.shape1(a.view.shape[0]); p.shape1(a.view.shape[0]);
        if (b.view.ndim != 1 || a.view.shape[1] < 1 || a.view.shape[1] > std::numeric_limits<int>::max())
            throw std::invalid_argument("invalid cell atlas shapes");
        OwnedObject sequence(PySequence_Fast(coefficients,"coefficient rows must be a sequence"));
        if (!sequence || PySequence_Fast_GET_SIZE(sequence.get()) != a.view.shape[0])
            throw std::invalid_argument("supply one coefficient row per anchor");
        std::vector<std::unique_ptr<Buffer>> buffers;
        std::vector<honeycomb::uq::CoefficientView> rows;
        std::vector<int> rv, pv;
        for (Py_ssize_t k = 0; k < a.view.shape[0]; ++k) {
            const auto rank = static_cast<std::size_t*>(r.view.buf)[k];
            const auto order = static_cast<std::size_t*>(p.view.buf)[k];
            if (rank > static_cast<std::size_t>(a.view.shape[1]) || order > std::numeric_limits<int>::max())
                throw std::invalid_argument("rank/order outside core range");
            rv.push_back(static_cast<int>(rank)); pv.push_back(static_cast<int>(order));
            auto row = std::make_unique<Buffer>(PySequence_Fast_GET_ITEM(sequence.get(),k));
            const auto m = honeycomb::uq::coefficient_count(rv.back(),pv.back(),limit);
            row->shape1(m); rows.push_back({row->data(),m}); buffers.push_back(std::move(row));
        }
        std::vector<double> metric;   // optional per-input lookup weights; None means unit weights
        if (weights != Py_None) {
            Buffer w(weights);
            w.shape1(a.view.shape[1]);
            metric.assign(w.data(), w.data()+a.view.shape[1]);
        }
        std::unique_ptr<Atlas> ptr;
        {
            ReleaseGIL unlocked;
            ptr = std::make_unique<honeycomb::uq::CellAtlas>(static_cast<int>(a.view.shape[1]),
                std::vector<double>(a.data(),a.data()+a.view.len/sizeof(double)), std::move(rv), pv, rows,
                std::vector<double>(b.data(),b.data()+b.view.len/sizeof(double)),limit,std::move(metric));
        }
        auto* result = PyCapsule_New(ptr.get(),capsule_name,destroy_atlas);
        if (result) ptr.release();
        return result;
    } catch (...) { return translate_exception(); }
}

PyObject* refine_atlas(PyObject*, PyObject* args) {
    PyObject *capsule, *ids, *orders, *coefficients;
    Py_ssize_t limit;
    if (!PyArg_ParseTuple(args,"OOOOn",&capsule,&ids,&orders,&coefficients,&limit)) return nullptr;
    try {
        auto* atlas = cell_atlas(capsule);
        if (limit < 1) throw std::invalid_argument("coefficient limit must be positive");
        Buffer ids_buf(ids,false,true), order_buf(orders,false,true);
        if (ids_buf.view.ndim != 1) throw std::invalid_argument("expected cell ID vector");
        const auto n = ids_buf.view.shape[0]; order_buf.shape1(n);
        OwnedObject sequence(PySequence_Fast(coefficients,"coefficient updates must be a sequence"));
        if (!sequence || PySequence_Fast_GET_SIZE(sequence.get()) != n)
            throw std::invalid_argument("supply one row or None per updated cell");
        std::vector<std::unique_ptr<Buffer>> buffers;
        std::vector<honeycomb::uq::CellUpdate> updates;
        for (Py_ssize_t j = 0; j < n; ++j) {
            const auto k = static_cast<std::size_t*>(ids_buf.view.buf)[j];
            const auto p = static_cast<std::size_t*>(order_buf.view.buf)[j];
            if (k >= atlas->nanchors() || p > std::numeric_limits<int>::max())
                throw std::invalid_argument("invalid refined cell or order");
            honeycomb::uq::CellUpdate update{k,static_cast<int>(p),{}};
            auto* item = PySequence_Fast_GET_ITEM(sequence.get(),j);
            if (item != Py_None) {
                auto row = std::make_unique<Buffer>(item);
                if (row->view.ndim != 1) throw std::invalid_argument("expected coefficient vector");
                update.coefficients = {row->data(),static_cast<std::size_t>(row->view.shape[0])};
                buffers.push_back(std::move(row));
            }
            updates.push_back(update);
        }
        std::unique_ptr<Atlas> ptr;
        {
            ReleaseGIL unlocked;
            ptr = std::make_unique<honeycomb::uq::CellAtlas>(atlas->refine(updates,limit));
        }
        auto* result = PyCapsule_New(ptr.get(),capsule_name,destroy_atlas);
        if (result) ptr.release();
        return result;
    } catch (...) { return translate_exception(); }
}

PyObject* atlas_storage(PyObject*, PyObject* capsule) {
    try {
        const auto& s = cell_atlas(capsule)->storage();
        return Py_BuildValue("{s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:O}",
            "coefficient_bytes",static_cast<unsigned long long>(s.coefficient_bytes),
            "retained_coefficient_bytes",static_cast<unsigned long long>(s.retained_coefficient_bytes),
            "geometry_bytes",static_cast<unsigned long long>(s.geometry_bytes),
            "schedule_bytes",static_cast<unsigned long long>(s.schedule_bytes),
            "cell_table_bytes",static_cast<unsigned long long>(s.cell_table_bytes),
            "new_coefficient_bytes",static_cast<unsigned long long>(s.new_coefficient_bytes),
            "new_schedule_bytes",static_cast<unsigned long long>(s.new_schedule_bytes),
            "reused_cells",static_cast<unsigned long long>(s.reused_cells),
            "shared_geometry",s.shared_geometry ? Py_True : Py_False);
    } catch (...) { return translate_exception(); }
}

PyObject* copy_schedule_into(PyObject*, PyObject* args) {
    PyObject *capsule, *parents, *variables, *degrees;
    Py_ssize_t k;
    if (!PyArg_ParseTuple(args,"OnOOO",&capsule,&k,&parents,&variables,&degrees)) return nullptr;
    try {
        auto* atlas = cell_atlas(capsule);
        if (k < 0 || static_cast<std::size_t>(k) >= atlas->nanchors()) throw std::invalid_argument("invalid cell ID");
        const auto& s = atlas->cell_schedule(k);
        Buffer p(parents,true,true), v(variables,true,true), d(degrees,true,true);
        const auto m = s.parent.size();
        p.shape1(m); v.shape1(m); d.shape1(m);
        disjoint(p,v); disjoint(p,d); disjoint(v,d);
        {
            ReleaseGIL unlocked;
            std::copy(s.parent.begin(),s.parent.end(),static_cast<std::size_t*>(p.view.buf));
            std::copy(s.variable.begin(),s.variable.end(),static_cast<std::size_t*>(v.view.buf));
            std::copy(s.degrees.begin(),s.degrees.end(),static_cast<std::size_t*>(d.view.buf));
        }
        Py_RETURN_NONE;
    } catch (...) { return translate_exception(); }
}

PyObject* scratch_size(PyObject*, PyObject* capsule) {
    auto* atlas = static_cast<Atlas*>(PyCapsule_GetPointer(capsule,capsule_name));
    return atlas ? PyLong_FromSize_t(atlas->scratch_size()) : nullptr;
}

constexpr const char* prepared_name = "honeycomb_uq.PreparedEvaluation.v1";
using honeycomb::uq::PreparedEvaluation;
void destroy_prepared(PyObject* obj) {
    auto* plan = static_cast<PreparedEvaluation*>(PyCapsule_GetPointer(obj,prepared_name));
    if (plan) delete plan; else PyErr_Clear();
}

PyObject* prepare_evaluation(PyObject*, PyObject* args) {
    PyObject *capsule, *queries, *ids;
    int cache, group;
    Py_ssize_t budget;
    if (!PyArg_ParseTuple(args,"OOOppn",&capsule,&queries,&ids,&cache,&group,&budget)) return nullptr;
    try {
        auto* atlas = cell_atlas(capsule);
        Buffer x(queries), cells(ids,false,true);
        x.shape2(); cells.shape1(x.view.shape[0]);
        if (x.view.shape[1] != atlas->dimension() || budget < 0)
            throw std::invalid_argument("invalid prepared shape or cache budget");
        std::unique_ptr<PreparedEvaluation> plan;
        {
            ReleaseGIL unlocked;
            plan = std::make_unique<PreparedEvaluation>(*atlas,x.data(),x.view.shape[0],
                static_cast<std::size_t*>(cells.view.buf),cache,group,budget);
        }
        auto* result = PyCapsule_New(plan.get(),prepared_name,destroy_prepared);
        if (result) plan.release();
        return result;
    } catch (...) { return translate_exception(); }
}

PyObject* prepared_storage(PyObject*, PyObject* obj) {
    auto* plan = static_cast<PreparedEvaluation*>(PyCapsule_GetPointer(obj,prepared_name));
    if (!plan) return nullptr;
    return Py_BuildValue("{s:O,s:O,s:K,s:K}",
        "coordinates_cached",plan->cached() ? Py_True : Py_False,
        "grouped",plan->grouped() ? Py_True : Py_False,
        "coordinate_bytes",static_cast<unsigned long long>(plan->coordinate_bytes()),
        "grouping_bytes",static_cast<unsigned long long>(plan->grouping_bytes()));
}

template<bool Prefixes>
PyObject* predict_prepared_into(PyObject*, PyObject* args) {
    PyObject *capsule, *prepared, *queries, *ids, *output, *scratch;
    int threads = 1;
    if (!PyArg_ParseTuple(args,"OOOOOO|i",&capsule,&prepared,&queries,&ids,&output,&scratch,&threads)) return nullptr;
    auto* plan = static_cast<PreparedEvaluation*>(PyCapsule_GetPointer(prepared,prepared_name));
    if (!plan) return nullptr;
    try {
        auto* atlas = cell_atlas(capsule);
        Buffer x(queries), cells(ids,false,true), y(output,true), work(scratch,true);
        x.shape2(); cells.shape1(plan->size()); work.shape1(atlas->scratch_size());
        if (x.view.shape[0] != static_cast<Py_ssize_t>(plan->size()) || x.view.shape[1] != atlas->dimension())
            throw std::invalid_argument("prepared query shape mismatch");
        if constexpr (Prefixes) {
            y.shape2();
            if (y.view.shape[0] != static_cast<Py_ssize_t>(plan->size()) || y.view.shape[1] != static_cast<Py_ssize_t>(atlas->max_order())+1)
                throw std::invalid_argument("Taylor prefix output shape mismatch");
        } else y.shape1(plan->size());
        std::vector<Buffer*> buffers{&x,&cells,&y,&work};
        for (std::size_t i = 0; i < buffers.size(); ++i)
            for (std::size_t j = i+1; j < buffers.size(); ++j) disjoint(*buffers[i],*buffers[j]);
        {
            ReleaseGIL unlocked;
            if (!plan->same_anchors(*atlas)) throw std::invalid_argument("prepared points require identical ordered anchors");
            const bool use_coordinates = plan->cached() && plan->same_coordinates(*atlas);
            batches(plan->size(),threads,atlas->scratch_size(),work.data(),
                [&](std::size_t begin, std::size_t end, double* local) {
                    plan->predict_range<Prefixes>(*atlas,x.data(),static_cast<std::size_t*>(cells.view.buf),
                                                  y.data(),local,begin,end,use_coordinates);
                });
        }
        Py_RETURN_NONE;
    } catch (...) { return translate_exception(); }
}

template<bool Prefixes, bool Assigned = false>
PyObject* predict_into(PyObject*, PyObject* args) {
    PyObject *capsule, *queries, *output, *scratch, *ids = Py_None, *distances = Py_None;
    int threads = 1;
    if (!PyArg_ParseTuple(args, "OOOO|OOi", &capsule, &queries, &output, &scratch, &ids, &distances, &threads))
        return nullptr;
    auto* atlas = static_cast<Atlas*>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!atlas) return nullptr;
    try {
        Buffer x(queries), y(output, true), work(scratch, true);
        x.shape2();
        if (x.view.shape[1] != atlas->dimension()) throw std::invalid_argument("query dimension mismatch");
        const auto n = x.view.shape[0];
        if constexpr (Prefixes) {
            y.shape2();
            if (y.view.shape[0] != n || y.view.shape[1] != static_cast<Py_ssize_t>(atlas->max_order())+1)
                throw std::invalid_argument("Taylor prefix output shape mismatch");
        } else y.shape1(n);
        work.shape1(atlas->scratch_size());
        std::unique_ptr<Buffer> id_buf, dist_buf;
        if (ids != Py_None) { id_buf = std::make_unique<Buffer>(ids, !Assigned, true); id_buf->shape1(n); }
        if constexpr (Assigned) {
            if (!id_buf || distances != Py_None) throw std::invalid_argument("assigned evaluation requires IDs and no distance output");
        }
        if (distances != Py_None) { dist_buf = std::make_unique<Buffer>(distances, true); dist_buf->shape1(n); }
        std::vector<Buffer*> buffers{&x, &y, &work};
        if (id_buf) buffers.push_back(id_buf.get());
        if (dist_buf) buffers.push_back(dist_buf.get());
        for (std::size_t i = 0; i < buffers.size(); ++i)
            for (std::size_t j = i+1; j < buffers.size(); ++j) disjoint(*buffers[i], *buffers[j]);
        {
            ReleaseGIL unlocked;
            batches(n, threads, atlas->scratch_size(), work.data(), [&](std::size_t begin, std::size_t end, double* local) {
                auto* cells = id_buf ? static_cast<std::size_t*>(id_buf->view.buf)+begin : nullptr;
                auto* dist = dist_buf ? dist_buf->data()+begin : nullptr;
                auto* out = y.data()+begin*(Prefixes ? static_cast<std::size_t>(atlas->max_order())+1 : 1);
                if constexpr (Assigned) atlas->predict_assigned_into(x.data()+begin*atlas->dimension(), end-begin, cells, out, local, Prefixes);
                else if constexpr (Prefixes) atlas->predict_orders_into(x.data()+begin*atlas->dimension(), end-begin, out, local, cells, dist);
                else atlas->predict_into(x.data()+begin*atlas->dimension(), end-begin, out, local, cells, dist);
            });
        }
        Py_RETURN_NONE;
    } catch (...) { return translate_exception(); }
}

PyObject* assign_into(PyObject*, PyObject* args) {
    PyObject *capsule, *queries, *ids, *distances = Py_None;
    int threads = 1;
    if (!PyArg_ParseTuple(args, "OOO|Oi", &capsule, &queries, &ids, &distances, &threads)) return nullptr;
    auto* atlas = static_cast<Atlas*>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!atlas) return nullptr;
    try {
        Buffer x(queries), cells(ids,true,true);
        x.shape2(); cells.shape1(x.view.shape[0]); disjoint(x,cells);
        if (x.view.shape[1] != atlas->dimension()) throw std::invalid_argument("query dimension mismatch");
        std::unique_ptr<Buffer> dist;
        if (distances != Py_None) {
            dist = std::make_unique<Buffer>(distances,true); dist->shape1(x.view.shape[0]);
            disjoint(x,*dist); disjoint(cells,*dist);
        }
        {
            ReleaseGIL unlocked;
            batches(x.view.shape[0], threads, 0, nullptr, [&](std::size_t begin, std::size_t end, double*) {
                atlas->assign_into(x.data()+begin*atlas->dimension(), end-begin,
                    static_cast<std::size_t*>(cells.view.buf)+begin, dist ? dist->data()+begin : nullptr);
            });
        }
        Py_RETURN_NONE;
    } catch (...) { return translate_exception(); }
}

PyObject* squared_distances_into(PyObject*, PyObject* args) {
    PyObject *capsule, *queries, *output;
    int threads = 1;
    if (!PyArg_ParseTuple(args, "OOO|i", &capsule, &queries, &output, &threads)) return nullptr;
    auto* atlas = static_cast<Atlas*>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!atlas) return nullptr;
    try {
        Buffer x(queries), out(output, true);
        x.shape2(); out.shape2(); disjoint(x, out);
        const auto n = static_cast<Py_ssize_t>(atlas->nanchors());
        const int d = atlas->dimension();
        if (x.view.shape[1] != d || out.view.shape[0] != x.view.shape[0] || out.view.shape[1] != n)
            throw std::invalid_argument("expected queries (rows, dimension) and output (rows, anchors)");
        for (Py_ssize_t i = 0; i < x.view.shape[0]*d; ++i)
            if (!std::isfinite(x.data()[i])) throw std::invalid_argument("nonfinite query");
        {
            ReleaseGIL unlocked;
            const double* w = atlas->metric_data();
            batches(x.view.shape[0], threads, 0, nullptr, [&](std::size_t begin, std::size_t end, double*) {
                std::vector<double> scaled(w ? static_cast<std::size_t>(d) : 0);
                for (std::size_t i = begin; i < end; ++i) {
                    const double* row = x.data()+i*d;
                    if (w) { for (int a = 0; a < d; ++a) scaled[a] = row[a]*w[a]; row = scaled.data(); }
                    honeycomb::uq::squared_distances(row, atlas->lookup_anchor_data(), n, d, out.data()+i*n);
                }
            });
        }
        Py_RETURN_NONE;
    } catch (...) { return translate_exception(); }
}

PyObject* assign_column_into(PyObject*, PyObject* args) {
    PyObject *capsule, *queries, *base, *values, *ids;
    int column, threads = 1;
    if (!PyArg_ParseTuple(args, "OOOiOO|i", &capsule, &queries, &base, &column, &values, &ids, &threads))
        return nullptr;
    auto* atlas = static_cast<Atlas*>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!atlas) return nullptr;
    try {
        Buffer x(queries), dist(base), v(values), cells(ids, true, true);
        x.shape2(); dist.shape2();
        const auto rows = x.view.shape[0];
        const auto n = static_cast<Py_ssize_t>(atlas->nanchors());
        const int d = atlas->dimension();
        v.shape1(rows); cells.shape1(rows); disjoint(x, cells); disjoint(dist, cells); disjoint(v, cells);
        if (x.view.shape[1] != d || dist.view.shape[0] != rows || dist.view.shape[1] != n)
            throw std::invalid_argument("expected queries (rows, dimension) and base distances (rows, anchors)");
        if (column < 0 || column >= d) throw std::invalid_argument("column outside the input dimension");
        for (Py_ssize_t i = 0; i < rows; ++i)
            if (!std::isfinite(v.data()[i])) throw std::invalid_argument("nonfinite query");
        {
            ReleaseGIL unlocked;
            const double* w = atlas->metric_data();
            batches(rows, threads, 0, nullptr, [&](std::size_t begin, std::size_t end, double*) {
                std::vector<double> scratch(static_cast<std::size_t>(d)), scaled(w ? static_cast<std::size_t>(d) : 0);
                auto* out = static_cast<std::size_t*>(cells.view.buf);
                for (std::size_t i = begin; i < end; ++i) {
                    // Weighted lookups run the same kernel on scaled copies, as predict does.
                    const double* row = x.data()+i*d;
                    double value = v.data()[i];
                    if (w) {
                        for (int a = 0; a < d; ++a) scaled[a] = row[a]*w[a];
                        row = scaled.data();
                        value *= w[column];
                    }
                    out[i] = honeycomb::uq::nearest_after_column_update(row, dist.data()+i*n, column,
                        value, atlas->lookup_anchor_data(), n, d, scratch.data());
                }
            });
        }
        Py_RETURN_NONE;
    } catch (...) { return translate_exception(); }
}

PyObject* assign_direction_into(PyObject*, PyObject* args) {
    PyObject *capsule, *queries, *base, *direction, *steps, *partners, *ids;
    int threads = 1;
    if (!PyArg_ParseTuple(args, "OOOOOOO|i", &capsule, &queries, &base, &direction, &steps, &partners, &ids,
                          &threads))
        return nullptr;
    auto* atlas = static_cast<Atlas*>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!atlas) return nullptr;
    try {
        Buffer x(queries), dist(base), r(direction), delta(steps), f(partners), cells(ids, true, true);
        x.shape2(); dist.shape2(); f.shape2();
        const auto rows = x.view.shape[0];
        const auto n = static_cast<Py_ssize_t>(atlas->nanchors());
        const int d = atlas->dimension();
        r.shape1(d); delta.shape1(rows); cells.shape1(rows);
        if (x.view.shape[1] != d || dist.view.shape[0] != rows || dist.view.shape[1] != n ||
            f.view.shape[0] != rows || f.view.shape[1] != d)
            throw std::invalid_argument("expected queries and partners (rows, dimension), base distances (rows, anchors)");
        for (const Buffer* input : {&x, &dist, &r, &delta, &f}) disjoint(*input, cells);
        for (Py_ssize_t a = 0; a < d; ++a)
            if (!std::isfinite(r.data()[a])) throw std::invalid_argument("nonfinite direction");
        for (Py_ssize_t i = 0; i < rows; ++i)
            if (!std::isfinite(delta.data()[i])) throw std::invalid_argument("nonfinite step");
        for (Py_ssize_t i = 0; i < rows*d; ++i)
            if (!std::isfinite(f.data()[i])) throw std::invalid_argument("nonfinite query");
        {
            ReleaseGIL unlocked;
            const double* w = atlas->metric_data();
            std::vector<double> direction(r.data(), r.data()+d);
            if (w) for (int a = 0; a < d; ++a) direction[a] *= w[a];
            std::vector<double> projections(static_cast<std::size_t>(n)), norms(static_cast<std::size_t>(n));
            honeycomb::uq::anchor_projections(direction.data(), atlas->lookup_anchor_data(), n, d, projections.data(),
                                              norms.data());
            double r2 = 0;
            for (int a = 0; a < d; ++a) r2 += direction[a]*direction[a];
            batches(rows, threads, 0, nullptr, [&](std::size_t begin, std::size_t end, double*) {
                std::vector<double> xs(w ? static_cast<std::size_t>(d) : 0), fs(xs.size());
                auto* out = static_cast<std::size_t*>(cells.view.buf);
                for (std::size_t i = begin; i < end; ++i) {
                    const double *row = x.data()+i*d, *partner = f.data()+i*d;
                    if (w) {   // scaled copies, rounded exactly as predict's lookup rounds the partner
                        for (int a = 0; a < d; ++a) { xs[a] = row[a]*w[a]; fs[a] = partner[a]*w[a]; }
                        row = xs.data(); partner = fs.data();
                    }
                    out[i] = honeycomb::uq::nearest_after_direction_update(row, dist.data()+i*n, partner,
                        delta.data()[i], direction.data(), r2, projections.data(), norms.data(),
                        atlas->lookup_anchor_data(), n, d);
                }
            });
        }
        Py_RETURN_NONE;
    } catch (...) { return translate_exception(); }
}

PyObject* indices(PyObject*, PyObject* args) {
    int d, order;
    if (!PyArg_ParseTuple(args, "ii", &d, &order)) return nullptr;
    try {
        const auto items = honeycomb::uq::multi_indices(d, order);
        PyObject* result = PyTuple_New(items.size());
        if (!result) return nullptr;
        for (std::size_t j = 0; j < items.size(); ++j) {
            auto* row = PyTuple_New(d);
            if (!row) { Py_DECREF(result); return nullptr; }
            PyTuple_SET_ITEM(result, j, row);
            for (int a = 0; a < d; ++a) {
                auto* item = PyLong_FromLong(items[j][a]);
                if (!item) { Py_DECREF(result); return nullptr; }
                PyTuple_SET_ITEM(row, a, item);
            }
        }
        return result;
    } catch (...) { return translate_exception(); }
}

template<int D, class Model>
std::vector<double> dispatch_order(int order, const double* a, std::size_t n, Model model) {
    using honeycomb::uq::full_jets;
    switch (order) {
        case 0: return full_jets<D,0>(a,n,model);
        case 1: return full_jets<D,1>(a,n,model);
        case 2: return full_jets<D,2>(a,n,model);
        case 3: return full_jets<D,3>(a,n,model);
        case 4: return full_jets<D,4>(a,n,model);
        case 5: return full_jets<D,5>(a,n,model);
        case 6: return full_jets<D,6>(a,n,model);
        default: throw std::invalid_argument("compiled SPARROW provider supports orders 0 through 6");
    }
}

PyObject* generate_jets(PyObject*, PyObject* args) {
    const char* name;
    PyObject *anchors, *output;
    int order;
    if (!PyArg_ParseTuple(args, "sOiO", &name, &anchors, &order, &output)) return nullptr;
    try {
        Buffer a(anchors), out(output, true);
        a.shape2(); out.shape2(); disjoint(a,out);
        if (a.view.shape[1] < 1 || (a.view.shape[1] > 3 && !(a.view.shape[1] == 20 && (std::strcmp(name,"ridge_polynomial") == 0 || std::strcmp(name,"honeycomb_ridge") == 0))))
            throw std::invalid_argument("compiled SPARROW model dimension unsupported");
        const int d = static_cast<int>(a.view.shape[1]);
        const auto n = static_cast<std::size_t>(a.view.shape[0]);
        const auto m = honeycomb::uq::coefficient_count(d,order);
        if (out.view.shape[0] != a.view.shape[0] || static_cast<std::size_t>(out.view.shape[1]) != m)
            throw std::invalid_argument("jet output shape mismatch");
        std::vector<double> coefficients;
        {
            ReleaseGIL unlocked;
            using namespace honeycomb::uq::models;
            if (std::strcmp(name,"honeycomb_ridge") == 0 && d == 20) {
                switch (order) {
                    case 0: coefficients = honeycomb::uq::full_jets<20,0>(a.data(),n,HoneycombRidge{}); break;
                    case 1: coefficients = honeycomb::uq::full_jets<20,1>(a.data(),n,HoneycombRidge{}); break;
                    case 2: coefficients = honeycomb::uq::full_jets<20,2>(a.data(),n,HoneycombRidge{}); break;
                    default: throw std::invalid_argument("full honeycomb_ridge supports orders 0..2");
                }
            }
            else if (std::strcmp(name,"ridge_polynomial") == 0 && d == 20) {
                switch (order) {
                    case 0: coefficients = honeycomb::uq::full_jets<20,0>(a.data(),n,RidgePolynomial{}); break;
                    case 1: coefficients = honeycomb::uq::full_jets<20,1>(a.data(),n,RidgePolynomial{}); break;
                    case 2: coefficients = honeycomb::uq::full_jets<20,2>(a.data(),n,RidgePolynomial{}); break;
                    default: throw std::invalid_argument("full ridge_polynomial supports orders 0..2");
                }
            }
            else if (std::strcmp(name,"polynomial") == 0 && d == 2)
                coefficients = dispatch_order<2>(order,a.data(),n,Polynomial{});
            else if (std::strcmp(name,"ishigami") == 0 && d == 3)
                coefficients = dispatch_order<3>(order,a.data(),n,Ishigami{});
            else if (std::strcmp(name,"exp") == 0 && d == 1)
                coefficients = dispatch_order<1>(order,a.data(),n,Exponential{});
            else if (std::strcmp(name,"honeycomb") == 0 && d == 2)
                coefficients = dispatch_order<2>(order,a.data(),n,Honeycomb{});
            else if (std::strcmp(name,"quadratic") == 0) {
                if (d == 1) coefficients = dispatch_order<1>(order,a.data(),n,Quadratic{});
                if (d == 2) coefficients = dispatch_order<2>(order,a.data(),n,Quadratic{});
                if (d == 3) coefficients = dispatch_order<3>(order,a.data(),n,Quadratic{});
            } else throw std::invalid_argument("unknown model or incompatible dimension");
            std::copy(coefficients.begin(),coefficients.end(),out.data());
        }
        Py_RETURN_NONE;
    } catch (...) { return translate_exception(); }
}

template<int R, class Model>
std::vector<double> directional_order(int order, const double* a, std::size_t n,
                                      int d, const double* b, Model model) {
    using honeycomb::uq::directional_jets;
    switch (order) {
        case 0: return directional_jets<R,0>(a,n,d,b,model);
        case 1: return directional_jets<R,1>(a,n,d,b,model);
        case 2: return directional_jets<R,2>(a,n,d,b,model);
        case 3: return directional_jets<R,3>(a,n,d,b,model);
        case 4: return directional_jets<R,4>(a,n,d,b,model);
        case 5: return directional_jets<R,5>(a,n,d,b,model);
        case 6: return directional_jets<R,6>(a,n,d,b,model);
        default: throw std::invalid_argument("compiled directional provider supports orders 0..6");
    }
}

template<class Model>
std::vector<double> directional_rank(int rank, int order, const double* a, std::size_t n,
                                     int d, const double* b, Model model) {
    switch (rank) {
        case 1: return directional_order<1>(order,a,n,d,b,model);
        case 2: return directional_order<2>(order,a,n,d,b,model);
        case 3: return directional_order<3>(order,a,n,d,b,model);
        default: throw std::invalid_argument("compiled directional provider supports ranks 1..3");
    }
}

PyObject* generate_directional_jets(PyObject*, PyObject* args) {
    const char* name;
    PyObject *anchors, *bases, *output;
    int order;
    if (!PyArg_ParseTuple(args,"sOOiO",&name,&anchors,&bases,&order,&output)) return nullptr;
    try {
        Buffer a(anchors), b(bases), out(output,true);
        a.shape2(); out.shape2(); disjoint(a,out); disjoint(b,out);
        if (a.view.shape[1] < 1 || a.view.shape[1] > std::numeric_limits<int>::max() ||
            b.view.ndim != 3 || b.view.shape[0] != a.view.shape[0] || b.view.shape[1] != a.view.shape[1] ||
            b.view.shape[2] < 1 || b.view.shape[2] > 3 || b.view.shape[2] > a.view.shape[1])
            throw std::invalid_argument("invalid directional provider shapes");
        const int d = static_cast<int>(a.view.shape[1]), rank = static_cast<int>(b.view.shape[2]);
        const auto m = honeycomb::uq::coefficient_count(rank,order);
        if (out.view.shape[0] != a.view.shape[0] || static_cast<std::size_t>(out.view.shape[1]) != m)
            throw std::invalid_argument("directional output shape mismatch");
        const auto n = static_cast<std::size_t>(a.view.shape[0]);
        std::vector<double> coefficients;
        {
            ReleaseGIL unlocked;
            using namespace honeycomb::uq::models;
            if (std::strcmp(name,"polynomial") == 0 && d == 2)
                coefficients = directional_rank(rank,order,a.data(),n,d,b.data(),Polynomial{});
            else if (std::strcmp(name,"ishigami") == 0 && d == 3)
                coefficients = directional_rank(rank,order,a.data(),n,d,b.data(),Ishigami{});
            else if (std::strcmp(name,"exp") == 0 && d == 1)
                coefficients = directional_rank(rank,order,a.data(),n,d,b.data(),Exponential{});
            else if (std::strcmp(name,"honeycomb") == 0 && d == 2)
                coefficients = directional_rank(rank,order,a.data(),n,d,b.data(),Honeycomb{});
            else if (std::strcmp(name,"quadratic") == 0)
                coefficients = directional_rank(rank,order,a.data(),n,d,b.data(),Quadratic{});
            else if (std::strcmp(name,"ridge_polynomial") == 0 && d == 20)
                coefficients = directional_rank(rank,order,a.data(),n,d,b.data(),RidgePolynomial{});
            else if (std::strcmp(name,"honeycomb_ridge") == 0 && d == 20)
                coefficients = directional_rank(rank,order,a.data(),n,d,b.data(),HoneycombRidge{});
            else throw std::invalid_argument("unknown directional model or incompatible dimension");
            std::copy(coefficients.begin(),coefficients.end(),out.data());
        }
        Py_RETURN_NONE;
    } catch (...) { return translate_exception(); }
}

PyMethodDef methods[] = {
    {"prepare_evaluation", prepare_evaluation, METH_VARARGS, "Cache coordinates and a stable cell grouping within a payload budget."},
    {"prepared_storage", prepared_storage, METH_O, "Prepared cache payload diagnostics."},
    {"predict_prepared_into", predict_prepared_into<false>, METH_VARARGS, "Evaluate cached/grouped points in original query order."},
    {"predict_prepared_orders_into", predict_prepared_into<true>, METH_VARARGS, "Evaluate cached/grouped Taylor truncations."},
    {"make_cell_atlas_rows", make_cell_atlas_rows, METH_VARARGS, "Build immutable cell rows without coefficient packing."},
    {"refine_atlas", refine_atlas, METH_VARARGS, "Share geometry and unchanged cells in a new immutable atlas."},
    {"atlas_storage", atlas_storage, METH_O, "Native payload and newly allocated storage diagnostics."},
    {"copy_schedule_into", copy_schedule_into, METH_VARARGS, "Export an existing compact cell schedule."},
    {"assign_into", assign_into, METH_VARARGS, "Find nearest anchors without evaluating polynomials."},
    {"squared_distances_into", squared_distances_into, METH_VARARGS, "Double squared distances to every anchor."},
    {"assign_column_into", assign_column_into, METH_VARARGS, "Nearest anchors after replacing one column, in O(anchors)."},
    {"assign_direction_into", assign_direction_into, METH_VARARGS, "Nearest anchors of partners x + step*direction, in O(anchors)."},
    {"predict_assigned_into", predict_into<false,true>, METH_VARARGS, "Evaluate preassigned queries."},
    {"predict_assigned_orders_into", predict_into<true,true>, METH_VARARGS, "Evaluate preassigned Taylor truncations."},
    {"make_cell_atlas", make_cell_atlas, METH_VARARGS, "Build a packed atlas with per-cell ranks/orders and coordinate maps."},
    {"scratch_size", scratch_size, METH_O, "Required caller scratch size."},
    {"generate_directional_jets", generate_directional_jets, METH_VARARGS, "Seed mixed directional SPARROW jets directly."},
    {"make_atlas", make_atlas, METH_VARARGS, "Copy validated full Taylor jets into an immutable C++ atlas."},
    {"predict_orders_into", predict_into<true>, METH_VARARGS, "Evaluate every Taylor truncation in one lookup/monomial pass."},
    {"predict_into", predict_into<false>, METH_VARARGS, "Predict with caller-owned output and scratch buffers."},
    {"multi_indices", indices, METH_VARARGS, "Return the normalized coefficient ordering."},
    {"generate_jets", generate_jets, METH_VARARGS, "Generate jets using the external SPARROW library."},
    {nullptr,nullptr,0,nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_core", "Honeycomb UQ CPU core.", -1, methods};
} // namespace

PyMODINIT_FUNC PyInit__core() { return PyModule_Create(&module); }
