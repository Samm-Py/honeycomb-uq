#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace sparrow::srom {

// A double-precision filter handles well-separated distances cheaply. Ambiguous
// comparisons (including ties, underflow and overflow) use the original ordered
// long-double accumulation. No squared-norm identity: it loses small distances
// when points have a large common offset. Do not compile with fast-math.
inline std::size_t nearest_anchor(const double* x, const double* anchors,
                                  std::size_t n, int d, double* distance = nullptr) {
    double best = std::numeric_limits<double>::infinity(), second = best;
    std::size_t nearest = 0;
    for (std::size_t k = 0; k < n; ++k) {
        // Independent accumulators allow SIMD without reassociating a reduction.
        double sums[4] = {};
        int a = 0;
        for (; a+3 < d; a += 4) {
            for (int lane = 0; lane < 4; ++lane) {
                const double dx = x[a+lane]-anchors[k*d+a+lane];
                sums[lane] += dx*dx;
            }
        }
        double sum = (sums[0]+sums[1])+(sums[2]+sums[3]);
        for (; a < d; ++a) { const double dx = x[a]-anchors[k*d+a]; sum += dx*dx; }
        if (sum < best) { second = best; best = sum; nearest = k; }
        else if (sum < second) second = sum;
    }
    // Conservative roundoff envelope for subtraction, squaring, summation and
    // the reference long-double sum. The absolute term covers subnormals.
    const double eps = std::numeric_limits<double>::epsilon()*(8.0*d+32.0);
    const double tiny = std::numeric_limits<double>::min()*(8.0*d+32.0);
    const bool certain = std::isfinite(best) && eps < 0.01 &&
        (n == 1 || (std::isfinite(second) && second-best > eps*second+tiny));
    long double exact = std::numeric_limits<long double>::infinity();
    if (!certain) {
        nearest = 0;
        for (std::size_t k = 0; k < n; ++k) {
            long double sum = 0;
            for (int a = 0; a < d; ++a) {
                const long double dx = static_cast<long double>(x[a])-anchors[k*d+a];
                sum += dx*dx;
            }
            if (sum < exact) { exact = sum; nearest = k; }
        }
    } else if (distance) {
        exact = 0;
        for (int a = 0; a < d; ++a) {
            const long double dx = static_cast<long double>(x[a])-anchors[nearest*d+a];
            exact += dx*dx;
        }
    }
    if (distance) *distance = static_cast<double>(exact);
    return nearest;
}

// Double squared distances from one query to every anchor, accumulated exactly as
// nearest_anchor's filter does. Used as the base for column updates.
inline void squared_distances(const double* x, const double* anchors, std::size_t n, int d, double* out) {
    for (std::size_t k = 0; k < n; ++k) {
        double sums[4] = {};
        int a = 0;
        for (; a+3 < d; a += 4) {
            for (int lane = 0; lane < 4; ++lane) {
                const double dx = x[a+lane]-anchors[k*d+a+lane];
                sums[lane] += dx*dx;
            }
        }
        double sum = (sums[0]+sums[1])+(sums[2]+sums[3]);
        for (; a < d; ++a) { const double dx = x[a]-anchors[k*d+a]; sum += dx*dx; }
        out[k] = sum;
    }
}

// Nearest anchor of query x after replacing coordinate `column` by `value`, in O(n)
// instead of O(n d): each base distance drops the old term and adds the new one.
// The winner is accepted only if it beats every other anchor by a roundoff envelope
// widened for the update; otherwise the modified row goes through nearest_anchor,
// exactly as predict would. Results therefore always equal nearest_anchor's.
inline std::size_t nearest_after_column_update(const double* x, const double* base, int column, double value,
                                               const double* anchors, std::size_t n, int d, double* scratch) {
    double best = std::numeric_limits<double>::infinity();
    std::size_t nearest = 0;
    for (std::size_t k = 0; k < n; ++k) {
        const double before = x[column]-anchors[k*d+column], after = value-anchors[k*d+column];
        const double updated = (base[k]-before*before)+after*after;
        if (updated < best) { best = updated; nearest = k; }
    }
    const double c = std::numeric_limits<double>::epsilon()*(8.0*d+40.0);
    const double tiny = std::numeric_limits<double>::min()*(8.0*d+40.0);
    auto envelope = [&](std::size_t k) {
        const double before = x[column]-anchors[k*d+column], after = value-anchors[k*d+column];
        return c*(base[k]+before*before+after*after)+tiny;
    };
    bool certain = std::isfinite(best) && c < 0.01;
    const double ceiling = best+envelope(nearest);
    for (std::size_t k = 0; certain && k < n; ++k) {
        if (k == nearest) continue;
        const double before = x[column]-anchors[k*d+column], after = value-anchors[k*d+column];
        const double updated = (base[k]-before*before)+after*after;
        if (!(updated-envelope(k) > ceiling)) certain = false;
    }
    if (certain) return nearest;
    std::copy(x, x+d, scratch);
    scratch[column] = value;
    return nearest_anchor(scratch, anchors, n, d);
}

// Projections a_k.r and norms |a_k| of every anchor, for nearest_after_direction_update.
inline void anchor_projections(const double* r, const double* anchors, std::size_t n, int d,
                               double* projections, double* norms) {
    for (std::size_t k = 0; k < n; ++k) {
        double p = 0, q = 0;
        for (int a = 0; a < d; ++a) { p += anchors[k*d+a]*r[a]; q += anchors[k*d+a]*anchors[k*d+a]; }
        projections[k] = p;
        norms[k] = std::sqrt(q);
    }
}

// Nearest anchor of f = x + delta r (as rounded by the caller), in O(n) after O(d) per row:
// |x + delta r - a_k|^2 = base[k] + 2 delta (x.r - a_k.r) + delta^2 |r|^2. Every rounding
// (base, dot products, the update, the rounding of f and nearest_anchor's own sum) is
// bounded by a multiple of eps (|x| + |a_k| + |delta| |r|)^2; the winner is accepted only
// if it beats every other anchor by that envelope and f matches x + delta r to rounding,
// else f goes through nearest_anchor. Results therefore always equal nearest_anchor(f).
inline std::size_t nearest_after_direction_update(const double* x, const double* base, const double* f,
                                                  double delta, const double* r, double r2,
                                                  const double* projections, const double* norms,
                                                  const double* anchors, std::size_t n, int d) {
    constexpr double eps = std::numeric_limits<double>::epsilon(), smallest = std::numeric_limits<double>::min();
    double s = 0, x2 = 0;
    bool certain = true;
    for (int a = 0; a < d; ++a) {
        const double move = delta*r[a];
        certain = certain && std::fabs(f[a]-(x[a]+move)) <= 4*eps*(std::fabs(x[a])+std::fabs(move))+4*smallest;
        s += x[a]*r[a];
        x2 += x[a]*x[a];
    }
    const double quadratic = delta*delta*r2, step = 2*delta;
    double best = std::numeric_limits<double>::infinity();
    std::size_t nearest = 0;
    for (std::size_t k = 0; k < n; ++k) {
        const double updated = base[k]+step*(s-projections[k])+quadratic;
        if (updated < best) { best = updated; nearest = k; }
    }
    const double c = eps*(16.0*d+64.0), tiny = smallest*(16.0*d+64.0);
    const double offset = std::sqrt(x2)+std::fabs(delta)*std::sqrt(r2);
    auto envelope = [&](std::size_t k) { const double m = offset+norms[k]; return c*m*m+tiny; };
    const double ceiling = best+envelope(nearest);
    certain = certain && std::isfinite(ceiling) && c < 0.01;
    for (std::size_t k = 0; certain && k < n; ++k) {
        if (k == nearest) continue;
        const double updated = base[k]+step*(s-projections[k])+quadratic;
        if (!(updated-envelope(k) > ceiling)) certain = false;
    }
    return certain ? nearest : nearest_anchor(f, anchors, n, d);
}

inline std::size_t coefficient_count(int dimension, int order,
                                     std::size_t limit = 1000000) {
    if (dimension < 1 || order < 0 || limit < 1)
        throw std::invalid_argument("dimension/limit must be positive and order nonnegative");
    // Reduced factors avoid overflowing an intermediate product before division.
    std::size_t count = 1;
    const auto d = static_cast<std::size_t>(dimension);
    const auto p = static_cast<std::size_t>(order);
    for (std::size_t j = 1; j <= std::min(d, p); ++j) {
        std::size_t numerator = d + p - std::min(d, p) + j, denominator = j;
        auto g = std::gcd(numerator, denominator);
        numerator /= g; denominator /= g;
        g = std::gcd(count, denominator);
        count /= g; denominator /= g;
        if (denominator != 1 || count > limit / numerator)
            throw std::length_error("Taylor coefficient count exceeds configured limit");
        count *= numerator;
    }
    return count;
}

// Graded order, earlier exponents descending within each total degree.
inline std::vector<std::vector<int>> multi_indices(int dimension, int order,
                                                  std::size_t limit = 1000000) {
    const auto count = coefficient_count(dimension, order, limit);
    std::vector<std::vector<int>> indices;
    indices.reserve(count);
    std::vector<int> alpha(static_cast<std::size_t>(dimension), 0);
    // Iterative composition enumeration avoids recursion proportional to dimension.
    for (int degree = 0; degree <= order; ++degree) {
        std::fill(alpha.begin(), alpha.end(), 0);
        alpha[0] = degree;
        while (true) {
            indices.push_back(alpha);
            int pos = dimension - 2;
            while (pos >= 0 && alpha[pos] == 0) --pos;
            if (pos < 0) break;
            const int remainder = std::accumulate(alpha.begin() + pos + 1, alpha.end(), 0) + 1;
            --alpha[pos];
            std::fill(alpha.begin() + pos + 1, alpha.end(), 0);
            alpha[pos + 1] = remainder;
        }
        if (degree == order) break;  // avoid signed overflow for an extreme order
    }
    return indices;
}

class Atlas {
public:
    virtual ~Atlas() = default;
    virtual std::size_t scratch_size() const = 0;
    virtual int dimension() const = 0;
    virtual int max_order() const = 0;
    virtual std::size_t nanchors() const = 0;
    virtual const double* anchor_data() const = 0;
    // Optional per-input lookup weights w: cells are Voronoi cells of the weighted
    // distance |w*(x-a)|. nullptr means unit weights. Taylor evaluation always uses
    // physical coordinates; only the partition depends on w.
    virtual const double* metric_data() const { return nullptr; }
    // Anchors multiplied by the weights (the physical anchors when unweighted).
    virtual const double* lookup_anchor_data() const { return anchor_data(); }
    // Nearest anchor under the lookup metric. ``scaled`` holds dimension() doubles
    // when weighted; the query is scaled into it exactly as every other lookup does.
    std::size_t lookup(const double* x, double* scaled, double* distance = nullptr) const {
        const double* w = metric_data();
        if (!w) return nearest_anchor(x, anchor_data(), nanchors(), dimension(), distance);
        for (int a = 0; a < dimension(); ++a) scaled[a] = x[a]*w[a];
        return nearest_anchor(scaled, lookup_anchor_data(), nanchors(), dimension(), distance);
    }
    void assign_into(const double* queries, std::size_t count, std::size_t* ids,
                     double* distances = nullptr) const {
        std::vector<double> scaled(metric_data() ? static_cast<std::size_t>(dimension()) : 0);
        for (std::size_t i = 0; i < count; ++i) {
            const auto* x = queries+i*dimension();
            for (int a = 0; a < dimension(); ++a) if (!std::isfinite(x[a]))
                throw std::invalid_argument("nonfinite query");
            ids[i] = lookup(x, scaled.data(), distances ? distances+i : nullptr);
        }
    }
    virtual void predict_assigned_into(const double*, std::size_t, const std::size_t*,
                                       double*, double*, bool = false) const = 0;
    virtual void predict_orders_into(const double*, std::size_t, double*, double*,
                                     std::size_t* = nullptr, double* = nullptr) const = 0;
    virtual void predict_into(const double*, std::size_t, double*, double*,
                              std::size_t* = nullptr, double* = nullptr) const = 0;
};

// Compact graded schedule, in the same ordering as multi_indices(). Within each
// degree, group terms by their first nonzero variable v. Their parents are the
// contiguous suffix of the preceding degree whose first variable is >= v.
// Each term is emitted once: O(M + rank) storage/work, no exponent-vector map.
struct Schedule {
    int rank, order;
    std::vector<std::size_t> parent;
    std::vector<int> variable, degrees;
    Schedule(int r, int p, std::size_t limit = 1000000) : rank(r), order(p) {
        const auto m = coefficient_count(r,p,limit);
        parent.reserve(m); variable.reserve(m); degrees.reserve(m);
        parent.push_back(0); variable.push_back(0); degrees.push_back(0);
        if (!p) return;
        std::vector<std::size_t> starts(r,0), next(r);
        for (int degree = 1; ; ++degree) {
            const auto end = parent.size();
            for (int v = 0; v < r; ++v) {
                next[v] = parent.size();
                for (std::size_t j = starts[v]; j < end; ++j) {
                    parent.push_back(j); variable.push_back(v); degrees.push_back(degree);
                }
            }
            starts.swap(next);
            if (degree == p) break;
        }
    }
    std::size_t bytes() const { return parent.size()*(sizeof(std::size_t)+2*sizeof(int)); }
};

// Borrowed only for the duration of construction/refinement; data is copied.
struct CoefficientView { const double* data = nullptr; std::size_t size = 0; };
struct CellUpdate { std::size_t id; int order; CoefficientView coefficients{}; };
struct AtlasStorage {
    std::size_t coefficient_bytes = 0, retained_coefficient_bytes = 0;
    std::size_t geometry_bytes = 0, schedule_bytes = 0, cell_table_bytes = 0;
    std::size_t new_coefficient_bytes = 0, new_schedule_bytes = 0, reused_cells = 0;
    bool shared_geometry = false;
};

// Geometry is separate from cell expansions. Order refinement shares it intact;
// a future spatial-refinement builder can replace geometry independently of jets.
class CellAtlas : public Atlas {
    friend class PreparedEvaluation;
    struct Geometry {
        int d;
        std::vector<double> anchors, maps;
        std::vector<int> ranks;
        std::vector<std::size_t> map_offsets{0};
        std::vector<double> metric, lookup_anchors;   // empty: unit lookup weights
        Geometry(int dimension, std::vector<double> a, std::vector<int> r, std::vector<double> b,
                 std::vector<double> w = {})
            : d(dimension), anchors(std::move(a)), maps(std::move(b)), ranks(std::move(r)), metric(std::move(w)) {
            const auto n = ranks.size();
            if (d < 1 || !n || n > std::numeric_limits<std::size_t>::max()/static_cast<std::size_t>(d) || anchors.size() != n*d)
                throw std::invalid_argument("invalid cell atlas dimensions");
            for (auto* data : {&anchors, &maps}) for (double x : *data) if (!std::isfinite(x))
                throw std::invalid_argument("nonfinite cell atlas data");
            // Index comparisons avoid copying each D-vector into a tree node.
            auto less = [&](std::size_t x, std::size_t y) {
                return std::lexicographical_compare(anchors.begin()+x*d,anchors.begin()+(x+1)*d,
                                                     anchors.begin()+y*d,anchors.begin()+(y+1)*d);
            };
            std::set<std::size_t,decltype(less)> distinct(less);
            for (std::size_t k = 0; k < n; ++k) {
                if (ranks[k] < 1 || ranks[k] > d || (maps.empty() && ranks[k] != d))
                    throw std::invalid_argument("invalid cell rank or missing projection map");
                if (!maps.empty()) {
                    const auto rsize = static_cast<std::size_t>(ranks[k]);
                    if (rsize > std::numeric_limits<std::size_t>::max()/static_cast<std::size_t>(d) ||
                        map_offsets.back() > maps.size() || rsize*d > maps.size()-map_offsets.back())
                        throw std::invalid_argument("packed map shape mismatch");
                    map_offsets.push_back(map_offsets.back()+rsize*d);
                }
                if (!distinct.insert(k).second) throw std::invalid_argument("duplicate anchors are not allowed");
            }
            if (!maps.empty() && map_offsets.back() != maps.size())
                throw std::invalid_argument("extra packed cell atlas data");
            if (!metric.empty()) {
                if (metric.size() != static_cast<std::size_t>(d))
                    throw std::invalid_argument("lookup metric needs one weight per input");
                for (double w : metric) if (!std::isfinite(w) || w <= 0)
                    throw std::invalid_argument("lookup weights must be finite and positive");
                lookup_anchors.resize(anchors.size());
                for (std::size_t k = 0; k < n; ++k) for (int a = 0; a < d; ++a)
                    lookup_anchors[k*d+a] = anchors[k*d+a]*metric[a];
                for (double x : lookup_anchors) if (!std::isfinite(x))
                    throw std::invalid_argument("scaled anchors overflow");
            }
        }
        std::size_t bytes() const {
            return (anchors.size()+maps.size()+metric.size()+lookup_anchors.size())*sizeof(double)
                   +ranks.size()*sizeof(int)+map_offsets.size()*sizeof(std::size_t);
        }
    };
    struct Cell {
        std::shared_ptr<const std::vector<double>> coefficients;
        std::shared_ptr<const Schedule> schedule;
    };
    // Compact non-owning hot-path table. Ownership stays in cells_/geometry_,
    // so evaluation need not chase shared_ptr/vector objects for every query.
    struct EvaluationCell {
        const double *coefficients, *map;
        const std::size_t* parent;
        const int *variable, *degrees;
        std::size_t count;
        int rank, order;
    };
    std::shared_ptr<const Geometry> geometry_;
    std::vector<std::shared_ptr<const Cell>> cells_;
    std::vector<EvaluationCell> evaluation_;
    std::map<std::pair<int,int>,std::shared_ptr<const Schedule>> schedules_;
    std::size_t max_count_ = 0, max_rank_ = 0, max_parent_count_ = 0;
    int max_order_ = 0;
    AtlasStorage storage_;

    std::shared_ptr<const Schedule> schedule(int rank, int order, std::size_t limit) {
        const auto key = std::make_pair(rank,order);
        auto found = schedules_.find(key);
        if (found != schedules_.end()) return found->second;
        auto result = std::make_shared<const Schedule>(rank,order,limit);
        storage_.new_schedule_bytes += result->bytes();
        schedules_.emplace(key,result);
        return result;
    }
    static std::shared_ptr<const std::vector<double>> copy_coefficients(CoefficientView row, std::size_t m) {
        if (row.size != m || !row.data) throw std::invalid_argument("coefficient shape mismatch");
        for (std::size_t j = 0; j < m; ++j) if (!std::isfinite(row.data[j]))
            throw std::invalid_argument("nonfinite coefficient");
        return std::make_shared<const std::vector<double>>(row.data,row.data+m);
    }
    void summarize() {
        max_order_ = 0; max_count_ = 0; max_rank_ = 0; max_parent_count_ = 0;
        storage_.coefficient_bytes = storage_.retained_coefficient_bytes = storage_.schedule_bytes = 0;
        storage_.geometry_bytes = geometry_->bytes();
        storage_.cell_table_bytes = cells_.size()*(sizeof(cells_[0])+sizeof(EvaluationCell));
        evaluation_.resize(cells_.size());
        // Retain only active schedules. No global cache and no ancestor chain.
        decltype(schedules_) active;
        for (std::size_t k = 0; k < cells_.size(); ++k) {
            const auto& cell = *cells_[k];
            const auto& s = *cell.schedule;
            const auto m = s.parent.size();
            evaluation_[k] = {cell.coefficients->data(), geometry_->maps.empty() ? nullptr :
                geometry_->maps.data()+geometry_->map_offsets[k], s.parent.data(), s.variable.data(),
                s.degrees.data(), m, s.rank, s.order};
            max_order_ = std::max(max_order_,s.order);
            max_count_ = std::max(max_count_,m);
            max_rank_ = std::max(max_rank_,static_cast<std::size_t>(s.rank));
            max_parent_count_ = std::max(max_parent_count_,s.parent.back()+1);
            storage_.coefficient_bytes += m*sizeof(double);
            storage_.retained_coefficient_bytes += cell.coefficients->size()*sizeof(double);
            if (active.emplace(std::make_pair(s.rank,s.order),cell.schedule).second)
                storage_.schedule_bytes += s.bytes();
        }
        schedules_.swap(active);
    }
    static std::vector<CoefficientView> unpack(const std::vector<int>& ranks, const std::vector<int>& orders,
                                              const std::vector<double>& coefficients, std::size_t limit) {
        if (ranks.size() != orders.size()) throw std::invalid_argument("rank/order shape mismatch");
        std::vector<CoefficientView> rows;
        std::size_t offset = 0;
        for (std::size_t k = 0; k < ranks.size(); ++k) {
            const auto m = coefficient_count(ranks[k],orders[k],limit);
            if (offset > coefficients.size() || m > coefficients.size()-offset)
                throw std::invalid_argument("packed coefficient shape mismatch");
            rows.push_back({coefficients.data()+offset,m}); offset += m;
        }
        if (offset != coefficients.size()) throw std::invalid_argument("extra packed cell atlas data");
        return rows;
    }
public:
    // Existing packed C++ API, retained for source compatibility.
    CellAtlas(int dimension, std::vector<double> anchors, const std::vector<int>& ranks,
              const std::vector<int>& orders, const std::vector<double>& coefficients,
              std::vector<double> maps = {}, std::size_t limit = 1000000, std::vector<double> metric = {})
        : CellAtlas(dimension,std::move(anchors),ranks,orders,unpack(ranks,orders,coefficients,limit),std::move(maps),
                    limit,std::move(metric)) {}

    // Row-oriented construction avoids a temporary packed coefficient copy.
    CellAtlas(int dimension, std::vector<double> anchors, std::vector<int> ranks,
              const std::vector<int>& orders, const std::vector<CoefficientView>& rows,
              std::vector<double> maps, std::size_t limit, std::vector<double> metric = {})
        : geometry_(std::make_shared<const Geometry>(dimension,std::move(anchors),std::move(ranks),std::move(maps),
                                                     std::move(metric))) {
        if (orders.size() != nanchors() || rows.size() != nanchors())
            throw std::invalid_argument("invalid cell atlas dimensions");
        cells_.reserve(nanchors());
        for (std::size_t k = 0; k < nanchors(); ++k) {
            const int rank = geometry_->ranks[k];
            const auto m = coefficient_count(rank,orders[k],limit);
            auto coefficients = copy_coefficients(rows[k],m);
            auto s = schedule(rank,orders[k],limit);
            cells_.push_back(std::make_shared<const Cell>(Cell{std::move(coefficients),std::move(s)}));
            storage_.new_coefficient_bytes += m*sizeof(double);
        }
        summarize();
    }

    CellAtlas refine(const std::vector<CellUpdate>& updates, std::size_t limit = 1000000) const {
        CellAtlas result(*this); // O(K) shared-pointer metadata; no payload copies.
        result.storage_ = {};
        result.storage_.shared_geometry = true;
        result.storage_.reused_cells = nanchors();
        std::set<std::size_t> visited;
        for (const auto& update : updates) {
            if (update.id >= nanchors() || !visited.insert(update.id).second)
                throw std::invalid_argument("invalid or duplicate refined cell ID");
            const auto& old = *cells_[update.id];
            const auto m = coefficient_count(old.schedule->rank,update.order,limit);
            auto coefficients = old.coefficients;
            if (update.coefficients.data || update.coefficients.size) {
                coefficients = copy_coefficients(update.coefficients,m);
                result.storage_.new_coefficient_bytes += m*sizeof(double);
            } else if (update.order > old.schedule->order)
                throw std::invalid_argument("raised cell requires coefficients");
            else if (update.order == old.schedule->order) continue;
            auto s = result.schedule(old.schedule->rank,update.order,limit);
            result.cells_[update.id] = std::make_shared<const Cell>(Cell{std::move(coefficients),std::move(s)});
            --result.storage_.reused_cells;
        }
        for (const auto& cell : result.cells_) if (cell->schedule->parent.size() > limit || !limit)
            throw std::length_error("Taylor coefficient count exceeds configured limit");
        result.summarize();
        return result;
    }
    const AtlasStorage& storage() const { return storage_; }
    const Schedule& cell_schedule(std::size_t k) const { return *cells_.at(k)->schedule; }
    const double* cell_coefficients(std::size_t k) const { return cells_.at(k)->coefficients->data(); }
    std::size_t nanchors() const override { return geometry_->ranks.size(); }
    const double* anchor_data() const override { return geometry_->anchors.data(); }
    const double* metric_data() const override { return geometry_->metric.empty() ? nullptr : geometry_->metric.data(); }
    const double* lookup_anchor_data() const override {
        return geometry_->metric.empty() ? geometry_->anchors.data() : geometry_->lookup_anchors.data();
    }
    int dimension() const override { return geometry_->d; }
    int max_order() const override { return max_order_; }
    // delta (d), local coordinates (max rank, directional), monomials (max count), scaled query (d, weighted).
    std::size_t scratch_size() const override {
        return dimension()+(geometry_->maps.empty() ? 0 : max_rank_)+max_count_+(geometry_->metric.empty() ? 0 : dimension());
    }
    std::size_t schedule_count() const { return schedules_.size(); }
    void predict_into(const double* queries, std::size_t count, double* values,
                      double* scratch, std::size_t* ids = nullptr, double* distances = nullptr) const override {
        predict_impl<false>(queries,count,values,scratch,ids,distances);
    }
    void predict_orders_into(const double* queries, std::size_t count, double* values,
                             double* scratch, std::size_t* ids = nullptr, double* distances = nullptr) const override {
        predict_impl<true>(queries,count,values,scratch,ids,distances);
    }
    void predict_assigned_into(const double* queries, std::size_t count, const std::size_t* ids,
                               double* values, double* scratch, bool prefixes = false) const override {
        if (prefixes) predict_impl<true>(queries,count,values,scratch,nullptr,nullptr,ids);
        else predict_impl<false>(queries,count,values,scratch,nullptr,nullptr,ids);
    }
private:
    template<bool Prefixes>
    void predict_impl(const double* queries, std::size_t count, double* values,
                      double* scratch, std::size_t* ids, double* distances,
                      const std::size_t* assigned = nullptr) const {
        const int d = dimension();
        const auto n = nanchors();
        const auto* anchors = anchor_data();
        const bool directional = !geometry_->maps.empty();
        auto* delta = scratch;
        auto* coordinates = directional ? delta+d : delta;
        auto* monomials = directional ? coordinates+max_rank_ : delta+d;
        auto* scaled = monomials+max_count_;
        for (std::size_t i = 0; i < count; ++i) {
            const auto* x = queries+i*d;
            for (int a = 0; a < d; ++a) if (!std::isfinite(x[a])) throw std::invalid_argument("nonfinite query");
            const std::size_t nearest = assigned ? assigned[i] : lookup(x,scaled,distances ? distances+i : nullptr);
            if (nearest >= n) throw std::invalid_argument("cell ID outside atlas");
            const auto& cell = evaluation_[nearest];
            const auto m = cell.count;
            const auto* parents = cell.parent;
            const auto* variables = cell.variable;
            const auto* degrees = cell.degrees;
            const auto* c = cell.coefficients;
            double value = c[0];
            if constexpr (Prefixes) values[i*(static_cast<std::size_t>(max_order_)+1)] = value;
            if (m > 1) {
                for (int a = 0; a < d; ++a) delta[a] = x[a]-anchors[nearest*d+a];
                if (directional) for (int j = 0; j < cell.rank; ++j) {
                    double coordinate = 0;
                    const auto* row = cell.map+j*d;
                    for (int a = 0; a < d; ++a) coordinate += row[a]*delta[a];
                    coordinates[j] = coordinate;
                }
                monomials[0] = 1;
                for (std::size_t j = 1; j < m; ++j) {
                    monomials[j] = monomials[parents[j]]*coordinates[variables[j]];
                    value += c[j]*monomials[j];
                    if constexpr (Prefixes) {
                        if (j+1 == m || degrees[j+1] != degrees[j]) {
                            if (!std::isfinite(value)) throw std::overflow_error("nonfinite Taylor prefix");
                            values[i*(static_cast<std::size_t>(max_order_)+1)+degrees[j]] = value;
                        }
                    }
                }
            }
            if constexpr (Prefixes) for (int p = cell.order+1; p <= max_order_; ++p)
                values[i*(static_cast<std::size_t>(max_order_)+1)+p] = value;
            if (!std::isfinite(value)) throw std::overflow_error("nonfinite Taylor prediction");
            if constexpr (!Prefixes) values[i] = value;
            if (ids) ids[i] = nearest;
        }
    }
};

class FullAtlas : public CellAtlas {
public:
    FullAtlas(std::size_t n, int d, int order, std::vector<double> anchors,
              const std::vector<double>& coefficients, std::size_t limit = 1000000)
        : CellAtlas(d,std::move(anchors),std::vector<int>(n,d),std::vector<int>(n,order),coefficients,{},limit) {}
    int order() const { return max_order(); }
};
} // namespace sparrow::srom
