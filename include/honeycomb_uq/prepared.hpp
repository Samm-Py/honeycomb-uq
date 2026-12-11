#pragma once

#include "atlas.hpp"

namespace honeycomb::uq {

// Immutable query plan. Geometry is shared, coefficients are never retained.
// Cache budgets count owned vector payloads, not shared geometry or allocator
// headers. Construction uses O(number of cells) temporary counting storage.
class PreparedEvaluation {
    struct Group { std::size_t cell, begin, end, coordinates; };
    std::shared_ptr<const CellAtlas::Geometry> geometry_;
    std::size_t count_, stride_ = 0;
    bool grouped_ = false, cached_ = false;
    std::vector<std::size_t> permutation_;
    std::vector<Group> groups_;
    std::vector<double> coordinates_;

    static std::size_t bytes(std::size_t n, std::size_t width) {
        if (width && n > std::numeric_limits<std::size_t>::max()/width)
            throw std::length_error("prepared cache size overflow");
        return n*width;
    }
    static void project(const CellAtlas::Geometry& g, std::size_t cell,
                        const double* x, double* delta, double* out, std::size_t step) {
        for (int a = 0; a < g.d; ++a) delta[a] = x[a]-g.anchors[cell*g.d+a];
        const auto rank = g.ranks[cell];
        for (int j = 0; j < rank; ++j) {
            double value = delta[j];
            if (!g.maps.empty()) {
                value = 0;
                const auto* row = g.maps.data()+g.map_offsets[cell]+j*g.d;
                for (int a = 0; a < g.d; ++a) value += row[a]*delta[a];
            }
            // Nonfinite coordinates may be harmless for a constant cell. Keep
            // the ordinary evaluator's policy: reject nonfinite predictions.
            out[j*step] = value;
        }
    }
    template<bool Prefixes>
    static void scalar(const CellAtlas::EvaluationCell& c, const double* coords,
                       double* monomials, double* out, int max_order) {
        double value = c.coefficients[0];
        if constexpr (Prefixes) out[0] = value;
        monomials[0] = 1;
        for (std::size_t j = 1; j < c.count; ++j) {
            monomials[j] = monomials[c.parent[j]]*coords[c.variable[j]];
            value += c.coefficients[j]*monomials[j];
            if constexpr (Prefixes) if (j+1 == c.count || c.degrees[j+1] != c.degrees[j]) {
                if (!std::isfinite(value)) throw std::overflow_error("nonfinite Taylor prefix");
                out[c.degrees[j]] = value;
            }
        }
        if constexpr (Prefixes) for (int p = c.order+1; p <= max_order; ++p) out[p] = value;
        if (!std::isfinite(value)) throw std::overflow_error("nonfinite Taylor prediction");
        if constexpr (!Prefixes) out[0] = value;
    }

public:
    PreparedEvaluation(const CellAtlas& atlas, const double* x, std::size_t n,
                       const std::size_t* ids, bool cache_coordinates, bool group,
                       std::size_t budget)
        : geometry_(atlas.geometry_), count_(n), stride_(atlas.max_rank_) {
        const auto& g = *geometry_;
        std::vector<std::size_t> counts(atlas.nanchors(),0);
        for (std::size_t i = 0; i < n; ++i) {
            if (ids[i] >= counts.size()) throw std::invalid_argument("cell ID outside atlas");
            ++counts[ids[i]];
            for (int a = 0; a < g.d; ++a) if (!std::isfinite(x[i*g.d+a]))
                throw std::invalid_argument("nonfinite query");
        }
        const auto occupied = std::count_if(counts.begin(),counts.end(),[](std::size_t v) { return v != 0; });
        const auto index_bytes = bytes(n,sizeof(std::size_t));
        const auto group_bytes = bytes(occupied,sizeof(Group));
        grouped_ = group && index_bytes <= budget && group_bytes <= budget-index_bytes;
        if (grouped_) {
            budget -= index_bytes+group_bytes;
            groups_.reserve(occupied);
            std::size_t begin = 0, offset = 0;
            std::vector<std::size_t> next(counts.size());
            for (std::size_t k = 0; k < counts.size(); ++k) {
                next[k] = begin;
                if (!counts[k]) continue;
                groups_.push_back({k,begin,begin+counts[k],offset});
                begin += counts[k];
                const auto amount = bytes(counts[k],g.ranks[k]);
                if (offset > std::numeric_limits<std::size_t>::max()-amount)
                    throw std::length_error("prepared cache size overflow");
                offset += amount;
            }
            permutation_.resize(n);
            for (std::size_t i = 0; i < n; ++i) permutation_[next[ids[i]]++] = i;
            cached_ = cache_coordinates && offset <= budget/sizeof(double);
            if (cached_) {
                coordinates_.resize(offset);
                std::vector<double> delta(g.d);
                for (const auto& part : groups_) for (auto i = part.begin; i < part.end; ++i)
                    project(g,part.cell,x+permutation_[i]*g.d,delta.data(),
                            coordinates_.data()+part.coordinates+i-part.begin,part.end-part.begin);
            }
        } else {
            cached_ = cache_coordinates && bytes(n,stride_) <= budget/sizeof(double);
            if (cached_) {
                coordinates_.resize(n*stride_);
                std::vector<double> delta(g.d);
                for (std::size_t i = 0; i < n; ++i)
                    project(g,ids[i],x+i*g.d,delta.data(),coordinates_.data()+i*stride_,1);
            }
        }
    }
    std::size_t size() const { return count_; }
    bool grouped() const { return grouped_; }
    bool cached() const { return cached_; }
    std::size_t coordinate_bytes() const { return coordinates_.size()*sizeof(double); }
    std::size_t grouping_bytes() const { return permutation_.size()*sizeof(std::size_t)+groups_.size()*sizeof(Group); }
    bool same_anchors(const CellAtlas& atlas) const {
        return geometry_ == atlas.geometry_ || (geometry_->d == atlas.dimension() && geometry_->anchors == atlas.geometry_->anchors);
    }
    bool same_coordinates(const CellAtlas& atlas) const {
        return geometry_ == atlas.geometry_ || (same_anchors(atlas) &&
            geometry_->ranks == atlas.geometry_->ranks && geometry_->maps == atlas.geometry_->maps);
    }
    // Validate compatibility once before launching workers. Ranges index the
    // grouped permutation, so workers can split even a single populated cell.
    template<bool Prefixes>
    void predict_range(const CellAtlas& atlas, const double* x, const std::size_t* ids,
                       double* out, double* scratch, std::size_t begin, std::size_t end,
                       bool use_coordinates) const {
        const auto& g = *atlas.geometry_;
        const auto output_stride = Prefixes ? static_cast<std::size_t>(atlas.max_order_)+1 : 1;
        if (!grouped_) {
            auto* coords = scratch+g.d;
            // Full atlases normally alias delta/coordinates in scalar scratch.
            if (g.maps.empty()) coords = scratch;
            auto* monomials = scratch+atlas.scratch_size()-atlas.max_count_;
            for (auto i = begin; i < end; ++i) {
                const auto k = ids[i];
                if (k >= atlas.nanchors()) throw std::invalid_argument("cell ID outside atlas");
                const auto& c = atlas.evaluation_[k];
                if (c.count > 1) {
                    if (use_coordinates) std::copy_n(coordinates_.data()+i*stride_,c.rank,coords);
                    else project(g,k,x+i*g.d,scratch,coords,1);
                }
                scalar<Prefixes>(c,coords,monomials,out+i*output_stride,atlas.max_order_);
            }
            return;
        }
        // Up to 32 SIMD lanes, <=256 KiB extra workspace per worker. Very large
        // schedules fall back to one lane using the caller's scalar scratch.
        // Highest-degree monomials are consumed immediately, never reused as
        // parents. Only the prefix through the largest parent needs storage.
        const auto width = std::max<std::size_t>(1,std::min<std::size_t>(32,32768/(atlas.max_parent_count_+atlas.max_rank_)));
        std::vector<double> work(width > 1 ? width*(atlas.max_parent_count_+atlas.max_rank_) : 0);
        auto* coords = width > 1 ? work.data() : (g.maps.empty() ? scratch : scratch+g.d);
        auto* monomials = width > 1 ? coords+width*atlas.max_rank_ : scratch+atlas.scratch_size()-atlas.max_count_;
        auto part = std::lower_bound(groups_.begin(),groups_.end(),begin,
            [](const Group& item, std::size_t pos) { return item.end <= pos; });
        for (; part != groups_.end() && part->begin < end; ++part) {
            const auto& c = atlas.evaluation_[part->cell];
            const auto finish = std::min(end,part->end);
            for (auto start = std::max(begin,part->begin); start < finish; start += width) {
                const auto lanes = std::min(width,finish-start);
                if (c.count > 1) {
                    if (use_coordinates) {
                        for (int r = 0; r < c.rank; ++r)
                            std::copy_n(coordinates_.data()+part->coordinates+r*(part->end-part->begin)+start-part->begin,
                                        lanes,coords+r*width);
                    } else for (std::size_t lane = 0; lane < lanes; ++lane)
                        project(g,part->cell,x+permutation_[start+lane]*g.d,scratch,coords+lane,width);
                }
                if (width == 1) {
                    scalar<Prefixes>(c,coords,monomials,out+permutation_[start]*output_stride,atlas.max_order_);
                    continue;
                }
                double values[32];
                for (std::size_t lane = 0; lane < lanes; ++lane) {
                    values[lane] = c.coefficients[0]; monomials[lane] = 1;
                    if constexpr (Prefixes) out[permutation_[start+lane]*output_stride] = values[lane];
                }
                const auto retained = c.parent[c.count-1]+1;
                for (std::size_t j = 1; j < c.count; ++j) {
                    const auto* parents = monomials+c.parent[j]*width;
                    const auto* variables = coords+c.variable[j]*width;
                    const double coefficient = c.coefficients[j];
                    // Independent point lanes; each point keeps the original
                    // coefficient summation order, without fast-math reductions.
                    if (j < retained) {
                        auto* terms = monomials+j*width;
                        for (std::size_t lane = 0; lane < lanes; ++lane) {
                            terms[lane] = parents[lane]*variables[lane];
                            values[lane] += coefficient*terms[lane];
                        }
                    } else for (std::size_t lane = 0; lane < lanes; ++lane) {
                        const double term = parents[lane]*variables[lane];
                        values[lane] += coefficient*term;
                    }
                    if constexpr (Prefixes) if (j+1 == c.count || c.degrees[j+1] != c.degrees[j])
                        for (std::size_t lane = 0; lane < lanes; ++lane) {
                            if (!std::isfinite(values[lane])) throw std::overflow_error("nonfinite Taylor prefix");
                            out[permutation_[start+lane]*output_stride+c.degrees[j]] = values[lane];
                        }
                }
                for (std::size_t lane = 0; lane < lanes; ++lane) {
                    if (!std::isfinite(values[lane])) throw std::overflow_error("nonfinite Taylor prediction");
                    auto* result = out+permutation_[start+lane]*output_stride;
                    if constexpr (Prefixes) {
                        for (int p = c.order+1; p <= atlas.max_order_; ++p) result[p] = values[lane];
                    } else result[0] = values[lane];
                }
            }
        }
    }
};
} // namespace honeycomb::uq
