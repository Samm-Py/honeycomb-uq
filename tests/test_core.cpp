#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include "sparrow_srom/sparrow_adapter.hpp"

void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
int main() {
    using namespace sparrow::srom;
    require(coefficient_count(20,4)==10626, "coefficient count");
    auto idx = multi_indices(2,2);
    require(idx == std::vector<std::vector<int>>{{0,0},{1,0},{0,1},{2,0},{1,1},{0,2}}, "index ordering");
    // Independent dense exponent enumeration checks compact recurrence ordering.
    for (int rank : {1,2,3,7,20,120}) for (int order = 0; order <= (rank>20 ? 2 : 4); ++order) {
        Schedule schedule(rank,order);
        auto exponents = multi_indices(rank,order);
        require(schedule.parent.size()==exponents.size(),"compact schedule size");
        for (std::size_t j=1;j<exponents.size();++j) {
            auto parent = exponents[j];
            int v=0; while (!parent[v]) ++v;
            --parent[v];
            require(schedule.variable[j]==v && schedule.parent[j]<j &&
                    exponents[schedule.parent[j]]==parent,"compact parent/variable ordering");
            require(schedule.degrees[j]==std::accumulate(exponents[j].begin(),exponents[j].end(),0),"compact degrees");
        }
    }
    Schedule huge_linear(4096,1);
    require(huge_linear.parent.size()==4097 && huge_linear.parent.back()==0 &&
            huge_linear.variable.back()==4095,"large rank linear schedule");
    bool bad_schedule=false;
    try { Schedule too_big(120,3,100); } catch (const std::length_error&) { bad_schedule=true; }
    require(bad_schedule,"schedule coefficient preflight");
    std::vector<double> anchors{-1,0, 1,2};
    auto jets = full_jets<2,2>(anchors.data(), 2, models::Polynomial{});
    require(jets[3]==1 && jets[4]==1 && jets[5]==2, "factorial/mixed coefficient convention");
    FullAtlas atlas(2,2,2,anchors,jets);
    std::vector<double> work(atlas.scratch_size());
    double points[]{0,1, -2,-3, 3,4}, values[3], distances[3];
    std::size_t ids[3];
    atlas.predict_into(points,3,values,work.data(),ids,distances);
    for (int i=0;i<3;++i) {
        std::array<double,2> x{points[2*i],points[2*i+1]};
        require(std::abs(values[i]-models::Polynomial{}(x))<1e-12,"polynomial exactness");
    }
    require(ids[0]==0 && distances[0]==2,"smallest-ID tie break");
    // A user-supplied, scalar-generic C++ model, not part of the Python registry.
    auto custom = [](const auto& x) { return x[0]*x[0]*x[1] + x[1]*x[1]*x[1]; };
    auto cubic = full_jets<2,3>(anchors.data(),2,custom);
    FullAtlas custom_atlas(2,2,3,anchors,cubic);
    work.resize(custom_atlas.scratch_size());
    custom_atlas.predict_into(points,3,values,work.data());
    for (int i=0;i<3;++i) require(std::abs(values[i]-custom(std::array<double,2>{points[2*i],points[2*i+1]}))<1e-12,
                                 "custom SPARROW model");
    bool rejected=false;
    try { FullAtlas duplicate(2,1,0,{1,1},{2,3}); }
    catch (const std::invalid_argument&) { rejected=true; }
    require(rejected,"duplicate rejection");
    // Generic directional adapter: physical dimension need not equal OTI rank.
    auto ridge = [](const auto& x) {
        auto u = x[0]+x[2], v = x[1]-x[3];
        return u*u*v + 2*u*v*v;
    };
    const double a4[]{0,0,0,0};
    const double basis[]{1,0, 0,1, 1,0, 0,-1};
    auto reduced = directional_jets<2,3>(a4,1,4,basis,ridge);
    // B^+ = B^T/2 for these orthogonal (non-unit) columns.
    CellAtlas directional(4,{0,0,0,0},{2},{3},reduced,{.5,0,.5,0, 0,.5,0,-.5});
    const double queries4[]{1,2,3,4, -2,1,3,-1};
    double answers4[2];
    work.resize(directional.scratch_size());
    directional.predict_into(queries4,2,answers4,work.data());
    for (int i=0;i<2;++i)
        require(std::abs(answers4[i]-ridge(std::array<double,4>{queries4[4*i],queries4[4*i+1],queries4[4*i+2],queries4[4*i+3]}))<1e-12,
                "custom mixed directional cubic exactness");
    CellAtlas variable(2,{-1,0, 1,0, 0,2},{1,2,2},{0,1,1},
                       {7, 1,2,3, 4,5,6}, {1,0, 1,0,0,1, 1,0,0,1});
    require(variable.schedule_count()==2,"schedules shared across cell shapes");
    work.resize(variable.scratch_size());
    const double queries2[]{0,0, 2,0, 0,3};
    variable.predict_into(queries2,3,values,work.data(),ids,distances);
    require(ids[0]==0 && values[0]==7 && values[1]==3 && values[2]==10,"ragged atlas values and ties");
    variable.assign_into(queries2,3,ids,distances);
    double assigned_values[3];
    variable.predict_assigned_into(queries2,3,ids,assigned_values,work.data());
    for (int i=0;i<3;++i) require(assigned_values[i]==values[i],"assignment reuse in C++");
    require(distances[0]==1 && distances[1]==1 && distances[2]==1,"assignment distances");
    rejected=false;
    ids[1]=3;
    try { variable.predict_assigned_into(queries2,3,ids,assigned_values,work.data()); }
    catch (const std::invalid_argument&) { rejected=true; }
    require(rejected,"invalid preassigned cell rejection");
    // New snapshots share payloads without retaining an ancestor atlas.
    std::vector<double> raised{8,9,10};
    auto refined = variable.refine({CellUpdate{0,2,{raised.data(),raised.size()}}, CellUpdate{1,0,{}}});
    require(refined.anchor_data()==variable.anchor_data(),"shared immutable geometry");
    require(refined.cell_coefficients(2)==variable.cell_coefficients(2),"unchanged cell payload shared");
    require(&refined.cell_schedule(2)==&variable.cell_schedule(2),"unchanged schedule shared");
    require(refined.cell_coefficients(1)==variable.cell_coefficients(1),"truncation shares coefficient prefix");
    require(refined.storage().new_coefficient_bytes==raised.size()*sizeof(double) &&
            refined.storage().reused_cells==1,"refinement allocation accounting");
    auto no_op = refined.refine({CellUpdate{0,2,{}}});
    require(no_op.storage().new_coefficient_bytes==0 && no_op.storage().new_schedule_bytes==0 &&
            no_op.storage().reused_cells==3,"no-op shares all storage");
    rejected=false;
    try { variable.refine({CellUpdate{0,2,{} }}); }
    catch (const std::invalid_argument&) { rejected=true; }
    require(rejected,"raise without coefficients rejected");
    rejected=false;
    try { variable.refine({CellUpdate{0,0,{}},CellUpdate{0,0,{}}}); }
    catch (const std::invalid_argument&) { rejected=true; }
    require(rejected,"duplicate refined cells rejected");
    rejected=false;
    try { CellAtlas missing(2,{0,0},{1},{1},{1,2}); }
    catch (const std::invalid_argument&) { rejected=true; }
    require(rejected,"missing projection map rejection");
    // O(n) lookups after a column replacement or a move along a direction must equal
    // nearest_anchor on the modified row, including exact ties, near ties and offsets.
    {
        std::mt19937_64 rng(12);
        std::normal_distribution<double> normal;
        std::uniform_int_distribution<int> coin(0,3);
        std::size_t checks = 0;
        for (int d : {1,2,3,7,20}) for (std::size_t n : {1u,2u,16u,200u}) for (double offset : {0.0,1e3}) {
            std::vector<double> anchors(n*d), x(d), r(d), f(d), base(n), scratch(d), projections(n), norms(n);
            for (int trial = 0; trial < 200; ++trial) {
                // Coarse grids make exact ties and duplicate anchors common.
                const bool grid = coin(rng)==0;
                auto draw = [&] { return offset+(grid ? std::round(2*normal(rng))/2 : normal(rng)); };
                for (auto& a : anchors) a = draw();
                if (n > 1 && coin(rng)==0) std::copy(anchors.begin(), anchors.begin()+d, anchors.end()-d);
                for (auto& v : x) v = draw();
                squared_distances(x.data(), anchors.data(), n, d, base.data());
                const int column = trial % d;
                const double value = draw();
                std::copy(x.begin(), x.end(), f.begin());
                f[column] = value;
                require(nearest_after_column_update(x.data(), base.data(), column, value, anchors.data(), n, d,
                                                    scratch.data())==nearest_anchor(f.data(), anchors.data(), n, d),
                        "column-update lookup equals full lookup");
                for (auto& v : r) v = grid ? std::round(normal(rng)) : normal(rng);
                const double delta = grid ? std::round(2*normal(rng))/2 : normal(rng);
                double r2 = 0;
                for (int a = 0; a < d; ++a) { f[a] = x[a]+delta*r[a]; r2 += r[a]*r[a]; }
                if (coin(rng)==0) f[trial % d] += 0.25;     // a row that is not x + delta r
                anchor_projections(r.data(), anchors.data(), n, d, projections.data(), norms.data());
                require(nearest_after_direction_update(x.data(), base.data(), f.data(), delta, r.data(), r2,
                                                       projections.data(), norms.data(), anchors.data(), n, d)==
                        nearest_anchor(f.data(), anchors.data(), n, d), "direction-update lookup equals full lookup");
                checks += 2;
            }
        }
        // Exact midpoint between two anchors: both lookups resolve the tie to the first anchor.
        const double pair[] = {-1,0, 1,0}, start[] = {0.5,3};
        double distances[2], unit[] = {1,0}, moved[] = {0,3}, projected[2], lengths[2], spare[2];
        squared_distances(start, pair, 2, 2, distances);
        anchor_projections(unit, pair, 2, 2, projected, lengths);
        require(nearest_anchor(moved, pair, 2, 2)==0 &&
                nearest_after_column_update(start, distances, 0, 0.0, pair, 2, 2, spare)==0 &&
                nearest_after_direction_update(start, distances, moved, -0.5, unit, 1.0, projected, lengths,
                                               pair, 2, 2)==0, "update lookups keep first-anchor ties");
        require(checks > 0, "update lookup checks ran");
    }
    // A weighted lookup metric changes only the partition: cells are Voronoi cells of
    // |w*(x-a)|, while Taylor polynomials are evaluated with physical coordinates.
    {
        const std::vector<double> anchors = {0.,0., 10.,0., 0.,1.};
        const std::vector<double> rows = {1.,2.,3., 4.,5.,6., 7.,8.,9.};   // order-1 full jets
        CellAtlas plain(2, anchors, {2,2,2}, {1,1,1}, rows);
        CellAtlas weighted(2, anchors, {2,2,2}, {1,1,1}, rows, {}, 1000000, {0.1,1.0});
        require(plain.metric_data()==nullptr && weighted.metric_data()!=nullptr, "metric presence");
        require(weighted.scratch_size()==plain.scratch_size()+2, "weighted scratch holds a scaled query");
        std::mt19937_64 rng(5);
        std::uniform_real_distribution<double> u(-2.,12.);
        std::vector<double> scratch(weighted.scratch_size());
        for (int trial = 0; trial < 2000; ++trial) {
            const double x[2] = {u(rng), u(rng)/6.};
            std::size_t brute = 0; double best = 1e300;
            for (std::size_t k = 0; k < 3; ++k) {
                const double dx = 0.1*(x[0]-anchors[2*k]), dy = x[1]-anchors[2*k+1], dist = dx*dx+dy*dy;
                if (dist < best) { best = dist; brute = k; }
            }
            std::size_t id; double value;
            weighted.predict_into(x, 1, &value, scratch.data(), &id);
            require(id==brute, "weighted lookup picks the weighted-nearest anchor");
            const double* c = rows.data()+3*id;
            require(std::fabs(value-(c[0]+c[1]*(x[0]-anchors[2*id])+c[2]*(x[1]-anchors[2*id+1]))) <= 1e-12*(1+std::fabs(value)),
                    "weighted cells evaluate Taylor polynomials in physical coordinates");
        }
        // (6, 0.9) is nearest to anchor 1 physically (16.81 vs 36.01) but to anchor 2 once the first
        // input is weighted by 0.1 (0.37 vs 0.97).
        const double probe[2] = {6., 0.9};
        std::size_t a_id, b_id; double value;
        std::vector<double> plain_scratch(plain.scratch_size());
        plain.predict_into(probe, 1, &value, plain_scratch.data(), &a_id);
        weighted.predict_into(probe, 1, &value, scratch.data(), &b_id);
        require(a_id==1 && b_id==2, "weights change the partition");
        bool rejected = false;
        try { CellAtlas bad(2, anchors, {2,2,2}, {1,1,1}, rows, {}, 1000000, {0.,1.}); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "nonpositive lookup weights rejected");
    }
    std::cout << "C++ core and custom SPARROW adapter checks passed\n";
}
