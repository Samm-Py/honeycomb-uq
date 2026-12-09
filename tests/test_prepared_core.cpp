#include "sparrow_srom/prepared.hpp"
#include <future>
#include <stdexcept>

using namespace sparrow::srom;
void require(bool ok) { if (!ok) throw std::runtime_error("prepared native check failed"); }

int main() {
    constexpr std::size_t n = 1057;
    CellAtlas atlas(2,{-1,0,1,0},{1,2},{2,3},
                    {1,2,3, 4,5,6,7,8,9,10,11,12,13}, {1,0, 1,0,0,1});
    std::vector<double> x(n*2), expected(n*4), scratch(atlas.scratch_size());
    std::vector<std::size_t> ids(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[2*i] = (static_cast<int>(i%19)-9)*.13;
        x[2*i+1] = (static_cast<int>(i%23)-11)*.17;
    }
    atlas.assign_into(x.data(),n,ids.data());
    atlas.predict_assigned_into(x.data(),n,ids.data(),expected.data(),scratch.data(),true);
    for (bool cache : {false,true}) for (bool group : {false,true}) {
        PreparedEvaluation plan(atlas,x.data(),n,ids.data(),cache,group,1024*1024);
        require(plan.same_coordinates(atlas));
        auto branch = atlas.refine({CellUpdate{0,1,{}}});
        std::vector<double> reference(n*4);
        branch.predict_assigned_into(x.data(),n,ids.data(),reference.data(),scratch.data(),true);
        std::vector<double> out(n*4);
        auto evaluate = [&](std::size_t begin, std::size_t end) {
            std::vector<double> work(branch.scratch_size());
            plan.predict_range<true>(branch,x.data(),ids.data(),out.data(),work.data(),begin,end,cache);
        };
        auto worker = std::async(std::launch::async,evaluate,0,n/2);
        evaluate(n/2,n);
        worker.get();
        require(out == reference);
    }
    // The cache keeps geometry alive after the source atlas has been destroyed.
    auto detached = [&]() {
        CellAtlas source(2,{-1,0,1,0},{1,2},{0,0},{1,4},{1,0, 1,0,0,1});
        return PreparedEvaluation(source,x.data(),n,ids.data(),true,true,1024*1024);
    }();
    std::vector<double> out(n*4);
    detached.predict_range<true>(atlas,x.data(),ids.data(),out.data(),scratch.data(),0,n,true);
    require(out == expected);
    // A changed basis invalidates coordinates but the permutation remains valid.
    CellAtlas other(2,{-1,0,1,0},{1,2},{2,3},
                    {1,2,3, 4,5,6,7,8,9,10,11,12,13}, {0,1, 2,0,0,2});
    require(detached.same_anchors(other) && !detached.same_coordinates(other));
    other.predict_assigned_into(x.data(),n,ids.data(),expected.data(),scratch.data(),true);
    detached.predict_range<true>(other,x.data(),ids.data(),out.data(),scratch.data(),0,n,false);
    require(out == expected);
}
