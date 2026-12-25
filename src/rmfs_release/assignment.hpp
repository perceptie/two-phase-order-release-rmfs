#pragma once
#include "geometry.hpp"
namespace wh {
// Rectangular Hungarian shortest augmenting path. Rows <= columns.
// Large finite forbidden costs give lexicographic maximum feasible cardinality
// then minimum physical cost. The caller discards the forbidden matches.
inline vector<int> hungarian(const vector<double> &cost, int rows, int cols) {
    require(rows <= cols && int(cost.size()) == rows * cols, "assignment shape");
    const double inf = std::numeric_limits<double>::infinity();
    vector<double> u(rows + 1), v(cols + 1), minval(cols + 1);
    vector<int> p(cols + 1), way(cols + 1);
    vector<char> used(cols + 1);
    for (int i = 1; i <= rows; i++) {
        p[0] = i;
        std::fill(minval.begin(), minval.end(), inf);
        std::fill(used.begin(), used.end(), 0);
        int j0 = 0;
        do {
            used[j0] = 1;
            int i0 = p[j0], j1 = 0;
            double delta = inf;
            for (int j = 1; j <= cols; j++)
                if (!used[j]) {
                    double cur = cost[(i0 - 1) * cols + j - 1] - u[i0] - v[j];
                    if (cur < minval[j]) {
                        minval[j] = cur;
                        way[j] = j0;
                    }
                    if (minval[j] < delta) {
                        delta = minval[j];
                        j1 = j;
                    }
                }
            for (int j = 0; j <= cols; j++) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else
                    minval[j] -= delta;
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }
    vector<int> match(rows, -1);
    for (int j = 1; j <= cols; j++)
        if (p[j])
            match[p[j] - 1] = j - 1;
    return match;
}
} // namespace wh
