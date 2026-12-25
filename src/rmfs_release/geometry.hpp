#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace wh {
using std::vector;
using Quad = std::array<int, 4>;
inline void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
struct Edge {
    int from, to, capacity, reverse;
};

struct Map {
    int rows, cols, zones, width, height, count = 0;
    vector<int> grid, linear, node, type, capacity, parking, stations, rack_zone;
    vector<Quad> adj, edge_at;
    vector<Edge> edges;
    vector<vector<int>> pick, bank;
    // Indexed [goal][origin]; next_direction also defines canonical free-flow guides.
    vector<uint16_t> bfs;
    vector<uint8_t> next_direction;

    explicit Map(int layout) {
        require(layout >= 0 && layout <= 9, "unknown layout");
        if (layout == 9) build_kiva();
        else if (layout >= 5)
            build_rmfs(layout);
        else
            build_legacy(layout);
        build_graph();
    }
    void build_legacy(int layout) {
        rows = layout == 4 ? 3 : 2;
        cols = layout <= 1 ? 3 : 4;
        zones = rows * cols;
        int cross = layout == 1 ? 1 : 2;
        int apron = layout == 4 ? 14 : layout == 3 ? 9 : 7;
        vector<int> widths(cols, 13), heights(rows, 8);
        if (layout == 2) {
            widths = {10, 16, 10, 16};
            heights = {7, 10};
        }
        if (layout == 3 || layout == 4) {
            widths.assign(cols, 16);
            heights.assign(rows, 10);
        }
        width = std::accumulate(widths.begin(), widths.end(), 0) + (cols + 1) * cross;
        height = std::accumulate(heights.begin(), heights.end(), 0) + (rows + 1) * cross + 2 * apron;
        grid.assign(width * height, -1);
        rack_zone.assign(width * height, -1);
        pick.resize(zones);
        bank.resize(2 * cols);
        for (int i = 0; i < zones; i++)
            add_node(0);
        // Tag connected aisle segments, intersections and individual station aprons.
        std::map<std::tuple<int, int, int>, int> groups;
        auto group = [&](int kind, int x, int y) {
            auto key = std::make_tuple(kind, x, y);
            auto it = groups.find(key);
            if (it != groups.end())
                return it->second;
            int v = add_node(kind);
            groups[key] = v;
            return v;
        };
        auto interval = [&](int coord, const vector<int> &sizes) {
            for (int i = 0; i < int(sizes.size()); i++) {
                if (coord < cross)
                    return std::make_pair(2 * i, coord);
                coord -= cross;
                if (coord < sizes[i])
                    return std::make_pair(2 * i + 1, coord);
                coord -= sizes[i];
            }
            return std::make_pair(2 * int(sizes.size()), coord);
        };
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++) {
                auto [xs, lx] = interval(x, widths);
                int v, z = -1, b = -1;
                bool park = false, station = false;
                if (y < apron || y >= height - apron) {
                    int side = y >= height - apron, depth = side ? height - 1 - y : y;
                    int col = std::min(cols - 1, xs / 2);
                    b = side * cols + col;
                    v = group(2, col, side);
                    bool enabled = layout != 1 && layout != 2 ? true : (side == 0 || col == cols - 1);
                    station = enabled && depth == 0 && xs % 2 && lx % 3 == 0;
                    // Every parking cell borders a circulation lane. Neither pickup nor station is
                    // parking.
                    park = depth >= 2 && depth % 2 == 0 && x % 2 == 0;
                } else {
                    auto [ys, ly] = interval(y - apron, heights);
                    if (xs % 2 && ys % 2) {
                        z = (ys / 2) * cols + xs / 2;
                        if (lx % 3 != 0) {
                            rack_zone[y * width + x] = z;
                            continue;
                        }
                        v = z;
                    } else
                        v = group(1, xs, ys);
                }
                int c = count++;
                grid[y * width + x] = c;
                linear.push_back(y * width + x);
                node.push_back(v);
                capacity[v]++;
                if (z >= 0)
                    pick[z].push_back(c);
                if (park)
                    parking.push_back(c);
                if (station) {
                    stations.push_back(c);
                    bank[b].push_back(c);
                }
            }
    }
    void build_rmfs(int layout) {
        rows = layout == 8 ? 3 : 2;
        cols = layout >= 7 ? 4 : 3;
        zones = rows * cols;
        constexpr int rack = 6, depth = 12, apron = 3;
        int staging = layout == 8 ? 4 : layout == 7 ? 3 : 2;
        int joint = layout == 6 ? 1 : 2;
        int core = cols * (rack + 1) + 1;
        width = core + 2 * staging;
        height = 2 * apron + 2 + rows * depth + (rows - 1) * joint;
        grid.assign(width * height, -1);
        rack_zone = grid;
        pick.resize(zones);
        bank.resize(2 * cols);
        for (int z = 0; z < zones; z++)
            add_node(0);
        std::map<std::tuple<int,int,int>,int> groups;
        auto group = [&](int kind, int a, int b) {
            auto [it, fresh] = groups.emplace(std::make_tuple(kind,a,b), -1);
            if (fresh) it->second = add_node(kind);
            return it->second;
        };
        for (int y = 0; y < height; y++) {
            int ry = y - apron - 1;
            int row = ry < 0 ? -1 : ry / (depth + joint);
            bool in_rack_y = ry >= 0 && row < rows && ry % (depth + joint) < depth;
            int band = in_rack_y ? 2*row+1 : (ry < 0 ? 0 : 2*(row+1));
            for (int x = 0; x < width; x++) {
                int cx = x - staging;
                bool flank = cx < 0 || cx >= core;
                int col = std::clamp(cx / (rack + 1), 0, cols-1);
                int lx = cx >= 0 ? cx % (rack + 1) - 1 : -1;
                int v, z = -1, bank_id = -1;
                bool park = false;
                if (flank) {
                    v = group(1, cx < 0 ? -1 : -2, band);
                    park = true;
                } else if (y < apron || y >= height-apron) {
                    int side = y >= height-apron;
                    int border = std::min(y, height-1-y);
                    v = group(2, col, side);
                    bool station = border == 0 && (lx == 1 || lx == 4) && (!side || layout != 6);
                    if (station) bank_id = side * cols + col;
                    park = border < 2 && !station;
                } else if (in_rack_y && lx >= 0) {
                    z = row * cols + col;
                    if (lx != 1 && lx != 4) {
                        rack_zone[y*width+x] = z;
                        continue;
                    }
                    v = z;
                } else {
                    int xs = lx >= 0 ? 2*col+1 : 2*(cx/(rack+1));
                    v = group(1, xs, band);
                }
                int c = count++;
                grid[y*width+x] = c;
                linear.push_back(y*width+x);
                node.push_back(v);
                capacity[v]++;
                if (z >= 0) pick[z].push_back(c);
                if (park) parking.push_back(c);
                if (bank_id >= 0) {
                    stations.push_back(c);
                    bank[bank_id].push_back(c);
                }
            }
        }
    }
    void build_kiva() {
        rows=3; cols=2; zones=rows*cols;
        constexpr int zw=11, zh=8, apron=3, flank=3;
        width=2*apron+cols*(zw+1)+1; height=2*flank+rows*(zh+1)+1;
        grid.assign(width*height,-1); rack_zone=grid; pick.resize(zones); bank.resize(6);
        for(int z=0;z<zones;++z) add_node(0);
        vector<int> bank_node(6);
        for(auto &v:bank_node) v=add_node(2);
        std::map<std::pair<int,int>,int> groups;
        auto aisle=[&](int x,int y) {
            auto [it,fresh]=groups.emplace(std::make_pair(x,y),-1);
            if(fresh) it->second=add_node(1);
            return it->second;
        };
        for(int y=0;y<height;++y) for(int x=0;x<width;++x) {
            int cy=y-flank,cx=x-apron, row=std::clamp((cy-1)/(zh+1),0,rows-1);
            int v=-1,z=-1,b=-1;
            bool park=cy<0 || y>=height-flank;
            if(park) {
                v=aisle(x/6,cy<0?-2:2*rows+2);
            } else if(cx<0 || x>=width-apron) {
                int side=x>=width-apron, bank_id=side*rows+row;
                v=bank_node[bank_id];
                int local_y=cy-row*(zh+1)-1;
                if((x==0 || x==width-1) && (local_y==1 || local_y==6)) b=bank_id;
            } else {
                int lx=cx%(zw+1)-1, ly=cy%(zh+1)-1;
                if(lx>=0 && ly>=0) {
                    z=row*cols+cx/(zw+1);
                    if(lx!=5 && ly%3!=2) {rack_zone[y*width+x]=z;continue;}
                    v=z;
                } else v=aisle(2*(cx/(zw+1))+(lx>=0),2*(cy/(zh+1))+(ly>=0));
            }
            int c=count++;
            grid[y*width+x]=c;linear.push_back(y*width+x);node.push_back(v);++capacity[v];
            if(z>=0) pick[z].push_back(c);
            if(b>=0) {stations.push_back(c);bank[b].push_back(c);}
            if(park) parking.push_back(c);
        }
    }
    void build_graph() {
        adj.assign(count, {-1, -1, -1, -1});
        edge_at = adj;
        std::map<std::pair<int, int>, int> ids;
        for (int c = 0; c < count; c++) {
            int i = linear[c], x = i % width, y = i / width;
            Quad cells = {x + 1 < width ? i + 1 : -1, y + 1 < height ? i + width : -1,
                          x > 0 ? i - 1 : -1, y > 0 ? i - width : -1};
            for (int d = 0; d < 4; d++) {
                int n = cells[d] < 0 ? -1 : grid[cells[d]];
                adj[c][d] = n;
                if (n < 0 || node[n] == node[c])
                    continue;
                auto pair = std::make_pair(node[c], node[n]);
                auto [it, created] = ids.emplace(pair, int(edges.size()));
                if (created)
                    edges.push_back({pair.first, pair.second, 0, -1});
                edge_at[c][d] = it->second;
                edges[it->second].capacity++;
            }
        }
        for (auto &e : edges)
            e.reverse = ids.at({e.to, e.from});
        bfs.assign(size_t(count) * count, 65535);
        next_direction.assign(bfs.size(), 4);
        vector<int> queue(count);
        for (int g = 0; g < count; g++) {
            auto dist = bfs.data() + size_t(g) * count;
            auto step = next_direction.data() + size_t(g) * count;
            int front = 0, end = 1;
            queue[0] = g;
            dist[g] = 0;
            while (front < end) {
                int u = queue[front++];
                for (int d = 0; d < 4; d++) {
                    int n = adj[u][d];
                    if (n < 0 || dist[n] != 65535)
                        continue;
                    dist[n] = dist[u] + 1;
                    step[n] = (d + 2) % 4;
                    queue[end++] = n;
                }
            }
            require(end == count, "disconnected warehouse");
        }
    }
    int add_node(int t) {
        type.push_back(t);
        capacity.push_back(0);
        return int(type.size()) - 1;
    }
    int distance(int c, int goal) const { return bfs[size_t(goal) * count + c]; }
    int direction(int c, int goal) const { return next_direction[size_t(goal) * count + c]; }
};

inline std::shared_ptr<const Map> geometry(int layout) {
    // Each process reuses its immutable BFS tables across episode resets.
    static thread_local std::map<int, std::shared_ptr<const Map>> cache;
    auto &m = cache[layout];
    if (!m)
        m = std::make_shared<Map>(layout);
    return m;
}
} // namespace wh
