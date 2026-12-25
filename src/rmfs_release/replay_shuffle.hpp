#pragma once
#include <cstdint>
#include <random>
#include <vector>
#include <stdexcept>
#include <utility>

namespace wh {
// std::shuffle does not prescribe a seed-to-permutation map. For the small
// parking lists in this study, reproduce the paired Fisher-Yates draws of
// the evaluation environment. Use a 32-bit multiply and reject the partial
// stratum before scaling. This does not change the planner or controller.
inline void evaluation_shuffle(std::vector<int>& v, std::mt19937& rng) {
    auto draw = [&rng](uint32_t n) -> uint32_t {
        const uint32_t r = (uint32_t(0) - n) % n;
        uint64_t p;
        do {
            p = uint64_t(rng()) * n;
        } while (uint32_t(p) < r);
        return uint32_t(p >> 32);
    };
    if (v.size() > 65535) throw std::length_error("Parking list outside replay range");
    uint32_t next = 1, end = uint32_t(v.size());
    if (end > 1 && end % 2 == 0) {
        std::swap(v[1], v[draw(2)]);
        ++next;
    }
    while (next < end) {
        const uint32_t width = next + 2;
        const uint32_t pair = draw((next+1)*width);
        std::swap(v[next], v[pair / width]);
        std::swap(v[next+1], v[pair % width]);
        next += 2;
    }
}
}
