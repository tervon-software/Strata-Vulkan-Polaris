#include "strata/core/expert_profile.hpp"

#include <fstream>
#include <iostream>
#include <iterator>

namespace p = strata::core::profile_detail;

using Pair = std::pair<int32_t, int32_t>;

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;

    const std::string path = argv[1];

    std::vector<uint8_t> resident{1, 0, 1, 0};
    std::vector<double> heat{5, 20, 8, 1};

    const std::vector<Pair> expected{
        {0, 2}, {0, 0}, {0, 1}, {0, 3}
    };

    auto ranked = p::rank_learned_profile(
        1, 4, resident, heat, {});

    if (ranked != expected)
        return 1;

    std::cout << "PROFILE_RANKING=PASS\n";

    std::string err;

    if (!p::write_expert_profile(
            path, 1, 4, ranked, err)) {
        std::cerr << err << "\n";
        return 1;
    }

    // Independent STRP v1 byte-level reference.
    const std::vector<uint8_t> expected_bytes{
        'S', 'T', 'R', 'P',
        1,0,0,0,
        1,0,0,0,
        4,0,0,0,
        4,0,0,0,
        4,0,0,0,
        0,0,2,0,
        0,0,0,0,
        0,0,1,0,
        0,0,3,0,
        1,0,0,0,
        2,0,0,0,
        0,0,0,0,
        3,0,0,0
    };

    std::ifstream f(path, std::ios::binary);

    const std::vector<uint8_t> actual_bytes(
        (std::istreambuf_iterator<char>(f)),
        std::istreambuf_iterator<char>());

    f.close();

    if (actual_bytes != expected_bytes)
        return 1;

    std::cout << "STRP_V1_FORMAT=BYTE_EXACT\n";

    std::vector<Pair> loaded;
    int64_t slots = 0;

    if (!p::read_expert_profile<true>(
            path, 1, 4, loaded, slots, err) ||
        loaded != ranked || slots != 4)
        return 1;

    std::cout << "STRP_ROUNDTRIP=PASS\n";

    if (p::read_expert_profile<true>(
            path, 2, 4, loaded, slots, err))
        return 1;

    std::cout << "WRONG_MODEL_LAYOUT_REJECTED=PASS\n";

    // Preserve original backend version semantics.
    {
        std::fstream version(
            path, std::ios::binary |
                  std::ios::in |
                  std::ios::out);

        version.seekp(4);
        version.put(char(2));

        if (!version)
            return 1;
    }

    if (p::read_expert_profile<true>(
            path, 1, 4, loaded, slots, err))
        return 1;

    if (!p::read_expert_profile<false>(
            path, 1, 4, loaded, slots, err) ||
        loaded != ranked)
        return 1;

    std::cout
        << "STRICT_VERSION_CHECK=PASS\n"
        << "SYCL_LEGACY_VERSION_BEHAVIOR=PASS\n";

    if (!p::write_expert_profile(
            path, 1, 4, ranked, err))
        return 1;

    if (std::filesystem::exists(path + ".tmp"))
        return 1;

    if (!p::read_expert_profile<true>(
            path, 1, 4, loaded, slots, err) ||
        loaded != ranked)
        return 1;

    std::cout << "PROFILE_OVERWRITE=PASS\n";

    std::filesystem::resize_file(path, 10);

    if (p::read_expert_profile<true>(
            path, 1, 4, loaded, slots, err))
        return 1;

    std::cout << "TRUNCATED_HEADER_REJECTED=PASS\n";

    std::filesystem::remove(path);

    std::cout << "STRP_COMPATIBILITY=PASS\n";

    return 0;
}
